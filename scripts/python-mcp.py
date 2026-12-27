"""Serve Freehand's persistent Python tool over MCP (stdio), e.g. to try it in Claude Code. Like bash, not a sandbox.

With --listen, the interpreter outlives the client: each client connects through its own --connect process.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import socket
import sys
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from freehand.runtime import python_repl
from freehand.runtime.agent import tool_specs, truncate_middle

TIMEOUT_S = 120
MAX_TIMEOUT_S = 24 * 3600     # a wait of absurd length raises an error instead
# Claude Code's Bash tool cuts at the same length by default, so neither side wins by truncating more.
OUTPUT_CHARS = 30_000
PROTOCOL = "2025-06-18"


def tool() -> dict[str, Any]:
    spec, = tool_specs("the current user", "stateful-only")
    description = spec["description"]
    # These depend on Freehand's session commands and tool references, which an MCP client does not have.
    for old, new in (("Reset, timeout, interruption, crash, rewind, undo, file restore, terminal session switch or "
                      "restart discards", "Reset, timeout, interruption, crash or restart discards"),
                     ("bash.get('35.1', index=-1) retrieves a result from a previous cell. ", "")):
        if old not in description:
            raise RuntimeError(f"The Python tool description no longer contains: {old}")
        description = description.replace(old, new)
    return {"name": "python", "description": description, "inputSchema": spec["parameters"]}


def problem(args: Any) -> str | None:
    if not isinstance(args, dict) or not isinstance(args.get("code"), str):
        return "code must be a string"
    timeout = args.get("timeout_s", TIMEOUT_S)
    if type(timeout) is not int or not 0 < timeout <= MAX_TIMEOUT_S:
        return f"timeout_s must be a positive integer up to {MAX_TIMEOUT_S}"
    if not isinstance(args.get("reset", False), bool):
        return "reset must be a boolean"
    return None


class Server:
    """One interpreter. Cells run in order on their own thread, so a cancellation can reach them."""

    def __init__(self, outputs: Path, rewind: bool = False) -> None:
        self._outputs = outputs
        self._rewind = rewind
        self._env = dict(os.environ)
        if rewind:
            # A copy, so that no cell sees where this script is.
            script = outputs / "context.py"
            if script.exists():             # somebody's own file, or the results of an earlier interpreter
                raise SystemExit(f"--rewind needs a folder of its own: {script} exists")
            shutil.copyfile(Path(__file__).with_name("rewind_context.py"), script)
            self._env["FREEHAND_CONTEXT"] = str(script)
        self._calls = self._cells = 0
        self._worker: python_repl.Worker | None = None
        self._writer: Any = None
        # Per client: another one starts counting its requests from the beginning.
        self._requests: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._cancelled: set[Any] = set()
        self._running: Any = None
        self._state = threading.Lock()
        self._send_lock = threading.Lock()

    def _reply(self, request: Any, **body: Any) -> None:
        with self._send_lock:
            print(json.dumps({"jsonrpc": "2.0", "id": request, **body}), file=self._writer, flush=True)

    def close(self) -> None:
        with self._state:
            worker, self._worker = self._worker, None
        if worker:
            worker.close()

    def _host_status(self) -> str:
        """What the host has to say about this call, once it has seen the call."""
        until = time.monotonic() + 2
        while True:
            try:
                state = json.loads((self._outputs / "state.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                return ""
            if state["calls"] >= self._calls or time.monotonic() > until:
                return state["status"]
            time.sleep(0.01)

    def call(self, request: Any, args: Any) -> tuple[str | None, bool]:
        """The result and whether it is an error. No result: the host will rewind the conversation instead."""
        self._calls += 1
        if request in self._cancelled:
            return "[cancelled before it ran]", True
        invalid = problem(args)
        if invalid:
            return invalid, True
        if args.get("reset"):
            self.close()
        self._cells += 1
        output = self._outputs / f"{self._cells}.txt"
        output.touch()
        host_status = self._host_status() if self._rewind else ""
        start = time.monotonic()
        if self._worker is None:
            worker = python_repl.Worker(os.getcwd(), self._env, output, helpers=True, background=True)
            with self._state:
                self._worker = worker
        worker = self._worker
        with self._state:
            if request in self._cancelled:
                return "[cancelled before it ran]", True
            self._running = request
        try:
            result = worker.execute(args["code"], output, args.get("timeout_s", TIMEOUT_S),
                                    ref=str(self._cells) if self._rewind else "")
        finally:
            with self._state:
                self._running = None
        lines = [truncate_middle(output.read_text(encoding="utf-8", errors="replace"), OUTPUT_CHARS, str(output))]
        if self._rewind:
            wanted = self._outputs / "rewind.request"
            if wanted.exists():
                if result.exit_code == 0:
                    wanted.replace(wanted.with_suffix(".json"))
                    return None, False
                wanted.unlink()
                lines.append("[not rewound, because this cell failed]")
        lines += worker.completions()
        if self._rewind:
            (self._outputs / f"{self._cells}.result").write_text("\n".join(lines), encoding="utf-8")
        status = f"exit {result.exit_code}, {time.monotonic() - start:.1f}s"
        if result.timed_out or result.crashed:
            self.close()
            status += f", {'timed out' if result.timed_out else 'interpreter crashed'}: variables are lost"
        lines.append(f"[{status}]" + (f" [cell {self._cells}]\n{host_status}" if self._rewind else ""))
        return "\n".join(line.rstrip("\n") for line in lines if line), result.exit_code != 0

    def cancel(self, request: Any) -> None:
        with self._state:
            self._cancelled.add(request)
            if self._running == request and self._worker:
                python_repl._kill(self._worker.proc)

    def _run_cells(self) -> None:
        while (message := self._requests.get()) is not None:
            request, params = message["id"], message.get("params") or {}
            if params.get("name") != "python":
                self._reply(request, error={"code": -32602, "message": f"Unknown tool: {params.get('name')}"})
                continue
            try:
                text, failed = self.call(request, params.get("arguments"))
            except OSError as exc:  # e.g. no python3 on PATH; the next call may still succeed
                text, failed = f"Python could not start: {exc}", True
            if text is not None and request not in self._cancelled:  # the client no longer expects a reply to these
                self._reply(request, result={"content": [{"type": "text", "text": text}], "isError": failed})

    def serve(self, reader: Any, writer: Any) -> None:
        """Answer one client until it disconnects. The interpreter stays for the next one."""
        self._writer = writer
        self._requests, self._cancelled = queue.Queue(), set()
        cells = threading.Thread(target=self._run_cells)
        cells.start()
        try:
            for line in reader:
                try:
                    message = json.loads(line)
                except ValueError:              # a client that was stopped halfway through a line
                    continue
                method, request = message.get("method"), message.get("id")
                if method == "notifications/cancelled":
                    self.cancel((message.get("params") or {}).get("requestId"))
                elif request is None:
                    continue
                elif method == "initialize":
                    self._reply(request, result={
                        "protocolVersion": (message.get("params") or {}).get("protocolVersion", PROTOCOL),
                        "capabilities": {"tools": {}}, "serverInfo": {"name": "freehand-python", "version": "0"}})
                elif method == "tools/list":
                    self._reply(request, result={"tools": [tool()]})
                elif method == "tools/call":
                    self._requests.put(message)
                elif method == "ping":
                    self._reply(request, result={})
                else:
                    self._reply(request, error={"code": -32601, "message": f"Unknown method: {method}"})
        finally:
            # The client is gone: stop a running cell instead of finishing work nobody will read, and run no other.
            while not self._requests.empty():
                with suppress(queue.Empty):
                    self._requests.get_nowait()
            self._requests.put(None)
            with self._state:
                running = self._running
            if running is not None:
                self.cancel(running)
            cells.join()


def listen(server: Server, path: str) -> None:
    if os.path.exists(path):                # renaming would take it away from the server that has it
        raise SystemExit(f"{path} exists already")
    with socket.socket(socket.AF_UNIX) as listener:
        # Under its name once it can be used: not before it listens, and only by this user.
        listener.bind(f"{path}.new")
        os.chmod(f"{path}.new", 0o600)
        listener.listen()
        os.rename(f"{path}.new", path)
        try:
            while True:
                client, _ = listener.accept()
                # An OSError: the client was stopped while we were answering, or has left a reply unread.
                with suppress(OSError), client, client.makefile("r", encoding="utf-8", errors="replace") as reader, \
                        client.makefile("w", encoding="utf-8") as writer:
                    server.serve(reader, writer)
        finally:
            os.unlink(path)


def connect(path: str) -> None:
    """Relay stdio to a listening server."""
    with socket.socket(socket.AF_UNIX) as channel:
        channel.connect(path)

        def send() -> None:
            for line in sys.stdin.buffer:
                channel.sendall(line)
            channel.shutdown(socket.SHUT_WR)

        threading.Thread(target=send, daemon=True).start()
        with channel.makefile("rb", buffering=0) as source:
            while data := source.read(65536):
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", metavar="SOCKET", help="keep one interpreter for successive clients")
    parser.add_argument("--connect", metavar="SOCKET", help="act as a client's server by relaying to a listening one")
    parser.add_argument("--rewind", type=Path, metavar="DIR", help="give cells a context.rewind(), and exchange cell "
                        "results, status lines and rewind requests in DIR with a host that carries the requests out")
    args = parser.parse_args()
    if args.connect:
        connect(args.connect)
        return
    with tempfile.TemporaryDirectory(prefix="python-mcp-") as directory:
        server = Server((args.rewind or Path(directory)).resolve(), bool(args.rewind))
        try:
            if args.listen:
                listen(server, args.listen)
            else:
                server.serve(sys.stdin, sys.stdout)
        except KeyboardInterrupt:  # how a listening server is stopped
            pass
        finally:
            server.close()


if __name__ == "__main__":
    main()
