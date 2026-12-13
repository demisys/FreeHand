"""A live Python namespace in a disposable child process. Like bash, not a sandbox."""
from __future__ import annotations

import ast
import io
import json
import os
import resource
import signal
import shutil
import socket
import subprocess
import sys
import time
import traceback
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO


def _execute(code: str, namespace: dict[str, Any], errors: TextIO) -> int:
    try:
        tree = compile(code, "<python>", "exec", flags=ast.PyCF_ONLY_AST, dont_inherit=True)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = compile(ast.Expression(tree.body.pop().value), "<python>", "eval", dont_inherit=True)
        exec(compile(tree, "<python>", "exec", dont_inherit=True), namespace)
        if last is not None:
            sys.displayhook(eval(last, namespace))
        return 0
    except BaseException as exc:  # even SystemExit is a cell error, not a request to end the session
        # Cell code may have closed or redirected stderr before raising.
        traceback.print_exception(type(exc), exc, exc.__traceback__.tb_next, file=errors)
        return 1


def _restore_stream(stream: TextIO, fd: int, idle_fd: int) -> TextIO:
    try:
        stream.flush()
        return stream
    except (ValueError, OSError):  # close() or detach() also affects sys.__stdout__ / sys.__stderr__.
        pass
    finally:
        # Detach completed output from background writers and reopen a closed fd before wrapping it.
        os.dup2(idle_fd, fd)
    return io.TextIOWrapper(io.FileIO(fd, "w", closefd=False), encoding="utf-8", write_through=True,
                            errors="backslashreplace" if fd == 2 else "strict")


def _serve(channel: socket.socket) -> None:
    # Match an interactive interpreter's imports, including `import __main__`, not the runner's globals.
    if not getattr(sys.flags, "safe_path", False) and sys.path and sys.path[0] == str(Path(__file__).parent):
        sys.path[0] = ""
    sys.argv = [""]
    main = types.ModuleType("__main__")
    sys.modules["__main__"] = main
    channel.set_inheritable(False)
    with channel.makefile("rb") as requests, open(os.devnull, "wb") as idle:
        for request in requests:
            code, output = json.loads(request)
            # Redirect descriptors too: subprocesses and native extensions need not use sys.stdout.
            with open(output, "a", encoding="utf-8", errors="backslashreplace") as log:
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                stdout, stderr = sys.stdout, sys.stderr
                try:
                    rc = _execute(code, main.__dict__, log)
                finally:
                    sys.stdout = sys.__stdout__ = _restore_stream(stdout, 1, idle.fileno())
                    sys.stderr = sys.__stderr__ = _restore_stream(stderr, 2, idle.fileno())
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = rss if sys.platform == "darwin" else rss * 1024
            channel.sendall(f"{rc} {peak}\n".encode())


@dataclass
class Result:
    exit_code: int
    peak_bytes: int = 0
    timed_out: bool = False
    crashed: bool = False


def _stop(proc: subprocess.Popen, channel: socket.socket) -> None:
    # Kill descendants even if the interpreter itself crashed or exited with os._exit().
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    channel.close()
    proc.wait()


class Worker:
    def __init__(self, cwd: str, env: dict[str, str]):
        # A bundled desktop executable isn't a Python launcher. Prefer the workspace's python3 in both cases.
        python = shutil.which("python3", path=env.get("PATH", os.defpath))
        if not python and getattr(sys, "frozen", False):
            raise FileNotFoundError("python3 not found on PATH")
        # --collect-all ships source; a different Python version cannot run the bundle's bytecode.
        script = Path(__file__).with_suffix(".py").resolve(strict=True)
        self.channel, child = socket.socketpair()
        with child:
            try:
                self.proc = subprocess.Popen(
                    [python or sys.executable, "-u", "-X", "utf8", str(script), str(child.fileno())],
                    cwd=cwd, env=env, start_new_session=True, pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except BaseException:
                self.channel.close()
                raise
        self._finalize = weakref.finalize(self, _stop, self.proc, self.channel)

    def close(self) -> None:
        self._finalize()

    def execute(self, code: str, output: Path, timeout: float) -> Result:
        try:
            deadline = time.monotonic() + timeout
            self.channel.settimeout(timeout)
            self.channel.sendall(json.dumps([code, str(output.absolute())]).encode() + b"\n")
            self.channel.settimeout(max(0.001, deadline - time.monotonic()))
            with self.channel.makefile("rb") as replies:
                rc, peak = replies.readline(128).split()
            return Result(int(rc), int(peak))
        except socket.timeout:
            self.close()
            return Result(self.proc.returncode, timed_out=True)
        except (OSError, ValueError):  # EOF, reset or malformed reply: never retry possibly side-effecting code
            self.close()
            return Result(self.proc.returncode or 1, crashed=True)
        except BaseException:
            self.close()
            raise


if __name__ == "__main__":
    _serve(socket.socket(fileno=int(sys.argv[1])))
