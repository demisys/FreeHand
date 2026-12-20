"""A live Python namespace in a disposable child process. Like bash, not a sandbox."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO


MODES = ("off", "stateful", "stateless", "stateful-only", "stateless-only")
TOOL_FORMATS = ("function", "custom")


def lifetime(mode: str) -> str:
    return mode.removesuffix("-only") if mode in MODES else "off"


def python_only(mode: str) -> bool:
    return mode in ("stateful-only", "stateless-only")


@dataclass(frozen=True)
class BashResult:
    command: str
    returncode: int
    _store: Any
    _start: int
    _middle: int
    _end: int

    @property
    def stdout(self) -> str:
        return self._read(self._start, self._middle)

    @property
    def stderr(self) -> str:
        return self._read(self._middle, self._end)

    def _read(self, start: int, end: int) -> str:
        return os.pread(self._store.fileno(), end - start, start).decode("utf-8", errors="replace")

    def lines(self) -> list[str]:
        """Split stdout into lines without terminators."""
        return self.stdout.splitlines()

    def json(self) -> Any:
        """Parse stdout as JSON."""
        return json.loads(self.stdout)

    def check_returncode(self) -> None:
        if self.returncode:
            raise subprocess.CalledProcessError(self.returncode, self.command, self.stdout, self.stderr)

    def __repr__(self) -> str:
        parts = [s.rstrip("\n") for s in (self.stdout, self.stderr) if s]
        if self.returncode or not parts:
            parts.append(f"[bash exit {self.returncode}]")
        return "\n".join(parts)


class Bash:
    """Run bash(command, cwd=None, check=False) in the current interpreter's environment and process group."""

    def __init__(self) -> None:
        self.last: BashResult | None = None
        self._ref = ""
        self._history: dict[str, list[BashResult]] = {}
        # One private, anonymous file instead of retaining every output in RAM or persisting hidden data in logs.
        self._store = tempfile.TemporaryFile()
        self._lock = threading.Lock()

    def get(self, ref: str, index: int = -1) -> BashResult:
        """Get a previous result by tool reference, e.g. bash.get('35.1', 0). Defaults to that cell's last."""
        return self._history[ref][index]

    def __call__(self, command: str, *, cwd: str | Path | None = None, check: bool = False) -> BashResult:
        """Return stdout, stderr and returncode. With check=True, raise CalledProcessError on failure."""
        ref = self._ref
        shell = shutil.which("bash") or shutil.which("sh") or "bash"
        # Files avoid waiting for a background child to close a pipe. Stay in the worker group for cancellation.
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            proc = subprocess.run([shell, "-lc", command], cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
            # Concurrent commands can run in parallel; only appending their byte ranges must be serialized.
            with self._lock:
                start = self._store.tell()
                out.seek(0)
                shutil.copyfileobj(out, self._store)
                middle = self._store.tell()
                err.seek(0)
                shutil.copyfileobj(err, self._store)
                self._store.flush()
                result = BashResult(command, proc.returncode, self._store, start, middle, self._store.tell())
                self.last = result
                self._history.setdefault(ref, []).append(result)
        if check:
            result.check_returncode()
        return result


_STATUS = Path("/proc/self/status")


def _peak_bytes() -> int:
    if sys.platform.startswith("linux"):
        # ru_maxrss can include the parent's high-water mark from before exec. VmHWM cannot.
        try:
            with _STATUS.open("rb") as status:
                for line in status:
                    if line.startswith(b"VmHWM:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        return 0
    import resource  # not available to the host CLI on Windows; only the POSIX worker needs it
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def _execute(code: str, namespace: dict[str, Any], errors: TextIO, owner: int) -> int:
    try:
        tree = compile(code, "<python>", "exec", flags=ast.PyCF_ONLY_AST, dont_inherit=True)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = compile(ast.Expression(tree.body.pop().value), "<python>", "eval", dont_inherit=True)
        exec(compile(tree, "<python>", "exec", dont_inherit=True), namespace)
        if last is not None:
            value = eval(last, namespace)
            sys.displayhook(value)
            if isinstance(value, BashResult):
                return value.returncode
        return 0
    except BaseException as exc:  # SystemExit ends a cell, not the session
        if isinstance(exc, SystemExit):
            if exc.code is None or (isinstance(exc.code, int) and exc.code == 0):
                return 0
            if os.getpid() != owner and isinstance(exc.code, int):
                return exc.code & 255
        # Cell code may have closed or redirected stderr before raising.
        traceback.print_exception(type(exc), exc, exc.__traceback__.tb_next, file=errors)
        return 1


def _restore_stream(name: str, stream: TextIO, fd: int, target: int, aliases: weakref.WeakKeyDictionary) -> None:
    current = getattr(sys, name)
    setattr(sys, f"__{name}__", stream)
    rewrapped = False
    if current is not stream:
        with contextlib.suppress(Exception):  # A user-supplied stream may not implement flush.
            current.flush()
        with contextlib.suppress(ValueError, OSError, TypeError):
            if isinstance(current, io.TextIOWrapper) and current.fileno() == fd:
                # A logger may still own the rewrap. Keep its original buffer owner alive only as long as
                # the alias, and give the next cell an independent wrapper that the alias cannot close.
                aliases.setdefault(current, stream)
                rewrapped = True
        setattr(sys, name, stream)
        del current
    try:
        stream.flush()
        if not rewrapped:
            return
    except (ValueError, OSError):  # close() or detach() also affects sys.__stdout__ / sys.__stderr__.
        pass
    finally:
        # A cell can close the descriptor as well as the stream. Reopen it before wrapping it.
        os.dup2(target, fd)
    replacement = io.TextIOWrapper(io.FileIO(fd, "w", closefd=False), encoding="utf-8", write_through=True,
                                   errors="backslashreplace" if fd == 2 else "surrogateescape")
    setattr(sys, name, replacement)
    setattr(sys, f"__{name}__", replacement)


def _flush_aliases(aliases: weakref.WeakKeyDictionary) -> None:
    for stream in list(aliases):
        with contextlib.suppress(ValueError, OSError):
            stream.flush()


def _serve(channel: socket.socket, helpers: bool) -> None:
    # Match an interactive interpreter's imports, including `import __main__`, not the runner's globals.
    if not getattr(sys.flags, "safe_path", False) and sys.path and sys.path[0] == str(Path(__file__).parent):
        sys.path[0] = ""
    sys.argv = [""]
    main = types.ModuleType("__main__")
    sys.modules["__main__"] = main
    bash = None
    if helpers:
        # Prefer stdlib dependencies (not e.g. the project's difflib.py), even with the cwd on PYTHONPATH.
        paths = sys.path
        try:
            sys.path = [os.path.dirname(os.__file__), *paths]
            files = runpy.run_path(str(Path(__file__).with_name("filetools.py")))
        finally:
            sys.path = paths
        main.__dict__.update({name: files[name] for name in files["PYTHON_HELPERS"]})
        bash = main.bash = Bash()
    owner = os.getpid()
    context = None
    aliases = weakref.WeakKeyDictionary()

    def after_fork() -> None:
        # close-on-exec is not enough: a plain fork must not keep the channel alive if the parent dies.
        if channel.fileno() >= 0:
            os.close(channel.detach())

    channel.set_inheritable(False)
    os.register_at_fork(after_in_child=after_fork)
    with channel.makefile("rb") as requests, open(os.devnull, "wb") as idle:
        for request in requests:
            code, output, final, ref = json.loads(request)
            if bash is not None:
                bash._ref = ref
            if ref:
                if context is None:
                    # The workspace interpreter need not have Freehand installed or its runtime on sys.path.
                    context = runpy.run_path(os.environ["FREEHAND_CONTEXT"])["Context"]()
                    main.context = context
                os.environ["FREEHAND_TOOL_REF"] = ref
                context._start_cell(ref)
            # Redirect descriptors too: subprocesses and native extensions need not use sys.stdout.
            with open(output, "a", encoding="utf-8", errors="backslashreplace") as log:
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                stdout, stderr = sys.stdout, sys.stderr
                try:
                    rc = _execute(code, main.__dict__, log, owner)
                finally:
                    _flush_aliases(aliases)
                    # Stateless finalizers belong to this call. Idle stateful output belongs to no call.
                    target = log.fileno() if final else idle.fileno()
                    _restore_stream("stdout", stdout, 1, target, aliases)
                    _restore_stream("stderr", stderr, 2, target, aliases)
            if os.getpid() != owner:  # only the interpreter that received the request may reply or read another
                os._exit(rc)
            channel.sendall(f"{rc} {_peak_bytes()}\n".encode())
            if final:
                return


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
    except (ProcessLookupError, PermissionError):  # macOS can report EPERM for a zombie-only group
        pass
    channel.close()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=1)


class Worker:
    def __init__(self, cwd: str, env: dict[str, str], startup_output: Path | None = None,
                 helpers: bool = False):
        # A bundled desktop executable isn't a Python launcher. Prefer the workspace's python3 in both cases.
        # Relative PATH entries belong to the workspace, not to the process hosting the agent.
        path = env.get("PATH", os.defpath)
        python = None
        for directory in path.split(os.pathsep) if path else ():
            candidate = os.path.join(os.path.abspath(cwd), directory, "python3")
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                python = candidate
                break
        if not python and getattr(sys, "frozen", False):
            raise FileNotFoundError("python3 not found on PATH")
        # --collect-all ships source; a different Python version cannot run the bundle's bytecode.
        script = Path(__file__).with_suffix(".py").resolve(strict=True)
        self.channel, child = socket.socketpair()
        try:
            # A broken PATH shim or interpreter fails before the first cell can redirect stderr.
            with child, open(startup_output or os.devnull, "ab") as errors:
                self.proc = subprocess.Popen(
                    [python or sys.executable, "-u", "-X", "utf8", str(script), str(child.fileno()), str(int(helpers))],
                    cwd=cwd, env=env, start_new_session=True, pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
                )
        except BaseException:
            self.channel.close()
            raise
        self._finalize = weakref.finalize(self, _stop, self.proc, self.channel)

    def close(self) -> None:
        if not self._finalize.alive:
            return
        try:
            # EOF lets Python flush buffered files and run exit handlers. User threads can delay exit forever.
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                self.channel.shutdown(socket.SHUT_WR)
                self.proc.wait(timeout=1)
        finally:
            self._finalize()

    def execute(self, code: str, output: Path, timeout: float, *, final: bool = False,
                ref: str = "") -> Result:
        peak_bytes = 0
        try:
            deadline = time.monotonic() + timeout
            self.channel.settimeout(timeout)
            self.channel.sendall(json.dumps([code, str(output.absolute()), final, ref]).encode() + b"\n")
            self.channel.settimeout(max(0.001, deadline - time.monotonic()))
            with self.channel.makefile("rb") as replies:
                rc, peak_bytes = map(int, replies.readline(128).split())
            if final:
                # Buffered writes and exit handlers are part of this cell. Keep it cancellable until exit.
                status = self.proc.wait(timeout=max(0, deadline - time.monotonic()))
                self._finalize()
                if status:
                    return Result(status, peak_bytes, crashed=True)
            return Result(rc, peak_bytes)
        except (socket.timeout, subprocess.TimeoutExpired):
            self._finalize()
            return Result(self.proc.returncode or -signal.SIGKILL, peak_bytes, timed_out=True)
        except (OSError, ValueError):  # EOF, reset or malformed reply: never retry possibly side-effecting code
            self._finalize()
            return Result(self.proc.returncode or 1, crashed=True)
        except BaseException:
            self._finalize()
            raise


if __name__ == "__main__":
    if sys.version_info < (3, 9):
        sys.exit("Freehand needs Python 3.9 or later. Check python3 on PATH.")
    _serve(socket.socket(fileno=int(sys.argv[1])), sys.argv[2] == "1")
