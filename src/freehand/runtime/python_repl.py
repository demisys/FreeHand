"""A live Python namespace in a disposable child process. Like bash, not a sandbox."""
from __future__ import annotations

import ast
import atexit
import contextlib
import io
import json
import linecache
import os
import runpy
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator, TextIO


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
    timed_out: bool = False
    status_confirmed: bool = True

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
        if self.timed_out:
            status = f"exit {self.returncode}" if self.status_confirmed else "cleanup not confirmed"
            parts.append(f"[bash timed out, {status}]")
        elif self.returncode or not parts:
            parts.append(f"[bash exit {self.returncode}]")
        return "\n".join(parts)


class BashTimeoutExpired(subprocess.TimeoutExpired):
    def __init__(self, result: BashResult, timeout: float) -> None:
        super().__init__(result.command, timeout)
        self.result = result

    def __str__(self) -> str:
        cleanup = ("process group killed" if self.result.status_confirmed
                   else "cleanup not confirmed; command may still be running")
        return f"bash timed out after {self.timeout:.3g}s; {cleanup}, partial output in bash.last"


class Bash:
    """Run a login shell in the current interpreter's environment."""

    def __init__(self, jobs: Any) -> None:
        self._jobs = jobs
        self.last: BashResult | None = None
        self._ref = ""
        self._history: dict[str, list[BashResult]] = {}
        # One private, anonymous file instead of retaining every output in RAM or persisting hidden data in logs.
        self._store = tempfile.TemporaryFile()
        self._lock = threading.Lock()

    def get(self, ref: str, index: int = -1) -> BashResult:
        """Get a previous result by tool reference, e.g. bash.get('35.1', 0). Defaults to that cell's last."""
        return self._history[ref][index]

    def _save_output(self, source: BinaryIO) -> int:
        # A leftover or unconfirmed command may still be writing. Snapshot only the current
        # length, without moving the writer's shared file offset or chasing a growing file.
        fd = source.fileno()
        size = os.fstat(fd).st_size
        offset = 0
        while offset < size:
            chunk = os.pread(fd, min(size - offset, 65536), offset)
            if not chunk:
                break
            self._store.write(chunk)
            offset += len(chunk)
        return self._store.tell()

    def __call__(self, command: str, *, cwd: str | Path | None = None, check: bool = False,
                 timeout: float | None = None) -> BashResult:
        """Raise TimeoutExpired at the command or cell limit; check=True also raises on nonzero exit."""
        ref = self._ref
        # Files avoid waiting for a background child to close a pipe.
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            status, expired, confirmed = self._jobs._foreground(command, cwd, timeout, out, err)
            # Concurrent commands can run in parallel; only appending their byte ranges must be serialized.
            with self._lock:
                start = self._store.tell()
                middle = self._save_output(out)
                end = self._save_output(err)
                self._store.flush()
                result = BashResult(command, status, self._store, start, middle, end,
                                    timed_out=expired is not None, status_confirmed=confirmed)
                self.last = result
                self._history.setdefault(ref, []).append(result)
        if expired is not None:
            raise BashTimeoutExpired(result, expired)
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


def _execute(code: str, filename: str, namespace: dict[str, Any], errors: TextIO, owner: int) -> int:
    keep_source = False
    try:
        tree = compile(code, filename, "exec", flags=ast.PyCF_ONLY_AST, dont_inherit=True)
        # Functions can outlive their transcript entries. A None mtime keeps inspect's source in this worker.
        lines = io.StringIO(code, newline=None).readlines()
        linecache.cache[filename] = (len(code), None, lines, filename)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = compile(ast.Expression(tree.body.pop().value), filename, "eval", dont_inherit=True)
        body = compile(tree, filename, "exec", dont_inherit=True)
        # Only nested code needs source in later cells, including lambdas created by the final expression.
        keep_source = any(
            isinstance(const, types.CodeType)
            for part in (body, last) if part is not None
            for const in part.co_consts
        )
        exec(body, namespace)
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
    finally:
        if not keep_source:
            linecache.cache.pop(filename, None)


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


# A separate, append-only file lets reapers report completions between cells without blocking on a
# socket buffer or mixing arbitrary command text into harness notes. Both ends use the same wire layout.
_COMPLETION = struct.Struct("!Iid")


def _cell_clock() -> float:
    # Deadlines cross processes. On macOS, Python 3.9's time.monotonic() has a process-local origin.
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def _serve(channel: socket.socket, helpers: bool, events_fd: int, reports: bool) -> None:
    # Match an interactive interpreter's imports, including `import __main__`, not the runner's globals.
    if not getattr(sys.flags, "safe_path", False) and sys.path and sys.path[0] == str(Path(__file__).parent):
        sys.path[0] = ""
    sys.argv = [""]
    main = types.ModuleType("__main__")
    sys.modules["__main__"] = main
    bash = jobs = None
    if helpers:
        # Prefer stdlib dependencies (not e.g. the project's difflib.py), even with the cwd on PYTHONPATH.
        paths = sys.path
        try:
            sys.path = [os.path.dirname(os.__file__), *paths]
            files = runpy.run_path(str(Path(__file__).with_name("filetools.py")))
            offset = 0

            def notify(number: int, status: int, elapsed: float) -> None:
                nonlocal offset
                if events_fd >= 0 and os.getpid() == owner:  # A fork's registry doesn't belong to the live session.
                    # Overwrite a short write on the next attempt; the reader ignores incomplete records.
                    record = _COMPLETION.pack(number, status, elapsed)
                    if os.pwrite(events_fd, record, offset) == len(record):
                        offset += len(record)

            jobs = runpy.run_path(str(Path(__file__).with_name("background.py")))["Background"](notify)
            if events_fd >= 0:
                os.set_inheritable(events_fd, False)
                main.background = jobs
            else:
                # Stateless user threads and exit handlers may still call bash() after the body.
                atexit.register(jobs._close)
        finally:
            sys.path = paths
        main.__dict__.update({name: files[name] for name in files["PYTHON_HELPERS"]})
        bash = main.bash = Bash(jobs)
    owner = os.getpid()
    context = None
    aliases = weakref.WeakKeyDictionary()

    reply_lock = threading.Lock()

    def reply(message: Any) -> None:
        # A signal handler may raise after sending only part of an edit. A record separator lets the
        # reader resynchronize; repeating a path update is harmless. Don't swallow the user's exception.
        frame = b"\x1e" + json.dumps(message).encode() + b"\n"
        with reply_lock:
            try:
                channel.sendall(frame)
            except BaseException:
                channel.sendall(frame)
                raise

    def complete() -> None:
        # A queued reply can outlive the deadline while the parent is descheduled.
        if os.getpid() == owner:
            reply([rc, _peak_bytes(), _cell_clock()])

    def after_fork() -> None:
        # close-on-exec is not enough: a plain fork must not keep the channel alive if the parent dies.
        if channel.fileno() >= 0:
            os.close(channel.detach())

    channel.set_inheritable(False)
    os.register_at_fork(after_in_child=after_fork)
    with channel.makefile("rb") as requests, open(os.devnull, "wb") as idle:
        for number, request in enumerate(requests, 1):
            code, output, final, ref, deadline = json.loads(request)
            if bash is not None:
                jobs._start_cell(deadline - _cell_clock())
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
                    with contextlib.ExitStack() as cell:
                        if reports and final:
                            # After joins, user exit handlers and the collector, send the final completion time.
                            atexit.register(complete)
                        if reports and helpers:
                            cell.enter_context(files["collect_edits"](reply))
                            if final:
                                atexit.register(cell.pop_all().close)
                        rc = _execute(code, f"<python-{number}>", main.__dict__, log, owner)
                finally:
                    _flush_aliases(aliases)
                    # Stateless finalizers belong to this call. Idle stateful output belongs to no call.
                    target = log.fileno() if final else idle.fileno()
                    _restore_stream("stdout", stdout, 1, target, aliases)
                    _restore_stream("stderr", stderr, 2, target, aliases)
            if os.getpid() != owner:  # only the interpreter that received the request may reply or read another
                os._exit(rc)
            if reports:
                complete()  # Preserve the body result, even if shutdown hangs.
            else:
                # A still-running pre-edit-report agent can launch this script after an in-place update.
                channel.sendall(f"{rc} {_peak_bytes()}\n".encode())
            if final:
                return
            if jobs is not None:
                jobs._end_cell()
    if jobs is not None:
        jobs._close()


class InterruptHold:
    """Delay Ctrl+C over a few steps that must not come apart. Only the main thread ever sees one."""

    def __init__(self) -> None:
        self._handler: Any = None
        self._pending: tuple | None = None

    def hold(self) -> None:
        handler = signal.getsignal(signal.SIGINT)
        if self._handler is None and callable(handler) and threading.current_thread() is threading.main_thread():
            self._handler = handler
            signal.signal(signal.SIGINT, self._wait)

    def _wait(self, *args: Any) -> None:
        self._pending = args

    def release(self) -> None:
        handler, self._handler = self._handler, None
        if handler is not None:
            signal.signal(signal.SIGINT, handler)
            pending, self._pending = self._pending, None
            if pending:
                handler(*pending)

    def __enter__(self) -> None:
        self.hold()

    def __exit__(self, *exc: Any) -> None:
        self.release()


@dataclass
class Result:
    exit_code: int
    peak_bytes: int = 0
    timed_out: bool = False
    crashed: bool = False
    edits: list[dict[str, Any]] = field(default_factory=list)
    edits_truncated: bool = False


def _kill(proc: subprocess.Popen) -> None:
    # Kill descendants even if the interpreter itself crashed or exited with os._exit().
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):  # macOS can report EPERM for a zombie-only group
        pass
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=1)


def _stop(proc: subprocess.Popen, channel: socket.socket, events: io.BufferedRandom | None) -> None:
    _kill(proc)
    channel.close()
    if events is not None:
        events.close()


class Worker:
    def __init__(self, cwd: str, env: dict[str, str], startup_output: Path | None = None,
                 helpers: bool = False, background: bool = False):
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
        self._events = None
        self._offset = 0
        self._received = bytearray()  # from the first reply that execute() hasn't completely processed
        try:
            # A broken PATH shim or interpreter fails before the first cell can redirect stderr.
            with child, open(startup_output or os.devnull, "ab") as errors:
                fds = (child.fileno(),)
                if background:
                    self._events = tempfile.TemporaryFile()
                    fds += (self._events.fileno(),)
                self.proc = subprocess.Popen(
                    [python or sys.executable, "-u", "-X", "utf8", str(script), str(child.fileno()),
                     str(int(helpers)), str(self._events.fileno() if self._events else -1), "--edit-reports"],
                    cwd=cwd, env=env, start_new_session=True, pass_fds=fds,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
                )
        except BaseException:
            self.channel.close()
            if self._events is not None:
                self._events.close()
            raise
        self._finalize = weakref.finalize(self, _stop, self.proc, self.channel, self._events)

    def completions(self) -> list[str]:
        if self._events is None or self._events.closed:
            return []
        # Bound a burst of notices per flush; any remainder waits for the next one.
        data = os.pread(self._events.fileno(), 128 * _COMPLETION.size, self._offset)
        count = len(data) - len(data) % _COMPLETION.size
        self._offset += count
        return [f"[harness] [background {number}] exit {status}, {elapsed:.1f}s"
                for number, status, elapsed in _COMPLETION.iter_unpack(data[:count])]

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

    def _replies(self, deadline: float) -> Iterator[Any]:
        """Decoded replies. Ctrl+C at any point leaves the unprocessed ones to the next call; one can come twice."""
        received = self._received
        limit = 2_000_000
        # The parent can be descheduled across the deadline with the completion already in the socket.
        # Drain queued bytes non-blockingly, but never let a continuous publisher prolong the cell.
        budget = limit
        while True:
            while True:
                end = received.find(b"\n")
                if (end if end >= 0 else len(received)) > limit:
                    raise ValueError("oversized Python reply")
                if end < 0:
                    break
                # An interrupted send leaves an incomplete prefix.
                yield json.loads(received[:end].rpartition(b"\x1e")[2])
                del received[:end + 1]
            if not budget:
                raise socket.timeout()
            remaining = deadline - _cell_clock()
            drain = remaining <= 0 or self.proc.poll() is not None
            # A descendant can keep a duplicate descriptor open even after the interpreter exits.
            self.channel.settimeout(0 if drain else min(remaining, .1))
            try:
                # Wait without taking anything: an interrupt could otherwise lose what recv() returns.
                if not self.channel.recv(1, socket.MSG_PEEK):
                    return
            except socket.timeout:
                continue
            except BlockingIOError:
                if self.proc.poll() is not None:
                    return
                raise socket.timeout() from None
            with InterruptHold():
                data = self.channel.recv(min(budget, 65536))
                received += data
            if drain:
                budget -= len(data)

    def execute(self, code: str, output: Path, timeout: float, *, final: bool = False,
                ref: str = "", report: dict[str, Any] | None = None) -> Result:
        """If provided, report receives confirmed edits even if Ctrl+C interrupts the parent."""
        result = Result(0)
        edits: dict[str, dict[str, Any]] = {}
        completions = 0
        self._received.clear()

        def publish() -> None:
            result.edits = list(edits.values())
            if report is not None:
                for key, value in (("edits", result.edits), ("edits_truncated", result.edits_truncated)):
                    if value:
                        report[key] = value
                    else:
                        report.pop(key, None)

        def receive(until: float) -> float | None:
            nonlocal completions
            finished_at = None
            for reply in self._replies(until):
                if isinstance(reply, list):
                    result.exit_code, result.peak_bytes, finished_at = reply
                    completions += 1
                    if not final:
                        break
                elif isinstance(reply, dict):
                    for key in reply["removed"]:
                        edits.pop(key, None)
                    for edit in reply["edits"]:
                        edits[edit["path"]] = edit
                    result.edits_truncated = reply["edits_truncated"]
                    publish()  # as they come, so that no later interrupt can lose them
                else:
                    raise ValueError("invalid Python reply")
            return finished_at

        try:
            deadline = _cell_clock() + timeout
            self.channel.settimeout(timeout)
            request = [code, str(output.absolute()), final, ref, deadline]
            self.channel.sendall(json.dumps(request).encode() + b"\n")
            try:
                finished_at = receive(deadline)
            except KeyboardInterrupt:
                # A completed helper may still be queued. Stop first: it can also complete while we read.
                with InterruptHold():
                    _kill(self.proc)
                    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                        receive(0)
                raise
            if finished_at is None:
                raise ValueError("missing Python reply")
            if finished_at > deadline:
                raise socket.timeout()
            if final:
                # Buffered writes and exit handlers are part of this cell. Keep it cancellable until exit.
                # What Python runs even later (e.g. a global's __del__) can only time out while we wait:
                # nothing reports when it ended if this process was suspended meanwhile.
                status = self.proc.wait(timeout=max(0, deadline - _cell_clock()))
                self._finalize()
                if status:
                    result.exit_code, result.crashed = status, True
                elif completions < 2 and _cell_clock() > deadline:
                    # An exit handler skipped the rest with os._exit(), at a time we can't tell anymore.
                    raise socket.timeout()
        except (socket.timeout, subprocess.TimeoutExpired):
            self._finalize()
            result.exit_code, result.timed_out = self.proc.returncode or -signal.SIGKILL, True
        except (OSError, ValueError, KeyError, TypeError):  # never retry possibly side-effecting code
            self._finalize()
            result.exit_code, result.crashed = self.proc.returncode or 1, True
        except BaseException:
            self._finalize()
            raise
        return result


if __name__ == "__main__":
    if sys.version_info < (3, 9):
        sys.exit("Freehand needs Python 3.9 or later. Check python3 on PATH.")
    _serve(socket.socket(fileno=int(sys.argv[1])), sys.argv[2] == "1", int(sys.argv[3]),
           "--edit-reports" in sys.argv[4:])
