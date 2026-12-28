"""Foreground and background shell commands owned by one live Python interpreter."""
from __future__ import annotations

import codecs
import contextlib
import os
import re
import select
import selectors
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import BinaryIO, Callable


_HISTORY = 1024 * 1024
_CHUNK = 16 * 1024
_DEADLINE = struct.Struct("!d")
_STATUS = struct.Struct("!Bid")  # State, exit code or errno, and exit time (child) or deadline (supervisor).
_EXITED, _LEFTOVERS, _TIMED_OUT, _LAUNCH_FAILED, _UNCONFIRMED = range(5)
_LOST_SUPERVISOR = "lost bash supervisor; command status unknown, changes may have occurred"


def _clock() -> float:
    # Deadlines cross processes; time.monotonic() is process-local on macOS with Python 3.9.
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def _read_exact(fd: int, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = os.read(fd, size - len(data))
        if not chunk:
            raise RuntimeError(_LOST_SUPERVISOR)
        data.extend(chunk)
    return bytes(data)


def _monitor_shell(command: list[str], writer: int) -> None:
    # Only this expendable parent joins the shell's group. The supervisor must survive even
    # an immediate `kill -STOP 0` or `kill -KILL "$PPID"` while Popen is still returning.
    try:
        with open(os.devnull, "rb") as empty:
            os.dup2(empty.fileno(), 0)
        os.setpgid(0, 0)
        if sys.platform == "linux":
            # Container init may never reap orphans. A zombie alone keeps killpg(group, 0) succeeding.
            with contextlib.suppress(ImportError, AttributeError, OSError):
                import ctypes
                ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
        try:
            child = subprocess.Popen(command)
        except OSError as exc:
            os.write(writer, _STATUS.pack(_LAUNCH_FAILED, exc.errno, _clock()))
            return
        os.setpgid(0, os.getsid(0))
        # Don't keep large output files alive just because a detached child is still running.
        os.close(1)
        os.close(2)
        # Reap adopted orphans both before and after reporting the shell. The shell itself
        # may be waiting for an orphan to disappear, and can't waitpid it directly.
        with contextlib.suppress(ChildProcessError):
            while True:
                pid, status = os.waitpid(-1, 0)
                if pid == child.pid:
                    os.write(writer, _STATUS.pack(_EXITED, os.waitstatus_to_exitcode(status), _clock()))
    finally:
        os._exit(0)


def _group_exists(group: int) -> bool:
    # The monitor has left the group, but its unreaped PID still pins the group ID against reuse.
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # macOS can report EPERM for a zombie-only group.
        pass
    return True


def _stop_group(group: int, reader: int) -> None:
    # The monitor may not have created the group yet. Stop it first and let an in-flight
    # fork finish (the report pipe is close-on-exec) before signalling the entire group.
    with contextlib.suppress(ProcessLookupError):
        os.kill(group, signal.SIGKILL)
    while select.select([reader], [], [], .2)[0] and os.read(reader, _STATUS.size):
        pass
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, signal.SIGKILL)


def _latest_deadline() -> float:
    # More than one cell boundary (or a disconnect) may have queued during startup.
    while True:
        deadline, = _DEADLINE.unpack(_read_exact(0, _DEADLINE.size))
        if not select.select([0], [], [], 0)[0]:
            return deadline


def _wait_shell(reader: int, deadline: float) -> tuple[int, int, float]:
    while True:
        ready, _, _ = select.select([0, reader], [], [], max(0, min(3600, deadline - _clock())))
        if 0 in ready:  # The worker changed cells, or went away.
            deadline = _latest_deadline()
        if reader in ready:
            state, status, finished = _STATUS.unpack(_read_exact(reader, _STATUS.size))
            if finished <= deadline:
                return state, status, deadline
        if _clock() >= deadline:
            return _TIMED_OUT, -signal.SIGKILL, deadline


def _supervise_foreground(shell: str, size: int, source: int) -> None:
    command = os.fsdecode(_read_exact(source, size))
    if source:
        os.close(source)
    # An ignored SIGCHLD would silently reap the monitor and allow its PID to be reused.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    deadline = _latest_deadline()
    if _clock() >= deadline:
        os.write(0, _STATUS.pack(_TIMED_OUT, -signal.SIGKILL, deadline))
        return
    reader, writer = os.pipe()
    group = os.fork()
    if not group:
        os.close(reader)
        _monitor_shell([shell, "-lc", command], writer)
    try:
        os.close(writer)
        os.close(1)
        os.close(2)
        try:
            state, status, deadline = _wait_shell(reader, deadline)
            if state == _EXITED and _group_exists(group):
                # bash("server &") returns immediately, but the server still belongs to this worker.
                os.write(0, _STATUS.pack(_LEFTOVERS, status, deadline))
                while _group_exists(group):
                    if select.select([0], [], [], 1)[0] and not os.read(0, 4096):
                        break
                return
        finally:
            _stop_group(group, reader)
        os.write(0, _STATUS.pack(state, status, deadline))
    finally:
        os.waitpid(group, 0)


def _supervise(args: list[str], foreground: bool) -> None:
    if os.getsid(0) != os.getpid():
        raise RuntimeError("shell supervisor needs a private session")

    # Commands may signal their entire group on shutdown. A handler (unlike SIG_IGN) resets
    # on exec, so the shell still gets the normal signal dispositions.
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):
        if signal.getsignal(sig) != signal.SIG_IGN:
            signal.signal(sig, lambda *_: None)

    if foreground:
        try:
            # A worker started before an in-place update can still send the command on fd 0.
            _supervise_foreground(args[0], int(args[1]), int(args[2]) if len(args) > 2 else 0)
        finally:
            os._exit(0)  # Only the shell's output belongs in the result.

    def stop() -> None:
        try:
            os.killpg(os.getpid(), signal.SIGKILL)
        finally:
            os._exit(0)

    def on_disconnect() -> None:
        try:
            os.read(0, 1)
        finally:
            stop()

    threading.Thread(target=on_disconnect, daemon=True).start()
    child = subprocess.Popen(args, stdin=subprocess.DEVNULL)
    try:
        os.close(1)
        os.close(2)
        os.write(0, str(child.wait()).encode("ascii"))
    finally:
        stop()


def _shell(cwd: str | Path | None) -> str:
    # Popen searches PATH after changing directory. Check first so a missing shell doesn't register a task.
    if cwd is not None:
        cwd = os.fsdecode(cwd)
    directories = os.get_exec_path()
    for name in ("bash", "sh"):
        for directory in directories:
            candidate = os.path.join(directory, name)
            path = os.path.join(cwd or ".", candidate)
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return candidate
    raise FileNotFoundError("neither bash nor sh found on PATH")


class Task:
    def __init__(self, owner: Background, command: str, cwd: str | Path | None):
        self._owner = owner
        self._owner_pid = os.getpid()
        self.id: int
        self.command = command
        self.returncode: int | None = None
        self._reported = False
        self._started = time.monotonic()
        self._finished: float | None = None
        self._log = bytearray()
        self._eof = False
        self._log_lock = threading.Lock()
        self._searches: dict[threading.Event, tuple[re.Pattern[bytes], int]] = {}
        self._base = self._cursor = 0
        args = ["--supervise", _shell(cwd), "-lc", command]
        self._proc, self._control = owner._launch(args, cwd, subprocess.PIPE, subprocess.STDOUT)

    def _check_owner(self) -> None:
        if self._owner_pid != os.getpid():
            raise RuntimeError("background task belongs to another process")

    def _cancel(self) -> None:
        with contextlib.suppress(OSError):  # Already done, or the shell exited as we stopped it.
            self._control.shutdown(socket.SHUT_WR)

    def stop(self) -> int | None:
        """Kill this task's process group, then wait for its status within the cell budget."""
        self._check_owner()
        self._cancel()
        return self.wait()

    def _capture(self) -> None:
        # A server can log indefinitely. Bound both retention and the work of each read, even for one huge line.
        with self._proc.stdout as output, selectors.DefaultSelector() as events:
            events.register(output, selectors.EVENT_READ)
            events.register(self._control, selectors.EVENT_READ)
            remaining = _HISTORY
            done = False
            while remaining:
                # At shell exit, drain buffered data but never wait on a detached writer.
                ready = events.select(0 if done else None)
                if not ready:
                    return
                if any(key.fileobj is self._control for key, _ in ready):
                    events.unregister(self._control)
                    done = True
                    continue
                data = os.read(output.fileno(), 65536)
                if not data:
                    return
                if done:
                    remaining -= min(remaining, len(data))
                self._append(data)

    def _append(self, data: bytes) -> None:
        with self._log_lock:
            previous = len(self._log)
            self._log.extend(data)
            # Match across writes, before a burst can evict the text and before waking the caller.
            for event, (pattern, overlap) in list(self._searches.items()):
                if pattern.search(self._log, max(0, previous - overlap)):
                    del self._searches[event]
                    event.set()
            if len(self._log) > _HISTORY:
                cut = self._boundary(len(self._log) - _HISTORY)
                self._base += cut
                del self._log[:cut]

    def _boundary(self, start: int) -> int:
        # Skip a valid codepoint split by a byte limit; keep malformed bytes for replacement decoding.
        pos = start
        while pos > 0 and start - pos < 3 and 0x80 <= self._log[pos] < 0xc0:
            pos -= 1
        if pos == start:
            return start
        char = self._log[pos:pos + 4].decode("utf-8", "surrogateescape")[0]
        return max(start, pos + len(char.encode("utf-8", "surrogateescape")))

    def read(self) -> str:
        """Read up to 16 KiB of new output, marking any unread data evicted from the 1 MiB buffer."""
        self._check_owner()
        with self._log_lock:
            skipped = self._base - self._cursor
            start = max(0, -skipped)
            data = self._log[start:start + _CHUNK]
            # Keep a partial UTF-8 character for the next call instead of emitting replacement characters.
            final = self._eof and start + len(data) == len(self._log)
            text, used = codecs.utf_8_decode(data, "replace", final)
            self._cursor = self._base + start + used
            return (f"[{skipped} bytes skipped]\n" if skipped > 0 else "") + text

    def tail(self, lines: int = 20) -> str:
        """Return up to the last `lines` lines within the most recent 16 KiB, without advancing read()."""
        self._check_owner()
        if not isinstance(lines, int) or lines < 0:
            raise ValueError("lines must be a non-negative integer")
        if not lines:
            return ""
        with self._log_lock:
            start = self._boundary(len(self._log) - _CHUNK) if len(self._log) > _CHUNK else 0
            text, _ = codecs.utf_8_decode(self._log[start:], "replace", self._eof)
        return "".join(text.splitlines(keepends=True)[-lines:])

    def wait_for(self, text: str, timeout: float = 30) -> bool:
        """Look for literal UTF-8 text in retained and new output, without consuming it or collecting the task."""
        self._check_owner()
        if not isinstance(text, str) or not text:
            raise ValueError("text must be a non-empty string")
        needle = text.encode("utf-8")
        if len(needle) > _CHUNK:
            raise ValueError("text exceeds 16 KiB")
        # bytes.find can take quadratic time on Python 3.9. A literal pattern uses a prefix table.
        pattern = re.compile(re.escape(needle))
        event = threading.Event()
        with self._log_lock:
            seconds = self._owner._timeout(timeout)
            if pattern.search(self._log):
                return True
            if self._eof or not seconds:
                return False
            self._searches[event] = (pattern, len(needle) - 1)
        try:
            event.wait(seconds)
        finally:
            with self._log_lock:
                matched = self._searches.pop(event, None) is None
        return matched

    @property
    def elapsed(self) -> float:
        return (self._finished or time.monotonic()) - self._started

    def wait(self, timeout: float = 30) -> int | None:
        """Return the exit code or None on timeout. Collect this completion from wait_any."""
        self._check_owner()
        owner = self._owner
        with owner._changed:
            # Let the notice reach the next model call, but never hide a known status at the deadline.
            owner._changed.wait_for(lambda: self._reported, owner._timeout(timeout))
            owner._collect(self)
            return self.returncode

    def __repr__(self) -> str:
        status = "running" if self.returncode is None else f"exit {self.returncode}"
        return f"[background {self.id}] {status}, {self.elapsed:.1f}s"


class Background:
    def __init__(self, notify: Callable[[int, int, float], None]) -> None:
        self._notify = notify
        self._deadline = self._bash_deadline = float("inf")
        self._reset_registry()
        # A concurrent raw fork must see either a registered socket or no socket at all.
        self._fork_lock = threading.Lock()
        os.register_at_fork(before=self._fork_lock.acquire, after_in_parent=self._fork_lock.release,
                            after_in_child=self._after_fork)

    def _reset_registry(self) -> None:
        # Track both socket ends during launch; only the worker's end outlives Popen.
        self._controls: dict[socket.socket, subprocess.Popen | None] = {}
        self._limits: dict[socket.socket, float] = {}
        self._tasks: dict[int, Task] = {}
        self._changed = threading.Condition()
        self._publish = threading.Lock()
        self._ready: dict[Task, None] = {}
        self._running = 0

    def _after_fork(self) -> None:
        # A raw fork must neither keep the parent's jobs alive nor cancel them.
        for control in self._controls:
            control.close()
        self._fork_lock.release()
        # The parent's reapers don't survive fork, and may have held either registry lock.
        self._reset_registry()

    def _close_control(self, control: socket.socket) -> None:
        with self._fork_lock:
            self._limits.pop(control, None)
            self._controls.pop(control, None)
            control.close()

    def _close(self) -> None:
        # On orderly reset, finish group cleanup before handing the workspace back to the caller.
        with self._fork_lock:
            active = [(control, proc) for control, proc in self._controls.items() if proc is not None]
        for control, _ in active:
            with contextlib.suppress(OSError):
                control.shutdown(socket.SHUT_WR)
        for _, proc in active:
            proc.wait()

    def _launch(self, args: list[str], cwd: str | Path | None, stdout: BinaryIO | int,
                stderr: BinaryIO | int, *, limit: float | None = None,
                pass_fds: tuple[int, ...] = ()) -> tuple[subprocess.Popen, socket.socket]:
        with self._fork_lock:
            control, child = socket.socketpair()
            self._controls[control] = self._controls[child] = None
        try:
            # The supervisor must block on disconnect even if the cell set a default socket timeout.
            child.setblocking(True)
            control.setblocking(False)
            if limit is not None:
                # Queue the initial deadline before launch, atomically with respect to cell changes.
                with self._fork_lock:
                    control.sendall(_DEADLINE.pack(min(limit, self._bash_deadline)))
                    self._limits[control] = limit
            proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-X", "utf8", __file__, *args],
                cwd=cwd, start_new_session=True, stdin=child, stdout=stdout, stderr=stderr, pass_fds=pass_fds,
            )
            with self._fork_lock:
                self._controls[control] = proc
            return proc, control
        except BaseException:
            self._close_control(control)
            raise
        finally:
            self._close_control(child)

    def _update_deadline(self, control: socket.socket, limit: float) -> None:
        # Nonblocking: never stall a cell change or let the command continue on a stale deadline.
        try:
            control.sendall(_DEADLINE.pack(min(limit, self._bash_deadline)))
        except OSError:
            with contextlib.suppress(OSError):
                control.shutdown(socket.SHUT_WR)

    def _set_bash_deadline(self, deadline: float) -> None:
        # A user thread can run a command across cells. Only the cell deadline changes.
        with self._fork_lock:
            self._bash_deadline = deadline
            for control, limit in self._limits.items():
                self._update_deadline(control, limit)

    def _start_cell(self, remaining: float) -> None:
        self._deadline = time.monotonic() + remaining - 0.5
        # Long test runs can also need time to save partial output.
        self._set_bash_deadline(_clock() + remaining - min(2.0, max(0.5, remaining * .01)))

    def _end_cell(self) -> None:
        self._set_bash_deadline(float("inf"))

    def _reap_group(self, proc: subprocess.Popen, control: socket.socket) -> None:
        try:
            proc.wait()
        finally:
            self._close_control(control)

    def _wait_foreground(self, proc: subprocess.Popen, control: socket.socket, limit: float) -> tuple[int, int, float]:
        # A stalled supervisor mustn't cost the worker its hard deadline. Poll directly:
        # selectors can swallow InterruptedError raised by a user signal handler.
        ready = select.poll()
        ready.register(control, select.POLLIN)
        while True:
            deadline = min(limit, self._bash_deadline)  # A thread can span multiple cells.
            remaining = deadline - _clock()
            if remaining <= 0:
                # A resumed select() can still have much of its original timeout left. Wake
                # it with the latest deadline so it can check for a timely exit before killing.
                proc.send_signal(signal.SIGCONT)
                with self._fork_lock:
                    self._update_deadline(control, limit)
                wait_ms = 200  # Allow a final reply, leaving most of the hard deadline margin.
            else:
                wait_ms = int(min(200, remaining * 1000 + 1))
            if ready.poll(wait_ms):
                try:
                    return _STATUS.unpack(_read_exact(control.fileno(), _STATUS.size))
                except ConnectionResetError as exc:  # Died with an unread deadline.
                    raise RuntimeError(_LOST_SUPERVISOR) from exc
            if remaining <= 0 and deadline == min(limit, self._bash_deadline):
                return _UNCONFIRMED, -signal.SIGKILL, deadline

    def _foreground(self, command: str, cwd: str | Path | None, timeout: float | None,
                    stdout: BinaryIO, stderr: BinaryIO) -> tuple[int, float | None, bool]:
        """Return the status, effective timeout if expired, and whether the supervisor replied."""
        if timeout is not None and not 0 < timeout <= threading.TIMEOUT_MAX:
            raise ValueError("timeout must be a finite, positive number of seconds within TIMEOUT_MAX")
        start = _clock()
        if start >= self._bash_deadline:
            raise subprocess.TimeoutExpired(command, 0)
        limit = start + timeout if timeout is not None else float("inf")
        shell = _shell(cwd)
        data = os.fsencode(command)
        if b"\0" in data:
            raise ValueError("embedded null byte")
        # Keep command text out of supervisor argv (pgrep -f / pkill -f). A private file
        # also avoids blocking on a full socket before the supervisor even starts reading.
        with tempfile.TemporaryFile() as source:
            source.write(data)
            source.seek(0)
            args = ["--foreground", shell, str(len(data)), str(source.fileno())]
            proc, control = self._launch(args, cwd, stdout, stderr, limit=limit, pass_fds=(source.fileno(),))
        handed_off = False
        try:
            state, status, deadline = self._wait_foreground(proc, control, limit)
            if state == _LAUNCH_FAILED:
                raise OSError(status, os.strerror(status), shell)
            if state in (_LEFTOVERS, _UNCONFIRMED):
                with self._fork_lock:
                    del self._limits[control]
                if state == _UNCONFIRMED:
                    # Disconnect now so the supervisor stops the group as soon as it runs again.
                    with contextlib.suppress(OSError):
                        control.shutdown(socket.SHUT_WR)
                threading.Thread(target=self._reap_group, args=(proc, control), daemon=True).start()
                handed_off = True
            expired = None
            if state in (_TIMED_OUT, _UNCONFIRMED):
                expired = timeout if deadline == limit else deadline - start
            return status, expired, state != _UNCONFIRMED
        finally:
            if not handed_off:
                self._close_control(control)
                # Cleanup itself must not consume the entire margin before the hard deadline.
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=.2)

    def _timeout(self, timeout: float) -> float:
        if not 0 <= timeout <= threading.TIMEOUT_MAX:
            raise ValueError("timeout must be a finite, non-negative number of seconds within TIMEOUT_MAX")
        return min(timeout, max(0.0, self._deadline - time.monotonic()))

    def __call__(self, command: str, *, cwd: str | Path | None = None) -> Task:
        """Start a login shell without waiting for it. The interpreter owns the task until reset."""
        # Neither starting a shell nor writing notifications should block unrelated waits.
        task = Task(self, command, cwd)
        try:
            with self._changed:
                task.id = len(self._tasks) + 1
                threading.Thread(target=self._reap, args=(task,), daemon=True).start()
                self._tasks[task.id] = task
                self._running += 1
        except BaseException:
            self._close_control(task._control)
            task._proc.wait()
            task._proc.stdout.close()
            raise
        return task

    def _reap(self, task: Task) -> None:
        with contextlib.suppress(OSError):
            task._capture()
        with task._log_lock:
            task._eof = True
            for event in task._searches:
                event.set()
        status = task._proc.wait()
        try:
            with contextlib.suppress(OSError):
                report = task._control.recv(16)
                if report:
                    status = int(report)
        finally:
            self._close_control(task._control)
        task._finished = time.monotonic()
        # Serialize publication so the event stream and wait_any see the same completion order.
        with self._publish:
            with self._changed:
                task.returncode = status
                self._running -= 1
                self._ready[task] = None
            with contextlib.suppress(OSError):
                self._notify(task.id, status, task.elapsed)
            with self._changed:
                task._reported = True
                self._changed.notify_all()

    def _collect(self, task: Task) -> None:
        if task in self._ready:
            del self._ready[task]
            # A deadline can let one waiter take the final result before publication wakes the others.
            if not self._ready and not self._running:
                self._changed.notify_all()

    def wait_any(self, timeout: float = 30) -> Task | None:
        """Collect one completion, or return None on timeout or when no tasks remain."""
        def available() -> bool:
            if self._ready:
                return next(iter(self._ready))._reported
            return not self._running

        with self._changed:
            self._changed.wait_for(available, self._timeout(timeout))
            task = next(iter(self._ready), None)
            if task is not None:
                self._collect(task)
            return task

    def get(self, number: int) -> Task:
        with self._changed:
            return self._tasks[number]

    def list(self) -> list[Task]:
        with self._changed:
            return list(self._tasks.values())


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("--supervise", "--foreground"):
    _supervise(sys.argv[2:], sys.argv[1] == "--foreground")
