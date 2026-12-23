"""Background shell commands owned by one live Python interpreter."""
from __future__ import annotations

import codecs
import contextlib
import os
import re
import selectors
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable


_HISTORY = 1024 * 1024
_CHUNK = 16 * 1024


def _supervise(command: list[str]) -> None:
    # This session leader is the only process that signals the group. No PID lookup after a
    # potential reuse, and cleanup still works if the worker itself dies without running Python.
    if os.getsid(0) != os.getpid():
        raise RuntimeError("background supervisor needs a private session")

    # Commands may signal their entire group on shutdown. A handler (unlike SIG_IGN) resets
    # on exec, so the shell still gets the normal signal dispositions.
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):
        if signal.getsignal(sig) != signal.SIG_IGN:
            signal.signal(sig, lambda *_: None)

    def on_disconnect() -> None:
        try:
            os.read(0, 1)
        finally:
            os.killpg(os.getpid(), signal.SIGKILL)

    threading.Thread(target=on_disconnect, daemon=True).start()
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    os.close(1)
    os.close(2)
    try:
        # The socket on stdin carries only the shell's status, never shell input or output.
        os.write(0, str(child.wait()).encode("ascii"))
    finally:
        os.killpg(os.getpid(), signal.SIGKILL)


def _shell(cwd: str | None) -> str:
    # Popen searches PATH after changing directory. Check first so a missing shell doesn't register a task.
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
        if cwd is not None:
            cwd = os.fsdecode(cwd)
        shell = _shell(cwd)
        with owner._fork_lock:
            self._control, child = socket.socketpair()
            owner._controls.update((self._control, child))
        try:
            # The supervisor must block on disconnect even if the cell set a default socket timeout.
            child.setblocking(True)
            # After supervisor exit any status is already buffered. Never wait for another copy of its fd.
            self._control.setblocking(False)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-X", "utf8", __file__, "--supervise", shell, "-lc", command],
                cwd=cwd, start_new_session=True, stdin=child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
        except BaseException:
            owner._close_control(self._control)
            raise
        finally:
            owner._close_control(child)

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
        self._deadline = float("inf")
        self._reset_registry()
        self._controls: set[socket.socket] = set()
        # A concurrent raw fork must see either a registered socket or no socket at all.
        self._fork_lock = threading.Lock()
        os.register_at_fork(before=self._fork_lock.acquire, after_in_parent=self._fork_lock.release,
                            after_in_child=self._after_fork)

    def _reset_registry(self) -> None:
        self._tasks: dict[int, Task] = {}
        self._changed = threading.Condition()
        self._publish = threading.Lock()
        self._ready: dict[Task, None] = {}
        self._running = 0

    def _after_fork(self) -> None:
        # A raw fork must neither keep the parent's jobs alive nor cancel them.
        for control in self._controls:
            control.close()
        self._controls.clear()
        self._fork_lock.release()
        # The parent's reapers don't survive fork, and may have held either registry lock.
        self._reset_registry()

    def _close_control(self, control: socket.socket) -> None:
        with self._fork_lock:
            self._controls.discard(control)
            control.close()

    def _close(self) -> None:
        # On orderly reset, finish group cleanup before handing the workspace back to the caller.
        tasks = self.list()
        for task in tasks:
            task._cancel()
        for task in tasks:
            task._proc.wait()

    def _start_cell(self, remaining: float) -> None:
        # Leave room for the worker to finish the cell and send its reply.
        self._deadline = time.monotonic() + remaining - 0.5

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


if __name__ == "__main__" and sys.argv[1:2] == ["--supervise"]:
    _supervise(sys.argv[2:])
