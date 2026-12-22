"""Real interpreter processes, no model needed."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from freehand.runtime import python_repl
from freehand.runtime.python_repl import Worker


@pytest.fixture
def worker(tmp_path):
    worker = Worker(str(tmp_path), dict(os.environ, WORKER_TEST="ok"))
    try:
        yield worker
    finally:
        worker.close()
    assert worker.proc.poll() is not None


def test_worker_replies_in_released_format_to_unversioned_parent(tmp_path):
    # An already-running agent launches the current on-disk script when it needs a new interpreter.
    parent, child = socket.socketpair()
    with parent, child:
        proc = subprocess.Popen([sys.executable, "-u", python_repl.__file__, str(child.fileno()), "1", "-1"],
                                cwd=tmp_path, pass_fds=(child.fileno(),))
        child.close()
        parent.settimeout(5)
        try:
            with parent.makefile("rb") as replies:
                for code in ("x = 42\n_ = write_file('created', 'hello')", "print(x)"):
                    request = [code, str(tmp_path / "out"), False, "", python_repl._cell_clock() + 5]
                    parent.sendall(json.dumps(request).encode() + b"\n")
                    rc, peak = map(int, replies.readline(128).split())
                    assert rc == 0 and peak > 0
            assert (tmp_path / "out").read_text() == "42\n"
        finally:
            proc.kill()
            proc.wait(timeout=5)


def test_file_helpers_leave_a_projects_secrets_module_importable(tmp_path):
    (tmp_path / "secrets.py").write_text("API_KEY = 'mine'\n")
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    try:
        out = tmp_path / "out"
        code = "_ = write_file('created', 'x')\nfrom secrets import API_KEY\nprint(API_KEY)"
        assert worker.execute(code, out, 5).exit_code == 0 and out.read_text() == "mine\n"
    finally:
        worker.close()


def test_namespace_environment_and_last_expression(worker, tmp_path):
    (tmp_path / "local_example.py").write_text("count = 40\n")
    out = tmp_path / "first"
    code = """import os, local_example, __main__
values = [local_example.count, 2]
assert __main__.values is values
print(os.environ['WORKER_TEST'])
print(os.getpid())
sum(values)"""
    result = worker.execute(code, out, 5)
    assert result.exit_code == 0 and result.peak_bytes > 0
    assert out.read_text() == f"ok\n{worker.proc.pid}\n42\n"
    other = tmp_path / "second"
    assert worker.execute("values.append(3)\n(values, sum(values))", other, 5).exit_code == 0
    assert other.read_text() == "([40, 2, 3], 45)\n"
    assert worker.execute("print('last')", other, 5).exit_code == 0
    assert other.read_text().endswith("45)\nlast\n")


def test_inspect_source_survives_later_cells_and_redefinition(worker, tmp_path):
    first = "def scale(x):\n    return x * 2\n"
    second = "def scale(x):\n    return x * 3\n"
    out = tmp_path / "out"
    assert worker.execute(first + "original = scale\n1 / 0", out, 5).exit_code == 1
    assert worker.execute(second + "callbacks = []", out, 5).exit_code == 0
    assert worker.execute("callbacks.append(lambda: 42)", out, 5).exit_code == 0
    check = """import inspect
for f in (original, scale, callbacks[0]):
    print(inspect.getsource(f).rstrip())"""
    sources = tmp_path / "sources"
    result = worker.execute(check, sources, 5)
    assert result.exit_code == 0, sources.read_text()
    assert sources.read_text() == first + second + "callbacks.append(lambda: 42)\n"


def test_one_off_cells_release_source_after_displaying_tracebacks(worker, tmp_path):
    out = tmp_path / "out"
    assert worker.execute("#" + "x" * 65536, out, 5).exit_code == 0
    assert worker.execute("n = 0", out, 5).exit_code == 0
    assert worker.execute("1 / n  # current cell", out, 5).exit_code == 1
    assert "1 / n  # current cell" in out.read_text()
    check = """import linecache, sys
current = sys._getframe().f_code.co_filename
print([name for name in linecache.cache if name.startswith('<python-') and name != current])"""
    cache = tmp_path / "cache"
    assert worker.execute(check, cache, 5).exit_code == 0
    assert cache.read_text() == "[]\n"


@pytest.mark.parametrize("explicit_path", [False, True])
def test_file_helpers_load_before_workspace_modules(tmp_path, explicit_path):
    (tmp_path / "difflib.py").write_text("open('shadowed', 'w').close()\n")
    (tmp_path / "local_example.py").write_text("count = 42\n")
    env = dict(os.environ, PATH=str(Path(sys.executable).parent))
    env.pop("PYTHONSAFEPATH", None)
    env["PYTHONPATH"] = str(tmp_path) if explicit_path else ""
    worker = Worker(str(tmp_path), env, helpers=True)
    out = tmp_path / "out"
    try:
        code = "import local_example\nwrite_file('count', str(local_example.count))"
        result = worker.execute(code, out, 5)
        assert not (tmp_path / "shadowed").exists()
        assert result.exit_code == 0 and "+42" in out.read_text()
    finally:
        worker.close()


def test_helper_edits_follow_the_cell_not_the_thread_context(tmp_path):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    out = tmp_path / "out"
    try:
        setup = """import contextvars, concurrent.futures
ctx = contextvars.copy_context()
pool = concurrent.futures.ThreadPoolExecutor(1)
_ = pool.submit(write_file, 'file', 'first').result()"""
        first = worker.execute(setup, out, 5)
        second = worker.execute("_ = ctx.run(write_file, 'file', 'second')", out, 5)
        assert (tmp_path / "file").read_text() == "second"
        assert first.edits[0]["patch"].startswith("--- /dev/null\n")
        assert "-first\n" in second.edits[0]["patch"] and "+second\n" in second.edits[0]["patch"]
        assert not worker.execute("pool.shutdown()", out, 5).edits
    finally:
        worker.close()


@pytest.mark.parametrize("final", [False, True])
def test_timeout_keeps_published_helper_edits(tmp_path, final):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    code = """import atexit, time
_ = write_file("landed", "one")
_ = edit_file("landed", "one", "two")
_ = write_file("scratch", "temp")
_ = apply_patch("*** Begin Patch\\n*** Delete File: scratch\\n*** End Patch")
"""
    code += "_ = atexit.register(time.sleep, 30)" if final else "time.sleep(30)"
    try:
        result = worker.execute(code, tmp_path / "out", 1, final=final)
        assert result.timed_out and (result.peak_bytes > 0) == final
        assert (tmp_path / "landed").read_text() == "two" and not (tmp_path / "scratch").exists()
        landed, = result.edits
        assert landed["path"] == str(tmp_path / "landed")
        assert "+two\n" in landed["patch"] and "one" not in landed["patch"]
    finally:
        worker.close()


@pytest.mark.parametrize("timeout", [False, True])
def test_stateless_edits_include_shutdown_threads_and_exit_handlers(tmp_path, timeout):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    code = """import atexit, threading, time
_ = write_file("file", "one")
if TIMEOUT:
    _ = atexit.register(time.sleep, 30)
@atexit.register
def finish():
    write_file("extra", "three")
def later():
    threading.main_thread().join()
    write_file("file", "two")
threading.Thread(target=later).start()""".replace("TIMEOUT", str(timeout))
    try:
        result = worker.execute(code, tmp_path / "out", 1 if timeout else 5, final=True)
        assert result.timed_out == timeout and not result.crashed and result.peak_bytes > 0
        assert (tmp_path / "file").read_text() == "two" and (tmp_path / "extra").read_text() == "three"
        file, extra = result.edits
        assert "+two\n" in file["patch"] and "one" not in file["patch"]
        assert extra["path"] == str(tmp_path / "extra") and "+three\n" in extra["patch"]
    finally:
        worker.close()


@pytest.mark.parametrize("finished", [True, False])
def test_delayed_parent_drains_available_replies_at_deadline(tmp_path, monkeypatch, finished):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    out = tmp_path / "out"
    clock = python_repl._cell_clock
    calls = 0

    def delayed():
        nonlocal calls
        calls += 1
        if calls == 2:
            # Suspend the reader until both writes and (for a finished cell) its reply are queued.
            deadline = time.monotonic() + 3
            while True:
                frames = worker.channel.recv(8192, socket.MSG_PEEK).splitlines()
                if len(frames) >= (3 if finished else 2):
                    break
                assert time.monotonic() < deadline
                time.sleep(.01)
        return clock() + (10 if calls >= 2 else 0)

    try:
        assert worker.execute("import time", out, 5).exit_code == 0
        code = "_ = write_file('first', 'a')\n_ = write_file('second', 'b')"
        monkeypatch.setattr(python_repl, "_cell_clock", delayed)
        result = worker.execute(code if finished else code + "\ntime.sleep(30)", out, 5)
        assert result.timed_out != finished and not result.crashed
        assert [Path(e["path"]).name for e in result.edits] == ["first", "second"]
    finally:
        worker.close()


@pytest.mark.parametrize("final, late", [(False, "body"), (True, "body"), (True, "atexit"), (True, "_exit"),
                                         (True, None)])
def test_deadline_depends_on_when_the_worker_finished_not_when_the_parent_reads(tmp_path, monkeypatch, final, late):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    out = tmp_path / "out"
    clock = python_repl._cell_clock
    calls = 0

    def delayed():
        nonlocal calls
        calls += 1
        if calls == 2:
            if final:
                worker.proc.wait(timeout=5)
            else:
                until = time.monotonic() + 5
                worker.channel.settimeout(5)
                while b"\x1e[" not in worker.channel.recv(8192, socket.MSG_PEEK):
                    assert time.monotonic() < until
                    time.sleep(.01)
        return clock() + (10 if calls >= 2 else 0)

    try:
        assert worker.execute("import atexit, time", out, 5).exit_code == 0
        monkeypatch.setattr(python_repl, "_cell_clock", delayed)
        code = "time.sleep(.3)\n_ = write_file('landed', 'done')"
        if late == "atexit":
            code = "_ = atexit.register(write_file, 'landed', 'done')\n_ = atexit.register(time.sleep, .3)"
        elif late == "_exit":  # skips the handler that reports when the process ended
            code = ("import os\n_ = write_file('landed', 'done')\n"
                    "_ = atexit.register(os._exit, 0)\n_ = atexit.register(time.sleep, .3)")
        result = worker.execute(code, out, .15 if late else 5, final=final)
        assert result.timed_out == bool(late) and not result.crashed
        assert (result.exit_code == 0) == (not late) and worker.proc.poll() is not None
        assert [e["path"] for e in result.edits] == [str(tmp_path / "landed")]
    finally:
        worker.close()


def test_an_exit_handler_can_end_a_stateless_cell_in_time(tmp_path):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    result = worker.execute("import atexit, os\n_ = atexit.register(os._exit, 0)", tmp_path / "out", 5, final=True)
    assert result.exit_code == 0 and not result.timed_out and not result.crashed


def test_stateless_completion_does_not_wait_for_inherited_descriptor(tmp_path):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    code = """import os, stat, time
for fd in range(3, 256):
    try:
        if stat.S_ISSOCK(os.fstat(fd).st_mode):
            duplicate = os.dup(fd)
            break
    except OSError:
        pass
assert duplicate
if not os.fork():
    write_file('child', 'outside cell')
    time.sleep(30)
else:
    write_file('parent', 'done')"""
    try:
        result = worker.execute(code, tmp_path / "out", 3, final=True)
        assert not result.timed_out and result.exit_code == 0
        assert [Path(e["path"]).name for e in result.edits] == ["parent"]
    finally:
        worker.close()


@pytest.mark.parametrize("count, incomplete", [(150, False), (1050, True)])
def test_promote_later_edits_without_inventing_removals_at_either_limit(tmp_path, count, incomplete):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    code = """for i in range(128):
    write_file(str(i), "temp")
_ = write_file("keep", "permanent")
for i in range(128, COUNT):
    write_file(str(i), "temp")
for i in range(COUNT):
    apply_patch(f"*** Begin Patch\\n*** Delete File: {i}\\n*** End Patch")""".replace("COUNT", str(count))
    try:
        result = worker.execute(code, tmp_path / "out", 10)
        assert result.exit_code == 0 and result.edits_truncated == incomplete
        kept, = result.edits
        assert kept["path"] == str(tmp_path / "keep") and "+permanent" in kept["patch"]
    finally:
        worker.close()


def test_continuous_edits_cannot_extend_deadline(tmp_path):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    code = """import time
end = time.monotonic() + 6
while time.monotonic() < end:
    write_file('counter', str(time.monotonic()))"""
    try:
        start = time.monotonic()
        result = worker.execute(code, tmp_path / "out", 1)
        assert result.timed_out and len(result.edits) == 1 and time.monotonic() - start < 4
    finally:
        worker.close()


@pytest.mark.parametrize("revert", [False, True])
def test_signal_interrupting_edit_frame_does_not_corrupt_next_reply(tmp_path, revert):
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    code = """import socket, signal
send = socket.socket.sendall
def send_half(sock, data, *args):
    socket.socket.sendall = send
    send(sock, data[:len(data)//2], *args)
    signal.raise_signal(signal.SIGALRM)
def alarm(*args):
    raise TimeoutError("alarm")
_ = signal.signal(signal.SIGALRM, alarm)
socket.socket.sendall = send_half
try:
    _ = write_file("first", "some text")
except TimeoutError:
    print("caught")
if REVERT:
    _ = apply_patch("*** Begin Patch\\n*** Delete File: first\\n*** End Patch")
_ = write_file("second", "more text")""".replace("REVERT", str(revert))
    try:
        out = tmp_path / "out"
        result = worker.execute(code, out, 5)
        assert out.read_text() == "caught\n" and result.exit_code == 0 and not result.crashed
        assert len(result.edits) == (1 if revert else 2)
        assert "+more text\n" in result.edits[-1]["patch"]
        assert worker.execute("print('ok')", out, 5).exit_code == 0
    finally:
        worker.close()


@pytest.mark.parametrize("existing", [False, True])
def test_batch_edits_do_not_retain_each_file_in_memory(tmp_path, existing):
    if existing:
        for i in range(16):
            (tmp_path / str(i)).write_text("z" * 1_000_000)
    worker = Worker(str(tmp_path), dict(os.environ), helpers=True)
    out = tmp_path / "out"
    try:
        code = """import tracemalloc
tracemalloc.start()
for i in range(16):
    write_file(str(i), str(i % 10) * 1_000_000)
print(tracemalloc.get_traced_memory()[0])"""
        result = worker.execute(code, out, 15)
        assert result.exit_code == 0 and len(result.edits) == 16
        assert all(e["truncated"] and "@@" not in e["patch"] for e in result.edits)
        assert int(out.read_text()) < 8_000_000
    finally:
        worker.close()


def test_errors_preserve_partial_state(worker, tmp_path):
    for i, (code, error) in enumerate([("n = 9\n1 / 0", "ZeroDivisionError"), ("n = 4\nif", "SyntaxError"),
                                       ("raise SystemExit(1)", "SystemExit"), ("input()", "EOFError")]):
        out = tmp_path / str(i)
        assert worker.execute(code, out, 5).exit_code == 1
        assert error in out.read_text() and "python_repl.py" not in out.read_text()
    out = tmp_path / "answer"
    assert worker.execute("n", out, 5).exit_code == 0
    assert out.read_text() == "9\n"


def test_control_channel_is_not_stdio(worker, tmp_path):
    out = tmp_path / "output"
    code = """import os, subprocess, sys
print('0 123')
print('☃', file=sys.stderr)
os.write(1, b'direct\\n')
subprocess.check_call([sys.executable, '-c', 'print(123)'])
print('x' * 5000000)"""
    result = worker.execute(code, out, 5)
    assert result.exit_code == 0 and result.peak_bytes != 123
    assert out.read_text() == "0 123\n☃\ndirect\n123\n" + "x" * 5000000 + "\n"


def test_death_without_a_reply_is_a_crash_even_with_exit_zero(worker, tmp_path):
    result = worker.execute("import os; os._exit(0)", tmp_path / "out", 5)
    assert result.crashed and result.exit_code != 0 and not result.timed_out
    assert worker.proc.returncode == 0


def test_timeout_reaps_worker(worker, tmp_path):
    result = worker.execute("while True: pass", tmp_path / "out", 0.3)
    assert result.timed_out and not result.crashed
    assert result.peak_bytes == 0  # No reply arrived before the timeout.
    assert worker.proc.returncode == -signal.SIGKILL


@pytest.mark.parametrize("suffix", [".py", ".pyc"])
def test_bundled_cli_uses_python_on_filtered_path(tmp_path, monkeypatch, suffix):
    # --collect-all bundles the source even if a loader reports a bytecode path.
    source = tmp_path / "python_repl.py"
    source.write_bytes(Path(python_repl.__file__).read_bytes())
    monkeypatch.setattr(python_repl, "__file__", str(source.with_suffix(suffix)))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    (tmp_path / "python3").symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", "not-python")
    worker = Worker(str(tmp_path), {"PATH": str(tmp_path)})
    try:
        assert worker.execute("42", tmp_path / "output", 5).exit_code == 0
    finally:
        worker.close()
    with pytest.raises(FileNotFoundError, match="python3"):
        Worker(str(tmp_path), {"PATH": str(tmp_path / "empty")})


@pytest.mark.parametrize("operation", [
    "sys.stdout.close()",
    "sys.stderr.close()",
    "os.close(1); sys.stdout.close()",
    "os.close(2); sys.stderr.close()",
    "os.close(1); raw = sys.stdout.detach()",
    "sys.stdout.reconfigure(write_through=False); print('pending', end=''); os.close(1)",
])
def test_closing_stream_does_not_kill_worker_or_lose_state(worker, tmp_path, operation):
    first = tmp_path / "first"
    result = worker.execute(f"import os, sys\nx = 21\n{operation}", first, 5)
    assert result.exit_code == 0 and not result.crashed
    assert first.read_text() == ""
    second = tmp_path / "second"
    assert worker.execute("print(x, file=sys.stderr)\nx * 2", second, 5).exit_code == 0
    assert second.read_text() == "21\n42\n"


@pytest.mark.parametrize("redirect", ["sys.stderr = io.StringIO()", "sys.stderr.close()"])
def test_error_is_visible_even_if_stderr_is_unavailable(worker, tmp_path, redirect):
    out = tmp_path / "out"
    result = worker.execute(f"import sys, io\n{redirect}\nx = 2\n1 / 0", out, 5)
    assert result.exit_code == 1 and not result.crashed
    assert "ZeroDivisionError" in out.read_text() and "python_repl.py" not in out.read_text()
    assert worker.execute("print(x, file=sys.stderr)", out, 5).exit_code == 0
    assert out.read_text().endswith("\n2\n")


def test_idle_thread_output_does_not_change_completed_cell(worker, tmp_path):
    out = tmp_path / "first"
    code = """import os, threading, time
from pathlib import Path
def later():
    while not Path('go').exists():
        time.sleep(0.01)
    print('late')
    os.write(2, b'late stderr')
    Path('done').touch()
threading.Thread(target=later).start()
print('now')"""
    assert worker.execute(code, out, 5).exit_code == 0
    (tmp_path / "go").touch()
    deadline = time.monotonic() + 5
    while not (tmp_path / "done").exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert out.read_text() == "now\n"
    assert worker.execute("print('next')", tmp_path / "second", 5).exit_code == 0
    assert (tmp_path / "second").read_text() == "next\n"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="PYTHONSAFEPATH was added in 3.11")
def test_safe_path_preserves_first_pythonpath_entry_and_excludes_cwd(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "worker_example.py").write_text("value = 42\n")
    (tmp_path / "worker_example.py").write_text("value = -1\n")
    env = dict(os.environ, PYTHONSAFEPATH="1", PYTHONPATH=str(lib), PATH=str(Path(sys.executable).parent))
    worker = Worker(str(tmp_path), env)
    out = tmp_path / "out"
    try:
        assert worker.execute("import sys, worker_example\nassert '' not in sys.path\nworker_example.value",
                              out, 5).exit_code == 0
        assert out.read_text() == "42\n"
    finally:
        worker.close()


def test_normal_close_flushes_buffered_files_and_runs_exit_handlers(worker, tmp_path):
    code = """import atexit, csv
from pathlib import Path
writer = csv.writer(open('out.csv', 'w'))
atexit.register(Path('closed').touch)
writer.writerow(['a', 'b'])"""
    assert worker.execute(code, tmp_path / "out", 5).exit_code == 0
    worker.close()
    assert worker.proc.returncode == 0
    assert (tmp_path / "out.csv").read_bytes() == b"a,b\r\n"
    assert (tmp_path / "closed").exists()


def test_normal_close_does_not_wait_forever_for_user_threads(worker, tmp_path):
    code = "import threading, time\nthreading.Thread(target=time.sleep, args=(20,)).start()"
    assert worker.execute(code, tmp_path / "out", 5).exit_code == 0
    start = time.monotonic()
    worker.close()
    assert time.monotonic() - start < 5
    assert worker.proc.returncode == -signal.SIGKILL


@pytest.mark.parametrize("stream,fd", [("stdout", 1), ("stderr", 2)])
@pytest.mark.parametrize("replacement", ["io.TextIOWrapper(sys.{stream}.buffer, encoding='utf-8')", "open({fd}, 'w')"])
def test_replaced_stream_flushes_and_next_cell_can_print(worker, tmp_path, stream, fd, replacement):
    wrap = replacement.format(stream=stream, fd=fd)
    code = f"import sys, io\nsys.{stream} = {wrap}\nprint('first', file=sys.{stream}, end='')"
    assert worker.execute(code, tmp_path / "first", 5).exit_code == 0
    assert (tmp_path / "first").read_text() == "first"
    assert worker.execute("print('next'); print('err', file=sys.stderr)", tmp_path / "next", 5).exit_code == 0
    assert (tmp_path / "next").read_text() == "next\nerr\n"


@pytest.mark.parametrize("child,status", [("pass", 0), ("sys.exit(0)", 0), ("sys.exit(3)", 3),
                                          ("raise ValueError('child')", 1)])
def test_forked_child_never_replies_or_enters_request_loop(worker, tmp_path, child, status):
    code = f"""import os, sys
pid = os.fork()
if not pid:
    {child}
else:
    _, status = os.waitpid(pid, 0)
    print('parent waited', os.waitstatus_to_exitcode(status))"""
    first = tmp_path / "first"
    result = worker.execute(code, first, 4)
    assert result.exit_code == 0
    assert first.read_text().endswith(f"parent waited {status}\n")
    assert "SystemExit" not in first.read_text()
    second = tmp_path / "second"
    assert worker.execute("1/0", second, 3).exit_code == 1
    assert "ZeroDivisionError" in second.read_text()


def test_surviving_fork_child_cannot_mask_worker_crash(worker, tmp_path):
    code = "import os, time\nif os.fork(): os._exit(5)\ntime.sleep(10)"
    result = worker.execute(code, tmp_path / "out", 2)
    assert result.crashed and not result.timed_out


def test_linux_peak_memory_uses_workers_own_high_water_mark(monkeypatch, tmp_path):
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux procfs")
    peak = tmp_path / "status"
    peak.write_bytes(b"Name:\tpython\nVmHWM:\t  54321 kB\nVmRSS:\t  1234 kB\n")
    monkeypatch.setattr(python_repl, "_STATUS", peak)
    assert python_repl._peak_bytes() == 54321 * 1024
    peak.unlink()
    assert python_repl._peak_bytes() == 0


def test_cli_import_without_posix_resource_module():
    cmd = "import sys; sys.modules['resource'] = None; import freehand.cli"
    subprocess.run([sys.executable, "-c", cmd], check=True)


def test_system_exit_zero_ends_cell_not_interpreter(worker, tmp_path):
    out = tmp_path / "out"
    assert worker.execute("import sys; x=3; sys.exit(0); x=1", out, 5).exit_code == 0
    assert worker.execute("x", out, 5).exit_code == 0
    assert out.read_text() == "3\n"


def test_recreated_stdout_preserves_surrogates(worker, tmp_path):
    out = tmp_path / "out"
    code = "import sys; sys.stdout.close()"
    assert worker.execute(code, out, 5).exit_code == 0
    assert worker.execute(r"print('\udcff')", out, 5).exit_code == 0
    assert out.read_bytes() == b"\xff\n"


def test_relative_path_uses_workspace_not_harness_directory(tmp_path, monkeypatch):
    (tmp_path / "project-bin").mkdir()
    (tmp_path / "project-bin/python3").symlink_to(sys.executable)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    worker = Worker(str(tmp_path), {"PATH": "project-bin"})
    try:
        assert worker.execute("import sys; print(sys.executable)", tmp_path / "output", 5).exit_code == 0
        assert (tmp_path / "output").read_text().strip() == str(tmp_path / "project-bin/python3")
    finally:
        worker.close()


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("buffer", ["buffer", "detach()"])
def test_retained_replacement_stream_still_works_in_later_cells(worker, tmp_path, stream, buffer):
    setup = f"""import io, sys, logging, weakref
sys.{stream} = io.TextIOWrapper(sys.{stream}.{buffer}, encoding='utf-8')
OUT = sys.{stream}
ref = weakref.ref(OUT)
logging.basicConfig(stream=OUT, level=logging.INFO)
print('first', file=OUT)"""
    assert worker.execute(setup, tmp_path / "one", 5).exit_code == 0
    assert (tmp_path / "one").read_text() == "first\n"
    assert worker.execute("logging.info('second')", tmp_path / "two", 5).exit_code == 0
    assert (tmp_path / "two").read_text() == "INFO:root:second\n"
    assert worker.execute("print('third', file=OUT, end='')", tmp_path / "three", 5).exit_code == 0
    assert (tmp_path / "three").read_text() == "third"
    cleanup = f"logging.getLogger().handlers.clear()\ndel OUT\nassert ref() is None\nprint('ok', file=sys.{stream})"
    assert worker.execute(cleanup, tmp_path / "last", 5).exit_code == 0
    assert (tmp_path / "last").read_text() == "ok\n"


def test_empty_path_does_not_select_workspace_launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    (tmp_path / "python3").symlink_to(sys.executable)
    with pytest.raises(FileNotFoundError, match="python3"):
        Worker(str(tmp_path), {"PATH": ""})


def test_relative_path_in_workspace_containing_path_separator(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    project = tmp_path / "workspace:demo"
    (project / "env").mkdir(parents=True)
    (project / "env/python3").symlink_to(sys.executable)
    worker = Worker(str(project), {"PATH": "env"})
    try:
        assert worker.execute("42", tmp_path / "out", 5).exit_code == 0
    finally:
        worker.close()
