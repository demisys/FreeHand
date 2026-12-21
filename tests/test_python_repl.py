"""Real interpreter processes, no model needed."""
import os
import signal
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
