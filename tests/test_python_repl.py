"""Real interpreter processes, no model needed."""
import os
import signal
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
