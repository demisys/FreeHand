"""Real interpreter processes, no model needed."""
import os
import signal

import pytest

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


def test_bundled_cli_uses_python_on_filtered_path(tmp_path, monkeypatch):
    import sys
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
