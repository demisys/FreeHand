"""Background jobs through the real stateful Python worker."""
import fcntl
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from fakes import FakeResponses, custom, make_session, say
from freehand import control
from freehand.runtime import compaction, providers
from freehand.runtime.agent import Agent, Cancelled


@pytest.fixture
def live(tmp_path):
    a = Agent(tmp_path / "session")
    a.cfg.update(workdir=str(tmp_path / "work"), python_repl="stateful-only",
                 shell_environment_policy={"inherit": "core", "set": {"WORKER_VAR": "yes"}})
    a.meta["turn"] = 35
    try:
        yield a
    finally:
        a.close_python()


@pytest.mark.parametrize("mode,files,enabled", [
    ("stateful-only", False, True), ("stateful", True, True), ("stateful", False, False),
    ("stateless-only", False, False), ("stateless", True, False),
])
def test_background_requires_stateful_helpers(live, mode, files, enabled):
    live.cfg.update(python_repl=mode, file_tools={"enabled": files})
    spec, = [t for t in live.tools if t["name"] == "python"]
    assert ("background(command" in spec["description"]) == enabled
    assert live.tool_python({"code": "'background' in globals()"}, 1).startswith(str(enabled) + "\n")


def test_launch_recover_and_reap_across_cells(live, monkeypatch):
    monkeypatch.setenv("EXCLUDED", "not inherited")
    code = """import os
os.mkdir("sub")
os.environ["ADDED"] = "here"
cmd = 'printf private; echo error >&2; while [ ! -f go ]; do sleep .02; done; exit 7'
task = background(cmd, cwd="sub")
assert task.command == cmd and task.returncode is None
del task
background.list()"""
    assert live.tool_python({"code": code}, 1).startswith("[[background 1] running,")
    code = """first = background.get(1)
assert first.elapsed >= 0 and first is background.list()[0]
second = background('test "$WORKER_VAR$ADDED$EXCLUDED" = yeshere && ! read line')
write_file('sub/go', '')
assert first.wait(5) == 7 and second.wait(5) == 0
assert [t.returncode for t in background.list()] == [7, 0]
first"""
    assert live.tool_python({"code": code}, 2).startswith("[background 1] exit 7,")
    assert live.out_path(1).read_text().startswith("# python\n[[background 1] running,")
    assert not (Path(live.cfg["workdir"]) / "go").exists()
    assert live.tool_python({"code": "background.list()", "reset": True}, 3).startswith("[]\n")


def test_failed_launch_does_not_register_a_job(live):
    result = live.tool_python({"code": "background('exit 0', cwd='missing')"}, 1)
    assert "FileNotFoundError" in result
    assert live.tool_python({"code": "background.list()"}, 2).startswith("[]\n")


def test_completion_is_reported_once_between_model_calls(tmp_path):
    code = "assert background('echo private-output; exit 4').wait(5) == 4"
    idle = "later = background('while [ ! -f go ]; do sleep .02; done; exit 7')"
    srv = FakeResponses([[custom(1, code)], [custom(2, idle)], [say("done")], [say("back")]])
    session = make_session(tmp_path, srv.url, python_repl="stateful-only", python_tool_format="custom",
                           status_line=False)
    a = Agent(session)
    try:
        a.credentials = lambda force_refresh=False: ("test-key", "api_key")
        a.start()
        assert a.submit("check") == ("replied", "done")
        assert len(srv.requests) == 3
        for i, request in enumerate(srv.requests):
            notes = [str(item) for item in request["input"] if item.get("role") == "developer"]
            matches = [note for note in notes if "[background 1] exit 4," in note]
            assert len(matches) == int(i >= 1)
            assert not any("private-output" in note for note in matches)
        assert str(a.items).count("[background 1]") == 1
        assert "[background 2]" not in str(a.items)
        (tmp_path / "work" / "go").touch()
        end = time.monotonic() + 5
        while a._python._events.seek(0, 2) == a._python._offset:
            assert time.monotonic() < end
            time.sleep(.01)
        assert a.submit("next") == ("replied", "back")
        assert len(srv.requests) == 4
        assert str(srv.requests[3]["input"]).count("[background 2] exit 7,") == 1
    finally:
        a.close_python()
        srv.close()


@pytest.mark.parametrize("provider", [providers.CHAT, providers.COPILOT, providers.ANTHROPIC, providers.RESPONSES])
def test_completion_is_a_note_not_a_user_turn(live, provider):
    live.provider = providers.get(provider)
    request = live.provider.user([{"type": "input_text", "text": "[background 1] Check the tests"}])
    live.items = [request, {"role": "assistant", "content": "Running tests."}]
    assert live.tool_python({"code": "background('exit 4').wait(5)"}, 1).startswith("4\n")
    live.flush_notes()
    note = live.items[-1]
    assert (compaction.user_start(note), control.item_summary(note)["kind"]) == (False, "note")
    assert control.item_summary(note)["preview"].startswith("[harness] [background 1] exit 4,")
    assert compaction.user_start(request) and control.item_summary(request)["kind"] == "user"

    items = live.items + [{"role": "assistant", "content": "Tests failed."}]
    assert compaction.boundaries(items) == [0, 1, 3]
    assert compaction.prepare(items, keep_tokens=1)["prefix"] == live.items


def test_idle_completions_are_independent_of_cells_and_dropped_on_reset(live):
    code = """a = background('while [ ! -f ready ]; do sleep .02; done')
b = background('while [ ! -f ready ]; do sleep .02; done; exit 1')"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    live.flush_notes()
    assert "[background" not in str(live.items)
    (Path(live.cfg["workdir"]) / "ready").touch()
    end = time.monotonic() + 5
    while str(live.items).count("[background") < 2:
        assert time.monotonic() < end
        time.sleep(.01)
        live.flush_notes()
    live.flush_notes()
    assert str(live.items).count("[background") == 2
    assert "[background 1] exit 0" in str(live.items) and "[background 2] exit 1" in str(live.items)
    completed = "assert background('exit 9').wait(5) == 9"
    assert live.tool_python({"code": completed}, 2).startswith("[exit 0")
    assert live.tool_python({"code": "background.list()", "reset": True}, 3).startswith("[]")
    live.flush_notes()
    assert str(live.items).count("[background") == 2


def test_waits_collect_once_in_completion_order_without_consuming_notes(live):
    code = """assert background.wait_any() is None
slow = background('while [ ! -f go ]; do sleep .02; done; exit 6')
fast = background('exit 2')
assert background.wait_any(5) is fast
assert fast.wait(0) == fast.wait() == 2
assert slow.wait(0) is None and background.wait_any(.01) is None
zero = background('exit 0')
assert zero.wait(5) == 0
assert background.wait_any(0) is None"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    live.flush_notes()
    assert str(live.items).count("[background") == 2
    code = """write_file("go", "")
assert background.wait_any(5) is slow
assert slow.wait(0) == 6
assert background.wait_any() is None"""
    assert live.tool_python({"code": code}, 2).startswith("[exit 0")
    live.flush_notes()
    assert str(live.items).count("[background") == 3


@pytest.mark.parametrize("method", ["task.wait", "background.wait_any"])
def test_waits_respect_the_current_cell_budget_and_leave_the_worker_usable(live, method):
    code = "task = background('while [ ! -f go ]; do sleep .02; done')"
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    for invalid in ("-1", "float('inf')", "float('nan')"):
        assert "ValueError" in live.tool_python({"code": f"{method}({invalid})"}, 2)
    result = live.tool_python({"code": f"print({method}(timeout=60))", "timeout_s": 1}, 3)
    assert result.startswith("None\n[exit 0")
    assert live.tool_python({"code": "write_file('go', ''); task.wait(5)"}, 4).startswith("0\n")


def test_backward_wall_clock_step_does_not_extend_the_cell_budget(live):
    # Simulate a clock adjustment between sending the next request and receiving it in the worker.
    code = """import time
task = background('while [ ! -f go ]; do sleep .02; done; exit 7')
clock = time.time
time.time = lambda: clock() - 1"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    result = live.tool_python({"code": "time.time = clock; print(task.wait(60))", "timeout_s": 1}, 2)
    assert result.startswith("None\n[exit 0"), result
    assert live.tool_python({"code": "write_file('go', ''); task.wait(5)"}, 3).startswith("7\n")


def test_forked_child_cannot_send_completions_for_the_live_registry(live):
    code = """import os
pid = os.fork()
if not pid:
    assert background("exit 3").wait(5) == 3
else:
    assert os.waitpid(pid, 0)[1] == 0"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    live.flush_notes()
    assert "[background" not in str(live.items)
    assert live.tool_python({"code": "background('exit 8').wait(5)"}, 2).startswith("8\n")
    live.flush_notes()
    assert str(live.items).count("[background 1]") == 1
    assert "[background 1] exit 8," in str(live.items)


def test_forked_child_has_an_independent_registry_and_locks(live):
    code = """import os, signal, threading, warnings
parent = background("echo ready; exec sleep 30")
assert parent.wait_for("ready", 5)
publishing, release = threading.Event(), threading.Event()
notify = background._notify
def paused(*args):
    with background._changed:
        publishing.set()
        release.wait(5)
    notify(*args)
background._notify = paused
done = background("exit 7")
assert publishing.wait(5)
background._notify = notify
with warnings.catch_warnings():
    warnings.simplefilter('ignore', DeprecationWarning)
    pid = os.fork()
if not pid:
    signal.alarm(4)
    assert background.list() == []
    child = background("exit 3")
    assert child.id == 1 and background.wait_any(2) is child
    assert child.wait(0) == 3 and background.wait_any(10) is None
else:
    release.set()
    assert os.waitpid(pid, 0)[1] == 0
    assert background.list() == [parent, done]
    assert background.wait_any(5) is done and done.returncode == 7
    assert parent.stop() == -9"""
    result = live.tool_python({"code": code, "timeout_s": 10}, 1)
    assert result.startswith("[exit 0"), result
    live.flush_notes()
    assert str(live.items).count("[background") == 2


def test_inherited_handles_do_not_wait_for_parent_tasks(live):
    code = """import os, warnings
parent = background('exec sleep 30')
with warnings.catch_warnings():
    warnings.simplefilter('ignore', DeprecationWarning)
    pid = os.fork()
if not pid:
    for call in (parent.read, parent.tail, lambda: parent.wait_for('x', 0), lambda: parent.wait(0), parent.stop):
        try:
            call()
        except RuntimeError:
            continue
        raise AssertionError('inherited handle still usable')
else:
    assert os.waitpid(pid, 0)[1] == 0
    assert parent.wait(0) is None and parent.stop() == -9"""
    result = live.tool_python({"code": code, "timeout_s": 5}, 1)
    assert result.startswith("[exit 0"), result


def test_short_completion_write_cannot_corrupt_the_next_note(live):
    code = """import resource
limit = resource.getrlimit(resource.RLIMIT_FSIZE)
try:
    resource.setrlimit(resource.RLIMIT_FSIZE, (4, limit[1]))
    assert background("exit 3").wait(5) == 3
finally:
    resource.setrlimit(resource.RLIMIT_FSIZE, limit)
assert background("exit 8").wait(5) == 8"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    live.flush_notes()
    assert "[background 2] exit 8," in str(live.items)
    assert str(live.items).count("[background") == 1


@pytest.mark.parametrize("check", ["done.wait(0) == 4", "background.wait_any(0) is done"])
def test_wait_is_not_blocked_by_an_unrelated_launch(live, check):
    code = """import threading, time
done = background('exit 4')
end = time.monotonic() + 5
while done.returncode is None:
    assert time.monotonic() < end
    time.sleep(.01)
entered, release = threading.Event(), threading.Event()
class SlowPath:
    def __fspath__(self):
        entered.set()
        release.wait(5)
        return '.'
thread = threading.Thread(target=background, args=('exit 1',), kwargs={'cwd': SlowPath()})
thread.start()
assert entered.wait(5)"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    code = f"""try:
    assert {check}
finally:
    release.set()"""
    assert live.tool_python({"code": code, "timeout_s": 1}, 2).startswith("[exit 0")
    assert live.tool_python({"code": "thread.join(); background.get(2).wait(5)"}, 3).startswith("1\n")


def test_wait_any_drains_in_completion_order_after_notes_and_status_checks(live):
    code = """import time
first = background('while [ ! -f go ]; do sleep .02; done')
second = background('exit 1')
end = time.monotonic() + 5
for task in (second, first):
    while task.returncode is None:
        assert time.monotonic() < end
        time.sleep(.01)
    write_file("go", "")"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    live.flush_notes()
    assert str(live.items).count("[background") == 2
    code = """assert background.wait_any(0) is second
assert background.wait_any(0) is first
assert background.wait_any(0) is None"""
    assert live.tool_python({"code": code}, 2).startswith("[exit 0")


def test_incremental_read_across_cells_and_non_consuming_tail(live):
    code = r"""import time
cmd = r'echo one; printf "two\n\342" >&2; while [ ! -f go ]; do sleep .02; done; printf "\202\254!\377"'
t = background(cmd)
end = time.monotonic() + 5
while 'two' not in t.tail():
    assert time.monotonic() < end
    time.sleep(.01)
assert t.tail() == 'one\ntwo\n'
assert t.read() == 'one\ntwo\n'
assert t.read() == '' and t.returncode is None"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    code = r"""write_file('go', '')
assert t.wait(5) == 0
assert t.tail(0) == '' and t.tail(2) == 'two\n€!�'
assert t.read() == '€!�' and t.read() == ''
assert t.tail() == 'one\ntwo\n€!�'"""
    assert live.tool_python({"code": code}, 2).startswith("[exit 0")
    assert "ValueError" in live.tool_python({"code": "t.tail(-1)"}, 3)


def test_log_limits_apply_even_to_single_lines_and_preserve_split_characters(live):
    code = r"""t = background(r'printf "%016383d\342\202\254end" 0')
assert t.wait(5) == 0
assert t.read() == '0' * 16383 and t.read() == '€end'
big = background('python3 -c "print(7 * chr(97) + (2**20) * chr(98), end=chr(99))"')
assert big.wait(5) == 0
assert big.tail(1) == 'b' * 16383 + 'c'
assert big.read() == '[8 bytes skipped]\n' + 'b' * 16384
assert ''.join(iter(big.read, '')) == 'b' * (2**20 - 16385) + 'c'
split = background('python3 -c "print(chr(128512) + (2**20 - 2) * chr(98), end=str())"')
assert split.wait(5) == 0
assert split.read() == '[4 bytes skipped]\n' + 'b' * 16384"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")


def test_eof_is_independent_of_completion(live):
    code = """early = background('exec >/dev/null 2>&1; while [ ! -f go ]; do sleep .02; done; exit 4')
late = background('sleep 10 & echo end')
assert late.wait(5) == 0 and late.read().strip() == 'end'
assert early.wait(0) is None
write_file('go', '')
assert early.wait(5) == 4"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")


@pytest.mark.parametrize("collect", ["background.wait_any(0) is last", "last.wait(.01) == 4"])
def test_completion_is_collectable_as_soon_as_the_note_is_visible(live, collect):
    code = """import threading
sent, release = threading.Event(), threading.Event()
notify = background._notify
def paused(*args):
    notify(*args)
    sent.set()
    release.wait(5)
first = background('exit 1')
assert first.wait(5) == 1
background._notify = paused
last = background('exit 4')
assert sent.wait(5)"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    live.flush_notes()
    assert "[background 2] exit 4" in str(live.items)
    code = f"""try:
    assert first.wait(0) == 1
    entered = threading.Event()
    results = []
    def wait_for_any():
        with background._changed:
            entered.set()
            results.append(background.wait_any(5))
    thread = threading.Thread(target=wait_for_any)
    thread.start()
    assert entered.wait(1)
    assert {collect}
    assert last.wait(0) == 4
    thread.join(.5)
    assert results == [None]
finally:
    release.set()"""
    assert live.tool_python({"code": code, "timeout_s": 3}, 2).startswith("[exit 0")


def test_pipe_eof_flushes_incomplete_utf8_before_exit(live):
    code = r"""import time
t = background(r'printf "\342"; exec 1>&- 2>&-; while [ ! -f go ]; do sleep .02; done')
end = time.monotonic() + 2
while not (text := t.read()):
    assert time.monotonic() < end
    time.sleep(.01)
assert text == t.tail() == '�' and t.returncode is None
write_file('go', '')
assert t.wait(5) == 0 and t.read() == ''"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")


def test_tail_omits_utf8_split_at_the_left_boundary(live):
    code = r"""t = background(r'printf "\342\202\254%016382d" 0')
assert t.wait(5) == 0
assert t.tail() == '0' * 16382"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")


def _locked_task(live, shell='wait'):
    child = """import fcntl, time
with open('lock', 'w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    open('holding', 'w').close()
    time.sleep(30)"""
    cmd = 'trap "" TERM; python3 -c ' + shlex.quote(child) + ' & ' + shell
    code = f"""import os, time
job = background({cmd!r})
end = time.monotonic() + 5
while not os.path.exists('holding'):
    assert time.monotonic() < end
    time.sleep(.01)"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    path = Path(live.cfg["workdir"]) / "lock"
    with path.open() as lock, pytest.raises(BlockingIOError):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return path


def _assert_released(path):
    # A dead child can remain as a zombie until init reaps it. Test the resource, not the PID.
    with path.open() as lock:
        end = time.monotonic() + 2
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                assert time.monotonic() < end, "descendant still holds the lock"
                time.sleep(.01)


def test_fork_during_launch_does_not_delay_stop(live):
    code = """import os, subprocess, threading, warnings
from concurrent.futures import ThreadPoolExecutor
spawn = subprocess.Popen
launching, release = threading.Event(), threading.Event()
def paused(*args, **kwargs):
    global peer
    peer = kwargs['stdin']
    launching.set()
    assert release.wait(5)
    return spawn(*args, **kwargs)
reader, writer = os.pipe()
with ThreadPoolExecutor() as pool:
    subprocess.Popen = paused
    future = pool.submit(background, 'echo ready; exec sleep 30')
    assert launching.wait(5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        pid = os.fork()
    if not pid:
        os.close(writer)
        os.read(reader, 1)
        os._exit(int(peer.fileno() >= 0))
    subprocess.Popen = spawn
    release.set()
    task = future.result(timeout=5)
os.close(reader)
assert task.wait_for("ready", 5)"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    code = """try:
    assert task.stop() == -9
finally:
    os.close(writer)
    assert os.waitpid(pid, 0)[1] == 0"""
    result = live.tool_python({"code": code, "timeout_s": 2}, 2)
    assert result.startswith("[exit 0"), result


def test_stop_does_not_wait_for_eof_from_an_extra_supervisor_descriptor(live):
    code = """import subprocess
spawn = subprocess.Popen
def duplicate(*args, **kwargs):
    global peer
    peer = kwargs['stdin'].dup()
    return spawn(*args, **kwargs)
subprocess.Popen = duplicate
task = background('echo ready; exec sleep 30')
subprocess.Popen = spawn
assert task.wait_for("ready", 5)"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    result = live.tool_python({"code": "task.stop()", "timeout_s": 2}, 2)
    assert result.startswith("-9\n"), result


def test_fork_during_control_setup_does_not_keep_the_job_alive(live):
    code = """import os, socket, threading, time, warnings
launch = background
def background(cmd):
    opened = threading.Event()
    pair = socket.socketpair
    def paused():
        sockets = pair()
        opened.set()
        release.wait(.5)
        return sockets
    socket.socketpair = paused
    release = threading.Event()
    try:
        task = []
        thread = threading.Thread(target=lambda: task.append(launch(cmd)))
        thread.start()
        assert opened.wait(5)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            if not os.fork():
                time.sleep(15)
                os._exit(0)
        release.set()
        thread.join(5)
        return task[0]
    finally:
        socket.socketpair = pair"""
    assert live.tool_python({"code": code}, 3).startswith("[exit 0")
    path = _locked_task(live)
    proc = live._python.proc
    proc.kill()
    proc.wait(timeout=3)
    _assert_released(path)


@pytest.mark.parametrize("end", ["idle", "fork", "reset", "timeout", "crash", "interrupt"])
def test_losing_worker_also_stops_task_descendants(live, end):
    path = _locked_task(live)
    if end in ("idle", "fork"):
        if end == "fork":
            code = "if not os.fork(): time.sleep(20)"
            assert "[exit 0" in live.tool_python({"code": code}, 2)
        proc = live._python.proc
        proc.kill()
        proc.wait(timeout=3)
    elif end == "interrupt":
        with ThreadPoolExecutor() as pool:
            cell = pool.submit(live.tool_python, {"code": "print('started'); time.sleep(10)"}, 2)
            end_time = time.monotonic() + 5
            while not live.out_path(2).exists() or "started" not in live.out_path(2).read_text():
                assert time.monotonic() < end_time
                time.sleep(.01)
            live.cancel()
            with pytest.raises(Cancelled):
                cell.result(timeout=3)
    elif end == "reset":
        assert live.tool_python({"code": "background.list()", "reset": True}, 2).startswith("[]")
    elif end == "timeout":
        assert "1s timeout" in live.tool_python({"code": "time.sleep(10)", "timeout_s": 1}, 2)
    else:
        assert "crashed" in live.tool_python({"code": "import os; os._exit(3)"}, 2)
    _assert_released(path)


def test_normal_exit_cleans_up_leftover_group_members(live):
    path = _locked_task(live, "while [ ! -f go ]; do sleep .02; done; exit 7")
    assert live.tool_python({"code": "write_file('go', ''); job.wait(5)"}, 2).startswith("7\n")
    _assert_released(path)


def test_stop_cleans_up_only_that_task_and_collects_it_once(live):
    path = _locked_task(live)
    code = """other = background('while [ ! -f go ]; do sleep .02; done; exit 6')
assert job.stop() == job.stop() == -9
assert other.returncode is None
assert background.wait_any(0) is None
write_file('go', '')
assert background.wait_any(5) is other
assert other.stop() == 6"""
    assert live.tool_python({"code": code}, 2).startswith("[exit 0")
    _assert_released(path)
    live.flush_notes()
    assert str(live.items).count("[background 1] exit -9") == 1
    assert str(live.items).count("[background 2] exit 6") == 1


def test_silent_descendant_cannot_delay_completion_past_later_task(live):
    code = """import time
a = background('sleep 10 & echo started; while [ ! -f go ]; do sleep .02; done')
end = time.monotonic() + 5
while 'started' not in a.tail():
    assert time.monotonic() < end
    time.sleep(.01)
write_file('go', '')
a._proc.wait(timeout=5)
b = background('exit 4')
assert background.wait_any(5) is a
assert background.wait_any(5) is b"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    live.flush_notes()
    assert str(live.items).index("[background 1]") < str(live.items).index("[background 2]")


def test_readiness_matches_literal_output_across_writes_without_consuming_it(live):
    code = r"""cmd = r'printf "Start\342"; while [ ! -f go ]; do sleep .02; done; '
cmd += r'printf "\202\254.*\n" >&2; while [ ! -f end ]; do sleep .02; done'
server = background(cmd)
assert server.wait_for("Start", timeout=5)
assert not server.wait_for("Start.*", timeout=.01)
assert server.read() == "Start"
write_file("go", "")
assert server.wait_for("Start€.*", timeout=5)
assert server.returncode is None
assert server.read() == "€.*\n"
assert server.wait_for("Start€", timeout=0)
write_file("end", "")
assert not server.wait_for("missing", timeout=5)
assert background.wait_any(5) is server
assert server.wait_for("€.*")"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")


def test_wait_for_stops_at_eof_even_before_shell_exit(live):
    code = """t = background('echo hi; exec 1>&- 2>&-; while [ ! -f go ]; do sleep .02; done')
assert t.wait_for('hi', 5)"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    code = """import time
start = time.monotonic()
assert not t.wait_for("bye", 10)
assert time.monotonic() - start < 2
assert t.returncode is None
write_file('go', '')
assert t.wait(5) == 0"""
    assert live.tool_python({"code": code, "timeout_s": 5}, 2).startswith("[exit 0")


def test_wait_for_respects_the_cell_budget_and_validates_inputs(live):
    code = """t = background('while [ ! -f go ]; do sleep .02; done; echo ready')"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    for invalid in ("''", "'ready', -1", "'€' * 6000, 0"):
        assert "ValueError" in live.tool_python({"code": f"t.wait_for({invalid})"}, 2)
    result = live.tool_python({"code": "t.wait_for('ready', timeout=60)", "timeout_s": 1}, 3)
    assert result.startswith("False\n[exit 0")
    code = """write_file('go', '')
assert t.wait_for('ready', 5) and t.wait(5) == 0"""
    assert live.tool_python({"code": code}, 4).startswith("[exit 0")


def test_wait_for_wakes_on_match_and_eof_even_if_a_burst_evicts_the_match(live):
    code = """import threading, time
cmd = 'while [ ! -f go ]; do sleep .02; done; python3 -c "print(123, 2**21 * chr(97))"'
t = background(cmd)
results = {}
def watch(text):
    results[text] = t.wait_for(text, 30)
waiters = [threading.Thread(target=watch, args=(text,)) for text in ('123', 'absent')]
for waiter in waiters:
    waiter.start()
end = time.monotonic() + 5
while len(t._searches) != 2:
    assert time.monotonic() < end
    time.sleep(.01)
write_file('go', '')
assert t.wait(5) == 0
for waiter in waiters:
    waiter.join(1)
assert results == {'123': True, 'absent': False}
assert not t.wait_for('123', timeout=0)"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")


@pytest.mark.parametrize("wait", ["t.wait(5) == 4", "background.wait_any(5) is t"])
def test_blocking_wait_does_not_overtake_its_own_notice(live, wait):
    code = f"""import threading
writing, release = threading.Event(), threading.Event()
notify = background._notify
def paused(*args):
    writing.set()
    release.wait(5)
    notify(*args)
prior = background('exit 3')
assert prior.wait(5) == 3
background._notify = paused
t = background('exit 4')
assert writing.wait(5)
assert prior.wait(0) == 3
threading.Timer(.25, release.set).start()
assert {wait}"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    live.flush_notes()
    assert "[background 2] exit 4," in str(live.items)


def test_group_signal_does_not_disable_cleanup(live):
    shell = 'while [ ! -f go ]; do sleep .02; done; kill -TERM 0; exit 7'
    path = _locked_task(live, shell)
    result = live.tool_python({"code": "write_file('go', ''); job.wait(5)"}, 2)
    _assert_released(path)
    assert result.startswith("7\n")


def test_default_socket_timeout_does_not_cancel_a_job(live):
    code = """import socket
socket.setdefaulttimeout(10)
job = background('echo hello; exit 13')
print(job.wait(5), job.read())"""
    assert live.tool_python({"code": code}, 1).startswith("13 hello\n")


def test_missing_shell_does_not_register_a_task(live):
    code = """import os
os.environ["PATH"] = "/missing"
background("exit 0")"""
    assert "FileNotFoundError" in live.tool_python({"code": code}, 1)
    assert live.tool_python({"code": "background.list()"}, 2).startswith("[]\n")


def test_wait_for_on_repetitive_logs_stays_within_cell_budget(live):
    code = """task = background('python3 -c "print(chr(97)*300000)"')
assert task.wait(5) == 0"""
    assert live.tool_python({"code": code}, 1).startswith("[exit 0")
    code = """assert not task.wait_for("a"*16381+"baa", timeout=0)"""
    assert live.tool_python({"code": code, "timeout_s": 1}, 2).startswith("[exit 0")


def test_relative_shell_search_uses_the_task_working_directory(live):
    code = """import os, shutil
os.makedirs('sub/tools')
os.symlink(shutil.which('bash') or shutil.which('sh'), 'sub/tools/bash')
os.environ['PATH'] = 'tools'
assert bash('exit 8', cwd='sub').returncode == 8
background('exit 8', cwd='sub').wait(5)"""
    assert live.tool_python({"code": code}, 1).startswith("8\n")


def test_supervisor_preserves_ignored_group_signals_in_the_shell(live):
    code = """import signal
cmd = 'kill -TERM 0; exit 8'
signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert background(cmd).wait(5) == -signal.SIGTERM
signal.signal(signal.SIGTERM, signal.SIG_IGN)
background(cmd).wait(5)"""
    assert live.tool_python({"code": code}, 1).startswith("8\n")
