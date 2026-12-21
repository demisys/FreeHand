"""Opt-in Python through the real agent loop, with scripted providers."""
from __future__ import annotations

import json
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from fake_providers import FakeAnthropic, FakeChat, text, tool_use
from fakes import FakeResponses, call, expected_prompt, make_session, meta, run_runner, say, transcript
from freehand import export, session
from freehand.runtime.agent import Agent, Cancelled, invalid_arguments, tool_specs
from test_progress_updates import agent


def outputs(h):
    return [i["output"] for i in transcript(h) if i.get("type") == "function_call_output"]


@pytest.mark.parametrize("mode", ["off", True, "unknown", {}, None])
def test_disabled_or_invalid_mode_never_registers_or_executes_python(tmp_path, mode):
    srv = FakeResponses([[call("python", 1, code="open('bad', 'w')")], [say("done")]])
    try:
        a = agent(tmp_path, srv, python_repl=mode)
        assert a.tools == tool_specs(a.user) and a.prompt == expected_prompt(a.h)
        assert a.submit("check") == ("replied", "done")
        assert outputs(a.h) == ["unknown tool python"]
        assert not (tmp_path / "work" / "bad").exists()
        assert a._python is None
    finally:
        srv.close()


@pytest.mark.parametrize("mode", ["stateful", "stateless"])
@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
def test_both_tools_reach_each_api_and_run_in_order(tmp_path, mode, provider):
    tools = [("bash", {"command": "echo 40 > count", "description": "Write count"}),
             ("python", {"code": "from pathlib import Path\nx=int(Path('count').read_text())", "description": "Read"}),
             ("python", {"code": "x + 2", "description": "Add two"})]
    srv = {"openai-responses": lambda: FakeResponses([[call(n, i, **a) for i, (n, a) in enumerate(tools)],
                                                       [say("done")]]),
           "openai-chat": lambda: FakeChat([{"tool_calls": tools}, {"content": "done"}]),
           "anthropic": lambda: FakeAnthropic([[tool_use(n, i, **a) for i, (n, a) in enumerate(tools)],
                                               [text("done")]])}[provider]()
    a = agent(tmp_path, srv, provider, python_repl=mode, tool_descriptions=True)
    seen = []
    a.observer = lambda kind, data: seen.append((kind, data))
    try:
        assert a.submit("check") == ("replied", "done")
        assert a.prompt == expected_prompt(a.h, provider, mode)
        trim = a.prompt.split("Tool results end", 1)[1].split("Unchanged prefixes", 1)[0]
        assert "bash" not in trim.lower() and "FREEHAND_CONTEXT" not in trim
        assert "Start each trim with `context.beginTrim()`" in trim
        assert "Python tool" in trim and "```python\ncontext.beginTrim()\ncontext.remove(" in trim
        assert "context.save()\n```" in trim and "context.cancel()" in trim
        assert ("one Python call" in trim) == (mode == "stateless")
        assert ("every successful Python cell" in trim) == (mode == "stateful")
        assert ("Prefer a single cell" in trim) == (mode == "stateful")
        assert ("scratch output" in trim) == (mode == "stateful")
        assert "context.inventory()" in trim
        assert len(srv.requests) == 2
        specs = [s.get("function", s) for s in srv.requests[0]["tools"]]
        assert [s["name"] for s in specs] == ["bash", "python"]
        spec = specs[-1]
        params = tool_specs("user", mode, tool_descriptions=True)[1]["parameters"]
        assert spec.get("parameters", spec.get("input_schema")) == params
        assert ("persist" in spec["description"]) == (mode == "stateful")
        assert all(Path(e["output"]).exists() for k, e in seen if k == "tool_start")
        expected = "42\\n[exit 0" if mode == "stateful" else "NameError"
        assert expected in json.dumps(srv.requests[-1])
        assert a.meta["tool_calls"] == 3 and a.meta["python_calls"] == 2 and a.meta["bash_calls"] == 1
        results = [e for e in export.journal(a.h) if e["kind"] == "tool_result" and e["tool"] == "python"]
        assert [r["reused_worker"] for r in results] == [False, mode == "stateful"]
        assert all(r["mode"] == mode and r["peak_bytes"] > 0 for r in results)
        assert (a._python is not None) == (mode == "stateful")
    finally:
        a.close_python()
        srv.close()


def test_user_setting_is_copied_into_new_sessions(tmp_path):
    session.save_setting("python_repl", "stateful")
    assert session.new_config(tmp_path, interactive=True)["python_repl"] == "stateful"
    assert session.new_config(tmp_path, interactive=False)["python_repl"] == "stateful"
    cfg = session.new_config(tmp_path, interactive=True, overrides={"python_repl": "off"})
    assert cfg["python_repl"] == "off"


def test_copied_container_runtime_and_reset(tmp_path):
    srv = FakeResponses([[call("python", 1, code="x = 5")], [call("python", 2, code="x * 10")],
                         [call("python", 3, reset=True, code="'x' in globals()")], [say("done")]])
    try:
        h = make_session(tmp_path, srv.url, python_repl="stateful")
        assert run_runner(h).returncode == 0
        assert outputs(h)[1].startswith("50\n") and outputs(h)[2].startswith("False\n")
        assert meta(h)["python_calls"] == 3
        assert [r["reset"] for r in export.journal(h) if r["kind"] == "tool_result"] == [False, False, True]
    finally:
        srv.close()


def test_state_survives_submissions_but_not_restart_or_external_session_changes(tmp_path):
    srv = FakeResponses([[call("python", 1, code="x = 7")], [say("ok")], [call("python", 2, code="x")], [say("ok")],
                         [call("python", 3, code="x")], [say("ok")], [call("python", 4, code="x")], [say("ok")]])
    a = agent(tmp_path, srv, python_repl="stateful")
    b = Agent(a.h)
    try:
        a.submit("one")
        a.submit("two")
        assert outputs(a.h)[1].startswith("7\n")
        assert b.start()
        b.submit("other process")
        assert "Python interpreter state was discarded" in json.dumps(srv.requests[4])
        proc = a._python.proc
        a.submit("sync back")
        assert proc.poll() is not None
        assert all("NameError" in out for out in outputs(a.h)[2:])
    finally:
        a.close_python()
        b.close_python()
        srv.close()


@pytest.fixture
def live(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1", python_repl="stateful", bash_timeout_s=1,
                     shell_environment_policy={"inherit": "none", "set": {"INCLUDED": "yes"}})
    a = Agent(h)
    a.start()
    try:
        yield a
    finally:
        a.close_python()


def test_filtering_hooks_validation_and_truncation(live, monkeypatch):
    monkeypatch.setenv("NOT_INCLUDED", "value")
    seen = []
    live.pre_bash_hook = lambda cmd: "refused" if "blocked" in cmd else seen.append(shlex.split(cmd))
    live.post_bash_hook = lambda cmd, rc, dur: seen.append((shlex.split(cmd), rc))
    code = """import os
assert 'NOT_INCLUDED' not in os.environ and os.environ['INCLUDED'] == 'yes'
print(os.environ['FREEHAND_SESSION'])"""
    assert str(live.h) in live.tool_python({"code": code}, 1)
    assert seen == [["python3", "-c", code], (["python3", "-c", code], 0)]
    proc = live._python.proc
    assert "refused" in live.tool_python({"code": "print('blocked')", "reset": True}, 2)
    assert "between" in live.tool_python({"code": "", "reset": True, "timeout_s": 0}, 3)
    assert len(seen) == 2 and live._python.proc is proc
    assert invalid_arguments("python", {}) and invalid_arguments("python", {"code": 0})
    assert invalid_arguments("python", {"code": "", "reset": "false"})
    assert invalid_arguments("python", {"code": "", "timeout_s": {}})
    live.cfg["tool_output_max_chars"] = 100
    out = live.tool_python({"code": "print('a' * 5000000)"}, 4)
    assert "chars truncated" in out and len(out) < 1000 and str(live.out_path(4)) in out
    assert live.out_path(4).stat().st_size > 5000000


def test_timeout_crash_and_recovery(live):
    out = live.tool_python({"code": "x = 1\nprint('ready')\nwhile True: pass"}, 1)
    assert "ready" in out and "1s timeout" in out and "state discarded" in out
    assert live._python is None
    assert "crashed" in live.tool_python({"code": "import os; os._exit(5)"}, 2)
    assert live._python is None
    assert live.tool_python({"code": "'x' in globals()"}, 3).startswith("False\n")
    assert live.tool_python({"code": "1/0"}, 4).endswith("s]")
    results = [r for r in export.journal(live.h) if r["kind"] == "tool_result"]
    assert results[0]["killed"] and results[1]["crashed"] and results[3]["exit_code"] == 1


def test_snapshot_gate_and_interruption(live):
    live.tools_gate = threading.Event()
    with ThreadPoolExecutor() as pool:
        task = pool.submit(live.tool_python, {"code": "print('running')\nwhile True: pass", "timeout_s": 10}, 1)
        time.sleep(0.05)
        assert not live.out_path(1).exists()
        live.tools_gate.set()
        end = time.monotonic() + 5
        while not live.out_path(1).exists() or "running" not in live.out_path(1).read_text():
            assert time.monotonic() < end
            time.sleep(0.01)
        proc = live._python.proc
        live.cancel()
        with pytest.raises(Cancelled):
            task.result(timeout=3)
        assert proc.poll() is not None and live._proc is live._python is None
    live.interrupted()
    live.flush_notes()
    assert "Python interpreter state was discarded" in json.dumps(live.items)
    assert live.tool_python({"code": "42"}, 2).startswith("42\n")


def test_copilot_bridge_receives_enabled_spec_and_cell_result(tmp_path, monkeypatch):
    from freehand.runtime import copilot, providers

    class Bridge:
        def request(self, operation, data, **kwargs):
            assert operation == "call" and [t["name"] for t in data["tools"]] == ["bash", "python"]
            if len(data["items"]) == 1:
                function = {"name": "python", "arguments": json.dumps({"code": "40 + 2", "description": "Add two"})}
                output = {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "one", "type": "function", "function": function}]}
            else:
                assert any(i.get("role") == "tool" and "42\n[exit 0" in i["content"] for i in data["items"])
                output = {"role": "assistant", "content": "done"}
            return {"output": output, "usage": {"input_tokens": 30, "output_tokens": 4}, "status": "completed"}

    monkeypatch.setattr(copilot, "Bridge", Bridge)
    h = make_session(tmp_path, providers.Copilot.api_base, provider="copilot", python_repl="stateful", max_turns=3)
    a = Agent(h)
    assert a.run() == 0
    assert a.meta["python_calls"] == 1 and a.meta["model_calls"] == 2 and a._python is None


def test_stateless_failures_do_not_report_lost_state(live):
    live.cfg["python_repl"] = "stateless"
    timeout = live.tool_python({"code": "import time; time.sleep(10)"}, 1)
    crash = live.tool_python({"code": "import os; os._exit(5)"}, 2)
    assert timeout == "[killed after 1s timeout]"
    assert crash == "[Python interpreter crashed (exit 5)]"
    assert live._python is None


def test_stateless_returns_only_after_buffered_writes_are_visible(live):
    live.cfg["python_repl"] = "stateless"
    code = "f = open('out.txt', 'w')\nf.write('persisted')"
    assert "[exit 0" in live.tool_python({"code": code}, 1)
    assert (Path(live.cfg["workdir"]) / "out.txt").read_text() == "persisted"


def test_stateless_allows_slow_finalization_within_the_call_timeout(live):
    live.cfg["python_repl"] = "stateless"
    code = """import atexit, time
@atexit.register
def finish():
    time.sleep(1.25)
    print('complete')"""
    result = live.tool_python({"code": code, "timeout_s": 5}, 1)
    assert result.startswith("complete\n[exit 0")
    assert live._python is live._proc is None


def test_stateless_finalization_shares_the_cell_deadline(live):
    live.cfg["python_repl"] = "stateless"
    code = """import atexit, time
@atexit.register
def finish():
    print('finishing')
    time.sleep(.75)
time.sleep(.5)"""
    assert live.tool_python({"code": code}, 1) == "finishing\n[killed after 1s timeout]"
    result, = (e for e in export.journal(live.h) if e["kind"] == "tool_result")
    assert result["killed"] and not result["crashed"] and live._python is None
    assert result["peak_bytes"] > 0  # The worker reported its peak before the exit handler ran.


def test_stateless_finalization_can_be_interrupted(live):
    live.cfg["python_repl"] = "stateless"
    code = """import atexit, time
@atexit.register
def finish():
    print('finishing')
    time.sleep(30)"""
    with ThreadPoolExecutor() as pool:
        task = pool.submit(live.tool_python, {"code": code, "timeout_s": 10}, 1)
        end = time.monotonic() + 5
        while not live.out_path(1).exists() or "finishing" not in live.out_path(1).read_text():
            assert time.monotonic() < end
            time.sleep(.01)
        proc = live._proc
        live.cancel()
        with pytest.raises(Cancelled):
            task.result(timeout=3)
        assert proc is not None and proc.poll() is not None and live._python is live._proc is None
    assert not any(e["kind"] == "tool_result" for e in export.journal(live.h))


def test_stateless_does_not_claim_success_if_finalization_fails(live):
    live.cfg["python_repl"] = "stateless"
    code = "import os, atexit\n_ = atexit.register(os._exit, 9)"
    assert "crashed (exit 9)" in live.tool_python({"code": code}, 1)


def test_nullable_reset_is_omitted_and_does_not_clear_state(tmp_path):
    srv = FakeResponses([[call("python", 1, code="x = 17"), call("python", 2, code="x", reset=None)], [say("done")]])
    a = agent(tmp_path, srv, python_repl="stateful")
    try:
        assert a.submit("check") == ("replied", "done")
        assert outputs(a.h)[1].startswith("17\n")
        assert a._python is not None
    finally:
        a.close_python()
        srv.close()


def test_python_off_does_not_validate_or_display_a_python_command(tmp_path):
    srv = FakeResponses([[call("python", 1, reset="yes"), call("python", 2, code="42")], [say("done")]])
    a = agent(tmp_path, srv)
    seen = []
    a.observer = lambda kind, data: seen.append((kind, data))
    try:
        assert a.submit("check") == ("replied", "done")
        assert outputs(a.h) == ["unknown tool python"] * 2
        started = [event for kind, event in seen if kind == "tool_start"]
        assert len(started) == 2 and all(not event["output"] and event["name"] != "python" for event in started)
        assert not any(e["kind"] == "python" for e in export.timeline(a.h))
    finally:
        srv.close()


@pytest.mark.parametrize("reset", [False, True])
def test_cancel_during_policy_hook_keeps_existing_worker(live, reset):
    live.tool_python({"code": "x = 22"}, 1)
    proc = live._python.proc
    live.pre_bash_hook = lambda _: live.cancel()
    with pytest.raises(Cancelled):
        live.tool_python({"code": "x = 99", "reset": reset}, 2)
    live.reset_cancel()
    live.pre_bash_hook = None
    assert live._python.proc is proc
    assert live.tool_python({"code": "x"}, 3).startswith("22\n")


def test_idle_worker_death_restarts_before_executing_exactly_once(live):
    live.tool_python({"code": "x = 22"}, 1)
    proc = live._python.proc
    proc.kill()
    proc.wait(timeout=3)
    out = live.tool_python({"code": "print('executed', 'x' in globals())"}, 2)
    assert "state discarded" in out and out.count("executed False") == 1
    assert live._python.proc is not proc
    results = [e for e in export.journal(live.h) if e["kind"] == "tool_result"]
    assert not results[-1]["reused_worker"] and not results[-1]["crashed"]


def test_broken_python_shim_reports_startup_error_without_retry(live, tmp_path):
    shim = tmp_path / "python3"
    shim.write_text("#!/bin/sh\necho 'interpreter unavailable' >&2\nexit 127\n")
    shim.chmod(0o755)
    live.cfg["shell_environment_policy"] = {"inherit": "none", "set": {"PATH": str(tmp_path)}}
    out = live.tool_python({"code": "print('unreachable')"}, 1)
    assert "interpreter unavailable" in out and "crashed" in out and "unreachable" not in out
    assert live._python is None


@pytest.mark.parametrize("mode", ["off", "stateless"])
def test_prior_state_is_reported_once_on_resume_after_a_mode_change(live, mode):
    live.tool_python({"code": "x = 1"}, 1)
    live.save_transcript()
    live.save_meta()
    live.close_python()
    config_path = live.h / "config.json"
    config = json.loads(config_path.read_text())
    config["python_repl"] = mode
    config_path.write_text(json.dumps(config))
    resumed = Agent(live.h)
    assert resumed.start()
    resumed.flush_notes()
    resumed.flush_notes()
    assert json.dumps(resumed.items).count("Python interpreter state was discarded") == 1
    assert ("next Python call" in json.dumps(resumed.items)) == (mode != "off")


def test_cancelled_startup_reaps_new_worker_before_exception_is_released(live, monkeypatch):
    from freehand.runtime import python_repl
    worker = python_repl.Worker
    started = []

    def cancel_on_start(*args):
        started.append(worker(*args))
        live.cancel()
        return started[0]

    monkeypatch.setattr(python_repl, "Worker", cancel_on_start)
    try:
        with pytest.raises(Cancelled):
            live.tool_python({"code": "print('never')"}, 1)
        assert live._python is live._proc is None
        assert started[0].proc.poll() is not None and started[0].channel.fileno() == -1
    finally:
        started[0].close()


def test_stateful_forced_shutdown_is_logged(live):
    code = "import threading, time; threading.Thread(target=time.sleep, args=(30,)).start()"
    assert "[exit 0" in live.tool_python({"code": code}, 1)
    live.close_python()
    assert "Python shutdown" in (live.log_dir / "harness.log").read_text()


def test_stateless_exit_handler_output_belongs_to_completed_cell(live):
    live.cfg["python_repl"] = "stateless"
    code = "import atexit, sys\n_ = atexit.register(print, 'on exit', file=sys.stderr)\nprint('during')"
    result = live.tool_python({"code": code}, 1)
    assert result.startswith("during\non exit\n[exit 0")
