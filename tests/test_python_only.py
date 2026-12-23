"""Python as the only tool: real worker and shell, offline model APIs."""
import json
from pathlib import Path

import pytest

from fake_providers import FakeAnthropic, FakeChat, text, tool_use
from fakes import FakeResponses, call, custom, make_session, meta, run_runner, say, transcript
from freehand import cli, control, session
from freehand.runtime.agent import Agent
from test_progress_updates import agent


@pytest.mark.parametrize("mode", ["stateful-only", "stateless-only"])
@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
def test_python_only_across_providers(tmp_path, mode, provider):
    tools = [("bash", {"command": "touch bad"}), ("write_file", {"path": "bad", "content": "bad"}),
             ("python", {"code": "x = bash('echo 41')\nwrite_file('count', x.stdout)", "description": "Write count"}),
             ("python", {"code": "edit_file('count', '41', '42')\nint(x.stdout) + 1", "description": "Update count"})]
    srv = {"openai-responses": lambda: FakeResponses([[call(n, i, **a) for i, (n, a) in enumerate(tools)],
                                                      [say("done")]]),
           "openai-chat": lambda: FakeChat([{"tool_calls": tools}, {"content": "done"}]),
           "anthropic": lambda: FakeAnthropic([[tool_use(n, i, **a) for i, (n, a) in enumerate(tools)],
                                               [text("done")]])}[provider]()
    a = agent(tmp_path, srv, provider, python_repl=mode, file_tools={"enabled": True}, tool_descriptions=True)
    try:
        assert a.submit("change") == ("replied", "done")
        assert "Tool: python." in a.prompt and "bash" not in a.prompt
        assert ("every successful Python cell" in a.prompt) == (mode == "stateful-only")
        for request in srv.requests:
            spec, = [s.get("function", s) for s in request["tools"]]
            assert spec["name"] == "python"
            assert spec.get("parameters", spec.get("input_schema"))["required"] == ["code", "description"]
            for name in ("bash(", "read_file(", "write_file(", "edit_file(", "apply_patch("):
                assert name in spec["description"]
            assert "read_file('app.py', 40, 80, numbered=True)" in spec["description"]
            assert "expected=source.text" in spec["description"]
            assert 'apply_patch("""*** Begin Patch\n' in spec["description"]
        assert (tmp_path / "work/count").read_text() == "42\n" and not (tmp_path / "work/bad").exists()
        assert a.meta["python_calls"] == 2 and a.meta["bash_calls"] == 0
        results = [e for e in control.history(a.h) if e["type"] == "tool"]
        assert [e["status"] for e in results[:2]] == ["not run", "not run"]
        assert results[2]["ok"] and "+41" in results[2]["output"]
        if mode == "stateful-only":
            assert results[3]["output"] == "42" and a._python is not None
        else:
            assert "NameError" in results[3]["output"] and a._python is None
    finally:
        a.close_python()
        srv.close()


@pytest.mark.parametrize("mode", ["stateful-only", "stateless-only", "stateful"])
def test_chat_request_extra_cannot_advertise_disabled_tools(tmp_path, mode):
    bash = {"type": "function", "function": {"name": "bash"}}
    extra = {"tools": [bash], "tool_choice": bash, "functions": [bash["function"]],
             "function_call": bash["function"], "temperature": 0.25}
    srv = FakeChat([{"content": "done"}])
    try:
        a = agent(tmp_path, srv, "openai-chat", python_repl=mode, request_extra=extra)
        assert a.submit("test") == ("replied", "done")
        request, = srv.requests
        assert a.cfg["request_extra"] == extra and request["temperature"] == 0.25
        if mode == "stateful":
            assert all(request[k] == v for k, v in extra.items())
        else:
            spec, = request["tools"]
            assert spec["function"]["name"] == "python" and "code" in spec["function"]["parameters"]["required"]
            assert not {"tool_choice", "functions", "function_call"}.intersection(request)
    finally:
        srv.close()


@pytest.mark.parametrize("mode,tool,plan,format_", [
    ("stateful-only", "python", False, "function"), ("stateless-only", "python", False, "function"),
    ("stateful-only", "python", True, "function"),
    ("off", "bash", False, "function"), ("off", "bash", True, "function"),
    ("stateful-only", "python", True, "custom"), ("stateless-only", "python", False, "custom"),
])
def test_connectivity_check_asks_for_an_available_tool(monkeypatch, capsys, mode, tool, plan, format_):
    session.save_setting("python_repl", mode)
    session.save_setting("python_tool_format", format_)
    monkeypatch.setattr(session, "refresh_models", lambda *args: [{"slug": "fake"}])
    args = ({"code": "print('freehand-check'); read_file('check_token.txt')"} if tool == "python" else
            {"command": "echo freehand-check && cat check_token.txt"})
    item = custom(1, args["code"]) if format_ == "custom" else call(tool, 1, **args)
    srv = FakeResponses([[item], [say("ok")]])
    try:
        if plan:
            monkeypatch.setitem(cli.runtime.DEFAULT_CONFIG, "api_base", srv.url)
            monkeypatch.setattr(cli.auth.Store, "active", lambda self: {"subject": "fake", "refresh_token": True})
            monkeypatch.setattr(cli.auth.Store, "access_token", lambda *args: "")
            monkeypatch.setattr(cli.auth, "list_models", lambda *args: [{"slug": "fake"}])
            monkeypatch.setattr(cli, "reasoning_round_trip", lambda *args: (True, "ok"))
        rc = cli.main(["check", "--api-base", srv.url, "--model", "fake"])
        first, second = srv.requests
        assert [spec["name"] for spec in first["tools"]] == [tool]
        assert first["tools"][0]["type"] == format_
        task = first["input"][0]["content"][0]["text"]
        assert f"Call the {tool} tool" in task and next(iter(args.values())) in task
        output, = [i["output"] for i in second["input"] if i["type"] == item["type"] + "_output"]
        assert output.startswith("freehand-check\nok\n[exit 0,")
        assert rc == 0 and f"{format_} tool call ({tool}) accepted and executed" in capsys.readouterr().out
    finally:
        srv.close()


@pytest.mark.parametrize("kind", ["custom_tool_call_output", "function_call_output"])
def test_connectivity_check_only_trusts_local_tool_results(monkeypatch, capsys, kind):
    monkeypatch.setattr(session, "refresh_models", lambda *args: [{"slug": "fake"}])
    item = call("bash", 1, command="exit 1")
    supplied = {"type": kind, "call_id": item["call_id"], "output": "freehand-check\nok\n[exit 0, 0s]"}
    srv = FakeResponses([[item, supplied], [say("ok")]])
    try:
        assert cli.main(["check", "--api-base", srv.url, "--model", "fake"]) == 1
        assert "✗ function tool call (bash)" in capsys.readouterr().out
        assert supplied not in srv.requests[1]["input"]
    finally:
        srv.close()


def test_connectivity_check_does_not_accept_a_failed_cell(monkeypatch, capsys):
    session.save_setting("python_repl", "stateful-only")
    monkeypatch.setattr(session, "refresh_models", lambda *args: [{"slug": "fake"}])
    srv = FakeResponses([[call("python", 1, code="print('freehand-check'); read_file('missing')")], [say("ok")]])
    try:
        assert cli.main(["check", "--api-base", srv.url, "--model", "fake"]) == 1
        assert "✗ function tool call (python)" in capsys.readouterr().out
    finally:
        srv.close()


def test_one_setting_works_in_new_sessions_and_copied_runtime(tmp_path):
    session.save_setting("python_repl", "stateful-only")
    d = session.create(tmp_path, interactive=True)
    a = Agent(d)
    a.start()
    assert [t["name"] for t in a.tools] == ["python"]
    patch = "*** Begin Patch\n*** Update File: value\n@@\n-old\n+new\n*** End Patch"
    code = f"write_file('value', 'old')\napply_patch({patch!r})"
    srv = FakeResponses([[call("python", 1, code=code)], [call("python", 2, code="bash('cat value')")],
                         [call("python", 3, code="bash.last.stdout.upper()")], [say("done")]])
    try:
        h = make_session(tmp_path, srv.url, python_repl="stateful-only")
        assert run_runner(h).returncode == 0
        assert meta(h)["python_calls"] == 3
        results = [i["output"] for i in transcript(h) if i.get("type") == "function_call_output"]
        assert "-old" in results[0] and "+new" in results[0]
        assert results[1].startswith("new\n[exit 0") and results[2].startswith("'NEW'\n[exit 0")
        assert "description" not in srv.requests[0]["tools"][0]["parameters"]["properties"]
    finally:
        srv.close()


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


@pytest.mark.parametrize("mode", ["stateful-only", "stateless-only"])
def test_read_file_is_a_python_helper_only(live, mode):
    live.cfg.update(python_repl=mode)
    code = r'''write_file('value', 'first\nsecond\nthird\n')
source = read_file('value')
edit_file('value', 'second', 'changed', expected=source.text)
read_file('value', 2, 2, numbered=True)'''
    assert live.tool_python({"code": code}, 1).startswith("2: changed\n[exit 0")
    assert live.tool_python({"code": "read_file('value', -1)"}, 2).startswith("third\n[exit 0")
    ranges = "read_file('value', [(1, 1), (3, -1)])"
    assert live.tool_python({"code": ranges}, 3).startswith("first\n--\nthird\n[exit 0")
    spec, = live.tools
    assert spec["name"] == "python"
    assert "read_file(path, start=1, end=None, *, numbered=False)" in spec["description"]
    assert "read_file('app.py', [(40, 80), (120, -1)])" in spec["description"]


def test_python_patch_example_runs_verbatim(live):
    spec, = live.tools
    _, marker, body = spec["description"].partition('apply_patch("""')
    assert marker and "*** Move to:" in spec["description"]
    example = marker + body.split('""")', 1)[0] + '""")'
    code = "write_file('app.py', 'def timeout():\\n    return 10\\n')\n" + example
    assert "-    return 10\n+    return 20" in live.tool_python({"code": code}, 1)
    assert (Path(live.cfg["workdir"]) / "app.py").read_text() == "def timeout():\n    return 20\n"


def test_unassigned_results_survive_truncation_and_later_commands(live, monkeypatch):
    monkeypatch.setenv("EXCLUDED", "must not reach shell")
    live.cfg["tool_output_max_chars"] = 200
    code = '''import os
os.mkdir('sub')
os.chdir('sub')
assert bash('pwd').stdout.strip() == os.getcwd()
assert bash('pwd', cwd='..').stdout.strip() == os.path.dirname(os.getcwd())
assert bash('echo "$WORKER_VAR$EXCLUDED"').lines() == ['yes']
bash('printf "[1,2,3]"; echo warning >&2')'''
    assert live.tool_python({"code": code}, 1).startswith("[1,2,3]\nwarning\n[exit 0")
    code = '''assert bash.last is bash.get('35.1', 3)
assert bash.last.json() == [1, 2, 3] and bash.last.stderr == 'warning\\n'
bash('printf "%04000d" 1')'''
    assert "truncated" in live.tool_python({"code": code}, 2)
    live.meta["turn"] += 1
    code = '''bash('echo later')
assert bash.get('35.2').stdout == '0' * 3999 + '1'
assert bash.get('35.1', 2).lines() == ['yes']
bash.get('35.1').json()'''
    assert live.tool_python({"code": code}, 1).startswith("[1, 2, 3]\n[exit 0")
    assert live.tool_python({"code": "bash.last is None", "reset": True}, 2).startswith("True\n")


def test_failure_and_check_preserve_shell_result(live):
    result = live.tool_python({"code": "bash('echo err >&2; exit 7')"}, 1)
    assert "err" in result and "[exit 7," in result
    assert "CalledProcessError" in live.tool_python({"code": "bash('exit 5', check=True)"}, 2)
    assert live.tool_python({"code": "bash.last.returncode, bash.get('35.1').returncode"}, 3).startswith("(5, 7)")
    code = "bash = 1; edit_file = 2; write_file = 3; apply_patch = 4"
    live.tool_python({"code": code}, 4)
    assert live.tool_python({"code": "bash + edit_file + write_file + apply_patch"}, 5).startswith("10\n")
    assert "[exit 0" in live.tool_python({"code": "write_file('new', 'text')", "reset": True}, 6)
    assert (Path(live.cfg["workdir"]) / "new").read_text() == "text"


def test_timeout_discards_worker_and_helpers_are_recreated(live):
    out = live.tool_python({"code": "bash('sleep 20')", "timeout_s": 1}, 1)
    assert "1s timeout" in out and "state discarded" in out and live._python is None
    assert live.tool_python({"code": "bash.last is None"}, 2).startswith("True\n")


@pytest.mark.parametrize("enabled", [False, True])
def test_hybrid_globals_are_opt_in(live, enabled):
    live.cfg.update(python_repl="stateful", file_tools={"enabled": enabled})
    native = ["write_file", "edit_file", "apply_patch"]
    names = ["bash", "read_file", *native]
    code = f"[name in globals() for name in {json.dumps(names)}]"
    assert live.tool_python({"code": code}, 1).startswith(str([enabled] * len(names)))
    assert [s["name"] for s in live.tools] == ["bash", "python"] + (native if enabled else [])
    assert ("read_file(" in live.tools[1]["description"]) == enabled
    assert ('apply_patch("""' in live.tools[1]["description"]) == enabled


def test_parallel_shell_results_have_independent_history(live):
    code = '''from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(bash, [f"printf '%0500000d' {i}; echo {i} >&2" for i in range(4)]))
for i, r in enumerate(results):
    assert r.stdout == str(i).zfill(500000) and r.stderr == f"{i}\\n"
assert sorted(bash.get('35.1', i).stderr for i in range(4)) == [r.stderr for r in results]'''
    assert live.tool_python({"code": code}, 1).startswith("[exit 0,")
