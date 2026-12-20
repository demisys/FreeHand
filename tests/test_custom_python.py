"""Raw Python on Responses, exercised with offline model replies and the real worker."""
import json

import pytest

from fake_providers import _Server
from fakes import FakeResponses, call, custom, make_session, run_runner, say, send_json, transcript
from freehand import control, session
from freehand.runtime import compaction, providers
from freehand.runtime.agent import Agent, tool_specs
from test_progress_updates import agent


RAW = {"python_repl": "stateful-only", "python_tool_format": "custom"}


@pytest.mark.parametrize("mode,stream", [("stateful-only", True), ("stateless-only", False)])
def test_custom_python_round_trip(tmp_path, mode, stream):
    code = 'x = 41\nwrite_file("text", r"""line 1\n"quoted" \\path""")\nprint(x)\n'
    srv = FakeResponses([[custom(1, code)], [custom(2, "x + 1")], [say("done")]])
    a = agent(tmp_path, srv, python_repl=mode, python_tool_format="custom", stream=stream, tool_descriptions=True,
              file_tools={"enabled": True}, parallel_tool_calls=True)
    try:
        seen = []
        a.observer = lambda kind, data: seen.append((kind, data))
        assert a.submit("write") == ("replied", "done")
        first, second, third = srv.requests
        description = tool_specs(a.user, mode)[0]["description"]
        assert first["tools"] == [{"type": "custom", "name": "python", "description": description}]
        assert not any(r["parallel_tool_calls"] for r in srv.requests)
        assert first["stream"] is stream
        assert (tmp_path / "work/text").read_text() == 'line 1\n"quoted" \\path'
        assert next(d["args"] for k, d in seen if k == "tool_start") == {"code": code}
        assert a.meta["python_calls"] == 2 and a.meta["bash_calls"] == 0
        assert custom(1, code) in transcript(a.h)
        item, result = second["input"][-2:]
        assert item == {k: v for k, v in custom(1, code).items() if k != "id"}
        assert result["type"] == "custom_tool_call_output" and result["call_id"] == item["call_id"]
        assert result["output"].startswith("41\n[exit 0,") and result["output"].endswith("[tool 1.1]")
        assert control.item_summary(item)["kind"] == "call" and "write_file" in control.item_summary(item)["preview"]
        assert control.item_summary(result)["kind"] == "result"
        last = third["input"][-1]["output"]
        assert last.startswith("42\n") if mode == "stateful-only" else "NameError" in last
        assert not a.provider.open_calls(a.items)
    finally:
        a.close_python()
        srv.close()


def test_custom_configuration_and_provider_switch(tmp_path):
    for key, value in RAW.items():
        session.save_setting(key, value)
    a = Agent(session.create(tmp_path, interactive=True))
    a.start()
    assert a.tools[0]["type"] == "custom"
    a.items = [custom(1, 'print("ok")'), {"type": "custom_tool_call_output", "call_id": "call_1", "output": "ok"}]
    a.switch_api("other", providers.CHAT)
    assert a.tools[0]["type"] == "function"
    tc = a.items[0]["tool_calls"][0]
    assert json.loads(tc["function"]["arguments"]) == {"code": 'print("ok")'}
    assert a.items[1] == {"role": "tool", "tool_call_id": tc["id"], "content": "ok"}
    a.switch_api("original", providers.RESPONSES)
    assert a.tools[0]["type"] == "custom" and not a.provider.open_calls(a.items)


@pytest.mark.parametrize("mode,format_", [("off", "custom"), ("stateful", "custom"), ("stateless", "custom"),
                                         ("stateful-only", "function"), ("stateless-only", "bad")])
def test_unadvertised_custom_call_cannot_execute(tmp_path, mode, format_):
    srv = FakeResponses([[custom(1, 'open("bad", "w")')], [say("done")]])
    try:
        a = agent(tmp_path, srv, python_repl=mode, python_tool_format=format_)
        assert a.submit("test") == ("replied", "done")
        first, second = srv.requests
        assert all(t["type"] == "function" for t in first["tools"]) and first["parallel_tool_calls"]
        assert second["input"][-1]["type"] == "custom_tool_call_output"
        assert "unknown tool" in second["input"][-1]["output"]
        assert not (tmp_path / "work/bad").exists() and not a.meta.get("python_calls")
    finally:
        srv.close()


def test_custom_rejects_mismatched_formats_invalid_inputs_and_incomplete_source(tmp_path):
    code = 'write_file("bad", "not run")'
    replies = [
        ("incomplete", [custom(1, code)]),
        ("completed", [{**custom(2, code), "status": "incomplete"}]),
        ("completed", [custom(3, {"code": code})]),
        ("completed", [call("python", 4, code=code, timeout_s=10, reset=True)]),
        ("completed", [{**custom(5, code), "name": "bash"}]),
        ("completed", [say("done")]),
    ]

    def respond(handler, k, body):
        status, output = replies[k]
        send_json(handler, 200, {"status": status, "output": output, "model": "fake", "usage": {}})

    srv = _Server(respond)
    a = agent(tmp_path, srv, **RAW, stream=False)
    try:
        assert a.submit("test") == ("replied", "done")
        assert not (tmp_path / "work/bad").exists() and a._python is None and not a.meta.get("python_calls")
        results = [i for i in srv.requests[-1]["input"] if "output" in i]
        assert [(r["type"], r["call_id"]) for r in results] == [
            (item["type"] + "_output", item["call_id"]) for _, (item,) in replies[:-1]]
        assert all("not run" in r["output"] for r in results[:2])
        assert [e["status"] for e in control.history(a.h) if e["type"] == "tool"] == ["not run"] * 5
    finally:
        a.close_python()
        srv.close()


def test_custom_trim_in_copied_runtime(tmp_path):
    edit = 'context.beginTrim()\ncontext.replace("1.1", "retained fact")\ncontext.save()'
    srv = FakeResponses([[custom(1, "print(42)")], [custom(2, edit)], [say("done")]])
    try:
        h = make_session(tmp_path, srv.url, **RAW)
        assert run_runner(h).returncode == 0
        sent = srv.requests[-1]["input"]
        assert not any(i["type"] in ("custom_tool_call", "custom_tool_call_output", "reasoning") for i in sent)
        summary, = [item for item in sent if item.get("role") == "assistant"]
        assert summary["content"][0]["text"] == "[Tool summary] retained fact"
    finally:
        srv.close()


def test_interrupt_closes_a_custom_call_before_next_request(tmp_path):
    srv = FakeResponses([[custom(1, "print(42)")], [say("ok")]])
    a = agent(tmp_path, srv, **RAW)

    def stop(kind, data):
        if kind == "tool_start":
            raise KeyboardInterrupt

    try:
        a.observer = stop
        with pytest.raises(KeyboardInterrupt):
            a.submit("run")
        a.observer = None
        assert a.submit("stop") == ("replied", "ok")
        result, = [i for i in srv.requests[-1]["input"] if i.get("type") == "custom_tool_call_output"]
        assert result["call_id"] == "call_1" and "interrupted" in result["output"]
    finally:
        srv.close()


def test_mixed_repair_compaction_and_anthropic_conversion():
    api = providers.Responses()
    items = [call("python", 1, code="print(1)"), custom(2, "print(2)"), api.tool_result("call_python_1", "one"),
             api.note("later")]
    assert api.open_calls(items) == ["call_2"]
    assert api.pair_calls(items, "missing") == 1 and not api.open_calls(items)
    assert items[3] == {"type": "custom_tool_call_output", "call_id": "call_2", "output": "missing"}
    assert compaction.boundaries(items) == [0]
    summary = compaction.serialize(items, api)
    assert "print(2)" in summary and "[Tool result]: missing" in summary
    converted = providers.to_anthropic(items)
    block = converted[0]["content"][1]
    assert block["input"] == {"code": "print(2)"}
    assert converted[2]["content"][0] == {"type": "tool_result", "tool_use_id": block["id"], "content": "missing"}
