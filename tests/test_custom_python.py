"""Raw Python on Responses, exercised with offline model replies and the real worker."""
import json

import pytest

from fake_providers import _Server
from fake_ws import FakeResponsesWS
from fakes import FakeResponses, call, custom, make_session, run_runner, say, send_json, stream_events, transcript
from freehand import control, session
from freehand.runtime import compaction, context_edit, providers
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
        instructions = " ".join(first["instructions"].split())
        assert "custom_tool_call (name, input as raw Python source)" in instructions
        assert "custom_tool_call_output (output). Calls and results share call_id." in instructions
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
    assert "tool_call_id" in a.prompt and "custom_tool_call" not in a.prompt
    tc = a.items[0]["tool_calls"][0]
    assert json.loads(tc["function"]["arguments"]) == {"code": 'print("ok")'}
    assert a.items[1] == {"role": "tool", "tool_call_id": tc["id"], "content": "ok"}
    a.switch_api("original", providers.RESPONSES)
    assert a.tools[0]["type"] == "custom" and not a.provider.open_calls(a.items)
    assert "custom_tool_call_output" in a.prompt
    assert a.provider.body(a, False)["input"] == [
        {"type": "custom_tool_call", "call_id": "call_1", "name": "python", "input": 'print("ok")'},
        {"type": "custom_tool_call_output", "call_id": "call_1", "output": "ok"},
    ]


@pytest.mark.parametrize("other", [providers.ANTHROPIC, providers.CHAT, providers.COPILOT])
def test_mixed_python_history_keeps_its_original_format_across_apis(other):
    api = providers.Responses()
    items = [custom(1, "x = 1"), api.tool_result("call_1", "first", custom=True),
             call("python", 2, code="x = 2"), api.tool_result("call_python_2", "second")]
    converted = providers.convert(items, providers.RESPONSES, other)
    wire = providers._wire_items(converted)
    if other == providers.ANTHROPIC:
        assert wire[0]["content"] == [
            {"type": "tool_use", "id": "call_1", "name": "python", "input": {"code": "x = 1"}}]
    else:
        assert wire[0]["tool_calls"] == [{"type": "function", "id": "call_1", "function": {
            "name": "python", "arguments": json.dumps({"code": "x = 1"})}}]
    back = providers.convert(converted, other, providers.RESPONSES)
    assert back == [{k: v for k, v in it.items() if k != "id"} for it in items]


@pytest.mark.parametrize("mode,format_", [("off", "custom"), ("stateful", "custom"), ("stateless", "custom"),
                                         ("stateful-only", "function"), ("stateless-only", "bad")])
def test_unadvertised_custom_call_cannot_execute(tmp_path, mode, format_):
    srv = FakeResponses([[custom(1, 'open("bad", "w")')], [say("done")]])
    try:
        a = agent(tmp_path, srv, python_repl=mode, python_tool_format=format_)
        assert a.submit("test") == ("replied", "done")
        first, second = srv.requests
        assert all(t["type"] == "function" for t in first["tools"]) and first["parallel_tool_calls"]
        assert "function_call_output" in first["instructions"] and "custom_tool_call" not in first["instructions"]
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
        markdown = session.export_markdown(a.h)
        assert markdown.count("the response was cut off before this call was complete; it was not run") == 2
    finally:
        a.close_python()
        srv.close()


@pytest.mark.parametrize("limit,expected,requests", [(0.004, "stopped_max_cost", 1), (None, "replied", 2)])
@pytest.mark.parametrize("raw", [True, False])
def test_invalid_completed_call_counts_against_budget_before_retry(tmp_path, raw, limit, expected, requests):
    item = custom(1, "print(1)") if raw else call("bash", 1, command="echo one")
    srv = FakeResponses([[{**item, "call_id": ""}], [say("done")]])
    a = agent(tmp_path, srv, **(RAW if raw else {}), max_cost_usd=limit, stream=False)
    a._sleep = lambda seconds: None
    try:
        assert a.submit("test")[0] == expected
        assert len(srv.requests) == a.meta["model_calls"] == requests
        assert a.meta["input_tokens"] == (1000 if limit else 2001)
        assert a.meta["output_tokens"] == 50 * requests
        assert not a.meta.get("tool_calls")
    finally:
        srv.close()


@pytest.mark.parametrize("transport", ["json", "sse", "websocket"])
@pytest.mark.parametrize("raw", [True, False])
def test_responses_refusal_precedes_call_validation(tmp_path, transport, raw):
    refusal = {**say(""), "content": [{"type": "refusal", "refusal": "Declined."}]}
    item = custom(1, "print(1)") if raw else call("bash", 1, command="echo one")
    ws = transport == "websocket"
    srv = (FakeResponsesWS if ws else FakeResponses)([[refusal, {**item, "call_id": None}], [say("retried")]])
    a = agent(tmp_path, srv, **(RAW if raw else {}), stream=transport != "json", mid_turn_steering=ws)
    a.steerable = ws
    a._sleep = lambda seconds: None
    try:
        status, _ = a.submit("test")
        assert status == "stopped_refusal" and len(srv.creates if ws else srv.requests) == 1
        assert not any(i.get("type") in providers.RESPONSE_CALLS for i in a.items)
    finally:
        srv.close()


@pytest.mark.parametrize("ws", [False, True], ids=["sse", "websocket"])
@pytest.mark.parametrize("fault", ["incomplete-event", "incomplete-item", "different-source", "duplicate-done",
                                  "conflicting-done", "duplicate-id", "duplicate-item-id", "terminal-conflict",
                                  "terminal-refusal", "input-matches", "input-conflict", "input-wrong-id"])
def test_streamed_custom_source_must_be_complete_and_run_once(tmp_path, monkeypatch, ws, fault):
    code = 'with open("marker", "a") as f: f.write("x")'
    item = custom(1, code)

    def events(response):
        for event in stream_events(response):
            if event.get("item") == item:
                if fault.startswith("input-"):
                    yield {"type": "response.custom_tool_call_input.done", "output_index": event["output_index"],
                           "item_id": "other" if fault == "input-wrong-id" else item["id"],
                           "input": "print(0)" if fault == "input-conflict" else code}
                if fault == "duplicate-done":
                    yield event
                if fault == "conflicting-done":
                    yield {**event, "item": {**item, "input": "print(123)"}}
                if fault == "duplicate-id":
                    yield {**event, "output_index": event["output_index"] + 1, "item": {**item, "id": "ctc_other"}}
                if fault == "duplicate-item-id":
                    yield {**event, "output_index": event["output_index"] + 1, "item": {**item, "call_id": "other"}}
            if event["type"] == "response.completed" and item in response["output"]:
                if fault == "incomplete-event":
                    event["type"] = "response.incomplete"
                elif fault not in ("duplicate-id", "duplicate-item-id"):
                    final = dict(item)
                    if fault == "incomplete-item":
                        final["status"] = "incomplete"
                    if fault == "different-source":
                        final["input"] += " + 1"
                    event["response"]["output"] = [final if i == item else i for i in response["output"]]
                    if fault == "terminal-conflict":
                        event["response"]["output"].append({**item, "input": "print(0)"})
                    if fault == "terminal-refusal":
                        event["response"]["output"].append({**say(""), "content": [{"type": "refusal"}]})
            yield event

    monkeypatch.setattr("fake_ws.stream_events" if ws else "fakes.stream_events", events)
    srv = (FakeResponsesWS if ws else FakeResponses)([[item], [say("done")]])
    a = agent(tmp_path, srv, **RAW, mid_turn_steering=ws)
    a.steerable = ws
    a._sleep = lambda seconds: None
    try:
        status, reply = a.submit("test")
        if fault == "terminal-refusal":
            assert status == "stopped_refusal" and len(srv.creates if ws else srv.requests) == 1
        else:
            assert (status, reply) == ("replied", "done")
        marker = tmp_path / "work/marker"
        if fault in ("duplicate-done", "input-matches"):
            assert marker.read_text() == "x"
            assert sum(i["type"] == "custom_tool_call" for i in a.items) == 1
        else:
            assert not marker.exists() and not a.meta.get("python_calls")
        assert not a.provider.open_calls(a.items)
    finally:
        a.close_python()
        srv.close()


@pytest.mark.parametrize("field,value", [("call_id", None), ("call_id", ""), ("call_id", []), ("name", {})])
def test_malformed_custom_identity_is_retried_without_running_or_replaying(tmp_path, field, value):
    bad = {**custom(1, 'write_file("bad", "not run")'), field: value}
    srv = FakeResponses([[bad], [say("done")]])
    a = agent(tmp_path, srv, **RAW, stream=False)
    a._sleep = lambda seconds: None
    try:
        assert a.submit("test") == ("replied", "done")
        assert not (tmp_path / "work/bad").exists() and not a.meta.get("python_calls")
        assert srv.requests[1]["input"] == srv.requests[0]["input"]
        assert Agent(a.h).start()
    finally:
        a.close_python()
        srv.close()


@pytest.mark.parametrize("use", ["compact", "convert", "trim"])
def test_old_malformed_custom_pair_does_not_break_resume(tmp_path, use):
    a = Agent(make_session(tmp_path, "http://127.0.0.1:1"))
    a.start()
    a.items = [a.provider.note("before"), {**custom(1, "print(42)"), "call_id": []},
               {"type": "custom_tool_call_output", "call_id": [], "output": "unknown tool python"},
               a.provider.note("after")]
    a.save_transcript()
    a.save_meta()
    resumed = Agent(a.h)
    assert resumed.start()
    assert resumed.provider.body(resumed, False)["input"] == [a.items[0], a.items[-1]]
    assert resumed.items == a.items
    if use == "compact":
        assert compaction.boundaries(resumed.items + [say("ok")])[-1] == len(resumed.items)
    elif use == "convert":
        resumed.switch_api("other", providers.CHAT)
        assert [i["role"] for i in resumed.items] == ["user", "user"]
        resumed.switch_api("original", providers.RESPONSES)
        assert not resumed.provider.open_calls(resumed.items)
    else:
        malformed = [{**i, "call_id": [1]} for i in resumed.items[1:3]]
        assert context_edit.rewrite(malformed, {}, set()) == malformed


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
