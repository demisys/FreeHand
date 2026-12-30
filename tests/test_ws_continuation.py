"""Responses WebSocket continuations, against a latest-response-only server."""
from __future__ import annotations

import base64
import json
import threading
import uuid
from types import SimpleNamespace

import pytest

import fake_ws
from fake_ws import FakeResponsesWS
from fakes import call, custom, make_session, say, transcript
from freehand import session
from freehand.runtime import agent as runtime, calltrace, providers, wsclient


@pytest.fixture
def srv():
    server = FakeResponsesWS([])
    try:
        yield server
    finally:
        server.close()


def start(tmp_path, srv, **settings):
    config = {"mid_turn_steering": True, "websocket_continuation": True,
              "model": "gpt-6.3-astra", "auth": "none", **settings}
    agent = runtime.Agent(make_session(tmp_path, srv.url, **config))
    agent.steerable = True
    agent.start()
    return agent


def test_continuations_reconstruct_full_trace_with_images_and_multiple_tool_results(tmp_path, srv):
    agent = start(tmp_path, srv, cache_instructions=True)
    reasoning = {"type": "reasoning", "id": "rs1", "summary": [], "encrypted_content": "enc1"}
    srv.script = [[reasoning, {**say("Checking."), "phase": "commentary"},
                   call("bash", 1, command="echo one"), call("bash", 2, command="echo two")],
                  [call("bash", 3, command="echo three")], [say("done")], [say("next")]]
    image = runtime.image_part(b"\x89PNG\r\n\x1a\n" + b"pixel" * 5000)
    assert agent.submit("check", [image]) == ("replied", "done")
    assert srv.connections == 1 and srv.pings == 2
    first, second, third = srv.creates
    assert "previous_response_id" not in first
    assert second["previous_response_id"] == "resp1" and third["previous_response_id"] == "resp2"
    assert [i["type"] for i in second["input"]] == ["function_call_output"] * 2
    assert [i["type"] for i in third["input"]] == ["function_call_output"]
    assert agent.meta["input_tokens"] == 300 and agent.meta["model_calls"] == 3
    trace = calltrace.Reader(agent.trace.dir)
    notes = [note for note in trace.notes if note["kind"] == "websocket_send"]
    assert [note["incremental"] for note in notes] == [False, True, True]
    for n, request in enumerate(srv.creates, 1):
        assert trace.check(n)
        assert notes[n - 1]["bytes"] == len(json.dumps(request).encode())
        effective = {**request, "input": srv.inputs[n - 1]}
        assert {k: v for k, v in effective.items() if k not in ("type", "previous_response_id")} == {
            k: v for k, v in trace.body(n).items() if k != "stream"}
    assert notes[2]["bytes"] < trace.requests[3]["bytes"] / 2
    assert agent.submit("again") == ("replied", "next")
    assert srv.connections == 2 and "previous_response_id" not in srv.creates[-1]


def test_custom_tool_continues_then_recovers_a_rejected_parent(tmp_path, srv):
    agent = start(tmp_path, srv, python_tool_format="custom", python_repl="stateless-only", stream_max_retries=0)
    srv.script = [[custom(1, "print(23)")], {"status": 400, "error": {"code": "previous_response_not_found"}},
                  [custom(2, "print(42)")], [say("done")]]
    assert agent.submit("run") == ("replied", "done")
    assert [r.get("previous_response_id") for r in srv.creates] == [None, "resp1", None, "resp2"]
    assert srv.inputs[1] == srv.inputs[2] and srv.connections == 2
    assert [i["type"] for i in srv.creates[1]["input"]] == ["custom_tool_call_output"]
    assert not srv.http and agent.meta["tool_calls"] == 2 and agent.meta["model_calls"] == 3


@pytest.mark.parametrize("key", ["websocket_fragmentation", "websocket_compression", "http_zstd"])
def test_upload_experiments_are_opt_in(tmp_path, key):
    assert not session.new_config(tmp_path, interactive=True).get(key)
    assert session.new_config(tmp_path, interactive=True, settings={key: True})[key] is True


def test_continuation_is_opt_in(tmp_path):
    assert not session.new_config(tmp_path, interactive=True).get("websocket_continuation")
    settings = {"websocket_continuation": True}
    assert session.new_config(tmp_path, interactive=True, settings=settings)["websocket_continuation"] is True


@pytest.mark.parametrize("enabled", [True, False])
def test_new_session_honors_the_steering_setting_that_gates_continuation(tmp_path, enabled):
    settings = {"model": "gpt-6.3-astra", "mid_turn_steering": enabled, "websocket_continuation": True,
                "api_base": "http://localhost:4000/v1" if enabled else providers.Responses.api_base}
    config = session.new_config(tmp_path, interactive=True, settings=settings)
    agent = SimpleNamespace(cfg=config, steerable=True)
    assert providers.Responses().steerable(agent) is enabled
    agent.steerable = False
    assert not providers.Responses().steerable(agent)


@pytest.mark.parametrize("settings", [{"websocket_continuation": False}, {"status_line": True}])
def test_per_call_status_is_not_retained(tmp_path, srv, settings):
    agent = start(tmp_path, srv, **settings)
    srv.script = [[call("bash", k, command="echo hello")] for k in range(2)] + [[say("done")]]
    assert agent.submit("run") == ("replied", "done")
    assert "previous_response_id" not in srv.creates[2]
    assert json.dumps(srv.inputs[2]).count("[harness] turn") == int(bool(settings.get("status_line")))
    if not settings.get("status_line"):
        assert srv.connections == 3


def first_step(agent, srv, output=None, **response):
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "run"}]))
    srv.script = [{"output": [say("one")] if output is None else output, "response": response}, [say("two")]]
    result = agent.call_model()
    kept, _, _ = agent.provider.digest(result, agent.cfg["keep_reasoning_items"])
    agent.items.extend(kept)
    agent.items.append(agent.provider.note("next"))


@pytest.mark.parametrize("change", ["model", "instructions", "tools", "tier", "edit", "trim", "no_suffix",
                                    "transformations", "incomplete", "dropped", "empty", "reasoning", "refusal",
                                    "persistent", "auth", "expired"])
def test_only_an_unchanged_prefix_and_lossless_output_can_continue(tmp_path, srv, change, monkeypatch):
    agent = start(tmp_path, srv, keep_reasoning_items=change != "reasoning")
    responses = {"transformations": {"input_transformations": [{"action": "removed", "type": "reasoning"}]},
                 "incomplete": {"status": "incomplete"}, "refusal": {"refusal": {"type": "refusal"}}}
    outputs = {"dropped": [{**say("ok"), "unknown": "not replayed"}], "empty": [],
               "reasoning": [{"type": "reasoning", "encrypted_content": "enc"}, say("ok")]}
    if change == "persistent":
        monkeypatch.setattr(providers.Responses, "api_base", srv.url)
        monkeypatch.setattr(agent, "credentials", lambda force_refresh: (None, "api_key"))
        agent.cfg.update(reasoning_effort="persistent", auth="api_key")
    first_step(agent, srv, outputs.get(change), **responses.get(change, {}))
    if change == "instructions":
        agent.prompt += " New instructions."
    elif change == "tools":
        agent.cfg["tool_descriptions"] = True
    elif change == "model":
        agent.cfg["model"] = "other"
    elif change == "tier":
        agent.cfg["service_tier"] = "priority"
    elif change == "edit":
        agent.items[0]["content"][0]["text"] = "edited"
    elif change == "trim":
        agent.items.pop(0)
    elif change == "no_suffix":
        agent.items.pop()
    elif change == "expired":
        agent.provider._parent = agent.provider._parent._replace(opened=0)
    try:
        if change == "auth":
            agent._send_once(uuid.uuid4().hex, "api_key")
        else:
            agent.call_model()
    finally:
        agent._rest()
    assert "previous_response_id" not in srv.creates[1]
    assert srv.creates[1]["input"] == agent.provider.body(agent, False)["input"]


@pytest.mark.parametrize("stale", ["before_created", "after_created", "replayed_created", "old_item",
                                  "untagged_overwrite", "untagged_extra", "terminal_only", "incomplete"])
def test_reused_socket_cannot_replay_an_old_tool_call(tmp_path, srv, monkeypatch, stale):
    agent = start(tmp_path, srv, stream_max_retries=1)
    streamed = []
    agent.stream_listener = lambda kind, event: streamed.append(event)
    tool = call("bash", 1, command="echo once")
    srv.script = [[tool], [call("bash", 2, command="echo twice")], [say("finished")], [say("done")]]
    events = fake_ws.stream_events

    def delayed(response):
        if response["id"] != "resp3":
            yield from events(response)
            return
        if stale.startswith("untagged"):
            *frames, completed = events(response)
            yield from frames
            index = 0 if stale == "untagged_overwrite" else 1
            yield {"type": "response.output_item.done", "output_index": index, "item": tool}
            yield completed
            return
        # A stale response ID must suffice to reject even a call we haven't seen before.
        unseen = call("bash", 3, command="echo stale")
        if stale == "replayed_created":
            yield {"type": "response.created", "response": {"id": "resp1"}}
        elif stale != "before_created":
            yield next(events(response))
        if stale == "old_item":
            yield {"type": "response.output_item.done", "response_id": "resp1", "output_index": 0, "item": unseen}
            yield {"type": "response.completed", "response": response}
        elif stale in ("terminal_only", "incomplete"):
            kind = "response.incomplete" if stale == "incomplete" else "response.completed"
            yield {"type": kind, "response": {**response, "output": [tool]}}
        else:
            yield {"type": "response.completed", "response": {"id": "resp1", "status": "completed", "output": [unseen]}}

    monkeypatch.setattr(fake_ws, "stream_events", delayed)
    monkeypatch.setattr(agent, "_sleep", lambda seconds: None)
    assert agent.submit("run") == ("replied", "done")
    assert agent.meta["tool_calls"] == 2
    assert [r.get("previous_response_id") for r in srv.creates] == [None, "resp1", "resp2", None]
    assert srv.inputs[2] == srv.inputs[3] and not srv.http
    assert calltrace.Reader(agent.trace.dir).responses[3][0]["error_type"] == "StreamInterrupted"
    assert not any(event.get("response_id") == "resp1" for event in streamed)
    # Only a matching terminal event reports usage for this attempt.
    calls = 3 if stale in ("before_created", "after_created", "replayed_created") else 4
    assert agent.meta["model_calls"] == calls and agent.meta["input_tokens"] == 100 * calls


@pytest.mark.parametrize("outcome", ["clean", "retry", "refusal"])
def test_listeners_do_not_see_more_output_after_a_foreign_item(tmp_path, srv, monkeypatch, outcome):
    agent = start(tmp_path, srv, stream_max_retries=1)
    old = {**say("old"), "id": "msg_old"}
    srv.script = [[old, call("bash", 1, command="echo once")], [say("current")], [say("retried")]]
    events = fake_ws.stream_events
    streamed = []
    agent.stream_listener = lambda kind, event: streamed.append(event)

    def delayed(response):
        frames = events(response)
        yield next(frames)
        if outcome != "clean" and response["id"] == "resp2":
            yield {"type": "response.output_item.added", "response_id": "resp1", "output_index": 0, "item": old}
            yield {"type": "response.output_text.delta", "item_id": old["id"], "output_index": 0, "delta": "old"}
            if outcome == "refusal":
                response["refusal"] = {"type": "refusal"}
        yield from frames

    monkeypatch.setattr(fake_ws, "stream_events", delayed)
    monkeypatch.setattr(agent, "_sleep", lambda seconds: None)
    if outcome == "refusal":
        assert agent.submit("run")[0] == "stopped_refusal"
        expected = ["old"]
    else:
        reply = "retried" if outcome == "retry" else "current"
        assert agent.submit("run") == ("replied", reply)
        expected = ["old", reply]
    assert [event["delta"] for event in streamed if "delta" in event] == expected
    assert agent.meta["model_calls"] == (3 if outcome == "retry" else 2) and agent.meta["tool_calls"] == 1


@pytest.mark.parametrize("cancel", [False, True])
def test_a_foreign_item_does_not_hide_a_failure_or_cancellation(tmp_path, srv, monkeypatch, cancel):
    agent = start(tmp_path, srv)
    first_step(agent, srv)
    events, recv = fake_ws.stream_events, wsclient.WebSocket.recv_json

    def delayed(response):
        yield next(events(response))
        yield {"type": "response.output_item.added", "response_id": "resp1", "item": say("old")}
        yield {"type": "response.failed", "response": {"error": {"code": "invalid_api_key"}}}

    def cancel_on_failure(ws):
        frame = recv(ws)
        if frame["type"] == "response.failed":
            agent.cancel()
        return frame

    monkeypatch.setattr(fake_ws, "stream_events", delayed)
    if cancel:
        monkeypatch.setattr(wsclient.WebSocket, "recv_json", cancel_on_failure)
    with pytest.raises(runtime.Cancelled if cancel else providers.StreamFailure) as failure:
        agent._send_once(None, "none")
    if not cancel:
        assert failure.value.code == "invalid_api_key"
    assert agent.provider._parent is None and not srv.http


@pytest.mark.parametrize("style", ["delayed_done", "top_level", "terminal_only", "foreign_before", "foreign_after",
                                   "foreign_completion"])
def test_replayed_tool_cannot_turn_a_refusal_into_a_retry(tmp_path, srv, monkeypatch, style):
    agent = start(tmp_path, srv, stream_max_retries=0)
    old = call("bash", 1, command="echo once")
    refused = {**say(""), "content": [{"type": "refusal", "refusal": "Declined."}]}
    srv.script = [[old], [refused], [say("unexpected retry")]]
    events = fake_ws.stream_events

    def replay(response):
        if response["id"] != "resp2":
            yield from events(response)
        elif style == "top_level":
            yield from events({**response, "output": [old], "refusal": {"type": "refusal"}})
        elif style == "terminal_only":
            yield next(events(response))
            yield {"type": "response.completed", "response": {**response, "output": [old, refused]}}
        else:
            created, *frames, completed = events(response)
            yield created
            stale = {"type": "response.output_item.done", "output_index": 0, "item": old}
            if style == "foreign_before":
                yield {**stale, "response_id": "resp1"}
            yield from frames
            if style == "foreign_after":
                yield {**stale, "response_id": "resp1"}
            elif style == "foreign_completion":
                yield {"type": "response.completed", "response": {"id": "resp1", "output": [old]}}
            elif style == "delayed_done":
                yield stale
            yield completed

    monkeypatch.setattr(fake_ws, "stream_events", replay)
    assert agent.submit("run")[0] == "stopped_refusal"
    assert agent.meta["tool_calls"] == 1 and agent.meta["model_calls"] == 2
    assert [r.get("previous_response_id") for r in srv.creates] == [None, "resp1"] and not srv.http


@pytest.mark.parametrize("style", ["untagged", "tagged", "terminal_only", "same_item_id", "superseded_replay"])
def test_distinct_calls_can_share_one_identifier(tmp_path, srv, monkeypatch, style):
    agent = start(tmp_path, srv, stream_max_retries=1)
    first = call("bash", 1, command="echo first >> marker")
    second = call("bash", 2, command="echo second >> marker")
    key = "id" if style == "same_item_id" else "call_id"
    second[key] = first[key]
    srv.script = [[first], [second], [say("done")]]
    events = fake_ws.stream_events

    def tagged(response):
        if style == "terminal_only":
            yield next(events(response))
            yield {"type": "response.completed", "response": response}
            return
        for event in events(response):
            if style == "tagged" and "item" in event:
                event["response_id"] = response["id"]
            if (style == "superseded_replay" and response["id"] == "resp2"
                    and event["type"] == "response.output_item.done"):
                yield {**event, "item": first}
            yield event

    monkeypatch.setattr(fake_ws, "stream_events", tagged)
    monkeypatch.setattr(agent, "_sleep", lambda seconds: None)
    assert agent.submit("run") == ("replied", "done")
    assert (tmp_path / "work" / "marker").read_text().splitlines() == ["first", "second"]
    assert agent.meta["tool_calls"] == 2 and not srv.http
    parent = None if style == "superseded_replay" else "resp2"
    assert [r.get("previous_response_id") for r in srv.creates] == [None, "resp1", parent]


@pytest.mark.parametrize("identity", ["old_id", "missing_old", "missing_new", "invalid_new"])
def test_reused_call_id_must_have_an_unambiguously_new_item_id(tmp_path, srv, monkeypatch, identity):
    agent = start(tmp_path, srv, stream_max_retries=1)
    first = call("bash", 1, command="echo first")
    second = {**call("bash", 2, command="echo second"), "call_id": first["call_id"]}
    replay = first.copy()
    if identity == "missing_old":
        second.pop("id")
    elif identity == "missing_new":
        replay.pop("id")
    elif identity == "invalid_new":
        replay["id"] = []
    # A valid second use must not erase the first identity. If either side lacks an ID, fail closed.
    outputs = [[first], [second], [replay]] if identity == "old_id" else [[second], [replay]]
    srv.script = [*outputs, [say("done")]]
    monkeypatch.setattr(agent, "_sleep", lambda seconds: None)
    assert agent.submit("run") == ("replied", "done")
    assert agent.meta["tool_calls"] == len(outputs) - 1
    assert srv.inputs[-1] == srv.inputs[-2] and not srv.http
    assert calltrace.Reader(agent.trace.dir).responses[len(outputs)][0]["error_type"] == "StreamInterrupted"


@pytest.mark.parametrize("style", ["done_only", "terminal_only", "duplicate_done"])
def test_untagged_new_calls_and_exact_replays_still_continue(tmp_path, srv, monkeypatch, style):
    agent = start(tmp_path, srv)
    srv.script = [[call("bash", k, command="echo ok")] for k in (1, 2)] + [[say("done")]]
    events = fake_ws.stream_events

    def untagged(response):
        if style == "terminal_only":
            yield next(events(response))
            yield {"type": "response.completed", "response": response}
            return
        for event in events(response):
            if style == "done_only" and event["type"] == "response.output_item.added":
                continue
            if style == "duplicate_done" and event["type"] == "response.output_item.done":
                yield event
            yield event

    monkeypatch.setattr(fake_ws, "stream_events", untagged)
    assert agent.submit("run") == ("replied", "done")
    assert agent.meta["tool_calls"] == 2 and not srv.http
    assert [r.get("previous_response_id") for r in srv.creates] == [None, "resp1", "resp2"]


@pytest.mark.parametrize("when", ["before_done", "after_done", "mismatched_done"])
def test_conflicting_item_identities_at_one_index_cannot_become_a_parent(tmp_path, srv, monkeypatch, when):
    agent = start(tmp_path, srv)
    events = fake_ws.stream_events
    second = {**say("lost"), "id": "msg2"}

    def repeated(response):
        if response["id"] != "resp1":
            yield from events(response)
            return
        # The server retains both items, but only announces the second one, at the wrong index.
        for event in events({**response, "output": response["output"][:1]}):
            if when == "mismatched_done" and event["type"] == "response.output_item.added":
                continue
            if event["type"] == "response.output_item.done":
                added = {"type": "response.output_item.added", "output_index": 0, "item": second}
                yield from ([event, added] if when == "after_done" else [added, event])
                continue
            yield event

    monkeypatch.setattr(fake_ws, "stream_events", repeated)
    first_step(agent, srv, [say("one"), second])
    agent.call_model()
    agent._rest()
    assert "previous_response_id" not in srv.creates[1] and srv.connections == 2
    assert srv.inputs[1] == calltrace.Reader(agent.trace.dir).body(2)["input"]


@pytest.mark.parametrize("issue", ["gap", "last", "unindexed", "unindexed_added", "conflict"])
def test_ambiguous_stream_items_cannot_become_a_parent(tmp_path, srv, monkeypatch, issue):
    agent = start(tmp_path, srv)
    events = fake_ws.stream_events

    def partial(response):
        for event in events(response):
            if event["type"] == "response.output_item.done":
                if issue == "unindexed":
                    event.pop("output_index")
                elif issue == "conflict":
                    yield {**event, "item": say("different")}
                elif event["output_index"] == (0 if issue == "gap" else 1):
                    continue
            elif issue == "unindexed_added":
                event.pop("output_index", None)
            yield event

    monkeypatch.setattr(fake_ws, "stream_events", partial)
    first_step(agent, srv, [{"type": "reasoning", "encrypted_content": "enc"}, say("one")])
    agent.call_model()
    agent._rest()
    assert "previous_response_id" not in srv.creates[1] and srv.connections == 2
    assert srv.inputs[1] == calltrace.Reader(agent.trace.dir).body(2)["input"]


@pytest.mark.parametrize("steer_result", ["accepted", "rejected", "pending", "replayed"])
def test_steering_at_a_tool_call_cannot_contaminate_the_next_response(tmp_path, srv, steer_result, monkeypatch):
    agent = start(tmp_path, srv, stream_max_retries=1)
    monkeypatch.setattr(agent, "_sleep", lambda seconds: None)
    first = [call("bash", 1, command="echo one")]
    second = [call("bash", 2, command="echo two")]
    held = {"output": second, "hold": True, "reject": steer_result == "rejected"}
    replayed = steer_result == "replayed"
    if steer_result == "accepted" or replayed:
        held.update(output=[say("Wait.")], **{"continue": first if replayed else second})
    srv.script = [first, held, [say("done")]]
    if replayed:
        srv.script.insert(2, second)

    def steer():
        if srv.holding.wait(5):
            agent.queue_message("follow up")

    thread = threading.Thread(target=steer, daemon=True)
    thread.start()
    assert agent.submit("go") == ("replied", "done")
    thread.join(5)
    assert srv.creates[1]["previous_response_id"] == "resp1"
    assert srv.steers[0]["previous_response_id"] == "resp2"
    assert "previous_response_id" not in srv.creates[2] and srv.connections == (3 if replayed else 2)
    assert json.dumps(srv.inputs[-1]).count("follow up") == 1 and not agent.take_inbox()
    assert agent.meta["tool_calls"] == 2 and not srv.http
    if replayed:
        assert srv.inputs[1] == srv.inputs[2]
        assert agent.meta["model_calls"] == 5 and agent.meta["input_tokens"] == 520


@pytest.mark.parametrize("reply", [b"\x88\x00", b"", b"\x8a", b"\x8a\x01x", b"\x81\x02{}"],
                         ids=["close", "no-pong", "partial", "wrong-pong", "stale-event"])
def test_idle_socket_is_probed_before_sending_new_input(tmp_path, srv, reply):
    agent = start(tmp_path, srv, stream_max_retries=0)
    first_step(agent, srv)
    agent.provider._parent.ws.sock.settimeout(0.2)
    srv.pong = lambda data: reply
    agent.call_model()
    agent._rest()
    assert srv.pings == 1 and srv.connections == 2 and len(srv.creates) == 2
    assert srv.creates[1]["input"] == agent.provider.body(agent, False)["input"]
    assert "previous_response_id" not in srv.creates[1] and not agent._ws_off and not srv.http


def test_failed_reused_send_uses_stream_retry_not_http_fallback(tmp_path, srv, monkeypatch):
    agent = start(tmp_path, srv, stream_max_retries=1)
    first_step(agent, srv)
    send = wsclient.WebSocket.send_json

    def broken(ws, event):
        if "previous_response_id" in event:
            raise BrokenPipeError()
        return send(ws, event)

    monkeypatch.setattr(wsclient.WebSocket, "send_json", broken)
    monkeypatch.setattr(agent, "_sleep", lambda seconds: None)
    agent.call_model()
    agent._rest()
    assert srv.pings == 1 and srv.connections == 2 and not agent._ws_off and not srv.http
    assert "previous_response_id" not in srv.creates[1]
    assert calltrace.Reader(agent.trace.dir).responses[2][0]["error_type"] == "StreamInterrupted"


def test_cancel_during_reused_call_drops_the_connection(tmp_path, srv):
    agent = start(tmp_path, srv)
    srv.script = [[call("bash", 1, command="echo ok")], {"hold": True, "output": []}, [say("done")]]

    def cancel():
        if srv.holding.wait(5):
            agent.cancel()

    thread = threading.Thread(target=cancel, daemon=True)
    thread.start()
    with pytest.raises(runtime.Cancelled):
        agent.submit("run")
    thread.join(5)
    assert srv.creates[1]["previous_response_id"] == "resp1"
    assert not agent._ws_off and agent.provider._parent is None
    assert agent.submit("again") == ("replied", "done")
    assert srv.connections == 2 and "previous_response_id" not in srv.creates[2]


@pytest.fixture(params=["error", "response.failed"])
def gateway_error(request):
    def event(error, **envelope):
        if request.param == "response.failed":
            return {"type": "response.failed", "response": {"error": error}, **envelope}
        return {"type": "error", "error": error, **envelope}
    return event


@pytest.mark.parametrize("error", [
    {"error": {"code": "invalid_request_error", "message": "Invalid image data"}},
    {"error": {"code": "unsupported_parameter", "param": "previous_response_id"}},
    {"error": {"code": "image_parse_error", "message": "Invalid image data"}},
    {"error": {"code": "gateway_bad_payload", "message": "Invalid image data"}},
    {"error": {"code": "INVALID_IMAGE"}},
    {"error": {"code": "invalid_image", "message": "unreadable"}},
    {"code": "invalid_image", "error": {"message": "unreadable"}},
    {"code": "invalid_image_url", "error": "unreadable"},
    {"code": "invalid_image", "error": {"code": "unknown_error"}},
    {"message": "Invalid image data", "error": {"code": "unknown_error"}},
    {"type": "response.failed", "code": "invalid_image", "response": {"error": {"message": "unreadable"}}},
    {"type": "response.failed", "code": "invalid_image_url", "response": {"error": "unreadable"}},
])
def test_rejected_increment_does_not_trigger_image_repair_or_loop(tmp_path, srv, error, image):
    agent = start(tmp_path, srv, stream_max_retries=0)
    srv.script = [[call("bash", 1, command="echo ok")], {"status": 400, **error}, [say("ok")]]
    assert agent.submit("run", [image]) == ("replied", "ok")
    assert [r.get("previous_response_id") for r in srv.creates] == [None, "resp1", None]
    assert srv.inputs[1] == srv.inputs[2] and "input_image" in json.dumps(srv.inputs[2])
    assert "input_image" in json.dumps(transcript(agent.h))
    assert not agent._ws_off


@pytest.fixture
def image():
    return runtime.image_part(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEElEQVR42mP8z4AATAxEcQAz0QEH0oWRNwAAAABJRU5ErkJggg=="))


def test_block_after_response_started_reports_server_rejection_not_unreadable_reply(tmp_path, srv, monkeypatch):
    agent = start(tmp_path, srv)
    srv.script = [[call("bash", 1, command="echo ok")], [], [say("continued")]]
    events = fake_ws.stream_events
    blocked = {"type": "error", "response_id": "resp2", "sequence_number": 3,
               "error": {"type": "invalid_request_error", "code": "invalid_request_error",
                         "message": "Request blocked."}}

    def fail_second(response):
        if response["id"] == "resp2":
            yield next(events(response))
            yield blocked
        else:
            yield from events(response)

    monkeypatch.setattr(fake_ws, "stream_events", fail_second)
    status, summary = agent.submit("run")
    assert status == "error" and len(srv.creates) == 2 and srv.creates[1]["previous_response_id"] == "resp1"
    assert "rejected the request" in summary and "could not be read" not in summary
    assert "invalid_request_error" in summary and "Request blocked." in summary and "no more specific reason" in summary
    assert "trace #2" in summary and "WebSocket delta" in summary
    assert "error sequence 3" in summary and "response_id=resp2" in summary
    trace = calltrace.Reader(agent.trace.dir)
    failed = trace.responses[2][0]
    assert json.loads(failed["error"]) == blocked and failed["code"] == "invalid_request_error"
    info = failed["provider_error"]
    assert info["event"] == "error" and info["sequence_number"] == 3 and info["response_id"] == "resp2"
    assert info["transport"] == "websocket" and info["incremental"]
    assert not agent._ws_off and trace.check(2)
    assert agent.submit("continue") == ("replied", "continued")
    assert "previous_response_id" not in srv.creates[2]


@pytest.mark.parametrize("when", ["throttled", "started", "full"])
def test_only_a_full_request_can_confirm_an_image_rejection(tmp_path, srv, monkeypatch, when, image):
    agent = start(tmp_path, srv, stream_max_retries=1)
    failure = {"type": "error", "error": {"code": "invalid_image"}}
    srv.script = [[call("bash", 1, command="echo ok")], [say("ok")]]
    if when == "started":
        events = fake_ws.stream_events

        def failed(response):
            if response["id"] == "resp2":
                yield next(events(response))
                yield failure
            else:
                yield from events(response)

        monkeypatch.setattr(fake_ws, "stream_events", failed)
        srv.script.insert(1, [])
    elif when == "throttled":
        srv.script.insert(1, {**failure, "status": 429})
    else:
        srv.script[1:1] = [failure, failure]
    monkeypatch.setattr(agent, "_sleep", lambda seconds: None)
    assert agent.submit("run", [image]) == ("replied", "ok")
    assert srv.inputs[1] == srv.inputs[2]
    assert ("input_image" in json.dumps(transcript(agent.h))) == (when != "full")
    if when == "full":
        assert "input_image" not in json.dumps(srv.inputs[3])
    else:
        assert calltrace.Reader(agent.trace.dir).responses[2][0]["error_type"] == "StreamFailure"


@pytest.mark.parametrize("error", [
    {"status": 400, "code": "previous_response_not_found", "error": "expired"},
    {"status": 400, "code": "previous_response_not_found", "error": {"message": "expired"}},
    {"code": 400, "error": {"code": "previous_response_not_found"}},
    {"code": "400", "error": {"type": "invalid_request_error"}},
    {"code": "previous_response_not_found", "error": {"code": 400}},
    {"code": "previous_response_not_found", "error": {"code": "400"}},
    {"error": {"code": 400, "type": "invalid_request_error"}},
    {"status": 400.0, "error": {"code": "previous_response_not_found"}},
    {"code": "400.0", "error": {"type": "invalid_request_error"}},
])
def test_gateway_parent_rejection_rebuilds_once(tmp_path, srv, gateway_error, error):
    agent = start(tmp_path, srv, stream_max_retries=0)
    first_step(agent, srv)
    srv.script.insert(0, gateway_error(**error))
    agent.call_model()
    agent._rest()
    assert [r.get("previous_response_id") for r in srv.creates] == [None, "resp1", None]
    assert srv.inputs[1] == srv.inputs[2] and not srv.http


@pytest.mark.parametrize("continuation", [False, True])
@pytest.mark.parametrize("error,expected", [
    ({"code": 401, "error": {"code": "invalid_api_key"}}, "invalid_api_key"),
    ({"code": "previous_response_not_found", "error": {"code": "invalid_api_key"}}, "invalid_api_key"),
    ({"code": "invalid_api_key", "error": "not authorized"}, "invalid_api_key"),
    ({"code": "invalid_api_key", "error": {"code": 401}}, "invalid_api_key"),
    ({"code": "invalid_api_key", "error": {"code": "401"}}, "invalid_api_key"),
    ({"error": {"code": 401, "type": "authentication_error"}}, "authentication_error"),
    ({"error": {"code": "401", "type": "authentication_error"}}, "authentication_error"),
    ({"error": {"code": 401.0, "type": "authentication_error"}}, "authentication_error"),
    ({"code": "previous_response_not_found", "error": {"type": "authentication_error"}}, "authentication_error"),
    ({"code": "previous_response_not_found", "error": {"code": 401, "type": "authentication_error"}},
     "authentication_error"),
    ({"code": "invalid_api_key", "error": {}}, "invalid_api_key"),
    ({"code": 429, "error": {"code": "insufficient_quota"}}, "insufficient_quota"),
    ({"code": 429, "error": {"type": "insufficient_quota"}}, "insufficient_quota"),
    ({"code": 429, "error": {"code": None, "type": "insufficient_quota"}}, "insufficient_quota"),
    ({"code": 429, "error": {"code": "", "type": "insufficient_quota"}}, "insufficient_quota"),
    ({"code": 429, "error": {"type": "insufficient_quota", "retry_after_ms": 0}}, "insufficient_quota"),
    ({"code": 429.0, "error": {"type": "subscription_sharing_usage_limit_exceeded"}},
     "subscription_sharing_usage_limit_exceeded"),
    ({"code": 503, "error": {"type": "server_overloaded"}}, "server_overloaded"),
    ({"code": "503.0", "error": {"type": "policy_capacity_unavailable"}}, "policy_capacity_unavailable"),
])
def test_terminal_gateway_failure_stops_without_http(tmp_path, srv, gateway_error, continuation, error, expected):
    agent = start(tmp_path, srv, stream_max_retries=0, websocket_continuation=continuation)
    if continuation:
        first_step(agent, srv)
    srv.script.insert(0, gateway_error(**error))
    with pytest.raises(runtime.ModelError) as failure:
        agent.call_model()
    n = 2 if continuation else 1
    assert len(srv.creates) == n and not srv.http
    assert srv.creates[-1].get("previous_response_id") == ("resp1" if continuation else None)
    assert failure.value.status == (429 if expected == "subscription_sharing_usage_limit_exceeded" else 200)
    assert calltrace.Reader(agent.trace.dir).responses[n][0]["code"] == failure.value.code == expected


@pytest.mark.parametrize("event", [
    {"code": 429, "error": {"type": "invalid_request_error"}},
    {"code": "previous_response_not_found", "error": {"code": "429"}},
    {"code": "previous_response_not_found", "error": {"code": 429.0}},
    {"code": "previous_response_not_found", "error": {"code": "429.0"}},
    {"code": "previous_response_not_found", "error": {"code": 503.0}},
    {"code": 429.0, "error": {"code": "previous_response_not_found"}},
    {"code": "previous_response_not_found", "error": {"status": 429}},
    {"status": float("nan"), "error": {"code": "previous_response_not_found"}},
    {"status": 400, "code": 429, "error": {"code": "previous_response_not_found"}},
    {"status": 400, "code": "previous_response_not_found", "error": {"code": "503"}},
    {"code": 401, "error": {"code": 400, "type": "invalid_request_error"}},
    {"error": {"code": "401"}},
    {"error": {"code": 429}},
])
def test_numeric_gateway_failure_is_not_a_parent_rejection(tmp_path, srv, gateway_error, event):
    agent = start(tmp_path, srv)
    first_step(agent, srv)
    srv.script.insert(0, gateway_error(**event))
    with pytest.raises(providers.StreamFailure):
        agent._send_once(None, "none")
    assert len(srv.creates) == 2 and not srv.http


@pytest.mark.parametrize("error,expected", [
    ({"error": {"code": 429, "type": "invalid_request_error"}}, 429),
    ({"error": {"code": 429, "type": "authentication_error"}}, 429),
    ({"code": "429.0", "error": {"type": "invalid_request_error"}}, "429.0"),
    ({"code": "429.0", "error": {"type": "authentication_error"}}, "429.0"),
    ({"code": 429, "error": {"type": "invalid_request_error"}}, 429),
    ({"code": 503, "error": {"type": "authentication_error"}}, 503),
    ({"code": 429, "error": {"type": "rate_limit_error"}}, 429),
    ({"code": 503, "error": {"type": "server_error"}}, 503),
    ({"code": 429, "error": {"type": "unknown"}}, 429),
    ({"code": 429, "error": {"type": ["invalid"]}}, 429),
    ({"code": 429, "error": {"type": {"invalid": True}}}, 429),
    ({"code": 429, "error": {"code": "rate_limit_exceeded", "type": "insufficient_quota"}}, "rate_limit_exceeded"),
    ({"error": {"code": 429, "type": "insufficient_quota"}}, 429),
    ({"code": 503, "error": {"type": "server_overloaded", "retry_after_ms": 0}}, "server_overloaded"),
])
def test_retryable_gateway_failure_uses_stream_budget(tmp_path, srv, gateway_error, monkeypatch, error, expected):
    agent = start(tmp_path, srv, stream_max_retries=1)
    first_step(agent, srv)
    srv.script.insert(0, gateway_error(**error))
    monkeypatch.setattr(agent, "_sleep", lambda seconds: None)
    agent.call_model()
    agent._rest()
    assert [r.get("previous_response_id") for r in srv.creates] == [None, "resp1", None] and not srv.http
    failure = calltrace.Reader(agent.trace.dir).responses[2][0]
    assert failure["error_type"] == "StreamFailure" and failure["code"] == expected


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("code", ["invalid_api_key", "rate_limit_exceeded", "server_overloaded"])
def test_image_hint_cannot_override_a_specific_gateway_failure(tmp_path, srv, code, nested):
    agent = start(tmp_path, srv)
    first_step(agent, srv)
    event = {"error": {"code": code}}
    detail = event["error"] if nested else event
    detail["message"] = "Invalid image data"
    srv.script.insert(0, event)
    with pytest.raises(providers.StreamFailure) as failure:
        agent._send_once(None, "none")
    assert failure.value.code == code and len(srv.creates) == 2 and not srv.http


def test_bare_numeric_401_without_an_auth_type_keeps_the_http_fallback(tmp_path, srv, gateway_error):
    agent = start(tmp_path, srv, stream_max_retries=0)
    first_step(agent, srv)
    srv.script.insert(0, gateway_error({"code": 401}))
    agent.call_model()
    agent._rest()
    assert len(srv.creates) == 2 and len(srv.http) == 1
    assert srv.http[0]["input"] == srv.inputs[1]


def test_string_gateway_error_is_still_a_stream_failure(tmp_path, srv):
    agent = start(tmp_path, srv)
    first_step(agent, srv)
    srv.script.insert(0, {"error": "unavailable"})
    with pytest.raises(providers.StreamFailure, match="unavailable"):
        agent._send_once(None, "none")
    assert len(srv.creates) == 2 and not srv.http


@pytest.mark.parametrize("status,code", [(429, "rate_limit_exceeded"), (None, "invalid_api_key"),
                                         (None, "server_overloaded"), (None, "usage_limit_reached")])
def test_no_silent_resend_for_other_failures(tmp_path, srv, status, code):
    agent = start(tmp_path, srv)
    first_step(agent, srv)
    srv.script.insert(0, {"status": status, "response_id": "resp2", "error": {"code": code}})
    with pytest.raises(providers.StreamFailure) as failure:
        agent._send_once(None, "none")
    assert failure.value.code == code and len(srv.creates) == 2 and not srv.http
    assert agent.provider._parent is None


def test_no_silent_resend_after_generation_started(tmp_path, srv, monkeypatch):
    agent = start(tmp_path, srv)
    first_step(agent, srv)
    events = fake_ws.stream_events

    def failed(response):
        yield next(events(response))
        yield {"type": "error", "error": {"code": "previous_response_not_found"}}

    monkeypatch.setattr(fake_ws, "stream_events", failed)
    with pytest.raises(providers.StreamFailure):
        agent._send_once(None, "none")
    assert len(srv.creates) == 2 and not srv.http and agent.provider._parent is None


@pytest.mark.parametrize("conflict", ["tool", "message"])
def test_conflicting_terminal_output_is_never_a_parent(tmp_path, srv, monkeypatch, conflict):
    agent = start(tmp_path, srv)
    events = fake_ws.stream_events

    def conflicting(response):
        frames = list(events(response))
        frames[-1]["response"]["output"] = [say("different")]
        yield from frames

    monkeypatch.setattr(fake_ws, "stream_events", conflicting)
    first_step(agent, srv, [custom(1, "print(1)")] if conflict == "tool" else [say("one")])
    agent.call_model()
    agent._rest()
    assert "previous_response_id" not in srv.creates[1] and srv.connections == 2


def test_cancel_during_ping_does_not_reconnect(tmp_path, srv):
    agent = start(tmp_path, srv)
    first_step(agent, srv)

    def cancel(data):
        agent.cancel()
        return b""

    srv.pong = cancel
    with pytest.raises(runtime.Cancelled):
        agent.call_model()
    assert srv.pings == 1 and srv.connections == 1 and len(srv.creates) == 1
    assert agent.provider._parent is None and not agent._ws_off and not srv.http


def test_server_ping_before_pong_still_allows_continuation(tmp_path, srv):
    agent = start(tmp_path, srv)
    first_step(agent, srv)
    pong = srv.pong
    srv.pong = lambda data: b"\x89\x02hi" + pong(data)
    agent.call_model()
    agent._rest()
    assert srv.pings == 1 and srv.connections == 1 and srv.creates[1]["previous_response_id"] == "resp1"


def test_a_summary_attempt_does_not_use_or_replace_the_websocket_parent(tmp_path, srv):
    agent = start(tmp_path, srv)
    first_step(agent, srv)
    srv.script.insert(0, [])   # An empty summary leaves the conversation unchanged.
    assert not agent.compact_context(focus="summarize")
    assert len(srv.http) == 1 and "previous_response_id" not in srv.http[0]
    agent.call_model()
    agent._rest()
    assert srv.connections == 1 and srv.creates[1]["previous_response_id"] == "resp1"
    assert srv.inputs[1] == agent.provider.body(agent, False)["input"]


@pytest.mark.parametrize("error", [OSError, TimeoutError])
def test_local_error_after_send_does_not_resend(tmp_path, srv, monkeypatch, error):
    agent = start(tmp_path, srv, stream_max_retries=1)
    first_step(agent, srv)
    srv.script = [{"hold": True, "output": []}, [say("duplicate")]]

    def failed(n, kind, **fields):
        if kind == "websocket_send" and n == 2:
            assert srv.holding.wait(5)
            raise error("cannot write trace")

    monkeypatch.setattr(agent.trace, "note", failed)
    monkeypatch.setattr(agent, "_sleep", lambda seconds: None)
    with pytest.raises(OSError, match="cannot write trace"):
        agent.call_model()
    assert len(srv.creates) == 2 and agent.provider._parent is None and not agent._ws_off and not srv.http
