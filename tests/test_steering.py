"""Mid-turn steering over the Responses API's WebSocket mode, against a scripted fake service."""
from __future__ import annotations

import json
import threading
import time
from unittest.mock import Mock

import pytest

from fake_ws import FakeResponsesWS
from fakes import call, custom, load_runtime, make_session, say, transcript


def steerable_agent(tmp_path, url, **config):
    h = make_session(tmp_path, url, mid_turn_steering=True, **config)
    agent = load_runtime(h).Agent(h)
    agent.start()
    agent.steerable = True
    return h, agent


def run_and_steer(agent, srv, text, message):
    def steer():
        srv.holding.wait(10)
        agent.queue_message(message)
    threading.Thread(target=steer, daemon=True).start()
    return agent.submit(text)


def test_a_message_sent_while_the_model_writes_steers_the_running_response(tmp_path):
    srv = FakeResponsesWS([{"output": [say("Half a poem.")], "hold": True, "continue": [say("Steered.")]}])
    try:
        h, agent = steerable_agent(tmp_path, srv.url)
        status, reply = run_and_steer(agent, srv, "write a poem", "stop, say steered")
    finally:
        srv.close()
    assert status == "replied" and reply.endswith("Steered.")
    assert len(srv.creates) == 1 and srv.steers[0]["previous_response_id"] == "resp1"
    assert srv.steers[0]["input"] == "stop, say steered" and "stream" not in srv.creates[0]
    kinds = [(i.get("type"), i.get("role")) for i in transcript(h)
             if i.get("type") == "message" and i.get("role") != "developer"]
    assert kinds[-3:] == [("message", "assistant"), ("message", "user"), ("message", "assistant")]
    assert agent.take_inbox() == [] and agent.meta["model_calls"] == 2
    journal = [json.loads(line) for line in (h / "log" / "journal.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "user" and e.get("steered") and e["text"] == "stop, say steered" for e in journal)


@pytest.mark.parametrize("accepted", [True, False])
def test_steered_usage_times_only_the_accepted_request(tmp_path, monkeypatch, accepted):
    from freehand.runtime import wsclient
    from freehand.runtime.agent import Agent
    agent = Agent(make_session(tmp_path, "http://127.0.0.1:1", mid_turn_steering=True))
    agent.start()
    agent.steerable = True
    events = []
    agent.observer = lambda kind, data: events.append((kind, data))
    clock = 10

    def frames():
        nonlocal clock
        yield {"type": "response.created", "response": {"id": "first"}}
        for clock, text in [(20, "rejected"), (30, "candidate"), (40, "pending")]:
            agent.queue_message(text)
        clock = 50
        yield {"type": "response.steer.failed"}
        yield {"type": "response.steer.accepted" if accepted else "response.steer.failed"}
        yield {"type": "response.completed", "response": {"usage": {"input_tokens": 100}}}
        clock = 60
        yield {"type": "response.created", "response": {"id": "next"}}
        yield {"type": "response.steer.failed"}
        yield {"type": "response.completed", "response": {"usage": {"input_tokens": 120}}}

    socket = Mock()
    socket.recv_json.side_effect = frames()
    monkeypatch.setattr(wsclient, "WebSocket", Mock(return_value=socket))
    monkeypatch.setattr(time, "time", lambda: clock)
    result = agent.call_model()
    assert result["_steered"] == (["candidate"] if accepted else [])
    assert [d["requested_at_ms"] for kind, d in events if kind == "model_usage"] == [10000, 30000 if accepted else None]


def test_message_during_websocket_setup_precedes_a_later_live_steer(tmp_path, monkeypatch):
    srv = FakeResponsesWS([{"output": [say("Working")], "hold": True, "continue": [call("bash", 1, command="echo ok")]},
                           [say("Done")]])
    try:
        _, agent = steerable_agent(tmp_path, srv.url)
        handler = srv.httpd.RequestHandlerClass
        handshake = handler.do_GET

        def accept(request):
            if not srv.creates:
                agent.queue_message("First review")
            handshake(request)

        def follow_up(kind, data):
            if kind == "response.created":
                agent.stream_listener = None
                agent.queue_message("Second message")

        monkeypatch.setattr(handler, "do_GET", accept)
        agent.stream_listener = follow_up
        assert agent.submit("start") == ("replied", "Done")
        assert [s["input"] for s in srv.steers] == ["First review"]
        sent = json.dumps(srv.creates[1]["input"])
        assert sent.count("First review") == sent.count("Second message") == 1
        assert sent.index("First review") < sent.index("Second message")
        assert agent.take_pending() == []
    finally:
        srv.close()


@pytest.mark.parametrize("item,config", [
    (call("bash", 1, command="echo hi"), {}),
    (custom(1, "print('hi')"), {"python_repl": "stateless-only", "python_tool_format": "custom"}),
])
def test_a_message_steered_at_a_tool_call_waits_for_the_next_call(tmp_path, item, config):
    srv = FakeResponsesWS([{"output": [item], "hold": True, "continue": None}, [say("Done, and noted.")]])
    try:
        h, agent = steerable_agent(tmp_path, srv.url, **config)
        status, reply = run_and_steer(agent, srv, "run it", "also note this")
    finally:
        srv.close()
    assert status == "replied" and reply == "Done, and noted."
    second = json.dumps(srv.creates[1]["input"])
    assert "also note this" in second and second.index(item["type"] + "_output") < second.index("also note this")
    assert agent.take_inbox() == []


def test_a_service_without_websocket_mode_is_used_over_http(tmp_path):
    srv = FakeResponsesWS([[say("Over HTTP.")], [say("Still HTTP.")]], refuse=404)
    try:
        h, agent = steerable_agent(tmp_path, srv.url)
        assert agent.submit("hi") == ("replied", "Over HTTP.")
        assert agent.submit("again") == ("replied", "Still HTTP.")
    finally:
        srv.close()
    assert len(srv.http) == 2 and agent._ws_off


def test_steering_is_on_by_default_only_for_gpt_6_at_openai_and_an_interface(tmp_path):
    from freehand.runtime import providers
    h = make_session(tmp_path, "https://api.openai.com/v1", model="gpt-6.1-sol")
    agent = load_runtime(h).Agent(h)
    agent.start()
    r = providers.Responses()
    assert not r.steerable(agent)                                   # headless and benchmark runs: plain HTTP
    agent.steerable = True
    assert r.steerable(agent)
    agent.cfg["model"] = "gpt-5.6"
    assert not r.steerable(agent)                                   # the API steers the GPT-6 family only
    agent.cfg.update(model="gpt-6.1-sol", api_base="http://localhost:4000/v1")
    assert not r.steerable(agent)                                   # a gateway: unless mid_turn_steering is true
    agent.cfg["mid_turn_steering"] = True
    assert r.steerable(agent)


def test_image_messages_wait_whole_and_later_text_does_not_overtake_them(tmp_path):
    from freehand.runtime.agent import image_part

    h = make_session(tmp_path, "http://unused.invalid/v1")
    agent = load_runtime(h).Agent(h)
    agent.start()
    sent = []
    agent._steer = sent.append
    image = image_part(b"\x89PNG\r\n\x1a\nqueued")
    agent.queue_message("same")
    agent.queue_message("same", [image])
    agent.steered(["same"])
    agent.queue_message("after the screenshot")
    assert sent == ["same"]
    assert agent.take_pending() == [("same", [image]), ("after the screenshot", [])]
    agent.queue_message("withdraw", [image])
    assert agent.unqueue("withdraw")  # an image was never handed to the live transport
    assert agent.take_pending() == []
