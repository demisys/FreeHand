"""Streaming, prompt caching, plan-usage errors and credentials, against fake servers."""
from __future__ import annotations

import io
import json
import uuid
from http.server import BaseHTTPRequestHandler

import pytest

import fake_ws
import fakes
from freehand.runtime import calltrace, providers
from fakes import (FakeAuth, FakeResponses, call, say, load_runtime, make_session, meta, send_json, send_sse,
                   signed_in_store, stream_events)
from test_runtime import serve


def finish_response(k=0):
    return {"id": f"r{k}", "status": "completed", "model": "fake",
            "output": [say("ok")], "usage": {"input_tokens": 10, "output_tokens": 1}}


def test_requests_stream_and_share_one_prompt_cache_key(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    keys = {r["prompt_cache_key"] for r in srv.requests}
    assert all(r["stream"] is True for r in srv.requests)
    assert keys == {meta(h)["session_id"]} and meta(h)["auth"] == "none"
    affinity = {{k.lower(): v for k, v in hd.items()}.get("session_id") for hd in srv.headers}   # names are case-insensitive
    assert affinity == {str(uuid.UUID(meta(h)["session_id"]))}


@pytest.mark.parametrize("websocket", [False, True])
def test_replayed_done_executes_the_tool_once(tmp_path, monkeypatch, websocket):
    def replay(response):
        for event in stream_events(response):
            yield event
            if event["type"] == "response.output_item.done" and event["item"]["type"] == "function_call":
                yield event

    monkeypatch.setattr(fake_ws if websocket else fakes, "stream_events", replay)
    server = fake_ws.FakeResponsesWS if websocket else FakeResponses
    srv = server([[call("bash", 1, command="echo ran >> runs")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, mid_turn_steering=websocket)
        agent = load_runtime(h).Agent(h)
        agent.start()
        agent.steerable = websocket
        assert agent.submit("go") == ("replied", "ok")
    finally:
        srv.close()
    requests = srv.creates if websocket else srv.requests
    results = [it for it in requests[1]["input"] if it.get("type") == "function_call_output"]
    assert len(results) == 1
    assert (tmp_path / "work" / "runs").read_text().splitlines() == ["ran"]


def test_stream_replaces_indexed_items_but_preserves_unindexed_items():
    def done(text, **fields):
        return {"type": "response.output_item.done", "item": say(text), **fields}

    events = [done("old", output_index=1), done("unindexed"), done("first", output_index=0),
              done("updated", output_index=1), done("last"), {"type": "response.incomplete"}]
    result = providers.read_stream(io.BytesIO("".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()))
    assert result["output"] == [say(t) for t in ("first", "updated", "unindexed", "last")]


def test_stream_off_and_cache_key_off_send_plain_requests(tmp_path):
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, stream=False, prompt_cache_key=False)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert srv.requests[0]["stream"] is False and "prompt_cache_key" not in srv.requests[0]
    assert "session_id" not in {k.lower() for k in srv.headers[0]}


def test_usage_limit_stops_without_retrying(tmp_path):
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            hits.append(1)
            send_json(self, 429, {"error": {"code": "subscription_sharing_usage_limit_exceeded",
                                            "message": "usage limit"}}, {"Retry-After": "0"})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        assert load_runtime(h).Agent(h).run() == 1
    finally:
        server.shutdown()
        server.server_close()
    assert len(hits) == 1
    m = meta(h)
    assert m["status"] == "stopped_usage_limit" and "chatgpt.com/settings/usage" in m["finish_summary"]


@pytest.mark.parametrize("code, retried", [("subscription_sharing_usage_unavailable", True),
                                           ("subscription_sharing_usage_limit_exceeded", False)])
def test_failure_inside_the_stream(tmp_path, code, retried):
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            hits.append(1)
            if len(hits) == 1:
                send_sse(self, [{"type": "response.created", "response": {"id": "r0"}},
                                {"type": "response.failed", "response": {"error": {"code": code, "message": "x"}}}])
            else:
                send_sse(self, stream_events(finish_response(1)))

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        mod = load_runtime(h)
        mod.RETRY_DELAY_S = 0.01
        rc = mod.Agent(h).run()
    finally:
        server.shutdown()
        server.server_close()
    if retried:
        assert rc == 0 and len(hits) == 2 and meta(h)["status"] == "done"
    else:
        assert rc == 1 and len(hits) == 1 and meta(h)["status"] == "stopped_usage_limit"


def test_a_stream_that_ends_early_is_retried(tmp_path):
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            hits.append(1)
            events = list(stream_events(finish_response(len(hits))))
            send_sse(self, events[:-1] if len(hits) == 1 else events)       # first stream misses response.completed

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        mod = load_runtime(h)
        mod.RETRY_DELAY_S = 0.01
        assert mod.Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()
    assert len(hits) == 2 and meta(h)["model_calls"] == 1


def test_chatgpt_sign_in_forces_streaming_and_drops_rejected_fields(tmp_path, isolated_home, monkeypatch):
    signed_in_store(isolated_home, access="plan-token")
    monkeypatch.setenv("OPENAI_API_KEY", "should-not-be-used")
    srv = FakeResponses([[say("ok")]])
    try:
        # auth "chatgpt": in "auto" only OpenAI's own address gets the sign-in, and this fake is not it
        h = make_session(tmp_path, srv.url, auth="chatgpt", api_key_env="OPENAI_API_KEY", stream=False,
                         max_output_tokens=500)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    req = srv.requests[0]
    assert srv.headers[0]["Authorization"] == "Bearer plan-token"
    assert req["stream"] is True and req["store"] is False and "max_output_tokens" not in req
    assert meta(h)["auth"] == "chatgpt"


def test_api_key_is_used_when_auto_finds_no_sign_in(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_TEST_KEY", "key-1")
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, auth="auto", api_key_env="FREEHAND_TEST_KEY", max_output_tokens=500)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert srv.headers[0]["Authorization"] == "Bearer key-1" and srv.requests[0]["max_output_tokens"] == 500
    assert meta(h)["auth"] == "api_key"


def test_401_refreshes_the_sign_in_once_and_retries(tmp_path, isolated_home, monkeypatch):
    fake_auth = FakeAuth()
    monkeypatch.setenv("FREEHAND_AUTH_BASE", fake_auth.url)
    signed_in_store(isolated_home, access="stale-token")
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(self.headers["Authorization"])
            if self.headers["Authorization"] == "Bearer stale-token":
                send_json(self, 401, {"detail": "token revoked"})
            else:
                send_sse(self, stream_events(finish_response()))

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, auth="chatgpt")
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()
        fake_auth.close()
    assert seen == ["Bearer stale-token", "Bearer access-1"]
    assert fake_auth.forms[0]["grant_type"] == "refresh_token"


def test_signed_out_run_stops_with_a_login_hint(tmp_path, isolated_home):
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, auth="chatgpt")
        assert load_runtime(h).Agent(h).run() == 1
    finally:
        srv.close()
    assert not srv.requests
    m = meta(h)
    assert m["status"] == "error" and "run `freehand login`" in m["finish_summary"]


def test_a_stream_without_content_type_is_read_as_a_stream(tmp_path):
    """Seen live on the ChatGPT sign-in route (2026-10-11): 200, no Content-Type header, an SSE body."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            send_sse(self, stream_events(finish_response()), content_type=None)

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()
    assert meta(h)["status"] == "done" and meta(h)["model_calls"] == 1


@pytest.mark.parametrize("websocket", [False, True])
@pytest.mark.parametrize("kind", ["error", "response.failed"])
@pytest.mark.parametrize("nested", [False, True])
def test_gateway_message_and_param_fall_back_to_outer_event(tmp_path, monkeypatch, websocket, kind, nested):
    error = {"code": "invalid_request_error"}
    if nested:
        error.update(message="Invalid field", param="input[1]")
    event = {"type": kind, "message": "Request blocked.", "param": "private_param", "request_id": "req_private"}
    if kind == "error":
        event["error"] = error
    else:
        event["response"] = {"error": error, "output": ["fixture-private"]}
    monkeypatch.setattr(fake_ws, "stream_events", lambda response: iter([event]))
    srv = fake_ws.FakeResponsesWS([[]])
    try:
        h = make_session(tmp_path, srv.url, mid_turn_steering=websocket)
        agent = load_runtime(h).Agent(h)
        agent.start()
        agent.steerable = websocket
        status, summary = agent.submit("go")
    finally:
        srv.close()
    assert status == "error" and (len(srv.creates), len(srv.http)) == ((1, 0) if websocket else (0, 1))
    assert "rejected the request" in summary and "fixture-private" not in summary
    assert ("Invalid field" if nested else "Request blocked.") in summary
    assert ("param=input[1]" if nested else "param=private_param") in summary
    failed = calltrace.Reader(agent.trace.dir).responses[1][0]
    assert json.loads(failed["error"]) == (event if kind == "error" else {"error": error})
    info = failed["provider_error"]
    assert bool(info.get("blocked")) == (not nested) and "message" not in info
    assert info["param"] == ("input[1]" if nested else "private_param")


@pytest.mark.parametrize("code,advice", [
    ("invalid_prompt", "rejected the prompt"),
    ("insufficient_quota", "no credit or quota"),
    ("subscription_sharing_usage_limit_exceeded", "Manage usage:"),
])
def test_specialized_stream_failure_keeps_advice_and_trace_ids(tmp_path, code, advice):
    event = {"type": "error", "error": {"code": code}, "request_id": "req_1", "response_id": "resp_1"}
    srv = fake_ws.FakeResponsesWS([event])
    try:
        h = make_session(tmp_path, srv.url, mid_turn_steering=True)
        agent = load_runtime(h).Agent(h)
        agent.start()
        agent.steerable = True
        _, summary = agent.submit("go")
    finally:
        srv.close()
    assert len(srv.creates) == 1 and not srv.http and advice in summary
    assert "trace #1" in summary and "request_id=req_1" in summary and "response_id=resp_1" in summary
    assert "WebSocket full" in summary and "HTTP 200" not in summary


def test_json_error_reports_only_the_provider_fields_and_request_id(tmp_path):
    error = {"code": "invalid_request_error", "param": "input[2].content[0]", "message": "Missing text"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            response = {"object": "response", "id": "resp_123", "error": error, "output": ["fixture-private"]}
            send_json(self, 200, response, {"X-Request-Id": "req_123", "Other": "fixture-private"})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, stream=False)
        assert load_runtime(h).Agent(h).run() == 1
    finally:
        server.shutdown()
        server.server_close()
    summary = meta(h)["finish_summary"]
    assert "rejected the request" in summary and "invalid_request_error" in summary and "Missing text" in summary
    assert "param=input[2].content[0]" in summary and "request_id=req_123" in summary and "trace #1" in summary
    assert "response_id=resp_123" in summary and "HTTP" in summary
    assert "fixture-private" not in summary and "WebSocket" not in summary
    trace = (calltrace.trace_dir(h) / "requests.jsonl").read_text(encoding="utf-8")
    assert "req_123" in trace and "fixture-private" not in trace


def test_an_unreadable_response_is_retried_once_then_reported(tmp_path):
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            hits.append(1)
            data = b"<html>not json</html>"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, stream=False)
        mod = load_runtime(h)
        mod.RETRY_DELAY_S = 0.01
        assert mod.Agent(h).run() == 1
    finally:
        server.shutdown()
        server.server_close()
    assert len(hits) == 2
    assert meta(h)["status"] == "error" and "could not be parsed" in meta(h)["finish_summary"]


def test_an_https_request_reaches_the_network_on_every_python():
    # Every request to a real service is HTTPS. A closed local port must give a connection error, not a failure of
    # the handler itself (Python 3.12 removed what it once passed on: every HTTPS call failed there).
    import socket
    import urllib.error
    from freehand.runtime import providers
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    network = {}
    opener = providers._abortable_opener(providers._SocketTracker(None), network)
    with pytest.raises(urllib.error.URLError) as failed:
        opener.open(f"https://127.0.0.1:{port}/v1/responses", timeout=5)
    assert isinstance(failed.value.reason, ConnectionRefusedError)
    assert network == {"transport": "https", "phase": "connect"}
