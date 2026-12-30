"""The call trace: every request rebuilt byte for byte, every attempt's outcome, and what each context edit cut."""
from __future__ import annotations

import errno
import io
import json
import shlex
import socket
import ssl
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest.mock import Mock

import pytest

from fakes import load_runtime, make_session, say, send_json, send_sse, stream_events
from freehand.runtime import calltrace
from test_runtime import serve


def reply(k, output):
    return {"id": f"resp{k}", "status": "completed", "model": "fake",
            "output": [{"type": "reasoning", "id": f"rs{k}", "summary": [], "encrypted_content": f"enc{k}"}] + output,
            "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 10,
                      "output_tokens_details": {"reasoning_tokens": 5}}}


def test_requests_are_rebuilt_exactly_failures_kept_and_edits_name_what_they_cut(tmp_path):
    sent: list[bytes] = []
    # the interpreter and the file by their paths with forward slashes: what Git Bash on Windows also reads
    edit = (shlex.quote(Path(sys.executable).as_posix()) + " -c \"import json,sys; p=sys.argv[1]; "
            "d=json.load(open(p)); d['items']=d['items'][:1]; json.dump(d, open(p, 'w'))\" ")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            sent.append(self.rfile.read(int(self.headers["Content-Length"])))
            k = len(sent)
            if k == 1:
                return send_json(self, 503, {"error": {"message": "overloaded, try again"}})
            if k in (2, 3):                                    # look around, then cut the transcript to its first item
                cmd = "echo hello" if k == 2 else edit + shlex.quote((h / "transcript.json").as_posix())
                out = [{"type": "function_call", "id": f"fc{k}", "call_id": f"c{k}", "name": "bash",
                        "arguments": json.dumps({"command": cmd})}]
            else:
                out = [say("done " + "很长" * 3000)]
            send_sse(self, stream_events(reply(k, out)))

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        mod = load_runtime(h)
        mod.RETRY_DELAY_S = 0.01
        assert mod.Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()

    assert not [p for p in h.rglob("*.jsonl") if p.name in ("blobs.jsonl", "requests.jsonl")]   # not where the model looks
    r = calltrace.Reader(calltrace.trace_dir(h))
    assert sorted(r.requests) == [1, 2, 3, 4] and len(sent) == 4
    for n in r.requests:                                       # exactly the bytes that went over the wire
        assert r.check(n) and json.dumps(r.body(n)).encode() == sent[n - 1]
    first = r.responses[1][0]
    assert not first["ok"] and first["status"] == 503 and "overloaded" in first["error"]
    assert r.requests[2]["keep"] == r.requests[2]["items"] and r.requests[2]["add"] == []   # the retry: same list
    assert r.output(4)[1]["content"][0]["text"] == "done " + "很长" * 3000      # nothing cut
    journal = [json.loads(line) for line in (h / "log" / "journal.jsonl").read_text().splitlines()]
    (ed,) = r.edits
    assert ed["after"] == r.requests[4]["list"][:1] and not ed["added"]
    # The status was sent but was never part of the edited transcript.
    assert r.body(3)["input"][-1]["content"][0]["text"].startswith("[harness] turn 1 |")
    assert [r.blobs[x]["type"] for x in ed["removed"]] == ["reasoning", "function_call", "function_call_output"]
    assert next(e for e in journal if e["kind"] == "model_call")["request"] == 2


def test_the_trace_command_lists_rebuilds_and_verifies(tmp_path, monkeypatch, capsys):
    from freehand import cli, session
    from freehand.runtime.agent import Agent
    from fakes import FakeResponses, call
    srv = FakeResponses([[call("bash", 1, command="echo hi")], [say("ok")]])
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        a = Agent(d)
        a.start()
        a.submit("say hi")
    finally:
        srv.close()
    assert cli.main(["trace", d.name]) == 0
    out = capsys.readouterr().out
    assert "2 requests (0 failed)" in out and "ok · 1,000 in" in out
    assert calltrace.trace_dir(d) == session.sessions_dir().parent / "trace" / d.name and not (d / "log" / "trace").exists()
    assert cli.main(["trace", d.name, "--verify"]) == 0 and "2 of 2 requests rebuild exactly" in capsys.readouterr().out
    assert cli.main(["trace", d.name, "--request", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == srv.requests[1]


@pytest.mark.parametrize("counts, expected", [
    ({}, (0, 0, 0)),
    ({"prompt_tokens": "1234", "prompt_tokens_details": {"cached_tokens": "800", "cache_write_tokens": "30"}},
     (1234, 800, 30)),
])
def test_chat_usage_stays_numeric_in_trace_and_accounting(tmp_path, capsys, counts, expected):
    from fake_providers import FakeChat
    from freehand import cli, session
    from freehand.runtime.agent import Agent
    srv = FakeChat([{"content": "done"}], usage=counts)
    try:
        d = session.create(tmp_path, interactive=True, overrides={"provider": "openai-chat", "api_base": srv.url,
                                                                  "auth": "none", "model": "offline"})
        agent = Agent(d)
        agent.start()
        assert agent.submit("hello") == ("replied", "done")
    finally:
        srv.close()
    assert cli.main(["trace", d.name]) == 0
    assert f"ok · {expected[0]:,} in, 0 out" in capsys.readouterr().out
    usage = calltrace.Reader(calltrace.trace_dir(d)).responses[1][0]["usage"]
    assert "_unreported" not in usage
    details = usage["input_tokens_details"]
    assert (usage["input_tokens"], details["cached_tokens"], details["cache_write_tokens"]) == expected
    assert tuple(agent.meta[k] for k in ("input_tokens", "cached_tokens", "cache_write_tokens")) == expected


@pytest.mark.parametrize("raw, display", [(None, "0"), ("1234", "1,234")])
def test_trace_lists_legacy_nullable_or_string_usage(tmp_path, capsys, raw, display):
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    trace = calltrace.Trace(calltrace.trace_dir(d))
    n = trace.request({"messages": []}, "messages", 1)
    trace.response(n, True, usage={"input_tokens": raw, "output_tokens": "12"})
    assert cli.main(["trace", d.name]) == 0
    assert f"ok · {display} in, 12 out" in capsys.readouterr().out


def test_trace_identifies_provider_rejections_without_showing_messages_or_ids(tmp_path, capsys):
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    trace = calltrace.Trace(calltrace.trace_dir(d))
    # Already recorded WebSocket blocks have only the raw event and the code.
    event = {"type": "error", "sequence_number": 3, "response_id": "resp_private",
             "error": {"type": "invalid_request_error", "code": "invalid_request_error", "message": "Request blocked."}}
    for body, code, fields in [
        (json.dumps(event), "invalid_request_error", {}),
        (json.dumps({"type": "error", "message": "Request blocked.", "param": "private",
                     "error": {"code": "invalid_request_error"}}), "invalid_request_error", {}),
        ('{"error":{"message":"Request blocked. private"}}', "invalid_request_error", {}),
        ('{"error":{"message":"private"}}', "server_error",
         {"provider_error": {"event": "response.failed", "sequence_number": 5, "request_id": "req_private"}}),
        ("not json: private", "private_code", {}),
    ]:
        n = trace.request({"input": []}, "input", 1)
        trace.response(n, False, error_type="StreamFailure", error=body, code=code, **fields)
    assert cli.main(["trace", d.name]) == 0
    out = capsys.readouterr().out
    assert out.count("invalid_request_error") == 3 and out.count("Request blocked.") == 2
    assert "error sequence 3" in out and "response.failed sequence 5" in out and "server_error" in out
    assert "private" not in out and out.count("failed: StreamFailure") == 5


def test_trace_explains_legacy_network_failures_without_echoing_private_errors(tmp_path, capsys):
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    trace = calltrace.Trace(calltrace.trace_dir(d))
    for kind, status, error in [
        ("URLError", None, "<urlopen error [Errno 104] Connection reset by peer>"),
        ("SSLError", None, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] sslv3 alert bad record mac (_ssl.c:1234)"),
        ("URLError", None, "<urlopen error [Errno -2] fixture-private>"),
        ("URLError", None, "<urlopen error https://fixture-private.invalid/>"),
        ("HTTPStatusError", 503, "fixture-private response body"),
    ]:
        n = trace.request({"input": ["x" * 1024]}, "input", 1)
        trace.response(n, False, error_type=kind, status=status, error=error, latency_s=0.125)
    assert cli.main(["trace", d.name]) == 0
    out = capsys.readouterr().out
    assert "failed: URLError" in out and "[Errno 104] Connection reset by peer" in out
    assert "failed: SSLError" in out and "SSLV3_ALERT_BAD_RECORD_MAC" in out
    assert "0.125s" in out and "1 KiB" in out and "[Errno -2]" in out
    assert all(row.endswith("Z") for row in out.splitlines() if "failed:" in row)
    assert "failed: 503" in out and "fixture-private" not in out


def test_trace_distinguishes_connect_upload_headers_and_stream_then_recovers(tmp_path, monkeypatch, capsys):
    from freehand import cli, session
    from freehand.runtime import auth
    from freehand.runtime.agent import Agent
    # Keep urllib and http.client in the loop: only errors up to and including send are wrapped in URLError.
    session.save_setting("api_base", "https://example.invalid/v1")
    d = session.create(tmp_path, interactive=True)
    agent = Agent(d)
    agent.start()
    agent._sleep = lambda seconds: None
    monkeypatch.setenv("no_proxy", "*")
    send, headers, stream, ok = Mock(), Mock(), Mock(), Mock()
    send.sendall.side_effect = [None, ConnectionResetError(errno.ECONNRESET, "fixture-private")]
    alert = ssl.SSLError(ssl.SSL_ERROR_SSL, "fixture-private")
    alert.reason = "SSLV3_ALERT_BAD_RECORD_MAC"
    headers.makefile.side_effect = alert
    stream.makefile.return_value = io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
    body = json.dumps(reply(1, [say("ok")])).encode()
    ok.makefile.return_value = io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + body)
    for sock in (send, headers, stream, ok):
        sock.version.return_value = "TLSv1.3"
    dns = socket.gaierror(socket.EAI_AGAIN, "fixture-private")
    monkeypatch.setattr(auth, "connect_tcp", Mock(side_effect=[dns, send, headers, stream, ok]))
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", lambda ctx, sock, **kw: sock)
    assert agent.call_model()["status"] == "completed"
    r = calltrace.Reader(calltrace.trace_dir(d))
    first, second, third, fourth, last = [r.responses[n][0] for n in range(1, 6)]
    assert first["error_type"] == second["error_type"] == "URLError" and third["error_type"] == "SSLError"
    assert fourth["error_type"] == "StreamInterrupted" and last["ok"] and "network" not in last
    assert first["network"]["cause"] == "gaierror" and first["network"]["phase"] == "connect"
    assert second["network"]["phase"] == "send" and second["network"]["errno"] == errno.ECONNRESET
    assert third["network"]["phase"] == "headers" and third["network"]["ssl_reason"] == alert.reason
    assert "errno" not in third["network"] and fourth["network"]["phase"] == "response"
    assert all(r.check(n) for n in r.requests) and len({q["sha"] for q in r.requests.values()}) == 1
    assert cli.main(["trace", d.name]) == 0
    out = capsys.readouterr().out
    assert "gaierror (DNS)" in out and "ConnectionResetError" in out and "sending request" in out
    assert "HTTPS" in out and "TLSv1.3" in out and "waiting for headers" in out
    assert alert.reason in out and "fixture-private" not in out


def test_trace_keeps_certificate_verification_code_without_retrying(tmp_path, monkeypatch):
    h = make_session(tmp_path, "https://example.invalid/v1", auth="none")
    mod = load_runtime(h)
    agent = mod.Agent(h)
    agent.start()
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(mod._auth, "connect_tcp", Mock())
    error = ssl.SSLCertVerificationError(ssl.SSL_ERROR_SSL, "certificate verify failed")
    error.reason = "CERTIFICATE_VERIFY_FAILED"
    error.verify_code = 20
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", Mock(side_effect=error))
    agent._sleep = Mock(side_effect=AssertionError("certificate failure retried"))
    with pytest.raises(mod.ModelError, match="certificate verify failed"):
        agent.call_model()
    r = calltrace.Reader(calltrace.trace_dir(h))
    assert len(r.requests) == 1
    assert r.responses[1][0]["network"] == {"transport": "https", "phase": "handshake",
                                           "cause": "SSLCertVerificationError", "ssl_reason": error.reason,
                                           "verify_code": 20}


def test_trace_shows_websocket_fallback_even_if_the_http_attempt_succeeds(tmp_path, monkeypatch, capsys):
    from fakes import FakeResponses
    from freehand import cli, session
    from freehand.runtime import wsclient
    from freehand.runtime.agent import Agent
    srv = FakeResponses([[say("ok")]])
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        agent = Agent(d)
        agent.start()
        agent.cfg["mid_turn_steering"] = True
        agent.steerable = True
        reset = ConnectionResetError(errno.ECONNRESET, "fixture-private")
        monkeypatch.setattr(wsclient, "WebSocket", Mock(side_effect=reset))
        assert agent.submit("hello") == ("replied", "ok")
    finally:
        srv.close()
    assert cli.main(["trace", d.name]) == 0
    out = capsys.readouterr().out
    assert "1 requests (0 failed)" in out and "WebSocket fallback" in out
    assert "ConnectionResetError" in out and "fixture-private" not in out


def test_trace_distinguishes_full_input_from_websocket_payloads(tmp_path, capsys):
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    trace = calltrace.Trace(calltrace.trace_dir(d))
    body = {"input": ["x" * 16384, "result"]}
    n = trace.request(body, "input", 2)
    trace.note(n, "websocket_send", incremental=True, reason="extension", items=1, bytes=1024)
    trace.note(n, "websocket_send", incremental=False, reason="rejected", items=2, bytes=16424)
    trace.response(n, True)
    assert cli.main(["trace", d.name]) == 0
    line, = (line for line in capsys.readouterr().out.splitlines() if "ok ·" in line)
    assert "WS delta 1,024 B" in line and "WS full 16,424 B (rejected)" in line
    assert f"logical {len(json.dumps(body).encode()):,} B" in line
    assert cli.main(["trace", d.name, "--request", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == body


def test_trace_shows_upload_encoding_separately_from_logical_bytes(tmp_path, capsys):
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    trace = calltrace.Trace(calltrace.trace_dir(d))
    n = trace.request({"input": ["foo"]}, "input", 1)
    trace.note(n, "websocket_send", incremental=True, reason="extension", items=1, bytes=1638400,
               payload_bytes=1100000, compression="permessage-deflate", frames=2)
    trace.response(n, True)
    n = trace.request({"input": ["bar"]}, "input", 2)
    trace.note(n, "http_upload", encoding="zstd", planned_bytes=4096)
    trace.response(n, True)
    n = trace.request({"input": ["baz"]}, "input", 3)
    trace.note(n, "websocket_send", incremental=False, reason="initial", items=1, bytes=512, compression="unavailable")
    trace.response(n, True)
    assert cli.main(["trace", d.name]) == 0
    out = capsys.readouterr().out
    assert "WS delta 1,638,400 B" in out and "permessage-deflate 1,100,000 B" in out and "2 frames" in out
    assert "HTTP zstd 4,096 B planned" in out
    assert "deflate unavailable" in out


def test_removing_a_session_removes_its_trace(tmp_path):
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    calltrace.Trace(calltrace.trace_dir(d)).put({"x": 1})
    assert cli.main(["sessions", "rm", d.name, "-y"]) == 0
    assert not d.exists() and not calltrace.trace_dir(d).exists()


def test_removing_a_session_that_is_running_elsewhere_is_refused(tmp_path, capsys):
    from freehand import cli, session
    from freehand.runtime.agent import Agent
    d = session.create(tmp_path, interactive=True)
    trace = calltrace.trace_dir(d)
    calltrace.Trace(trace).put({"x": 1})
    with Agent(d)._session_lock():
        assert cli.main(["sessions", "rm", d.name, "-y"]) == 1
        assert "working in that session" in capsys.readouterr().err
        assert d.is_dir() and trace.is_dir()
    assert cli.main(["sessions", "rm", d.name, "-y"]) == 0
    assert not d.exists() and not trace.exists()


def test_removing_a_session_without_confirmation_keeps_it(tmp_path, monkeypatch, capsys):
    import io
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    monkeypatch.setattr("sys.stdin", io.StringIO())
    assert cli.main(["sessions", "rm", d.name]) == 1
    assert "nothing was deleted" in capsys.readouterr().err
    assert d.is_dir()


def test_trace_labels_planned_bytes_and_recovery_separately_from_writes(tmp_path, capsys):
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    trace = calltrace.Trace(calltrace.trace_dir(d))
    for phase in ("write", "preflight"):
        n = trace.request({"input": ["x"]}, "input", 1)
        if phase == "preflight":
            trace.note(n, "websocket_recovery")
        trace.note(n, "websocket_send_failed", phase=phase, planned_bytes=5120, limit_bytes=4096,
                   incremental=False, reason="initial", elapsed_ms=12)
        trace.note(n, "transport_fallback", network={"close_code": 1009}, cooldown_s=300)
        trace.response(n, True)
    assert cli.main(["trace", d.name]) == 0
    failed, skipped = [line for line in capsys.readouterr().out.splitlines() if "ok ·" in line]
    assert "WS full 5,120 B" not in failed and "5,120 B planned" in failed and "close 1009" in failed
    assert "WS recovery" in skipped and "not sent" in skipped and "limit 4,096 B" in skipped
    assert "cooldown 300s" in failed and "12 ms" in failed
    assert cli.main(["trace", d.name, "--verify"]) == 0
