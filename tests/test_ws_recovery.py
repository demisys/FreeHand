"""Transport recovery between Responses calls, using a local server and a controlled cooldown clock."""
from __future__ import annotations

import json
import socket
import ssl
import struct
from unittest.mock import Mock

import pytest

from fake_ws import FakeResponsesWS, _frame
from fakes import call, make_session, say
from freehand.runtime import agent as runtime, calltrace, providers, wsclient


@pytest.fixture
def session(tmp_path, monkeypatch):
    srv = FakeResponsesWS([[say("ok")]] * 12)
    clock = Mock(wraps=runtime.time)
    clock.monotonic.return_value = 0
    monkeypatch.setattr(runtime, "time", clock)  # Not the socket or stall watch timers.
    agent = runtime.Agent(make_session(tmp_path, srv.url, model="gpt-6.3-astra", auth="none",
                                       mid_turn_steering=True, websocket_continuation=True))
    agent.steerable = True
    agent.start()
    agent._sleep = Mock()
    agent.observer = Mock()
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "start"}]))
    try:
        yield agent, srv, clock.monotonic
    finally:
        agent._rest()
        srv.close()


def notes(agent, kind):
    return [n for n in calltrace.Reader(agent.trace.dir).notes if n["kind"] == kind]


def fallback_notice_count(agent):
    return sum(c.args[0] == "transport_fallback" for c in agent.observer.call_args_list)


def break_upload(agent, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(wsclient.WebSocket, "_send", Mock(side_effect=BrokenPipeError()))
        return agent.call_model()


@pytest.fixture
def due(session, monkeypatch):
    agent, srv, clock = session
    agent.call_model()
    agent._rest()
    break_upload(agent, monkeypatch)
    assert len(srv.http) == 1 and agent._ws_off
    clock.return_value = 300
    return session


def test_trim_then_broken_upload_recovers_full_before_delta(session, monkeypatch):
    agent, srv, clock = session
    image = runtime.image_part(b"\x89PNG\r\n\x1a\n" + b"pixel" * 5000)
    agent.items.append(agent.provider.user([image]))
    agent.call_model()
    agent.items.pop(0)  # A history edit forces a fresh full request.
    break_upload(agent, monkeypatch)
    clock.return_value = 299
    agent.call_model()
    assert len(srv.http) == 2 and len(srv.creates) == 1
    clock.return_value = 300
    result = agent.call_model()
    assert len(srv.creates) == 2 and "previous_response_id" not in srv.creates[-1]
    assert srv.inputs[-1] == srv.http[-1]["input"] == [agent.provider.user([image])]
    agent.items.extend(agent.provider.digest(result, True)[0])
    agent.items.append(agent.provider.note("next"))
    agent.call_model()
    assert srv.creates[-1]["previous_response_id"] == "resp2"
    assert not agent._ws_off and len(srv.http) == 2 and not agent._sleep.called
    assert [n["n"] for n in notes(agent, "websocket_recovery")] == [4]
    assert notes(agent, "transport_fallback")[0]["cooldown_s"] == 300


@pytest.mark.parametrize("failure", ["never_worked", "disabled", "refused", "certificate", "exhaustion"])
def test_nonrecoverable_fallback_stays_on_http(session, monkeypatch, failure):
    agent, srv, clock = session
    if failure != "never_worked":
        agent.call_model()
        agent._rest()
    if failure == "disabled":
        agent.cfg["websocket_continuation"] = False
    if failure == "exhaustion":
        agent.cfg["stream_max_retries"] = 0
        srv.script.insert(0, {"error": {"code": "server_error"}})
        agent.call_model()
    else:
        error = {"refused": wsclient.HandshakeError(404, "no", {}),
                 "certificate": ssl.SSLCertVerificationError()}.get(failure, ConnectionResetError())
        with monkeypatch.context() as patch:
            patch.setattr(wsclient, "WebSocket", Mock(side_effect=error))
            agent.call_model()
    clock.return_value = 3600
    agent.cfg["websocket_continuation"] = True
    agent.call_model()
    assert agent._ws_off and len(srv.http) == 2 and not notes(agent, "websocket_recovery")


def test_only_a_foreground_call_with_steering_can_claim_recovery(due):
    agent, srv, clock = due
    srv.script.insert(0, [])
    assert not agent.compact_context(focus="summarize")
    agent.steerable = False
    agent.call_model()
    assert len(srv.http) == 3 and not notes(agent, "websocket_recovery")
    agent.steerable = True
    agent.cfg["websocket_continuation"] = False
    agent.call_model()
    assert len(srv.http) == 4 and not notes(agent, "websocket_recovery")
    agent.cfg["websocket_continuation"] = True
    agent.call_model()
    assert len(srv.creates) == 2 and not agent._ws_off


@pytest.mark.parametrize("refresh", [False, True])
def test_cooldown_expiring_during_http_retries_never_switches_transport(due, monkeypatch, refresh):
    agent, srv, clock = due
    clock.return_value = 299
    post = providers._post

    def fail_once(*args):
        clock.return_value = 301
        monkeypatch.setattr(providers, "_post", post)
        if refresh:
            raise providers.HTTPStatusError(401, "")
        raise TimeoutError()

    monkeypatch.setattr(providers, "_post", fail_once)
    monkeypatch.setattr(agent, "credentials", lambda force_refresh: (None, "chatgpt" if refresh else "none"))
    agent.call_model()
    assert len(srv.http) == 2 and len(srv.creates) == 1
    agent.call_model()
    assert len(srv.creates) == 2


@pytest.mark.parametrize("phase", ["connect", "send", "stream"])
def test_cancelled_probe_keeps_the_cooldown(due, monkeypatch, phase):
    agent, srv, clock = due

    def cancel(*args, **kwargs):
        agent.cancel()
        raise OSError("cancelled")

    with monkeypatch.context() as patch:
        patch.setattr(wsclient.WebSocket, {"connect": "__init__", "send": "_send", "stream": "recv_json"}[phase],
                      cancel)
        with pytest.raises(runtime.Cancelled):
            agent.call_model()
    assert len(srv.http) == 1 and agent._ws_off
    agent._cancel.clear()
    clock.return_value = 599
    agent.call_model()
    assert len(srv.http) == 2
    clock.return_value = 600
    agent.call_model()
    assert not agent._ws_off


def test_recovery_cycles_are_spaced_and_do_not_repeat_notices(due, monkeypatch):
    agent, srv, clock = due
    for n in range(1, 7):
        clock.return_value = 300 * n
        break_upload(agent, monkeypatch)
        clock.return_value += 299
        agent.call_model()
    assert len(notes(agent, "websocket_recovery")) == 6
    assert len(notes(agent, "transport_fallback")) == 7
    assert fallback_notice_count(agent) == 1
    clock.return_value += 1
    agent.call_model()
    assert not agent._ws_off and len(srv.creates) == 2


@pytest.mark.parametrize("status,headers,body", [
    (503, {}, "gateway"), (503, {"Retry-After": "0"}, "gateway"),
    (503, {}, '{"error":{"code":"authentication_error"}}'), (401, {}, ""), (429, {}, ""),
    (404, {}, ""), (501, {}, ""), (505, {}, ""),
])
def test_failed_upgrade_on_recovery(due, monkeypatch, status, headers, body):
    agent, srv, clock = due
    agent.cfg.update(request_max_retries=0, stream_max_retries=0)
    fail = Mock(side_effect=wsclient.HandshakeError(status, body, headers))
    with monkeypatch.context() as patch:
        patch.setattr(wsclient, "WebSocket", fail)
        if status in (401, 429) or "authentication_error" in body:
            with pytest.raises(runtime.ModelError) as exc:
                agent.call_model()
            assert exc.value.status == status and len(srv.http) == 1
        else:
            agent.call_model()
            assert len(srv.http) == 2
    assert fail.call_count == 1 and agent._ws_off
    assert (agent._sleep.call_args_list[0].args == (0.0,) if headers else not agent._sleep.called)
    clock.return_value = 600
    agent.call_model()
    assert agent._ws_off == (status in (404, 501, 505))


@pytest.mark.parametrize("limit", [0, 1])
def test_interrupted_probe_preserves_http_stream_budget(due, monkeypatch, limit):
    agent, srv, clock = due
    agent.cfg["stream_max_retries"] = limit
    drop = Mock(side_effect=wsclient.Closed("dropped"))
    monkeypatch.setattr(wsclient.WebSocket, "recv_json", drop)
    post = Mock(side_effect=providers.StreamInterrupted("also dropped"))
    monkeypatch.setattr(providers, "_post", post)
    with pytest.raises(runtime.ModelError):
        agent.call_model()
    assert drop.call_count == 1 and post.call_count == limit + 1 and agent._sleep.call_count == limit
    assert agent._ws_off and len(notes(agent, "transport_fallback")) == 2
    assert fallback_notice_count(agent) == 2


def test_service_change_forgets_recovery_and_prior_success(due, monkeypatch):
    agent, srv, clock = due
    agent.switch_api(agent.cfg["model"], providers.RESPONSES, api_base=srv.url + "/new")
    break_upload(agent, monkeypatch)
    clock.return_value = 900
    agent.call_model()
    assert len(srv.http) == 3 and not notes(agent, "websocket_recovery")


def test_unreadable_probe_uses_the_one_parse_retry_over_http(due, monkeypatch):
    agent, srv, clock = due
    unreadable = Mock(side_effect=json.JSONDecodeError("bad frame", "", 0))
    monkeypatch.setattr(wsclient.WebSocket, "recv_json", unreadable)
    agent.call_model()
    assert unreadable.call_count == 1 and len(srv.http) == 2 and agent._ws_off


def test_exhausted_probe_stream_failure_schedules_another_cycle(due):
    agent, srv, clock = due
    agent.cfg["stream_max_retries"] = 1
    srv.script[:0] = [{"error": {"code": "server_error"}}] * 2
    agent.call_model()
    assert len(srv.creates) == 3 and len(srv.http) == 2 and agent._ws_off
    clock.return_value = 600
    agent.call_model()
    assert len(srv.creates) == 4 and not agent._ws_off


@pytest.mark.parametrize("error", [ssl.SSLCertVerificationError(), wsclient.ProtocolError("bad upgrade")])
def test_protocol_or_certificate_failure_stops_recovery(due, monkeypatch, error):
    agent, srv, clock = due
    with monkeypatch.context() as patch:
        patch.setattr(wsclient, "WebSocket", Mock(side_effect=error))
        agent.call_model()
    clock.return_value = 600
    agent.call_model()
    assert len(srv.http) == 3 and agent._ws_off


LIMIT_HEADER = "X-Codex-WebSocket-Max-Message-Bytes"


def full_bytes(agent):
    body = agent.provider.body(agent, False)
    del body["stream"]
    return len(json.dumps({**body, "type": "response.create"}).encode())


def extend(agent, text="next"):
    result = agent.call_model()
    agent.items.extend(agent.provider.digest(result, True)[0])
    agent.items.append(agent.provider.note(text))


@pytest.mark.parametrize("value", ["equal", "0", "-1", "²", pytest.param("9" * 5000, id="too-long"), "1.5"])
def test_websocket_limit_accepts_exact_size_and_ignores_invalid_values(session, value):
    agent, srv, _ = session
    agent.items.append(agent.provider.note("🌲" * 100))
    size = full_bytes(agent)
    srv.upgrade_headers[LIMIT_HEADER] = str(size) if value == "equal" else value
    agent.call_model()
    assert len(srv.creates) == 1 and not srv.http
    sent, = notes(agent, "websocket_send")
    assert sent["bytes"] == size
    assert sent.get("limit_bytes") == (size if value == "equal" else None)


@pytest.mark.parametrize("enabled", [True, False])
def test_first_oversized_upload_skips_send_and_can_recover_after_trim(session, monkeypatch, enabled):
    agent, srv, clock = session
    agent.cfg["websocket_continuation"] = enabled
    agent.items.append(agent.provider.note("🌲" * 100))
    size = full_bytes(agent)
    srv.upgrade_headers[LIMIT_HEADER] = str(size - 1)
    with monkeypatch.context() as patch:
        send = Mock()
        patch.setattr(wsclient.WebSocket, "_send", send)
        # Never block on a fake successful send if the preflight check regresses.
        patch.setattr(wsclient.WebSocket, "recv_json", Mock(side_effect=wsclient.Closed("not written")))
        agent.cfg["stream_max_retries"] = 0
        agent.call_model()
        assert not send.called
    assert len(srv.http) == 1 and agent._ws_off and not agent._ws_worked and not agent._sleep.called
    assert not notes(agent, "websocket_send")
    skip, = notes(agent, "websocket_send_failed")
    assert skip["planned_bytes"] == size and skip["limit_bytes"] == size - 1 and skip["phase"] == "preflight"
    trace = calltrace.Reader(agent.trace.dir)
    assert trace.check(1) and srv.http == [trace.body(1)]
    agent.items.pop()
    clock.return_value = 300
    agent.call_model()
    assert len(srv.creates) == int(enabled) and agent._ws_off is not enabled


@pytest.mark.parametrize("reject", [False, True])
def test_limit_applies_to_delta_and_rejected_deltas_full_retry(session, reject):
    agent, srv, _ = session
    srv.upgrade_headers[LIMIT_HEADER] = str(full_bytes(agent) + 128)
    extend(agent, "x" * (80 if reject else 1000))
    if reject:
        srv.script.insert(0, {"error": {"code": "previous_response_not_found"}})
    agent.call_model()
    assert len(srv.creates) == 1 + int(reject) and agent.provider._parent is None
    assert srv.http == [agent.provider.body(agent, False)] and not agent._sleep.called
    skip, = notes(agent, "websocket_send_failed")
    assert skip["reason"] == ("rejected" if reject else "extension")
    assert skip["incremental"] is not reject and skip["planned_bytes"] > skip["limit_bytes"]


def test_oversized_steer_waits_in_the_inbox(session, monkeypatch):
    agent, srv, _ = session
    size = full_bytes(agent)
    srv.upgrade_headers[LIMIT_HEADER] = str(size)
    # A tool call ends the response without waiting for an acknowledgement even if a steer was sent.
    srv.script[0] = [call("bash", 1, command="echo ok")]
    writes = []
    send = wsclient.WebSocket._send

    def capture(ws, opcode, data):
        writes.append(json.loads(data)["type"])
        send(ws, opcode, data)

    monkeypatch.setattr(wsclient.WebSocket, "_send", capture)
    agent.queue_message("x" * size)
    result = agent.call_model()
    assert not result["_steered"] and writes == ["response.create"] and not srv.http
    assert agent.take_pending() == [("x" * size, [])]


def close_frame(code):
    data = struct.pack("!H", code) + b"fixture-private"
    return bytes([0x88, len(data)]) + data


@pytest.mark.parametrize("delta", [False, True])
def test_early_1009_means_http_without_a_stream_retry(session, delta):
    agent, srv, _ = session
    if delta:
        extend(agent)
    srv.script.insert(0, _frame({"type": "rate_limits.updated"}) + close_frame(1009))
    agent.call_model()
    assert len(srv.creates) == 1 + int(delta) and not agent._sleep.called
    assert srv.http == [agent.provider.body(agent, False)] and agent.provider._parent is None
    fallback, = notes(agent, "transport_fallback")
    assert fallback["network"]["close_code"] == 1009 and fallback["cooldown_s"] == 300
    assert "fixture-private" not in str(fallback) and not notes(agent, "websocket_send_failed")
    assert len(notes(agent, "websocket_send")) == len(srv.creates)


@pytest.mark.parametrize("failure", ["broken_pipe", "gateway", "size"])
def test_transient_probe_failure_after_first_size_rejection_keeps_recovery_quiet(session, monkeypatch, failure):
    agent, srv, clock = session
    srv.script.insert(0, close_frame(1009))
    agent.call_model()
    assert not agent._ws_worked and len(srv.http) == 1
    clock.return_value = 300
    if failure == "broken_pipe":
        break_upload(agent, monkeypatch)
    elif failure == "gateway":
        with monkeypatch.context() as patch:
            patch.setattr(wsclient, "WebSocket", Mock(side_effect=wsclient.HandshakeError(503, "", {})))
            agent.call_model()
    else:
        srv.script.insert(0, close_frame(1009))
        agent.call_model()
    assert len(notes(agent, "transport_fallback")) == 2
    assert fallback_notice_count(agent) == 1
    clock.return_value = 599
    agent.call_model()
    assert len(srv.http) == 3
    clock.return_value = 600
    agent.call_model()
    assert len(srv.http) == 3 and agent._ws_worked and not agent._ws_off
    assert "previous_response_id" not in srv.creates[-1]


@pytest.mark.parametrize("code", [1008, 1009, 1011, 1013])
def test_late_1009_and_other_closes_still_use_stream_retry(session, code):
    agent, srv, _ = session
    created = _frame({"type": "response.created", "response": {"id": "r1"}})
    srv.script.insert(0, (created if code == 1009 else b"") + close_frame(code))
    agent.call_model()
    assert len(srv.creates) == 2 and agent._sleep.call_count == 1 and not srv.http
    assert calltrace.Reader(agent.trace.dir).responses[1][0]["network"]["close_code"] == code


def fail_write(monkeypatch, reply):
    send = wsclient.WebSocket._send

    def fail(ws, opcode, data):
        if opcode != 1:
            return send(ws, opcode, data)
        monkeypatch.setattr(wsclient.WebSocket, "_send", send)
        ws._buf = reply
        raise BrokenPipeError(32, "write failed")

    monkeypatch.setattr(wsclient.WebSocket, "_send", fail)


@pytest.mark.parametrize("prefix,code", [
    (b"", 1009), (b"\x89\x02hi", 1009), (_frame({"type": "limits"}), 1009),
    (_frame({"type": "response.created"}), None), (b"\x01\x02{}", None),
    (b"\x81\x01!", None), (b"\x81\x7e\xff\xff", None),
    pytest.param(_frame({"data": "x" * 65536}), None, id="over-scan-budget"),
    pytest.param(_frame({"type": "error", "error": {"code": ["malformed"]}}), None, id="bad-code"),
    pytest.param(_frame({"type": "error", "error": {"retry_after_ms": 10**350}}), None, id="bad-delay"),
])
def test_failed_write_only_uses_complete_early_replies(session, monkeypatch, prefix, code):
    agent, srv, _ = session
    fail_write(monkeypatch, prefix + close_frame(1009))
    agent.call_model()
    assert len(srv.http) == 1 and not srv.creates and not notes(agent, "websocket_send")
    failed, = notes(agent, "websocket_send_failed")
    assert failed["planned_bytes"] == full_bytes(agent) and failed["phase"] == "write"
    assert failed["cause"] == "BrokenPipeError" and failed["errno"] == 32 and failed["elapsed_ms"] >= 0
    assert failed.get("close_code") == code and "fixture-private" not in str(failed)
    assert (agent._ws_retry_at == 300) == (code == 1009)


@pytest.mark.parametrize("kind", ["error", "response.failed"])
def test_early_service_error_takes_precedence_over_broken_pipe_and_close(session, monkeypatch, kind):
    agent, srv, _ = session
    error = {"code": "authentication_error"}
    reply = {"type": kind, **({"error": error} if kind == "error" else {"response": {"error": error}})}
    fail_write(monkeypatch, _frame(reply) + close_frame(1009))
    with pytest.raises(runtime.ModelError) as exc:
        agent.call_model()
    assert exc.value.code == "authentication_error" and not srv.http and not agent._ws_off
    assert len(notes(agent, "websocket_send_failed")) == 1


def test_failed_write_respects_early_rate_limit_and_delay(session, monkeypatch):
    agent, srv, _ = session
    extend(agent)
    error = {"code": "rate_limit_exceeded", "retry_after_ms": 2000}
    fail_write(monkeypatch, _frame({"type": "error", "error": error}))
    agent.call_model()
    assert len(srv.creates) == 2 and not srv.http and "previous_response_id" not in srv.creates[-1]
    agent._sleep.assert_called_once_with(2.0)


def test_early_delta_rejection_uses_existing_full_retry(session, monkeypatch):
    agent, srv, _ = session
    extend(agent)
    fail_write(monkeypatch, _frame({"type": "error", "error": {"code": "previous_response_not_found"}}))
    agent.call_model()
    assert len(srv.creates) == 2 and not srv.http and not agent._sleep.called
    assert "previous_response_id" not in srv.creates[-1]
    assert notes(agent, "websocket_send")[-1]["reason"] == "rejected"
    assert notes(agent, "websocket_send_failed")[0]["incremental"]


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_send_checks_only_pending_socket_data_and_honors_cancel(session, monkeypatch, cancel):
    agent, srv, _ = session
    client, peer = socket.socketpair()
    with client, peer:
        def fail(ws, opcode, data):
            ws.sock.close()
            ws.sock = client
            client.settimeout(1)
            reply = close_frame(1009)
            ws._buf = reply[:1]
            peer.sendall(reply[1:])
            if cancel:
                agent.cancel()
            raise ConnectionResetError()

        monkeypatch.setattr(wsclient.WebSocket, "_send", fail)
        if cancel:
            with pytest.raises(runtime.Cancelled):
                agent.call_model()
            assert not agent._ws_off and not srv.http
        else:
            agent.call_model()
            assert notes(agent, "transport_fallback")[0]["network"]["close_code"] == 1009
            assert len(srv.http) == 1
