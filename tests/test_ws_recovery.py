"""Transport recovery between Responses calls, using a local server and a controlled cooldown clock."""
from __future__ import annotations

import json
import ssl
from unittest.mock import Mock

import pytest

from fake_ws import FakeResponsesWS
from fakes import make_session, say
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
    assert len([c for c in agent.observer.call_args_list if c.args[0] == "transport_fallback"]) == 1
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
    assert len([c for c in agent.observer.call_args_list if c.args[0] == "transport_fallback"]) == 2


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
