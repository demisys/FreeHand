"""Recovery budgets and cancellation, using scripted sends rather than a model API."""
from __future__ import annotations

import json
import socket
import ssl
import urllib.error
from email.utils import formatdate

import pytest

from fakes import load_runtime, make_session, say


@pytest.fixture()
def runner(tmp_path, monkeypatch):
    mod = load_runtime(make_session(tmp_path, "https://example.invalid/v1", auth="none"))
    agent = mod.Agent(tmp_path / "session")
    agent.start()
    agent.log_to_stderr = False
    waits, events, sends = [], [], []
    monkeypatch.setattr(mod.random, "uniform", lambda a, b: 1.0)
    agent._sleep = waits.append
    agent.observer = lambda kind, data: events.append((kind, data))

    def script(outcomes):
        sequence = iter(outcomes)

        def send(agent, token, kind):
            sends.append(list(agent.items))
            out = next(sequence)
            if callable(out):
                out = out(agent)
            if isinstance(out, Exception):
                raise out
            return out
        monkeypatch.setattr(agent.provider, "send", send)

    return mod, agent, waits, events, sends, script


def test_http_retries_end_without_spending_the_stream_budget(runner):
    mod, agent, waits, events, sends, script = runner
    script([mod._providers.HTTPStatusError(503, '{"error":{"message":"busy"}}')] * 5)
    with pytest.raises(mod.ModelError):
        agent.call_model()
    assert len(sends) == 5
    assert waits == pytest.approx([.2, .4, .8, 1.6])
    assert [(e["layer"], e["attempt"], e["max_retries"]) for k, e in events if k == "retry"] == [
        ("request", n, 4) for n in range(1, 5)]


@pytest.mark.parametrize("edited", [False, True])
def test_interrupted_stream_has_five_reconnections_and_preserves_input(runner, edited):
    mod, agent, waits, events, sends, script = runner
    agent.edited_pending = edited
    script([mod.StreamInterrupted("cut")] * 6)
    with pytest.raises(mod.ModelError):
        agent.call_model()
    assert len(sends) == 6 and all(items == sends[0] for items in sends)
    assert waits == pytest.approx([.2, .4, .8, 1.6, 3.2])
    assert all(e["layer"] == "stream" and e["max_retries"] == 5 for k, e in events if k == "retry")


def test_unrelated_stream_validation_keeps_its_retry_budget(runner):
    mod, agent, waits, events, sends, script = runner
    agent.edited_pending = True
    error = {"code": "validation_error", "message": "Unsupported service tier"}
    script([mod.StreamFailure(error["code"], json.dumps({"error": error})), {"output": []}])
    assert agent.call_model()["output"] == []
    assert len(sends) == 2 and sends[0] == sends[1] and waits == [.2]
    assert agent.edited_pending is True


@pytest.mark.parametrize("code,attempts", [("invalid_request_error", 1), ("server_error", 2)])
def test_server_error_without_message_does_not_dump_event_or_untrusted_metadata(runner, code, attempts):
    mod, agent, waits, events, sends, script = runner
    agent.cfg.update(stream_max_retries=1)
    error = {"code": code, "param": "input[0]: fixture-private", "type": "fixture-private " * 100}
    event = {"type": "error", "sequence_number": "fixture-private", "response_id": "resp_1\nfixture-private",
             "request_id": {"name": "fixture-private"}, "error": error}

    def failed(agent):
        return mod._providers.read_stream([f"data: {json.dumps(event)}\n".encode(), b"\n"])

    script([failed] * attempts)
    status, summary = agent.submit("hello")
    assert status == "error" and code in summary and len(sends) == attempts
    assert "fixture-private" not in summary and "no details" in summary
    assert all("fixture-private" not in str(data) for kind, data in events if kind in ("log", "retry"))


@pytest.mark.parametrize("code,rejected", [
    ("server_overloaded", False), ("policy_capacity_unavailable", False), ("rate_limit_exceeded", False),
    (429, False), ("429.0", False), (503, False), ("503.0", False), (400, True), ("invalid_request_error", True),
    (" 503 ", False), ("\trate_limit_error\n", False),
])
def test_gateway_service_error_code_takes_precedence_over_generic_type(runner, code, rejected):
    mod, agent, waits, _, sends, script = runner
    agent.cfg["stream_max_retries"] = 0
    event = {"type": "error", "error": {"code": code, "type": "invalid_request_error", "message": "Try later"}}

    def failed(agent):
        return mod.read_stream([f"data: {json.dumps(event)}\n".encode(), b"\n"])

    script([failed])
    status, summary = agent.submit("hello")
    assert status == "error" and len(sends) == 1 and not waits
    assert str(code).strip() in summary and "invalid_request_error" in summary and "Try later" in summary
    assert ("rejected the request" if rejected else "reported an error") in summary


@pytest.mark.parametrize("websocket", [False, True])
@pytest.mark.parametrize("kind", ["error", "response.failed"])
@pytest.mark.parametrize("code", ["server_error", "invalid_request_error"])
def test_deep_gateway_message_cannot_interrupt_retry_handling(runner, websocket, kind, code):
    mod, agent, waits, events, sends, script = runner
    # The JSON recursion limit varies across supported Pythons. Exercise broken and balanced embedded JSON.
    message = 'Gateway: {"x":' + "[" * 300_000
    if code == "invalid_request_error":
        message += "]" * 300_000 + "}"
    event = {"type": kind, "message": message}
    if kind == "error":
        event["error"] = {"code": code}
    else:
        event["response"] = {"error": {"code": code}}

    def failed(agent):
        if websocket:
            raise mod._providers._ws_error(event, incremental=False, started=False)
        return mod.read_stream([f"data: {json.dumps(event)}\n".encode(), b"\n"])

    script([failed, {"output": []}])
    if code == "server_error":
        assert agent.call_model()["output"] == []
        assert len(sends) == 2 and waits == [.2]
        assert [data["detail"] for k, data in events if k == "retry"] == [message[:400]]
    else:
        with pytest.raises(mod.ModelError) as exc:
            agent.call_model()
        assert len(sends) == 1 and not waits
        assert exc.value.code == code and exc.value.provider_detail == message[:400]


def test_deep_http_error_body_preserves_request_retry(runner):
    mod, agent, waits, events, sends, script = runner
    body = '{"x":' + "[" * 300_000
    script([mod._providers.HTTPStatusError(503, body), {"output": []}])
    assert agent.call_model()["output"] == []
    assert len(sends) == 2 and waits == [.2]
    assert [data["detail"] for k, data in events if k == "retry"] == [body[:400]]


@pytest.mark.parametrize("outer,error,reported", [
    (503, {}, True), ("503.0", {}, True), (429, {}, True), ("rate_limit_exceeded", {}, True),
    (" 503 ", {}, True), ("\t429.0\n", {}, True), (" server_error ", {}, True),
    (503, {"type": "content_policy_violation"}, False), (503, {"code": "invalid_request_error"}, False),
    (400, {}, False), (" 400 ", {}, False), ("private_code", {}, False), (" private_code ", {}, False),
    ({"private": 503}, {}, False), ([503], {}, False), (503, {"code": " private_code "}, False),
])
def test_failed_event_outer_service_code_is_only_for_display(runner, outer, error, reported):
    mod, agent, waits, _, sends, script = runner
    agent.cfg["stream_max_retries"] = 1
    error = {"type": "invalid_request_error", "message": "Try later", **error}
    event = {"type": "response.failed", "code": outer, "response": {"error": error}}

    def failed(agent):
        with pytest.raises(mod.StreamFailure) as exc:
            mod.read_stream([f"data: {json.dumps(event)}\n".encode(), b"\n"])
        assert exc.value.code == error.get("code") and json.loads(exc.value.body) == {"error": error}
        return exc.value

    script([failed, failed])
    status, summary = agent.submit("hello")
    assert status == "error" and error["type"] in summary and "Try later" in summary
    assert ("reported an error" if reported else "rejected the request") in summary
    label = f"{str(outer).strip()}, " if reported else ""
    assert f"({label}{error['type']})" in summary and "private" not in summary
    assert waits == ([] if error.get("code") == "invalid_request_error" else [.2]) and len(sends) == 1 + len(waits)


def test_failed_event_does_not_format_a_container_as_a_status(runner):
    mod, agent, waits, _, sends, script = runner
    error = {"type": "invalid_request_error"}
    event = {"type": "response.failed", "code": [503], "response": {"error": error}}
    seen = []

    # An array can be shallow enough for JSON decoding but too deep for str() on the retry path.
    class OuterCode(list):
        def __repr__(self):
            raise AssertionError("formatted a non-scalar gateway code")

    def mark_code(kind, data):
        seen.append(kind)
        data["code"] = OuterCode(data["code"])

    def failed(agent):
        with pytest.raises(mod.StreamFailure) as exc:
            mod.read_stream([f"data: {json.dumps(event)}\n".encode(), b"\n"], mark_code)
        assert exc.value.code is None and "code" not in exc.value.details
        assert json.loads(exc.value.body) == {"error": error}
        return exc.value

    script([failed, {"output": []}])
    assert agent.call_model()["output"] == []
    assert seen == ["response.failed"] and len(sends) == 2 and waits == [.2]


@pytest.mark.parametrize("nested", [False, True])
def test_websocket_service_status_is_trimmed_only_for_display(runner, nested):
    mod, agent, waits, _, sends, script = runner
    agent.cfg["stream_max_retries"] = 0
    error = {"type": "invalid_request_error"}
    event = {"type": "response.failed", "response": {"error": error}}
    (error if nested else event)["code"] = " 503 "
    failure = mod._providers._ws_error(event, incremental=False, started=False)
    assert failure.code == " 503 " and json.loads(failure.body)["error"]["code"] == " 503 "
    script([failure])
    status, summary = agent.submit("hello")
    assert status == "error" and "reported an error (503, invalid_request_error)" in summary
    assert len(sends) == 1 and not waits


def test_unstreamed_outer_service_code_does_not_replace_retry_code(runner):
    mod, agent, waits, _, sends, script = runner
    reply = {"object": "response", "code": 503, "error": {"type": "invalid_request_error"}}

    def failed(agent):
        return mod._providers.check_json_reply(reply, lambda data: False)

    script([failed])
    status, summary = agent.submit("hello")
    assert status == "error" and "reported an error (503, invalid_request_error)" in summary
    assert len(sends) == 1 and not waits


def test_reported_error_keeps_diagnostics_after_exhausting_retries(runner):
    mod, agent, waits, events, sends, script = runner
    agent.cfg.update(stream_max_retries=1)
    error = {"code": "server_error", "type": "api_error", "message": "Temporarily unavailable"}

    def failed(agent):
        event = {"type": "response.failed", "sequence_number": 8,
                 "response": {"id": f"resp_{len(sends)}", "error": error, "output": ["fixture-private"]}}
        return mod._providers.read_stream([f"data: {json.dumps(event)}\n".encode(), b"\n"])

    script([failed, failed])
    status, summary = agent.submit("hello")
    assert status == "error" and len(sends) == 2 and waits == [.2]
    assert "reported an error" in summary and "could not be read" not in summary and "retrying" in summary
    assert "server_error" in summary and "api_error" in summary and "Temporarily unavailable" in summary
    assert "response.failed sequence 8" in summary and "response_id=resp_2" in summary
    assert "fixture-private" not in summary and "resp_1" not in summary


@pytest.mark.parametrize("status", [200, 400])
def test_invalid_prompt_stops_without_retry_or_transcript_repair(runner, status):
    mod, agent, waits, events, sends, script = runner
    reasoning = {"type": "reasoning", "id": "rs1", "summary": [], "encrypted_content": "enc"}
    agent.items.append(reasoning)
    agent.save_transcript()
    message = "Prompt flagged by usage policy. See https://example.invalid/guides/reasoning"
    error = {"type": "invalid_request_error", "code": "invalid_prompt", "message": message}

    def reject(agent):
        if status == 400:
            return mod._providers.HTTPStatusError(status, json.dumps({"error": error}))
        event = {"type": "response.failed", "response": {"error": error}}
        return mod._providers.read_stream([f"data: {json.dumps(event)}\n".encode(), b"\n"])

    script([reject, {"output": [say("retried")]}])
    result, summary = agent.submit("hello")
    assert reasoning in agent.items
    assert len(sends) == 1 and waits == []
    assert not [kind for kind, _ in events if kind in ("retry", "transport_fallback")]
    assert result == "error" and "rejected the prompt" in summary and message in summary


@pytest.mark.parametrize("code,status", [("insufficient_quota", 429), ("quota_exceeded", 503),
                                        ("invalid_request_error", 400), ("invalid_api_key", 401)])
def test_terminal_errors_do_not_retry_even_with_server_advice(runner, code, status):
    mod, agent, waits, events, sends, script = runner
    script([mod._providers.HTTPStatusError(status, json.dumps({"error": {"code": code}}), 10)])
    with pytest.raises(mod.ModelError):
        agent.call_model()
    assert len(sends) == 1 and waits == []


@pytest.mark.parametrize("code", ["invalid_prompt", "insufficient_quota"])
def test_terminal_stream_error_codes_are_not_retried(runner, code):
    mod, agent, waits, events, sends, script = runner
    error = {"type": "invalid_request_error", "code": code, "message": "Invalid prompt"}
    script([mod.StreamFailure(code, json.dumps({"type": "error", "error": error}))])
    with pytest.raises(mod.ModelError):
        agent.call_model()
    assert len(sends) == 1 and waits == []


@pytest.mark.parametrize("error", [ConnectionError("offline"), urllib.error.URLError(socket.gaierror("DNS"))])
def test_remote_network_waits_past_stream_limit_and_eventually_recovers(runner, error):
    mod, agent, waits, events, sends, script = runner
    agent.cfg.update(request_max_retries=0, stream_max_retries=1)
    script([error] * 6 + [{"output": []}])
    assert agent.call_model()["output"] == []
    assert waits == [5, 10, 20, 40, 60, 60]
    assert all(e["waiting_for_network"] and e["max_retries"] is None for k, e in events if k == "retry")


def test_unbounded_recovery_can_be_disabled_and_timeouts_are_bounded(runner):
    mod, agent, waits, events, sends, script = runner
    agent.cfg.update(request_max_retries=0, stream_max_retries=1, unbounded_connection_retries=False)
    script([ConnectionError("offline")] * 2)
    with pytest.raises(mod.ModelError):
        agent.call_model()
    agent.cfg["unbounded_connection_retries"] = True
    script([TimeoutError("silent server")] * 2)
    with pytest.raises(mod.ModelError):
        agent.call_model()
    assert waits == [.2, .2]


def test_cancel_interrupts_the_network_wait(runner):
    mod, agent, waits, events, sends, script = runner
    agent.cfg["request_max_retries"] = 0
    script([ConnectionError("offline")])
    agent._sleep = lambda seconds: (agent.cancel(), mod.Agent._sleep(agent, seconds))
    with pytest.raises(mod.Cancelled):
        agent.call_model()
    assert len(sends) == 1


def test_certificate_errors_are_terminal(runner):
    mod, agent, waits, events, sends, script = runner
    script([urllib.error.URLError(ssl.SSLCertVerificationError("untrusted certificate"))])
    with pytest.raises(mod.ModelError):
        agent.call_model()
    assert len(sends) == 1 and waits == []


def test_cancellation_takes_precedence_over_a_concurrent_stream_failure(runner):
    mod, agent, waits, events, sends, script = runner

    def cancelled(agent):
        agent.cancel()
        return mod.StreamFailure("insufficient_quota", '{"error":{"code":"insufficient_quota"}}')

    script([cancelled])
    with pytest.raises(mod.Cancelled):
        agent.call_model()
    assert len(sends) == 1 and waits == []


def test_local_io_errors_are_not_retried_as_network_failures(runner):
    mod, agent, waits, events, sends, script = runner
    script([PermissionError("cannot write the call trace")])
    with pytest.raises(PermissionError):
        agent.call_model()
    assert len(sends) == 1 and waits == []


def test_server_advice_is_not_clamped_and_has_a_bounded_retry_count(runner):
    mod, agent, waits, events, sends, script = runner
    agent.cfg.update(request_max_retries=0, stream_max_retries=2)
    script([mod._providers.HTTPStatusError(429, '{"error":{"message":"busy"}}', 600)] * 3)
    with pytest.raises(mod.ModelError):
        agent.call_model()
    assert waits == [600, 600] and len(sends) == 3


def test_explicit_wait_cap_overrides_network_recovery(runner):
    mod, agent, waits, events, sends, script = runner
    agent.cfg.update(request_max_retries=0, retry_budget_s=6)
    script([ConnectionError("offline")] * 2)
    with pytest.raises(mod.ModelError) as failed:
        agent.call_model()
    assert waits == [5] and failed.value.retried_s == 5


def test_websocket_exhaustion_switches_transport_once(runner):
    mod, agent, waits, events, sends, script = runner
    agent.cfg["stream_max_retries"] = 1

    def broken(agent):
        agent._last_transport = "http" if getattr(agent, "_ws_off", False) else "websocket"
        return mod.StreamInterrupted("dropped")
    script([broken] * 4)
    with pytest.raises(mod.ModelError):
        agent.call_model()
    assert agent._ws_off and len(sends) == 4
    assert len([e for k, e in events if k == "transport_fallback"]) == 1
    assert waits == [.2, .2]


@pytest.mark.parametrize("error", [ConnectionResetError("stream reset"), ssl.SSLEOFError("stream reset")])
def test_failure_after_http_headers_uses_stream_retries(runner, error):
    mod, agent, waits, events, sends, script = runner
    agent.cfg["stream_max_retries"] = 1

    def broken(agent):
        agent._response_started = True
        return error
    script([broken] * 2)
    with pytest.raises(mod.ModelError):
        agent.call_model()
    assert len(sends) == 2 and waits == [.2]
    assert [e["layer"] for k, e in events if k == "retry"] == ["stream"]


def test_retry_after_accepts_dates_and_rejects_nonfinite_values(runner, monkeypatch):
    mod, *_ = runner
    provider = mod._providers
    monkeypatch.setattr(provider.time, "time", lambda: 1000)
    assert provider._retry_after({"Retry-After": formatdate(1600, usegmt=True)}) == 600
    assert provider._retry_after({"retry-after": "0"}) == 0
    assert provider._retry_after({"Retry-After": formatdate(900, usegmt=True)}) == 0
    for value in ("nan", "inf", "invalid"):
        assert provider._retry_after({"Retry-After": value}) is None
    assert provider.StreamFailure("busy", '{"error":{"retry_after_ms":0}}').retry_after == 0
    assert provider.StreamFailure("busy", '{"error":{"retry_after_ms":650000}}').retry_after == 650


def test_backoff_jitter_and_retry_configuration_limits(runner, monkeypatch):
    mod, agent, *_ = runner
    monkeypatch.setattr(mod.random, "uniform", lambda a, b: 1.1)
    assert mod.retry_delay(1) == pytest.approx(.44)
    agent.cfg["stream_max_retries"] = 900
    assert agent._retry_limit("stream_max_retries") == 100
    agent.cfg["stream_max_retries"] = 0
    assert agent._retry_limit("stream_max_retries") == 0


def test_failed_reasoning_does_not_return_after_reloading_history(runner):
    mod, agent, waits, events, sends, script = runner

    def thinking(agent, text):
        agent._on_stream("response.reasoning_summary_text.delta", {"delta": text})
        agent._on_stream("response.reasoning_summary_part.done", {})

    def cut(agent):
        thinking(agent, "failed thought")
        return mod.StreamInterrupted("cut")

    def done(agent):
        thinking(agent, "accepted thought")
        return {"output": []}

    script([cut, done])
    agent.call_model()
    records = [json.loads(line) for line in (agent.log_dir / "journal.jsonl").read_text().splitlines()]
    assert [r["text"] for r in records if r["kind"] == "reasoning"] == ["accepted thought"]


def test_retry_settings_validate_and_apply_to_new_sessions_only(tmp_path):
    from freehand import session
    from test_server import Client

    client = Client(tmp_path / "project")
    values = {"request_max_retries": 0, "stream_max_retries": 2, "unbounded_connection_retries": False,
              "stream_idle_timeout_ms": 60000, "retry_budget_s": None}
    try:
        existing = session.create(client.hub.cwd, interactive=True)
        before = (existing / "config.json").read_bytes()
        assert client.request("/api/workbench/advanced", {"values": values})[0] == 200
        new = session.create(client.hub.cwd, interactive=True)
        config = json.loads((new / "config.json").read_text())
        assert {k: config[k] for k in values} == values
        assert (existing / "config.json").read_bytes() == before
        for key, value in [("request_max_retries", -1), ("stream_max_retries", 101),
                           ("request_max_retries", True), ("stream_idle_timeout_ms", 0),
                           ("unbounded_connection_retries", "false")]:
            assert client.request("/api/workbench/advanced", {"values": {key: value}})[0] == 400
        assert {k: session.read_settings().get(k) for k in values} == values
    finally:
        client.close()


@pytest.mark.parametrize("message", [
    "input_image image_url normalization error: must be a base64 data URL",
    "The image data you provided does not represent a valid image.",
    "invalid_image_url",
])
def test_image_validation_in_a_successful_stream_is_not_blindly_retried(runner, message):
    mod, agent, waits, events, sends, script = runner
    script([mod.StreamFailure("unknown_error", json.dumps({"error": {"message": message}}))])
    with pytest.raises(mod.ModelError) as failed:
        agent.call_model()
    assert failed.value.status == 200 and len(sends) == 1 and waits == []
    assert not [data for kind, data in events if kind == "retry"]


@pytest.mark.parametrize("message", ["image service temporarily unavailable", "Could not process image"])
def test_a_transient_image_service_failure_keeps_the_normal_stream_retry_budget(runner, message):
    mod, agent, waits, events, sends, script = runner
    script([mod.StreamFailure("unknown_error", json.dumps({"error": {"message": message}})),
            {"output": []}])
    assert agent.call_model()["output"] == []
    assert len(sends) == 2 and waits == [.2]
    assert len([data for kind, data in events if kind == "retry"]) == 1
