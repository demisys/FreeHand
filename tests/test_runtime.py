"""Offline tests for the runtime: a fake Responses API scripts the model; bash, files and the loop are real.

The loop, the editable context, the runner and the tools:
API key header, /v1 base URL, the templated transcript path and per-model pricing, and the model-facing harness
(two tools, images through the transcript, tool errors returned, tool calls without a result repaired).
"""
from __future__ import annotations

import base64
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import freehand
from fakes import (FakeResponses, call, developer_texts, expected_prompt, load_runtime, make_session, meta, run_runner,
                   say, send_sse, transcript)


def serve(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def reply(handler, status, payload):
    data = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


# ---- basics --------------------------------------------------------------------------------------------------------- #
def test_versions_match(tmp_path):
    assert load_runtime(tmp_path / "s").VERSION == freehand.__version__


def test_truncate_middle_keeps_head_and_tail(tmp_path):
    mod = load_runtime(tmp_path / "s")
    s = mod.truncate_middle("a" * 100 + "b" * 100, 50, "/x/out.txt")
    assert s.startswith("a" * 25) and s.endswith("b" * 25) and "150 chars truncated; full output: /x/out.txt" in s
    assert mod.truncate_middle("short", 50, None) == "short"


def test_loop_runs_bash_then_finishes_and_carries_reasoning(tmp_path):
    srv = FakeResponses([
        [say("Let me create the file."), call("bash", 1, command="echo hello > hello.txt && cat hello.txt && ls")],
        [say("hello.txt written")],
    ])
    try:
        h = make_session(tmp_path, srv.url + "/v1")
        rc = load_runtime(h).Agent(h).run()
    finally:
        srv.close()
    assert rc == 0
    assert (tmp_path / "work" / "hello.txt").read_text() == "hello\n"
    assert srv.paths == ["/v1/responses", "/v1/responses"]
    items = transcript(h)
    kinds = [(i.get("type"), i.get("role")) for i in items]
    assert kinds[0] == ("message", "user")
    assert ("reasoning", None) in kinds and ("function_call", None) in kinds and ("function_call_output", None) in kinds
    out = next(i for i in items if i.get("type") == "function_call_output")
    assert "hello" in out["output"] and "[exit 0" in out["output"]
    req2 = srv.requests[1]
    status, = developer_texts(req2["input"])
    assert status.startswith("[harness] turn 1 | context 1,000 tokens") and "$0.0" in status
    assert any(i.get("type") == "reasoning" and i.get("encrypted_content") == "enc0" for i in req2["input"])
    assert not [i for i in req2["input"] if "id" in i]                       # output items go back without their IDs
    assert [i for i in transcript(h) if i.get("type") == "reasoning" and i.get("id")]   # the transcript keeps them
    assert req2["instructions"] == expected_prompt(h)
    assert req2["reasoning"] == {"effort": "high"} and req2["store"] is False
    m = meta(h)
    assert m["status"] == "done" and m["turn"] == 2 and m["model_calls"] == 2 and m["bash_calls"] == 1
    assert m["finish_summary"] == "hello.txt written" and (h / "log" / "result.md").exists()
    assert m["version"] == freehand.__version__ and m["cost_known"] is True
    assert m["cost_usd"] == pytest.approx(2 * ((100 * 1e-5 + 900 * 1e-6) + 50 * 5e-5) + 1e-5, rel=0.05)


@pytest.mark.parametrize("model,settings,expected", [
    ("gpt-6.3-astra", {}, False),
    ("gpt-6.3-astra", {"status_line": True}, True),
    ("gpt-6.3-astra", {"status_line": False}, False),
    ("gpt-6.2-astra", {}, True),
    ("gateway/gpt-6.3-astra", {}, True),
])
def test_astra_status_default_and_session_overrides(tmp_path, model, settings, expected):
    srv = FakeResponses([[call("bash", 1, command="echo hello")], [say("done")]])
    try:
        h = make_session(tmp_path, srv.url, model=model, **settings)
        agent = load_runtime(h).Agent(h)
        agent.start()
        agent.meta["pending_status_line"] = "[harness] turn 0 | old reading"
        assert bool(developer_texts(agent.provider.body(agent, False)["input"])) is expected
        assert agent.submit("check") == ("replied", "done")
    finally:
        srv.close()
    first, second = srv.requests
    assert bool(developer_texts(second["input"])) is expected
    assert first["instructions"] == second["instructions"]
    assert ("After each turn the framework appends" in first["instructions"]) is expected
    assert "When the task is done, reply without calling a tool" in first["instructions"]
    assert "After each turn the framework appends" in (h / "prompt.md").read_text()
    assert "turn 1 | context 1,000 tokens" in (h / "log" / "harness.log").read_text()


def test_astra_preserves_custom_status_instructions(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1", model="gpt-6.3-astra")
    custom = "After each turn the framework appends a custom report. Keep it."
    (h / "prompt.md").write_text(custom)
    agent = load_runtime(h).Agent(h)
    agent.start()
    assert agent.prompt == custom


@pytest.mark.parametrize("enabled", [True, False])
def test_responses_status_is_only_in_continuation_requests(tmp_path, enabled):
    srv = FakeResponses([[call("bash", 1, command="echo first")], [call("bash", 2, command="echo second")],
                         [say("done")], [call("bash", 3, command="echo third")], [say("next answer")]])
    try:
        h = make_session(tmp_path, srv.url, status_line=enabled)
        mod = load_runtime(h)
        a = mod.Agent(h)
        a.start()
        legacy = a.provider.note("[harness] turn 9 | context 1,000 tokens | from an older session")
        a.items.append(legacy)
        assert a.submit("do both") == ("replied", "done")
        resumed = mod.Agent(h)
        assert resumed.start()
        assert resumed.submit("new question") == ("replied", "next answer")
    finally:
        srv.close()
    inputs = [r["input"] for r in srv.requests]
    prefix = [legacy]
    # Turns 1, 2 and 4 called a tool. Turn 3 handed back to the person before the restart.
    for turn, items in enumerate(inputs):
        assert items[:len(prefix)] == prefix
        notes = developer_texts(items[1:])
        if enabled and turn in (1, 2, 4):
            assert len(notes) == 1 and notes[0].startswith(f"[harness] turn {turn} |")
            assert developer_texts(items[-1:]) == notes
            prefix = items[:-1]
        else:
            assert not notes
            prefix = items
    assert [i["encrypted_content"] for i in inputs[2] if i["type"] == "reasoning"] == ["enc0", "enc1"]
    assert [i["call_id"] for i in inputs[2] if i["type"] == "function_call_output"] == ["call_bash_1", "call_bash_2"]
    assert [i["content"][0]["text"] for i in prefix if i.get("role") == "user"] == ["do both", "new question"]
    assert developer_texts(transcript(h)) == developer_texts([legacy])
    assert meta(h)["transcript_edits"] == 0


@pytest.mark.parametrize("stop", ["before_replace", "after_tool", "after_answer"])
def test_resumed_status_matches_the_last_published_transcript(tmp_path, monkeypatch, stop):
    second = say("finished") if stop == "after_answer" else call("bash", 2, command="echo second")
    srv = FakeResponses([[call("bash", 1, command="echo first")], [second], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        mod = load_runtime(h)
        agent = mod.Agent(h)
        replace = mod.os.replace

        def interrupt_write(src, dst):
            if dst == h / "transcript.json" and agent.meta["turn"] == 2:
                if stop != "before_replace":
                    replace(src, dst)
                # Simulate process death without giving the loop a chance to tidy up or save metadata.
                raise SystemExit("abrupt stop")
            replace(src, dst)

        with monkeypatch.context() as patch:
            patch.setattr(mod.os, "replace", interrupt_write)
            with pytest.raises(SystemExit, match="abrupt stop"):
                agent.run()
        resumed = mod.Agent(h)
        if stop == "after_answer":
            assert resumed.start()
            assert resumed.submit("new question") == ("replied", "ok")
        else:
            assert resumed.run() == 0
    finally:
        srv.close()
    sent = srv.requests[2]["input"]
    results = [i["call_id"] for i in sent if i["type"] == "function_call_output"]
    assert results == (["call_bash_1", "call_bash_2"] if stop == "after_tool" else ["call_bash_1"])
    if stop == "after_answer":
        assert any(i.get("role") == "assistant" and i["content"][0]["text"] == "finished" for i in sent)
        assert not developer_texts(sent)
    else:
        status, = developer_texts(sent)
        assert status.startswith(f"[harness] turn {len(results)} |")
    assert not developer_texts(transcript(h))
    state = meta(h)
    assert state["turn"] == state["model_calls"] == (2 if stop == "before_replace" else 3)


def test_max_turns_limits_each_headless_run_after_resume(tmp_path):
    srv = FakeResponses([[call("bash", k, command="true")] for k in range(1, 5)] + [[say("done")]])
    try:
        h = make_session(tmp_path, srv.url, max_turns=2)
        mod = load_runtime(h)
        for total in (2, 4):
            assert mod.Agent(h).run() == 0
            m = meta(h)
            assert m["status"] == "stopped_max_turns"
            assert m["finish_summary"] == "max_turns=2 reached"
            assert m["turn"] == m["model_calls"] == m["bash_calls"] == total
            assert len(srv.requests) == total
        assert mod.Agent(h).run() == 0
    finally:
        srv.close()
    m = meta(h)
    assert m["status"] == "done" and m["finish_summary"] == "done"
    assert m["turn"] == m["model_calls"] == len(srv.requests) == 5
    for turn, request in enumerate(srv.requests[1:], 1):
        status, = developer_texts(request["input"])
        assert status.startswith(f"[harness] turn {turn} |")
    assert not developer_texts(transcript(h))
    assert (h / "log" / "outputs" / "t004_c1.txt").exists()


def test_resume_after_restart_keeps_delivered_input_without_another_user_message(tmp_path, monkeypatch):
    srv = FakeResponses([[say("Recovered.")]])
    try:
        h = make_session(tmp_path, srv.url)
        runtime = load_runtime(h)
        agent = runtime.Agent(h)
        agent.start()
        agent.queue_message("include the report")

        def offline():
            raise runtime.ModelError(502, "Offline")

        monkeypatch.setattr(agent, "call_model", offline)
        assert agent.submit("check this")[0] == "error"
        retry = runtime.Resume(agent.meta["turn"])
        reopened = runtime.Agent(h)
        reopened.start()
        assert reopened.submit(retry) == ("replied", "Recovered.")
        with pytest.raises(ValueError, match="no longer current"):
            reopened.submit(retry)
        assert len(srv.requests) == 1
        users = [i["content"][0]["text"] for i in srv.requests[0]["input"] if i.get("role") == "user"]
        assert users == ["check this", "include the report"]
    finally:
        srv.close()


def test_max_turns_resets_for_each_submission_without_restarting(tmp_path):
    srv = FakeResponses([[call("bash", k, command="true")] for k in range(1, 5)] + [[say("done")]])
    try:
        h = make_session(tmp_path, srv.url, max_turns=2)
        agent = load_runtime(h).Agent(h)
        agent.start()
        for total in (2, 4):
            assert agent.submit("keep going") == ("stopped_max_turns", "max_turns=2 reached")
            assert meta(h)["turn"] == meta(h)["model_calls"] == len(srv.requests) == total
        assert agent.submit("finish") == ("replied", "done")
    finally:
        srv.close()
    assert meta(h)["turn"] == meta(h)["model_calls"] == len(srv.requests) == 5
    assert meta(h)["status"] == "idle"


# ---- Freehand changes ----------------------------------------------------------------------------------------------- #
def test_prompt_names_the_real_transcript_path(tmp_path):
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    sent = srv.requests[0]["instructions"]
    assert "{transcript_path}" not in sent and "{image_part}" not in sent
    assert f"Your editable context is stored in {h / 'transcript.json'}." in sent
    assert '`{"items": [...]}` in conversation order' in sent
    assert "{transcript_schema}" not in sent
    assert "function_call_output (output). Calls and results share call_id." in sent
    assert "Write code for readability and maintainability." in sent
    assert "Make side effects clear at the call site." in sent
    assert "readers who haven't seen the plan" in sent
    assert "review your changes as a whole" in sent
    assert "misleading or outdated names" in sent
    assert "remnants of earlier approaches." in sent
    assert "verify the result" not in sent
    assert "Manage your context as a working document." in sent
    assert "Keep tool calls and results paired." in sent
    unwrapped = " ".join(sent.split())
    assert "consider all remaining work, not just your next few actions" in unwrapped
    assert "Preserve source code, tests and diffs verbatim, including file paths and line numbers" in unwrapped
    assert "while you still expect to edit, compare or review them" in unwrapped
    assert "Leave useful tool results intact or extract the relevant sections verbatim" in unwrapped
    assert "summarize the changes, decisions and verification results" in unwrapped
    assert "discard the source material you no longer need" in unwrapped
    assert "Avoid discarding information only to retrieve it again." in unwrapped
    assert "[tool 35.1]" in sent and 'context.output("35.1")' in sent
    assert "Start each trim with `context.beginTrim()`" in sent
    assert "one bash call" in sent and "Python tool" not in sent and "```python" not in sent
    assert """```bash
python3 "$FREEHAND_CONTEXT" <<'PY'
context.beginTrim()
context.remove("12.1", "12.2")""" in sent
    assert 'context.replace(["13.1", "14.1"]' in sent
    assert 'source = context.output("15.1").splitlines(keepends=True)' in sent
    assert r'context.replace("15.1", "parser.py:41-60\n" + "".join(source[40:60]))' in sent
    assert "context.save()\nPY\n```" in sent
    assert "`context.inventory()` lists `(ref, output_chars)`" in unwrapped
    assert "`context.inventory(preview=40)`" in sent
    assert "context.cancel()" in sent
    assert "automatically discards all reasoning blocks from the earliest point you change onward" in unwrapped
    assert "Before saving, preserve important conclusions, decisions, findings and outstanding work" in unwrapped
    assert "Do not duplicate information that is already available." in sent
    assert "Unchanged prefixes of the conversation can be cached." in sent
    assert "Prefer trimming obsolete material while it is recent." in sent
    assert "cache hits are not guaranteed" in unwrapped
    assert "one substantial trim over repeated small edits" in unwrapped
    assert "If tracking a plan in context" not in sent
    assert 'context.view("before.png", "after.png")' in sent
    assert "an input_image part on the next turn" in unwrapped and "context.images()" in sent
    assert 'context.remove("35.1.2")' in sent and 'keep_images=["35.1.2"]' in sent
    assert "Tool: bash." in sent and not re.search(r"\bfinish\b", sent)
    assert "When the task is done, reply without calling a tool" in sent
    assert sent.rstrip().endswith("say what was produced and where.")
    assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash"]
    assert "setsid" not in json.dumps(srv.requests[0]["tools"])     # not on macOS; nohup is everywhere


@pytest.mark.parametrize("provider", ["anthropic", "openai-chat", "copilot", "openai-responses"])
def test_no_reasoning_edit_advice_without_responses_reasoning(tmp_path, provider):
    h = make_session(tmp_path, "http://127.0.0.1:1", provider=provider,
                     keep_reasoning_items=provider != "openai-responses")
    agent = load_runtime(h).Agent(h)
    agent.start()
    assert "reasoning blocks" not in agent.prompt
    assert "stops recording.\n\nUnchanged prefixes" in agent.prompt


def test_gateway_model_names_get_the_builtin_price(tmp_path):
    mod = load_runtime(tmp_path / "s")
    assert mod.base_model("gw-gpt-6-astra") == "gpt-6-astra"
    assert mod.base_model("my-gateway-claude-opus-5-5") == "claude-opus-5-5"
    assert mod.base_model("gpt-6.1-sol") == "gpt-6.1-sol" and mod.base_model("mystery") == "mystery"
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, model="gw-gpt-6-astra", pricing_per_token=None)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert meta(h)["cost_known"] is True and meta(h)["cost_usd"] > 0


def test_accounts_pin_the_gateway_deployment_but_keep_the_configured_name(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="echo hi")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, model="gw-gpt-6-astra", pricing_per_token=None,
                         accounts={"gw-": "team-a"})
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert [r["model"] for r in srv.requests] == ["gw/gpt-6-astra@team-a"] * 2
    assert meta(h)["cost_known"] is True and meta(h)["cost_usd"] > 0      # priced as gpt-6-astra
    from freehand.runtime import providers
    assert providers.deployment("gpt-6.1-sol", {"gw-": "team-a"}) == "gpt-6.1-sol"
    assert providers.deployment("gw-gpt-6-astra", None) == "gw-gpt-6-astra"


def test_api_key_is_sent_only_from_the_configured_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_TEST_KEY", "test-key-123")
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, api_key_env="FREEHAND_TEST_KEY")
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert srv.headers[0].get("Authorization") == "Bearer test-key-123"
    assert "test-key-123" not in (h / "config.json").read_text()
    assert "test-key-123" not in (h / "transcript.json").read_text()

    srv = FakeResponses([[say("ok")]])
    try:
        h2 = make_session(tmp_path / "second", srv.url)          # api_key_env: None
        assert load_runtime(h2).Agent(h2).run() == 0
    finally:
        srv.close()
    assert "Authorization" not in srv.headers[0]


def test_unknown_model_shows_no_cost_and_known_model_uses_builtin_price(tmp_path):
    script = [[call("bash", 1, command="true")], [say("ok")]]
    srv = FakeResponses(script)
    try:
        h = make_session(tmp_path, srv.url, pricing_per_token=None)       # model "fake": no built-in price
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    status, = developer_texts(srv.requests[1]["input"])
    assert "$" not in status and meta(h)["cost_known"] is False and meta(h)["cost_usd"] == 0

    srv = FakeResponses(script)
    try:
        h2 = make_session(tmp_path / "second", srv.url, pricing_per_token=None, model="gpt-6-astra")
        assert load_runtime(h2).Agent(h2).run() == 0
    finally:
        srv.close()
    assert meta(h2)["cost_known"] is True and meta(h2)["cost_usd"] > 0


# ---- editable context ------------------------------------------------------------------------------------------------ #
def test_context_suffix_edit_preserves_prefix_without_reloading_framework(tmp_path):
    def compact_and_try_self_edit(body):
        # Keep the complete first stage; replace only the second stage with a summary.
        keep = len(srv.requests[1]["input"]) - 1  # the trailing status is not in transcript.json
        command = "\n".join([
            "python3 - <<'PY'",
            "import json, os",
            "from pathlib import Path",
            "h = Path(os.environ['FREEHAND_SESSION'])",
            "p = h / 'transcript.json'",
            "t = json.loads(p.read_text())",
            "summary = {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Stage two complete; hello.txt verified.'}]}",
            f"t['items'] = t['items'][:{keep}] + [summary]",
            "p.write_text(json.dumps(t))",
            "(h / 'prompt.md').write_text('REPLACEMENT PROMPT')",
            "p = h / 'config.json'",
            "c = json.loads(p.read_text())",
            "c.update(model='replacement-model', reasoning_effort='low', max_turns=1, api_base='http://127.0.0.1:1')",
            "p.write_text(json.dumps(c))",
            "with (h / 'src' / 'agent.py').open('a') as f: f.write('\\ndef broken(:\\n')",
            "PY",
        ])
        return [call("bash", 3, command=command)]

    srv = FakeResponses([
        [call("bash", 1, command="echo hello > hello.txt && cat hello.txt")],
        [call("bash", 2, command="echo dispensable-stage-two-detail && test -s hello.txt")],
        compact_and_try_self_edit,
        [say("hello.txt verified")],
    ])
    try:
        h = make_session(tmp_path, srv.url)
        approved_prompt = expected_prompt(h)
        result = run_runner(h)
    finally:
        srv.close()

    assert result.returncode == 0, result.stderr
    assert len(srv.requests) == 4
    prefix = srv.requests[1]["input"][:-1]
    sent = srv.requests[3]["input"]
    assert sent[:len(prefix)] == prefix
    assert sent[len(prefix)]["content"][0]["text"] == "Stage two complete; hello.txt verified."
    assert not any(i.get("call_id") == "call_bash_2" for i in sent)
    assert any(i.get("type") == "function_call_output" and i.get("call_id") == "call_bash_3" for i in sent)
    assert {i["call_id"] for i in sent if i.get("type") == "function_call"} == {
        i["call_id"] for i in sent if i.get("type") == "function_call_output"
    }
    for request in srv.requests:
        assert request["instructions"] == approved_prompt
        assert request["model"] == "fake"
        assert request["reasoning"] == {"effort": "high"}
    m = meta(h)
    assert m["status"] == "done"
    assert m["transcript_edits"] == 1 and m["model_calls"] == 4
    assert m["cached_tokens"] == 3600 and m["cost_usd"] > 0
    assert m["restarts"] == m["crashes"] == m["prompt_reloads"] == m["config_reloads"] == 0
    assert (tmp_path / "work" / "hello.txt").read_text() == "hello\n"
    assert (h / "log" / "outputs" / "t002_c1.txt").read_text().count("dispensable-stage-two-detail") >= 1
    assert "def broken(:" in (h / "src" / "agent.py").read_text()


def test_invalid_transcript_json_keeps_the_previous_context(tmp_path):
    srv = FakeResponses([
        [call("bash", 1, command="echo 'not json' > \"$FREEHAND_SESSION/transcript.json\"")],
        [say("ok")],
    ])
    try:
        h = make_session(tmp_path, srv.url)
        result = run_runner(h)
    finally:
        srv.close()
    assert result.returncode == 0, result.stderr
    sent = srv.requests[1]["input"]
    assert sent[0] == srv.requests[0]["input"][0]
    assert any("could not be loaded" in t for t in developer_texts(sent))
    assert meta(h)["status"] == "done"


@pytest.mark.parametrize("resume", [False, True], ids=["same-run", "resumed-edit"])
def test_rejected_edit_keeps_the_new_message_and_attachment(tmp_path, resume):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            items = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
            requests.append(items)
            if resume and len(requests) == 2:
                reply(self, 401, {"error": {"message": "Authentication failed"}})
            elif any(i.get("call_id") == "orphan" for i in items):
                error = {"code": "validation_error",
                         "message": "No tool call found for function call output with call_id orphan."}
                reply(self, 400, {"error": error})
            else:
                reply(self, 200, {"status": "completed", "output": [say("ok")],
                                  "usage": {"input_tokens": 10, "output_tokens": 1}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, stream=False)
        mod = load_runtime(h)
        agent = mod.Agent(h)
        agent.start()
        assert agent.submit("first") == ("replied", "ok")
        orphan = {"type": "function_call_output", "call_id": "orphan", "output": "invalid edit"}
        (h / "transcript.json").write_text(json.dumps({"items": [*transcript(h), orphan]}))
        from test_anthropic_images import PNG
        image = mod.image_part(PNG)
        snapshot = {**image, "image_url": "freehand-image:" + mod.sha(PNG)}
        if resume:
            agent.queue_message("queued", [image])
            assert agent.submit("next", [image])[0] == "error"
            assert requests[-1][-1]["content"] == [{"type": "input_text", "text": "queued"}, image]
            meta = (h / ".state" / "meta.json").read_text()
            assert "data:image/" not in meta
            tail = json.loads(meta)["transcript_edit_tail"]
            assert [item["content"][-1] for item in tail if item.get("role") == "user"] == [snapshot, snapshot]
            agent = mod.Agent(h)
            agent.start()
            agent.add_user_context("context before restart")
            agent = mod.Agent(h)
            agent.start()
            assert agent.submit("again") == ("replied", "ok")
        else:
            assert agent.submit("next", [image]) == ("replied", "ok")
    finally:
        server.shutdown()
        server.server_close()

    assert len(requests) == (4 if resume else 3) and orphan in requests[-2]
    expected = [[{"type": "input_text", "text": "first"}], [{"type": "input_text", "text": "next"}, image]]
    if resume:
        expected.append([{"type": "input_text", "text": "queued"}, image])
        expected.extend([[{"type": "input_text", "text": text}] for text in ("context before restart", "again")])
    for items in requests[-2:]:
        assert [i["content"] for i in items if i.get("role") == "user"] == expected
    stored = [[snapshot if part == image else part for part in content] for content in expected]
    assert [i["content"] for i in transcript(h) if i.get("role") == "user"] == stored
    assert orphan not in requests[-1] and orphan not in transcript(h)


def test_rejected_edit_does_not_bring_back_a_rewound_message(tmp_path):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            items = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
            requests.append(items)
            if len(requests) == 2:
                reply(self, 401, {"error": {"message": "Authentication failed"}})
            elif any(i.get("call_id") == "orphan" for i in items):
                reply(self, 400, {"error": {"message": "No tool call found for function call output"}})
            else:
                reply(self, 200, {"status": "completed", "output": [say("ok")],
                                  "usage": {"input_tokens": 10, "output_tokens": 1}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, stream=False)
        agent = load_runtime(h).Agent(h)
        agent.start()
        assert agent.submit("first") == ("replied", "ok")
        orphan = {"type": "function_call_output", "call_id": "orphan", "output": "invalid edit"}
        (h / "transcript.json").write_text(json.dumps({"items": [*transcript(h), orphan]}))
        agent.add_user_context("kept")
        before = len(agent.items)
        assert agent.submit("rewound")[0] == "error"
        agent.cut_items(before)
        agent.save_transcript()
        agent.save_meta()
        assert agent.submit("again") == ("replied", "ok")
    finally:
        server.shutdown()
        server.server_close()

    texts = [i["content"][0]["text"] for i in requests[-1] if i.get("role") == "user"]
    assert texts == ["first", "kept", "again"]


@pytest.mark.parametrize("rejection", ["http-400", "response.failed", "error"])
@pytest.mark.parametrize("resume", [False, True], ids=["same-run", "resumed-edit"])
def test_api_rejected_transcript_edit_restores_last_accepted_context(tmp_path, rejection, resume):
    requests = []
    edit = "\n".join([
        "python3 - <<'PY'",
        "import json, os",
        "from pathlib import Path",
        "p = Path(os.environ['FREEHAND_SESSION']) / 'transcript.json'",
        "t = json.loads(p.read_text())",
        "t['items'] = t['items'][:1] + [{'type': 'function_call_output', 'call_id': 'orphan', 'output': 'invalid edit'}]",
        "p.write_text(json.dumps(t))",
        "PY",
    ])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if any(i.get("call_id") == "orphan" for i in request["input"]):
                error = {"code": "validation_error",
                         "message": "No tool call found for function call output with call_id orphan."}
                if rejection == "http-400":
                    reply(self, 400, {"error": error})
                elif rejection == "response.failed":
                    send_sse(self, [{"type": rejection, "response": {"status": "failed", "error": error}}])
                else:
                    send_sse(self, [{"type": rejection, **error}])
            else:
                output = ([call("bash", 1, command=edit)] if len(requests) == 1 else
                          [say("recovered")])
                reply(self, 200, {"id": f"resp{len(requests)}", "status": "completed", "output": output,
                                  "usage": {"input_tokens": 10, "output_tokens": 1}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, max_turns=1 if resume else 4)
        if resume:
            assert run_runner(h).returncode == 0
            assert meta(h)["transcript_edit_pending"] is True
            good = json.loads((h / ".state" / "transcript.last_good.json").read_text())["items"]
            assert good == requests[0]["input"]
            config = json.loads((h / "config.json").read_text())
            config["max_turns"] = 4
            (h / "config.json").write_text(json.dumps(config))
        result = run_runner(h)
    finally:
        server.shutdown()
        server.server_close()
    assert result.returncode == 0, result.stderr
    assert len(requests) == 3
    assert requests[2]["input"][0] == requests[0]["input"][0]
    completed = [i for i in requests[1]["input"] if i.get("call_id") == "call_bash_1"]
    assert [i["type"] for i in completed] == ["function_call", "function_call_output"]
    assert [i for i in requests[2]["input"] if i.get("call_id") == "call_bash_1"] == completed
    saved = [i for i in transcript(h) if i.get("call_id") == "call_bash_1"]
    assert saved == [{**completed[0], "id": "fc_bash_1"}, completed[1]]
    assert not any(i.get("call_id") == "orphan" for i in transcript(h))
    assert any("last accepted transcript was restored" in t for t in developer_texts(requests[2]["input"]))
    assert meta(h)["status"] == "done" and meta(h)["model_calls"] == 2
    assert meta(h)["bash_calls"] == 1 and meta(h)["transcript_edit_pending"] is False
    journal = [json.loads(line) for line in (h / "log" / "journal.jsonl").read_text().splitlines()]
    assert len([item for item in journal if item["kind"] == "transcript_revert"]) == 1
    assert "; retrying in " not in (h / "log" / "harness.log").read_text()


# ---- runner and failure handling ------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("exit_code", [1, 75])
def test_runner_propagates_failure_without_restart(tmp_path, exit_code):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    (h / "src" / "agent.py").write_text(
        "from pathlib import Path\n"
        "with Path('invocations').open('a') as f: f.write('started\\n')\n"
        f"raise SystemExit({exit_code})\n"
    )
    result = run_runner(h, timeout=10)
    assert result.returncode == exit_code
    assert (h / "invocations").read_text() == "started\n"


def test_unhandled_runtime_error_is_recorded_as_stopped(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    config = json.loads((h / "config.json").read_text())
    config["max_turns"] = {"invalid": "type"}
    (h / "config.json").write_text(json.dumps(config))
    result = run_runner(h, timeout=10)
    assert result.returncode == 1
    assert meta(h)["status"] == "error" and meta(h)["crashes"] == 1
    assert "TypeError" in (h / ".state" / "last_error.txt").read_text()


# ---- tools ----------------------------------------------------------------------------------------------------------- #
IMAGE_INTO_TRANSCRIPT = "\n".join([
    "python3 - <<'PY'",
    "import base64, json, os",
    "from pathlib import Path",
    "p = Path(os.environ['FREEHAND_SESSION']) / 'transcript.json'",
    "t = json.loads(p.read_text())",
    "data = base64.b64encode(Path('img.png').read_bytes()).decode()",
    "t['items'].append({'type': 'message', 'role': 'user', 'content': [",
    "    {'type': 'input_image', 'image_url': 'data:image/png;base64,' + data}]})",
    "p.write_text(json.dumps(t))",
    "PY",
])


def test_bash_timeout_kills_process_group(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 30; echo late", timeout_s=1)], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    outs = [i["output"] for i in transcript(h) if i.get("type") == "function_call_output"]
    assert "[killed after 1s timeout]" in outs[0]


def test_the_model_views_an_image_by_adding_it_to_the_transcript(tmp_path):
    """Reappending the same screenshot keeps the reasoning prefix from each tool round."""
    srv = FakeResponses([[call("bash", 1, command=IMAGE_INTO_TRANSCRIPT)],
                         [call("bash", 2, command=IMAGE_INTO_TRANSCRIPT)],
                         [say("seen")]])
    try:
        h = make_session(tmp_path, srv.url)
        (tmp_path / "work" / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    first, *later = [request["input"] for request in srv.requests]
    assert len(later) == 2
    inputs = [first, *(sent[:-1] for sent in later)]        # the status line at the end is not kept
    images = []
    for i, (previous, sent) in enumerate(zip(inputs, inputs[1:])):
        assert sent[:len(previous)] == previous
        reasoning, tool_call, tool_result, image = sent[len(previous):len(previous) + 4]
        assert reasoning["type"] == "reasoning" and reasoning["encrypted_content"] == f"enc{i}"
        assert tool_call["type"] == "function_call" and tool_call["call_id"] == f"call_bash_{i + 1}"
        assert tool_result["type"] == "function_call_output" and tool_result["call_id"] == tool_call["call_id"]
        assert image["role"] == "user" and image["content"][0]["type"] == "input_image"
        images.append(image["content"][0]["image_url"])
    assert images[0] == images[1] and images[0].startswith("data:image/png;base64,")
    assert meta(h)["transcript_edits"] == 2 and meta(h)["status"] == "done"
    edits = [json.loads(ln) for ln in (h / "log" / "journal.jsonl").read_text().splitlines() if '"transcript_edit"' in ln]
    assert [e["viewed"] for e in edits] == [[{"kb": 0, "w": 0, "h": 0}], None]
    status, = developer_texts(srv.requests[2]["input"][-1:])
    assert status.startswith("[harness] turn 2 |") and "after trim:" not in status


def test_the_first_request_after_a_trim_reports_even_net_growth_once(tmp_path):
    trim = "\n".join([
        "python3 - <<'PY'",
        "import json, os",
        "from pathlib import Path",
        "p = Path(os.environ['FREEHAND_SESSION']) / 'transcript.json'",
        "t = json.loads(p.read_text())",
        "for i in t['items']:",
        "    if i.get('type') == 'function_call_output': i['output'] = '[trimmed]'",
        "p.write_text(json.dumps(t))",
        "PY",
    ])
    srv = FakeResponses([[call("bash", 1, command="python3 -c \"print('x' * 4000)\"")], [call("bash", 2, command=trim)],
                         [call("bash", 3, command="true")], [call("bash", 4, command="true")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert meta(h)["transcript_edits"] == 1
    # The fake's input grows by one token per call even though the edit cut a long tool result.
    reports = [t for r in srv.requests for t in developer_texts(r["input"]) if "after trim:" in t]
    assert len(reports) == 1 and reports[0].startswith("[harness] turn 3 ")
    assert reports[0].endswith("min elapsed | after trim: context +1 net; 102 uncached this call")
    assert reports[0] in developer_texts(srv.requests[3]["input"])


def test_trim_report_measures_two_requests_even_with_multiple_edits(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    agent = load_runtime(h).Agent(h)
    agent.start()
    agent.items = [{"role": "user", "content": "x" * 4000}]
    agent.save_transcript()
    agent.account({"usage": {"input_tokens": 99_225}})

    def edit(size):
        items = [{"role": "user", "content": "x" * size}]
        (h / "transcript.json").write_text(json.dumps({"items": items}))
        agent.load_transcript_if_edited()
        agent.save_transcript()

    edit(500)
    edit(1000)       # put some of the cut back; the size estimate is still far from the measured context
    agent.account({"usage": {"input_tokens": 54_497, "input_tokens_details": {"cached_tokens": 0}}})
    assert agent.status_line().endswith(" | after trim: context −44,728 net; 54,497 uncached this call")
    edit(100)
    edit(2000)       # more than the original: not a trim even if the next input count drops
    agent.account({"usage": {"input_tokens": 50_000}})
    assert "after trim:" not in agent.status_line()


def test_trim_report_needs_comparable_usage_for_the_edited_transcript(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    agent = load_runtime(h).Agent(h)
    agent.start()
    cold = {"usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0}}}
    agent.trim_model, agent._compacting = "fake", True
    agent.account(cold)                                  # a compaction's summary request: not the edited transcript
    assert (agent.trim_report, agent.trim_model) == ("", "fake")
    agent._compacting = False
    agent.cfg["model"] = "another"                       # the person switched models: its cache is empty anyway
    agent.account(cold)
    assert (agent.trim_report, agent.trim_model) == ("", None)
    agent.trim_model = "another"
    agent.account({})                                    # missing usage is not a drop to zero tokens
    assert (agent.trim_report, agent.trim_model) == ("", None)


@pytest.mark.parametrize("length, edit", [(400, "append"), (401, "append"), (10, "mixed"), (10, "rewrite")])
def test_image_order_depends_on_the_edit_not_the_caption_limit(tmp_path, length, edit):
    h = tmp_path / "session"
    agent = load_runtime(h).Agent(h)
    agent.start()
    first = {"role": "user", "content": "check the screenshot"}
    agent.items = [first]
    agent.save_transcript()
    reasoning, reply = {"type": "reasoning", "id": "rs_1"}, {"role": "assistant", "content": "viewing it"}
    agent.items += [reasoning, reply]
    image = {"role": "user", "content": [{"type": "input_text", "text": "x" * length},
                                        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]}
    note = {"role": "user", "content": "separate message"}
    edited = {"append": [first, image], "mixed": [first, note, image], "rewrite": [note, image]}[edit]
    (h / "transcript.json").write_text(json.dumps({"items": edited}))
    agent.load_transcript_if_edited(when="mid-turn")
    if edit == "append":
        assert agent.items == [first, reasoning, reply, image]
        event = json.loads((h / "log" / "journal.jsonl").read_text().splitlines()[-1])
        assert (event["viewed"] is not None) == (length == 400)
    else:
        assert agent.items == edited + [reply]        # the reasoning is not valid after a changed prefix


@pytest.mark.parametrize("empty", [False, True], ids=["tool-call", "empty-retry"])
def test_rejected_reasoning_from_input_transformations_is_pruned_from_transcript(tmp_path, empty):
    """Reasoning items removed by the API via input_transformations are dropped from transcript.json and later calls."""
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            k = len(seen)
            seen.append(body)
            if k == 0:
                out = [
                    {"type": "reasoning", "id": "rs_0", "summary": [], "encrypted_content": "enc_0"},
                    call("bash", 1, command="true"),
                ]
                xform = None
            elif k == 1:
                out = [] if empty else [
                    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc_1"},
                    call("bash", 2, command="true"),
                ]
                xform = [{"type": "reasoning", "id": "rs_0", "action": "removed",
                          "reason": "organization_mismatch"}]
            elif k == 2:
                out = [
                    {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": "enc_2"},
                    call("bash", 3, command="true"),
                ]
                xform = None
            else:
                out = [
                    {"type": "reasoning", "id": "rs_3", "summary": [], "encrypted_content": "enc_3"},
                    say("finished"),
                ]
                xform = None
            resp = {
                "id": f"resp_{k}", "status": "completed", "model": "gpt-6.3-astra", "output": out,
                "usage": {"input_tokens": 1000 + k, "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 10}},
            }
            if xform:
                resp["input_transformations"] = xform
            reply(self, 200, resp)

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, stream=False)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()

    assert len(seen) == 4
    r = [[it["encrypted_content"] for it in req["input"] if it.get("type") == "reasoning"] for req in seen]
    retained = [] if empty else ["enc_1"]
    assert r == [[], ["enc_0"], retained, [*retained, "enc_2"]]
    saved_r_ids = [it.get("id") for it in transcript(h) if it.get("type") == "reasoning"]
    assert saved_r_ids == (["rs_2", "rs_3"] if empty else ["rs_1", "rs_2", "rs_3"])
    events = [json.loads(ln) for ln in (h / "log" / "journal.jsonl").read_text().splitlines()]
    assert any(e.get("kind") == "input_transformations" and e["entries"][0]["id"] == "rs_0" for e in events)


def test_a_tool_that_raises_answers_the_model_instead_of_crashing(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true"), call("bash", 2, command="true", timeout_s="soon")],
                         [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        (tmp_path / "file").write_text("x")
        cfg = json.loads((h / "config.json").read_text())
        cfg["workdir"] = str(tmp_path / "file" / "sub")            # mkdir fails: the tool raises
        (h / "config.json").write_text(json.dumps(cfg))
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    outs = [i["output"] for i in transcript(h) if i.get("type") == "function_call_output"]
    assert outs[0].startswith("bash: the tool call failed (") and "timeout_s must be a number" in outs[1]
    assert meta(h)["status"] == "done" and meta(h)["crashes"] == 0


def test_a_tool_call_left_without_a_result_is_repaired_on_resume(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 30", timeout_s=60)], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        mod = load_runtime(h)
        agent = mod.Agent(h)
        agent.tool_bash = lambda args, k: (_ for _ in ()).throw(KeyboardInterrupt())   # dies mid-command
        with pytest.raises(KeyboardInterrupt):
            agent.run()
        agent.save_transcript(good=False)                    # what main() saves after a crash
        agent.save_meta()
        assert [i.get("type") for i in transcript(h)][-1] == "function_call"
        assert mod.Agent(h).run() == 0
    finally:
        srv.close()
    sent = srv.requests[1]["input"]
    out = [i for i in sent if i.get("type") == "function_call_output"]
    assert len(out) == 1 and out[0]["output"].startswith("[harness] this tool call has no result")
    assert any("1 tool call(s) had no result" in t for t in developer_texts(sent))


def test_a_reply_without_a_tool_call_ends_a_headless_run(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [say("all done")], [say("never asked")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    m = meta(h)
    assert m["status"] == "done" and m["finish_summary"] == "all done" and len(srv.requests) == 2
    assert "pending_status_line" not in m


def test_a_reply_cut_off_by_the_output_limit_does_not_end_the_run(tmp_path):
    """Cut off is not the model deciding it is done: it gets another call."""
    answers = [("incomplete", "half a"), ("completed", "whole answer")]
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, text = answers[len(hits)]
            hits.append(body["input"])
            reply(self, 200, {"id": f"r{len(hits)}", "status": status, "model": "fake", "output": [say(text)],
                              "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
                              "usage": {"input_tokens": 10, "output_tokens": 1}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()
    m = meta(h)
    assert len(hits) == 2 and m["status"] == "done" and m["finish_summary"] == "whole answer"
    assert any(t.startswith("[harness] turn 1 |") for t in developer_texts(hits[1]))


def test_view_image_is_no_longer_a_tool(tmp_path):
    srv = FakeResponses([[call("view_image", 1, path="img.png")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    outs = [i["output"] for i in transcript(h) if i.get("type") == "function_call_output"]
    assert outs[0] == "unknown tool view_image"


def test_image_rejected_by_the_api_is_dropped_instead_of_killing_the_run(tmp_path):
    """An image the model added to its transcript that the API rejects: the edit is reverted and the run goes on."""
    state = {"rejected": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            has_image = any(c.get("type") == "input_image"
                            for i in body["input"] if isinstance(i.get("content"), list) for c in i["content"])
            if has_image:
                state["rejected"] += 1
                reply(self, 400, {"error": {"message": "The image data you provided does not represent a valid image.",
                                            "code": "invalid_value"}})
                return
            out = ([{"type": "function_call", "id": "fc1", "call_id": "c1", "name": "bash",
                     "arguments": json.dumps({"command": IMAGE_INTO_TRANSCRIPT})}] if "asked" not in state else
                   [say("recovered")])
            state["asked"] = True
            reply(self, 200, {"id": "r", "status": "completed", "model": "fake", "output": out,
                              "usage": {"input_tokens": 10, "output_tokens": 1}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        (tmp_path / "work" / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)   # valid magic, unusable payload
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()
    assert state["rejected"] == 1
    items = transcript(h)
    assert not [c for i in items if isinstance(i.get("content"), list) for c in i["content"]
                if c.get("type") == "input_image"]
    assert any("rejected your edited transcript" in c.get("text", "")
               for i in items if isinstance(i.get("content"), list) for c in i["content"])
    assert meta(h)["status"] == "done"


# ---- Harbor adapter --------------------------------------------------------------------------------------------------- #
def test_harbor_adapter_points_at_the_packaged_runtime():
    pytest.importorskip("harbor")
    from freehand.integrations import harbor as adapter
    assert (adapter.RUNTIME / "agent.py").is_file() and adapter.PROMPT.is_file()
    assert adapter.FreehandAgent.name() == "freehand"


def test_the_context_estimate_after_an_edit_counts_images_not_their_bytes(tmp_path):
    mod = load_runtime(tmp_path / "s")
    text = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x" * 4000}]}]
    image = {"type": "message", "role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 1_000_000}]}
    assert mod.text_size(text + [image])[1] == 1 and mod.text_size(text + [image])[0] < 5000
    est, i0, i1 = mod.estimate_tokens(10_000, text, text + [image])
    assert est == pytest.approx(10_000 + mod.IMAGE_TOKENS_EST, rel=0.05)    # was ~2.5M when scaled by bytes
    assert (i0, i1) == (0, 1)
    est, _, _ = mod.estimate_tokens(10_000 + mod.IMAGE_TOKENS_EST, text + [image], text)
    assert est == pytest.approx(10_000, rel=0.05)


def test_a_second_edit_before_the_next_request_starts_from_the_first_edits_estimate(tmp_path):
    mod = load_runtime(tmp_path / "s")
    h = tmp_path / "s"
    agent = mod.Agent(h)
    agent.start()
    text = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x" * 4000}]}
    image = {"type": "message", "role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 200_000}]}
    agent.items = [text]
    agent.save_transcript()
    agent.meta["last_context_tokens"] = 10_000
    seen = []
    agent.observer = lambda kind, data: seen.append(data) if kind == "transcript_edit" else None
    for items in ([text, image, image], [text]):                     # add two images, then take them out again
        (h / "transcript.json").write_text(json.dumps({"items": items}))
        agent.load_transcript_if_edited()
        agent.save_transcript()
    first, second = seen
    assert (first["images_before"], first["images_after"]) == (0, 2)
    assert first["tokens_after_est"] == pytest.approx(10_000 + 2 * mod.IMAGE_TOKENS_EST, rel=0.05)
    assert second["tokens_before"] == first["tokens_after_est"]
    assert second["tokens_after_est"] == pytest.approx(10_000, rel=0.05)


def test_an_edit_counts_as_viewing_images_only_when_it_adds_images_and_nothing_else(tmp_path):
    mod = load_runtime(tmp_path / "s")
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (1400).to_bytes(4, "big") + (954).to_bytes(4, "big")
                           + b"\x00" * 64).decode()
    old_png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x01" * 64).decode()
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}       # Messages
    shown = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": old_png}}
    before = [{"role": "user", "content": "look at my screenshots"},
              {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
              {"role": "user", "content": [{"type": "text", "text": "earlier"}, shown]}]
    labelled = [{"role": "user", "content": [{"type": "text", "text": "look at my screenshots"},
                                             {"type": "text", "text": "[screenshots attached]"}, image, image]}, *before[1:]]
    assert mod.viewed_images(before, labelled) == [{"kb": 0, "w": 1400, "h": 954}] * 2
    swapped = [*before[:2], {"role": "user", "content": [{"type": "text", "text": "earlier"}, image]}]
    assert mod.viewed_images(before, swapped) == [{"kb": 0, "w": 1400, "h": 954}]
    appended = [*before, {"type": "message", "role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64," + png}]}]                         # Responses
    assert mod.viewed_images(before, appended) == [{"kb": 0, "w": 1400, "h": 954}]
    assert mod.viewed_images(labelled, before) is None                       # images taken out: an edit
    assert mod.viewed_images(before, [before[0], *labelled[1:2], *before[2:]]) is None
    assert mod.viewed_images(before, [{"role": "user", "content": "rewritten"}, *before[1:], appended[-1]]) is None
    assert mod.viewed_images(before, [*before[1:], appended[-1]]) is None   # an item dropped as well


@pytest.mark.parametrize("second_edit", [slice(1, None), slice(None)])
def test_a_second_edit_before_a_save_does_not_repeat_or_drop_items(tmp_path, second_edit):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    agent = load_runtime(h).Agent(h)
    agent.items = [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}]
    agent.save_transcript()
    grown = agent.items + [{"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}]
    (h / "transcript.json").write_text(json.dumps({"items": grown}))
    agent.load_transcript_if_edited()
    agent.items.append({"role": "user", "content": "u3"})   # output of the current turn, not saved yet
    (h / "transcript.json").write_text(json.dumps({"items": grown[second_edit]}, indent=1))
    agent.load_transcript_if_edited(when="mid-turn")
    assert [item["content"] for item in agent.items] == [item["content"] for item in grown[second_edit]] + ["u3"]


def test_a_second_edit_after_shortening_history_keeps_the_unsaved_tool_call_and_result(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    agent = load_runtime(h).Agent(h)
    agent.items = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "old answer"}]
    agent.save_transcript()
    path = h / "transcript.json"
    path.write_text(json.dumps({"items": agent.items[:1]}))
    agent.load_transcript_if_edited()
    call = {"type": "function_call", "name": "bash", "call_id": "c1", "arguments": "{}"}
    result = {"type": "function_call_output", "call_id": "c1", "output": "done"}
    agent.items.extend([call, result])
    edited = {"role": "user", "content": "revised question"}
    path.write_text(json.dumps({"items": [edited]}))
    agent.load_transcript_if_edited(when="mid-turn")
    assert agent.items == [edited, call, result]


def test_harbor_rejects_invalid_python_experiment_before_starting_a_trial(tmp_path, monkeypatch):
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    # Exercise the real adapter without installing Harbor or creating a container.
    class Base:
        def __init__(self, logs_dir, model_name, *args, **kwargs):
            self.model_name = model_name

    monkeypatch.setitem(sys.modules, "harbor.agents.base", SimpleNamespace(BaseAgent=Base))
    monkeypatch.setitem(sys.modules, "harbor.environments.base", SimpleNamespace(BaseEnvironment=object))
    monkeypatch.setitem(sys.modules, "harbor.models.agent.context", SimpleNamespace(AgentContext=object))
    adapter = runpy.run_path(str(Path(freehand.__file__).parent / "integrations/harbor.py"))["FreehandAgent"]
    for invalid in ("on", True, None, "Stateful"):
        with pytest.raises(ValueError, match="python_repl"):
            adapter(tmp_path, python_repl=invalid)
    for mode in ("off", "stateful", "stateless", "stateful-only", "stateless-only"):
        assert adapter(tmp_path, python_repl=mode)._config()["python_repl"] == mode
    with pytest.raises(ValueError, match="python_tool_format"):
        adapter(tmp_path, python_tool_format="raw")
    cfg = adapter(tmp_path, python_repl="stateless-only", python_tool_format="custom")._config()
    assert cfg["python_tool_format"] == "custom"
