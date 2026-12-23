"""Opt-in summaries use only scripted APIs, and preserve usable native history."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest

from test_anthropic_images import PNG
from fakes import FakeResponses, call, load_runtime, make_session, say, transcript
from fake_providers import FakeAnthropic, FakeChat, text as anthropic_text, thinking, tool_use
from freehand.runtime import compaction as c, context_edit, providers


def user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def history(provider="openai-responses"):
    items = [user("old user request\n" + "x" * 12000), say("old progress\n" + "y" * 6000),
             user("recent request\n" + "z" * 1200)]
    return providers.convert(items, providers.RESPONSES, provider)


def agent(tmp_path, url="http://127.0.0.1:1", provider=providers.RESPONSES, **config):
    opts = {"enabled": True, "threshold_tokens": 2000, "keep_recent_tokens": 200}
    opts.update(config.pop("compaction", {}))
    h = make_session(tmp_path, url, provider=provider, compaction=opts, **config)
    mod = load_runtime(h)
    a = mod.Agent(h)
    a.load_config()
    a.provider = mod._providers.get(provider)
    a.credentials = lambda force_refresh=False: ("test-key", "api_key")
    a.load_prompt()
    a.items = history(provider)
    a.save_transcript()
    a.save_meta()
    return a, mod


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_summary_and_continuation_use_current_provider_and_preserve_tail(tmp_path, provider):
    server = {providers.RESPONSES: lambda: FakeResponses([[say("checkpoint")], [say("finished")]]),
              providers.CHAT: lambda: FakeChat([{"content": "checkpoint"}, {"content": "finished"}]),
              providers.ANTHROPIC: lambda: FakeAnthropic([[anthropic_text("checkpoint")],
                                                        [anthropic_text("finished")]])}[provider]()
    try:
        a, _ = agent(tmp_path, server.url, provider, reasoning_effort="low")
        events = []
        a.observer = lambda kind, data: events.append((kind, data))
        original = copy.deepcopy(a.items)
        status, reply = a.run_turn(interactive=True)
        assert (status, reply) == ("replied", "finished")
        assert len(server.requests) == 2
        assert not server.requests[0].get("tools")
        assert server.requests[1]["tools"]
        assert server.requests[0]["model"] == server.requests[1]["model"]
        assert a.items[1] == original[-1]
        assert c.text(a.items[0]["content"]) == c.PREFIX + "checkpoint" + c.SUFFIX
        archives = list(a.out_dir.glob("compaction-*.json"))
        assert len(archives) == 1
        assert json.loads(archives[0].read_text())["items"] == original
        assert a.meta["model_calls"] == 2
        assert a.meta["input_tokens"] >= 2000
        assert [x for x in events if x[0] == "compaction"]
        streamed = str([x for x in events if x[0] == "stream"])
        assert "checkpoint" not in streamed
        assert "finished" in streamed
        assert c.context_tokens(a) >= a.meta["last_context_tokens"]
        records = [json.loads(line) for line in (a.log_dir / "journal.jsonl").read_text().splitlines()]
        assert len([r for r in records if r.get("purpose") == "compaction"]) == 1
    finally:
        server.close()


def test_anthropic_continues_after_compaction_without_stale_thinking(tmp_path):
    def respond(body):
        if not body.get("tools"):
            return [anthropic_text("checkpoint")]
        if "old-signature" in str(body["messages"]) or "old-redaction" in str(body["messages"]):
            return "error", 400, {"error": {"type": "invalid_request_error", "message": "Invalid thinking signature"}}
        return [anthropic_text("finished")]

    server = FakeAnthropic([respond] * 9)
    try:
        a, _ = agent(tmp_path, server.url, providers.ANTHROPIC, max_turns=3)
        tool = tool_use("bash", 1, command="true")
        a.items.extend([
            {"role": "assistant", "content": [thinking("recent", "old-signature"),
                                              {"type": "redacted_thinking", "data": "old-redaction"},
                                              anthropic_text("progress"), tool]},
            a.provider.tool_result(tool["id"], "output" * 200),
        ])
        a.save_transcript()
        original = copy.deepcopy(a.items)
        assert a.run_turn(interactive=True) == ("replied", "finished")
        assert [bool(r.get("tools")) for r in server.requests] == [False, False, True]
        assert a.items[1]["content"] == [anthropic_text("progress"), tool]
        assert a.items[2] == original[-1]
        archive, = a.out_dir.glob("compaction-*.json")
        assert json.loads(archive.read_text())["items"] == original
    finally:
        server.close()


@pytest.mark.parametrize("rejected", ["image", "reasoning"])
def test_recover_compacted_tail_once_across_three_messages(tmp_path, rejected):
    provider = providers.RESPONSES if rejected == "image" else providers.CHAT
    a, mod = agent(tmp_path, provider=provider, max_turns=4)
    if rejected == "image":
        a.items[-1]["content"].append({"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="})
        marker, error = "input_image", "Invalid image: could not process image"
    else:
        a.items.append({"role": "assistant", "content": "recent progress", "reasoning_content": "stale"})
        marker, error = "reasoning_content", "Invalid reasoning signature"
    original = copy.deepcopy(a.items)
    a.save_transcript()
    requests = []

    def respond():
        if a._compacting:
            requests.append("summary")
        elif marker in json.dumps(a.items):
            requests.append("rejected")
            raise mod.ModelError(400, error)
        else:
            requests.append("reply")
        output = [say("ok")] if provider == providers.RESPONSES else {"role": "assistant", "content": "ok"}
        return {"status": "completed", "output": output, "usage": {"input_tokens": 100}}

    a.call_model = respond
    replies = []
    for i in range(3):
        if i:
            a.queue_message(f"follow up {i}")
        replies.append(a.run_turn(interactive=True)[0])
    assert requests == ["summary", "rejected", "reply", "reply", "reply"]
    assert replies == ["replied"] * 3
    assert marker not in json.dumps(transcript(a.h))
    assert "recent request" in json.dumps(a.items) and "follow up 2" in json.dumps(a.items)
    archive, = a.out_dir.glob("compaction-*.json")
    assert json.loads(archive.read_text())["items"] == original


def test_compaction_changes_only_old_responses_reasoning_not_tool_history(tmp_path):
    server = FakeResponses([[say("earlier")], [say("checkpoint")], [call("bash", 2, command="true")], [say("ok")]])
    try:
        a, _ = agent(tmp_path, server.url)
        old = {"type": "reasoning", "summary": [], "encrypted_content": "old prefix"}
        tool = call("bash", 1, command="echo progress")
        tail = [say("progress"), tool, a.provider.tool_result(tool["call_id"], "result" * 200)]
        a.items.extend([old, *tail])
        a.save_transcript()
        assert a.run_turn(interactive=True) == ("replied", "ok")
        first, second = [request["input"] for request in server.requests if request.get("tools")]
        assert all(item["type"] != "reasoning" for item in first)
        assert transcript(a.h)[1:4] == tail
        assert [item["encrypted_content"] for item in second if item["type"] == "reasoning"] == ["enc2"]
        archive, = a.out_dir.glob("compaction-*.json")
        assert json.loads(archive.read_text())["items"][-4:] == [old, *tail]
    finally:
        server.close()


@pytest.mark.parametrize("switch_model", [False, True])
def test_failed_repair_keeps_images_and_skips_only_the_same_summary_on_resume(tmp_path, switch_model):
    a, mod = agent(tmp_path, max_turns=4)
    a.items[-1]["content"].append({"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="})
    a.save_transcript()
    original = copy.deepcopy(a.items)
    seen = []

    def reject():
        if a._compacting:
            seen.append("summary")
            return {"status": "completed", "output": [say("checkpoint")]}
        if "input_image" in json.dumps(a.items):
            seen.append("image")
            raise mod.ModelError(400, "Invalid image")
        seen.append("other")
        raise mod.ModelError(400, "messages.1.content: invalid type")

    a.call_model = reject
    assert a.run_turn(interactive=True)[0] == "error"
    assert seen == ["summary", "image", "other"]
    assert transcript(a.h) == original
    resumed = mod.Agent(a.h)
    assert resumed.start()
    resumed.queue_message("try again")
    if switch_model:
        resumed.cfg["model"] = "other-model"
    calls = []

    def reply():
        calls.append(resumed._compacting)
        return {"status": "completed", "output": [say("ok")], "usage": {"input_tokens": 100}}

    resumed.call_model = reply
    assert resumed.run_turn(interactive=True) == ("replied", "ok")
    assert calls == ([True, False] if switch_model else [False])
    assert "rejected_compaction" not in resumed.meta


@pytest.mark.parametrize("mode", ["threshold", "fallback", "overflow"])
def test_rejected_compaction_restores_history_and_stops_before_paying_again(tmp_path, mode):
    a, mod = agent(tmp_path, max_turns=4, compaction={"enabled": mode == "threshold"})
    if mode == "fallback":
        a.cfg["context_window"] = c.context_tokens(a) + 1000
    original = copy.deepcopy(a.items)
    a.queue_message("first follow-up")
    seen = []

    def respond():
        seen.append(a._compacting)
        if a._compacting:
            if mode == "overflow":
                a.queue_message("during forced summary")
            return {"status": "completed", "output": [say("checkpoint")], "usage": {"input_tokens": 100}}
        if mode == "overflow" and len(seen) == 1:
            raise mod.ModelError(400, "prompt is too long")
        raise mod.ModelError(400, "messages.1.content: invalid type")

    a.call_model = respond
    status, reason = a.run_turn(interactive=True)
    assert status == "error" and "compact" in reason and "invalid type" in reason
    assert seen == ([False] if mode == "overflow" else []) + [True, False]
    expected = original + [user("first follow-up")]
    if mode == "overflow":
        expected.append(user("during forced summary"))
    assert transcript(a.h) == a.items == expected
    assert not a.edited_pending and a.meta["model_calls"] == 1 and a.meta["cost_usd"] > 0
    assert len(list(a.out_dir.glob("compaction-*.json"))) == 1
    resumed = mod.Agent(a.h)
    assert resumed.start() and resumed.items == expected and not resumed.edited_pending


def test_rejected_compaction_does_not_promote_a_pending_manual_edit(tmp_path):
    a, mod = agent(tmp_path, max_turns=3)
    accepted = copy.deepcopy(a.items)
    edited = accepted + [user("unverified edit")]
    (a.h / "transcript.json").write_text(json.dumps({"items": edited}))

    def respond():
        if a._compacting:
            return {"status": "completed", "output": [say("checkpoint")]}
        raise mod.ModelError(422, "messages.1.content: invalid type")

    a.call_model = respond
    assert a.run_turn()[0] == "error"
    assert a.edited_pending and transcript(a.h)[:len(edited)] == edited
    assert json.loads((a.state_dir / "transcript.last_good.json").read_text())["items"] == accepted


def test_accepted_continuation_allows_compaction_again_after_progress(tmp_path):
    a, _ = agent(tmp_path, max_turns=3)
    seen = []

    def respond():
        seen.append(a._compacting)
        if a._compacting:
            output = say("checkpoint")
        elif seen.count(False) == 1:
            a.queue_message("next request" + "x" * 1200)
            output = call("bash", 1, command="true")
        else:
            output = say("finished")
        return {"status": "completed", "output": [output], "usage": {"input_tokens": 3000}}

    a.call_model = respond
    assert a.run_turn() == ("done", "finished")
    assert seen == [True, False, True, False]


def test_disabled_keeps_existing_behavior(tmp_path):
    server = FakeResponses([[say("normal reply")]])
    try:
        a, _ = agent(tmp_path, server.url, compaction={"enabled": False})
        before = copy.deepcopy(a.items)
        expected = a.provider.body(a, False)["input"]
        assert a.run_turn(interactive=True) == ("replied", "normal reply")
        assert len(server.requests) == 1
        assert server.requests[0]["input"] == expected
        assert a.items[:len(before)] == before
        assert not list(a.out_dir.glob("compaction-*.json"))
        assert "compaction_usage" not in a.meta
    finally:
        server.close()


def test_defaults_and_thresholds():
    assert c.settings({})["enabled"] is False
    cfg = {"context_window": 200000, "compaction": {"enabled": True}}
    assert c.threshold(cfg, c.settings(cfg)) == 183616
    cfg["compaction"].update(threshold_tokens=100000, model_overrides={
        "anthropic/my-model": {"threshold_tokens": 80000, "keep_recent_tokens": 12000}})
    assert c.threshold(cfg, c.settings(cfg)) == 100000
    cfg.update(provider="anthropic", model="my-model")
    assert c.threshold(cfg, c.settings(cfg)) == 80000
    assert c.settings(cfg)["keep_recent_tokens"] == 12000
    assert c.threshold({}, c.settings({})) is None
    assert c.threshold({}, c.settings({"compaction": {"threshold_tokens": 1000}})) == 1000


@pytest.mark.parametrize("value", [True, [], {"enabled": "true"}, {"threshold_tokens": 0},
                                  {"keep_recent_tokens": -1}, {"reserve_tokens": True},
                                  {"threshold_tokens": 1.5}, {"threshold_tokens": 2**53},
                                  {"model_overrides": []}, {"model_overrides": {"bad": {}}},
                                  {"model_overrides": {"p/m": {"enabled": False}}}, {"typo": 1}])
def test_invalid_settings(value):
    with pytest.raises(ValueError):
        c.validate(value)


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_split_keeps_tool_pairs_and_native_reasoning(provider):
    items = [user("earlier task"), say("earlier answer"), user("current task"),
             {"type": "reasoning", "summary": [{"type": "summary_text", "text": "private thought"}],
              "encrypted_content": "do not summarize"}, call("bash", 1, command="cat file"),
             {"type": "function_call_output", "call_id": "call_bash_1", "output": "a" * 12000},
             {"type": "reasoning", "summary": [], "encrypted_content": "recent thought"},
             call("bash", 2, command="echo next"),
             {"type": "function_call_output", "call_id": "call_bash_2", "output": "b" * 1200}]
    native = providers.convert(items, providers.RESPONSES, provider)
    result = c.prepare(native, 200)
    assert result and result["prefix"]
    assert "current task" in c.serialize(result["prefix"], providers.get(provider))
    assert "earlier task" in c.serialize(result["history"], providers.get(provider))
    kept = c.serialize(result["kept"], providers.get(provider))
    assert "echo next" in kept and "b" * 1200 in kept
    assert not providers.get(provider).open_calls(result["kept"])
    assert result["kept"] == native[result["cut"]:]
    summary_input = c.serialize(native, providers.get(provider))
    assert "do not summarize" not in summary_input and "private thought" not in summary_input
    assert "a" * 2000 in summary_input and "a" * 2001 not in summary_input
    assert "truncated" in summary_input


@pytest.mark.parametrize("capped", [False, True])
def test_split_and_rolling_summary(tmp_path, capped):
    srv = FakeResponses([[say("updated history")], [say("task checkpoint")]])
    try:
        a, _ = agent(tmp_path, srv.url, max_cost_usd=0.00001 if capped else None)
        a.items = [user(c.PREFIX + "previous checkpoint" + c.SUFFIX), user("old request"),
                   say("old answer"), user("current request"), call("bash", 1, command="cat log"),
                   {"type": "function_call_output", "call_id": "call_bash_1", "output": "a" * 14000},
                   call("bash", 2, command="tail log"),
                   {"type": "function_call_output", "call_id": "call_bash_2", "output": "b" * 1200}]
        a.save_transcript()
        if capped:
            original = copy.deepcopy(a.items)
            assert a.run_turn()[0] == "stopped_max_cost"
            assert len(srv.requests) == 1 and a.items == original
            return
        assert a.compact_context()
        assert len(srv.requests) == 2
        assert "previous checkpoint" in str(srv.requests[0]["input"])
        assert "current request" in str(srv.requests[1]["input"])
        assert "updated history" in c.text(a.items[0]["content"])
        assert "task checkpoint" in c.text(a.items[0]["content"])
    finally:
        srv.close()


@pytest.mark.parametrize("bad", ["empty", "incomplete", "refusal", "tool", "large", "error", "cancel"])
def test_failed_summary_keeps_original_context_and_settings(tmp_path, bad):
    a, mod = agent(tmp_path)
    original = copy.deepcopy(a.items)
    original_cfg, original_prompt = a.cfg, a.prompt
    a.meta["last_context_tokens"] = 5000
    a.request_ends = [1, 2]
    def respond():
        if bad == "cancel":
            raise mod.Cancelled()
        if bad == "error":
            raise mod.ModelError(400, "summary request failed")
        output = [call("bash", 9, command="false")] if bad == "tool" else [say(
            "" if bad == "empty" else "z" * 30000 if bad == "large" else "checkpoint")]
        return {"status": "incomplete" if bad == "incomplete" else "completed", "output": output,
                "refusal": {"type": "refusal"} if bad == "refusal" else None,
                "usage": {"input_tokens": 100, "output_tokens": 20}}
    a.call_model = respond
    if bad == "cancel":
        with pytest.raises(mod.Cancelled):
            a.compact_context()
    else:
        assert not a.compact_context()
    assert a.items == original and transcript(a.h) == original
    assert a.cfg is original_cfg and a.prompt == original_prompt
    assert a.meta["last_context_tokens"] == 5000
    assert a.request_ends == [1, 2]
    assert not a._compacting
    assert not list(a.out_dir.glob("compaction-*.json"))


def test_usage_checkpoint_rejects_edits_and_model_switches(tmp_path):
    a, _ = agent(tmp_path)
    checkpoint = {**c.usage_checkpoint(a), "tokens": 12345}
    a.meta["compaction_usage"] = checkpoint
    a.items.append(user("new request"))
    assert c.context_tokens(a) == 12345 + c.estimate(a.items[-1])
    a.items[0]["content"][0]["text"] = "edited"
    assert c.context_tokens(a) < 12345
    a.items = history()
    assert c.context_tokens(a) == 12345
    a.cfg["model"] = "other"
    assert c.context_tokens(a) < 12345


def test_concurrent_transcript_edit_wins(tmp_path):
    a, _ = agent(tmp_path)
    changed = [user("edit while the summary request runs")]
    def respond():
        (a.h / "transcript.json").write_text(json.dumps({"items": changed}))
        return {"status": "completed", "output": [say("checkpoint")]}
    a.call_model = respond
    assert not a.compact_context()
    assert a.items == changed and transcript(a.h) == changed
    assert not list(a.out_dir.glob("compaction-*.json"))


def test_runtime_stays_python39_compatible():
    for name in ("agent.py", "compaction.py"):
        path = Path(__file__).parents[1] / "src" / "freehand" / "runtime" / name
        ast.parse(path.read_text(), feature_version=(3, 9))


@pytest.mark.parametrize("error", ["maximum context length exceeded", "prompt is too long",
                                  "input token count exceeds the maximum", "exceeds the available context size"])
def test_overflow_summarizes_once_then_retries(tmp_path, error):
    a, mod = agent(tmp_path, compaction={"threshold_tokens": 500000})
    seen = []
    def respond():
        seen.append(a._compacting)
        if len(seen) == 1:
            raise mod.ModelError(400, error)
        return {"status": "completed", "output": [say("checkpoint" if a._compacting else "finished")],
                "usage": {"input_tokens": 100, "output_tokens": 20}}
    a.call_model = respond
    assert a.run_turn(interactive=True) == ("replied", "finished")
    assert seen == [False, True, False]


def test_overflow_recovery_is_bounded_even_when_new_context_is_still_too_large(tmp_path):
    a, mod = agent(tmp_path, compaction={"threshold_tokens": 500000})
    seen = []
    def respond():
        seen.append(a._compacting)
        if not a._compacting:
            raise mod.ModelError(400, "prompt is too long")
        return {"status": "completed", "output": [say("checkpoint")]}
    a.call_model = respond
    assert a.run_turn(interactive=True)[0] == "context_full"
    assert seen == [False, True, False]
    assert c.text(a.items[0]["content"]).startswith(c.PREFIX)


def test_no_summary_for_rate_limit_or_unsplittable_history(tmp_path):
    a, mod = agent(tmp_path, compaction={"threshold_tokens": 500000})
    assert not c.overflow(mod.ModelError(429, "rate limit: input token count exceeds the maximum"))
    assert c.prepare([user("x" * 10000)], 200) is None
    unfinished = [user("old"), call("bash", 1, command="long task")]
    assert c.prepare(unfinished, 0) is None
    a.cfg["compaction"]["enabled"] = False
    a.items = [user("x" * 10000)]
    def respond():
        assert not a._compacting
        raise mod.ModelError(400, "prompt is too long")
    a.call_model = respond
    assert a.run_turn(interactive=True)[0] == "context_full"
    assert not list(a.out_dir.glob("compaction-*.json"))


def test_exact_threshold_does_not_trigger_and_config_survives_restart(tmp_path):
    a, mod = agent(tmp_path)
    a.cfg["compaction"]["threshold_tokens"] = c.context_tokens(a)
    assert not a.compact_context()
    a.meta["compaction_usage"] = {**c.usage_checkpoint(a), "tokens": 7777}
    a.save_meta()
    resumed = mod.Agent(a.h)
    assert resumed.start()
    assert c.context_tokens(resumed) == 7777


def test_pending_status_goes_to_the_continuation_not_the_summary(tmp_path):
    server = FakeResponses([[call("bash", 1, command="true")], [say("checkpoint")], [say("finished")]])
    try:
        a, _ = agent(tmp_path, server.url, max_turns=1, compaction={"enabled": False})
        assert a.run_turn()[0] == "stopped_max_turns"
        a.cfg["compaction"]["enabled"] = True
        a.cfg["compaction"]["threshold_tokens"] = 500
        assert a.run_turn() == ("done", "finished")
        _, summary, continuation = server.requests
        assert not summary["tools"] and "[harness] turn" not in str(summary["input"])
        assert continuation["input"][-1]["content"][0]["text"].startswith("[harness] turn 1 |")
    finally:
        server.close()


def test_queued_user_text_is_not_consumed_by_summary(tmp_path):
    a, _ = agent(tmp_path)
    def respond():
        assert a._summary_request.cfg["mid_turn_steering"] == "off"
        assert not a._summary_request.tools
        a.queue_message("a follow-up while summarizing")
        return {"status": "completed", "output": [say("checkpoint")]}
    a.call_model = respond
    assert a.compact_context()
    assert a.take_inbox() == ["a follow-up while summarizing"]


def test_summary_cost_can_stop_the_main_request(tmp_path):
    server = FakeResponses([[say("checkpoint")]])
    try:
        a, _ = agent(tmp_path, server.url, max_cost_usd=0.00001)
        assert a.run_turn(interactive=True)[0] == "stopped_max_cost"
        assert len(server.requests) == 1 and a.meta["model_calls"] == 1
    finally:
        server.close()


def test_summary_request_isolated_from_live_context_but_cancel_reaches_transport(tmp_path):
    a, _ = agent(tmp_path)
    original, original_cfg, original_prompt = a.items, a.cfg, a.prompt
    def respond():
        req = a._summary_request
        assert a.items is original and a.cfg is original_cfg and a.prompt == original_prompt
        assert req.items != original and req.prompt == c.SYSTEM and req.tools == []
        sentinel = object()
        req._resp = sentinel
        assert a._resp is sentinel
        req._resp = None
        req.request_ends.append(1)
        assert a.request_ends == []
        return {"status": "completed", "output": [say("checkpoint")]}
    a.call_model = respond
    assert a.compact_context()
    assert a._summary_request is None


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_parallel_tool_calls_cannot_be_cut_between_results(provider):
    native = providers.convert([user("old user " + "x" * 12000), say("old answer"), user("new task"),
                                call("bash", 1, command="first"), call("bash", 2, command="second"),
                                {"type": "function_call_output", "call_id": "call_bash_1", "output": "a" * 4000},
                                {"type": "function_call_output", "call_id": "call_bash_2", "output": "b" * 1200}],
                               providers.RESPONSES, provider)
    result = c.prepare(native, 200)
    assert result is not None
    retained = c.serialize(result["kept"], providers.get(provider))
    assert "first" in retained and "second" in retained
    assert "a" * 2000 in retained and "b" * 1200 in retained
    assert not providers.get(provider).open_calls(result["kept"])


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_only_marked_views_follow_the_tool_group_through_compaction(provider):
    api = providers.get(provider)
    info = {"ref": "1.1.1", "name": "a.png"}
    part = {"type": "input_image", "image_url": "data:image/png;base64,YWJj"}
    label = {"type": "input_text", "text": "[image 1.1.1] a.png"}
    view = {**part, "_context_image": info}
    tool = [call("bash", 1, command="view"),
            {"type": "function_call_output", "call_id": "call_bash_1", "output": "ok\n[tool 1.1]"}]
    items = [api.user([{"type": "input_text", "text": "check"}]),
             *providers.convert(tool, providers.RESPONSES, provider), api.user([label, view]),
             api.user([label, part]), api.user([label, view, {"type": "input_text", "text": "follow-up"}])]
    starts = c.boundaries(items)
    assert starts == [0, 1, 4, 5]
    _, kept = c.manual_edit(items, starts, '{"summary": "checked", "keep": [2]}')
    assert kept == items[1:4]
    assert c.prepare(items[:4], 1)["kept"] == kept


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_sibling_summary_cannot_split_a_view_from_its_owner(provider):
    info = {"ref": "1.1.1", "name": "a.png"}
    view = user(context_edit.image_label(info))
    view["content"].append({"type": "input_image", "image_url": "data:image/png;base64,YWJj", "_context_image": info})
    api = providers.Responses()
    items = [user("inspect"), call("bash", 1, command="view"), call("bash", 2, command="other"),
             api.tool_result("call_bash_1", "ok\n[tool 1.1]"), api.tool_result("call_bash_2", "other\n[tool 1.2]"),
             view, user("next request")]
    native = providers.convert(items, providers.RESPONSES, provider)
    edited = context_edit.rewrite(native, {"1.2": "short"}, set())
    starts = c.boundaries(edited)
    _, kept = c.manual_edit(edited, starts, '{"summary":"checked", "keep":[2]}')
    assert "[tool 1.1]" in str(kept) and "_context_image" in str(kept)
    assert "next request" not in str(kept)
    suffix = c.prepare(edited, 100)["kept"]
    assert "_context_image" in str(suffix) and "[tool 1.1]" in str(suffix)
    assert "[Tool summary] short" in str(edited)


def test_compaction_notifications_survive_history_and_html_export(tmp_path):
    from freehand import control, export, ui
    server = FakeResponses([[say("checkpoint")], [say("finished")]])
    try:
        a, _ = agent(tmp_path, server.url)
        assert a.run_turn(interactive=True)[0] == "replied"
        messages = control.history(a.h)
        event = next(e for e in messages if e.get("type") == "compaction")
        assert "Context compacted:" in event["note"] and "archived" in event["note"]
        assert "Context compacted:" in export.export_html(a.h)
        assert ui.compaction_note({"error": "summary failed"}) == "Context compaction skipped: summary failed"
    finally:
        server.close()


def test_headless_events_and_main_request_baseline_follow_compaction(tmp_path):
    import io
    from freehand.ui import JsonEvents
    server = FakeResponses([[say("checkpoint")], [say("finished")]])
    try:
        a, _ = agent(tmp_path, server.url)
        output = io.StringIO()
        observer = JsonEvents(output)
        starts = []
        def observe(kind, data):
            observer(kind, data)
            if kind == "model_call":
                starts.append(copy.deepcopy(a.items))
        a.observer = observe
        assert a.run_turn(interactive=True)[0] == "replied"
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        kinds = [e["type"] for e in events]
        assert kinds.index("compaction_start") < kinds.index("compaction") < kinds.index("model_call")
        assert len(starts) == 1 and c.text(starts[0][0]["content"]).startswith(c.PREFIX)
        assert "checkpoint" not in str([e for e in events if e["type"] in ("text", "reasoning")])
    finally:
        server.close()


def summarizing(a):
    seen = []
    def respond():
        seen.append(a._compacting)
        return {"status": "completed", "output": [say("checkpoint" if a._compacting else "finished")],
                "usage": {"input_tokens": 100, "output_tokens": 20}}
    a.call_model = respond
    return seen


def test_with_summaries_off_a_fallback_waits_for_the_window_edge(tmp_path):
    # A start point chosen for opted-in compaction does not apply to the fallback.
    a, _ = agent(tmp_path, compaction={"enabled": False, "threshold_tokens": 1000, "reserve_tokens": 1000})
    seen = summarizing(a)
    before = c.context_tokens(a)
    a.cfg["context_window"] = before + 1000
    assert not a.compact_context() and seen == []
    a.cfg["context_window"] = before + 999
    assert a.compact_context() and seen == [True]
    assert c.text(a.items[0]["content"]).startswith(c.PREFIX)
    event = [e for e in map(json.loads, (a.log_dir / "journal.jsonl").read_text().splitlines())
             if e["kind"] == "compaction"][-1]
    assert event["reason"] == "fallback" and event["fallback"] is True
    from freehand import ui
    assert ui.compaction_note(event).startswith("Context nearly full, compacted as a fallback: ")


def test_fallback_needs_a_known_window_before_the_overflow(tmp_path):
    a, _ = agent(tmp_path, compaction={"enabled": False, "threshold_tokens": 1000})
    seen = summarizing(a)
    a.cfg.pop("context_window", None)
    assert not a.compact_context() and seen == []


def test_fallback_summarizes_once_on_overflow_then_retries(tmp_path):
    a, mod = agent(tmp_path, compaction={"enabled": False})
    seen = []
    def respond():
        seen.append(a._compacting)
        if len(seen) == 1:
            raise mod.ModelError(400, "prompt is too long")
        return {"status": "completed", "output": [say("checkpoint" if a._compacting else "finished")],
                "usage": {"input_tokens": 100, "output_tokens": 20}}
    a.call_model = respond
    assert a.run_turn(interactive=True) == ("replied", "finished")
    assert seen == [False, True, False]


@pytest.mark.parametrize("summary", [False, True])
def test_unknown_cost_blocks_the_next_request_and_survives_restart(tmp_path, summary):
    first = say("summary") if summary else call("bash", 1, command="true")
    server = FakeResponses([[first], [say("unexpected")], [say("unexpected")]])
    try:
        a, runtime = agent(tmp_path, server.url, max_cost_usd=1, pricing_per_token=None,
                           compaction={"enabled": summary})
        status, message = a.run_turn(interactive=True)
        assert status == "stopped_max_cost" and "new session" in message
        assert len(server.requests) == 1
        resumed = runtime.Agent(a.h)
        assert resumed.start()
        resumed.cfg["pricing_per_token"] = {"input": 0.00001, "output": 0.00002}
        assert resumed.run_turn()[0] == "stopped_max_cost"
        assert len(server.requests) == 1
    finally:
        server.close()


def test_unknown_cost_without_cap_allows_continuation(tmp_path):
    server = FakeResponses([[call("bash", 1, command="true")], [say("done")]])
    try:
        a, _ = agent(tmp_path, server.url, pricing_per_token=None, compaction={"enabled": False})
        assert a.run_turn() == ("done", "done")
        assert len(server.requests) == 2 and a.meta["cost_known"] is False
    finally:
        server.close()


def test_zero_budget_prevents_even_the_first_summary(tmp_path):
    server = FakeResponses([[say("unexpected")]])
    try:
        a, _ = agent(tmp_path, server.url, max_cost_usd=0)
        assert a.run_turn()[0] == "stopped_max_cost"
        assert not server.requests
    finally:
        server.close()


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_manual_compaction_retains_model_selected_groups_and_prompt_prefix(tmp_path, provider):
    plan = json.dumps({"summary": "The build failed. Retry after fixing imports.", "keep": [2, 4]})
    if provider == providers.RESPONSES:
        server = FakeResponses([[say(plan)], [say("resumed")]])
    elif provider == providers.CHAT:
        server = FakeChat([{"content": plan}, {"content": "resumed"}])
    else:
        server = FakeAnthropic([[anthropic_text(plan)], [anthropic_text("resumed")]])
    try:
        a, _ = agent(tmp_path, server.url, provider, compaction={"enabled": False}, parallel_tool_calls=False)
        items = [user("build " + "x" * 12000), call("bash", 1, command="make"),
                 {"type": "function_call_output", "call_id": "call_bash_1", "output": "missing import"},
                 user("details " + "y" * 6000), say("I have a fix.")]
        original = providers.convert(items, providers.RESPONSES, provider)
        if provider == providers.RESPONSES:
            original.insert(-1, {"type": "reasoning", "encrypted_content": "old-prefix", "summary": []})
        a.items = copy.deepcopy(original)
        a.save_transcript()
        events = []
        a.observer = lambda kind, data: events.append((kind, data))
        assert a.compact("keep the diagnostic")
        assert len(server.requests) == 1
        body = server.requests[0]
        messages = body.get("input", body.get("messages"))
        assert "keep the diagnostic" in str(messages[-1])
        assert "missing import" in str(messages[:-1]) and body["tools"]
        if provider == providers.RESPONSES:
            assert any(i["type"] == "reasoning" for i in messages)
        assert "x" * 1000 not in str(messages[-1])
        assert not [d for k, d in events if k == "stream"]
        assert [d["reason"] for k, d in events if k == "compaction"] == ["manual"]
        assert a.meta["model_calls"] == 1 and not a.meta["tool_calls"]
        assert c.text(a.items[0]["content"]) == c.PREFIX + "The build failed. Retry after fixing imports." + c.SUFFIX
        assert a.items[1:] == [*original[1:3], original[-1]]
        assert transcript(a.h) == a.items and not a.provider.open_calls(a.items)
        assert json.loads(next(a.out_dir.glob("compaction-*.json")).read_text())["items"] == original
        estimate, a.context_est = a.context_est, None
        assert a.load_state() and estimate and a.context_est == estimate
        assert a.submit("resume") == ("replied", "resumed")
        follow_up = server.requests[1]
        for key in ("tools", "instructions", "system", "parallel_tool_calls", "tool_choice"):
            assert body.get(key) == follow_up.get(key)
        assert "keep the diagnostic" not in str(follow_up) and "missing import" in str(follow_up)
    finally:
        server.close()


def test_manual_compaction_reuses_the_prefix_of_cached_instructions(tmp_path):
    plan = json.dumps({"summary": "Greeted the person.", "keep": []})
    server = FakeResponses([[say("hello " * 2000)], [say(plan)]])
    try:
        a, _ = agent(tmp_path, server.url, model="gpt-6.3-astra", cache_instructions=True,
                     compaction={"enabled": False})
        assert a.submit("hi")[0] == "replied"
        assert a.compact("")
        turn, summary = server.requests
        assert turn["instructions"] == summary["instructions"] == ""
        assert turn["input"][0] == a.provider.note(a.prompt)
        assert summary["input"][:len(turn["input"])] == turn["input"]
    finally:
        server.close()


@pytest.mark.parametrize("reply", ["not a plan", '{"summary":"", "keep":[]}', '{"summary":"ok", "keep":[true]}',
                                   '{"summary":"ok", "keep":[99]}', '{"summary":"ok", "keep":[1,2,3]}', None])
def test_manual_compaction_fails_closed(tmp_path, reply):
    a, _ = agent(tmp_path)
    original = copy.deepcopy(a.items)
    output = say(reply) if reply else call("bash", 1, command="false")
    a.call_model = lambda: {"status": "completed", "output": [output]}
    assert not a.compact()
    assert transcript(a.h) == a.items == original
    assert not a.meta["tool_calls"] and not list(a.out_dir.glob("compaction-*.json"))


def test_manual_compaction_skips_empty_and_over_budget_sessions(tmp_path):
    a, _ = agent(tmp_path, max_cost_usd=1)
    a.call_model = lambda: pytest.fail("unexpected model call")
    a.meta["cost_usd"] = 1
    assert not a.compact()
    a.items = []
    a.save_transcript()
    a.meta["cost_usd"] = 0
    assert not a.compact()


@pytest.mark.parametrize("measured", [False, True])
def test_manual_compaction_needs_space_for_the_request(tmp_path, measured):
    a, _ = agent(tmp_path, compaction={"enabled": False})
    original = copy.deepcopy(a.items)
    a.call_model = lambda: pytest.fail("unexpected model call")
    if measured:
        a.meta["last_context_tokens"] = 100_000
    a.cfg["context_window"] = (a.meta["last_context_tokens"] or c.context_tokens(a)) + 1000
    assert not a.compact()
    assert a.items == transcript(a.h) == original
    assert not a._compacting and not list(a.out_dir.glob("compaction-*.json"))


@pytest.mark.parametrize("sender", ["same", "resumed", "other_window"])
@pytest.mark.parametrize("image", [False, True])
def test_rejected_request_after_manual_compaction_keeps_follow_ups(tmp_path, sender, image):
    a, mod = agent(tmp_path, compaction={"enabled": False})
    original = copy.deepcopy(a.items)
    a.call_model = lambda: {"status": "completed", "output": [say('{"keep":[],"summary":"checkpoint"}')]}
    assert a.compact()
    original_window = a
    if sender != "same":
        a = mod.Agent(a.h)
        assert a.start()
    (original_window if sender == "other_window" else a).add_user_context("new shared output")
    a.queue_message("also check the tests")
    requests = []

    def respond():
        requests.append(copy.deepcopy(a.items))
        if len(requests) == 1:
            raise mod.ModelError(400, "unsupported image input" if image else "invalid message history")
        return {"status": "completed", "output": [say("recovered")]}

    a.call_model = respond
    images = [mod.image_part(PNG)] if image else []
    assert a.submit("resume the review", images) == ("replied", "recovered")
    assert len(requests) == 2
    for items in (requests[1], transcript(a.h)):
        texts = [c.text(i["content"]) for i in items if i.get("role") == "user"]
        assert [t for t in texts if not t.startswith((c.PREFIX, "old user", "recent request"))] == [
            "new shared output", "resume the review" + (providers.IMAGE_REMOVED if image else ""),
            "also check the tests"]
        if image:
            assert texts[0] == c.PREFIX + "checkpoint" + c.SUFFIX
        else:
            assert items[:len(original)] == original
    assert not a.edited_pending


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("edited_by", ["compaction", "hand"])
def test_restart_after_an_accepted_edit_does_not_replay_the_saved_follow_up_twice(tmp_path, queued, edited_by):
    a, mod = agent(tmp_path, compaction={"enabled": False})
    summary = c.PREFIX + "checkpoint" + c.SUFFIX
    if edited_by == "compaction":
        a.call_model = lambda: {"status": "completed", "output": [say('{"keep":[],"summary":"checkpoint"}')]}
        assert a.compact()
    else:
        (a.h / "transcript.json").write_text(json.dumps({"items": [user(summary)]}))
    a.call_model = lambda: {"status": "completed", "output": [call("bash", 1, command="echo working")]}

    def stop(kind, data):
        if kind == "tool_start":
            # Bypass interrupt cleanup, just as if the process died immediately after acceptance.
            raise SystemExit("abrupt stop")

    a.observer = stop
    if queued:
        a.queue_message("queued before acceptance")
    with pytest.raises(SystemExit, match="abrupt stop"):
        a.submit("follow-up")

    resumed = mod.Agent(a.h)
    assert resumed.start()
    requests = []

    def respond():
        requests.append(copy.deepcopy(resumed.items))
        if len(requests) == 1:
            raise mod.ModelError(400, "invalid message history")
        return {"status": "completed", "output": [say("recovered")]}

    resumed.call_model = respond
    # Two identical submissions are still two separate messages.
    assert resumed.submit("follow-up") == ("replied", "recovered")
    assert len(requests) == 2
    for items in (requests[1], transcript(a.h)):
        users = [c.text(i["content"]) for i in items if i.get("role") == "user"]
        assert users == [summary, "follow-up",
                         *(["queued before acceptance"] if queued else []), "follow-up"]


@pytest.mark.parametrize("operation", ["compact", "submit"])
def test_failed_plan_counts_against_another_open_agents_budget(tmp_path, operation):
    a, mod = agent(tmp_path, compaction={"enabled": False}, max_cost_usd=0.05)
    other = mod.Agent(a.h)
    assert other.start()
    a.call_model = lambda: {"status": "completed", "output": [say("not a plan")], "usage": {"input_tokens": 6000}}
    assert not a.compact() and a.meta["cost_usd"] == 0.06
    assert a.transcript_sha == other.transcript_sha
    other.call_model = lambda: pytest.fail("the failed plan already exceeded the shared budget")
    if operation == "compact":
        assert not other.compact()
    else:
        assert other.submit("try again")[0] == "stopped_max_cost"
    for state in (other.meta, json.loads((a.state_dir / "meta.json").read_text())):
        assert state["model_calls"] == 1 and state["input_tokens"] == 6000 and state["cost_usd"] == 0.06


def test_recompaction_before_next_reply_does_not_orphan_pending_inputs(tmp_path):
    a, mod = agent(tmp_path, compaction={"enabled": False})
    a.call_model = lambda: {"status": "completed", "output": [say('{"keep":[],"summary":"checkpoint"}')]}
    assert a.compact()
    a.add_user_context("intervening context " + "x" * 4000)
    assert a.compact()
    replies = iter([False, True])

    def respond():
        if not next(replies):
            raise mod.ModelError(400, "invalid message history")
        assert str(a.items).count("intervening context") == 1
        assert str(a.items).count("next request") == 1
        return {"status": "completed", "output": [say("done")]}

    a.call_model = respond
    assert a.submit("next request") == ("replied", "done")


def test_rejected_compaction_of_an_unaccepted_edit_keeps_the_input_sent_since(tmp_path):
    a, mod = agent(tmp_path, compaction={"enabled": False})
    accepted = copy.deepcopy(a.items)
    (a.h / "transcript.json").write_text(json.dumps({"items": accepted[1:]}))
    a.add_user_context("shared after the edit " + "x" * 4000)
    assert a.edited_pending
    a.call_model = lambda: {"status": "completed", "output": [say('{"keep":[],"summary":"checkpoint"}')]}
    assert a.compact()
    requests = []

    def respond():
        requests.append(copy.deepcopy(a.items))
        if len(requests) == 1:
            raise mod.ModelError(400, "invalid message history")
        return {"status": "completed", "output": [say("done")]}

    a.call_model = respond
    assert a.submit("next request") == ("replied", "done")
    assert requests[1][:len(accepted)] == accepted
    assert str(requests[1]).count("shared after the edit") == str(requests[1]).count("next request") == 1


@pytest.mark.parametrize("cut_into_edit", [False, True])
def test_rewind_keeps_an_edit_revertible_only_without_what_was_taken_back(tmp_path, cut_into_edit):
    a, _ = agent(tmp_path, compaction={"enabled": False})
    accepted = copy.deepcopy(a.items)
    (a.h / "transcript.json").write_text(json.dumps({"items": [*accepted, user("added by the edit")]}))
    a.add_user_context("kept")
    a.cut_items(0 if cut_into_edit else len(a.items))
    a.save_transcript()
    assert a.edited_pending is not cut_into_edit
    if a.edited_pending:
        assert c.text(a.rollback_items(a.state_dir / "transcript.last_good.json")[-1]["content"]) == "kept"
