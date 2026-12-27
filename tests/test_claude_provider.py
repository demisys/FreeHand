"""The provider that runs the person's own Claude Code: what Claude Code gets when the transcript grows or changes.

Offline, like test_claude.py: with the stand-in for `claude`, and with a real one if FREEHAND_TEST_CLAUDE is its path.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import signal
import threading
import time

import pytest

from fake_providers import text, tool_use
from fakes import make_session, transcript
from freehand import cli, connections, session, ui
from freehand.runtime import calltrace, claude, compaction, context_edit, providers
from freehand.runtime.agent import Agent, Cancelled
from repl_driver import wait_until
from test_claude import Real, StandIn, bash, installed, png, running

THOUGHT = {"type": "thinking", "thinking": "hm", "signature": "c2ln"}


@pytest.fixture
def offline(tmp_path, monkeypatch):
    return installed(StandIn, tmp_path, monkeypatch)


@pytest.fixture(params=[StandIn, Real], ids=["stand-in", "real"])
def either(request, tmp_path, monkeypatch):
    if request.param is Real and not os.environ.get("FREEHAND_TEST_CLAUDE"):
        pytest.skip("Set FREEHAND_TEST_CLAUDE to the path of an installed Claude Code")
    made = installed(request.param, tmp_path, monkeypatch)
    yield made
    made.close()


@pytest.fixture
def open_agent(tmp_path):
    """Opens the session as a Freehand process does, and checks at the end that no Claude Code is left."""
    made, groups, start = [], [], claude.ClaudeCode.start

    def watched(self, check=None):
        try:
            start(self, check)
        finally:
            if self._process:
                groups.append(self._process.pid)
    claude.ClaudeCode.start = watched

    def make(service, home=None, **config):
        if home is None:
            home = tmp_path / "session"
            if not home.exists():
                make_session(tmp_path, providers.Claude.api_base, **{
                    "provider": "claude", "model": "claude-opus-5-6", "reasoning_effort": "high",
                    "claude_api_settings": service.use_api_settings, **config})
        agent = Agent(home)
        agent.log_to_stderr = False
        agent.start()
        made.append(agent)
        return agent
    make.groups = groups
    yield make
    claude.ClaudeCode.start = start
    for agent in made:
        if hasattr(agent.provider, "close"):            # not after a switch to another API, which closed it
            agent.provider.close()
    wait_until(lambda: not any(map(running, groups)), what="the end of every Claude Code")


def heard(request):
    """What a request says, without Claude Code's own additions: one string for each block."""
    said = []
    for message in request["messages"]:
        if message["role"] == "system":
            continue
        content = message["content"]
        for block in [text(content)] if isinstance(content, str) else content:
            if block["type"] == "text":
                said.append(f"{message['role']}: {block['text']}")
            elif block["type"] == "tool_use":
                said.append(f"call: {block['name']}")
            elif block["type"] == "tool_result":
                inner = block["content"]
                said.append("result: " + (inner if isinstance(inner, str) else "|".join(
                    part.get("text", part["type"]) for part in inner)))
            else:
                said.append(f"{message['role']}: ({block['type']})")
    return [line for line in said if "(thinking)" not in line]


def how(agent):
    """How each call reached Claude Code."""
    return [note["how"] for note in calltrace.Reader(calltrace.trace_dir(agent.h)).notes
            if note["kind"] == "claude_code"]


def change(agent, edit):
    items = transcript(agent.h)
    edit(items)
    (agent.h / "transcript.json").write_text(json.dumps({"items": items}))


def two_turns(service, agent, *more):
    """A turn with a single call and a parallel group, and one without."""
    service.script({"content": [THOUGHT, text("One"), bash(1)]}, {"content": [bash(2), bash(3)]},
                   {"content": [text("First done")]}, {"content": [text("Second done")]}, *more)
    assert agent.submit("first question") == ("replied", "First done")
    assert agent.submit("second question") == ("replied", "Second done")


# ---- with both ----------------------------------------------------------------------------------------------------- #
def test_new_items_are_passed_on_to_the_same_process(either, open_agent):
    agent = open_agent(either)
    two_turns(either, agent, {"content": [text("Third done")]})
    agent.submit("/help me with @probe.txt")
    assert how(agent) == ["new"] + ["continued"] * 4 and len(open_agent.groups) == 1
    said = heard(either.requests[-1])
    assert [re.sub(r"turn .*|, [\d.]+s", "", line, flags=re.S) for line in said] == [
        "user: first question", "assistant: One", "call: mcp__freehand__bash",
        "result: 1\n[exit 0]\n[tool 1.1]|[harness] ",
        "call: mcp__freehand__bash", "call: mcp__freehand__bash",
        "result: 2\n[exit 0]\n[tool 2.1]", "result: 3\n[exit 0]\n[tool 2.2]|[harness] ",
        "assistant: First done", "user: second question", "assistant: Second done",
        "user: \n/help me with @probe.txt"]
    items = transcript(agent.h)
    assert [b["name"] for i in items for b in i["content"] if isinstance(b, dict) and b["type"] == "tool_use"] == [
        "bash"] * 3
    assert agent.meta["auth"] == ("claude_api" if either.use_api_settings else "claude")
    assert agent.meta["model_calls"] == 5 and agent.meta["last_context_tokens"] >= 950


def test_what_comes_between_calls_travels_with_a_result(either, open_agent, tmp_path):
    agent = open_agent(either, python_repl="stateless")
    (tmp_path / "work" / "picture.png").write_bytes(__import__("base64").b64decode(png(8, 8)))
    view = tool_use("mcp__freehand__python", 1, code='context.view("picture.png")')
    either.script({"content": [text("Look"), view]}, {"content": [text("ok")]})
    agent.queue_message("also check the colours")
    agent.observer = lambda kind, data: kind == "tool_end" and agent.queue_message("and hurry")
    agent.submit("look at it")
    result = [line for line in heard(either.requests[1]) if line.startswith("result: ")]
    assert len(result) == 1
    assert "|[harness] The user sent this message while you were working:|and hurry" in result[0]
    assert "[image 1.1.1] picture.png|" in result[0] and "|image" in result[0] and "[harness] turn 1" in result[0]
    # The view is Freehand's, not a message of the person.
    assert result[0].count("The user sent this message") == 1


EDITS = {
    "the last reply": (lambda items: items[-1]["content"][0].update(text="Second, edited"), "resumed", 9),
    "a result between": (lambda items: items[2]["content"][0].update(content="shorter"), "new", 0),
    "one of a parallel group": (lambda items: items[6]["content"][0].update(content="shorter"), "resumed", 4),
    "the first message": (lambda items: items[0]["content"][0].update(text="other question"), "new", 0),
    "an item removed": (lambda items: items.pop(8), "resumed", 8),
    "an answer appended": (lambda items: items.append({"role": "assistant", "content": [text("More")]}),
                           "continued", 11),
}


@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("edit", EDITS)
def test_after_an_edit_the_unchanged_part_is_kept(either, open_agent, edit, restarted):
    agent = open_agent(either)
    two_turns(either, agent, {"content": [text("Third done")]}, {"content": [text("Fourth done")]})
    before = heard(either.requests[-1])
    apply, expected, kept = EDITS[edit]
    change(agent, apply)
    if restarted:
        agent.provider.close()
        agent = open_agent(either)
        expected = expected.replace("continued", "resumed")
    agent.submit("third question")
    assert how(agent)[-1] == expected
    note = [n for n in calltrace.Reader(calltrace.trace_dir(agent.h)).notes if n["kind"] == "claude_code"][-1]
    assert note["kept"] == kept
    said = heard(either.requests[-1])
    at, = [n for n, line in enumerate(said) if line.startswith("user: " + providers.TOLD)]
    assert providers.TOLD_CALLS in said[at] and providers.TOLD_OPEN not in said[at]    # a new request follows
    assert said[-1] == "user: third question"
    assert said[:at] == [*before, "assistant: Second done"][:at] and bool(at) == bool(kept)
    if not kept:
        assert "[Assistant tool call]: mcp__freehand__bash({\"command\": \"echo 1\"})" in said[0]
        assert "[Tool result]: " in said[0] and "Second done" in said[0]
    # What follows goes on from there.
    agent.submit("fourth question")
    assert how(agent)[-1] == "continued" and len(either.requests) == 6


def test_removed_reasoning_is_not_an_edit(either, open_agent):
    agent = open_agent(either)
    two_turns(either, agent, {"content": [text("Third done")]})
    change(agent, providers.Anthropic().strip_reasoning)
    assert "thinking" not in (agent.h / "transcript.json").read_text()
    agent.submit("third question")
    assert how(agent)[-1] == "continued" and len(open_agent.groups) == 1


def test_an_edit_in_the_middle_of_a_turn(either, open_agent):
    agent = open_agent(either)
    path = agent.h / "transcript.json"
    script = f"import json; p={str(path)!r}; d=json.load(open(p)); d['items'][2]['content'][0]['content']='trimmed'; "
    edit = tool_use("mcp__freehand__bash", 5, command=f'python3 -c "{script}json.dump(d, open(p, \'w\'))"')
    either.script({"content": [bash(1)]}, {"content": [bash(2)]}, {"content": [edit]}, {"content": [bash(3)]},
                  {"content": [text("done")]})
    assert agent.submit("go") == ("replied", "done")
    assert how(agent) == ["new", "continued", "continued", "new", "continued"]
    retold = heard(either.requests[3])
    assert retold[0].startswith("user: " + providers.TOLD + providers.TOLD_CALLS + providers.TOLD_OPEN)
    assert "[Tool result]: trimmed" in retold[0]
    assert "loaded your edited transcript.json" in "".join(retold)


@pytest.mark.parametrize("when", ["streaming", "tool"])
def test_after_a_stop_the_next_message_goes_on_from_the_last_complete_point(either, open_agent, when):
    agent = open_agent(either)
    slow = tool_use("mcp__freehand__bash", 9, command="sleep 30")
    either.script({"content": [bash(1)]}, {"content": [text("Partly"), slow]}, {"content": [text("Going on")]})
    if when == "tool":
        agent.observer = lambda kind, data: (kind == "tool_start" and "sleep" in str(data["args"])
                                             and threading.Timer(0.3, agent.cancel).start())
    else:
        def stop(kind, data):
            if "Partly" in str(data):
                time.sleep(0.3)                     # Claude Code saves its session a moment after it reports
                agent.cancel()
        agent.stream_listener = stop
    with pytest.raises(Cancelled):
        agent.submit("go")
    wait_until(lambda: not any(map(running, open_agent.groups)), what="the end of Claude Code")
    agent.observer = agent.stream_listener = None
    assert agent.submit("do that instead") == ("replied", "Going on")
    said = heard(either.requests[-1])
    assert how(agent)[-1] == "resumed" and said[-1] == "user: do that instead"
    assert said[:2] == ["user: go", "call: mcp__freehand__bash"] and "[tool 1.1]" in said[2]
    assert ("sleep 30" in "".join(said[3:])) == (when == "tool")
    assert "the user interrupted your previous turn" in "".join(said[3:])
    assert "was edited" not in "".join(said)


def test_rewind_and_a_new_message_keep_everything_native(either, open_agent):
    agent = open_agent(either)
    two_turns(either, agent, {"content": [text("Other")]})
    session.rewind_conversation(agent, None, agent.items[:9], 1)
    agent.submit("a better question")
    assert how(agent)[-1] == "resumed"
    said = heard(either.requests[-1])
    assert said[-2:] == ["assistant: First done", "user: a better question"]
    assert "edited" not in "".join(said)


def test_another_model_or_effort_only_restarts_the_process(either, open_agent):
    agent = open_agent(either)
    two_turns(either, agent, {"content": [text("Third")]}, {"content": [text("Fourth")]})
    agent.cfg["model"] = "claude-sonnet-5-6"
    agent.submit("third question")
    agent.cfg["reasoning_effort"] = "low"
    agent.submit("fourth question")
    assert how(agent)[-2:] == ["resumed", "resumed"] and either.requests[-1]["model"] == "claude-sonnet-5-6"
    assert [line for line in heard(either.requests[-1]) if line.startswith("user: ")] == [
        "user: first question", "user: second question", "user: third question", "user: fourth question"]


def test_a_changed_prompt_starts_a_new_session(either, open_agent):
    agent = open_agent(either)
    two_turns(either, agent, {"content": [text("Third")]})
    agent.prompt += "\nA new rule."
    agent.submit("third question")
    assert how(agent)[-1] == "new" and "A new rule." in json.dumps(either.requests[-1]["system"])


def test_two_windows_on_one_session(either, open_agent):
    first, second = open_agent(either), None
    either.script(*[{"content": [text(f"Reply {n}")]} for n in range(1, 5)])
    first.submit("one")
    second = open_agent(either)
    second.submit("two")
    first.submit("three")
    second.submit("four")
    assert how(first) == ["new", "resumed", "resumed", "resumed"]
    assert heard(either.requests[-1]) == ["user: one", "assistant: Reply 1", "user: two", "assistant: Reply 2",
                                          "user: three", "assistant: Reply 3", "user: four"]


def test_a_compaction_leaves_the_conversation_alone(either, open_agent):
    agent = open_agent(either)
    plan = json.dumps({"keep": [], "summary": "They asked twice."})
    two_turns(either, agent, {"content": [text("not a plan")]}, {"content": [text("Third done")]},
              {"content": [text(plan)]}, {"content": [text("Fourth done")]})
    before = either.requests[-1]
    assert not agent.compact("the numbers")                 # a failed one changes nothing
    request = either.requests[-1]
    # It asks after the same tools, prompt and messages, so that these come from the cache.
    assert request["tools"] == before["tools"] and request["system"] == before["system"]
    assert heard(request)[:-1] == [*heard(before), "assistant: Second done"]
    assert heard(request)[-1].startswith("user: Compact this conversation") and "the numbers" in heard(request)[-1]
    agent.submit("third question " + "x" * 3000)
    assert how(agent)[-1] == "continued" and len(open_agent.groups) == 2
    # Nothing is saved of the side request; the conversation is, and can be told from the person's own sessions.
    saved = (either.folder / "sessions").iterdir() if isinstance(either, StandIn) else (
        Path(os.environ["CLAUDE_CONFIG_DIR"]).glob("projects/*/*.jsonl"))
    known = (agent.state_dir / claude.SESSIONS_FILE).read_text().split()
    assert [path.stem for path in saved] == known and len(known) == 1
    assert agent.compact()
    agent.submit("fourth question")
    assert how(agent)[-1] == "new" and "They asked twice." in heard(either.requests[-1])[0]
    assert len(heard(either.requests[-1])) == 2


def test_a_refused_call_has_its_result_at_once(either, open_agent):
    agent = open_agent(either)
    either.script({"content": [bash(1), tool_use("bash", 7, command="rm -rf x")]}, {"content": [text("ok")]},
                  {"content": [text("fine")]})
    assert agent.submit("go") == ("replied", "ok")
    items = transcript(agent.h)
    assert agent.provider.open_calls(items) == [] and agent.meta["tool_calls"] == 1
    assert [b["tool_use_id"] for i in items if isinstance(i["content"], list) for b in i["content"]
            if b["type"] == "tool_result"] == [tool_use("bash", 7)["id"], bash(1)["id"]]
    agent.submit("next")
    assert how(agent) == ["new", "continued", "continued"]


def test_replies_of_several_requests(either, open_agent):
    agent = open_agent(either)
    either.script({"content": [text("One, ")], "stop": "max_tokens"}, {"content": [text("two")]},
                  {"content": [text("next")]})
    seen = []
    agent.observer = lambda kind, data: kind == "model_usage" and seen.append(data)
    assert agent.submit("count") == ("replied", "One, two")
    request = agent.meta["last_context_tokens"]
    assert agent.meta["input_tokens"] == 2 * request and agent.meta["model_calls"] == 1
    assert seen[0]["input_tokens"] == request > seen[0]["cached_tokens"]
    # Claude Code's own words in between are not a message of the person.
    assert [item["role"] for item in transcript(agent.h)] == ["user", "assistant", "system", "assistant"]
    direct = providers.convert(agent.items, providers.CLAUDE, providers.ANTHROPIC)
    assert [item["role"] for item in direct] == ["user", "assistant", "user", "assistant"]
    assert direct[2]["content"].startswith("[harness] ")
    agent.submit("next")
    assert how(agent) == ["new", "continued"]


def test_api_errors_are_not_retried_by_freehand(either, open_agent):
    agent = open_agent(either)
    retries = []
    agent.observer = lambda kind, data: kind == "retry" and retries.append(data)
    two_turns(either, agent, *[{"error": [529, "Overloaded"]}] * 2, {"content": [text("Third done")]})
    status, message = agent.submit("third question")
    assert status == "error" and "verloaded" in message and "api.anthropic.com" not in message
    assert [data["status"] for data in retries][:1] == [529] and retries[0]["layer"] == "request"
    assert how(agent)[-1] == "continued" and len(how(agent)) == 5
    assert agent.meta["throttle_waits"] == len(retries)
    if isinstance(either, StandIn):                         # it does not make the second try
        either.script(*[{"content": []}] * 5, {"content": [text("Third done")]})
    assert agent.submit("again") == ("replied", "Third done")
    assert how(agent)[-1] == "resumed"
    assert [line for line in heard(either.requests[-1]) if line.startswith("user: ")][-2:] == [
        "user: third question", "user: again"]


def test_a_full_context_is_reported_as_such(either, open_agent):
    agent = open_agent(either)
    two_turns(either, agent, *[{"error": [400, "prompt is too long: 1000001 tokens > 1000000 maximum"]}] * 9)
    status, message = agent.submit("third question")
    assert status == "context_full" and "no longer fits" in message
    assert transcript(agent.h)[-1]["content"][0]["text"] == "third question"


# ---- with the stand-in --------------------------------------------------------------------------------------------- #
def sessions(offline):
    return offline.folder / "sessions"


def test_a_message_that_was_not_saved_falls_back_to_an_earlier_one(offline, open_agent, monkeypatch):
    monkeypatch.setattr(claude, "STOP_SECONDS", 0.1)
    agent = open_agent(offline)
    offline.script({"content": [text("one")]}, {"content": [text("lost")]}, {"content": [text("three")]},
                   loses=1, stubborn=True)
    agent.submit("first")
    agent.submit("second")
    agent.provider.close()
    saved = max(sessions(offline).iterdir(), key=lambda path: path.stat().st_mtime)
    assert "lost" not in saved.read_text()
    assert agent.submit("third") == ("replied", "three")
    said = heard(offline.requests[-1])
    assert said[:2] == ["user: first", "assistant: one"] and "[Assistant]: lost" in said[2] and len(said) == 4


def test_without_its_sessions_claude_code_starts_a_new_one(offline, open_agent):
    agent = open_agent(offline)
    two_turns(offline, agent, {"content": [text("Third done")]})
    agent.provider.close()
    shutil.rmtree(sessions(offline))
    assert agent.submit("third question") == ("replied", "Third done")
    assert how(agent)[-1] == "new" and "[User]: second question" in heard(offline.requests[-1])[0]


@pytest.mark.parametrize("state", ["", "[]", "{}", '{"frame": 1}'])
def test_a_damaged_state_file_costs_only_the_session(offline, open_agent, state):
    agent = open_agent(offline)
    two_turns(offline, agent, {"content": [text("Third done")]})
    (agent.state_dir / "claude.json").write_text(state)
    assert agent.submit("third question") == ("replied", "Third done")
    assert how(agent)[-1] == "new"


def test_what_an_old_session_holds_can_be_refused(offline, open_agent):
    agent = open_agent(offline)
    two_turns(offline, agent, {"error": [400, "messages.1: something in the old session"]},
              {"content": [text("Third done")]})
    agent.provider.close()
    assert agent.submit("third question") == ("replied", "Third done")
    assert how(agent)[-2:] == ["resumed", "new"]


def test_an_empty_reply_is_asked_for_again(offline, open_agent):
    agent = open_agent(offline)
    offline.script({"content": [text("one")]}, {"content": [THOUGHT]}, {"content": [text("two")]})
    agent.submit("first")
    assert agent.submit("second") == ("replied", "two")
    assert heard(offline.requests[-1]) == ["user: first", "assistant: one", "user: second"]


def test_an_empty_reply_after_the_output_limit_is_no_edit(offline, open_agent):
    agent = open_agent(offline)
    offline.script({"content": [text("one")]}, {"content": [THOUGHT], "stop": "max_tokens"}, {"content": [THOUGHT]},
                   {"content": [text("two")]})
    agent.submit("first")
    assert agent.submit("second") == ("replied", "two")
    said = heard(offline.requests[-1])
    assert said[:3] == ["user: first", "assistant: one", "user: second"] and "edited" not in "".join(said)


def test_a_document_in_the_transcript_is_passed_on(offline, open_agent):
    agent = open_agent(offline)
    document = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "page"}}
    edit = f"import json; p={str(agent.h / 'transcript.json')!r}; d=json.load(open(p)); " \
           f"d['items'].append({{'role': 'user', 'content': [{document!r}]}}); json.dump(d, open(p, 'w'))"
    (agent.h / "edit.py").write_text(edit)
    call = tool_use("mcp__freehand__bash", 1, command=f"python3 {agent.h / 'edit.py'}")
    offline.script({"content": [call]}, {"content": [text("read it")]})
    assert agent.submit("go") == ("replied", "read it")
    assert document in [b for m in offline.requests[-1]["messages"] for b in m["content"]]


@pytest.mark.parametrize("refused", [[text("bad")], [text("bad"), bash(1)], [THOUGHT]])
def test_a_refusal_ends_the_turn_and_is_not_kept(offline, open_agent, refused):
    agent = open_agent(offline)
    offline.script({"content": [text("one")]}, {"content": refused, "stop": "refusal"},
                   {"content": [text("three")]})
    agent.submit("first")
    assert agent.submit("second")[0] == "stopped_refusal"
    assert "bad" not in (agent.h / "transcript.json").read_text()
    agent.submit("third")
    assert heard(offline.requests[-1]) == ["user: first", "assistant: one", "user: second", "user: third"]


@pytest.mark.parametrize("content", [["trimmed"], {"type": "text", "text": "trimmed"}, [{"type": "text"}],
                                     [{"type": "video"}]])
def test_a_malformed_edit_is_taken_back(offline, open_agent, content):
    agent = open_agent(offline)
    two_turns(offline, agent, {"content": [text("Third done")]})
    change(agent, lambda items: items[2]["content"][0].update(content=content))
    assert agent.submit("third question") == ("replied", "Third done")
    assert how(agent)[-1] == "continued"
    said = heard(offline.requests[-1])
    assert "the last accepted transcript was restored" in "".join(said)


def test_a_failure_before_anything_is_sent_loses_no_message(offline, open_agent):
    agent = open_agent(offline)
    two_turns(offline, agent, {"content": [text("Third done")]})
    agent.cfg["stream_idle_timeout_ms"] = "5 min"
    assert agent.submit("third question")[0] == "error"
    agent.cfg["stream_idle_timeout_ms"] = None
    agent.submit("again")
    assert heard(offline.requests[-1])[-2:] == ["user: third question", "user: again"]


def test_a_crash_while_resuming_is_tried_again(offline, open_agent, monkeypatch):
    agent, start, failures = open_agent(offline), claude.ClaudeCode.start, [1]
    two_turns(offline, agent, {"content": [text("Third done")]})
    agent.provider.close()

    def once(self, check=None):
        if failures:
            failures.pop()
            raise claude.ClaudeError("Claude Code stopped.")
        start(self, check)
    monkeypatch.setattr(claude.ClaudeCode, "start", once)
    agent.submit("third question")
    assert how(agent)[-1] == "resumed"


def test_requests_before_a_failed_one_are_counted(offline, open_agent):
    agent = open_agent(offline)
    offline.script({"content": [text("One")], "stop": "max_tokens"}, {"error": [529, "Overloaded"]})
    assert agent.submit("go")[0] == "error"
    assert agent.meta["output_tokens"] == 40


def test_a_compaction_without_a_session_tells_the_conversation(offline, open_agent):
    agent = open_agent(offline)
    plan = json.dumps({"keep": [], "summary": "They asked twice."})
    two_turns(offline, agent, {"content": [text(plan)]})
    shutil.rmtree(sessions(offline))
    change(agent, lambda items: items[0]["content"].append(text("x" * 3000)))
    assert agent.compact()
    assert heard(offline.requests[-1])[0].startswith("user: " + providers.TOLD + ".\n")
    assert not offline.requests[-1]["tools"]


def test_a_compaction_whose_session_the_api_refuses_starts_anew(offline, open_agent):
    agent = open_agent(offline)
    two_turns(offline, agent, {"error": [400, "messages.1: something in the old session"]},
              {"content": [text(json.dumps({"keep": [], "summary": "Short."}))]})
    change(agent, lambda items: items.append({"role": "user", "content": [text("x" * 3000)]}))
    assert agent.compact()
    assert not offline.requests[-1]["tools"]


def test_a_tool_call_instead_of_a_summary_is_not_run(offline, open_agent, tmp_path):
    agent = open_agent(offline)
    two_turns(offline, agent, {"content": [tool_use("mcp__freehand__bash", 8, command="touch ran")]},
              {"content": [text("Third done")]})
    assert not agent.compact()
    assert not (tmp_path / "work" / "ran").exists() and len(offline.requests) == 5
    wait_until(lambda: not running(open_agent.groups[-1]))
    agent.submit("third question")
    assert how(agent)[-1] == "continued"


def test_a_summary_that_was_cut_off_is_not_continued(offline, open_agent):
    agent = open_agent(offline)
    two_turns(offline, agent, {"content": [text("{")], "stop": "max_tokens"}, {"content": [text("}")]})
    assert not agent.compact()
    assert len(offline.requests) <= 6 and agent.meta["model_calls"] == 5


def test_a_config_without_an_address(offline, open_agent):
    agent = open_agent(offline)
    config = json.loads((agent.h / "config.json").read_text())
    del config["api_base"]
    (agent.h / "config.json").write_text(json.dumps(config))
    offline.script({"content": [text("ok")]})
    assert open_agent(offline).submit("go") == ("replied", "ok")


def test_the_check_command_finds_the_tool_results():
    items = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "freehand-check"}]}]
    assert cli._tool_outputs(items, "claude") == ["freehand-check"]


def test_a_call_that_the_output_limit_cut_off_is_not_run(offline, open_agent, tmp_path):
    agent = open_agent(offline)
    offline.script({"content": [tool_use("mcp__freehand__bash", 1, command="touch ran")], "stop": "max_tokens"},
                   {"content": [text("ok")]})
    agent.submit("go")
    assert not (tmp_path / "work" / "ran").exists()
    assert "cut off before this call was complete" in "".join(heard(offline.requests[-1]))


@pytest.mark.parametrize("options, message", [
    ({"account": {"tokenSource": "none"}}, "not signed in. Run `claude`"),
    ({"version": "2.0.0"}, "claude update"),
])
def test_a_claude_code_that_cannot_be_used(offline, open_agent, options, message):
    agent = open_agent(offline)
    two_turns(offline, agent, {"content": [text("Third done")]})
    agent.provider.close()
    change(agent, lambda items: items[-1]["content"][0].update(text="edited"))
    script = json.loads((offline.folder / "script.json").read_text())
    (offline.folder / "script.json").write_text(json.dumps({**script, **options}))
    status, shown = agent.submit("third question")
    assert status == "error" and message in shown and "example.com" not in shown
    # That is no reason to take back the edit, or to forget the session.
    assert "edited" in (agent.h / "transcript.json").read_text()
    (offline.folder / "script.json").write_text(json.dumps(script))
    agent.submit("again")
    assert how(agent)[-1] == "resumed"


def test_a_missing_claude_code(offline, open_agent, tmp_path):
    agent = open_agent(offline)
    assert session.credentials_problem(agent.cfg) is None
    (tmp_path / "bin" / "claude").unlink()
    assert agent.submit("go") == ("error", claude.INSTALL)
    assert session.credentials_problem(agent.cfg) == claude.INSTALL


@pytest.mark.parametrize("setting", [{"api_base": "https://example.com"}, {"request_extra": {"a": 1}},
                                     {"gateway": {"api_base": "https://example.com"}}, {"auth": "api_key"}])
def test_settings_that_cannot_work(offline, open_agent, setting):
    offline.script()
    agent = open_agent(offline, **setting)
    status, message = agent.submit("go")
    assert status == "error" and "not supported" in message and open_agent.groups == []
    with pytest.raises(ValueError, match="not supported"):
        connections.validate({"provider": "claude", **setting})
    assert connections.validate({"provider": "claude"}) == {"provider": "claude"}


def test_arguments_and_environment(offline, open_agent):
    agent = open_agent(offline, reasoning_effort="none", reasoning_summary="auto", max_output_tokens=5000)
    offline.script({"content": [text("ok")]})
    agent.submit("go")
    started = offline.started
    assert "--effort" not in started["arguments"] and started["environment"]["CLAUDE_CODE_DISABLE_THINKING"] == "1"
    assert started["environment"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "5000"
    assert '{"showThinkingSummaries": true}' in started["arguments"]


def test_the_prompt_is_true_with_claude_code(offline, open_agent):
    general = session.PROMPT.read_text()
    api = providers.Claude
    assert all(general.count(passage) == 1 for passage, _ in (api.RESENT, api.FRAMEWORK))
    agent = open_agent(offline, python_repl="stateful", context_rewind=False)
    adapted = agent.prompt
    assert adapted.startswith("Write code for readability") and "do not restrict" not in adapted
    assert "\nTools: mcp__freehand__bash, mcp__freehand__python.\n" in adapted
    assert "sent to you again as text" in adapted and "gets sent next" not in adapted
    agent.switch_api("fake", "openai-chat", api_base="http://127.0.0.1:9")
    assert agent.prompt.startswith("You are a coding agent. You run inside")
    assert "\nTools: bash, python.\n" in agent.prompt and "gets sent next" in agent.prompt
    agent.switch_api("claude-opus-5-6", "claude", api_base=api.api_base)
    assert agent.prompt == adapted


def test_claude_code_tells_the_folder_system_and_date_itself(either, open_agent, tmp_path):
    either.script({"content": [text("ok")]}, {"content": [text("ok")]})
    agent = open_agent(either)
    asked = session.context_block(tmp_path / "work", project=False) + "cwd: is this mine?"
    agent.add_user_context("output of a !command")
    agent.submit(asked)
    said, = [line for line in heard(either.requests[0]) if "is this mine?" in line]
    assert said.startswith("user: <context>\n<environment>\nshell: ") and said.endswith("cwd: is this mine?")
    assert not re.search(r"(?m)^(cwd: /|os:|date:)", said)
    assert transcript(agent.h)[1]["content"][0]["text"] == asked        # for the other providers
    agent.submit(asked)                                                 # pasted by the person: left as it is
    assert "user: " + asked in heard(either.requests[1])


def test_the_prompt_says_what_an_edit_costs(offline, open_agent):
    agent = open_agent(offline, context_rewind=False)
    claude_prompt = agent.prompt
    agent.switch_api("claude-opus-5-5", providers.ANTHROPIC)
    assert "discards all reasoning blocks" in claude_prompt and "discards all reasoning" not in agent.prompt
    agent.switch_api("claude-opus-5-6", providers.CLAUDE)
    assert agent.prompt == claude_prompt


def test_an_idle_process_ends(offline, open_agent, monkeypatch):
    monkeypatch.setattr(providers.Claude, "IDLE_SECONDS", 0.2)
    agent = open_agent(offline)
    two_turns(offline, agent, {"content": [text("Third done")]})
    wait_until(lambda: agent.provider._code is None and not any(map(running, open_agent.groups)))
    agent.submit("third question")
    assert how(agent)[-1] == "resumed" and "edited" not in "".join(heard(offline.requests[-1]))


def test_a_stopped_turn_leaves_no_process_that_waits_for_a_result(offline, open_agent):
    agent = open_agent(offline, max_turns=1)
    offline.script({"content": [bash(1)]}, {"content": [text("ok")]})
    assert agent.submit("go")[0] == "stopped_max_turns"
    wait_until(lambda: not any(map(running, open_agent.groups)))
    agent.submit("go on")
    assert heard(offline.requests[-1])[-1] == "user: go on"


@pytest.mark.parametrize("during", ["pause", "tool"])
def test_a_claude_code_that_died_while_it_waited_is_replaced(offline, open_agent, during):
    agent = open_agent(offline)
    kill = lambda *_: os.killpg(open_agent.groups[0], signal.SIGKILL)       # noqa: E731
    offline.script({"content": [bash(1)]}, {"content": [text("First done")]}, {"content": [text("Second done")]})
    if during == "tool":
        agent.observer = lambda kind, data: kind == "tool_end" and kill()
    assert agent.submit("first question") == ("replied", "First done")
    if during == "pause":
        kill()
        wait_until(lambda: not agent.provider._code._events.empty())
    assert agent.submit("second question") == ("replied", "Second done")
    assert len(offline.requests) == 3 and len(open_agent.groups) == 2
    assert "first question" in "".join(heard(offline.requests[2]))
    assert how(agent)[-2:] == (["continued", "resumed"] if during == "pause" else ["new", "continued"])


def test_an_empty_reply_after_a_refused_call_keeps_the_call(offline, open_agent):
    agent = open_agent(offline)
    offline.script({"content": [tool_use("nope", 1, a=1)]}, {"content": [text("")]}, {"content": [text("done")]})
    assert agent.submit("go") == ("replied", "done")
    calls = [compaction.calls_and_results(item) for item in transcript(agent.h)]
    assert sum((c for c, _ in calls), []) == sum((r for _, r in calls), []) != []


def test_a_result_that_claude_code_would_put_in_a_file_is_told_as_text():
    def result(length):
        return [{"role": "user", "asked": False, "content": [
            {"type": "tool_result", "tool_use_id": "a", "content": "x" * length}]}]
    pasted = {"role": "user", "asked": True, "content": [text("y" * 300_000)]}
    assert providers.Claude.results(["a"], [*result(100_000), pasted])
    assert providers.Claude.results(["a"], [*result(300_000), pasted]) is None


def test_a_model_with_other_prices_keeps_the_conversation(offline, open_agent, tmp_path):
    agent = open_agent(offline, python_repl="stateful-only")
    offline.script({"content": [text("ok")]}, {"content": [text("ok")]})
    agent.submit("go")
    before = agent.prompt
    agent.cfg["model"] = "claude-opus-5"
    agent.cfg["pricing_per_token"] = {"input": 10, "cached_input": 5, "output": 20}
    agent.load_prompt()
    assert agent.prompt != before and context_edit.without_costs(agent.prompt) == context_edit.without_costs(before)
    agent.submit("on")
    assert how(agent) == ["new", "resumed"]


def test_a_fork_starts_a_session_of_its_own(offline, open_agent, tmp_path, monkeypatch):
    home = session.create(tmp_path / "work", interactive=True, overrides={"provider": "claude"})
    agent = open_agent(offline, home=home)
    two_turns(offline, agent, {"content": [text("In the fork")]}, {"content": [text("In the original")]})
    copy = open_agent(offline, home=session.fork(home))
    copy.submit("third question")
    assert how(copy) == ["new"] and str(copy.h) in offline.requests[-1]["system"]
    agent.submit("third question")
    assert how(agent)[-1] == "continued"


@pytest.mark.parametrize("other", [providers.ANTHROPIC, providers.RESPONSES, providers.CHAT, providers.COPILOT])
def test_switching_to_and_from_other_providers(offline, open_agent, other):
    agent = open_agent(offline)
    two_turns(offline, agent, {"content": [text("Third done")]})
    before = agent.provider.plain(agent.items)
    agent.switch_api("other-model", other, api_base=providers.get(other).api_base)
    assert "thinking" not in json.dumps(agent.items)
    wait_until(lambda: not any(map(running, open_agent.groups)))
    assert agent.provider.open_calls(agent.items) == []
    agent.switch_api("claude-opus-5-6", providers.CLAUDE, api_base=providers.Claude.api_base)
    if other == providers.ANTHROPIC:
        assert [i["content"] for i in agent.provider.plain(agent.items)] == [i["content"] for i in before]
    assert agent.submit("third question") == ("replied", "Third done")
    said = "".join(heard(offline.requests[-1]))
    assert "First done" in said and "third question" in said


def test_a_stopped_reply_and_a_compacted_message_keep_their_format():
    assert ui.said_item("claude", "x") == ui.said_item("anthropic", "x") is not None
    from freehand.runtime import compaction
    items = [{"role": "assistant", "content": [bash(1)]}]
    assert "tool call" in compaction.serialize(items, providers.Claude())


def test_history_as_text_keeps_images_and_order():
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1n"}}
    items = [{"role": "user", "content": [text("see"), image]},
             {"role": "assistant", "content": [text("ok"), {**bash(1), "name": "bash"}]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": bash(1)["id"], "content": [
                 text("out"), image]}]},
             {"role": "assistant", "content": [bash(2)]},           # with its full name, from an edit
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": bash(2)["id"], "content": "2"}]},
             {"role": "system", "content": "[harness] status"},
             {"role": "user", "content": [text("/etc is what I meant"), text("")]}]
    provider = providers.Claude()
    assert provider.told(provider.plain(items)) == [
        text(providers.TOLD + providers.TOLD_CALLS + "\n\n[User]: see"), image,
        text('[Assistant]: ok\n\n[Assistant tool call]: mcp__freehand__bash({"command": "echo 1"})\n\n'
             '[Tool result]: out'), image,
        text('[Assistant tool call]: mcp__freehand__bash({"command": "echo 2"})\n\n[Tool result]: 2'),
        text("[harness] status"), text("\n/etc is what I meant")]


def test_an_image_by_address_is_left_out(tmp_path):
    linked = {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
    items = [{"role": "user", "content": [linked, {"type": "tool_result", "tool_use_id": "a", "content": [linked]}]}]
    sent = json.dumps(providers.Claude().with_images(providers.Claude().plain(items), str(tmp_path)))
    assert sent.count("image not sent") == 2 and "example.com" not in sent
