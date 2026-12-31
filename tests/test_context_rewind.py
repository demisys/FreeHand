"""context.rewind() of the Claude provider: what stays, what the model is told, and that nobody else gets it.

With the stand-in for `claude`, and with a real one if FREEHAND_TEST_CLAUDE is its path."""
from __future__ import annotations

import base64
import html
import json
import re

import pytest

from fake_providers import text, tool_use
from fakes import transcript
from freehand import control, export, session, ui
from freehand.runtime import compaction, context_edit, providers
from freehand.runtime.agent import Agent, Cancelled
from test_claude import png
import test_claude_provider
from test_claude_provider import heard, how

# the fixtures, under their own names here
open_agent, offline, either = test_claude_provider.open_agent, test_claude_provider.offline, test_claude_provider.either


def cell(number, code):
    return tool_use("mcp__freehand__python", number, code=code)


def opened(open_agent, service, **config):
    return open_agent(service, **{"python_repl": "stateful-only", **config})


def sized(tokens, *content):
    """A reply to a request of so many tokens."""
    usage = {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": tokens}
    return {"content": list(content), "usage": usage}


def edits(agent):
    lines = (agent.h / "log/journal.jsonl").read_text().splitlines()
    return [event for event in map(json.loads, lines) if event["kind"] == "transcript_edit"]


def test_a_rewind_keeps_the_native_beginning_and_the_current_request(either, open_agent):
    agent = opened(open_agent, either)
    code = "context.rewind('1.1', 'x is ' + str(x), keep=['4.1', ('2.1', 2, 3)])"
    either.script({"content": [cell(1, "x = 41; print('one')")]}, {"content": [cell(2, "print('a\\nb\\nc\\nd')")]},
                  {"content": [text("First done")]},
                  {"content": [cell(3, "print('four')")]}, sized(20_000, text("Tidying up"), cell(4, code)),
                  {"content": [cell(5, "print(x + 1)")]}, {"content": [text("Second done")]})
    agent.submit("first question")
    agent.observer = lambda kind, data: (kind == "tool_end" and agent.meta["turn"] == 4
                                         and agent.queue_message("and hurry"))
    assert agent.submit("second question") == ("replied", "Second done")
    assert how(agent) == ["new", "continued", "continued", "continued", "continued", "resumed", "continued"]
    first, after = heard(either.requests[1]), heard(either.requests[5])
    assert after[:len(first)] == first                  # what is in the cache stays as it was
    notes, *rest = after[len(first):]
    assert notes.startswith("user: [harness] You rewound the conversation. It continues right after turn 1.\n\n"
                            "Your notes:\nx is 41\n\nThe results you kept:\n\nCopy of 4.1:\nfour\n[exit 0")
    assert notes.endswith("\n\nCopy of 2.1, lines 2-3:\nb\nc\n\nThe user's current request, repeated:")
    assert rest[:2] == ["user: second question", "user: and hurry"] and len(rest) == 3
    edit, = edits(agent)
    assert rest[2].startswith(f"user: [harness] turn 5 | context about {edit['tokens_after_est']:,} ")
    last = heard(either.requests[6])[-1]
    assert "42" in last and "after rewind: context" in last     # the variables are still there
    assert edit["rewound_to"] == "1.1" and edit["tokens_after_est"] < edit["tokens_before"]
    assert "_context_rewind" not in (agent.h / "transcript.json").read_text()


def test_a_second_rewind_replaces_the_notes_of_the_first(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [cell(2, "context.rewind('1.1', 'old notes')")]},
                   {"content": [cell(3, "print(3)")]}, {"content": [cell(4, "context.rewind('1.1', 'new notes')")]},
                   {"content": [cell(5, "context.rewind(0, 'from the start')")]}, {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    said = heard(offline.requests[4])
    assert "new notes" in "".join(said) and "old notes" not in "".join(said)
    assert said[:len(heard(offline.requests[1]))] == heard(offline.requests[1])
    said = heard(offline.requests[5])
    assert [line.split("\n")[0] for line in said[:2]] == [
        "user: question", "user: [harness] You rewound the conversation. It continues after the first user message."]
    assert len(said) == 3 and "repeated" not in said[1]     # the request is the first message, which stays
    assert [event["rewound_to"] for event in edits(agent)] == ["1.1", "1.1", 0]


@pytest.mark.parametrize("to", ["1", "'1'", "'1.1'", "'1.2'"])
def test_a_rewind_can_name_a_turn_or_any_of_its_calls(offline, open_agent, to):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print(1)"), cell(2, "print(2)")]}, {"content": [cell(3, "print(3)")]},
                   {"content": [cell(4, f"context.rewind({to}, 'notes')")]},
                   {"content": [cell(5, "context.rewind('0', 'from the start')")]}, {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    said = heard(offline.requests[3])
    assert said[:len(heard(offline.requests[1]))] == heard(offline.requests[1])     # both results of turn 1
    assert "It continues right after turn 1.\n" in "".join(said) and "[tool 2.1]" not in "".join(said)
    assert "It continues after the first user message.\n" in heard(offline.requests[4])[1]
    assert edits(agent)[1]["rewound_to"] == 0


def test_a_turn_that_was_trimmed_completely_cannot_be_named():
    with pytest.raises(ValueError, match="no turn up to 1 has a result in the conversation to cut after, only 0 goes"):
        context_edit.Context._call_of_turn(1, ["2.1"])


def test_a_text_reply_within_the_turn_does_not_lose_the_request():
    ask = {"role": "user", "content": [text("the request")]}
    said = {"role": "assistant", "content": [text("cut off")]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "ok\n[tool 1.1]"}]}
    items = [ask, said, result, said, ask, said, {"role": "system", "content": "[harness] cut off"}, said]
    assert compaction.rewind(items, "1.1", [ask]) == (items[:3], [ask])
    assert compaction.rewind(items, "1.1", []) == (items[:3], [])


@pytest.mark.parametrize("code, problem", [
    ("context.rewind('9.1', 'n')", "to must be 0, or an earlier turn or call"),
    ("context.rewind(True, 'n')", "to must be 0, or an earlier turn or call"),
    ("context.rewind(3, 'n')", "turn 3 has no result in the conversation to cut after; the last one before it that "
                               "has is 2"),
    ("context.rewind('1.1', ' ')", "notes must not be empty"),
    ("context.rewind('1.1', 'n', keep='1.1')", "stays without a copy"),
    ("context.rewind('1.1', 'n', keep=[('2.1', 9, 10)])", "2.1 has no lines 9-10"),
    ("context.rewind('1.1', 'n', keep='7.1')", "no result '7.1' in the conversation to keep"),
    ("context.rewind('1.1', 'n', keep=False)", "keep must be"),
    ("context.rewind('1.1', 'n', keep=('2.1', 1, -1))", 'Lines in keep are ("2.1", first, last)'),
    ("context.rewind('1.1', 'n', keep=['2.1', 1, 2.5])", 'Lines in keep are ("2.1", first, last)'),
    ("context.view('a.png'); context.rewind('1.1', 'n')", "separate call from rewinding"),
    ("context.rewind('1.1', 'n'); context.view('a.png')", "separate call from rewinding"),
    ("context.remove('1.1'); context.rewind('2.1', 'n')", "context.save() or context.cancel() before rewinding"),
    ("context.rewind('1.1', 'n'); context.remove('1.1')", "separate call from rewinding"),
    ("context.rewind('1.1', 'n'); context.rewind(0, 'n')", "already asked for a rewind"),
    ("context.rewind('1.1', 'n'); 1 / 0", "Nothing was rewound: the call that asked for the rewind failed.")])
def test_a_call_that_fails_rewinds_nothing(offline, open_agent, tmp_path, code, problem):
    agent = opened(open_agent, offline)
    (tmp_path / "work/a.png").write_bytes(base64.b64decode(png(8, 8)))
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [cell(2, "print(2)")]}, {"content": [cell(3, code)]},
                   {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    said = heard(offline.requests[3])
    assert problem in "".join(said) and how(agent)[-1] == "continued"
    assert not any("rewound_to" in edit for edit in edits(agent))
    assert said[:-2] == heard(offline.requests[2])


def test_a_parallel_call_keeps_its_result(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print(1)")]},
                   {"content": [cell(2, "context.rewind(0, 'notes')"), cell(3, "print('beside')")]},
                   {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    said = "".join(heard(offline.requests[2]))
    assert "beside" in said and "Your notes:\nnotes" in said and "context.rewind" not in said


def test_a_failed_rewind_leaves_what_a_parallel_call_did(offline, open_agent, tmp_path):
    agent = opened(open_agent, offline)
    (tmp_path / "work/a.png").write_bytes(base64.b64decode(png(8, 8)))
    offline.script({"content": [cell(1, "context.view('a.png')"), cell(2, "context.rewind(0, 'n'); 1 / 0")]},
                   {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    said = "".join(heard(offline.requests[1]))
    assert "Nothing was rewound" in said and "[image 1.1.1] a.png" in said and "|image" in said


def ask(agent, records, said):
    records.append(session.message_checkpoint(agent, said))
    return agent.submit(said)


def back(agent, records, number):
    """What the conversation would be if the person went back to before their message *number*."""
    return ui.rewind_prefix(agent, records[number], export.turn_messages(agent.h), number)


def test_the_person_can_go_back_to_messages_that_a_rewind_removed(offline, open_agent):
    agent, records = opened(open_agent, offline), []
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [text("First done")]},
                   {"content": [text("Second done")]},
                   {"content": [cell(2, "print(2)")]},
                   {"content": [cell(3, "context.rewind('1.1', 'notes that quote: go on')")]},
                   {"content": [text("Third done")]}, {"content": [text("Fourth done")]},
                   {"content": [cell(4, "context.rewind(0, 'all notes')")]}, {"content": [text("Fifth done")]})
    before = []
    for said in ("start", "go on", "go on", "go on", "go on"):      # the same words, so that only the place tells
        before.append(list(agent.items))
        ask(agent, records, said)
    assert "Second done" not in str(agent.items)
    assert [back(agent, records, number) for number in range(5)] == before
    copy = Agent(session.fork(agent.h))
    copy.start()
    assert back(copy, records, 2) == before[2] and (copy.out_dir / "t001_c1.txt").read_text() == "# python\n1\n"
    copy.provider.close()
    session.rewind_conversation(agent, records[3], back(agent, records, 3), 3)
    assert [back(agent, records, number) for number in range(3)] == before[:3]


@pytest.mark.parametrize("lost", ["archive", "format", "index"])
def test_without_the_archive_only_messages_that_are_still_there_can_be_gone_back_to(offline, open_agent, lost):
    agent, records = opened(open_agent, offline), []
    offline.script({"content": [text("First done")]}, {"content": [cell(1, "print(1)")]},
                   {"content": [text("Second done")]}, {"content": [text("Third done")]},
                   {"content": [cell(2, "context.rewind(2, 'quoting:\\nthird')")]}, {"content": [text("Fourth done")]})
    for said in ("first", "second", "third", "fourth"):
        ask(agent, records, said)
    whole = [back(agent, records, number) for number in range(4)]
    assert None not in whole
    if lost == "archive":
        next(agent.out_dir.glob("rewind-*.json")).unlink()
    elif lost == "format":
        agent.switch_api("fake", providers.CHAT, api_base="http://127.0.0.1:9")
    else:
        records = [{**record, "items": record["items"] + 50} for record in records]
    prefixes = [back(agent, records, number) for number in range(4)]
    assert prefixes[2:] == [None, None]
    assert [compaction.text(agent.items[len(prefix)]["content"]) for prefix in prefixes[:2]] == ["first", "second"]
    assert lost == "format" or prefixes[:2] == whole[:2]


def test_going_back_does_not_bring_another_services_reasoning(offline, open_agent):
    agent, records = opened(open_agent, offline), []
    thought = {"type": "thinking", "thinking": "hm", "signature": "c2ln"}
    offline.script({"content": [thought, cell(1, "print(1)")]}, {"content": [text("First done")]},
                   {"content": [cell(2, "context.rewind(0, 'notes')")]}, {"content": [text("Second done")]})
    ask(agent, records, "first")
    ask(agent, records, "second")
    assert "hm" in str(back(agent, records, 1))
    agent.switch_api("claude-opus-5-6", "anthropic", api_base="http://127.0.0.1:9")
    prefix = back(agent, records, 1)
    assert "First done" in str(prefix) and "thinking" not in str(prefix)


def test_without_the_archive_no_other_message_is_taken_for_one_that_is_gone(offline, open_agent):
    agent, records = opened(open_agent, offline), []
    offline.script({"content": [text("First done")]}, {"content": [cell(1, "print(1)")]},
                   {"content": [text("Second done")]}, {"content": [text("Third done")]},
                   {"content": [cell(2, "context.rewind(2, 'notes')")]}, {"content": [text("Fourth done")]})
    ask(agent, records, "fix the parser, then\ngo on")
    agent.queue_message("so be it")
    for said in ("second", "go on", "so be it"):
        ask(agent, records, said)
    next(agent.out_dir.glob("rewind-*.json")).unlink()
    said = [ui.user_item_text(item) for item in agent.items]
    assert said.index("so be it") < said.index(next(s for s in said if s.startswith(compaction.REWOUND)))
    assert [back(agent, records, number) for number in (0, 2, 3)] == [[], None, None]


def test_without_the_archive_a_summary_of_later_work_is_not_gone_back_to(offline, open_agent):
    agent, records = opened(open_agent, offline), []
    offline.script({"content": [cell(1, "x = 1")]}, {"content": [text("First done")]},
                   {"content": [cell(2, "context.rewind(1, 'long notes ' * 300)")]}, {"content": [text("Second done")]},
                   {"content": [text(json.dumps({"keep": [3, 4], "summary": "What was done for the second."}))]},
                   {"content": [cell(3, "y = 1")]}, {"content": [cell(4, "context.rewind(5, 'more notes')")]},
                   {"content": [text("Third done")]})
    ask(agent, records, "first")
    ask(agent, records, "second")
    assert agent.compact()
    said = [ui.user_item_text(item) for item in agent.items]
    assert said[0].startswith(compaction.PREFIX) and "second" in said[1:]
    next(agent.out_dir.glob("rewind-*.json")).unlink()
    assert back(agent, records, 1) is None
    ask(agent, records, "third")                        # and its rewind leaves notes after the message
    assert len(edits(agent)) == 2 and back(agent, records, 1) is None


def test_the_interfaces_say_that_the_context_was_rewound(offline, open_agent):
    agent, seen = opened(open_agent, offline), []
    offline.script({"content": [cell(1, "context.rewind(0, 'notes')")]}, {"content": [text("done")]})
    agent.observer = lambda kind, data: kind == "transcript_edit" and seen.append(data)
    agent.submit("question")
    note = ui.edit_note(seen[0])
    assert note.startswith("rewound, ") and "tokens" in note
    shown, = [event for event in control.history(agent.h) if event["type"] == "context_edit"]
    assert shown["note"] == note and note in session.export_markdown(agent.h)
    assert note in html.unescape(export.export_html(agent.h))


def test_a_session_can_trim_and_rewind(either, open_agent):
    agent = opened(open_agent, either)
    trim = "context.replace('2.1', 'two: ' + context.output('2.1')[:3]); context.save()"
    both = "context.remove('1.1'); context.save(); context.rewind('5.1', 'notes')"
    either.script({"content": [cell(1, "print('one')")]}, {"content": [cell(2, "print('two')")]},
                  {"content": [cell(3, "print('three')")]}, sized(20_000, cell(4, trim)),
                  {"content": [cell(5, "print('five')")]}, {"content": [cell(6, "print('six')")]},
                  {"content": [cell(7, both)]}, {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    trimmed = heard(either.requests[4])
    assert "one" in "".join(trimmed[:3]) and "[Tool summary] two: two" in trimmed[3] and "three" in trimmed[3]
    assert "context.replace" not in "".join(trimmed)
    assert "| after trim: context" in "".join(heard(either.requests[5]))
    last = "".join(heard(either.requests[7]))
    assert "five" in last and "Your notes:\nnotes" in last and "[tool 1.1]" not in last and "[tool 6.1]" not in last
    assert [event.get("rewound_to") for event in edits(agent)] == [None, "5.1"]


def test_a_rewind_keeps_the_summaries_of_the_turn_it_goes_back_to(offline, open_agent):
    agent = opened(open_agent, offline)
    trim = "context.replace('1.2', 'summary one'); context.replace('2.1', 'summary two'); context.save()"
    offline.script({"content": [cell(1, "print('one')"), cell(2, "print('other')"), cell(3, "print('last')")]},
                   {"content": [cell(4, "print('two')")]}, {"content": [cell(5, trim)]},
                   {"content": [cell(6, "context.rewind('1.1', 'notes')")]}, {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    said = "".join(heard(offline.requests[4]))
    assert "last" in said and "summary one" in said and "Your notes:\nnotes" in said and "summary two" not in said


def test_a_failed_rewind_lets_a_parallel_call_trim(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print('one')")]},
                   {"content": [cell(2, "context.rewind('1.1', 'n'); 1 / 0"),
                                cell(3, "context.replace('1.1', 'summary'); context.save()")]},
                   {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    said = "".join(heard(offline.requests[2]))
    assert "Nothing was rewound" in said and "[Tool summary] summary" in said and "separate call" not in said


def test_a_failed_rewind_leaves_a_parallel_save(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "context.beginTrim(); context.save()"),
                                cell(2, "context.rewind(0, 'n'); 1 / 0")]}, {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    said = "".join(heard(offline.requests[1]))
    assert "Nothing was rewound" in said and "ZeroDivisionError" in said
    assert "beginTrim" not in (agent.h / "transcript.json").read_text()     # the call that saved is gone


def test_a_headless_run_repeats_its_request(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [text("First done")]},
                   {"content": [cell(2, "context.rewind('1.1', 'notes')")]}, {"content": [text("done")]})
    agent.submit("first question")
    agent.add_user_context("second question")
    agent.provider.close()
    again = open_agent(offline)
    assert again.run() == 0
    assert "user: second question" in heard(offline.requests[3])


def test_what_the_person_said_since_the_last_reply_is_repeated(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [text("First done")]},
                   {"content": [cell(2, "print(2)")]}, {"content": [cell(3, "context.rewind('1.1', 'notes')")]},
                   {"content": [text("done")]})
    agent.submit("first question")
    agent.add_user_context("I ran this command myself:\n$ ls")
    agent.observer = lambda kind, data: kind == "tool_end" and agent.meta["turn"] == 3 and agent.cancel()
    with pytest.raises(Cancelled):
        agent.submit("second question")
    agent.observer = None
    assert agent.submit("[harness] is what my log says. Go on") == ("replied", "done")
    said = heard(offline.requests[4])
    at = next(i for i, line in enumerate(said) if "Your notes:\nnotes" in line)
    assert said[at + 1:at + 4] == ["user: I ran this command myself:\n$ ls", "user: second question",
                                   "user: [harness] is what my log says. Go on"]
    assert "user: first question" in said[:at] and "user: first question" not in said[at:]


def test_a_stopped_request_before_a_rewind_is_repeated_by_the_next_one(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [text("First done")]},
                   {"content": [cell(2, "print(2)")]}, {"content": [cell(3, "context.rewind('2.1', 'notes')")]},
                   {"content": [cell(4, "print(4)")]}, {"content": [cell(5, "context.rewind('1.1', 'all')")]},
                   {"content": [text("done")]}, {"content": [cell(6, "context.rewind('1.1', 'more')")]},
                   {"content": [text("done")]})
    agent.submit("first question")
    agent.observer = lambda kind, data: kind == "tool_end" and agent.meta["turn"] == 5 and agent.cancel()
    with pytest.raises(Cancelled):
        agent.submit("second question")
    agent.provider.close()
    agent = open_agent(offline)                         # also after a restart
    assert agent.submit("third question") == ("replied", "done")
    said = heard(offline.requests[6])
    assert [line for line in said if "question" in line and "harness" not in line] == [
        "user: first question", "user: second question", "user: third question"]
    agent.submit("fourth question")                     # those have been answered now
    said = heard(offline.requests[8])
    assert "user: fourth question" in said and "user: third question" not in said


LOST = "[harness] Nothing was rewound: the turn ended before that could be done."


def test_a_rewind_that_a_stop_prevents_is_reported_once(either, open_agent):
    agent = opened(open_agent, either)
    both = [cell(2, "context.rewind('1.1', 'lost notes')"), cell(3, "print('beside')")]
    either.script({"content": [cell(1, "print(1)")]}, {"content": both}, {"content": [text("done")]},
                  {"content": [text("done again")]})
    agent.observer = lambda kind, data: kind == "tool_end" and agent.meta["turn"] == 2 and agent.cancel()
    with pytest.raises(Cancelled):
        agent.submit("first question")
    agent.observer = None
    assert agent.submit("second question") == ("replied", "done")
    said = "".join(heard(either.requests[2]))
    assert said.count(LOST) == 1 and "[tool 1.1]" in said
    assert said.index("the user interrupted your previous turn") < said.index(LOST) < said.index("second question")
    assert not any("rewound_to" in edit for edit in edits(agent))
    agent.submit("third question")
    assert "".join(heard(either.requests[3])).count(LOST) == 1


def test_a_stop_can_prevent_a_trim_and_a_rewind(offline, open_agent):
    agent = opened(open_agent, offline)
    calls = [cell(2, "context.remove('1.1'); context.save(); context.rewind(0, 'n')"), cell(3, "print('beside')")]
    offline.script({"content": [cell(1, "print(1)")]}, {"content": calls}, {"content": [text("done")]})
    agent.observer = lambda kind, data: kind == "tool_end" and agent.meta["turn"] == 2 and agent.cancel()
    with pytest.raises(Cancelled):
        agent.submit("first question")
    agent.observer = None
    agent.submit("second question")
    said = "".join(heard(offline.requests[2]))
    assert said.count(LOST) == said.count("[harness] Your last trim was not applied: the turn ended before") == 1


@pytest.mark.parametrize("ending", ["", "; 1 / 0"])
def test_a_stop_after_a_rewind_was_settled_does_not_report_it_as_lost(offline, open_agent, monkeypatch, ending):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [cell(2, "context.rewind('1.1', 'n')" + ending)]},
                   {"content": [text("done")]})
    load = agent.load_transcript_if_edited

    def stopped(when="before the call"):
        load(when)
        if when == "mid-turn" and agent.meta["turn"] == 2:
            raise KeyboardInterrupt             # before the transcript is saved without the request
    monkeypatch.setattr(agent, "load_transcript_if_edited", stopped)
    with pytest.raises(KeyboardInterrupt):
        agent.submit("first question")
    assert agent.submit("second question") == ("replied", "done")
    said = "".join(heard(offline.requests[2]))
    assert LOST not in said and ("Nothing was rewound: the call" if ending else "You rewound the conversation") in said


@pytest.mark.parametrize("content", [None, "{", "[]", '{"items": []}'])
def test_a_stop_does_not_need_a_readable_transcript(offline, open_agent, content):
    agent = opened(open_agent, offline)
    path = agent.h / "transcript.json"
    path.unlink(missing_ok=True)
    if content is not None:
        path.write_text(content)
    agent.interrupted()
    assert agent.notes == ["[harness] the user interrupted your previous turn."] and path.exists()


def test_a_request_that_was_shortened_during_the_turn_is_still_repeated(offline, open_agent):
    agent = opened(open_agent, offline)
    edit = ("import json, pathlib; p = pathlib.Path(%r); d = json.loads(p.read_text()); "
            "asked, = [i for i in d['items'] if 'second' in str(i['content'])]; "
            "asked['content'][0]['text'] = 'short question'; p.write_text(json.dumps(d))"
            % str(agent.h / "transcript.json"))
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [text("First done")]},
                   {"content": [cell(2, "print(2)")]}, {"content": [cell(3, edit)]},
                   {"content": [cell(4, "context.rewind('1.1', 'notes')")]}, {"content": [text("done")]})
    agent.submit("first question")
    agent.submit("second question " + "x" * 500)
    said = heard(offline.requests[5])
    at = next(i for i, line in enumerate(said) if "Your notes:\nnotes" in line)
    assert said[at + 1] == "user: short question"


def test_a_rewind_from_an_earlier_turn_is_refused(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [cell(2, "print(2)")]},
                   {"content": [cell(3, "print(3)")]}, {"content": [text("done")]})

    def late(kind, data):               # as a call does that went on in the background
        if kind == "tool_end" and agent.meta["turn"] == 3:
            data = json.loads((agent.h / "transcript.json").read_text())
            data["_context_rewind"] = {"ref": "2.1", "to": "1.1", "notes": "n", "kept": ""}
            (agent.h / "transcript.json").write_text(json.dumps(data))
    agent.observer = late
    assert agent.submit("question") == ("replied", "done")
    said = "".join(heard(offline.requests[3]))
    assert "Nothing was rewound: there is no result of 2.1." in said and "[tool 2.1]" in said


def test_kept_lines_are_those_the_model_sees(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [cell(2, "print('a\\fb\\u2028c\\nd\\ne')")]},
                   {"content": [cell(3, "context.rewind('1.1', 'n', keep=('2.1', 2, 2))")]}, {"content": [text("ok")]})
    agent.submit("question")
    assert any(line.endswith("Copy of 2.1, lines 2-2:\nd") for line in heard(offline.requests[3]))


def test_a_context_that_shrinks_a_little_is_not_asked_about_again(offline, open_agent):
    agent = opened(open_agent, offline)
    for context, expected in ((10_000, 0), (131_000, 1), (109_000, 1), (131_000, 1), (40_000, 0)):
        agent._measure_growth(context)
        agent._rewind_question("after_call")
        assert agent.meta["growth"].get("after_call", 0) == expected


def test_the_prompt_explains_rewinding_only_to_claude_code(offline, open_agent):
    general = session.PROMPT.read_text()
    assert all(general.count(line) == 1 for line in context_edit.REWIND_SECTION)
    agent = opened(open_agent, offline)
    guided = agent.prompt
    assert "context.rewind(" in guided and "trim" not in guided.lower() and "transcript.json" not in guided
    assert "the user's own /rewind, undo" in agent.tools[0]["description"]
    assert "{" not in guided and str(agent.out_dir) in guided and "\nAfter each turn the framework" in guided
    assert f"further {context_edit.REWIND_QUESTION_TOKENS:,}\n" in guided
    agent.cfg["context_rewind"] = False
    agent.load_prompt()
    assert "beginTrim" in agent.prompt and "context.rewind(" not in agent.prompt
    assert "own /rewind" not in json.dumps(agent.tools)
    agent.cfg["context_rewind"] = True
    agent.switch_api("claude-opus-5-5", providers.ANTHROPIC)
    assert "beginTrim" in agent.prompt and "context.rewind(" not in agent.prompt
    agent.switch_api("claude-opus-5-6", providers.CLAUDE)
    assert agent.prompt == guided


def test_the_setting_of_the_person_reaches_new_sessions(tmp_path, isolated_home):
    assert "context_rewind" not in session.new_config(tmp_path, interactive=True, settings={})
    assert session.new_config(tmp_path, interactive=True, settings={"context_rewind": False})["context_rewind"] is False


@pytest.mark.parametrize("model, copied, written", [
    ("claude-opus-5-6", 40, 140), ("claude-sonnet-5-6", 40, 140), ("claude-fable-5-2", 80, 280),
    ("claude-haiku-5-5", 20, 70), ("claude-unheard-of", 40, 140)])
def test_the_prompt_has_the_costs_of_the_model(offline, open_agent, model, copied, written):
    agent = opened(open_agent, offline, model=model, pricing_per_token=None)
    said = " ".join(agent.prompt.split())
    assert (f"Copying a token costs {copied} reads, writing one {written}, and fetching it again {copied} plus a new "
            "call.") in said
    assert "To keep earlier notes, name a turn with a result after them and write only what is new." in said


def test_a_session_with_bash_only_can_rewind(either, open_agent):
    agent = open_agent(either)
    assert "python3 \"$FREEHAND_CONTEXT\" <<'PY'\ncontext.rewind(12, " in agent.prompt and "trim" not in agent.prompt
    code = "python3 \"$FREEHAND_CONTEXT\" <<'PY'\ncontext.rewind(1, 'my notes', keep='2.1')\nPY"
    either.script(*({"content": [tool_use("mcp__freehand__bash", number, command=command)]}
                    for number, command in enumerate(("echo one", "echo two", code), 1)), {"content": [text("done")]})
    assert agent.submit("question") == ("replied", "done")
    said = "".join(heard(either.requests[3]))
    assert "Your notes:\nmy notes" in said and "Copy of 2.1:\ntwo" in said and "FREEHAND_CONTEXT" not in said


def test_the_size_after_a_rewind_includes_the_prompt_and_the_tools(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script({"content": [cell(1, "print('x' * 9000)")], "usage": {"cache_read_input_tokens": 20_000}},
                   {"content": [cell(2, "context.rewind(0, 'notes')")], "usage": {"cache_read_input_tokens": 23_000}},
                   {"content": [text("done")]})
    agent.submit("question")
    fixed = compaction.estimate([agent.prompt, agent.tools])
    assert fixed < edits(agent)[0]["tokens_after_est"] < 23_000


QUESTION = "would keeping the history or rewinding cost less over the work ahead?"


def asked(agent):
    """The questions whether to rewind that are in the conversation."""
    return [said for said in map(compaction.text, (item["content"] for item in agent.items)) if QUESTION in said]


def test_claude_is_asked_once_for_every_further_100000_tokens(either, open_agent):
    agent = opened(open_agent, either)
    either.script(sized(10_000, cell(1, "1")), sized(109_999, cell(2, "2")), sized(110_000, cell(3, "3")),
                  sized(150_000, cell(4, "4")), sized(190_000, text("First done")),
                  sized(200_000, text("Second done")), sized(215_000, text("Third done")),
                  sized(216_000, cell(5, "5")), sized(320_000, text("Fourth done")))
    agent.submit("first")
    line, = asked(agent)
    assert re.search(r"\[harness\] turn 3 \| context 110,000 .* min elapsed \| 100,000 tokens added over 2 turns", line)
    assert "Given what is left to do" in line
    agent.submit("second")
    note = asked(agent)[1]
    assert note.startswith("[harness] New request. 180,000 tokens added over 4 turns since the start or your last ")
    assert "Given what this request needs" in note
    assert compaction.text(agent.items[agent.items.index(next(i for i in agent.items if compaction.text(
        i["content"]) == note)) - 1]["content"]) == "second"
    assert note in "".join(map(str, either.requests[5]["messages"]))
    agent.submit("third")
    assert len(asked(agent)) == 2                       # the last request had 190,000, and nobody hears after a reply
    agent.submit("fourth")
    assert ["New request. 205,000" in said or "206,000 tokens added" in said for said in asked(agent)[2:]] == [True] * 2


def test_a_rewind_takes_the_question_with_it(either, open_agent):
    agent = opened(open_agent, either)
    either.script(sized(10_000, cell(1, "1")), sized(130_000, text("First done")),
                  sized(131_000, cell(2, "context.rewind(1, 'notes')")), sized(11_000, text("Second done")))
    agent.submit("first")
    agent.submit("second")
    assert "[harness] New request. 120,000 tokens added over 1 turns" in str(either.requests[2]["messages"])
    said = str(either.requests[3]["messages"])
    assert "repeated:" in said and "second" in said and QUESTION not in said and not asked(agent)


def test_a_rewind_starts_the_count_again_also_after_a_restart(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script(sized(10_000, cell(1, "1")), sized(120_000, cell(2, "context.rewind(0, 'notes')")),
                   sized(12_000, cell(3, "3")), sized(111_999, text("First done")),
                   sized(111_999, cell(4, "4")), sized(112_000, cell(5, "5")), sized(113_000, text("Second done")))
    agent.submit("first")
    assert not asked(agent) and agent.meta["growth"]["tokens"] == 99_999
    agent.provider.close()
    agent = opened(open_agent, offline)
    agent.submit("second")
    question, = asked(agent)
    assert "| 100,000 tokens added over 3 turns since" in question


def test_the_question_does_not_need_the_status_line(offline, open_agent):
    agent = opened(open_agent, offline, status_line=False)
    offline.script(sized(10_000, cell(1, "1")), sized(110_000, cell(2, "2")), sized(120_000, text("done")))
    agent.submit("first")
    assert [said.split(" over ")[0] for said in asked(agent)] == ["[harness] 100,000 tokens added"]


def test_sessions_that_trim_are_not_asked(offline, open_agent):
    agent = opened(open_agent, offline, context_rewind=False)
    offline.script(sized(10_000, cell(1, "1")), sized(110_000, cell(2, "2")), sized(120_000, text("done")),
                   sized(130_000, text("done")))
    agent.submit("first")
    agent.submit("second")
    assert not asked(agent)


def test_going_back_does_not_leave_a_question_about_what_is_gone(offline, open_agent):
    agent, records = opened(open_agent, offline), []
    offline.script(sized(10_000, text("First done")), sized(150_000, text("Second done")),
                   sized(11_000, cell(1, "1")), sized(9_000, cell(2, "2")), sized(109_000, cell(3, "3")),
                   sized(110_000, text("Third done")))
    ask(agent, records, "first")
    ask(agent, records, "second")
    session.rewind_conversation(agent, records[1], back(agent, records, 1), 1)
    ask(agent, records, "third")
    question, = asked(agent)                            # counted from 9,000, the smallest it was
    assert "context 109,000" in question and "| 100,000 tokens added over 1 turns" in question


def test_going_back_past_a_rewind_counts_as_before_it(offline, open_agent):
    agent, records = opened(open_agent, offline), []
    offline.script(sized(10_000, cell(1, "1")), sized(90_000, text("First done")),
                   sized(95_000, cell(2, "context.rewind(0, 'notes')")), sized(12_000, text("Second done")),
                   sized(96_000, cell(3, "3")), sized(110_000, cell(4, "4")), sized(111_000, text("Third done")))
    ask(agent, records, "first")
    ask(agent, records, "second")
    session.rewind_conversation(agent, records[1], back(agent, records, 1), 1)
    ask(agent, records, "third")
    question, = asked(agent)
    assert "| 100,000 tokens added over 3 turns" in question    # not the two that were taken back


def test_a_prompt_without_the_guide_is_not_asked(offline, open_agent):
    agent = opened(open_agent, offline)
    (agent.h / "prompt.md").write_text("Work well.\n")
    agent.load_prompt()
    offline.script(sized(10_000, cell(1, "1")), sized(130_000, cell(2, "2")), sized(131_000, text("done")))
    agent.submit("first")
    assert not asked(agent)


def test_a_question_is_not_repeated_after_a_crash(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script(sized(10_000, text("First done")), sized(120_000, text("Second done")), sized(121_000, text("ok")))
    agent.submit("first")
    agent.submit("second")

    def killed(*args, **options):
        raise SystemExit
    agent.run_turn = killed
    with pytest.raises(SystemExit):
        agent.submit("third")
    agent.provider.close()
    agent = opened(open_agent, offline)
    agent.submit("go on")
    assert len(asked(agent)) == 1


def test_a_rewind_that_the_api_rejects_leaves_the_count_as_it_was(offline, open_agent):
    agent = opened(open_agent, offline)
    offline.script(sized(10_000, cell(1, "1")), sized(60_000, cell(2, "context.rewind(0, 'notes')")),
                   {"error": [400, "messages.3: invalid"]}, sized(61_000, cell(3, "3")), sized(111_000, cell(4, "4")),
                   sized(112_000, text("done")))
    assert agent.submit("first") == ("replied", "done")
    question, = asked(agent)
    assert "| 101,000 tokens added" in question


def test_without_the_setting_a_rewind_is_refused(offline, open_agent):
    agent = opened(open_agent, offline, context_rewind=False)
    offline.script({"content": [cell(1, "print(1)")]}, {"content": [cell(2, "context.rewind(0, 'n')")]},
                   {"content": [text("done")]})
    agent.submit("question")
    assert "not available in this session" in "".join(heard(offline.requests[2])) and len(transcript(agent.h)) > 6
