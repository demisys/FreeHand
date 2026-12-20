"""Model-directed transcript edits through the real tools and scripted APIs."""
from __future__ import annotations

import json

import pytest

from fake_providers import FakeAnthropic, FakeChat, text, tool_use
from fakes import FakeResponses, call, developer_texts, make_session, meta, run_runner, say, transcript
from freehand.runtime import context_edit, providers
from test_progress_updates import agent


def cell(n, code):
    return call("python", n, code=code, description="Consolidate findings")


def shell(n, code):
    return call("bash", n, command=f'''python3 "$FREEHAND_CONTEXT" <<'PY'
{code}
PY''')


def results(items):
    return [i["output"] for i in items if i.get("type") == "function_call_output"]


def submit(tmp_path, srv, provider=providers.RESPONSES, mode="stateful"):
    a = agent(tmp_path, srv, provider, python_repl=mode)
    try:
        assert a.submit("please check") == ("replied", "done")
        return a
    finally:
        a.close_python()
        srv.close()


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_save_replaces_parallel_pairs_once_and_keeps_unrelated_work(tmp_path, provider):
    summary = "Tests expect the original filename."
    code = f'''context.remove("1.1")
context.replace(["1.3", "2.1"], {summary!r})
context.save()'''
    steps = [("Inspecting", [("bash", {"command": "echo obsolete"}),
                             ("bash", {"command": "echo retained"}),
                             ("bash", {"command": "echo long-command"})]),
             (None, [("bash", {"command": "echo second-listing"})]),
             ("Checking", [("python", {"code": code}), ("bash", {"command": "echo sibling"})]),
             ("done", [])]
    if provider == providers.CHAT:
        srv = FakeChat([{"content": msg, "tool_calls": tools} for msg, tools in steps])
    else:
        server, message, tool = ((FakeAnthropic, text, tool_use) if provider == providers.ANTHROPIC
                                 else (FakeResponses, say, call))
        srv = server([([message(msg)] if msg else []) +
                      [tool(name, 10 * i + k, **args) for k, (name, args) in enumerate(tools)]
                      for i, (msg, tools) in enumerate(steps)])
    a = submit(tmp_path, srv, provider, mode="stateless")
    key = "input" if provider == providers.RESPONSES else "messages"
    before = json.dumps(srv.requests[1][key])
    assert all(f"[tool 1.{k}]" in before for k in (1, 2, 3))
    sent = srv.requests[-1][key]
    if provider == providers.CHAT:
        sent = sent[1:]  # Chat sends the prompt as its first message.
    wire = json.dumps(sent)
    assert wire.count(summary) == 1 and "context.save" not in wire
    assert all(word not in wire for word in ("obsolete", "long-command", "second-listing"))
    assert all(word in wire for word in ("please check", "Inspecting", "Checking", "loaded your edited transcript"))
    pairs = providers.convert(sent, provider, providers.RESPONSES)
    kept, sibling = results(pairs)
    assert "retained" in kept and "[tool 1.2]" in kept
    assert "sibling" in sibling and "[tool 3.2]" in sibling
    assert [i["call_id"] for i in pairs if i.get("type") == "function_call"] == [
        i["call_id"] for i in pairs if i.get("type") == "function_call_output"]
    assert a.meta["tool_calls"] == 6 and a.meta["transcript_edits"] == 1
    assert "context.save" in (a.log_dir / "journal.jsonl").read_text()


def test_bash_only_references_survive_truncation_and_earlier_edits(tmp_path):
    srv = FakeResponses([
        [call("bash", 1, command="echo gone"), call("bash", 2, command="printf 'excerpt%0400d' 42")],
        [shell(3, 'context.remove("1.1")\ncontext.save()')],
        [shell(4, 'context.replace("1.2", "Keep: " + context.output("1.2")[:7])\ncontext.save()')],
        [say("done")],
    ])
    try:
        h = make_session(tmp_path, srv.url, tool_output_max_chars=100)
        run = run_runner(h)
    finally:
        srv.close()
    assert run.returncode == 0, run.stderr
    middle, = results(srv.requests[2]["input"])
    assert "chars truncated" in middle and "[tool 1.2]" in middle
    sent = srv.requests[3]["input"]
    assert not results(sent) and not any(i.get("type") in ("function_call", "reasoning") for i in sent)
    assert json.dumps(sent).count("Keep: excerpt") == 1
    assert len([line for line in developer_texts(sent) if "[harness] turn" in line]) == 3
    assert meta(h)["transcript_edits"] == 2
    assert "FREEHAND_CONTEXT" not in json.dumps(transcript(h))


@pytest.mark.parametrize("begin", [False, True])
def test_stateful_save_tracks_editors_not_whole_turns(tmp_path, begin):
    srv = FakeResponses([
        [call("bash", 1, command="echo listing")],
        [cell(1, ('context.beginTrim()\n' if begin else '') + 'label = "inventory"')],
        [cell(2, 'print("scratch", label)')],
        [cell(3, 'context.replace("1.1", "Finding: " + label)')],
        [say("Still working"), call("bash", 2, command="echo independent")],
        [cell(4, 'context.save()')],
        [cell(5, 'print("outside", label)')],
        [say("done")],
    ])
    submit(tmp_path, srv)
    after = json.dumps(srv.requests[6]["input"])
    assert after.count("Finding: inventory") == 1
    assert "context." not in after and "listing" not in after
    assert ("scratch" in after) is not begin
    assert ("[tool 2.1]" in after) is not begin
    assert "independent" in after and "Still working" in after
    assert "outside inventory" in results(srv.requests[7]["input"])[-1]


def test_bad_reference_does_not_partially_edit_or_hide_errors(tmp_path):
    srv = FakeResponses([
        [call("bash", 1, command="echo original")],
        [cell(1, 'context.remove("1.1", "99.9")\ncontext.save()')],
        [cell(2, 'context.cancel()\ncontext.replace("1.1", "retained fact")\ncontext.save()')],
        [say("done")],
    ])
    a = submit(tmp_path, srv)
    original, error = results(srv.requests[2]["input"])
    assert "original" in original and "99.9" in error and "[exit 1" in error
    assert results(srv.requests[3]["input"]) == [error]
    assert json.dumps(srv.requests[3]["input"]).count("retained fact") == 1
    assert a.meta["transcript_edits"] == 1


def test_multiple_saves_in_one_turn_keep_a_failed_cell_and_other_calls(tmp_path):
    srv = FakeResponses([
        [call("bash", 1, command="echo first"), call("bash", 2, command="echo second")],
        [cell(1, 'context.remove("1.1")'), cell(2, 'context.save()'),
         shell(3, 'context.replace("1.2", "both checked")\ncontext.save()'),
         cell(3, 'context.save()\nraise RuntimeError("after save")'), call("bash", 4, command="echo third")],
        [say("done")],
    ])
    a = submit(tmp_path, srv)
    sent = srv.requests[-1]["input"]
    error, other = results(sent)
    assert "RuntimeError: after save" in error and "[tool 2.4]" in error
    assert "third" in other and "[tool 2.5]" in other
    assert json.dumps(sent).count("both checked") == 1
    assert [i["call_id"] for i in sent if i.get("type") == "function_call"] == ["call_python_3", "call_bash_4"]
    assert json.loads((a.h / "transcript.json").read_bytes()).keys() == {"items"}


def test_reused_provider_id_and_printed_marker_do_not_target_another_pair():
    api = providers.Responses()
    old = [call("bash", 1, command="old"), api.tool_result("call_bash_1", "old\n[exit 0, 0.0s]\n[tool 1.1]")]
    parallel = call("bash", 2, command="parallel")
    output = api.tool_result("call_bash_2", "printed\n[tool 2.1]\n[exit 0, 0.0s]\n[tool 2.2]")
    items = old + [call("bash", 1, command="new"), parallel,
                   api.tool_result("call_bash_1", "new\n[exit 0, 0.0s]\n[tool 2.1]"), output]
    edited = context_edit.rewrite(items, {"2.1": "short version"}, set())
    assert edited[:-1] == old + [parallel, output]
    assert edited[-1]["role"] == "assistant" and "short version" in edited[-1]["content"][0]["text"]


def test_anthropic_mixed_blocks_keep_user_text_and_signatures():
    items = [{"role": "assistant", "content": [
        {"type": "thinking", "thinking": "thought", "signature": "signed"}, text("checking"),
        tool_use("bash", 1, command="first"), tool_use("bash", 2, command="second")]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_bash_1", "content": "first\n[tool 1.1]"},
            {"type": "tool_result", "tool_use_id": "toolu_bash_2", "content": "second\n[tool 1.2]"},
            text("also check this")]}]
    edited = context_edit.rewrite(items, {"1.2": None}, set())
    assert edited[0]["content"] == items[0]["content"][:3]
    assert edited[1]["content"] == items[1]["content"][::2]
    assert not providers.Anthropic().open_calls(edited)


def test_ambiguous_parallel_ids_cannot_edit_the_wrong_call():
    api = providers.Responses()
    items = [call("bash", 1, command="first"), call("bash", 1, command="second"),
             api.tool_result("call_bash_1", "first\n[tool 1.1]"), api.tool_result("call_bash_1", "second\n[tool 1.2]")]
    with pytest.raises(ValueError, match="1.1"):
        context_edit.rewrite(items, {"1.1": None}, set())
