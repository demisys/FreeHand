"""Model-directed transcript edits through the real tools and scripted APIs."""
from __future__ import annotations

import json
import sys
from unittest.mock import Mock

import pytest

from fake_providers import FakeAnthropic, FakeChat, text, tool_use
from fakes import FakeResponses, call, custom, developer_texts, make_session, meta, run_runner, say, transcript
from freehand.runtime import context_edit, providers
from freehand.runtime.agent import image_part
from test_progress_updates import agent


def cell(n, code):
    return call("python", n, code=code, description="Consolidate findings")


def shell(n, code):
    return call("bash", n, command=f'''python3 "$FREEHAND_CONTEXT" <<'PY'
{code}
PY''')


def results(items):
    return [i["output"] for i in items if i.get("type") == "function_call_output"]


def reasoning(items):
    return [i["encrypted_content"] for i in items if i.get("type") == "reasoning"]


def submit(tmp_path, srv, provider=providers.RESPONSES, mode="stateful"):
    a = agent(tmp_path, srv, provider, python_repl=mode)
    try:
        assert a.submit("please check") == ("replied", "done")
        return a
    finally:
        a.close_python()
        srv.close()


def scripted(provider, steps):
    if provider == providers.CHAT:
        return FakeChat([{"content": msg, "tool_calls": tools} for msg, tools in steps])
    server, message, tool = ((FakeAnthropic, text, tool_use) if provider == providers.ANTHROPIC
                             else (FakeResponses, say, call))
    return server([([message(msg)] if msg else []) +
                   [tool(name, 10 * i + k, **args) for k, (name, args) in enumerate(tools)]
                   for i, (msg, tools) in enumerate(steps)])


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
    srv = scripted(provider, steps)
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


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC, providers.COPILOT])
def test_inventory_lists_only_saved_pairs_in_result_order(tmp_path, monkeypatch, provider):
    monkeypatch.setenv("FREEHAND_SESSION", str(tmp_path))
    editor = context_edit.Context()
    editor._start_cell("5.1")
    api = providers.Responses()
    first = "αβγ\n[tool 9.1]\n[exit 0, 0.1s]"
    second = "z"
    items = [call("bash", 1, command="echo text"), custom(2, "print('z')"),
             api.tool_result("call_2", second + "\n[tool 3.2]", custom=True),
             api.tool_result("call_bash_1", first + "\n[tool 3.1]"),
             say("Not a result\n[tool 4.1]")]
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps({"items": providers.convert(items, providers.RESPONSES, provider)}))
    before = path.read_bytes()
    editor.beginTrim()
    editor.replace("3.1", "checked")
    read = Mock(wraps=editor._read)
    monkeypatch.setattr(editor, "_read", read)
    assert editor.inventory() == [("3.2", len(second)), ("3.1", len(first))]
    assert read.call_count == 1
    assert editor.inventory(preview=2) == [("3.2", 1, "z"), ("3.1", len(first), "αβ")]
    assert read.call_count == 2
    with pytest.raises(ValueError, match="preview"):
        editor.inventory(preview=-1)
    assert path.read_bytes() == before
    editor.save()
    assert editor.inventory() == [("3.2", len(editor.output("3.2")))]
    assert "checked" in path.read_text()


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_range_trim_in_one_cell_preserves_parallel_pairs_and_copies_lines(tmp_path, provider):
    code = '''context.beginTrim()
context.replace("1-2", "Checked both.", keep=["1.2", ("2.1", 2, 3)])
context.save()'''
    steps = [("Inspecting", [("bash", {"command": "echo obsolete"}), ("bash", {"command": "echo retained"})]),
             ("Checking", [("bash", {"command": r"printf 'first\nsecond  \nthird\nfourth\n'"})]),
             (None, [("python", {"code": code})]),
             ("done", [])]
    srv = scripted(provider, steps)
    submit(tmp_path, srv, provider, mode="stateless")
    sent = srv.requests[-1]["input" if provider == providers.RESPONSES else "messages"]
    if provider == providers.CHAT:
        sent = sent[1:]
    wire = json.dumps(sent)
    assert all(word not in wire for word in ("obsolete", "fourth", "context.save", "[tool 2.1]"))
    assert all(word in wire for word in ("please check", "Inspecting", "Checking"))
    assert wire.count("Checked both.") == 1 and r"Copy of 2.1, lines 2-3:\nsecond  \nthird" in wire
    pairs = providers.convert(sent, provider, providers.RESPONSES)
    kept, = results(pairs)
    assert "retained" in kept and "[tool 1.2]" in kept
    assert len([i for i in pairs if i.get("type") == "function_call"]) == 1
    if provider == providers.RESPONSES:
        assert reasoning(sent) == ["enc0"]  # Only the first turn's reasoning precedes the first edit.


@pytest.fixture()
def range_trim(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_SESSION", str(tmp_path))
    editor = context_edit.Context()
    editor._start_cell("9.1")
    api = providers.Responses()
    items = []
    for k, ref in enumerate(("1.1", "3.1", "3.2", "6.1", "8.1")):
        items += [custom(k, "print(1)"), api.tool_result(f"call_{k}", f"a\nb\n[tool {ref}]", custom=True)]
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps({"items": items}))
    return editor, path


def test_range_trim_resolves_gaps_and_open_end_at_staging_not_save(range_trim):
    editor, path = range_trim
    editor.beginTrim()
    editor.replace(["1.1", "2-4", "7-"], "done", keep="3.1")
    items = json.loads(path.read_bytes())["items"]
    items += [call("bash", 9, command="new"), providers.Responses().tool_result("call_bash_9", "new\n[tool 9.2]")]
    path.write_text(json.dumps({"items": items}))
    editor._start_cell("10.1")
    editor.save()
    assert [ref for ref, _ in editor.inventory()] == ["3.1", "6.1", "9.2"]
    assert path.read_text().count("[Tool summary] done") == 1
    editor.remove("3-3", "5-6", keep=("3.1", 2, 2))
    editor.save()
    assert editor.inventory() == [("9.2", 3)]
    assert r"Copy of 3.1, lines 2-2:\nb" in path.read_text()


@pytest.mark.parametrize("refs,keep", [
    (["0-3"], []), (["4-3"], []), (["1--3"], []), (["1-3", "4-5"], []), (["10-"], []),
    (["1-3", "3-"], []), (["1-3", "3.1"], ["3.1"]), (["1-3"], ["6.1"]), (["1-3"], ["2.1"]),
    (["1-3"], ["3.1", "3.1"]), (["1-3"], ["1.1", "3.1", "3.2"]), (["1-3"], ["1.1.1"]),
    (["1-3"], [("1.1", 2, 1)]), (["1-3"], [("1.1", 1, 3)]), (["1-3"], [("1.1", 1)]),
    (["1-3"], [("1.1", 0, 2)]), (["1-3"], [("1.1", True, 2)]),
    (["1-"], 0), (["1-"], False), (["1-"], None),
])
def test_invalid_range_trim_is_atomic(range_trim, refs, keep):
    editor, path = range_trim
    before = path.read_bytes()
    with pytest.raises(ValueError):
        editor.remove(*refs, keep=keep)
        editor.save()
    assert path.read_bytes() == before
    editor.cancel()
    editor.remove("1-3")
    editor.save()
    assert [ref for ref, _ in editor.inventory()] == ["6.1", "8.1"]


@pytest.mark.parametrize("turn", ["3", 3])
def test_bare_turn_rejected_before_staging_even_among_ranges(range_trim, turn):
    editor, path = range_trim
    before = path.read_bytes()
    editor.beginTrim()
    editor.remove("8.1")
    for selection in (turn, ["1-1", turn, "6"]):
        with pytest.raises(ValueError, match=r'3\.1.*3-3'):
            editor.replace(selection, "invalid")
    with pytest.raises(ValueError, match=r'3\.1.*3-3'):
        editor.remove(turn)
    assert path.read_bytes() == before

    # Retry without cancelling. Only the earlier valid edit should still be staged.
    editor._start_cell("10.1")
    editor.beginTrim()
    editor.replace(["1-1", "3.1", "6-6"], "corrected")
    editor.save()
    assert [ref for ref, _ in editor.inventory()] == ["3.2"]
    assert path.read_text().count("[Tool summary] corrected") == 1


def test_range_trim_checks_kept_results_and_overlap_even_between_cells(range_trim):
    editor, path = range_trim
    editor.remove("1-3", keep="3.1")
    with pytest.raises(ValueError, match="twice"):
        editor.replace("3.1", "oops")
    with pytest.raises(ValueError, match="twice"):
        editor.remove("3-")
    items = json.loads(path.read_bytes())["items"]
    del items[2:4]  # Another edit dropped 3.1 before save.
    path.write_text(json.dumps({"items": items}))
    before = path.read_bytes()
    with pytest.raises(ValueError, match=r"3\.1.*still pending.*context\.cancel\(\)"):
        editor.save()
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="twice"):
        editor.remove("1.1")


def test_range_trim_from_bash_and_stateful_cells_uses_saved_refs_only(tmp_path):
    srv = FakeResponses([
        [call("bash", 1, command="echo old"), call("bash", 2, command="echo retained")],
        [shell(3, 'context.beginTrim()\ncontext.remove("1-", keep="1.2")\ncontext.save()')],
        [cell(4, 'context.beginTrim()\ncontext.replace("1-", "found it")')],
        [call("bash", 5, command="echo intervening")],
        [cell(6, 'context.save()')],
        [say("done")],
    ])
    submit(tmp_path, srv)
    kept, = results(srv.requests[2]["input"])
    assert "retained" in kept
    last = srv.requests[-1]["input"]
    new, = results(last)
    assert "[tool 4.1]" in new and "intervening" in new
    assert json.dumps(last).count("[Tool summary] found it") == 1


def test_range_trim_keeps_views_with_whole_pairs_and_only_named_images_with_copies(range_trim):
    editor, path = range_trim
    data = json.loads(path.read_bytes())
    for ref in ("3.1.1", "3.2.1", "3.2.2"):
        info = {"ref": ref, "name": "test.png"}
        data["items"].append(providers.Responses().user([{**image_part(PNG), "_context_image": info}]))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="belong"):
        editor.replace("3-3", "test", keep="3.1", keep_images=["3.1.1"])
    editor.replace("3-3", "test", keep=["3.1", ("3.2", 1, 1)], keep_images=["3.2.2"])
    editor.save()
    assert [v["ref"] for v in editor.images()] == ["3.1.1", "3.2.2"]


def test_trimmed_source_survives_provider_switch_for_tracebacks_and_inspect(tmp_path):
    line = "return 1 / n  # original definition"
    source = f"def divide(n):\n    {line}\n"
    srv = FakeResponses([
        [cell(1, source)],
        [cell(2, 'context.beginTrim()\ncontext.remove("1.1")\ncontext.save()')],
        [say("ready")],
    ])
    chat = FakeChat([
        {"tool_calls": [("python", {"code": "divide(0)"})]},
        {"tool_calls": [("python", {"code": "import inspect\nprint(inspect.getsource(divide))"})]},
        {"content": "done"},
    ])
    a = agent(tmp_path, srv, python_repl="stateful")
    try:
        assert a.submit("define and trim") == ("replied", "ready")
        assert line not in json.dumps(srv.requests[-1]["input"])
        a.switch_api("fake", providers.CHAT, api_base=chat.url, auth="none")
        assert a.submit("check") == ("replied", "done")
    finally:
        a.close_python()
        srv.close()
        chat.close()
    before, failed, inspected = [r["messages"] for r in chat.requests]
    assert line not in json.dumps(before)
    error, = [m["content"] for m in failed if m["role"] == "tool"]
    assert "ZeroDivisionError" in error and line in error
    assert source in [m["content"] for m in inspected if m["role"] == "tool"][-1]


def test_trim_drops_reasoning_from_later_calls_and_the_editing_turn(tmp_path):
    srv = FakeResponses([
        [cell(1, "x = 40")],
        [cell(2, 'print("long listing")')],
        [say("Checked the listing"), cell(3, "print(x + 1)")],
        [say("Keeping the finding"), cell(4, 'context.replace("2.1", "Found it")\ncontext.save()'),
         cell(5, "print(x + 2)")],
        [cell(6, "print(x + 3)")],
        [say("done")],
    ])
    a = submit(tmp_path, srv)
    before, after, next_call = [req["input"] for req in srv.requests[3:]]
    assert reasoning(before) == ["enc0", "enc1", "enc2"]
    assert reasoning(after) == ["enc0"]
    assert reasoning(next_call) == ["enc0", "enc4"]
    assert reasoning(transcript(a.h)) == ["enc0", "enc4", "enc5"]
    assert [output.splitlines()[0] for output in results(after)[1:]] == ["41", "42"]
    assert [i["content"][0]["text"] for i in after if i.get("role") == "assistant"] == [
        "[Tool summary] Found it", "Checked the listing", "Keeping the finding"]


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("edit", ["replace", "append", "reformat"])
def test_direct_edit_keeps_reasoning_in_the_unchanged_prefix(tmp_path, edit, resume):
    srv = FakeResponses([[say("first")], [say("second")], [say("done")]])
    a = agent(tmp_path, srv)
    try:
        assert a.submit("one") == ("replied", "first")
        assert a.submit("two") == ("replied", "second")
        items = transcript(a.h)
        if edit == "replace":
            items[2]["content"][0]["text"] = "revised"
        elif edit == "append":
            items.append(a.provider.note("additional context"))
        (a.h / "transcript.json").write_text(json.dumps({"items": items}, sort_keys=True))
        if resume:
            assert a.start()
        assert a.submit("three") == ("replied", "done")
    finally:
        srv.close()
    sent = srv.requests[-1]["input"]
    assert reasoning(sent) == (["enc0"] if edit == "replace" else ["enc0", "enc1"])
    assert sent[2]["content"] == items[2]["content"]
    assert ("additional context" in developer_texts(sent)) == (edit == "append")


def test_bash_only_references_survive_truncation_and_earlier_edits(tmp_path):
    srv = FakeResponses([
        [call("bash", 1, command="echo gone"), call("bash", 2, command="printf 'excerpt%0400d' 42")],
        [shell(3, 'context.remove("1.1")\ncontext.save()')],
        [shell(4, '''(ref, size, start), = context.inventory(preview=7)
assert ref == "1.2" and size == len(context.output(ref))
context.replace(ref, "Keep: " + start)
context.save()''')],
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
    statuses = [line for line in developer_texts(sent) if "[harness] turn" in line]
    assert len(statuses) == 1 and statuses[0].startswith("[harness] turn 3 |")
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
    assert "still pending" in error and "context.cancel()" in error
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


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
@pytest.mark.parametrize("beside", [True, False])
def test_a_trim_that_a_stop_prevents_is_reported_once(tmp_path, provider, beside):
    lost = "[harness] Your last trim was not applied: the turn ended before that could be done."
    trim = [("python", {"code": 'context.remove("1.1")\ncontext.save()'})]
    srv = scripted(provider, [(None, [("bash", {"command": "echo obsolete"})]),
                              (None, trim + [("bash", {"command": "echo beside"})] * beside),
                              ("done", []), ("done again", [])])
    key = "input" if provider == providers.RESPONSES else "messages"
    a = agent(tmp_path, srv, provider, python_repl="stateless")
    a.observer = lambda kind, data: kind == "tool_end" and a.meta["turn"] == 2 and a.cancel()
    try:
        with pytest.raises(sys.modules[type(a).__module__].Cancelled):
            a.submit("trim")
        a.observer = None
        a.submit("go on")
        a.submit("and on")
    finally:
        a.close_python()
        srv.close()
    for request in srv.requests[2:]:
        sent = json.dumps(request[key])
        # Without a second call to stop at, the trim is applied before the turn ends.
        assert sent.count(lost) == beside and ("[tool 1.1]" in sent) == beside
        assert "the user interrupted your previous turn" in sent and "Nothing was rewound" not in sent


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


PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (120).to_bytes(4, "big") + (80).to_bytes(4, "big")


def images(items):
    return [p for i in items if isinstance(i.get("content"), list) for p in i["content"]
            if p.get("type") in ("input_image", "image", "image_url")]


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_view_owns_only_its_images_across_parallel_calls_and_trims(tmp_path, provider):
    steps = [
        (None, [("python", {"code": 'context.view("before.png", "after.png")\ncontext.view("before.png")'}),
                ("python", {"code": 'context.view("before.png")'}), ("bash", {"command": "rm *.png"})]),
        (None, [("python", {"code": 'context.beginTrim()\ncontext.remove("1.1.1", "1.2")\ncontext.save()'})]),
        (None, [("python", {"code": 'context.images()'})]),
        (None, [("python", {"code": 'context.replace(["1.1", "1.3"], "fixed", keep_images=["1.1.2"])\n'
                                    'context.save()'})]),
        (None, [("python", {"code": 'context.remove("1.1.2")\ncontext.save()'})]),
        ("done", []),
    ]
    srv = scripted(provider, steps)
    a = agent(tmp_path, srv, provider, python_repl="stateless")
    (tmp_path / "work" / "before.png").write_bytes(PNG)
    (tmp_path / "work" / "after.png").write_bytes(PNG + b"after")
    try:
        # A person's message can have both identical bytes and the exact same text as an agent view.
        assert a.submit("[image 1.1.1] before.png", [image_part(PNG)]) == ("replied", "done")
    finally:
        a.close_python()
        srv.close()
    key = "input" if provider == providers.RESPONSES else "messages"
    sent = [r[key] for r in srv.requests]
    assert [len(images(items)) for items in sent] == [1, 5, 3, 3, 2, 1]
    if provider == providers.RESPONSES:
        assert reasoning(sent[1]) == ["enc0"]  # view() adds its images after this turn's output.
    assert "_context_image" not in json.dumps(sent)
    # Anthropic adds a cache breakpoint to the last block of some messages on the wire.
    for items in sent:
        attachment = images(items)[0].copy()
        attachment.pop("cache_control", None)
        assert attachment == images(sent[0])[0]
    native = {providers.RESPONSES: "input_image", providers.ANTHROPIC: "image", providers.CHAT: "image_url"}
    assert {p["type"] for p in images(sent[1])} == {native[provider]}
    before, partial, _, kept, final = [json.dumps(items) for items in sent[1:]]
    assert before.index("[tool 1.3]") < before.index("[image 1.1.2] after.png") < before.index("[image 1.2.1]")
    assert "[tool 1.1]" in partial and "[tool 1.2]" not in partial and "[image 1.2.1]" not in partial
    assert partial.count("[image 1.1.1]") == 1 and "[image 1.1.3]" in partial
    pairs = providers.convert(sent[3], provider, providers.RESPONSES)
    inventory = results(pairs)[-1]
    assert "'ref': '1.1.2'" in inventory and "'name': 'after.png'" in inventory and "'ref': '1.1.3'" in inventory
    assert "'width': 120" in inventory and "'height': 80" in inventory and "base64" not in inventory
    assert "[image 1.1.2]" in kept and "[image 1.1.3]" not in kept and "[tool 1.1]" not in kept
    kept_images = images(providers.convert(sent[4], provider, providers.RESPONSES))
    assert [p["image_url"] for p in kept_images] == [image_part(data)["image_url"] for data in (PNG, PNG + b"after")]
    assert "[Tool summary] fixed" in final and "[image 1.1.2]" not in final and "[image 1.1.1]" in final
    edits = [json.loads(line) for line in (a.log_dir / "journal.jsonl").read_text().splitlines()
             if '"transcript_edit"' in line]
    assert [e["images_after"] for e in edits] == [5, 3, 2, 1]
    assert len(edits[0]["viewed"]) == 4 and all(e["viewed"] is None for e in edits[1:])


@pytest.mark.parametrize("sibling", [False, True])
def test_window_fallback_keeps_the_whole_view_batch_with_its_tool(tmp_path, sibling):
    view = cell(1, 'context.view(*(["a.png"] * 18))\nprint("z" * 1500)')
    tools = [view, call("bash", 2, command="echo sibling")] if sibling else [view]
    replies = iter([tools, [cell(3, 'context.replace("1.2", "checked")\ncontext.save()')], [say("done")]]
                   if sibling else [tools, [say("done")]])

    def respond(request):
        return next(replies) if request["tools"] else [say("checkpoint")]

    srv = FakeResponses([respond] * 6)
    a = agent(tmp_path, srv, python_repl="stateless", context_window=32768)
    (tmp_path / "work" / "a.png").write_bytes(PNG)
    try:
        assert a.submit("inspect " + "x" * 4000) == ("replied", "done")
    finally:
        a.close_python()
        srv.close()
    assert not srv.requests[1]["tools"]
    sent = srv.requests[-1]["input"]
    if sibling:
        assert "[Tool summary] checked" in json.dumps(sent)
    assert len(images(sent)) == 18
    assert any("[tool 1.1]" in output for output in results(sent)) and "[image 1.1.1]" in json.dumps(sent)


def nested_view(provider):
    info = {"ref": "8.1.1", "name": "a.png"}
    label = {"type": "input_text", "text": context_edit.image_label(info)}
    # A direct edit moved the view to another tool's result, next to an unmarked copy.
    output = [label, image_part(PNG), label, {**image_part(PNG), "_context_image": info}]
    api = providers.Responses()
    items = [call("bash", 1, command="view"), api.tool_result("call_bash_1", "ok\n[tool 8.1]"),
             call("bash", 2, command="other"), api.tool_result("call_bash_2", output)]
    return providers.convert(items, providers.RESPONSES, provider)


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.ANTHROPIC])
def test_nested_view_metadata_stays_local(tmp_path, provider):
    srv = scripted(provider, [("done", [])])
    a = agent(tmp_path, srv, provider)
    a.items = nested_view(provider)
    try:
        assert a.submit("please check") == ("replied", "done")
    finally:
        srv.close()
    sent = json.dumps(srv.requests[0])
    assert "_context_image" not in sent
    assert sent.count(image_part(PNG)["image_url"].split(",")[1]) == 2
    assert "_context_image" in json.dumps(transcript(a.h))


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.ANTHROPIC])
@pytest.mark.parametrize("target", ["8.1.1", "8.1"])
def test_nested_view_inventory_and_removal_keep_other_result_parts(tmp_path, monkeypatch, provider, target):
    monkeypatch.setenv("FREEHAND_SESSION", str(tmp_path))
    (tmp_path / "transcript.json").write_text(json.dumps({"items": nested_view(provider)}))
    editor = context_edit.Context()
    editor._start_cell("9.1")
    assert editor.images() == [{"ref": "8.1.1", "name": "a.png"}]
    editor.remove(target)
    editor.save()
    assert editor.images() == []
    items = transcript(tmp_path)
    result = items[-1]
    parts = result["output"] if provider == providers.RESPONSES else result["content"][0]["content"]
    assert len(parts) == 2 and parts[0]["text"] == "[image 8.1.1] a.png" and "_context_image" not in parts[1]
    assert ("[tool 8.1]" in json.dumps(items)) == (target == "8.1.1")
    assert not providers.get(provider).open_calls(items)


def test_later_call_can_remove_a_pending_view_without_renumbering(tmp_path):
    srv = FakeResponses([
        [cell(1, 'context.view("a.png", "a.png")'),
         cell(2, 'context.remove(context.images()[0]["ref"], "1.1.9")\ncontext.save()'),
         cell(3, 'context.cancel()\ncontext.remove(context.images()[0]["ref"])\ncontext.save()')],
        [cell(4, 'print(context.images())')],
        [say("done")],
    ])
    a = agent(tmp_path, srv, python_repl="stateful")
    (tmp_path / "work" / "a.png").write_bytes(PNG)
    try:
        assert a.submit("inspect") == ("replied", "done")
    finally:
        a.close_python()
        srv.close()
    sent = srv.requests[1]["input"]
    assert images(sent) == [image_part(PNG)]
    viewed, error = results(sent)
    assert "[tool 1.1]" in viewed and "1.1.9" in error and "[tool 1.2]" in error
    assert "[image 1.1.2]" in json.dumps(sent) and "[image 1.1.1]" not in json.dumps(sent)
    inventory = results(srv.requests[2]["input"])[-1]
    assert "'1.1.2'" in inventory and "'1.1.1'" not in inventory


def test_bash_view_is_atomic_and_trims_with_its_tool_in_copied_runtime(tmp_path):
    srv = FakeResponses([
        [shell(1, 'context.view("a.png", "bad.png")')],
        [shell(2, 'context.view("a.png")')],
        [shell(3, 'context.remove("2.1.1", "2.1.9")\ncontext.save()')],
        [shell(4, 'context.replace("2.1", "looks right")\ncontext.save()')],
        [say("done")],
    ])
    try:
        h = make_session(tmp_path, srv.url)
        (tmp_path / "work" / "a.png").write_bytes(PNG)
        (tmp_path / "work" / "bad.png").write_text("not an image")
        run = run_runner(h)
    finally:
        srv.close()
    assert run.returncode == 0, run.stderr
    bad, viewed, failed, done = [r["input"] for r in srv.requests[1:]]
    assert not images(bad) and "bad.png" in results(bad)[-1] and "[exit 1" in results(bad)[-1]
    assert images(viewed) == images(failed) == [image_part(PNG)]
    assert "2.1.9" in results(failed)[-1] and "[exit 1" in results(failed)[-1]
    assert not images(done) and "[image 2.1.1]" not in json.dumps(done)
    assert "[Tool summary] looks right" in json.dumps(done) and meta(h)["transcript_edits"] == 2


@pytest.mark.parametrize("view", [True, False], ids=["view", "summary"])
def test_rejecting_a_consecutive_edit_restores_the_last_accepted_one(tmp_path, view):
    def python(code):
        return {"tool_calls": [("python", {"code": code})]}

    if view:
        script = [python('context.view("a.png")')]
    else:
        script = [{"tool_calls": [("bash", {"command": "echo original"}), ("bash", {"command": "echo sibling"})]},
                  python('context.replace("1.2", "fact")\ncontext.save()')]
    trim = python('context.remove("1.1")\ncontext.save()')
    srv = FakeChat([*script, trim, ("error", 400, {"error": {"message": "invalid messages"}}), trim,
                    {"content": "done"}])
    a = agent(tmp_path, srv, providers.CHAT, python_repl="stateless")
    (tmp_path / "work" / "a.png").write_bytes(PNG)
    try:
        assert a.submit("inspect") == ("replied", "done")
    finally:
        a.close_python()
        srv.close()
    accepted, rejected, restored, retried = [r["messages"] for r in srv.requests[-4:]]
    assert "[tool 1.1]" in json.dumps(accepted) and "[tool 1.1]" not in json.dumps(rejected)
    assert restored[:-1] == accepted and "HTTP 400" in restored[-1]["content"]
    assert "[tool 1.1]" not in json.dumps(retried) and "Unknown" not in json.dumps(retried)
    if view:
        assert images(accepted) and not images(retried)
    else:
        assert "[Tool summary] fact" in json.dumps(retried) and "sibling" not in json.dumps(retried)


def test_view_survives_cancel_restart_provider_switch_and_rejected_trim(tmp_path):
    srv = FakeResponses([
        [cell(1, 'context.view("a.png")')],
        [cell(2, 'context.beginTrim()\ncontext.replace("1.1", "scratch", keep_images=["1.1.1"])')],
        [cell(3, 'context.cancel()\nprint(context.images())')],
        [say("done")],
    ])
    a = agent(tmp_path, srv, python_repl="stateful")
    path = tmp_path / "work" / "a.png"
    path.write_bytes(PNG)
    try:
        assert a.submit("check") == ("replied", "done")
    finally:
        a.close_python()
        srv.close()
    assert "'ref': '1.1.1'" in results(srv.requests[-1]["input"])[-1]
    assert a.meta["transcript_edits"] == 1
    path.unlink()
    trim = {"tool_calls": [("python", {"code": 'context.remove("1.1")\ncontext.save()'})]}
    chat = FakeChat([trim, ("error", 400, {"error": {"message": "invalid messages"}}), trim, {"content": "done"}])
    resumed = type(a)(a.h)
    try:
        assert resumed.start()
        resumed.switch_api("claude", providers.ANTHROPIC)
        resumed.switch_api("test", providers.COPILOT)
        resumed.switch_api("fake", providers.CHAT, api_base=chat.url, auth="none")
        assert resumed.submit("finish") == ("replied", "done")
    finally:
        resumed.close_python()
        chat.close()
    sent = [r["messages"] for r in chat.requests]
    assert [len(images(items)) for items in sent] == [1, 0, 1, 0]
    assert "HTTP 400" in json.dumps(sent[2]) and "_context_image" not in json.dumps(sent)
    assert "[tool 1.1]" not in json.dumps(sent[3]) and not images(transcript(a.h))


def test_invalid_image_selection_does_not_commit_staged_work(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_SESSION", str(tmp_path))
    editor = context_edit.Context()
    editor._start_cell("2.1")
    view = {"ref": "1.1.1", "name": "a.png"}
    part = {**image_part(PNG), "_context_image": view}
    api = providers.Responses()
    caption = {"type": "input_text", "text": context_edit.image_label(view)}
    # Direct transcript edits can put an unrelated copy next to the snapshot in the same message.
    unmarked = [caption, image_part(PNG)]
    items = [call("bash", 1, command="view"), api.tool_result("call_bash_1", "ok\n[tool 1.1]"),
             api.user([*unmarked, caption, part])]
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps({"items": items}))
    with pytest.raises(ValueError, match="belong"):
        editor.replace("1.1", "wrong tool", keep_images=["2.1.1"])
    with pytest.raises(ValueError, match="individual"):
        editor.replace("1.1.1", "wrong type")
    editor.replace("1.1", "unknown", keep_images=["1.1.9"])
    with pytest.raises(ValueError, match="1.1.9"):
        editor.save()
    assert transcript(tmp_path) == items
    editor.cancel()
    editor.replace("1.1", "correct", keep_images="1.1.1")
    with pytest.raises(ValueError, match="twice"):
        editor.remove("1.1.1")
    editor.cancel()
    editor.remove("1.1")
    editor.save()
    assert transcript(tmp_path) == [api.user(unmarked)]
