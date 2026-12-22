"""Native file tools in the agent loop, including history, snapshot gates and incomplete requests."""
import io
import json
import os
import shlex
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from rich.console import Console

from fake_providers import FakeAnthropic, FakeChat, text, tool_use
from fakes import FakeResponses, call, expected_prompt, say, transcript
from freehand import control, export, session, ui
from freehand.runtime.agent import Agent, Cancelled, tool_specs
from repl_driver import wait_until
from test_progress_updates import agent
import test_workbench as wb

client = wb.client
PATCH = "*** Begin Patch\n*** Update File: count\n@@\n-2\n+3\n*** End Patch"


@pytest.mark.parametrize("config", [False, True, None, {}, {"enabled": 1}, {"enabled": "false"}, {"enabled": False}])
def test_invalid_or_disabled_never_registers_or_executes_file_tools(tmp_path, config):
    srv = FakeResponses([[call("write_file", 1, path="bad", content="bad")], [say("done")]])
    try:
        a = agent(tmp_path, srv, file_tools=config)
        assert a.tools == tool_specs(a.user) and a.prompt == expected_prompt(a.h)
        assert a.submit("try") == ("replied", "done")
        assert not (tmp_path / "work/bad").exists()
        assert [i["output"] for i in transcript(a.h) if "output" in i] == ["unknown tool write_file"]
    finally:
        srv.close()


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
@pytest.mark.parametrize("descriptions", [False, True])
def test_file_tools_and_stable_references_across_providers(tmp_path, provider, descriptions):
    tools = [("write_file", {"path": "count", "content": "1\n"}),
             ("edit_file", {"path": "count", "edits": [{"old_text": "1", "new_text": "2"}]}),
             ("apply_patch", {"patch": PATCH})]
    if descriptions:
        for _, args in tools:
            args["description"] = "Set count"
    srv = {"openai-responses": lambda: FakeResponses([[call(n, i, **a) for i, (n, a) in enumerate(tools)],
                                                      [say("done")]]),
           "openai-chat": lambda: FakeChat([{"tool_calls": tools}, {"content": "done"}]),
           "anthropic": lambda: FakeAnthropic([[tool_use(n, i, **a) for i, (n, a) in enumerate(tools)],
                                               [text("done")]])}[provider]()
    try:
        a = agent(tmp_path, srv, provider, file_tools={"enabled": True}, tool_descriptions=descriptions)
        assert a.submit("change") == ("replied", "done")
        assert (tmp_path / "work/count").read_text() == "3\n"
        assert "Tools: bash, write_file, edit_file, apply_patch." in a.prompt
        specs = [s.get("function", s) for s in srv.requests[0]["tools"]]
        assert [s["name"] for s in specs] == ["bash", "write_file", "edit_file", "apply_patch"]
        for spec in specs:
            params = spec.get("parameters", spec.get("input_schema"))
            assert ("description" in params["required"]) == descriptions
            assert ("description" in params["properties"]) == descriptions
        assert a.meta["patches"] == 3
        for n in range(1, 4):
            assert f"[tool 1.{n}]" in json.dumps(srv.requests[1])
            assert f"+{n}" in (a.out_dir / f"t001_c{n}.txt").read_text()
    finally:
        srv.close()


def test_native_patch_moves_an_edited_file_and_shows_both_paths(tmp_path):
    a = Agent(tmp_path / "session")
    a.cfg.update(file_tools={"enabled": True}, workdir=str(tmp_path))
    spec = next(s for s in a.tools if s["name"] == "apply_patch")
    assert "*** Move to:" in spec["description"] and 'apply_patch("""' not in spec["description"]
    (tmp_path / "count").write_text("2\n")
    args = {"patch": PATCH.replace("@@", "*** Move to: sub/value")}
    assert export.command_source("apply_patch", args) == "count → sub/value"
    result = a.tool_file("apply_patch", args, 1)
    assert "--- count\n+++ sub/value" in result and "-2\n+3" in result
    assert not (tmp_path / "count").exists() and (tmp_path / "sub/value").read_text() == "3\n"


@pytest.mark.parametrize("interrupted", [True, False])
def test_native_patch_without_result_does_not_claim_a_diff(tmp_path, monkeypatch, interrupted):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "None").write_text("header\nunrelated file contents")
    a = Agent(tmp_path / "session")
    a.journal("tool_call", tool="apply_patch", args=json.dumps({"patch": PATCH}), native=True)
    if interrupted:
        a.journal("interrupt")
    card = control.history(a.h)[0]
    assert not card["ok"] and not card["done"] and not card.get("output")
    assert card["status"] == ("stopped" if interrupted else "no result")
    html = export.export_html(a.h)
    assert 'class="tool bad"' in html and '<span class="name">apply_patch</span>' in html
    assert '<span class="arg">count</span>' in html and '<span class="side">interrupted</span>' in html
    assert "*** Update File" not in html and "+1 −1" not in html
    assert "unrelated file contents" not in html
    assert "<h1>session</h1>" in html


@pytest.mark.parametrize("ok", [True, False, None])
def test_legacy_patch_history_preserves_source_and_status(tmp_path, ok):
    a = Agent(tmp_path / "session")
    a.journal("tool_call", tool="apply_patch", args=json.dumps({"patch": PATCH}))
    if ok is None:
        a.journal("interrupt")
    else:
        a.journal("tool_result", tool="apply_patch", ok=ok, files=["count"], error="" if ok else "no match")
    card = control.history(a.h)[0]
    assert card["ok"] == bool(ok) and card["done"] == (ok is not None)
    assert PATCH in card.get("output", "")
    html = export.export_html(a.h)
    assert "*** Update File: count" in html and ('class="tool bad"' in html) == (not ok)
    if ok is None:
        assert card["status"] == "stopped" and '<span class="side">interrupted</span>' in html
    elif not ok:
        assert card["status"] == "failed" and "no match" in card["output"] and "no match" in html
    else:
        assert "+1 −1" in html


def test_gate_hooks_and_truncation(tmp_path):
    a = Agent(tmp_path / "session")
    a.cfg.update(file_tools={"enabled": True}, workdir=str(tmp_path), tool_output_max_chars=200)
    seen = []
    a.tools_gate = threading.Event()
    a.pre_bash_hook = lambda cmd: seen.append(shlex.split(cmd))
    a.post_bash_hook = lambda cmd, rc, dur: seen.append(rc)
    args = {"path": "out", "content": "q'\n" * 500}
    with ThreadPoolExecutor() as pool:
        task = pool.submit(a.tool_file, "write_file", args, 1)
        a.cancel()
        with pytest.raises(Cancelled):
            task.result(timeout=5)
    assert not seen and not (tmp_path / "out").exists()
    a.tools_gate.set()
    a.reset_cancel()
    result = a.tool_file("write_file", args, 1)
    assert seen == [["write_file", json.dumps(args)], 0]
    assert "truncated" in result and str(a.out_path(1)) in result and a.out_path(1).read_text().count("+q'") == 500
    a.pre_bash_hook = lambda cmd: "refused"
    assert "refused" in a.tool_file("write_file", {"path": "out", "content": "new"}, 2)
    assert (tmp_path / "out").read_text() == args["content"] and len(seen) == 2


def test_no_partial_write_for_truncated_arguments_and_invalid_edit_lists(tmp_path):
    calls = [dict(call("write_file", 1), arguments='{"path":"count","content":"new"'),
             call("edit_file", 2, path="count", edits=[{"old_text": "old", "new_text": "new"}, {}]),
             call("edit_file", 3, path="count", edits=[["old", "new"]]),
             call("write_file", 4, path="count", content="new", append=True)]
    srv = FakeResponses([calls, [say("done")]])
    try:
        a = agent(tmp_path, srv, file_tools={"enabled": True})
        path = tmp_path / "work/count"
        path.write_text("old")
        assert a.submit("try") == ("replied", "done")
        assert path.read_text() == "old"
        results = [e for e in control.history(a.h) if e["type"] == "tool"]
        assert len(results) == 4 and all(not e["ok"] and e["done"] for e in results)
        assert "not valid JSON" in results[0]["output"] and "edit 2" in results[1]["output"]
    finally:
        srv.close()


def test_anthropic_partial_json_cannot_publish_a_prefix(tmp_path):
    class CutInput(FakeAnthropic):
        def events(self, *args):
            for kind, ev in super().events(*args):
                delta = ev.get("delta", {})
                if delta.get("type") == "input_json_delta" and ev["index"] == 0:
                    delta["partial_json"] = delta["partial_json"].removesuffix("}")
                yield kind, ev

    srv = CutInput([[tool_use("write_file", 1, path="bad", content="partial"),
                     tool_use("write_file", 2, path="good", content="complete")], [text("done")]])
    try:
        a = agent(tmp_path, srv, "anthropic", file_tools={"enabled": True})
        assert a.submit("try") == ("replied", "done")
        assert not (tmp_path / "work/bad").exists()
        assert (tmp_path / "work/good").read_text() == "complete"
        assert "not valid JSON" in json.dumps(srv.requests[1])
    finally:
        srv.close()


def test_live_and_replayed_diffs_and_errors(client):
    srv = FakeResponses([[call("write_file", 1, path="count", content="2\n"), call("apply_patch", 2, patch=PATCH),
                          call("edit_file", 3, path="count", edits=[{"old_text": "3", "new_text": "<tag>"}]),
                          call("edit_file", 4, path="count", edits=[{"old_text": "3", "new_text": "4"}])],
                         [say("done")]])
    try:
        session.save_setting("api_base", srv.url)
        assert wb.post(client, "advanced", values={"file_tools": {"enabled": 1}})[0] == 400
        assert wb.post(client, "advanced", values={"file_tools": {"enabled": True}})[0] == 200
        c = client.hub.controller(wb.create(client))
        seen = []
        c.listeners.append(seen.append)
        c.send("change")
        wait_until(lambda: not c.busy, what="the turn to end")
        for results in ([e for e in seen if e["type"] == "tool_end"],
                        [e for e in control.history(c.dir) if e["type"] == "tool"]):
            assert [r["ok"] for r in results] == [True, True, True, False]
            assert "--- /dev/null" in results[0]["output"] and "-2\n+3" in results[1]["output"]
            assert "-3\n+<tag>" in results[2]["output"] and "not found" in results[3]["output"]
        output = io.StringIO()
        renderer = ui.Renderer(Console(file=output, width=110), live=True)
        for entry in export.timeline(c.dir):
            if entry["kind"] in export.FILE_TOOLS:
                renderer.replay(entry)
        markdown = session.export_markdown(c.dir)
        html = export.export_html(c.dir)
        assert "&lt;tag&gt;" in html and "<tag>" not in html
        for rendered in (markdown, html, output.getvalue()):
            assert "count" in rendered and "+3" in rendered and "not found" in rendered
            assert "*** Begin Patch" not in rendered and '"old_text"' not in rendered
        assert c.undo()["files"] and not (Path(c.cwd) / "count").exists()
    finally:
        srv.close()


@pytest.mark.parametrize("name, args", [
    ("write_file", {"path": "new", "content": "created"}),
    ("edit_file", {"path": "old", "edits": [{"old_text": "a", "new_text": "b"}]}),
    ("apply_patch", {"patch": "*** Begin Patch\n*** Add File: one\n+1\n*** Add File: two\n+2\n*** End Patch"}),
])
def test_cancellation_while_staging_prevents_publication(tmp_path, monkeypatch, name, args):
    a = Agent(tmp_path / "session")
    work = tmp_path / "work"
    work.mkdir()
    old = work / "old"
    old.write_text("a")
    a.cfg.update(file_tools={"enabled": True}, workdir=str(work))
    real_open, staged = os.open, []

    def cancel_during_staging(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        if os.path.basename(path).startswith(".freehand-"):
            staged.append(path)
            a.cancel()
        return fd

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", cancel_during_staging)
        with pytest.raises(Cancelled):
            a.tool_file(name, args, 1)
    assert len(staged) == 1
    assert list(work.iterdir()) == [old] and old.read_text() == "a"
    assert not a.meta["patches"] and not any(e["kind"] == "tool_result" for e in export.journal(a.h))
    a.reset_cancel()
    assert "[exit 0" in a.tool_file(name, args, 2)
    assert a.meta["patches"] == 1


def test_cancellation_after_publication_stops_later_files(tmp_path, monkeypatch):
    a = Agent(tmp_path / "session")
    a.cfg.update(file_tools={"enabled": True}, workdir=str(tmp_path))
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_text("old")
    second.write_text("old")
    replace = os.replace

    def cancel_after_first(staged, target):
        replace(staged, target)
        if target == first:
            a.cancel()

    monkeypatch.setattr(os, "replace", cancel_after_first)
    patch = """*** Begin Patch
*** Update File: first
-old
+new
*** Update File: second
-old
+new
*** End Patch"""
    with pytest.raises(Cancelled):
        a.tool_file("apply_patch", {"patch": patch}, 1)
    assert first.read_text() == "new" and second.read_text() == "old"
    assert not list(tmp_path.glob(".freehand-*"))
