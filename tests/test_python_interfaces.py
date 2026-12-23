"""Offline checks for live Python, history, and cleanup in the interactive interfaces."""
from __future__ import annotations

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from rich.console import Console

from fakes import FakeResponses, call, say
from freehand import control, export, session, ui
from repl_driver import wait_until
import test_workbench as wb

client = wb.client


def test_live_history_replay_and_exports(client):
    code = "import time\nprint('<live>')\ntime.sleep(0.7)\n6 * 7"
    args = {"code": code, "reset": True, "description": "Calculate a product"}
    srv = FakeResponses([[call("python", 1, **args), call("python", 2, code="1/0")], [say("Done")]])
    try:
        session.save_setting("api_base", srv.url)
        session.save_setting("python_repl", "stateful")
        c = client.hub.controller(wb.create(client))
        events = []
        c.listeners.append(events.append)
        c.send("Run calculations")
        wait_until(lambda: not c.busy, what="the turn to end")
        start = next(e for e in events if e["type"] == "tool_start")
        assert control.doing(start, None)["text"] == args["description"]
        assert "".join(e["delta"] for e in events if e["type"] == "tool_output") == "<live>\n"
        assert c.state()["commands"] == 2
        for tools in ([e for e in events if e["type"] == "tool_end"],
                      [e for e in control.history(c.dir) if e["type"] == "tool"]):
            first, second = tools
            assert first["name"] == "python" and first["ok"] and first["output"] == "<live>\n42"
            assert not second["ok"] and second["status"].startswith("exit 1") and "ZeroDivision" in second["output"]
        assert tools[0]["args"] == args
        for item in ({"type": "function_call", "name": "python", "arguments": json.dumps(args)},
                     {"role": "assistant", "content": [{"type": "tool_use", "name": "python", "input": args}]}):
            assert control.item_summary(item)["preview"].startswith("import time")
        md, html = session.export_markdown(c.dir), export.export_html(c.dir)
        assert f"````python\n{code}\n````" in md and "<live>\n42" in md and "Reset Python" in md
        assert md.index("**Reset Python**") < md.index("````python")
        assert "Python · reset" in html and "&lt;live&gt;\n42" in html and "<live>" not in html
        assert all("ZeroDivisionError" in text and "# python" not in text for text in (md, html))
        r = ui.Renderer(Console(file=io.StringIO(), width=110), live=True)
        for entry in export.timeline(c.dir):
            if entry["kind"] == "python":
                r.replay(entry)
        assert "Ran 2 Python cells · 1 failed" in r.group_text(r.group).plain
        details = r.group_detail(r.group).plain
        assert "Python: import time" in details and "reset" in details and "6 * 7" in details
        assert "42" in details and "ZeroDivisionError" in details
    finally:
        srv.close()


def test_web_history_events_and_replay_buffer_do_not_carry_python_patches(client):
    code = "_ = write_file('large', 'abcd' * 20000)"
    srv = FakeResponses([[call("python", 1, code=code)], [say("Done")]])
    try:
        session.save_setting("api_base", srv.url)
        session.save_setting("python_repl", "stateful-only")
        c = client.hub.controller(wb.create(client))
        events = []
        c.listeners.append(events.append)
        c.send("Write a file")
        wait_until(lambda: not c.busy, what="the turn to end")
        result, = [e for e in export.journal(c.dir) if e["kind"] == "tool_result"]
        assert len(result["edits"][0]["patch"]) > 80000
        tool, = [e for e in export.timeline(c.dir) if e["kind"] == "python"]
        assert "edits" not in tool["result"]
        for source in (events, c.buffer, control.history(c.dir)):
            tool, = [e for e in source if e["type"] in ("tool", "tool_end")]
            assert tool["ok"] and "edits" not in tool
    finally:
        srv.close()


def test_stop_preserves_partial_python_output_in_web_history_and_exports(client):
    code = "import time\n_ = write_file('large', 'abcd' * 20000)\nprint(6*7, flush=True)\ntime.sleep(30)"
    srv = FakeResponses([[call("python", 1, code=code)]])
    session.save_setting("api_base", srv.url)
    session.save_setting("python_repl", "stateful-only")
    c = client.hub.controller(wb.create(client))
    events = []
    c.listeners.append(events.append)
    try:
        c.send("Change then wait")
        wait_until(lambda: any(e.get("delta") == "42\n" for e in events), what="streamed output")
        c.interrupt()
        wait_until(lambda: not c.busy, what="interrupted turn")
        stopped, = [e for e in export.journal(c.dir) if e["kind"] == "tool_result"]
        assert stopped["interrupted"] and len(stopped["edits"][0]["patch"]) > 80000
        with open(stopped["output"], "a") as log:  # inherited output descriptors may still be open
            log.write("appended later\n")
        for source in (events, c.replay_after(0), control.history(c.dir)):
            tool, = [e for e in source if e["type"] in ("tool", "tool_end")]
            assert not tool["ok"] and tool["status"] == "stopped" and tool["output"] == "42"
            assert tool["interrupted"] and "edits" not in tool
        tool, = [e for e in export.timeline(c.dir) if e["kind"] == "python"]
        assert "edits" not in tool["result"] and export.command_output(tool).strip() == "42"
        r = ui.Renderer(Console(file=io.StringIO(), width=110), live=True)
        r.replay(tool)
        assert "stopped" in r.group_text(r.group).plain and "failed" not in r.group_text(r.group).plain
        assert "42" in r.group_detail(r.group).plain
        for view in (session.export_markdown(c.dir), export.export_html(c.dir)):
            assert "42" in view and "exit None" not in view and "interrupted" in view
    finally:
        c.interrupt()
        srv.close()


def test_terminal_stopped_output_is_not_a_failure():
    r = ui.Renderer(Console(file=io.StringIO(), width=110), live=True)
    args = {"code": "calculate()"}
    r.tool_start("python", args)
    r.tool_end("python", args, "partial\n[stopped]")
    assert "Ran 1 Python cell · stopped" in r.group_text(r.group).plain
    assert "partial" in r.group_detail(r.group).plain


def test_interrupted_result_has_no_exit_in_exports(tmp_path):
    d = session.create(tmp_path, interactive=True)
    a = control.Agent(d)
    a.journal("tool_call", tool="python", args='{"code":"run()"}')
    a.journal("tool_result", tool="python", interrupted=True)
    a.journal("interrupt")
    md = session.export_markdown(d)
    assert "exit None" not in md and "[interrupted]" in md
    assert "exit None" not in export.export_html(d)


def test_web_defaults_branch_rewind_undo_and_trash(client):
    srv = FakeResponses([[call("python", 1, code="x = 5\nfrom pathlib import Path\nPath('a').touch()")],
                         [say("made")]])
    try:
        session.save_setting("api_base", srv.url)
        assert wb.post(client, "advanced", values={"python_repl": True})[0] == 400
        assert wb.post(client, "advanced", values={"python_repl": "stateful"})[0] == 200
        assert wb.get(client, "advanced")[1]["values"]["python_repl"] == "stateful"
        c = client.hub.controller(wb.create(client))
        c.send("make a file")
        wait_until(lambda: not c.busy, what="the turn to end")
        worker = c.agent._python.proc
        branch = client.hub.controller(c.branch(0).name)
        assert branch.agent.tool_python({"code": "'x' in globals()"}, 3).startswith("False\n")
        assert c.agent.tool_python({"code": "x"}, 3).startswith("5\n")
        assert c.undo()["files"] and worker.poll() is not None
        assert not (c.cwd / "a").exists()
        proc = branch.agent._python.proc
        branch.rewind(0, "conversation")
        assert proc.poll() is not None
        assert branch.agent.tool_python({"code": "1"}, 4).startswith("1\n")
        proc = branch.agent._python.proc
        client.hub.remove(branch.dir.name)
        assert proc.poll() is not None
    finally:
        srv.close()


def test_terminal_mixed_commands_and_switch(tmp_path):
    session.save_setting("python_repl", "stateful")
    first = session.create(tmp_path, interactive=True)
    app = ui.Interactive(first, tmp_path, console=Console(file=io.StringIO(), width=110))
    r = app.renderer
    r.live = True
    r.tool_start("bash", {"command": "cat a"})
    r.tool_end("bash", {}, "hi\n[exit 0, 0.1s]")
    args = {"code": "print('test')"}
    r.tool_start("python", args)
    assert r.doing() == "Running"
    assert "Reading 1 file, running 1 Python cell" in r.group_text(r.group).plain
    result = app.agent.tool_python(args, 1)
    proc = app.agent._python.proc
    r.tool_file = str(app.agent.out_path(1))
    assert r.live_tail(3) == ["test"] and r.output_so_far() == "test\n"
    r.tool_end("python", args, result)
    assert "Python: print('test')" in r.group_detail(r.group).plain
    app.open(session.create(tmp_path, interactive=True))
    assert proc.poll() is not None and app.agent._python is None


def test_close_waits_for_session_sync_and_rejects_new_commands(client):
    session.save_setting("python_repl", "stateful")
    c = client.hub.controller(wb.create(client))
    assert c.agent.tool_python({"code": "x = 1"}, 1).startswith("[exit 0")
    proc = c.agent._python.proc
    closing = threading.Event()

    def close():
        closing.set()
        c.close()

    with ThreadPoolExecutor() as pool:
        with c.lock:  # watch owns the controller until it has adopted the external session's state
            shutdown = pool.submit(close)
            assert closing.wait(3)
            assert not shutdown.done() and not c.closed
            c.agent.load_state()
        shutdown.result(timeout=3)
    assert c.closed and proc.poll() is not None and c.agent._python is None
    with pytest.raises(control.ControlError, match="closed"):
        c.send("another message")
    with pytest.raises(control.ControlError, match="closed"):
        c.shell("echo never")


def test_close_stops_both_user_shell_and_active_python_turn(client):
    srv = FakeResponses([[call("python", 1, code="import time; time.sleep(20)")]])
    session.save_setting("api_base", srv.url)
    session.save_setting("python_repl", "stateful")
    c = client.hub.controller(wb.create(client))
    try:
        c.send("start a long cell")
        wait_until(lambda: c.agent._proc is not None, timeout=5, what="running Python cell")
        python = c.agent._python.proc
        with ThreadPoolExecutor() as pool:
            shell = pool.submit(c.shell, "sleep 15", share=False)
            wait_until(lambda: c.shell_proc, timeout=5, what="running user shell")
            c.interrupt()
            assert shell.result(timeout=4)["output"].endswith("[stopped]")
            assert c.busy and python.poll() is None and not c.agent._cancel.is_set()
            shell = pool.submit(c.shell, "sleep 15", share=True)
            wait_until(lambda: c.shell_proc, timeout=5, what="second user shell")
            c.close()
            stopped = shell.result(timeout=4)
            assert stopped["output"].endswith("[stopped]") and not stopped["shared"]
            c.worker.join(4)
            assert not c.busy and python.poll() is not None and c.agent._python is None
    finally:
        c.agent.cancel()
        if c.worker:
            c.worker.join(5)
        srv.close()


def test_truncated_source_in_browser_history(tmp_path):
    d = session.create(tmp_path, interactive=True)
    agent = control.Agent(d)
    agent.start()
    agent.journal("tool_call", tool="python", args='{"code":"partial')
    agent.journal("tool_call", tool="bash", args='{"command":"partial')
    python, bash = [e for e in control.history(d) if e["type"] == "tool"]
    assert python["args"] == {"code": '{"code":"partial'}
    assert bash["args"] == {"command": '{"command":"partial'}


def test_server_close_stops_and_waits_for_turn_cleanup(tmp_path):
    from freehand import server

    httpd, hub = server.make_server(tmp_path)
    c = hub.controller(session.create(tmp_path, interactive=True).name)
    saved = threading.Event()
    c.busy = True

    def turn():
        if c.agent._cancel.wait(3):
            saved.set()

    c.worker = threading.Thread(target=turn)
    c.worker.start()
    httpd.server_close()
    assert c.closed and saved.is_set() and not c.worker.is_alive()


def test_restore_excludes_send_and_runs_finalizers_before_restoring(client, monkeypatch):
    session.save_setting("python_repl", "stateful")
    c = client.hub.controller(wb.create(client))
    target = c.cwd / "file"
    target.write_text("original")
    assert c.snaps.checkpoint("before edit")
    code = "from pathlib import Path\nimport atexit\n_ = atexit.register(Path('file').write_text, 'late')"
    assert "[exit 0" in c.agent.tool_python({"code": code}, 1)
    target.write_text("changed")
    restore = c.snaps.restore_selected
    locked = []

    def check_lock():
        if c.lock.acquire(blocking=False):
            c.lock.release()
            return False
        return True

    def restore_with_probe(*args, **kwargs):
        with ThreadPoolExecutor() as pool:
            locked.append(pool.submit(check_lock).result(timeout=2))
        assert target.read_text() == "late"
        return restore(*args, **kwargs)

    monkeypatch.setattr(c.snaps, "restore_selected", restore_with_probe)
    assert c.revert_files(["file"])["files"]
    assert locked == [True] and target.read_text() == "original"


def test_only_retained_python_state_needs_a_note_after_repeated_rewind_or_branch(client):
    srv = FakeResponses([[say("no Python")], [call("python", 1, code="x = 42")], [say("ready")],
                         [say("third")], [say("retry")]])
    session.save_setting("api_base", srv.url)
    session.save_setting("python_repl", "stateful")
    c = client.hub.controller(wb.create(client))
    notice = "Python interpreter state was discarded"
    try:
        for text in ("before", "calculate", "after"):
            c.send(text)
            wait_until(lambda: not c.busy, what="a completed turn")
        earlier = client.hub.controller(c.branch(0).name)
        later = client.hub.controller(c.branch(1).name)
        earlier.agent.flush_notes()
        later.agent.flush_notes()
        assert notice not in json.dumps(earlier.agent.items)
        assert notice in json.dumps(later.agent.items)
        c.rewind(2, "conversation")
        c.send("try again")
        wait_until(lambda: not c.busy, what="the retried turn")
        assert json.dumps(c.agent.items).count(notice) == 1
        c.rewind(2, "conversation")
        assert notice not in json.dumps(c.agent.items)
        c.agent.flush_notes()
        assert json.dumps(c.agent.items).count(notice) == 1
        c.rewind(1, "conversation")
        c.agent.flush_notes()
        assert notice not in json.dumps(c.agent.items)
    finally:
        srv.close()


@pytest.mark.parametrize("mode", ["stateful", "stateless"])
def test_python_failures_keep_the_reason_and_timeout_limit_in_history(tmp_path, mode):
    session.save_setting("python_repl", mode)
    d = session.create(tmp_path, interactive=True)
    a = control.Agent(d)
    a.start()
    for k, code in enumerate(("\n\n  calculate()", "print('again')"), 1):
        a.journal("tool_call", tool="python", args=json.dumps({"code": code, "reset": True}))
        a.journal("tool_result", tool="python", output=str(a.out_path(k)), duration_s=1.7, timeout_s=1,
                  exit_code=-9 if k == 1 else 5, killed=k == 1, crashed=k == 2, mode=mode, reset=True)
    tools = [e for e in control.history(d) if e["type"] == "tool"]
    renderer = ui.Renderer(Console(file=io.StringIO(), width=150), live=True)
    for entry in export.timeline(d):
        renderer.replay(entry)
    md, html = session.export_markdown(d), export.export_html(d)
    assert '<span class="name">Python · reset: calculate()</span>' in html
    for text in (renderer.group_detail(renderer.group).plain, md, html, str(tools)):
        assert "killed after 1s timeout" in text
        assert "Python interpreter crashed (exit 5)" in text
        assert ("state discarded" in text) == (mode == "stateful")


def test_rejected_reset_never_displays_as_executed(client):
    srv = FakeResponses([[call("python", 1, code="print(21)", reset=True),
                          call("python", 2, code="print(42)", reset="false")], [say("done")]])
    session.save_setting("python_repl", "stateful")
    session.save_setting("api_base", srv.url)
    c = client.hub.controller(wb.create(client))
    c.agent.pre_bash_hook = lambda _: "blocked"
    try:
        events = []
        c.listeners.append(events.append)
        c.send("try resetting")
        wait_until(lambda: not c.busy, what="the rejected calls")
        results = [e for e in events if e["type"] == "tool_end"]
        assert len(results) == 2 and not any(e.get("reset") or e["ok"] for e in results)
        assert all(not e["args"].get("reset") for e in control.history(c.dir) if e["type"] == "tool")
        assert "Reset Python" not in session.export_markdown(c.dir)
        assert "Python · reset" not in export.export_html(c.dir)
        r = ui.Renderer(Console(file=io.StringIO(), width=110), live=True)
        for ev in events:
            if ev["type"] == "tool_start":
                args = ev["args"]
                r.tool_start("python", args)
            elif ev["type"] == "tool_end":
                r.tool_end("python", args, ev["output"])
        assert " · reset" not in r.group_detail(r.group).plain
    finally:
        srv.close()


def test_malformed_preview_and_timeout_do_not_break_rendering():
    item = {"role": "assistant", "content": [{"type": "text", "text": "edited", "input": [0]}]}
    assert control.item_summary(item)["preview"] == "edited"
    fn = {"name": "python", "arguments": '{"code":"print(42)"}'}
    assert control.item_summary({"role": "assistant", "tool_calls": [{"function": fn}]})["preview"] == "print(42)"
    r = ui.Renderer(Console(file=io.StringIO(), width=110), live=True)
    header = r.header("python", {"code": "2 + 2", "timeout_s": float("inf")}).plain
    assert "2 + 2" in header and "timeout" not in header


def test_markdown_export_does_not_repeat_multiline_bash_source(tmp_path):
    d = session.create(tmp_path, interactive=True)
    a = control.Agent(d)
    a.start()
    command = "echo first\necho second"
    a.journal("tool_call", tool="bash", args=json.dumps({"command": command}))
    a.out_path(1).write_text(f"$ {command}\nfirst\nsecond\n")
    a.journal("tool_result", tool="bash", output=str(a.out_path(1)), exit_code=0, duration_s=0)
    a.journal("tool_call", tool="bash", args='{"command":"unfinished')
    markdown = session.export_markdown(d)
    assert markdown.count("echo second") == 1 and "first\nsecond" in markdown and "unfinished" in markdown


def test_completed_cell_output_stops_at_recorded_byte_offset(tmp_path):
    session.save_setting("python_repl", "stateful")
    d = session.create(tmp_path, interactive=True)
    a = control.Agent(d)
    a.start()
    args = {"code": "print('☃')"}
    a.journal("tool_call", tool="python", args=json.dumps(args))
    try:
        assert a.tool_python(args, 1).startswith("☃\n")
        # Simulate a child appending via a descriptor inherited while that cell was running.
        with a.out_path(1).open("ab") as log:
            log.write(b"late output\n")
        entry = next(e for e in export.timeline(d) if e["kind"] == "python")
        assert export.command_output(entry) == "☃\n"
        for view in (session.export_markdown(d), export.export_html(d), str(control.history(d))):
            assert "☃" in view and "late output" not in view
    finally:
        a.close_python()


def setup_late_write(owner):
    text = "register a finalizer"
    agent, snaps = owner.agent, owner.snaps
    commit = snaps.checkpoint(text)
    owner.save_messages([{**session.message_checkpoint(agent, text), "commit": commit}])
    agent.items.append(agent.provider.user([{"type": "input_text", "text": text}]))
    agent.journal("user", text=text)
    agent.save_transcript()
    code = "import atexit, pathlib\n_ = atexit.register(pathlib.Path('late.txt').write_text, 'late')"
    assert "[exit 0" in agent.tool_python({"code": code}, 1)
    snaps.finish(commit, snaps.diff(commit, max_chars=0)["to"])
    assert not (snaps.workdir / "late.txt").exists()


@pytest.mark.parametrize("what", ["both", "code", "undo", "conversation"])
def test_rewind_accounts_for_shutdown_writes_without_claiming_user_edits(client, what):
    session.save_setting("python_repl", "stateful")
    c = client.hub.controller(wb.create(client))
    setup_late_write(c)
    c.mine()
    if what == "conversation":
        assert c.rewind(0, what)["conversation"]
        assert "late.txt" in c.agent.notes[-1]
    else:
        with pytest.raises(control.ControlError, match=r"Python.*late\.txt"):
            c.undo() if what == "undo" else c.rewind(0, what)
        assert c.messages() and c.agent.items and c.snaps.entries()
        (c.cwd / "personal.txt").write_text("my edit")
        assert c.rewind(0, "both")["files"] == 0
        assert (c.cwd / "personal.txt").read_text() == "my edit"
    assert (c.cwd / "late.txt").read_text() == "late"


def test_terminal_rewind_stops_before_restoring_if_files_change_on_exit(tmp_path, monkeypatch):
    session.save_setting("python_repl", "stateful")
    tmp_path = tmp_path / "project"
    tmp_path.mkdir()
    d = session.create(tmp_path, interactive=True)
    app = ui.Interactive(d, tmp_path, console=Console(file=io.StringIO(), width=110))
    setup_late_write(app)
    (tmp_path / "mine").write_text("unchanged by rewind")
    seen = []
    monkeypatch.setattr(app, "say", lambda text, *rest: seen.append(text))
    monkeypatch.setattr(app, "select", lambda *args, **kwargs: 0)
    app.rewind()
    assert app.messages() and app.agent.items and app.snaps.entries()
    assert "late.txt" in seen[-1] and (tmp_path / "mine").read_text() == "unchanged by rewind"
    app.rewind()
    assert not app.agent.items and not app.agent.meta.get("python_state")
    assert (tmp_path / "mine").read_text() == "unchanged by rewind"


def test_terminal_fork_closes_python_and_reports_discarded_state(tmp_path, monkeypatch):
    session.save_setting("python_repl", "stateful")
    tmp_path = tmp_path / "project"
    tmp_path.mkdir()
    d = session.create(tmp_path, interactive=True)
    app = ui.Interactive(d, tmp_path, console=Console(file=io.StringIO(), width=110))
    setup_late_write(app)
    seen = []
    monkeypatch.setattr(app, "say", lambda text, *rest: seen.append(text))
    monkeypatch.setattr(app, "start_over", lambda: None)
    app.fork()
    assert app.dir != d and app.agent._python is None and "Python variables" in seen[-1]
    assert (tmp_path / "late.txt").read_text() == "late"


def test_disabled_calls_stay_not_run_in_history_terminal_and_html(client):
    args = {"code": "print('<bad>')", "reset": True}
    srv = FakeResponses([[call("python", 1, **args), dict(call("python", 2), arguments="{")], [say("done")]])
    try:
        session.save_setting("api_base", srv.url)
        c = client.hub.controller(wb.create(client))
        seen = []
        c.listeners.append(seen.append)
        c.send("try Python")
        wait_until(lambda: not c.busy, what="the turn to end")
        live = [e for e in seen if e["type"] == "tool_end"]
        history = [e for e in control.history(c.dir) if e["type"] == "tool"]
        assert len(live) == len(history) == 2
        assert history[0]["args"] == args and "not valid JSON" in history[1]["output"]
        for event, saved in zip(live, history):
            assert saved["done"] and saved["output"] == event["output"]
            assert saved["name"] == event["name"] == "python (disabled)"
            assert saved["status"] == event["status"] == "not run" and not saved["ok"] and not event["ok"]
        assert c.state()["commands"] == 0
        output = io.StringIO()
        renderer = ui.Renderer(Console(file=output, width=110), live=True)
        for entry in export.timeline(c.dir):
            renderer.replay(entry)
        assert renderer.group is None
        html = export.export_html(c.dir)
        assert "&lt;bad&gt;" in html and "<bad>" not in html
        for text in (html, output.getvalue()):
            assert text.count("python (disabled)") == text.count("not run") == 2
            assert "unknown tool python" in text and " · reset" not in text
    finally:
        srv.close()


def test_disabled_calls_from_older_journals_need_no_result_record(tmp_path):
    d = session.create(tmp_path, interactive=True)
    agent = control.Agent(d)
    agent.journal("tool_call", tool="python (disabled)", args='{"code":"42"}')
    agent.journal("model_call")
    agent.journal("assistant", text="done")
    assert [e["kind"] for e in export.timeline(d)] == ["not_run", "step", "assistant"]
    refused, reply = control.history(d)
    assert refused["done"] and refused["status"] == "not run" and not refused["ok"]
    assert reply["text"] == "done"


def test_unknown_tool_named_not_run_cannot_impersonate_a_replay_entry(tmp_path):
    d = session.create(tmp_path, interactive=True)
    agent = control.Agent(d)
    agent.journal("tool_call", tool="not_run", args="{}")
    agent.journal("assistant", text="done")
    reply, = control.history(d)
    assert reply["text"] == "done"


def test_non_live_renderer_confirms_only_executed_resets():
    output = io.StringIO()
    r = ui.Renderer(Console(file=output, width=110), live=False)
    args = {"code": "print('ready')", "reset": True}
    for result in ("python: blocked by hook", "ready\n[exit 0, 0.1s]"):
        r.tool_start("python", args)
        r.tool_end("python", args, result)
    assert output.getvalue().count("Reset Python") == 1
