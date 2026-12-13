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
    restore = c.snaps.restore_paths
    locked = []

    def check_lock():
        if c.lock.acquire(blocking=False):
            c.lock.release()
            return False
        return True

    def restore_with_probe(*args):
        with ThreadPoolExecutor() as pool:
            locked.append(pool.submit(check_lock).result(timeout=2))
        assert target.read_text() == "late"
        return restore(*args)

    monkeypatch.setattr(c.snaps, "restore_paths", restore_with_probe)
    assert c.revert_files(["file"])["files"]
    assert locked == [True] and target.read_text() == "original"
