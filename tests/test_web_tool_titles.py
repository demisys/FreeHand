"""Readable work titles, with original commands still inspectable, in a real browser without model requests."""
from __future__ import annotations

import json

import pytest

import browser_ui as ui
import test_web_timeline as timeline
from freehand import control
from freehand.runtime.agent import Agent

page = timeline.page
STEP = "document.querySelector('[data-kind=tool]')"


def start(page, description="检查回归测试", command="uv run pytest -q\nprintf 'done\\n'"):
    page.eval("setState({busy:true,model:'fake',project:null}); show({type:'user',text:'Run checks',n:0}); "
              "show({type:'model_call'}); show({type:'tool_start',name:'bash',args:"
              + json.dumps({"command": command, "description": description}) + "})")
    ui.click(page, ".turn.live > summary")
    page.wait_for("document.querySelector('.turn.live').open")


def test_description_is_the_step_title_and_click_or_keyboard_reveals_exact_source_and_output(page):
    command = "uv run pytest -q\nprintf 'done\\n'"
    start(page, command=command)
    assert page.eval(f"{STEP}.querySelector('summary .cmd').textContent") == "检查回归测试"
    assert not page.eval(f"{STEP}.open")
    assert not page.eval(f"{STEP}.querySelector('.raw-command').checkVisibility()")
    assert "pytest" not in page.eval(f"{STEP}.querySelector('summary').textContent")
    assert page.eval(f"{STEP}.querySelector('.raw-command').textContent") == command
    assert page.eval(f"{STEP}.querySelector('.raw-command').getAttribute('aria-label')") == "Bash command"
    ui.review_screenshots(page, "readable-work-titles")
    ui.click(page, "[data-kind=tool] > summary")
    page.wait_for(f"{STEP}.open")
    assert page.eval(f"{STEP}.querySelector('.raw-command').checkVisibility()")
    page.eval("show({type:'tool_output',delta:'streamed test output'})")
    assert page.eval(f"{STEP}.querySelector('.tool-output').textContent") == "streamed test output"
    assert page.eval(f"{STEP}.querySelector('.raw-command').textContent") == command
    ui.review_screenshots(page, "readable-work-expanded")
    page.eval(f"{STEP}.querySelector('summary').focus()")
    ui.key(page, "Enter")
    page.wait_for(f"!{STEP}.open")
    ui.key(page, "Enter")
    page.wait_for(f"{STEP}.open")


def test_completed_history_uses_description_and_legacy_steps_keep_command_titles(page):
    events = [{"type": "user", "text": "Check the change", "n": 0},
              {"type": "tool", "name": "bash", "args": {"command": "pytest -q", "description": "Run tests"},
               "ok": True, "done": True, "output": "All tests passed", "status": "0.1s"},
              {"type": "tool", "name": "bash", "args": {"command": "git diff"},
               "ok": True, "done": True, "output": "diff", "status": "0.1s"},
              {"type": "turn_end", "status": "done", "summary": ""}]
    page.eval(f"drawHistory({json.dumps(events)})")
    ui.click(page, ".turn > summary")
    titles = page.eval("[...document.querySelectorAll('.step .cmd')].map(n => n.textContent)")
    assert titles == ["Run tests", "git diff"]
    assert page.eval("document.querySelectorAll('.raw-command').length") == 1
    assert not page.eval(f"{STEP}.open")
    ui.click(page, "[data-kind=tool] > summary")
    assert page.eval(f"{STEP}.querySelector('.raw-command').textContent") == "pytest -q"
    assert page.eval(f"{STEP}.querySelector('.tool-output').textContent") == "All tests passed"
    page.set_viewport(390, 844)
    assert page.eval("document.documentElement.scrollWidth <= innerWidth")
    ui.review_screenshots(page, "readable-work-mobile")


def test_failed_described_command_opens_source_and_error_without_losing_title(page):
    start(page)
    page.eval("show({type:'tool_end',ok:false,status:'exit 1',output:'A test failed'})")
    assert page.eval(f"{STEP}.open")
    assert page.eval(f"{STEP}.classList.contains('failed')")
    assert page.eval(f"{STEP}.querySelector('.raw-command').checkVisibility()")
    assert page.eval(f"{STEP}.querySelector('.tool-output').textContent") == "A test failed"
    assert page.eval(f"{STEP}.querySelector('summary .cmd').textContent") == "检查回归测试"


def test_description_and_raw_source_are_plain_text_and_full_source_is_not_truncated(page):
    command = "printf '<script>not executable in the browser</script>'\n" + "# long source\n" * 100
    description = '<img src=x onerror="window.badTitle=true">检查 & 验证'
    start(page, command=command, description=description)
    assert page.eval(f"{STEP}.querySelector('summary .cmd').textContent") == description
    assert page.eval(f"{STEP}.querySelector('summary .cmd').children.length") == 0
    assert page.eval(f"{STEP}.querySelector('.raw-command').textContent") == command
    assert page.eval(f"{STEP}.querySelector('.raw-command').children.length") == 0
    assert not page.eval("Boolean(window.badTitle)")


def test_multiple_command_groups_have_no_count_headers_live_or_in_history(page):
    page.eval("setState({busy:true,model:'fake',project:null}); show({type:'user',text:'Check changes',n:0}); "
              "show({type:'model_call'}); "
              "show({type:'tool_start',name:'bash',args:{command:'pytest',description:'Run tests'}}); "
              "show({type:'tool_end',ok:true,status:'0.1s',output:'passed'}); "
              "show({type:'text',delta:'Tests pass. Checking the diff next.'}); show({type:'block_end'}); "
              "show({type:'tool_start',name:'bash',args:{command:'git diff',description:'Review changes'}}); "
              "show({type:'tool_end',ok:true,status:'0.1s',output:'the diff'})")
    ui.click(page, ".turn.live > summary")
    for finished in (False, True):
        if finished:
            page.eval("show({type:'turn_end',status:'done',summary:''}); setState({...view.state,busy:false})")
            if not page.eval("document.querySelector('.turn').open"):
                ui.click(page, ".turn > summary")
        summary = page.eval("document.querySelector('.turn > summary').textContent")
        assert "command" not in summary and "Ran " not in summary
        assert page.eval("document.querySelectorAll('.turn .work.cmds').length") == 2
        assert page.eval("[...document.querySelectorAll('.work.cmds > summary')]"
                         ".every(n => !n.checkVisibility())")
        assert page.eval("[...document.querySelectorAll('.work.cmds .cmd')]"
                         ".filter(n => n.checkVisibility()).map(n => n.textContent)") == ["Run tests", "Review changes"]
        if not finished:
            assert page.eval("Boolean(document.querySelector('.turn.live > summary .took'))")
    ui.click(page, "[data-kind=tool] > summary")
    assert page.eval(f"{STEP}.querySelector('.raw-command').checkVisibility()")
    assert page.eval(f"{STEP}.querySelector('.tool-output').textContent") == "passed"


def test_python_source_and_reset_with_output_on_live_and_replayed_steps(page):
    args = {"description": "Count rows", "code": "print('<b>rows</b>')\n42", "reset": True}
    step = {"type": "tool_start", "name": "python", "args": args}
    user = {"type": "user", "text": "Read the data", "n": 0}
    page.eval(f"setState({{busy:true,model:'fake',project:null}}); show({json.dumps(user)}); "
              f"show({json.dumps(step)}); show({{type:'tool_end',ok:true,output:'42'}})")
    for replay in (False, True):
        if replay:
            events = [user, dict(step, type="tool", ok=True, done=True, output="42"), {"type": "turn_end"}]
            page.eval(f"drawHistory({json.dumps(events)})")
        assert page.eval(f"{STEP}.querySelector('.cmd').textContent") == "Python · reset: Count rows"
        assert page.eval(f"{STEP}.querySelector('[aria-label=\"Python code\"]').textContent") == args["code"]
        assert page.eval(f"{STEP}.querySelector('.raw-command').children.length") == 0
        assert page.eval(f"{STEP}.querySelector('.tool-output').textContent") == "42"


def test_mid_cell_reload_shows_reset_only_when_confirmed_even_if_the_cell_fails(page):
    history = [{"type": "user", "text": "Reset and try again", "n": 0},
               {"type": "tool", "name": "python", "args": {"code": "1/0"}, "done": False}]
    page.eval(f"setState({{busy:true,model:'fake',project:null}}); drawHistory({json.dumps(history)}, true)")
    assert page.eval(f"{STEP}.querySelector('.cmd').textContent") == "Python: 1/0"
    page.eval("show({type:'tool_end',name:'python',ok:false,status:'exit 1',reset:true,output:'ZeroDivisionError'})")
    assert page.eval(f"{STEP}.querySelector('.cmd').textContent") == "Python · reset: 1/0"
    assert page.eval(f"{STEP}.querySelector('.tool-output').textContent") == "ZeroDivisionError"


def test_rejected_python_reset_uses_first_source_line_not_a_reset_title(page):
    args = {"code": "\n\n  first()\nsecond()", "reset": True}
    step = {"type": "tool_start", "name": "python", "args": args}
    page.eval("setState({busy:true,model:'fake',project:null}); show({type:'user',text:'Go',n:0}); "
              f"show({json.dumps(step)}); show({{type:'tool_end',ok:false,status:'not run',output:'blocked'}})")
    assert page.eval(f"{STEP}.querySelector('.cmd').textContent") == "Python: first()"
    assert page.eval(f"{STEP}.querySelector('.raw-command').textContent") == args["code"]


def test_legacy_patch_is_inspectable_as_text_after_reload(page, tmp_path):
    a = Agent(tmp_path / "session")
    a.journal("user", text="Edit the file")
    patch = "*** Begin Patch\n*** Add File: page.html\n+<script>bad()</script>\n*** End Patch"
    a.journal("tool_call", tool="apply_patch", args=json.dumps({"patch": patch}))
    a.journal("tool_result", tool="apply_patch", ok=True, files=["page.html"])
    page.eval(f"drawHistory({json.dumps(control.history(a.h))})")
    assert page.eval(f"{STEP}.querySelector('.cmd').textContent") == "apply_patch: page.html"
    assert page.eval(f"{STEP}.querySelector('.tool-output').textContent") == patch
    assert not page.eval(f"{STEP}.querySelector('script') !== null")


@pytest.mark.parametrize("name,args,title,dest", [
    ("edit_file", {"path": "app.txt", "edits": [{"old_text": "old", "new_text": "<script>"}]},
     "edit_file: app.txt", "app.txt"),
    ("apply_patch", {"patch": "*** Begin Patch\n*** Update File: app.txt\n*** Move to: new.txt\n"
                              "-old\n+<script>\n*** End Patch"}, "apply_patch: app.txt → new.txt", "new.txt"),
])
def test_file_card_shows_path_and_diff_without_raw_payload_live_and_replayed(page, name, args, title, dest):
    user = {"type": "user", "text": "Edit the file", "n": 0}
    step = {"type": "tool_start", "name": name, "args": args}
    result = {"ok": True, "output": f"--- app.txt\n+++ {dest}\n@@ -1 +1 @@\n-old\n+<script>"}
    page.eval(f"setState({{busy:true,model:'fake',project:null}}); show({json.dumps(user)}); "
              f"show({json.dumps(step)}); show({json.dumps(dict(result, type='tool_end'))})")
    for replay in (False, True):
        if replay:
            page.eval(f"drawHistory({json.dumps([user, dict(step, type='tool', done=True, **result)])})")
        assert page.eval(f"{STEP}.querySelector('.cmd').textContent") == title
        assert page.eval(f"{STEP}.querySelector('.tool-output').textContent") == result["output"]
        assert not page.eval(f"{STEP}.querySelector('script, .raw-command') !== null")
        assert not page.eval(f"{STEP}.open")
