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


ASKED = "document.querySelector('.step.asked')"
QUESTIONS = [{"title": "Which Friday do you mean? Send a link, or I can make an original one.",
              "options": ["I will send a link", "An original one"]}, {"title": "What comes first?"}]


def ask(page, wait=True):
    page.eval("drawHistory([]); setState({busy:true,model:'fake',project:null}); "
              "show({type:'user',text:'Build Friday',n:0}); show({type:'model_call'}); "
              "show({type:'tool_start',name:'request_user_input',args:"
              + json.dumps({"wait": wait, "questions": QUESTIONS}) + "})")
    ui.click(page, ".turn.live > summary")
    page.wait_for("document.querySelector('.turn.live').open")


def asked(page):
    return page.eval(f"""(() => {{
      const step = {ASKED}, text = (cls) => step.querySelector(cls).textContent;
      return {{title: text('.cmd'), status: text('.status'), open: step.open, output: text('.tool-output'),
        questions: [...step.querySelectorAll('.asked-question')].map(n => n.textContent)}};
    }})()""")


REPLY = "document.querySelector('#log > .you.reply')"
ANSWERS = [{"question": QUESTIONS[0]["title"], "answer": "An original one"},
           {"question": QUESTIONS[1]["title"], "answer": "Reminders"}]


def reply(page):
    return page.eval(f"""(() => {{
      const node = {REPLY};
      return node && {{skipped: Boolean(node.querySelector('.asked-skipped')),
        bubbles: node.querySelectorAll(':scope > .text').length,
        pairs: [...node.querySelectorAll('.asked-pair')].map(
          i => [...i.querySelectorAll('.asked-question, .asked-answer')].map(n => n.textContent))}};
    }})()""")


def test_a_question_waits_as_a_sentence_and_its_answer_is_the_persons_reply(page):
    ask(page)
    # how many were asked, in the words of the interface: not the questions joined into one command line
    assert asked(page) == {"title": "Asked 2 questions", "status": "Waiting", "open": False, "output": "",
                           "questions": [q["title"] for q in QUESTIONS]}
    assert page.eval(f"getComputedStyle({ASKED}.querySelector('.cmd')).fontFamily") \
        == page.eval("getComputedStyle(document.body).fontFamily")
    page.eval("tick()")                                   # a question waits, it does not run for so many seconds
    assert asked(page)["status"] == "Waiting"
    page.eval("show(" + json.dumps({"type": "tool_end", "name": "request_user_input", "ok": True, "status": "Answered",
                                    "answers": ANSWERS, "output": "the same as one text"}) + ")")
    # what the person said is theirs: it leaves the model's steps and stands on their side, each question quoted
    # over its answer, nothing said twice
    assert not page.eval(f"Boolean({ASKED})")
    assert reply(page) == {"skipped": False, "bubbles": 1, "pairs": [[a["question"], a["answer"]] for a in ANSWERS]}
    look = page.eval(f"""(() => {{
      const mine = document.querySelector('#log > .you:not(.reply) .text'), said = {REPLY}.querySelector('.text');
      const css = (n) => getComputedStyle(n);
      return {{right: Math.abs(mine.getBoundingClientRect().right - said.getBoundingClientRect().right),
        same: css(mine).backgroundColor === css(said).backgroundColor,
        quiet: css(said.querySelector('.asked-question')).color, loud: css(said.querySelector('.asked-answer')).color,
        ink: css(mine).color, order: [...log.children].filter(n => n.matches('.you'))
          .map(n => n.classList.contains('reply'))}};
    }})()""")
    assert look["right"] < 1 and look["same"] and look["quiet"] != look["loud"] == look["ink"]
    assert look["order"] == [False, True]
    ui.review_screenshots(page, "question-answered-reply")


def test_the_work_folds_on_each_side_of_an_answer_and_waiting_for_it_is_not_work(page):
    at = 1732500000
    done = {"done": True, "ok": True, "status": "", "output": "ok"}
    events = [{"type": "user", "n": 0, "at": at, "text": "Build Friday"},
              {"type": "tool", "name": "bash", "args": {"command": "ls"}, "at": at + 4, **done},
              # asked five seconds in, answered ten minutes later
              {"type": "tool", "name": "request_user_input", "args": {"wait": True, "questions": QUESTIONS},
               "asked_at": at + 5, "at": at + 605, **done, "status": "Answered", "answers": ANSWERS},
              {"type": "tool", "name": "bash", "args": {"command": "make"}, "at": at + 610, **done},
              {"type": "assistant", "text": "Done", "at": at + 612},
              {"type": "turn_end", "status": "done", "at": at + 612}]
    page.eval("drawHistory(" + json.dumps(events) + ")")
    page.wait_for("document.querySelectorAll('#log > .turn').length === 2")
    look = page.eval("""[...log.children].filter(n => n.matches('.you, .turn, .say')).map(n => n.matches('.turn')
      ? n.querySelector('summary').textContent : n.className.split(' ').slice(0, 2).join(' '))""")
    assert look[0] == "you" and look[2] == "you reply" and look[4].startswith("say")
    assert look[1].startswith("Worked for 5s") and look[3].startswith("Worked for 7s")
    assert reply(page)["pairs"] == [[a["question"], a["answer"]] for a in ANSWERS]
    assert not page.eval(f"Boolean({ASKED})")


def test_a_question_left_for_later_skipped_or_from_an_older_service_reads_plainly(page):
    ask(page, wait=False)
    # not waited for: nothing from the person yet, so the line stays a step with nothing to add to "Asked"
    page.eval("show({type:'tool_end',name:'request_user_input',ok:true,status:'Asked',"
              "output:'Sent to the conversation',answers:[]})")
    look = asked(page)
    assert (look["status"], look["output"]) == ("", "")
    assert look["questions"] == [q["title"] for q in QUESTIONS] and reply(page) is None
    # the answer then comes in a message the app writes for the model; the person reads their answers, not its form
    late = "Reply to 0123456789ab:\n" + "\n".join(f"{a['question']}\n{a['answer']}" for a in ANSWERS)
    page.eval("show(" + json.dumps({"type": "user", "text": late, "n": 1}) + ")")
    assert reply(page) == {"skipped": False, "bubbles": 1, "pairs": [[a["question"], a["answer"]] for a in ANSWERS]}
    assert "Reply to" not in page.eval(f"{REPLY}.textContent")
    # what only looks like one stays a message as written
    page.eval("drawHistory(" + json.dumps([{"type": "user", "text": "Reply to them:\nyes", "n": 0}]) + ")")
    assert reply(page) is None and page.eval("log.querySelector('.you .text').textContent") == "Reply to them:\nyes"
    # the step that asked says which request it was, so the reply is cut at its questions: an answer of several
    # lines stays whole, a later skip still says what was asked, and the row above the input reads the same way
    titles = [q["title"] for q in QUESTIONS]
    step = {"type": "tool", "name": "request_user_input", "args": {"wait": False, "questions": QUESTIONS},
            "done": True, "ok": True, "status": "Asked", "output": "Sent to the conversation", "answers": [],
            "request": "0123456789ab"}
    late = f"Reply to 0123456789ab:\n{titles[0]}\nAn original one\nwith a dark theme\n{titles[1]}\nReminders"
    page.eval("drawHistory(" + json.dumps([{"type": "user", "text": "Build Friday", "n": 0}, step,
                                           {"type": "user", "text": late, "n": 1}]) + ")")
    assert reply(page)["pairs"] == [[titles[0], "An original one\nwith a dark theme"], [titles[1], "Reminders"]]
    row = page.eval("(() => { const n = waitingNode({id: 'q1', mode: '', text: " + json.dumps(late) + "});"
                    " return {preview: n.querySelector('.queue-preview').textContent,"
                    " label: n.querySelector('summary').getAttribute('aria-label'),"
                    " body: [...n.querySelectorAll('.queue-body .asked-pair')].map(i => i.textContent),"
                    " raw: n.querySelector('.queue-body').textContent.includes('Reply to')}; })()")
    said = "An original one · Reminders"
    assert row == {"preview": said, "label": "Waiting to be sent: " + said, "raw": False,
                   "body": [titles[0] + "An original one\nwith a dark theme", titles[1] + "Reminders"]}
    page.eval("show(" + json.dumps({"type": "user", "text": "Reply to 0123456789ab:\nSkipped.", "n": 2}) + ")")
    assert page.eval("(() => { const n = [...log.querySelectorAll('.you.reply')].pop(); return {"
                     "skipped: n.querySelector('.asked-skipped').textContent,"
                     " asked: [...n.querySelectorAll('.asked-question')].map(q => q.textContent)}; })()") \
        == {"skipped": "Skipped", "asked": titles}
    # taken back before the model reads it, an answer is not a message to edit: its question opens again as answered
    state = {"busy": True, "model": "fake", "project": None, "queued": [], "questions": [
        {"id": "0123456789ab", "wait": False, "questions": QUESTIONS, "draft": ["An original one", "Reminders"]}]}
    page.eval("(() => { window.calls = []; api = async (path, body) => { calls.push([path.split('/').pop(), body]);"
              " return {state: " + json.dumps(state) + "}; };"
              " const n = waitingNode({id: 'q1', mode: '', text: " + json.dumps(late) + "}); $('outbox').append(n);"
              " window.backTitle = n.querySelector('button.link').title; n.querySelector('button.link').click(); })()")
    page.wait_for("!$('questions').hidden")
    card = "$('questions').querySelector('form')"
    assert page.eval("backTitle") == "Back to the question, before the model reads it"
    # only what taking back sends: the page also reads in the background (the model's icon, the Git summary)
    assert page.eval("calls.filter(c => c[0] === 'unqueue')") == [["unqueue", {"text": late, "queue_id": "q1"}]]
    assert page.eval(f"({{input: $('input').value, focus: document.activeElement.className, id: {card}.dataset.id,"
                     f" picked: {card}.querySelector('input[type=radio]:checked').value,"
                     f" typed: [...{card}.querySelectorAll('.custom-answer')].map(i => i.value)}})") \
        == {"input": "", "focus": "question-title raw", "id": "0123456789ab", "picked": "An original one",
            "typed": ["", "Reminders"]}
    # as history draws it, skipped: the questions, and that the person passed on them
    entry = {"type": "tool", "name": "request_user_input", "args": {"questions": QUESTIONS[1:]}, "done": True,
             "ok": True, "status": "Skipped", "output": "Skipped", "answers": []}
    page.eval("drawHistory(" + json.dumps([{"type": "user", "text": "Build Friday", "n": 0}, entry]) + ")")
    assert reply(page) == {"skipped": True, "bubbles": 1, "pairs": [[QUESTIONS[1]["title"]]]}
    assert not page.eval(f"Boolean({ASKED})")
    # a service from before the answers came as pairs sends them as one text, which is shown rather than lost
    entry = {**entry, "status": "Answered", "output": "What comes first? → Reminders"}
    del entry["answers"]
    page.eval("drawHistory(" + json.dumps([{"type": "user", "text": "Build Friday", "n": 0}, entry]) + ")")
    assert asked(page)["output"] == "What comes first? → Reminders" and reply(page) is None
    # a request the tool refused is a failure, open on what went wrong
    entry = {**entry, "ok": False, "status": "", "output": "Error: provide one to three questions"}
    page.eval("drawHistory(" + json.dumps([{"type": "user", "text": "Build Friday", "n": 0}, entry]) + ")")
    look = asked(page)
    assert look["open"] and look["output"] == "Error: provide one to three questions"


def test_wait_by_id_and_its_skip_list_the_original_questions(page):
    titles = [q["title"] for q in QUESTIONS]
    page.eval("view.asks.set('earlier', " + json.dumps(titles) + ");"
              "show({type:'user',text:'Continue',n:0}); show({type:'model_call'});"
              "show({type:'tool_start',name:'request_user_input',args:{wait:true,request_id:'earlier'}})")
    assert asked(page)["questions"] == titles
    page.eval("show({type:'tool_end',name:'request_user_input',ok:true,status:'Skipped',output:'Skipped'})")
    assert reply(page) == {"skipped": True, "bubbles": 1, "pairs": [[title] for title in titles]}


def test_waiting_for_an_answer_is_said_in_the_language_of_the_interface(page):
    ask(page)
    page.eval("setState({busy:true,model:'fake',project:null,questions:[{id:'q1',wait:true,questions:"
              + json.dumps(QUESTIONS) + "}]}); tick()")
    line = "document.querySelector('.turn.live > summary > .shimmer')"
    page.wait_for(f"{line}.textContent === 'Waiting for your answer'")
    assert not page.eval(f"{line}.classList.contains('model-status')")
    page.eval("freehandLanguage('zh')")
    page.wait_for(f"{line}.textContent === '等待你的回答'")
    page.eval("freehandLanguage('en')")


def test_the_answers_are_one_bubble_that_shows_two_lines_of_a_long_question(page):
    long = "Which of the three rollout plans should the checkout redesign follow? " * 6
    ask(page)
    page.eval("show(" + json.dumps({"type": "tool_end", "name": "request_user_input", "ok": True, "status": "Answered",
                                    "answers": [{"question": long, "answer": "The second"},
                                                {"question": "And the date?", "answer": "Friday"}]}) + ")")
    look = page.eval(f"""(() => {{
      const node = {REPLY}, bubbles = node.querySelectorAll(':scope > .text');
      const [first, second] = bubbles[0].querySelectorAll('.asked-pair'), box = (n) => n.getBoundingClientRect();
      const quote = first.querySelector('.asked-question'), line = parseFloat(getComputedStyle(quote).lineHeight);
      const folded = box(quote).height / line;
      quote.click();
      return {{folded, open: box(quote).height / line, hint: quote.title, bubbles: bubbles.length,
        rule: parseFloat(getComputedStyle(second).borderTopWidth),
        top: parseFloat(getComputedStyle(first).borderTopWidth),
        across: [box(second).left - box(bubbles[0]).left, box(bubbles[0]).right - box(second).right],
        below: box(second).top - box(first).bottom}};
    }})()""")
    # the question is there to say what the answer is to: two lines of it, all of it on a click and in the hint
    assert look["folded"] <= 2.1 < look["open"] and look["hint"] == long
    # answered in one go, so one bubble: a hairline from edge to edge sets one question apart from the next
    assert look["bubbles"] == 1 and look["rule"] >= 1 and look["top"] == 0
    assert max(look["across"]) < 2 and abs(look["below"]) < 1


def test_a_long_sentence_from_the_model_gives_way_to_the_clock_beside_it(page):
    page.set_viewport(640, 800)             # narrower than the sentence in any font, however wide its letters are
    start(page, description="Run checks")
    ui.click(page, ".turn.live > summary")                                    # folded again: the one line
    measure = """(() => {
      view.turnStart = Date.now() - 93000; tick();
      const row = document.querySelector('.turn.live > summary'), clock = row.querySelector('.took');
      const said = row.querySelector('.model-status');
      return {clock: clock.textContent, tall: clock.getBoundingClientRect().height,
        row: row.getBoundingClientRect().height, cut: said.scrollWidth > said.clientWidth, hint: row.title,
        inside: clock.getBoundingClientRect().right <= log.getBoundingClientRect().right};
    })()"""
    short = page.eval(measure)
    assert (short["clock"], short["cut"], short["hint"]) == ("1m 33s", False, "Run checks")
    long = "Add accept and reject verdicts, the local-only author flag and the fallback to self-implementation. " * 4
    page.eval("show({type:'tool_start',name:'bash',args:" + json.dumps({"command": "true", "description": long}) + "})")
    look = page.eval(measure)
    # the sentence is what is cut, with all the app keeps of it in the hint: the clock keeps its one line and the
    # row its height
    assert look["cut"], look
    assert look["hint"] == long[:120]
    assert look["inside"], look
    assert (look["clock"], look["tall"], look["row"]) == ("1m 33s", short["tall"], short["row"])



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
