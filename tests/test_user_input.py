"""Native questions are a capability of the front end, not of the provider."""
import json
import re
import threading
import time

import pytest

from fakes import FakeResponses, call, say
from freehand import control, questions, session
from repl_driver import Driver, wait_until


QUESTIONS = [{"title": "Export format?", "options": ["CSV", "JSON"]}, {"title": "File name?"}]


@pytest.fixture(autouse=True)
def skip_file_checkpoints(monkeypatch):
    # The five-second waits test question delivery, not how fast Git can snapshot the workspace.
    monkeypatch.setattr(control.Snapshots, "checkpoint", lambda self, label: None)


def ask(**kwargs):
    return call("request_user_input", 1, questions=QUESTIONS, **kwargs)


def start(tmp_path, srv, *, drafted=False):
    session.save_setting("api_base", srv.url)
    ctl = control.Controller(session.create(tmp_path, interactive=True), tmp_path, user_input=True)
    if drafted:
        def edit(event):
            if event.get("request") and event["type"] == "tool_end":
                ctl.questions.draft(event["request"], True)
        ctl.listeners.append(edit)
    ctl.send("Add export")
    return ctl


def tool_results(body):
    # Each result is followed by the line with its reference.
    return [json.loads(i["output"].rsplit("\n", 1)[0]) for i in body["input"]
            if i.get("type") == "function_call_output"]


def result(srv):
    return tool_results(srv.requests[1])[0]


def wait_for_first(body):
    results = tool_results(body)
    return [call("request_user_input", len(results) + 1, wait=True, request_id=results[0]["request_id"])]


def test_async_question_does_not_block_and_late_answer_is_a_new_message(tmp_path, isolated_home):
    srv = FakeResponses([[ask()], [say("Exporter ready.")], [say("Using CSV.")]])
    try:
        ctl = start(tmp_path, srv, drafted=True)
        ctl.worker.join(5)
        assert not ctl.busy
        assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash", "request_user_input"]
        assert "expire" in srv.requests[0]["tools"][1]["description"]
        request, = ctl.state()["questions"]
        assert result(srv) == {"status": "pending", "request_id": request["id"]}
        # the page keeps what was asked under this id, for the reply that will name it
        ended = next(e for e in ctl.buffer if e["type"] == "tool_end")
        drawn = next(e for e in control.history(ctl.dir) if e["type"] == "tool")
        assert ended["request"] == drawn["request"] == request["id"]
        ctl.answer(request["id"], ["CSV", "report.csv"])
        ctl.worker.join(5)
        assert ctl.state()["questions"] == []
        last = srv.requests[2]["input"][-1]
        assert last["role"] == "user" and "report.csv" in str(last) and request["id"] in str(last)
        with pytest.raises(control.ControlError):
            ctl.answer(request["id"], ["JSON", "report.json"])
        assert len(srv.requests) == 3
    finally:
        srv.close()


def test_an_answer_taken_back_before_the_model_reads_it_opens_its_question_again(tmp_path, isolated_home):
    srv = FakeResponses([[ask()], [say("Exporter ready.")]])
    try:
        ctl = start(tmp_path, srv, drafted=True)
        ctl.worker.join(5)
        request, = ctl.state()["questions"]
        ctl.busy = True                                   # the model works: the reply waits for its next step
        ctl.answer(request["id"], ["CSV", " report.csv "])
        reply, = ctl.state()["queued"]
        assert reply.startswith(f"Reply to {request['id']}:") and ctl.state()["questions"] == []
        ctl.unqueue(reply)
        state = next(e for e in reversed(ctl.buffer) if e["type"] == "unqueued")["state"]
        assert state["queued"] == [] and state["questions"] == [{**request, "draft": ["CSV", "report.csv"]}]
        ctl.answer(request["id"], ["JSON", "report.json"])            # answered again, under the same id
        assert ctl.state()["queued"] == [f"Reply to {request['id']}:\nExport format?\nJSON\nFile name?\nreport.json"]
        ctl.unqueue(ctl.state()["queued"][0])
        ctl.answer(request["id"], None)                               # a skip taken back holds no answer
        ctl.unqueue(ctl.state()["queued"][0])
        assert ctl.state()["questions"] == [{**request, "draft": None}]
        ctl.send("Also add tests")
        ctl.unqueue("Also add tests")                                 # a message is still only taken back
        assert ctl.state()["questions"] == [{**request, "draft": None}] and len(srv.requests) == 2
    finally:
        ctl.busy = False
        srv.close()


def test_sync_question_waits_for_valid_answer_not_a_queued_message(tmp_path, isolated_home):
    srv = FakeResponses([[ask(wait=True)], [say("Done.")]])
    try:
        ctl = start(tmp_path, srv)
        wait_until(lambda: ctl.state()["questions"])
        request, = ctl.state()["questions"]
        ctl.send("Also add tests")
        with pytest.raises(control.ControlError):
            ctl.answer(request["id"], ["JSON"])
        assert len(srv.requests) == 1
        answered_at = time.time()
        ctl.answer(request["id"], ["JSON", "demo.json"])
        ctl.worker.join(5)
        assert result(srv)["answers"] == [{"question": "Export format?", "answer": "JSON"},
                                          {"question": "File name?", "answer": "demo.json"}]
        assert "Also add tests" in str(srv.requests[1]["input"])
        assert not ctl.busy and not ctl.state()["questions"]
        # the page lays the pairs out itself, live and when the conversation is opened again
        pairs = [{"question": "Export format?", "answer": "JSON"}, {"question": "File name?", "answer": "demo.json"}]
        ended = next(e for e in ctl.buffer if e["type"] == "tool_end")
        assert (ended["status"], ended["answers"]) == ("Answered", pairs)
        drawn = next(e for e in control.history(ctl.dir) if e["type"] == "tool")
        assert (drawn["status"], drawn["answers"]) == ("Answered", pairs)
        assert ended["request"] == drawn["request"] == ""       # answered in place: no later reply to match
        assert 0 < drawn["asked_at"] <= answered_at              # so the wait is not counted as the model's work
    finally:
        srv.close()


def test_terminal_answer_preserves_the_composer(tmp_path, isolated_home):
    srv = FakeResponses([[ask(wait=True)], [say("Saved.")]])
    try:
        session.save_setting("api_base", srv.url)
        drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
        drv.send("Add export\r")
        wait_until(lambda: drv.app.questions.snapshot(), timeout=5)
        drv.send("my draft\x1bOQ")  # F2 opens the answer buffer
        wait_until(lambda: drv.app.prompt.question, timeout=3)
        drv.send("\x1b[B\rreport.csv\r")
        drv.wait_idle(5)
        assert drv.app.prompt.buffer.text == "my draft"
        assert result(srv)["answers"][0]["answer"] == "CSV"
        drv.send("\x03")
        drv.quit()
    finally:
        srv.close()


def answering(tmp_path, srv):
    """The terminal interface with the two questions open in its answer panel."""
    session.save_setting("api_base", srv.url)
    drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
    drv.send("Add export\r")
    wait_until(lambda: drv.app.questions.snapshot(), timeout=5)
    drv.send("\x1bOQ")                                     # F2
    wait_until(lambda: drv.app.prompt.question, timeout=3)
    return drv


def shown(drv, index, text):
    prompt = drv.app.prompt
    wait_until(lambda: prompt.question and prompt.at == index and prompt.answer.text == text, timeout=3,
               what=f"question {index + 1} holding {text!r}")


def test_terminal_arrows_and_tab_move_between_questions_and_keep_each_answer(tmp_path, isolated_home):
    srv = FakeResponses([[ask(wait=True)], [say("Saved.")]])
    try:
        drv = answering(tmp_path, srv)
        drv.send("\x1b[B")                                 # Down picks the first choice
        shown(drv, 0, "CSV")
        drv.send("\x1b[C")                                 # Right: a choice is not text to move in
        shown(drv, 1, "")
        drv.send("report.csv")
        shown(drv, 1, "report.csv")
        drv.send("\x1b[D")                                 # Left moves in what was typed first
        wait_until(lambda: drv.app.prompt.answer.cursor_position == len("report.cs"), timeout=3)
        assert drv.app.prompt.at == 1
        drv.send("\x1b[Z")                                 # Shift+Tab always goes back
        shown(drv, 0, "CSV")
        drv.send("\x1b[B")
        shown(drv, 0, "JSON")
        drv.send("\t")
        shown(drv, 1, "report.csv")
        drv.send("\x1b[H\x1b[D")                           # at the start of the text, Left has nowhere else to go
        shown(drv, 0, "JSON")
        assert len(srv.requests) == 1
        drv.send("\r")                                     # nothing is left unanswered: Enter sends
        drv.wait_idle(5)
        assert result(srv)["answers"] == [{"question": "Export format?", "answer": "JSON"},
                                          {"question": "File name?", "answer": "report.csv"}]
        drv.quit()
    finally:
        srv.close()


def test_terminal_enter_goes_to_the_unanswered_question_and_leaving_keeps_what_was_typed(tmp_path, isolated_home):
    srv = FakeResponses([[ask(wait=True)], [say("Saved.")]])
    try:
        drv = answering(tmp_path, srv)
        drv.send("\x1b[C")
        shown(drv, 1, "")
        drv.send("demo.json")
        shown(drv, 1, "demo.json")
        drv.send("\x1b")                                   # Esc goes back to the message
        wait_until(lambda: drv.app.prompt.question is None, timeout=3)
        drv.send("\x1bOQ")
        shown(drv, 1, "demo.json")                         # F2 comes back to the same question and its answer
        drv.send("\r")
        shown(drv, 0, "")                                  # the first one has no answer yet
        drv.send("\r")                                     # and an empty answer is not one
        time.sleep(0.3)
        assert drv.app.prompt.question and drv.app.prompt.at == 0 and len(srv.requests) == 1
        drv.send("\x1b[B\r")
        drv.wait_idle(5)
        assert result(srv)["answers"] == [{"question": "Export format?", "answer": "CSV"},
                                          {"question": "File name?", "answer": "demo.json"}]
        drv.quit()
    finally:
        srv.close()


def test_terminal_thread_shows_each_answer_under_its_question_and_worked_for_leaves_the_wait_out(
        tmp_path, isolated_home):
    srv = FakeResponses([[ask(wait=True)], [say("Saved.")]])
    try:
        began = time.time()
        drv = answering(tmp_path, srv)
        time.sleep(2)                                      # the person thinks; the model does nothing meanwhile
        drv.send("\x1b[B\rdemo.json\r")
        drv.wait_idle(5)
        total, out = time.time() - began, drv.out
        assert "Asked 2 questions" in out and "Export format? →" not in out
        assert re.search(r"Export format\?\s*\n.*› CSV\s*\n.*File name\?\s*\n.*› demo\.json", out)
        minutes, seconds = re.search(r"Worked for (?:(\d+)m )?(\d+)s", out).groups()
        assert drv.app.renderer.waited >= 2
        assert int(minutes or 0) * 60 + int(seconds) <= total - drv.app.renderer.waited + 1
        directory = drv.app.dir
        drv.quit()
        again = Driver(directory, tmp_path)                # the same exchange when the session is opened again
        assert re.search(r"Asked 2 questions\s*\n.*Export format\?\s*\n.*› CSV", again.out)
        again.quit()
    finally:
        srv.close()


def drafted_terminal(tmp_path, *steps):
    """Pick a format, leave the panel and let the model finish before sending the answer."""
    release = threading.Event()

    def finish(body):
        release.wait(10)
        return [say("A draft is ready.")]

    srv = FakeResponses([[ask()], finish, *steps])
    try:
        drv = answering(tmp_path, srv)
        drv.send("\x1b[B\x1bOQ")
        wait_until(lambda: drv.app.prompt.question is None)
        release.set()
        drv.wait_idle(5)
        return drv, srv
    except Exception:
        release.set()
        srv.close()
        raise


def test_terminal_shows_a_late_answer_as_the_persons_reply_and_a_skip_with_its_question(tmp_path, isolated_home):
    drv, srv = drafted_terminal(tmp_path, [say("Updated.")], [ask(wait=True)], [say("Left as it is.")])
    try:
        request, = drv.app.questions.snapshot()
        assert re.search(r"Asked 2 questions\s*\n.*Export format\?\s*\n.*File name\?", drv.out)
        started = drv.app.turns_started
        drv.send("\x1bOQ")
        shown(drv, 0, "CSV")
        drv.send("\rlate.csv\r")
        wait_until(lambda: drv.app.turns_started > started, timeout=5)
        drv.wait_idle(5)
        reply = drv.out[drv.out.index("A draft is ready."):]
        assert re.search(r"Export format\?\s*\n\s*› CSV\s*\n\s*File name\?\s*\n\s*› late\.csv", reply)
        assert "Reply to" not in drv.out and request["id"] not in drv.out
        sent = str(srv.requests[2]["input"][-1])           # the model still gets the message as it always was
        assert f"Reply to {request['id']}:" in sent and "late.csv" in sent

        started = drv.app.turns_started
        drv.send("Again\r")
        wait_until(lambda: drv.app.questions.snapshot(), timeout=5)
        drv.send("\x1bOQ")
        wait_until(lambda: drv.app.prompt.question, timeout=3)
        drv.send("\x1bOR")                                 # F3 skips the request
        drv.wait_idle(5)
        skipped = drv.out[drv.out.index("Updated."):]
        assert re.search(r"Asked 2 questions\s*\n.*Export format\?\s*\n.*File name\?\s*\n.*› Skipped", skipped)
        drv.quit()
    finally:
        srv.close()


def test_terminal_up_takes_an_answer_back_to_its_question_not_into_the_input(tmp_path, isolated_home):
    drv, srv = drafted_terminal(tmp_path)
    try:
        request, = drv.app.questions.snapshot()
        drv.app.busy = True                                # the model works: an answer waits for its next step
        drv.send("\x1bOQ")
        shown(drv, 0, "CSV")
        drv.send("\rlate.csv\r")
        wait_until(lambda: drv.app.queued, timeout=3)
        assert drv.app.queued[0].startswith(f"Reply to {request['id']}:") and not drv.app.questions.snapshot()
        drv.send("\x1b[A")                                 # ↑ on the empty input takes it back
        shown(drv, 0, "CSV")                               # the questions again, as they were answered
        assert drv.app.prompt.answers == ["CSV", "late.csv"]
        assert drv.app.prompt.buffer.text == "" and not drv.app.queued
        drv.send("\x1b[B\r")                               # the other choice, then on: nothing is left to answer
        wait_until(lambda: drv.app.queued, timeout=3)
        assert drv.app.queued == [f"Reply to {request['id']}:\nExport format?\nJSON\nFile name?\nlate.csv"]
        assert drv.app.agent.unqueue(drv.app.queued.pop())
        drv.app.busy = False
        drv.quit()
    finally:
        srv.close()


def test_stop_releases_the_wait_and_rejects_late_answers(tmp_path, isolated_home):
    srv = FakeResponses([[ask(wait=True)]])
    try:
        ctl = start(tmp_path, srv)
        wait_until(lambda: ctl.state()["questions"])
        request, = ctl.state()["questions"]
        ctl.interrupt()
        ctl.worker.join(5)
        assert not ctl.busy and not ctl.agent.provider.open_calls(ctl.agent.items)
        with pytest.raises(control.ControlError):
            ctl.answer(request["id"], ["CSV", "stale.csv"])
        assert len(srv.requests) == 1
    finally:
        srv.close()


def test_invalid_request_and_explicit_skip(tmp_path, isolated_home):
    srv = FakeResponses([[ask(wait="false")], [ask(wait=True)], [say("OK")]])
    try:
        ctl = start(tmp_path, srv)
        wait_until(lambda: ctl.state()["questions"])
        ctl.answer(ctl.state()["questions"][0]["id"], None)
        ctl.worker.join(5)
        assert "boolean wait" in str(srv.requests[1]["input"])
        assert "skipped" in str(srv.requests[2]["input"])
    finally:
        srv.close()


def test_answer_during_work_reaches_the_next_step_once(tmp_path, isolated_home):
    srv = FakeResponses([[ask()], [call("bash", 2, command="echo ready")], [say("Saved.")]])
    try:
        session.save_setting("api_base", srv.url)
        ctl = control.Controller(session.create(tmp_path, interactive=True), tmp_path, user_input=True)

        def answer_during_command(event):
            if event["type"] == "tool_start" and event["name"] == "bash":
                request, = ctl.state()["questions"]
                ctl.answer(request["id"], ["CSV", "report.csv"])

        ctl.listeners.append(answer_during_command)
        ctl.send("Add export")
        ctl.worker.join(5)
        assert len(srv.requests) == 3
        assert str(srv.requests[-1]["input"]).count("report.csv") == 1
        assert not ctl.busy and not ctl.state()["questions"]
    finally:
        srv.close()


def test_disabled_questions_are_neither_advertised_nor_executed(tmp_path, isolated_home):
    session.save_setting("request_user_input", False)
    srv = FakeResponses([[ask()], [say("Done.")]])
    try:
        ctl = start(tmp_path, srv)
        ctl.worker.join(5)
        body = srv.requests[0]
        assert [t["name"] for t in body["tools"]] == ["bash"]
        assert "request_user_input" not in body["instructions"]
        assert "unknown tool request_user_input" in str(srv.requests[1]["input"])
        assert not ctl.state()["questions"]
    finally:
        srv.close()


def test_session_can_reenable_questions(tmp_path, isolated_home):
    session.save_setting("request_user_input", False)
    directory = session.create(tmp_path, interactive=True, overrides={"request_user_input": True})
    ctl = control.Controller(directory, tmp_path, user_input=True)
    assert "request_user_input" in ctl.agent.prompt
    assert "request_user_input" in [t["name"] for t in ctl.agent.tools]
    assert session.read_settings()["request_user_input"] is False


def test_headless_followup_does_not_advertise_or_run_the_tool(tmp_path, isolated_home):
    srv = FakeResponses([[say("Ready.")], [ask(wait=True)], [say("Done.")]])
    try:
        ctl = start(tmp_path, srv)
        ctl.worker.join(5)
        assert "request_user_input" in srv.requests[0]["instructions"]
        ctl.agent.submit("Continue unattended", interactive=False)
        body = srv.requests[1]
        assert [t["name"] for t in body["tools"]] == ["bash"]
        assert "request_user_input" not in body["instructions"]
        assert "unknown tool request_user_input" in str(srv.requests[2]["input"])
        assert not ctl.state()["questions"]
    finally:
        srv.close()


def test_a_long_answer_wraps_under_itself_not_under_its_question():
    import io

    from rich.console import Console

    from freehand import ui
    out = io.StringIO()
    Console(file=out, width=30, color_system=None).print(ui.Answered(
        "Asked 1 question", [("Which rounding rule?", "Discount the raw total, then round once")]))
    assert out.getvalue().splitlines() == [
        "Asked 1 question", "Which rounding rule?", "› Discount the raw total, then", "  round once"]


def test_only_a_request_that_did_not_wait_names_itself_for_a_later_reply():
    pending_id = questions.pending_id
    assert pending_id(json.dumps({"status": "pending", "request_id": "0123456789ab"})) == "0123456789ab"
    assert pending_id(json.dumps({"status": "skipped", "request_id": "0123456789ab"})) == ""
    assert pending_id(json.dumps({"status": "answered", "request_id": "0123456789ab", "answers": []})) == ""
    assert pending_id("Error: provide one to three questions") == "" and pending_id("[]") == ""


def test_only_an_answered_request_has_pairs_to_lay_out():
    answered = questions.answered
    assert answered(json.dumps({"status": "pending", "request_id": "k"})) == []
    assert answered(json.dumps({"status": "skipped", "request_id": "k"})) == []
    assert answered("Error: provide one to three questions") == []
    assert answered(json.dumps({"status": "answered", "answers": [{"question": "Q?", "answer": "A"}]})) \
        == [{"question": "Q?", "answer": "A"}]


@pytest.mark.parametrize("answers", [["JSON", "report.json"], None])
def test_rephrasing_does_not_create_a_second_request_and_wait_reuses_the_first(tmp_path, isolated_home, answers):
    retry = [{"title": "Which format?"}, {"title": "What name?"}, {"title": "Include totals?"}]
    srv = FakeResponses([[ask()], [call("request_user_input", 2, questions=retry, wait=True)], wait_for_first,
                         [say("Noted.")]])
    try:
        ctl = start(tmp_path, srv)
        wait_until(lambda: any(q["wait"] for q in ctl.state()["questions"]) or not ctl.busy)
        request, = ctl.state()["questions"]
        assert request == {"id": result(srv)["request_id"], "questions": QUESTIONS, "wait": True}
        refused = tool_results(srv.requests[2])[-1]
        assert refused["status"] == "already_pending"
        assert refused["pending"] == [{"request_id": request["id"], "questions": [q["title"] for q in QUESTIONS]}]
        ctl.answer(request["id"], answers)
        ctl.worker.join(5)
        assert not ctl.busy and not ctl.state()["questions"]
        final = tool_results(srv.requests[3])[-1]
        assert final["request_id"] == request["id"]
        assert final["status"] == ("answered" if answers else "skipped")
        if answers:
            assert [a["answer"] for a in final["answers"]] == answers
            assert str(srv.requests[3]["input"]).count("report.json") == 1
        assert not any("Reply to " in str(i) for i in srv.requests[3]["input"])
    finally:
        ctl.interrupt()
        srv.close()


@pytest.mark.parametrize("answers", [["JSON", "early.json"], None])
def test_reply_just_before_wait_reaches_model_once_as_a_message(tmp_path, isolated_home, answers):
    srv = FakeResponses([[ask()], wait_for_first, [say("Received.")]])
    try:
        session.save_setting("api_base", srv.url)
        ctl = control.Controller(session.create(tmp_path, interactive=True), tmp_path, user_input=True)

        def answer_before_wait(event):
            if event["type"] == "tool_start" and "request_id" in event["args"]:
                ctl.answer(event["args"]["request_id"], answers)

        ctl.listeners.append(answer_before_wait)
        ctl.send("Add export")
        ctl.worker.join(5)
        assert not ctl.busy and not ctl.state()["questions"]
        last = srv.requests[2]
        stale = tool_results(last)[-1]
        assert stale["status"] == "not_pending" and "answers" not in stale
        assert stale["request_id"] == result(srv)["request_id"]
        assert str(last["input"]).count("Reply to " + stale["request_id"]) == 1
        assert str(last["input"]).count("early.json" if answers else "Skipped.") == 1
    finally:
        ctl.interrupt()
        srv.close()


def test_append_is_explicit_and_rejects_a_mixed_duplicate_group(tmp_path, isolated_home):
    extra = [{"title": "Include totals?"}]
    mixed = [{"title": QUESTIONS[0]["title"]}] + extra
    srv = FakeResponses([[ask()], [call("request_user_input", 2, questions=extra)],
                         [call("request_user_input", 3, questions=mixed, append=True)],
                         [call("request_user_input", 4, questions=extra, append=True)], wait_for_first])
    try:
        ctl = start(tmp_path, srv)
        wait_until(lambda: any(q["wait"] for q in ctl.state()["questions"]) or not ctl.busy)
        first, second = ctl.state()["questions"]
        assert first["wait"] and not second["wait"] and second["questions"] == extra
        assert first["id"] != second["id"]
        results = tool_results(srv.requests[4])
        assert [r["status"] for r in results] == ["pending", "already_pending", "already_pending", "pending"]
        assert results[-1]["request_id"] == second["id"]
        ctl.interrupt()
        ctl.worker.join(5)
        assert not ctl.busy and not ctl.state()["questions"]
        for request in (first, second):
            with pytest.raises(control.ControlError, match="no longer pending"):
                ctl.answer(request["id"], None)
    finally:
        ctl.interrupt()
        srv.close()


@pytest.mark.parametrize("args", [
    {}, {"request_id": "a"}, {"request_id": "a", "wait": False}, {"request_id": "", "wait": True},
    {"request_id": "a", "wait": True, "questions": QUESTIONS}, {"request_id": "a", "wait": True, "append": True},
    {"questions": QUESTIONS, "append": "false"}, {"append": True},
])
def test_wait_and_append_validate_distinct_argument_shapes(args):
    with pytest.raises(ValueError):
        questions.validate(args)


def test_wait_by_id_never_selects_another_group_or_reuses_a_previous_answer(tmp_path, isolated_home):
    def wait_for_second(body):
        return [call("request_user_input", 4, wait=True, request_id=tool_results(body)[1]["request_id"])]

    extra = [{"title": "Run tests?"}]
    srv = FakeResponses([[ask()], [call("request_user_input", 2, questions=extra, append=True)],
                         [call("request_user_input", 3, request_id="unknown", wait=True)], wait_for_second,
                         wait_for_first, [say("Done.")]])
    try:
        ctl = start(tmp_path, srv)
        wait_until(lambda: any(q["wait"] for q in ctl.state()["questions"]) or not ctl.busy)
        second, first = ctl.state()["questions"]
        assert second["wait"] and second["questions"] == extra and not first["wait"]
        assert tool_results(srv.requests[3])[-1]["status"] == "not_pending"
        ctl.answer(second["id"], ["No"])
        wait_until(lambda: any(q["wait"] for q in ctl.state()["questions"]) or not ctl.busy)
        assert ctl.state()["questions"] == [{**first, "wait": True}]
        ctl.answer(first["id"], None)
        ctl.worker.join(5)
        assert not ctl.busy and not ctl.state()["questions"]
        a, b = tool_results(srv.requests[-1])[-2:]
        assert a["request_id"] == second["id"] and a["answers"] == [{"question": "Run tests?", "answer": "No"}]
        assert b == {"request_id": first["id"], "status": "skipped"}
    finally:
        ctl.interrupt()
        srv.close()


def test_untouched_requests_expire_before_the_next_queued_turn(tmp_path, isolated_home):
    def old_wait(body):
        return [call("request_user_input", 2, wait=True, request_id=tool_results(body)[0]["request_id"])]

    srv = FakeResponses([[ask()], [say("Ready.")], old_wait, [ask(wait=True)], [say("Done.")]])
    try:
        session.save_setting("api_base", srv.url)
        ctl = control.Controller(session.create(tmp_path, interactive=True), tmp_path, user_input=True)

        def queue_next(event):
            if event["type"] == "tool_end" and event.get("request"):
                ctl.send("Next task", mode="queue")

        ctl.listeners.append(queue_next)
        ctl.send("Add export")
        wait_until(lambda: any(q["wait"] for q in ctl.questions.snapshot()) or not ctl.busy)
        old = result(srv)["request_id"]
        current, = ctl.questions.snapshot()
        assert old != current["id"] and len(srv.requests) == 4
        assert tool_results(srv.requests[3])[-1]["status"] == "not_pending"
        assert "Reply to " not in str(srv.requests[3]["input"])
        with pytest.raises(control.ControlError, match="no longer pending"):
            ctl.answer(old, ["CSV", "stale.csv"])
        ctl.answer(current["id"], ["JSON", "new.json"])
        ctl.worker.join(5)
        assert not ctl.busy and not ctl.questions.snapshot()
        assert str(srv.requests[-1]["input"]).count("new.json") == 1
    finally:
        ctl.interrupt()
        srv.close()


def test_only_groups_drafted_at_the_end_of_their_own_turn_survive():
    sent, changes = [], []
    box = questions.Questions(threading.RLock(), lambda: changes.append(box.snapshot()), sent.append)

    def ask_group(title):
        return json.loads(box({"questions": [{"title": title}], "append": True}, lambda: None))["request_id"]

    first, cleared, last = map(ask_group, ("Format?", "Name?", "Include totals?"))
    box.draft(first, True)
    box.draft(cleared, True)
    box.draft(cleared, False)
    box.draft(last, True)
    assert len(changes) == 3
    box.finish_turn(True)
    assert len(changes) == 4 and [r["id"] for r in changes[-1]] == [first, last]
    box.draft(cleared, True)
    box.draft(first, False)
    ask_group("Next turn?")
    box.finish_turn(True)
    assert [r["id"] for r in box.snapshot()] == [first, last]
    assert not sent
    box.clear()
    box.finish_turn(True)
    assert not box.snapshot()


def test_late_draft_checks_cannot_preserve_a_different_group_or_hold_up_stop():
    box = questions.Questions(threading.RLock(), lambda: None, lambda _: pytest.fail("Unexpected answer"))
    checks = []
    box.watch(checks.append)
    box({"questions": QUESTIONS}, lambda: None)
    box.finish_turn(True)  # No reply from a sleeping window.
    assert not box.snapshot()
    box({"questions": QUESTIONS}, lambda: None)
    key = box.snapshot()[0]["id"]
    worker = threading.Thread(target=box.finish_turn, args=(True,))
    worker.start()
    wait_until(lambda: len(checks) == 2)
    box.report_drafts(checks[0]["check"], [key])
    box.unwatch(checks.append)
    worker.join(0.5)
    assert not worker.is_alive() and not box.snapshot()
    box.watch(checks.append)
    box({"questions": QUESTIONS}, lambda: None)
    worker = threading.Thread(target=box.finish_turn, args=(True,))
    worker.start()
    wait_until(lambda: len(checks) == 3)
    box.clear()
    worker.join(0.5)
    assert not worker.is_alive() and not box.snapshot()


def test_unsuccessful_turn_and_reopened_answers_are_not_expired():
    sent = []
    box = questions.Questions(threading.RLock(), lambda: None, sent.append)
    box({"questions": QUESTIONS}, lambda: None)
    box.finish_turn(False)
    first, = box.snapshot()
    box({"questions": [{"title": "Run tests?"}], "append": True}, lambda: None)
    second = box.snapshot()[1]
    box.answer(second["id"], ["Yes"])
    assert box.reopen(sent.pop())
    box.finish_turn(True)
    assert box.snapshot() == [first, {**second, "draft": ["Yes"]}]
    assert not sent


@pytest.mark.parametrize("draft", ["", "cleared", "choice", "text"])
def test_terminal_expires_only_untouched_requests_and_keeps_the_editor(tmp_path, isolated_home, draft):
    release = threading.Event()

    def finish(body):
        release.wait(10)
        return [say("Ready.")]

    extra = call("request_user_input", 2, questions=[{"title": "Optional?"}], append=True)
    srv = FakeResponses([[ask()], [extra], finish, [say("Saved.")]])
    try:
        session.save_setting("api_base", srv.url)
        drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
        drv.send("Add export\r")
        wait_until(lambda: len(drv.app.questions.snapshot()) == 2)
        drv.send("composer\x1bOQ")
        prompt = drv.app.prompt
        wait_until(lambda: prompt.question)
        if draft == "choice":
            drv.send("\x1b[B\r")
            shown(drv, 1, "")
        elif draft == "cleared":
            drv.send("x\t")
            shown(drv, 1, "")
            drv.send("\x1b[Z\x7f")
            shown(drv, 0, "")
        elif draft:
            drv.send("Custom\x1b[D")
            wait_until(lambda: prompt.answer.cursor_position == 5)
        release.set()
        drv.wait_idle(5)
        assert len(srv.requests) == 3 and prompt.buffer.text == "composer"
        if draft in ("choice", "text"):
            assert drv.app.questions.snapshot() == [prompt.question]
            assert prompt.app.layout.has_focus(prompt.answer)
            if draft == "choice":
                assert prompt.answers == ["CSV", ""] and prompt.at == 1 and not prompt.answer.text
            else:
                assert prompt.answer.text == "Custom" and prompt.answer.cursor_position == 5
                drv.send("\r")
            drv.send("report.csv\r")
            wait_until(lambda: len(srv.requests) == 4)
            drv.wait_idle(5)
            assert str(srv.requests[-1]["input"]).count("report.csv") == 1
        assert not drv.app.questions.snapshot()
        wait_until(lambda: prompt.question is None and prompt.app.layout.has_focus(prompt.buffer))
        drv.send("\x03")
        drv.quit()
    finally:
        release.set()
        srv.close()


def test_terminal_wait_by_id_displays_the_original_titles_and_no_tool_json(tmp_path, isolated_home):
    retry = call("request_user_input", 2, questions=[{"title": "Format again?"}])
    srv = FakeResponses([[ask()], [retry], wait_for_first, [say("Done.")]])
    try:
        drv = answering(tmp_path, srv)
        wait_until(lambda: drv.app.questions.snapshot()[0]["wait"])
        drv.send("\x1bOR")
        drv.wait_idle(5)
        assert "already_pending" not in drv.out and "Asked 0 questions" not in drv.out
        assert re.search(r"Export format\?\s*\n.*File name\?\s*\n.*› Skipped", drv.out)
        drv.quit()
    finally:
        srv.close()
