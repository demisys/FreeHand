"""Offline checks for the rewind benchmark: planted bugs, cut points and an interpreter that outlives its clients."""
from contextlib import contextmanager
import json
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

from fake_providers import text as said, tool_use
from freehand.runtime import claude
from test_claude import StandIn, installed

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark-rewind.py"
bench = SimpleNamespace(**runpy.run_path(str(SCRIPT)))


@pytest.fixture(scope="module")
def task(tmp_path_factory):
    if subprocess.run(["git", "cat-file", "-e", bench.BASE], cwd=bench.ROOT, stderr=subprocess.DEVNULL).returncode:
        pytest.skip("the history with the planted bugs is not here")
    work, private = tmp_path_factory.mktemp("work"), tmp_path_factory.mktemp("private")
    return bench.Task(work, private)


@pytest.mark.parametrize("number", range(len(bench.BUGS)), ids=[bug[0] for bug in bench.BUGS])
def test_a_planted_bug_fails_its_tests_until_it_is_fixed(task, tmp_path, number):
    def package(name, bugs):
        target = tmp_path / name
        bench.export(target.parent)
        shutil.move(tmp_path / "src/freehand", target)
        bench.plant(target, bugs)
        return target

    tests = bench.BUGS[number][3].split()
    task.package = package("broken", bench.BUGS[number:])
    assert not task.passes(tests)
    # Later bugs are still there when this one is graded: they must not fail its tests.
    task.package = package("fixed", bench.BUGS[number + 1:])
    assert task.passes(tests)


def test_recall_is_graded_against_what_was_changed(tmp_path):
    code = "class A:\n    def f(self):\n        return 1\n\n    def g(self):\n        return 1\n"
    (tmp_path / "a.py").write_text(code)
    before = bench.functions(tmp_path)
    (tmp_path / "a.py").write_text(code.replace("1", "2", 1))
    after = bench.functions(tmp_path)
    changed = {key for key in after if after[key] != before[key]}
    assert changed == {("a.py", "f"), ("a.py", None)}
    answer = {"1": ["a.py", "f"], "2": ["a.py", "g"], "3": None}
    assert bench.Task.recalled(json.dumps(answer), [changed] * 4) == {"1": True, "2": False, "3": False, "4": False}
    assert bench.Task.recalled('{"1": null, "2": ["a.py", "f"]}', [set()] * 3) == {"1": True, "2": False, "3": False}
    assert bench.Task.recalled("no idea", [changed]) == {"valid": False}


def entry(kind, uuid, *content):
    return {"type": kind, "uuid": uuid, "message": {"content": list(content)}}


def result(number):
    return {"type": "tool_result", "tool_use_id": str(number),
            "content": [{"type": "text", "text": f"[exit 0, 1s] [cell 9]\n[exit 0, 1s] [cell {number}]\n[harness]"}]}


def test_cut_points_keep_parallel_results_together():
    text = {"type": "text", "text": "OK"}
    entries = [{"type": "attachment"}, entry("user", "u0", text), entry("assistant", "a0", text),
               entry("assistant", "a1"), entry("user", "r1", result(1)), {"type": "attachment"},
               entry("assistant", "a2"), entry("user", "r2", result(2)), entry("assistant", "a3"),
               entry("user", "r3", result(3))]
    for item, reply in zip([e for e in entries if e["type"] == "assistant"], ("m0", "m1", "m1", "m2")):
        item["message"]["id"] = reply
    assert [bench.cut_point(entries, n) for n in range(4)] == ["a0", "r2", "r2", "r3"]
    with pytest.raises(RuntimeError, match="cell 9"):
        bench.cut_point(entries, 9)


def test_a_cell_can_rewind_and_the_interpreter_outlives_its_client(tmp_path):
    # Unix socket paths are short; pytest's directories are not.
    folder = Path(tempfile.mkdtemp(prefix="freehand-test-", dir="/tmp"))
    path = folder / "python.sock"
    calls = 0

    def client():
        proc = subprocess.Popen([sys.executable, bench.SERVER, "--connect", path], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True)

        def call(code, shown=(0,)):
            nonlocal calls
            calls += 1
            state = {"calls": calls, "cells": shown, "status": f"[status {calls}]"}
            (tmp_path / "state.json").write_text(json.dumps(state))
            message = dict(jsonrpc="2.0", id=calls, method="tools/call",
                           params=dict(name="python", arguments={"code": code}))
            print(json.dumps(message), file=proc.stdin, flush=True)
        return proc, call

    def text(proc):
        return json.loads(proc.stdout.readline())["result"]["content"][0]["text"]

    try:
        with bench.interpreter(tmp_path, path, tmp_path):
            proc, call = client()
            call("x = 41")
            assert text(proc).endswith("[cell 1]\n[status 1]")
            call("import importlib.util; print(importlib.util.find_spec('freehand'), 'b', 'c', sep='\\n')", [0, 1])
            assert text(proc).startswith("None\nb\nc\n")
            call("import os; print(os.environ['FREEHAND_HOME'], os.path.expanduser('~'))", [0, 1])
            assert text(proc).startswith(f"{folder}/freehand-home {folder}/home\n")
            assert path.stat().st_mode & 0o777 == 0o600
            for code, problem in (("context.rewind(2, 'n')", "to must be 0 or a cell of an earlier reply"),
                                  ("context.rewind(1, ' ')", "notes must not be empty"),
                                  ("context.rewind(1, 'n', keep=[1])", "stays in the conversation"),
                                  ("context.rewind(1, 'n', keep=[(2, 9, 10)])", "nothing in cell 2, lines 9-10"),
                                  ("context.rewind(1, 'n', keep=[(2, 3, 1)])", "counted from 1"),
                                  ("context.rewind(1, 'n'); context.rewind(1, 'm')", "already asked"),
                                  ("context.rewind(1, 'n'); 1 / 0", "[not rewound, because this cell failed]")):
                call(code, [0, 1])
                assert problem in text(proc)
            call("context.rewind(1, 'x: ' + context.output(2)[:4], keep=[2, (2, 2, 3)])", [0, 1])
            request = tmp_path / "rewind.json"  # instead of a reply
            while not request.exists():
                time.sleep(0.01)
            assert json.loads(request.read_text()) == {
                "to": 1, "notes": "x: None", "kept": "[cell 2]\nNone\nb\nc\n\n[cell 2, lines 2-3]\nb\nc\n"}
            print('{"half a', end="", file=proc.stdin, flush=True)
            proc.kill()
            proc.wait()
            proc, call = client()
            call("x + 1")
            assert text(proc).startswith("42\n")
            call("context.output(2), context.inventory()", [0, 1])  # a removed result can still be copied
            assert text(proc).startswith("('None\\nb\\nc\\n', [(1, 0)])")
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0
        assert not path.exists()                                    # so that the next one can use the name
    finally:
        shutil.rmtree(folder)


def test_a_trial_counts_with_the_prices_of_its_model():
    counted, window = dict(bench.RATES), bench.use_prices.__globals__["WINDOW"]
    totals = dict(uncached=1e6, cache_write=1e6, cached=1e6, output=1e6)
    try:
        bench.use_prices("claude-opus-5-6")
        assert bench.RATES == pytest.approx(counted)
        bench.use_prices("claude-sonnet-5-6")
        assert bench.cost(totals) == pytest.approx(2 + 4 + 0.1 + 10)
        with pytest.raises(ValueError, match="not known"):
            bench.use_prices("claude-next")
    finally:
        bench.RATES.update(counted)
        bench.use_prices.__globals__["WINDOW"] = window


@pytest.mark.parametrize("end", [" Use it", "", "\n"])
def test_an_address_is_removed_wherever_its_sentence_ends(end):
    saved = json.dumps({"text": f"The user's email address is someone@example.com.{end}"})
    assert "someone" not in bench.without_account(saved) and json.loads(bench.without_account(saved))


def test_freehand_keeps_the_conversation_and_its_records(tmp_path, monkeypatch):
    service = installed(StandIn, tmp_path, monkeypatch)
    monkeypatch.setattr(claude, "ClaudeCode", claude.ClaudeCode)        # the benchmark replaces it
    monkeypatch.setenv("PATH", f"{Path(sys.prefix) / 'bin'}:{bench.os.environ['PATH']}")
    out, work = tmp_path / "out", tmp_path / "work"
    out.mkdir()
    # The cells work on Freehand's own code, so they must not find the person's sign-in either.
    code = "import importlib.util, os; print(importlib.util.find_spec('freehand'), os.environ['FREEHAND_HOME'])"
    look = tool_use("mcp__freehand__python", 1, code=code)
    peek = tool_use("mcp__freehand__python", 2, code="import os; print(os.environ['FREEHAND_CONTEXT'])")
    # What Claude Code saves, under the folder it derives from the working directory.
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    saved = tmp_path / "config/projects" / re.sub(r"[^a-zA-Z0-9]", "-", str(work)) / "one.jsonl"
    saved.parent.mkdir(parents=True)
    known = "The user's email address is someone@example.com. Use this email address only to identify the user."
    message = {"id": "m", "usage": {"input_tokens": 5, "output_tokens": 7}, "content": [said(known)]}
    saved.write_text(json.dumps({"type": "assistant", "message": message}) + "\n")
    service.script({"content": [look]}, {"content": [said("OK")]}, {"content": [said("Fixed")]}, {"content": [peek]},
                   {"error": [429, "limit reached for someone@example.com"]})
    talk = bench.FreehandConversation("claude-opus-5-6", "high", work, out, tmp_path / "harness", 5)
    try:
        assert talk.submit("Look") == ("replied", "OK")
        assert talk.submit("Fix it") == ("replied", "Fixed")
        totals = talk.totals()
        assert talk.shown_cost == pytest.approx(bench.cost(totals))
        assert talk.submit("And this")[0] == "error"
        assert talk.totals()["saw_answers"]
    finally:
        talk.close()
    counted = [totals[key] for key in ("uncached", "cached", "output", "context")]
    assert counted == [300, 2550, 120, 950]
    assert totals["max_context"] == 950 and not totals["saw_answers"]
    assert totals["claude_code"]["model_calls"] == 1 and totals["claude_code"]["output"] == 7
    assert (out / "transcript-0.jsonl").read_text() == saved.read_text().replace("someone@example.com", "\u2026")
    assert totals["model_calls"] == 3 and talk.calls_made == 2
    result = service.requests[1]["messages"][-1]["content"][0]["content"]
    assert f"None {tmp_path / 'freehand-home'}" in result[0]["text"] and "950 / 1,000,000 tokens" in str(result)
    assert (out / "trace/requests.jsonl").exists() and (out / "session/log/journal.jsonl").exists()
    events = (out / "events.jsonl").read_text()
    assert [json.loads(line)["type"] for line in events.splitlines()] == ["result"] * 3
    assert not any("someone@" in path.read_text() for path in out.rglob("*") if path.is_file())


def test_a_saved_transcript_does_not_name_the_account():
    owner = {"type": "session-owner", "accountUuid": "1-a", "organizationUuid": "2-b", "via": "login"}
    told = {"type": "user", "text": "The user's email address is someone@example.com. Use it only to identify them."}
    saved = "\n".join(json.dumps(line, separators=(",", ":")) for line in (owner, told))
    kept = [json.loads(line) for line in bench.without_account(saved).split("\n")]
    assert kept == [{**owner, "accountUuid": "\u2026", "organizationUuid": "\u2026"},
                    {**told, "text": told["text"].replace("someone@example.com", "\u2026")}]


def test_freehand_records_its_rewinds(tmp_path, monkeypatch):
    service = installed(StandIn, tmp_path, monkeypatch)
    monkeypatch.setattr(claude, "ClaudeCode", claude.ClaudeCode)
    (tmp_path / "out").mkdir()
    service.script({"content": [tool_use("mcp__freehand__python", 1, code="print(1)")]},
                   {"content": [tool_use("mcp__freehand__python", 2, code="context.rewind(0, 'notes')")]},
                   {"content": [said("Done")]})
    talk = bench.FreehandConversation("claude-opus-5-6", "high", tmp_path / "work", tmp_path / "out",
                                      tmp_path / "harness", 5, context_rewind=True)
    try:
        assert talk.submit("Go") == ("replied", "Done")
        rewind, = talk.rewinds
    finally:
        talk.close()
    assert (rewind["turn"], rewind["to"], rewind["notes_chars"], rewind["kept_chars"]) == (2, 0, 5, 0)


@contextmanager
def trial(tmp_path, monkeypatch, variant):
    service = installed(StandIn, tmp_path, monkeypatch)
    monkeypatch.setattr(claude, "ClaudeCode", claude.ClaudeCode)
    (tmp_path / "out").mkdir()
    talk = bench.FreehandConversation("claude-opus-5-6", "medium", tmp_path / "work", tmp_path / "out",
                                      tmp_path / "harness", 5, variant=variant, context_rewind=True)
    try:
        yield talk, service
    finally:
        talk.close()


def cell(n, code, **kwargs):
    return {"content": [tool_use("mcp__freehand__python", n, code=code, **kwargs)]}


@pytest.mark.skipif(sys.platform != "linux", reason="Linux RLIMIT_AS")
@pytest.mark.parametrize("variant", ["off", "incremental"])
def test_benchmark_caps_the_python_worker_and_its_checks_not_the_runner(tmp_path, monkeypatch, variant):
    import resource

    parent = resource.getrlimit(resource.RLIMIT_AS)
    probe = "import resource; print(resource.getrlimit(resource.RLIMIT_AS))"
    code = f"{probe}\nimport subprocess\nsubprocess.run(['python3', '-c', {probe!r}], check=True)"
    with trial(tmp_path, monkeypatch, variant) as (talk, service):
        service.script(cell(1, code), cell(2, code, reset=True), {"content": [said("OK")]})
        assert talk.submit("Test") == ("replied", "OK")
    assert resource.getrlimit(resource.RLIMIT_AS) == parent
    limited = tuple(v if 0 <= v < 2**30 else 2**30 for v in parent)
    assert len(service.requests) == 3
    for reply in service.requests[1:]:
        output = reply["messages"][-1]["content"][0]["content"][0]["text"]
        assert output.count(str(limited)) == 2, output


@pytest.mark.skipif(sys.platform != "linux", reason="Linux RLIMIT_AS")
def test_interpreter_grading_also_limits_the_program_under_test(tmp_path):
    language = SimpleNamespace(**runpy.run_path(str(SCRIPT.with_name("rewind_language.py"))))
    private = tmp_path / "private"
    private.mkdir()
    task = language.Language(tmp_path, private, {}, [("one", ("check", True))])
    (task.src / "twig.py").write_text(
        "import resource\ndef run(s): return 0 < resource.getrlimit(resource.RLIMIT_AS)[1] <= 2**30\n",
        encoding="utf-8")
    assert task.grade(1) == {"1": True}


@pytest.mark.parametrize("variant", ["short", "off", "incremental"])
def test_trial_prompts_do_not_accidentally_enable_trimming(tmp_path, monkeypatch, variant):
    with trial(tmp_path, monkeypatch, variant) as (talk, _):
        talk._agent.meta["growth"] = {"tokens": 100000, "turns": 23}
        assert bool(talk._agent._rewind_question("after_call")) == (variant != "off")
        assert ("context.rewind(" in talk.prompt) == (variant != "off")
        assert ("context.rewind(12," in talk.prompt) == (variant == "short")
        assert "context.save(" not in talk.prompt
        assert "context.view(" in talk.prompt and "{image_part}" not in talk.prompt
        assert str(tmp_path / "harness/log/outputs") in talk.prompt


def test_incremental_trial_keeps_previous_notes_but_not_a_past_request(tmp_path, monkeypatch):
    with trial(tmp_path, monkeypatch, "incremental") as (talk, service):
        service.script(cell(1, "print(11)"), cell(2, 'context.rewind("first notes", keep=["1.1"])'),
                       {"content": [said("first done")]}, cell(3, "print(22)"),
                       cell(4, 'context.rewind("second notes")'), {"content": [said("second done")]},
                       cell(5, "print(33)"),
                       cell(6, 'context.rewind("third notes", to=7)'), {"content": [said("third done")]})
        for name in ("first", "second", "third"):
            assert talk.submit(name + " request") == ("replied", name + " done")
        assert [(e["turn"], e["to"]) for e in talk.rewinds] == [(2, 0), (5, "2"), (8, "7.1")]
        text = json.dumps(talk._agent.items)
        for name in ("first", "second", "third"):
            assert text.count(name + " notes") == 1 and text.count(name + " request") == 1
        assert "Copy of 1.1" in text and "first done" not in text and "print(22)" not in text
        assert "print(33)" in text


def test_interpreter_questions_grade_all_previous_stages_in_private(tmp_path):
    language = SimpleNamespace(**runpy.run_path(str(SCRIPT.with_name("rewind_language.py"))))
    private = tmp_path / "private"
    private.mkdir()
    task = language.Language(tmp_path, private, {}, [("one", ("4", 4), ("bad", None)), ("two", ("3", 1))])
    path = tmp_path / "src/twig.py"
    path.write_text("def run(s): return int(s)", encoding="utf-8")
    (_, q1, check1), (_, q2, check2) = task.questions()
    assert q1.endswith("one") and q2 == "two" and "bad" not in q1
    assert check1("") == {"1": True} and check2("") == {"1": True, "2": False}
    path.write_text("def run(s): return 1", encoding="utf-8")
    assert check2("") == {"1": False, "2": True}
    assert all(cases for _, *cases in language.STEPS)


def test_more_reports_follow_the_first_ones(tmp_path):
    entries = [{"name": str(number), "module": "a.py", "change": ["a", "b"], "tests": "t.py::t", "report": "Broken"}
               for number in range(1, 31)]
    (tmp_path / "more.json").write_text(json.dumps([*entries, {**entries[0], "name": "31", "change": "abc123"}]))
    more = list(bench.more_bugs(tmp_path / "more.json"))
    assert more[0] == ("1", "a.py", ("a", "b"), "t.py::t", "Broken") and more[-1][2] == "abc123"
    task = bench.Task.__new__(bench.Task)
    task.bugs = [*bench.BUGS, *more]
    names = [name for name, *_ in task.questions()]
    assert names[:2] == ["opening", bench.BUGS[0][0]] and names[-2:] == ["31", "recall59"]
    assert [name for name in names if name.startswith("recall")] == ["recall14", "recall28", "recall56", "recall59"]
    task.bugs = bench.BUGS
    assert len(list(task.questions())) == 31
    (_, told, _), (_, announced, _) = next(task.questions()), next(task.questions(announce=True))
    assert "get a long series of bug reports" in told and "get 28 bug reports" in announced


def test_requests_that_build_on_the_last_report_are_graded(tmp_path):
    task = bench.Task.__new__(bench.Task)
    task.bugs = bench.BUGS
    questions = list(task.questions(follow_ups=True))
    names = [name for name, *_ in questions]
    follow_ups = [name for name in names if name.startswith(("ask", "comment"))]
    assert follow_ups == ["ask5", "comment12", "ask19", "comment26"]
    assert names[names.index("ask5") - 1] == bench.BUGS[4][0]

    task.work = task.package = tmp_path / "work"
    task.private = tmp_path / "private"
    task.package.mkdir()
    (task.private / "src/freehand").mkdir(parents=True)
    fixed = "# old\ndef f():\n    return 2\n\n\ndef g():\n    return 1\n"
    for package in (task.package, task.private / "src/freehand"):
        (package / "a.py").write_text(fixed)
    task._functions, task.fixed = bench.functions(task.package), [{("a.py", "f")}]
    assert task.commented("") == {"code": True, "comment": False}
    (task.package / "a.py").write_text(fixed.replace("    return 1", "    # why\n    return 1"))
    assert task.commented("") == {"code": True, "comment": False}       # in another function
    (task.package / "a.py").write_text(fixed.replace("    return 2", "    # why\n    return 2"))
    assert task.commented("") == {"code": True, "comment": True}
    (task.package / "a.py").write_text(fixed.replace("    return 2", "    # why\n    return 3"))
    assert task.commented("") == {"code": False}
    (task.package / "a.py").write_text("def f(:")
    assert task.commented("") == {"code": False}
    task._functions = bench.functions(task.package)     # the fix itself broke the file
    assert task._functions == {("a.py", None): ["def f(:"]} and task.commented("") == {"code": True, "comment": False}
    (task.package / "a.py").write_text(fixed)
    task._functions = bench.functions(task.package)
    (task.package / "a.py").write_text(fixed.replace("# old", "# reworded"))
    assert task.commented("") == {"code": True, "comment": True}
    ask = questions[names.index("ask5")][2]
    assert ask('["a.py", "f"]') == {"1": True} and ask('["a.py", "g"]') == {"1": False} and ask("f") == {"valid": False}
    task.fixed = [{("a.py", None)}]     # a fix outside of functions
    (task.package / "a.py").write_text(fixed.replace("    return 1", "    return 1  # why"))
    assert task.commented("") == {"code": True, "comment": True}
    assert ask('["a.py", "f"]') == {"1": True} and ask('["b.py", "f"]') == {"1": False} and ask("[]") == {"1": False}
    assert ask('{"file": "a.py"}') == {"1": False}
    task.fixed = [set()]                # Claude found nothing to fix
    assert task.commented("") == {"code": True} and ask("null") == {"1": True}


def test_one_request_can_be_to_fix_all_reports(tmp_path, monkeypatch):
    task = bench.Task.__new__(bench.Task)
    task.work, task.bugs = tmp_path, bench.BUGS[:2]
    (name, request, check), = task.questions(queue=True)
    assert name == "reports" and "There are 2 bug reports" in request
    script = [sys.executable, "next_report.py"]
    shown = [subprocess.run(script, cwd=tmp_path, capture_output=True, encoding="utf-8").stdout for _ in range(4)]
    assert shown == [f"Report 1: {task.bugs[0][-1]}\n", f"Report 2: {task.bugs[1][-1]}\n",
                     *["There are no more reports.\n"] * 2]
    monkeypatch.setattr(task, "passes", lambda tests: tests == task.bugs[1][3].split())
    assert list(check("").values()) == [False, True]


@pytest.mark.parametrize("arguments, message", [
    (["--first", "0"], "at least 1"), (["--first", "-3"], "at least 1"),
    (["--queue", "--follow-ups"], "more than one request"), (["--queue", "--run", "none"], "Freehand modes"),
    (["--language", "--queue"], "replaces"), (["--variant", "incremental", "--run", "freehand"], "freehand-rewind"),
])
def test_wrong_options_are_refused_before_anything_is_spent(monkeypatch, capsys, arguments, message):
    monkeypatch.setattr(sys, "argv", ["benchmark-rewind.py", *arguments])
    with pytest.raises(SystemExit):
        bench.main()
    assert message in capsys.readouterr().err


@pytest.mark.skipif(sys.platform != "linux", reason="Linux benchmark lock")
def test_live_trials_in_the_same_checkout_cannot_overlap(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(bench.signal, "signal", lambda *args: None)
    monkeypatch.setitem(bench.main.__globals__, "use_prices", lambda model: None)
    monkeypatch.setattr(sys, "argv", ["benchmark-rewind.py", "--run", "freehand-rewind", "--out", str(tmp_path)])
    entered = []

    def fake_run(*args):
        assert not entered, "a second trial started"
        entered.append(True)
        try:
            with pytest.raises(SystemExit):
                bench.main()
            assert "already running" in capsys.readouterr().err
        finally:
            entered.pop()
        return {"passed": 1, "of": 1, "all_tests": True}

    monkeypatch.setitem(bench.main.__globals__, "run", fake_run)
    assert bench.main() == 0
    assert bench.main() == 0  # released for the next trial


replay = SimpleNamespace(**runpy.run_path(str(SCRIPT.with_name("replay-rewind.py"))))


def test_replays_stop_before_the_reply_and_deduplicate_retained_questions(tmp_path):
    outputs = tmp_path / "log/outputs"
    outputs.mkdir(parents=True)
    first = {"role": "system", "content": "[harness] turn 8 | Would keeping the history or rewinding cost less "
                                         "over the work ahead?"}
    reply = {"role": "assistant", "content": "a reply"}
    second = {"role": "user", "content": [{"type": "text", "text": "[harness] New request. Would keeping the "
                                           "history or rewinding cost less over the work ahead?"}]}
    (outputs / "rewind-0009-a.json").write_text(json.dumps({"items": [first, reply]}), encoding="utf-8")
    (tmp_path / "transcript.json").write_text(json.dumps([first, reply, second, reply]), encoding="utf-8")
    assert list(replay.decisions(tmp_path)) == [[first], [first, reply, second]]


def test_replay_samples_one_response_without_executing_the_cell(tmp_path, monkeypatch):
    marker = tmp_path / "marker"
    with trial(tmp_path, monkeypatch, "short") as (talk, service):
        service.script(cell(1, f'open({str(marker)!r}, "w")'))
        result = replay.sample(talk, [{"role": "user", "content": "What next?"}], "short")
        assert len(service.requests) == 1 and not marker.exists()
        assert result["choice"] == "continue" and result["output_tokens"] > 0


def test_replay_scores_the_default_cut_separately_from_explicit_zero(tmp_path):
    def score(code, variant="incremental"):
        return replay.score([{"arguments": json.dumps({"code": code})}], [], variant)

    assert score('context.rewind("new")') == dict(choice="rewind", target="previous", notes_chars=3, kept_chars=0)
    assert score('context.rewind("new", to=0)')["target"] == 0
    assert score('context.rewind(0, "old")', "short")["target"] == 0
    assert score('context.rewind(99, "absent")')["choice"] == "invalid"
    assert score('context.rewind("new")', "short")["choice"] == "invalid"
    marker = tmp_path / "marker"
    assert score(f'context.rewind(open({str(marker)!r}, "w"))')["choice"] == "computed"
    assert not marker.exists()
