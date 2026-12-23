"""Offline diagnostics use the journal for activity and the current transcript for the schedule."""
import json
import subprocess
import sys
from pathlib import Path

from fakes import FakeResponses, call, make_session, run_runner, say


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze-sessions.py"


def analyze(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def record(session, events, transcript=None):
    (session / "log").mkdir(parents=True)
    (session / "log/journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    if transcript is not None:
        (session / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")


def cell(turn, code, **result):
    return [{"turn": turn, "kind": "tool_call", "tool": "python", "args": json.dumps({"code": code})},
            {"turn": turn, "kind": "tool_result", "tool": "python", **result}]


def test_recorded_session_distinguishes_helper_calls_in_later_cells(tmp_path):
    code = "from pathlib import Path\ndef show(p):\n    print(read_file(p, numbered=True))\nshow('example.txt')"
    srv = FakeResponses([[call("python", 1, code=code)],
                         [call("python", 2, code="from pathlib import Path\nshow('example.txt')"),
                          call("python", 3, code="import os", reset=True)],
                         [say("final answer")]])
    try:
        session = make_session(tmp_path, srv.url, python_repl="stateful", file_tools={"enabled": True})
        (tmp_path / "work/example.txt").write_text("private file")
        assert run_runner(session).returncode == 0
    finally:
        srv.close()
    report = analyze("--steps", "--schedule", "--names", session)
    assert report.returncode == 0, report.stderr
    output = report.stdout
    assert "model_calls=3 input_tokens=3003 cached_tokens=2700 output_tokens=150 reasoning_tokens=60" in output
    assert "python=3 reused=1 resets=1 errors=0" in output
    assert "helper show sessions=1 defs=1 redefs=0 calls=2 later=1" in output
    assert "import pathlib.Path sessions=1 imports=2 reimports=1" in output
    assert "reads=0" in output  # no guessing about executions inside show
    assert "t1.1" in output and "t2.1 t2.2" in output
    for text in (code, "example.txt", "private file", "final answer"):
        assert text not in output + report.stderr


def test_stopped_cell_is_not_counted_as_a_result(tmp_path):
    record(tmp_path, [*cell(1, "import os", exit_code=0), *cell(1, "import json", interrupted=True, edits=[]),
                      {"turn": 1, "kind": "interrupt"}])
    report = analyze("--names", tmp_path)
    assert report.returncode == 0 and "python=1 " in report.stdout and "import json" not in report.stdout


def test_turn_usage_and_mismatches_are_distinct_from_retained_reasoning(tmp_path):
    def removed(turn, *ids):
        return {"turn": turn, "kind": "input_transformations", "entries": [
            {"type": "reasoning", "action": "removed", "reason": "prefix_mismatch", "id": i} for i in ids
        ] + [{"type": "reasoning", "action": "removed", "reason": "other", "id": "ignore"}]}

    record(tmp_path, [
        {"turn": 1, "kind": "user", "text": "private question"},
        {"turn": 1, "kind": "model_call", "input_tokens": 11, "cached_tokens": 7, "reasoning_tokens": 2},
        {"turn": 1, "kind": "reasoning", "text": "private summary"},
        removed(1, "first", "first", "second"),
        {"turn": 1, "kind": "model_call", "purpose": "compaction", "input_tokens": 4},
        {"turn": 1, "kind": "compaction"},
        {"turn": 2, "kind": "model_call", "input_tokens": 9},
        removed(2, "second", "third"),
        {"turn": 2, "kind": "transcript_edit"},
        {"turn": 3, "kind": "model_call"},
    ], [{"role": "user", "content": "private question"}, {"type": "reasoning", "id": "second"},
        {"type": "function_call_output", "output": "private output\n[tool 1.1]"},
        {"role": "assistant", "content": "[Tool summary] private summary"},
        {"role": "developer", "content": "[harness] loaded your edited transcript.json"},
        {"type": "reasoning", "id": "ignore"}, {"role": "assistant", "content": "private answer"}])
    report = analyze("--steps", "--schedule", tmp_path)
    assert report.returncode == 0, report.stderr
    assert "edits=1 compactions=1 mismatch_ids=3" in report.stdout
    rows = [line.split() for line in report.stdout.splitlines() if line.strip()[:1].isdigit()]
    assert rows[0][:8] == "1 15 7 2 1 2 2 0".split()
    assert rows[1][:8] == "2 9 0 0 0 2 1 1".split()
    assert rows[2][:8] == "3 0 0 0 0 0 0 2".split()
    assert "schedule: user R!1 t1.1 summary edit R A" in report.stdout
    assert "private" not in report.stdout and "second" not in report.stdout


def test_schedule_handles_chat_and_anthropic_items_in_wrapped_transcripts(tmp_path):
    record(tmp_path / "chat", [], {"items": [
        {"role": "assistant", "reasoning_content": "private", "tool_calls": [{"type": "function"}]},
        {"role": "tool", "content": "private\n[tool 2.1]"},
        {"role": "assistant", "content": "private"},
    ]})
    record(tmp_path / "anthropic", [], {"items": [
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "private"}, {"type": "tool_use"}]},
        {"role": "user", "content": [{"type": "tool_result", "content": "private\n[tool 3.1]"},
                                     {"type": "tool_result", "content": "private\n[tool 3.2]"}]},
        {"role": "user", "content": "[harness] private"},
    ]})
    report = analyze("--schedule", tmp_path)
    assert report.returncode == 0, report.stderr
    assert "schedule: R t2.1 A" in report.stdout
    assert "schedule: R t3.1 t3.2 note" in report.stdout
    assert "private" not in report.stdout


def test_overlapping_roots_count_sessions_once_and_worker_state_is_local(tmp_path):
    code = "import os\ndef local(): pass\nlocal()"
    one = tmp_path / "one"
    record(one, [*cell(1, code), *cell(2, code, reused_worker=True), *cell(2, code, reset=True),
                 *cell(3, "import os\nlocal()")])
    record(tmp_path / "two", cell(1, code))
    report = analyze("--names", tmp_path, one)
    assert report.returncode == 0, report.stderr
    assert "Total (2 sessions)" in report.stdout
    assert "helper local sessions=2 defs=4 redefs=1 calls=4 later=0" in report.stdout
    assert "import os sessions=2 imports=5 reimports=1" in report.stdout


def test_source_patterns_do_not_run_code_or_include_unexecuted_calls(tmp_path):
    marker = tmp_path / "should-not-exist"
    code = f"""open({str(marker)!r}, 'w')
def hidden():
    def nested(): pass
    import sys
if 'context' in globals(): pass
bash("git status")
print(read_file('private', 1, 3, numbered=True))
read_file('private', start=1, end=3)
"""
    record(tmp_path, [
        *cell(1, code), *cell(2, "private syntax error", exit_code=1),
        {"turn": 2, "kind": "tool_call", "tool": "python", "args": '{"code": "import sys"}'},
        {"turn": 2, "kind": "tool_error"},
        {"turn": 3, "kind": "tool_call", "tool": "bash", "args": '{"command": "git status --short"}'},
        {"turn": 3, "kind": "tool_result", "tool": "bash"},
    ])
    with (tmp_path / "log/journal.jsonl").open("a") as f:
        f.write('{"kind": "private')
    report = analyze("--schedule", tmp_path)
    assert report.returncode == 0, report.stderr
    assert not marker.exists()
    assert "errors=1 unparsed=1 imports=0 reimports=0 guards=1 git_status=2" in report.stdout
    assert "defs=1 redefs=0 calls=0 later=0 reads=2 rereads=1 numbered=1 printed=1 displayed=1" in report.stdout
    assert "schedule: (unavailable)" in report.stdout
    for text in ("hidden", "nested", "private"):
        assert text not in report.stdout + report.stderr


def test_no_journal(tmp_path):
    report = analyze(tmp_path)
    assert report.returncode != 0 and "no Freehand sessions found" in report.stderr
