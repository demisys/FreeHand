"""Offline diagnostics use the journal for activity and the current transcript for the schedule."""
import json
import subprocess
import sys
from pathlib import Path

from freehand.runtime import calltrace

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


def model_call(turn, cached, written, **extra):
    return {"turn": turn, "kind": "model_call", "model": "claude-test", "input_tokens": cached + written,
            "cached_tokens": cached, "cache_write_tokens": written, "output_tokens": 100, "latency_s": 2.5, **extra}


def result(ref, text):
    return {"role": "user", "content": [{"type": "tool_result", "content": f"{text}\n[tool {ref}]"}]}


def cut(turn, to):
    return {"turn": turn, "kind": "transcript_edit", "rewound_to": to,
            "archive": f"/other/machine/rewind-{turn:04d}-deadbeef.json"}


def archive(session, turn, items):
    path = session / "log/outputs" / Path(cut(turn, 0)["archive"]).name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"items": items}), encoding="utf-8")


def set_prices(session):
    prices = {"input": 1e-5, "cached_input": 1e-6, "output": 3e-5}
    (session / "config.json").write_text(json.dumps({"pricing_per_token": prices}), encoding="utf-8")


def test_rewind_prices_only_refetched_passages_not_retained_results_or_kept_copies(tmp_path):
    retained = "a" * 200
    kept = "b" * 200
    # Three identical overlapping matches of two lines each cover 400 characters, not 200 or 600.
    passage = ("x" * 99 + "\n") * 4
    first = result("1.1", retained)
    record(tmp_path, [
        model_call(1, 0, 1000), model_call(2, 1000, 600), *cell(2, 'bash("cat private")'),
        model_call(3, 1600, 10000, reasoning_tokens=0),
        *cell(3, "context.rewind(1, 'private', keep='2.2')", duration_s=0.2), cut(3, "1.1"),
        model_call(4, 1600, 100), *cell(4, 'read_file("private")'),
        {"turn": 4, "kind": "transcript_edit", "viewed": [123]},
        model_call(5, 1700, 400),
    ], {"items": [first, {"role": "user", "content": "[harness] You rewound the conversation.\nCopy of 2.2:\n" + kept},
                  result("4.1", passage), result("4.2", retained), result("4.3", kept + "\n")]})
    archive(tmp_path, 3, [first, result("2.1", "private\n" + passage), result("2.2", kept + "\n"),
                          result("2.3", retained)])
    set_prices(tmp_path)

    report = analyze("--rewinds", tmp_path)
    assert report.returncode == 0, report.stderr
    assert ("T3 cut -> 1.1  drop=9900 later=2 next_write=100  output=100 thinking=? model_s=2.5 tool_s=0.2"
            in report.stdout)
    # The passage gets about half the 300 tokens left after the previous output.
    assert "refetch_chars=400 refetch_tokens~150" in report.stdout
    assert "refetch by result turn (est. tokens): T4:150" in report.stdout
    assert "reads_saved=0.0198 overhead=0.0165 refetch=0.0030 net=+0.0003" in report.stdout
    assert "cache_writes=12100 by subsequent cached calls: 0=10400 1-3=700 4-9=1000 10-39=0 40+=0" in report.stdout
    for text in ("private", kept, retained, passage):
        assert text not in report.stdout + report.stderr
    assert "cache_writes=" not in analyze(tmp_path).stdout


def test_failed_rewinds_and_retry_account_for_call_time_and_match_local_thinking(tmp_path):
    marker = tmp_path / "should-not-exist"
    code = f"open({str(marker)!r}, 'w')\ncontext.rewind(to=2, notes='private')"
    record(tmp_path, [
        model_call(1, 0, 100), *cell(1, "print('context.rewind(0, notes)')", exit_code=1),
        model_call(2, 100, 50), *cell(2, "def example(): context.rewind(0, 'private')", exit_code=1),
        model_call(3, 150, 60), *cell(3, code, exit_code=1, duration_s=0.3),
        model_call(4, 210, 150), *cell(4, "context.rewind(0, 'private')", duration_s=0.1), cut(4, 0),
        model_call(5, 80, 20),
    ], [result("5.1", "private")])
    archive(tmp_path, 4, [result("1.1", "private")])
    set_prices(tmp_path)
    project = tmp_path / "claude"
    project.mkdir()
    sid = "11111111-1111-1111-1111-111111111111"
    (tmp_path / ".state").mkdir()
    (tmp_path / ".state/claude-sessions.txt").write_text(sid + "\n", encoding="utf-8")

    def message(cached, written, thinking):
        usage = {"input_tokens": 0, "cache_read_input_tokens": cached, "cache_creation_input_tokens": written,
                 "output_tokens": 100, "output_tokens_details": {"thinking_tokens": thinking}}
        return json.dumps({"type": "assistant", "message": {"usage": usage, "content": "private"}}) + "\n"

    log = project / (sid + ".jsonl")
    log.write_text(message(210, 150, 9) + 2 * message(150, 60, 20), encoding="utf-8")
    report = analyze("--rewinds", "--claude-project", project, tmp_path)
    assert report.returncode == 0, report.stderr
    assert not marker.exists()
    assert "T3 failed -> 2  drop=-150 later=1 next_write=150  output=100 thinking=20" in report.stdout
    assert "T4 retry cut -> 0  drop=260 later=1 next_write=20  output=100 thinking=9" in report.stdout
    assert "cuts=1 failed=1 retries=1  output=200 thinking=29 model_s=5.0 tool_s=0.4" in report.stdout
    # Neither attempt is in the replay. The failed call and the retry each cost one read,
    # one output and the premium on the following write, even though their drops partly cancel.
    assert "reads_saved=-0.0001 overhead=0.0061 refetch=0.0000 net=-0.0062" in report.stdout
    assert "reads_saved=0.0001 overhead=0.0098 refetch=0.0000 net=-0.0097" in report.stdout
    assert "private" not in report.stdout + report.stderr and sid not in report.stdout
    with log.open("a", encoding="utf-8") as f:
        f.write(message(150, 60, 17))
    ambiguous = analyze("--rewinds", "--claude-project", project, tmp_path)
    assert "output=200 thinking=?" in ambiguous.stdout


def test_each_reappearance_counts_once_until_the_next_cut(tmp_path):
    passage = "private" * 32
    record(tmp_path, [
        model_call(1, 0, 100), model_call(2, 100, 500), cut(2, 0),
        model_call(3, 25, 50), model_call(4, 75, 500), model_call(5, 575, 500), cut(5, 0),
        model_call(6, 25, 50), model_call(7, 75, 500),
    ], [result("6.1", passage)])
    archive(tmp_path, 2, [result("1.1", passage)])
    archive(tmp_path, 5, [result("3.1", passage), result("4.1", passage)])
    report = analyze("--rewinds", tmp_path)
    assert report.returncode == 0, report.stderr
    assert "tokens): T3:112" in report.stdout and "tokens): T6:112" in report.stdout
    assert "T4:" not in report.stdout
    assert "refetch_chars=448 refetch_tokens~224" in report.stdout
    assert "reads_saved=? overhead=? refetch=? net=?" in report.stdout  # no rate for this model
    assert "private" not in report.stdout


def test_failed_bash_rewind_without_a_following_call_has_no_price_or_target_text(tmp_path):
    command = 'python3 "$FREEHAND_CONTEXT" <<\'PY\'\ncontext.rewind("private", "notes")\nPY'
    record(tmp_path, [
        model_call(1, 0, 100),
        {"turn": 1, "kind": "tool_call", "tool": "bash", "args": json.dumps({"command": command})},
        {"turn": 1, "kind": "tool_result", "tool": "bash", "exit_code": 1, "duration_s": 0.1},
    ])
    set_prices(tmp_path)
    report = analyze("--rewinds", tmp_path)
    assert report.returncode == 0, report.stderr
    assert "T1 failed -> ?  drop=? later=0 next_write=?" in report.stdout
    assert "reads_saved=? overhead=? refetch=0.0000 net=?" in report.stdout
    assert "private" not in report.stdout + report.stderr


def test_rewind_summary_handles_partial_cache_hits_missing_archives_and_user_undo(tmp_path):
    record(tmp_path / "first", [
        model_call(1, 0, 100), model_call(2, 60, 10, reasoning_tokens=12), cut(2, 0), model_call(3, 10, 20),
    ], [result("1.1", "private")])
    record(tmp_path / "second", [model_call(1, 0, 100), {"turn": 1, "kind": "rewind"}])
    report = analyze("--rewinds", tmp_path, tmp_path / "first")
    assert report.returncode == 0, report.stderr
    total = report.stdout.split("Total (2 sessions)")[1]
    assert "cache_writes=230 by subsequent cached calls: 0=170 1-3=60" in total
    assert "cuts=1 failed=0 retries=0  output=100 thinking=12" in total
    assert "refetch_chars=? refetch_tokens~?" in total and "net=?" in total
    assert "private" not in report.stdout + report.stderr


def trim(turn, **extra):
    return {"turn": turn, "kind": "transcript_edit", "when": "mid-turn", "items_before": 9, "items_after": 6, **extra}


def test_trim_report_matches_the_saved_edit_to_model_calls_not_inventory_mentions(tmp_path):
    srv = FakeResponses([[call("python", 1, code="print('private result')")],
                         [call("python", 2, code="context.beginTrim(); print(context.inventory())")],
                         [call("python", 3, code="context.remove('1-1'); context.save()")],
                         [call("python", 4, code="print('context.beginTrim()')")],
                         [call("python", 5, code="context.beginTrim(); context.remove('4-'); context.save()")],
                         [say("private answer")]])
    try:
        session = make_session(tmp_path, srv.url, python_repl="stateful", status_line=False)
        assert run_runner(session).returncode == 0
    finally:
        srv.close()
    report = analyze("--trims", session)
    assert report.returncode == 0, report.stderr
    assert "T3 calls=2 net=+1 input=1003 cached=900 uncached=103" in report.stdout
    assert "T5 calls=1 net=+1 input=1005 cached=900 uncached=105" in report.stdout
    assert "trims=2 single=1 multi=1 extra_calls=1" in report.stdout
    assert "measured=2 net=+2 input=2008 cached=1800 uncached=208" in report.stdout
    assert "private" not in report.stdout + report.stderr


def write_records(path, records, tail=""):
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + tail, encoding="utf-8")


def cache_trace(session, rows, start=1):
    """Use real keep/add encoding, without retaining any blobs for the analyzer."""
    events = []
    trace = calltrace.Trace(calltrace.trace_dir(session))
    for turn, (ts, items, cached, edit) in enumerate(rows, start):
        n = trace.request({"model": "private", "input": list(items)}, "input", turn)
        inp = 5000 + len(items) * 1000
        trace.response(n, True, usage={"input_tokens": inp, "input_tokens_details": {"cached_tokens": cached}})
        events.append({"kind": "model_call", "turn": turn, "request": n, "input_tokens": inp, "cached_tokens": cached})
        if edit:
            events.append(trim(turn))
    record(session, events)
    trace.blobs.unlink()
    records = [json.loads(line) for line in trace.requests.read_text().splitlines()]
    for row in records:
        row["ts"] = rows[row["n"] - 1][0]
    return trace.requests, records, events


def test_trim_boundaries_are_whole_prior_inputs_last_used_before_the_prediction(tmp_path):
    path, records, _ = cache_trace(tmp_path, [
        (0, "a", 0, False), (10, "abc", 3987, False), (20, "abcde", 7123, True),
        (1200, "abcdf", 7123, True), (2400, "abcg", 7123, True), (4200, "abch", 0, True),
        (4210, "abci", 7296, True), (4220, "abz", 3987, True), (4230, "x", 128, False),
    ])
    records.append({"kind": "summary", "text": "private summary"})
    write_records(path, records, tail='{"private')
    report = analyze("--trims", tmp_path)
    assert report.returncode == 0, report.stderr
    output = report.stdout
    # T3 keeps one more item than request 2. Its endpoint came from the append on request 3, not 2's input.
    assert "T3 calls=? net=+0 input=10000 cached=7123 uncached=2877" in output
    assert "boundary=#2 expected=7123 idle_s=1180 recent exact" in output
    assert "boundary=#2 expected=7123 idle_s=1200 recent exact" in output
    assert "boundary=#2 expected=7123 idle_s=1800 stale zero" in output
    assert "boundary=#2 expected=7123 idle_s=1810 stale different" in output
    assert "boundary=#1 expected=3987 idle_s=4210 stale exact" in output
    assert "recent_exact=2/2 stale_exact=1/3 unknown=1" in output
    assert "private" not in output + report.stderr


def test_api_switch_breaks_the_next_comparison_not_a_completed_one(tmp_path):
    path, rows, events = cache_trace(tmp_path, [
        (0, "a", 0, False), (5, "abc", 1000, True), (10, "ad", 1000, True),
        (15, "ae", 1000, True), (20, "af", 1000, False)])
    events.insert(events.index(trim(3)) + 1, {"kind": "api_switch", "turn": 3})
    write_records(tmp_path / "log/journal.jsonl", events)
    write_records(path, rows)
    report = analyze("--trims", tmp_path)
    assert report.returncode == 0, report.stderr
    assert "T2 calls=? net=-1000 input=7000 cached=1000 uncached=6000 boundary=#1 expected=1000" in report.stdout
    assert "T3 calls=? net=? input=? cached=? uncached=? boundary=?" in report.stdout
    # Measurements resume, but the boundary from before the switch is gone.
    assert "T4 calls=? net=+0 input=7000 cached=1000 uncached=6000 boundary=?" in report.stdout


def test_trim_boundaries_in_a_fork_ignore_parent_request_numbers(tmp_path):
    path, rows, events = cache_trace(tmp_path, [
        (0, "a", 0, False), (5, "abc", 1000, True), (10, "ad", 1000, False)], start=4)
    parent = [model_call(n, 1000, 5000, request=n) for n in range(1, 4)]
    write_records(tmp_path / "log/journal.jsonl", parent + events)
    write_records(path, rows)
    report = analyze("--trims", tmp_path)
    assert report.returncode == 0, report.stderr
    assert "T5 calls=? net=-1000 input=7000 cached=1000 uncached=6000 boundary=#1 expected=1000" in report.stdout
    assert "recent_exact=1/1" in report.stdout


def test_trim_with_no_changed_prefix_cannot_teach_or_bypass_a_boundary(tmp_path):
    # An edit can leave the whole request intact, e.g. if it only removed the editing cell itself.
    path, records, _ = cache_trace(tmp_path, [
        (0, "a", 0, False), (5, "abc", 1000, True), (10, "abcd", 2000, True),
        (15, "abce", 2000, True), (20, "af", 1000, False),
    ])
    write_records(path, records)
    report = analyze("--trims", tmp_path)
    assert report.returncode == 0, report.stderr
    # No clean append measured #2. Do not predict #1 until #2's prefix is actually broken.
    assert report.stdout.count("boundary=?") == 2
    assert "boundary=#1 expected=1000 idle_s=15 recent exact" in report.stdout


def test_trim_predictions_abstain_on_ambiguous_histories_and_missing_metering(tmp_path):
    cases = ("frame", "gap", "transform", "steering", "missing", "zero", "chat", "not_append", "duplicate", "retry",
             "duplicate_request", "unmetered", "time_reversal", "aggregate", "malformed")
    for case in cases:
        session = tmp_path / case
        path, rows, events = cache_trace(session, [
            (0, "a", 0, False), (5, "abc", 1000, True), (10, "ad", 1000, False)])
        if case == "frame":
            rows[4]["frame"] = "other"
        elif case == "gap":
            del rows[:2]
        elif case == "transform":
            events.insert(1, {"turn": 1, "kind": "input_transformations", "entries": [{"id": "private"}]})
        elif case == "steering":
            # Multiple model_call events can share one WebSocket request number.
            events.insert(1, {"kind": "model_call", "turn": 2, "request": 2, "input_tokens": 7000, "cached_tokens": 1})
        elif case == "missing":
            del rows[5]["usage"]["input_tokens_details"]
            events[-1]["cached_tokens"] = 0  # The journal fills in absent counters.
        elif case == "zero":
            rows[3]["usage"]["input_tokens_details"]["cached_tokens"] = events[1]["cached_tokens"] = 0
        elif case == "chat":
            for row in rows[::2]:
                row["key"] = "messages"
        elif case == "not_append":
            rows[2].update(keep=0, add=["other"] + rows[2]["add"])
        elif case == "duplicate":
            rows.append(rows[-1])
        elif case == "duplicate_request":
            rows.append(rows[2])
        elif case == "unmetered":
            rows[5]["usage"]["input_tokens"] += 1
        elif case == "time_reversal":
            rows[4]["ts"] = 4
        elif case == "aggregate":
            rows[5]["usage"]["requests"] = [{}, {}]
            rows[5]["usage"]["last_request"] = {"input_tokens": 1200}
        elif case == "malformed":
            rows[4]["items"] += 1
        elif case == "retry":
            events[-1]["request"] = 4
            rows[4]["n"] = rows[5]["n"] = 4
            rows[4:4] = [{**rows[4], "n": 3}, {"kind": "response", "ok": False, "n": 3, "error": "private"}]
        write_records(path, rows)
        write_records(session / "log/journal.jsonl", events)
    report = analyze("--trims", tmp_path)
    assert report.returncode == 0, report.stderr
    assert f"recent_exact=0/0 stale_exact=0/0 unknown={len(cases)}" in report.stdout
    assert "boundary=#" not in report.stdout and "private" not in report.stdout + report.stderr
    # Neither aggregated usage nor a missing cache split measures one complete pair.
    assert report.stdout.count("T2 calls=? net=?") == 2
    assert "T2 calls=? net=-1000 input=7000 cached=0" not in report.stdout


def test_multiple_saves_in_one_turn_share_the_earliest_begin(tmp_path):
    record(tmp_path, [
        model_call(3, 1, 1), *cell(3, "context.beginTrim(); context.remove('1.1')"),
        model_call(4, 1, 1), *cell(4, "context.save()", reused_worker=True),
        *cell(4, "context.beginTrim(); context.remove('2.1'); context.save()", reused_worker=True), trim(4),
    ])
    report = analyze("--trims", tmp_path)
    assert report.returncode == 0, report.stderr
    assert "T4 calls=2" in report.stdout
    assert "trims=1 single=0 multi=1 extra_calls=1" in report.stdout


def test_trim_report_counts_only_direct_saves_without_crossing_a_reset(tmp_path):
    command = """python3 "$FREEHAND_CONTEXT" <<'PY'
context.beginTrim()
context.remove("1-2")
context.save()
PY"""
    record(tmp_path, [
        model_call(1, 1, 1), *cell(1, "context.beginTrim()"),
        model_call(2, 1, 1), *cell(2, "context.save()", reset=True), trim(2),
        model_call(3, 1, 1), {"turn": 3, "kind": "tool_call", "tool": "bash", "args": json.dumps({"command": command})},
        {"turn": 3, "kind": "tool_result", "tool": "bash", "exit_code": 0}, trim(3),
        model_call(4, 1, 1), *cell(4, "def f(): context.beginTrim()\ncontext.save()"), trim(4),
        model_call(5, 1, 1), *cell(5, "context.beginTrim(); context.save()", exit_code=1), trim(5),
    ])
    report = analyze("--trims", tmp_path)
    assert report.returncode == 0, report.stderr
    assert "T3 calls=1" in report.stdout
    assert "trims=4 single=1 multi=0 extra_calls=0" in report.stdout
    assert report.stdout.count("calls=?") == 3


def test_trim_report_without_trace_excludes_views_rewinds_and_compaction(tmp_path):
    record(tmp_path, [
        model_call(1, 3, 10), trim(1, viewed=[123]), model_call(2, 4, 5), trim(2, rewound_to=0),
        model_call(3, 5, 6), trim(3, when="between turns"),
        model_call(4, 6, 9), *cell(4, "context.beginTrim(); context.cancel()"), trim(4),
        model_call(5, 5, 3), trim(5), model_call(6, 1, 150, purpose="compaction"),
        model_call(7, 6, 7), trim(7),
    ])
    report = analyze("--trims", "--rewinds", tmp_path)
    assert report.returncode == 0, report.stderr
    assert "trims=3 single=0 multi=0 extra_calls=0" in report.stdout
    assert "measured=1 net=-7 input=8 cached=5 uncached=3" in report.stdout
    assert "T5 calls=? net=? input=?" in report.stdout and "T7 calls=? net=? input=?" in report.stdout
    assert "recent_exact=0/0 stale_exact=0/0 unknown=3" in report.stdout
