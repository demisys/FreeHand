"""The pilot uses fake responses in tests. No sign-in or external service is required."""
import json
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from fakes import FakeResponses, call, say
from test_compare_python import compare

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark-python.py"
pilot = SimpleNamespace(**runpy.run_path(str(SCRIPT)))


def test_preview_and_invalid_trials_never_run_the_matrix(tmp_path):
    trials = list(pilot.schedule())
    assert trials[0] == ("logs", 1, "stateful")
    assert len(trials) == 27
    assert set(trials) == {(t, n, m) for t in ("logs", "ast", "change") for n in (1, 2, 3)
                           for m in ("off", "stateful", "stateless")}
    for task in ("logs", "ast", "change"):
        order = [mode for t, _, mode in trials if task == t]
        for position in range(3):
            assert set(order[position::3]) == set(pilot.MODES)
    assert pilot.settings("off")["auth"] == "chatgpt"
    out = tmp_path / "results"
    preview = subprocess.check_output([sys.executable, SCRIPT, "--out", out], text=True)
    assert "Preview only" in preview and len(preview.splitlines()) == 28
    for n in ("0", "28"):
        assert subprocess.run([sys.executable, SCRIPT, "--out", out, "--run", n], capture_output=True).returncode == 2
    assert not out.exists()


def test_log_fixture_has_the_planted_changes(tmp_path):
    questions = pilot.logs(tmp_path)
    changes = Counter()
    clean = Counter()
    counts = Counter()
    clean_counts = Counter()
    first, saved = {}, 0
    with (tmp_path / "requests.jsonl").open() as data:
        for mon, tue in zip(data, data):
            a, b = json.loads(mon), json.loads(tue)
            assert a["id"] == b["id"] and (a["day"], b["day"]) == ("Mon", "Tue")
            path = a["path"]
            diff = b["ms"] - a["ms"]
            changes[path] += diff
            counts[path] += 1
            if not a["retry"] and a["status"] < 400:
                clean[path] += diff
                clean_counts[path] += 1
                if diff > 250:
                    first[path] = min(first.get(path, 24), a["hour"])
                    saved += diff
    assert sum(counts.values()) == 50_000
    assert questions[0][1] == sorted(k for k in counts if changes[k] / counts[k] > 20)
    assert questions[2][1] == sorted(k for k in clean if clean[k] / clean_counts[k] > 20)
    assert questions[3][1] == first
    assert questions[4][1] == round(saved / sum(clean_counts.values()), 2)


def test_ast_uses_unique_definitions_distinct_files_and_reciprocal_edges(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text("def a(): b(); m.b(); a()\ndef duplicate(): pass\n")
    (src / "b.py").write_text("async def b(): a()\ndef duplicate(): pass\n")
    (src / "c.py").write_text("def c(): duplicate(); duplicate()\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").write_text("a(); a(); t.b()\n")
    assert [v for _, v in pilot.ast_questions(tmp_path)] == [
        ["a", "b", "c"], ["src/a.py", "src/b.py", "src/c.py"], 1, [1, 1, 0]]


def test_change_verifier_checks_original_and_grouped_behavior(tmp_path):
    pilot.prepare("change", tmp_path, "unused")
    assert not pilot.check_change(tmp_path)
    program = tmp_path / "report.py"
    program.write_text(pilot.STARTER.split("if __name__")[0] + """
rows = [json.loads(line) for line in sys.stdin]
if len(sys.argv) == 1:
    print(json.dumps(summarize(rows)))
else:
    assert sys.argv[1] == '--by'
    groups = {}
    for row in rows:
        key = row.get(sys.argv[2])
        groups.setdefault('(unknown)' if key is None else key, []).append(row)
    print(json.dumps({k: summarize(v) for k, v in groups.items()}))
""")
    assert pilot.check_change(tmp_path)


def fake_run(trial, script, **options):
    srv = FakeResponses(script)
    try:
        cfg = dict(pilot.settings("stateful"), api_base=srv.url, auth="none", **options)
        return pilot.run(trial, "logs", 1, cfg), srv.requests
    finally:
        srv.close()


def test_five_questions_share_one_live_worker_and_produce_a_scored_trial(tmp_path):
    trial = tmp_path / "logs/01"
    script = [[call("python", 1, code="values = [1]")], [say('["/pay","/search","/sync"]')],
              [call("python", 2, code="assert values == [1]")],
              [say('{"/sync":["eu","free"],"/pay":["us","free"],"/search":["eu","pro"]}')],
              [say('["/pay","/search"]')], [say('{"/pay":13,"/search":7}')], [say('20.87')]]
    result, requests = fake_run(trial, script)
    assert result["passed"] and result["checks"] == [True] * 5
    assert len(requests) == result["model_calls"] == 7
    assert result["uncached_tokens"] == sum(100 + i for i in range(7))
    report = json.loads(compare(trial).stdout)["stateful"]
    assert report["passed"] == report["runs"] == report["reused_worker"] == 1
    assert report["tool_errors"] == 0 and report["python_calls"] == 2
    with pytest.raises(FileExistsError):
        fake_run(trial, script)


@pytest.mark.parametrize("options, status, count", [({"max_turns": 2}, "stopped_max_turns", 2),
                                                    ({"max_cost_usd": 0.0001}, "stopped_max_cost", 1)])
def test_caps_apply_across_messages_and_partial_answers_fail(tmp_path, options, status, count):
    result, requests = fake_run(tmp_path / "trial", [[say("not JSON")]] * 5, **options)
    assert result["status"] == status and not result["passed"]
    assert len(requests) == count and result["checks"] == [False] * count
    assert (tmp_path / "trial/verifier/reward.txt").read_text().strip() == "0"
