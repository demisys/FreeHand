"""Offline checks for the blind reviewer pilot."""
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from fakes import FakeResponses, custom, say

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark-review.py"
bench = SimpleNamespace(**runpy.run_path(str(SCRIPT)))
FINDINGS = [
    dict(line=13, issue="Drops equal values", args=["--min-ms", "2"], rows=[{"ms": 2}]),
    dict(line=15, issue="Loses zero totals", args=[], rows=[]),
    dict(line=20, issue="Conflates empty and null", args=["--by", "tag"], rows=[{"ms": 0, "tag": ""}]),
]


def test_preview_and_repeat_do_not_start_reviews(tmp_path):
    command = [sys.executable, SCRIPT, "--out", tmp_path]
    preview = subprocess.check_output(command, text=True)
    assert "Preview only" in preview and not list(tmp_path.iterdir())
    for trial in ("sol-freehand", "sol-codex", "astra-freehand", "astra-codex"):
        assert trial in preview
    (tmp_path / "sol-codex").mkdir()
    result = subprocess.run([*command, "--run", "sol-codex"], capture_output=True, text=True)
    assert result.returncode == 2 and "already exists" in result.stderr


def test_codex_requires_chatgpt_before_starting_a_trial(tmp_path, monkeypatch, capsys):
    def login(args, **options):
        assert args == ["codex", "login", "status"] and options["capture_output"]
        return SimpleNamespace(returncode=0, stdout="", stderr="different login method")

    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--run", "sol-codex", "--out", str(tmp_path)])
    monkeypatch.setattr(bench.shutil, "which", lambda name: name)
    monkeypatch.setitem(bench.main.__globals__, "subprocess", SimpleNamespace(run=login))
    with pytest.raises(SystemExit):
        bench.main()
    error = capsys.readouterr().err
    assert "using ChatGPT" in error and "different login method" not in error
    assert not list(tmp_path.iterdir())


def test_score_requires_distinct_reproducers_for_the_reported_lines():
    cutoff, empty, key = FINDINGS
    assert bench.reproduce(dict(empty, line=14)) == "empty_summary"
    assert bench.reproduce(dict(empty, line=13)) is None
    assert bench.reproduce(dict(key, rows=[{"ms": 0, "tag": None}])) is None
    assert bench.reproduce(dict(cutoff, rows=[{"ms": True}])) is None
    assert bench.reproduce(dict(cutoff, args=["--bad"])) is None
    assert bench.score("not JSON") == dict(found=[], unmatched=None, passed=False)
    assert bench.score(json.dumps([empty, empty, {}])) == dict(found=["empty_summary"], unmatched=2, passed=False)
    assert not bench.score(json.dumps([*FINDINGS, key]))["passed"]


def test_interrupted_python_has_no_exit_to_count():
    events = [{"kind": "tool_call", "tool": "python", "args": '{"code":"pass"}'},
              {"kind": "tool_result", "tool": "python", "interrupted": True}]
    stats = bench.python_stats(events)
    assert stats["python_cells"] == 1 and stats["nonzero_exits"] == stats["tool_errors"] == 0


def test_raw_python_syntax_failures_are_separate_from_nonzero_exits(tmp_path, monkeypatch):
    replies = [[custom(0, {"code": "print(1)"})], [custom(1, "n = 1")], [custom(2, "print(")], [custom(3, "1 / 0")],
               [custom(4, "assert n == 1")], [say(json.dumps(FINDINGS))]]
    srv = FakeResponses(replies)
    try:
        cfg = dict(bench.freehand_config("gpt-6.2-sol", "medium"), api_base=srv.url, auth="none")
        monkeypatch.setitem(bench.run.__globals__, "freehand_config", lambda model, effort: cfg)
        target = tmp_path / "sol-freehand"
        result = bench.run("sol-freehand", target)
        assert all(r["reasoning"]["effort"] == "medium" and r["model"] == "gpt-6.2-sol" for r in srv.requests)
        assert [(t["type"], t["name"]) for t in srv.requests[0]["tools"]] == [("custom", "python")]
        assert result["python_cells"] == 4 and result["reused_worker"] == 3
        assert result["syntax_errors"] == 1 and result["nonzero_exits"] == 2
        assert result["rejected_calls"] == 1 and not result["tool_errors"]
        assert result["passed"] and result["found"] == sorted(bench.FIXES)
        assert json.loads((target / "metrics.json").read_text()) == result
        assert json.loads((target / "review.txt").read_text()) == FINDINGS
        assert {p.name for p in target.iterdir()} == {"metrics.json", "review.txt"}
    finally:
        srv.close()


def test_codex_counts_completed_commands_not_wrappers_or_progress(tmp_path, monkeypatch):
    def completed(kind, **fields):
        return {"type": "item.completed", "item": dict(type=kind, **fields)}

    usage = dict(input_tokens=15000, cached_input_tokens=12000, cache_write_input_tokens=100, output_tokens=1000)
    events = [{"type": "item.started", "item": {"type": "command_execution"}},
              completed("command_execution", exit_code=0), completed("command_execution", exit_code=1),
              completed("tool_call"), completed("agent_message", text="reviewing", phase="commentary"),
              completed("agent_message", text="[]", phase="final_answer"), {"type": "turn.completed", "usage": usage}]
    proc = SimpleNamespace(stdout="\n".join(map(json.dumps, events)), returncode=0)

    def run(args, **options):
        assert options["input"] == bench.QUESTION and options["cwd"] == tmp_path
        assert "gpt-6.3-astra" in args and 'model_reasoning_effort="max"' in args
        assert "--ephemeral" in args and "read-only" in args
        return proc

    cli = SimpleNamespace(run=run, check_output=lambda *a, **kw: "codex-cli test")
    monkeypatch.setitem(bench.codex.__globals__, "subprocess", cli)
    stats, reply = bench.codex(tmp_path, *bench.MODELS["astra"])
    assert stats["commands"] == 2 and stats["nonzero_exits"] == 1
    assert stats["estimated_usd"] == (2900 * 8 + 12000 * 0.4 + 100 * 10 + 1000 * 40) / 1e6
    assert reply == "[]" and stats["status"] == "replied"
    proc.returncode = 1
    assert not bench.codex_result("gpt-6.3-astra", proc)[1]
