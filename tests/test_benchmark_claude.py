"""Offline checks for the Claude Code benchmark. A scripted executable stands in for Claude Code."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark-claude.py"
bench = SimpleNamespace(**runpy.run_path(str(SCRIPT)))

FAKE = """#!{python}
import json, sys
for turn, line in enumerate(sys.stdin, 1):
    question = json.loads(line)["message"]["content"]
    usage = dict(input_tokens=1, cache_creation_input_tokens=20, cache_read_input_tokens=300 * turn, output_tokens=1)
    tool = dict(type="tool_use", id="t", name="Bash", input={{}})
    events = [dict(type="system", subtype="init", model="m", tools=["Bash"], claude_code_version="1"),
              dict(type="assistant", message=dict(id=f"m{{turn}}", usage=usage, content=[dict(type="text", text="")])),
              dict(type="assistant", message=dict(id=f"m{{turn}}", usage=usage, content=[tool])),
              dict(type="user", message=dict(content=[dict(type="tool_result", is_error=True)]))]
    models = dict(inputTokens=turn, cacheCreationInputTokens=20 * turn, cacheReadInputTokens=300 * turn,
                  outputTokens=7 * turn)
    events.append(dict(type="result", subtype="{outcome}" if turn == 2 else "success", is_error=False,
                       result='["answer"]', total_cost_usd=0.5 * turn, modelUsage=dict(a=models, b=models)))
    for event in events:
        print(json.dumps(event), flush=True)
"""


@pytest.fixture
def trial(tmp_path, monkeypatch):
    def tiny_log(work):
        (work / "requests.jsonl").write_text("")
        return [("example", ["answer"])] * 5

    monkeypatch.setitem(bench.TASKS["PILOT"], "logs", tiny_log)

    def start(outcome):
        fake = tmp_path / "claude"
        fake.write_text(FAKE.format(python=sys.executable, outcome=outcome))
        fake.chmod(0o755)
        return bench.run("minimal", tmp_path / "trial", claude=str(fake))
    return start


def test_preview_does_not_start_a_trial(tmp_path):
    assert "Preview only" in subprocess.check_output([sys.executable, SCRIPT, "--out", tmp_path], text=True)
    assert not list(tmp_path.iterdir())


def test_setups_differ_only_in_tools():
    args = {mode: bench.command(mode, "m", "low", 1) for mode in bench.MODES}
    tools = {mode: a[a.index("--tools") + 1] for mode, a in args.items()}
    assert tools == {"standard": "default", "minimal": bench.CORE, "standard-python": "default", "python": ""}
    servers = {mode: json.loads(a[-1])["mcpServers"] for mode, a in args.items()}
    assert not servers["standard"] and not servers["minimal"]
    assert servers["python"] == servers["standard-python"] and servers["python"]["repl"]["alwaysLoad"]
    assert bench.environment()["CLAUDE_CODE_EXPERIMENTAL_CODE_MODE"] == "0"


def test_session_totals_are_split_by_stage_and_count_each_reply_once(trial, tmp_path):
    result = trial("success")
    first, second = result["stages"][:2]
    for stage in (first, second):
        assert (stage["uncached"], stage["cache_write"], stage["cached"], stage["output"]) == (2, 40, 600, 14)
        assert (stage["model_calls"], stage["tool_calls"], stage["tool_errors"]) == (1, 1, 1)
        assert stage["estimated_usd"] == 0.5 and stage["passed"]
    assert len(result["stages"]) == 10 and result["max_context"] == 3021
    assert not result["passed"]  # the untouched report.py fails the coding stages
    assert json.loads((tmp_path / "trial/metrics.json").read_text()) == result


def test_budget_stop_is_a_failed_trial(trial):
    result = trial("error_max_budget_usd")
    assert [s["status"] for s in result["stages"]] == ["replied", "error_max_budget_usd"]
    assert not result["passed"] and not result["stages"][1]["passed"]
