"""The offline comparison reads session counters and verifier rewards, not replies or task files."""
import json
import subprocess
import sys
from pathlib import Path

from fakes import FakeResponses, call, make_session, meta, run_runner, say


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/compare-python.py"


def compare(*paths):
    return subprocess.run([sys.executable, str(SCRIPT), *paths], capture_output=True, text=True)


def record(trial, mode, cost=1):
    session = trial / "agent/harness"
    (session / ".state").mkdir(parents=True)
    (session / "log").mkdir()
    (session / "config.json").write_text(json.dumps({"python_repl": mode} if mode else {}))
    (session / ".state/meta.json").write_text(json.dumps({"status": "done", "cost_usd": cost, "cost_known": cost > 0}))
    (session / "log/journal.jsonl").write_text("")
    return session


def test_compare_recorded_agent_session_without_exposing_contents(tmp_path):
    code = "value = 22"
    srv = FakeResponses([[call("bash", 1, command="python3 -c 'print(5)'"), call("python", 2, code=code)],
                         [call("python", 3, code="1/0"), call("python", 4, code="123", reset=True)],
                         [say("example final answer")]])
    try:
        session = make_session(tmp_path, srv.url, python_repl="stateful")
        assert run_runner(session).returncode == 0
    finally:
        srv.close()
    report = compare(tmp_path, session)
    assert report.returncode == 0, report.stderr
    assert code not in report.stdout and "example final answer" not in report.stdout
    group = json.loads(report.stdout)["stateful"]
    assert group["runs"] == group["finished"] == group["python_runs"] == group["repeat_python_runs"] == 1
    assert group["scored"] == 0 and group["cost_per_pass_usd"] is group["mean_reward"] is None
    assert group["python_via_bash"] == group["bash_calls"] == group["reused_worker"] == group["resets"] == 1
    assert group["turn"] == group["model_calls"] == group["python_calls"] == 3
    assert group["tool_errors"] == 1 and group["tool_calls"] == 4 and group["peak_worker_bytes"] > 0
    assert group["python_source_chars"] == len(code) + 6
    expected = meta(session)
    for key in ("input_tokens", "cached_tokens", "output_tokens", "elapsed_s", "cost_usd"):
        assert group[key] == expected[key]


def test_harbor_verifier_not_runtime_status_determines_success(tmp_path):
    record(tmp_path / "one", None)
    record(tmp_path / "two", "off", 2)
    record(tmp_path / "three", "stateless", 0)
    (tmp_path / "one/result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 0}}}))
    for run in ("two", "three"):
        verifier = tmp_path / run / "verifier"
        verifier.mkdir()
        (verifier / "reward.txt").write_text("1.0\n")
    groups = json.loads(compare(tmp_path).stdout)
    baseline = groups["off"]
    assert baseline["scored"] == baseline["finished"] == 2 and baseline["passed"] == 1
    assert baseline["mean_reward"] == 0.5 and baseline["cost_per_pass_usd"] == 3
    assert groups["stateless"]["cost_per_pass_usd"] is groups["stateless"]["cost_usd"] is None
    record(tmp_path / "four", "off")
    assert json.loads(compare(tmp_path).stdout)["off"]["cost_per_pass_usd"] is None


def test_empty_input_is_not_a_zero_trial_result(tmp_path):
    report = compare(tmp_path)
    assert report.returncode != 0 and "no Freehand sessions" in report.stderr


def test_unreadable_rewards_leave_only_those_trials_unscored(tmp_path):
    for i, value in enumerate(["1", "", "invalid", "nan", "inf"]):
        trial = tmp_path / str(i)
        record(trial, "stateful")
        (trial / "result.json").write_text('{"verifier_result":')
        verifier = trial / "verifier"
        verifier.mkdir()
        (verifier / "reward.txt").write_text(value)
    report = compare(tmp_path)
    assert report.returncode == 0, report.stderr
    results = json.loads(report.stdout)["stateful"]
    assert results["runs"] == 5 and results["scored"] == results["passed"] == 1
    assert results["mean_reward"] == 1 and results["cost_per_pass_usd"] is None
