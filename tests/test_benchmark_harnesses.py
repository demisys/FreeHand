"""Offline checks for the paired harness benchmark. All model replies are scripted locally."""
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

from fakes import FakeResponses, call, say


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark-harnesses.py"
bench = SimpleNamespace(**runpy.run_path(str(SCRIPT)))


def test_preview_and_repeat_do_not_start_trials(tmp_path):
    command = [sys.executable, SCRIPT, "--out", tmp_path]
    assert "Preview only" in subprocess.check_output(command, text=True)
    assert not list(tmp_path.iterdir())
    (tmp_path / "async-agent").mkdir()
    result = subprocess.run([*command, "--run", "async-agent"], capture_output=True, text=True)
    assert result.returncode == 2 and "already exists" in result.stderr


def test_one_freehand_session_keeps_python_state_and_splits_cached_input(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    meter = bench.Meter()
    srv = FakeResponses([[call("python", 1, code="n=7")], [say("first")],
                         [call("python", 2, code="assert n==7")], [say("second")]])
    try:
        cfg = dict(bench.freehand_config("freehand-python"), api_base=srv.url, auth="none")
        with bench.freehand(work, meter, cfg) as submit:
            for name in ("first", "second"):
                meter.stage = name
                assert submit(name) == ("replied", name)
        assert all(r["reasoning"]["effort"] == "max" for r in srv.requests)
        assert [row["stage"] for row in meter.calls] == ["first", "first", "second", "second"]
        assert meter.totals()["uncached"] == 406
        assert meter.totals()["cached"] == 3600
        assert meter.tools == {"python": 2} and not meter.errors
    finally:
        srv.close()


def test_rpc_charges_assistant_messages_once_including_cached_tokens():
    def message(reason, content):
        return {"role": "assistant", "model": bench.MODEL, "stopReason": reason, "content": content,
                "usage": {"input": 300, "cacheRead": 4000, "cacheWrite": 0, "output": 100}}

    tool = message("toolUse", [{"type": "toolCall", "arguments": {"code": "await edit({}); await bash('pwd')"}}])
    final = message("stop", [{"type": "text", "text": "42"}])
    events = [{"type": "response", "success": True}, {"type": "message_end", "message": {"role": "user"}},
              {"type": "message_end", "message": tool}, {"type": "tool_execution_end", "toolName": "javascript"},
              {"type": "message_end", "message": final}, {"type": "agent_end", "messages": [tool, final]}]
    proc = SimpleNamespace(stdin=io.StringIO(), stdout=iter(map(json.dumps, events)))
    meter = bench.Meter()
    assert bench.rpc_turn(proc, meter, "question") == ("replied", "42")
    assert json.loads(proc.stdin.getvalue()) == {"type": "prompt", "message": "question"}
    assert meter.tools == {"javascript": 1} and meter.helpers == {"bash": 1, "edit": 1}
    assert meter.calls[0]["context"] == 4300 and meter.totals()["uncached"] == 600
    assert meter.cost() == pytest.approx(2 * (300 * 8 + 4000 * 0.4 + 100 * 40) / 1e6)


def test_audit_excludes_bad_pairs_and_breaks_ties_lexicographically(tmp_path):
    def pair(region, ms, status):
        row = dict(retry=False, path="/a", tier="pro", region=region)
        return [dict(row, ms=2, status=status), dict(row, ms=ms, status=200)]
    data = tmp_path / "log"
    data.write_text(bench.lines(pair("z", 4, 200) + pair("a", 4, 200) + pair("a", 4, 200) + pair("b", 22, 400)))
    full, best = bench.audit_reference(data)
    assert best == {"/a": ["a", "pro", 2, 4]}
    assert full["/a"] == {"a": {"pro": {"count": 2, "total_ms": 4}}, "z": {"pro": {"count": 1, "total_ms": 2}}}


def test_budget_stop_saves_the_first_answer_without_passing_or_sending_the_next(tmp_path, monkeypatch):
    def tiny_log(work):
        (work / "requests.jsonl").write_text("")
        return [("example", ["answer"])] * 5

    srv = FakeResponses([[say('["answer"]')]])
    try:
        cfg = dict(bench.freehand_config("freehand-bash"), api_base=srv.url, auth="none")
        monkeypatch.setitem(bench.PILOT, "logs", tiny_log)
        monkeypatch.setitem(bench.run.__globals__, "freehand_config", lambda _: cfg)
        monkeypatch.setitem(bench.run.__globals__, "MAX_CALLS", 1)
        out = tmp_path / "trial"
        result = bench.run("freehand-bash", out)
        assert len(srv.requests) == 1
        assert not result["passed"] and result["stages"][0]["passed"]
        assert json.loads((out / "metrics.json").read_text()) == result
        assert {p.name for p in out.iterdir()} == {"metrics.json", "report.py"}
    finally:
        srv.close()
