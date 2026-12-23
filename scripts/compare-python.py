"""Compare recorded Freehand sessions by Python tool mode. No API calls or session text in the report."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from freehand import export
from freehand.runtime import providers, python_repl


# A proxy for shell use, not a shell parser: also catch `uv run python` and paths to a venv.
PYTHON = re.compile(r"(?:^|[\s/;|&(])python(?:3(?:\.\d+)?)?(?=$|[\s<;|&)])")
TOTALS = ("turn", "model_calls", "tool_calls", "bash_calls", "python_calls", "elapsed_s", "input_tokens",
          "cached_tokens", "output_tokens")


def finite(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def reward(session: Path) -> float | None:
    if session.parts[-2:] != ("agent", "harness"):
        return None
    trial = session.parent.parent
    # An interrupted trial can leave either verifier artifact incomplete.
    try:
        result = json.loads((trial / "result.json").read_text(encoding="utf-8"))
        value = result["verifier_result"]["rewards"]["reward"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    else:
        if finite(value):
            return float(value)
    try:
        value = float((trial / "verifier" / "reward.txt").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if math.isfinite(value) else None


def read_run(session: Path) -> tuple[str, Counter, float | None, float | None]:
    config = json.loads((session / "config.json").read_text(encoding="utf-8"))
    meta = json.loads((session / ".state/meta.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(meta, dict):
        raise ValueError("invalid session settings or counters")
    mode = config.get("python_repl")
    if mode not in python_repl.MODES:
        mode = "off"  # matches the runtime for old sessions and invalid settings
    tool_format = providers.python_tool_format(config)
    stats = Counter({k: meta.get(k, 0) for k in TOTALS})
    if not all(finite(value) for value in stats.values()):
        raise ValueError("invalid session counters")
    stats.update(python_runs=int(stats["python_calls"] > 0), repeat_python_runs=int(stats["python_calls"] > 1),
                 python_via_bash=0, python_source_chars=0, tool_errors=0, timeouts=0, reused_worker=0, resets=0,
                 crashes=0, peak_worker_bytes=0)
    interrupted = False
    pending = {}
    for event in export.journal(session):
        kind = event.get("kind")
        if kind in ("interrupt", "assistant", "finish", "turn_end"):
            interrupted = kind == "interrupt" or event.get("status") == "interrupted"
            pending = {}
        elif kind == "tool_call":
            pending = event
        elif kind == "tool_error":
            stats["tool_errors"] += 1
            pending = {}
        elif kind == "tool_result" and not event.get("interrupted"):
            # A call alone may have been rejected by argument checks or a policy hook.
            tool = event.get("tool")
            raw = pending.get("args") if pending.get("tool") == tool else None
            args = export._args(raw) if isinstance(raw, str) else {}
            pending = {}
            stats["tool_errors"] += bool(event.get("exit_code") or event.get("killed") or event.get("crashed"))
            stats["timeouts"] += bool(event.get("killed"))
            if tool == "bash" and PYTHON.search(str(args.get("command", ""))):
                stats["python_via_bash"] += 1
            if tool == "python":
                if event.get("mode", mode) != mode or event.get("tool_format", "function") != tool_format:
                    mode = "mixed"  # don't charge earlier calls to a setting selected later
                if isinstance(args.get("code"), str):
                    stats["python_source_chars"] += len(args["code"])
                stats["reused_worker"] += bool(event.get("reused_worker"))
                stats["resets"] += bool(event.get("reset"))
                stats["crashes"] += bool(event.get("crashed"))
                if finite(event.get("peak_bytes")):
                    stats["peak_worker_bytes"] = max(stats["peak_worker_bytes"], event["peak_bytes"])
    stats["finished"] = int(meta.get("status") in ("done", "idle") and not interrupted)
    cost = meta.get("cost_usd") if meta.get("cost_known", True) else None
    if tool_format == "custom" and mode != "mixed":
        mode += "-custom"
    return mode, stats, reward(session), cost if finite(cost) else None


def summarize(runs: list[tuple[Counter, float | None, float | None]]) -> dict:
    stats = Counter()
    scores, costs = [], []
    for counts, score, cost in runs:
        peak = max(stats["peak_worker_bytes"], counts["peak_worker_bytes"])
        stats.update(counts)
        stats["peak_worker_bytes"] = peak
        if score is not None:
            scores.append(score)
        if cost is not None:
            costs.append(cost)
    n = len(runs)
    passed = scores.count(1)
    cost = round(sum(costs), 6) if len(costs) == n else None
    stats["elapsed_s"] = round(stats["elapsed_s"], 1)
    return dict(runs=n, scored=len(scores), passed=passed, mean_reward=mean(scores) if scores else None,
                cost_usd=cost, cost_per_pass_usd=round(cost / passed, 6) if cost is not None and passed
                and len(scores) == n else None, **stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="Freehand session or directory of sessions / Harbor jobs")
    args = parser.parse_args()
    groups = defaultdict(list)
    seen = set()
    skipped = 0
    for root in args.roots:
        found = False
        for path in root.rglob(".state/meta.json"):
            session = path.resolve().parent.parent
            if not (session / "config.json").is_file() or not (session / "log/journal.jsonl").is_file():
                continue
            found = True
            if session in seen:
                continue
            seen.add(session)
            try:
                mode, counts, score, cost = read_run(session)
            except (ValueError, OSError):
                skipped += 1
                continue
            groups[mode].append((counts, score, cost))
        if not found:
            parser.error(f"no Freehand sessions found under {root}")
    if skipped:
        print(f"Skipped {skipped} unreadable session(s).", file=sys.stderr)
    if not groups:
        parser.error("no readable Freehand sessions")
    print(json.dumps({mode: summarize(runs) for mode, runs in groups.items()}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
