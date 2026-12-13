"""Compare recorded Freehand sessions by Python tool mode. No API calls or session text in the report."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from freehand.export import journal


# A proxy for shell use, not a shell parser: also catch `uv run python` and paths to a venv.
PYTHON = re.compile(r"(?:^|[\s/;|&(])python(?:3(?:\.\d+)?)?(?=$|[\s<;|&)])")
TOTALS = ("turn", "model_calls", "tool_calls", "bash_calls", "python_calls", "elapsed_s", "input_tokens",
          "cached_tokens", "output_tokens")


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
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    try:
        value = float((trial / "verifier" / "reward.txt").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if math.isfinite(value) else None


def summarize(sessions: list[Path]) -> dict:
    stats = Counter(finished=0, python_runs=0, repeat_python_runs=0, python_via_bash=0, python_source_chars=0,
                    tool_errors=0, timeouts=0, reused_worker=0, resets=0, crashes=0, peak_worker_bytes=0)
    scores, costs = [], []
    for session in sessions:
        meta = json.loads((session / ".state/meta.json").read_text(encoding="utf-8"))
        stats.update({k: meta.get(k, 0) for k in TOTALS})
        stats["finished"] += meta.get("status") in ("done", "idle")
        stats["python_runs"] += meta.get("python_calls", 0) > 0
        stats["repeat_python_runs"] += meta.get("python_calls", 0) > 1
        if meta.get("cost_known", True) and meta.get("cost_usd") is not None:
            costs.append(meta["cost_usd"])
        score = reward(session)
        if score is not None:
            scores.append(score)
        for event in journal(session):
            kind = event.get("kind")
            if kind == "tool_call":
                try:
                    args = json.loads(event.get("args") or "{}")
                except (TypeError, ValueError):   # older journals may have truncated the arguments
                    continue
                if not isinstance(args, dict):
                    continue
                if event.get("tool") == "bash" and PYTHON.search(str(args.get("command", ""))):
                    stats["python_via_bash"] += 1
                if event.get("tool") == "python" and isinstance(args.get("code"), str):
                    stats["python_source_chars"] += len(args["code"])
            elif kind == "tool_error":
                stats["tool_errors"] += 1
            elif kind == "tool_result":
                stats["tool_errors"] += bool(event.get("exit_code") or event.get("killed") or event.get("crashed"))
                stats["timeouts"] += bool(event.get("killed"))
                if event.get("tool") == "python":
                    stats["reused_worker"] += bool(event.get("reused_worker"))
                    stats["resets"] += bool(event.get("reset"))
                    stats["crashes"] += bool(event.get("crashed"))
                    stats["peak_worker_bytes"] = max(stats["peak_worker_bytes"], event.get("peak_bytes", 0))
    n = len(sessions)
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
            config = json.loads((session / "config.json").read_text(encoding="utf-8"))
            mode = config.get("python_repl", "off")
            if mode not in ("off", "stateful", "stateless"):
                parser.error("invalid python_repl setting in a recorded session")
            groups[mode].append(session)
        if not found:
            parser.error(f"no Freehand sessions found under {root}")
    print(json.dumps({mode: summarize(sessions) for mode, sessions in groups.items()}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
