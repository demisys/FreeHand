"""Token use over a period: Freehand sessions, and for comparison Codex and Claude Code from their local logs.

Codex: ~/.codex/sessions/**/rollout-*.jsonl, the last `token_count` event of each rollout (cumulative usage; input
includes cached). Claude Code: ~/.claude/projects/*/*.jsonl, assistant entries' `message.usage`, deduplicated by
message ID and request ID (input excludes cache reads and writes, which are added here); without the sessions that
Freehand ran through Claude Code, which its own records cover. Costs are estimates at API
prices from the runtime's price table; models without a price are counted but not priced.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from freehand import session
from freehand.runtime import claude, osutil, providers
from freehand.runtime.agent import PRICING, base_model, cached_pricing, request_cost, token_cost


@dataclass
class Totals:
    sessions: set[str] = field(default_factory=set)
    calls: int = 0
    input: int = 0          # all input tokens, cached included
    cached: int = 0
    written: int = 0
    output: int = 0
    cost: float = 0.0
    unpriced: int = 0       # input tokens of models without a price

    def add(self, sid: str, model: str | None, calls: int, inp: int, cached: int, written: int, out: int,
            cost: float | None = None) -> None:
        self.sessions.add(sid)
        self.calls += calls
        self.input += inp
        self.cached += cached
        self.written += written
        self.output += out
        if cost is None:
            cost = estimate(model, inp, cached, written, out)
        if cost is None:
            self.unpriced += inp
        else:
            self.cost += cost


def pricing(model: str | None) -> dict[str, Any] | None:
    name = str(model or "")
    return PRICING.get(name) or PRICING.get(base_model(name)) or cached_pricing(name)


def estimate(model: str | None, inp: int, cached: int, written: int, out: int, written_1h: int = 0) -> float | None:
    """The cost of the sum of several requests: which of them were long is not known, so none is taken to be."""
    pr = pricing(model)
    return token_cost(pr, inp, cached, written, out, written_1h) if pr else None


def _lines(path: Path) -> Iterable[dict[str, Any]]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    except OSError:
        return


def freehand(since: float, by: dict[str, Totals]) -> None:
    for s in session.all_sessions():
        if s["updated"] < since:
            continue
        m = s.get("meta") or {}
        try:
            config = json.loads(osutil.read_text(s["path"] / "config.json"))
        except (OSError, ValueError):
            config = {}
        model = config.get("model")
        inp, cached, written, out = (int(m.get(key) or 0) for key in (
            "input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens"))
        if m.get("cost_known", True):
            cost = float(m.get("cost_usd") or 0)
        else:
            cost = estimate(model, inp, cached, written, out,
                            written if config.get("provider") == providers.CLAUDE else 0)
        by.setdefault(f"Freehand|{model}", Totals()).add(
            s["id"], model, int(m.get("model_calls") or 0), inp, cached, written, out, cost)


def codex(since: float, by: dict[str, Totals], root: Path | None = None) -> None:
    root = root or Path.home() / ".codex" / "sessions"
    for path in root.glob("**/rollout-*.jsonl") if root.is_dir() else []:
        if path.stat().st_mtime < since:
            continue
        model, total, calls = None, None, 0
        for ev in _lines(path):
            payload = ev.get("payload") or {}
            if ev.get("type") == "turn_context" and payload.get("model"):
                model = payload["model"]
            elif ev.get("type") == "event_msg" and payload.get("type") == "token_count" and payload.get("info"):
                calls += 1
                total = payload["info"].get("total_token_usage") or total
        if total:
            by.setdefault(f"Codex|{model}", Totals()).add(
                path.stem, model, calls, int(total.get("input_tokens") or 0), int(total.get("cached_input_tokens") or 0),
                int(total.get("cache_write_input_tokens") or 0), int(total.get("output_tokens") or 0))


def run_by_freehand() -> set[str]:
    """The Claude Code sessions behind Freehand's own, which freehand() counts. Those of a deleted one are not here:
    then only Claude Code's files are left to count them from."""
    found: set[str] = set()
    root = session.sessions_dir()
    for path in root.glob(f"*/.state/{claude.SESSIONS_FILE}") if root.is_dir() else []:
        try:
            found.update(path.read_text(encoding="utf-8").split())
        except (OSError, ValueError):
            continue
    for path in root.glob("*/.state/claude.json") if root.is_dir() else []:     # all there is of the first sessions
        try:
            found.update(point[1] for point in json.loads(path.read_text(encoding="utf-8"))["points"])
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
    return found


def claude_code(since: float, by: dict[str, Totals], root: Path | None = None) -> None:
    root = root or Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"
    ours = run_by_freehand()
    seen: set[tuple[Any, ...]] = set()              # over all files: a copied session repeats the requests before it
    # Freehand's own first: they are not counted, nor is what a session continued from one of them repeats.
    for path in sorted(root.glob("*/*.jsonl") if root.is_dir() else [], key=lambda path: path.stem not in ours):
        if path.stat().st_mtime < since:
            continue
        for ev in _lines(path):
            msg = ev.get("message") or {}
            u = msg.get("usage")
            if ev.get("type") != "assistant" or not u:
                continue
            key = (msg.get("id"), ev.get("requestId"))
            if None in key:                         # says too little to be recognized in another file
                key = (path, *key)
            if key in seen:
                continue
            seen.add(key)
            if path.stem in ours:
                continue
            [request] = providers.Claude.usage([u])["requests"]
            details, model = request["input_tokens_details"], msg.get("model")
            pr = pricing(model)
            by.setdefault(f"Claude Code|{model}", Totals()).add(
                path.stem, model, 1, request["input_tokens"], details["cached_tokens"], details["cache_write_tokens"],
                request["output_tokens"], request_cost(pr, request) if pr else None)


def collect(days: float) -> dict[str, Totals]:
    since = time.time() - days * 86400
    by: dict[str, Totals] = {}
    freehand(since, by)
    codex(since, by)
    claude_code(since, by)
    return by


def report(by: dict[str, Totals], by_model: bool) -> list[str]:
    groups: dict[str, Totals] = {}
    for key, t in by.items():
        tool, model = key.split("|", 1)
        name = f"{tool} · {model}" if by_model else tool
        g = groups.setdefault(name, Totals())
        g.sessions |= t.sessions
        for f in ("calls", "input", "cached", "written", "output", "cost", "unpriced"):
            setattr(g, f, getattr(g, f) + getattr(t, f))
    width = max([len(n) for n in groups] + [8])
    rows = [f"{'':{width}}  sessions   calls     input  cached    output  est. cost at API prices"]
    for name, g in sorted(groups.items(), key=lambda kv: -kv[1].input):
        cached = f"{100 * g.cached / g.input:.0f}%" if g.input else "-"
        cost = f"${g.cost:,.2f}" + (" + unpriced" if g.unpriced else "")
        rows.append(f"{name:{width}}  {len(g.sessions):>8}  {g.calls:>6}  {g.input / 1e6:>7.2f}M  {cached:>6}  "
                    f"{g.output / 1e6:>7.3f}M  {cost}")
    return rows
