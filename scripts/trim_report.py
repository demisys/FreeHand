"""Offline trim and Responses prefix diagnostics for analyze-sessions.py. Never load the trace's content blobs."""
from __future__ import annotations

import ast
import math
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from freehand.runtime import calltrace


@dataclass
class Call:
    turn: int
    event: dict
    trimmed: bool = False
    span: int | None = None
    comparable: bool = True
    break_after: bool = False
    request: dict | None = None

    def usage(self) -> tuple[int, int] | None:
        inp, cached = self.event.get("input_tokens"), self.event.get("cached_tokens")
        if (not self.event.get("purpose") and self.comparable and type(inp) is int and inp > 0
                and type(cached) is int and 0 <= cached <= inp):
            return inp, cached
        return None


class Trace:
    def __init__(self):
        self.calls: list[Call] = []
        self.start: int | None = None

    def record(self, turn: int, event: dict) -> None:
        kind = event["kind"]
        if kind == "model_call":
            self.calls.append(Call(turn, event))
            if event.get("purpose"):
                self.start = None
        elif self.calls:
            call = self.calls[-1]
            if kind == "transcript_edit":
                if (call.turn == turn and event.get("when") == "mid-turn" and not event.get("viewed")
                        and event.get("rewound_to") is None):
                    call.trimmed = True
                elif not event.get("viewed"):
                    call.break_after = True
                self.start = None
            elif kind == "input_transformations":
                call.comparable = False  # The provider changed the input of the call just recorded.
                self.start = None
            elif kind in ("transcript_revert", "compaction", "rewind", "image_strip", "reasoning_strip", "api_switch"):
                call.break_after = True
                self.start = None
            elif kind in ("user", "interrupt", "tool_error"):
                self.start = None
                if call.trimmed:
                    call.break_after = True

    def cell(self, tree: ast.Module | None, result: dict) -> None:
        """Estimate model calls per trim from direct top-level Python calls, not mentions or function bodies."""
        if not self.calls or not tree or result.get("exit_code") or result.get("killed") or result.get("crashed"):
            self.start = None
            return
        if result.get("reset") or not result.get("reused_worker"):
            self.start = None
        for stmt in tree.body:
            expr = stmt.value if isinstance(stmt, ast.Expr) else None
            func = expr.func if isinstance(expr, ast.Call) else None
            if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                    and func.value.id == "context"):
                continue
            if func.attr == "beginTrim" and self.start is None:
                self.start = len(self.calls)
            elif func.attr == "cancel":
                self.start = None
            elif func.attr == "save" and self.start is not None:
                # All saves in a turn produce one edit, starting at the earliest matched begin.
                call = self.calls[-1]
                if call.span is None:
                    call.span = len(self.calls) - self.start + 1
                self.start = None


def valid_request(row: dict) -> bool:
    keep, size, added = row.get("keep"), row.get("items"), row.get("add")
    ts, frame = row.get("ts"), row.get("frame")
    return (row.get("key") == "input" and isinstance(frame, str) and bool(frame)
            and type(keep) is int and keep >= 0 and type(size) is int and isinstance(added, list)
            and keep + len(added) == size and type(ts) in (int, float) and 0 <= ts < math.inf)


def match_requests(directory: Path, calls: list[Call]) -> None:
    """Attach only unambiguous, metered Responses requests. Aggregated usage isn't a context size."""
    # A fork inherits the journal and turn counter but starts its own trace at request 1.
    journal: dict[tuple[int, int], Call | None] = {}
    for call in calls:
        n = call.event.get("request")
        if type(n) is int:
            key = call.turn, n
            journal[key] = call if key not in journal else None

    # Only request rows carry a turn. Duplicate requests or outcomes make the number ambiguous.
    requests: dict[int, dict | None] = {}
    usages: dict[int, dict | None] = {}
    for row in calltrace._lines(calltrace.trace_dir(directory) / "requests.jsonl"):
        if not isinstance(row, dict) or type(row.get("n")) is not int:
            continue
        n = row["n"]
        if row.get("kind") == "request":
            requests[n] = row if n not in requests else None
        elif row.get("kind") == "response":
            ok = row.get("ok") is True and n in requests and n not in usages
            usages[n] = row.get("usage") if ok else None

    for n, request in requests.items():
        usage = usages.get(n)
        if not request or type(request.get("turn")) is not int or not isinstance(usage, dict):
            continue
        call = journal.get((request["turn"], n))
        if not call:
            continue
        if usage.get("requests") or usage.get("last_request"):
            parts = usage.get("requests")
            if not isinstance(parts, list) or len(parts) != 1:
                call.comparable = False
            continue
        if not valid_request(request):
            continue
        details = usage.get("input_tokens_details")
        if not isinstance(details, dict) or type(details.get("cached_tokens")) is not int:
            call.comparable = False  # The journal alone can't distinguish a missing count from zero.
        elif call.usage() == (usage.get("input_tokens"), details["cached_tokens"]):
            call.request = request


@dataclass
class Boundary:
    number: int
    items: int
    cached: int
    last_use: float


def predictions(calls: list[Call]) -> dict[int, tuple[int, int, int]]:
    """Stack of intact requests. keep counts identical item hashes since the preceding *attempt*, even on retries."""
    live: list[Boundary] = []
    predicted = {}
    for i, (prior, current) in enumerate(pairwise(calls)):
        previous, row = prior.request, current.request
        if (prior.break_after or not previous or not row or row["n"] != previous["n"] + 1
                or row["frame"] != previous["frame"] or row["ts"] < previous["ts"]
                or row["keep"] > previous["items"]):
            live.clear()
            continue
        keep, ts = row["keep"], row["ts"]
        while live and live[-1].items > keep:
            live.pop()
        cached = current.event["cached_tokens"]
        if 0 < keep == previous["items"] and row["items"] > keep:
            # Only a clean append teaches us the endpoint. An unknown one still shadows shorter matches.
            known = cached if not prior.trimmed and cached <= prior.event["input_tokens"] else 0
            live.append(Boundary(previous["n"], keep, known, ts))
        elif not prior.trimmed or keep == previous["items"]:
            live.clear()
        elif live and live[-1].cached:
            boundary = live[-1]
            predicted[i] = (boundary.number, boundary.cached, int(ts - boundary.last_use))
            if cached == boundary.cached:
                boundary.last_use = ts
    return predicted


def report(directory: Path, trace: Trace) -> Counter:
    counts = Counter()
    calls = trace.calls
    predicted = {}
    if any(c.trimmed for c in calls):
        try:
            match_requests(directory, calls)
            predicted = predictions(calls)
        except (OSError, ValueError, RecursionError):
            pass  # The journal is useful even without a readable request trace.
    for i, call in enumerate(calls):
        if not call.trimmed:
            continue
        counts["trims"] += 1
        if call.span:
            counts["single" if call.span == 1 else "multi"] += 1
            counts["extra_calls"] += call.span - 1
        prefix = f"  T{call.turn} calls={call.span or '?'}"
        before = call.usage()
        after = calls[i + 1].usage() if not call.break_after and i + 1 < len(calls) else None
        if before and after:
            inp, cached = after
            net = inp - before[0]
            counts.update(measured=1, net=net, input=inp, cached=cached, uncached=inp - cached)
            prefix += f" net={net:+} input={inp} cached={cached} uncached={inp - cached}"
        else:
            prefix += " net=? input=? cached=? uncached=?"
        if not (before and after and i in predicted):
            counts["unknown"] += 1
            print(prefix, "boundary=?")
            continue
        number, expected, idle = predicted[i]
        group = "recent" if idle < 1800 else "stale"
        outcome = "exact" if cached == expected else "zero" if not cached else "different"
        counts[group] += 1
        counts[group + "_exact"] += outcome == "exact"
        print(prefix, f"boundary=#{number} expected={expected} idle_s={idle} {group} {outcome}")
    summary(counts)
    return counts


def summary(c: Counter) -> None:
    print(f"  trims={c['trims']} single={c['single']} multi={c['multi']} extra_calls={c['extra_calls']}")
    print(f"  measured={c['measured']} net={c['net']:+} input={c['input']}"
          f" cached={c['cached']} uncached={c['uncached']}")
    print(f"  recent_exact={c['recent_exact']}/{c['recent']} stale_exact={c['stale_exact']}/{c['stale']}"
          f" unknown={c['unknown']}")
