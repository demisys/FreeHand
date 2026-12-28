"""Offline context.rewind diagnostics for analyze-sessions.py. Never print recorded code, text or IDs."""
from __future__ import annotations

import ast
import json
import math
import re
import warnings
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

from freehand import export, session, stats
from freehand.runtime import agent, claude, compaction, context_edit


USAGE = ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens")
BUCKETS = ("0", "1-3", "4-9", "10-39", "40+")


def number(value) -> float:
    # Missing components must also make their totals unknown.
    if type(value) in (float, int) and 0 <= value < math.inf:
        return value
    return math.nan


def target(value) -> str:
    return str(value) if re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]{1,10})?", str(value)) else "?"


def failed_target(pending: dict) -> str | None:
    """Only direct calls in failed cells, not mentions in comments, strings or function definitions."""
    args = export._args(pending["args"]) if isinstance(pending.get("args"), str) else {}
    code = args.get("code")
    if pending.get("tool") == "bash":
        command = args.get("command")
        if not isinstance(command, str) or "$FREEHAND_CONTEXT" not in command:
            return None
        code = command.partition("\n")[2].rsplit("\n", 1)[0]
    if not isinstance(code, str) or "rewind" not in code:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    for statement in tree.body:
        call = statement.value if isinstance(statement, ast.Expr) else None
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        owner = call.func.value
        if call.func.attr == "rewind" and isinstance(owner, ast.Name) and owner.id == "context":
            to = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "to"), None)
            return target(to.value) if isinstance(to, ast.Constant) else "?"
    return None


@dataclass
class Call:
    turn: int
    event: dict
    edit: dict | None = None
    failed: str | None = None
    tool_s: float | None = None
    later: int = 0
    thinking: float = math.nan

    @property
    def attempt(self) -> bool:
        return self.edit is not None or self.failed is not None

    def tokens(self, key: str) -> float:
        return number(self.event.get(key))


class Trace:
    def __init__(self):
        self.calls: list[Call] = []
        self.other_edits = False

    def record(self, turn: int, event: dict, pending: dict | None) -> None:
        kind = event["kind"]
        if kind == "model_call":
            if self.calls and turn <= self.calls[-1].turn:
                self.other_edits = True
            # The Claude adapter uses zero as a placeholder, even when thinking was billed.
            reasoning = number(event.get("reasoning_tokens"))
            self.calls.append(Call(turn, event, thinking=reasoning or math.nan))
        elif kind in ("rewind", "compaction"):
            # A user's undo is not a context.rewind(), and an additional cut breaks a fixed-path replay.
            self.other_edits = True
        elif self.calls and self.calls[-1].turn == turn:
            call = self.calls[-1]
            if kind == "transcript_edit":
                if event.get("rewound_to") is not None:
                    call.edit = event
                elif not event.get("viewed"):
                    self.other_edits = True
            elif kind in ("tool_result", "tool_error") and pending and not event.get("interrupted"):
                call.tool_s = (call.tool_s or 0) + number(event.get("duration_s"))
                if kind == "tool_error" or event.get("exit_code") or event.get("crashed") or event.get("killed"):
                    call.failed = failed_target(pending) or call.failed


def lifetimes(calls: list[Call]) -> Counter:
    """A write occupies [cached, cached + written). Only the next cached prefix survives for another read."""
    result = Counter()
    live = []
    for i, call in enumerate([*calls, None]):
        cached = call.tokens("cached_tokens") if call else 0
        written = call.tokens("cache_write_tokens") if call else 0
        if not math.isfinite(cached + written):
            return Counter({key: math.nan for key in BUCKETS})
        while live and live[-1][1] > cached:
            start, end, born = live.pop()
            reads = i - born - 1
            bucket = BUCKETS[bisect_left((0, 3, 9, 39), reads)]
            result[bucket] += end - max(start, cached)
            if start < cached:
                live.append((start, cached, born))
        if written:
            live.append((cached, cached + written, i))
    return result


def fill_thinking(directory: Path, project: Path, calls: list[Call]) -> None:
    """Match usage, not file or message order. Duplicate log lines must agree."""
    try:
        ids = (directory / ".state" / claude.SESSIONS_FILE).read_text(encoding="utf-8").split()
    except (OSError, ValueError):
        return
    matches = defaultdict(set)
    for sid in set(ids):
        if not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", sid):
            continue
        path = project / (sid + ".jsonl")
        if path.is_symlink():
            continue
        for event in stats._lines(path):
            if not isinstance(event, dict) or event.get("type") != "assistant":
                continue
            message = event.get("message")
            usage = message.get("usage") if isinstance(message, dict) else None
            if not isinstance(usage, dict):
                continue
            details = usage.get("output_tokens_details")
            n = details.get("thinking_tokens") if isinstance(details, dict) else None
            inp, cached, written, out = (usage.get(k) for k in (
                "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens"))
            if all(type(v) is int and v >= 0 for v in (inp, cached, written, out, n)) and n <= out:
                matches[inp + cached + written, cached, written, out].add(n)
    for call in calls:
        values = matches.get(tuple(call.tokens(k) for k in USAGE))
        if math.isnan(call.thinking) and values and len(values) == 1:
            call.thinking = next(iter(values))


def snapshot(directory: Path, edit: dict | None) -> list[dict]:
    if edit is None:
        return session._transcript_items(directory)
    # The absolute path may be from a different machine. Never follow paths supplied by a journal.
    name = str(edit.get("archive")).replace("\\", "/").rsplit("/", 1)[-1]
    path = directory / "log" / "outputs" / name
    if not re.fullmatch(r"rewind-\d+-[a-f0-9]{8}\.json", name) or path.is_symlink():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return []
    items = data.get("items") if isinstance(data, dict) else data
    return items if isinstance(items, list) and all(isinstance(it, dict) for it in items) else []


def passages(text: str):
    """Shortest run of complete lines starting at each line and spanning at least 200 characters."""
    offsets = list(accumulate(map(len, text.splitlines(keepends=True)), initial=0))
    for start in offsets:
        index = bisect_left(offsets, start + 200)
        if index == len(offsets):
            break
        end = offsets[index]
        # keep strips trailing whitespace, including the newline of a copied line range.
        if key := text[start:end].rstrip():
            yield key, start, end


def results(items: list[dict]):
    for item in items:
        if item.get("role") == "user":
            text = compaction.text(item.get("content"))
            if text.startswith(compaction.REWOUND):
                yield 0, text  # Copied text is still available, not a refetch.
        for part in context_edit._parts(item):
            if isinstance(part, dict):
                _, match = context_edit._result(part)
                if match:
                    yield int(match[1].split(".")[0]), match.string[:match.start()]


def refetches(directory: Path, cuts: list[Call]):
    """Attribute each resurfacing passage once, to the most recent cut that removed it."""
    lost = {}
    chars = Counter()
    repeated = defaultdict(Counter)
    previous = 0
    for cut in [*cuts, None]:
        items = snapshot(directory, cut.edit if cut else None)
        if not items:
            return None
        boundary = target(cut.edit["rewound_to"]) if cut else "0"
        if boundary == "?":
            return None
        retained = int(boundary.split(".")[0])
        removed = {}
        for turn, text in results(items):
            if turn > previous:
                chars[turn] += len(text)
            covered = 0
            found = set()
            for passage, start, end in passages(text):
                # Retained results and keep copies precede new calls in the next snapshot.
                if passage in lost:
                    found.add(passage)
                    if turn > previous:
                        repeated[lost[passage]][turn] += end - max(covered, start)
                        covered = end
                if cut and retained < turn < cut.turn:
                    removed[passage] = cut.turn
            # Identical overlapping windows can extend the same match within one result.
            for passage in found:
                del lost[passage]
        lost.update(removed)
        if cut:
            previous = cut.turn
    return chars, repeated


def rates(directory: Path, calls: list[Call]) -> tuple[float, float, float]:
    """USD per token: a read, the premium for writing instead of reading, and output."""
    try:
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}
    models = {agent.base_model(c.event.get("request_model") or c.event.get("model") or cfg.get("model"))
              for c in calls}
    unknown = (math.nan,) * 3
    if len(models) != 1:
        return unknown
    model = models.pop()
    prices = cfg.get("pricing_per_token") or agent.PRICING.get(model)
    if not isinstance(prices, dict) or prices.get("long"):
        return unknown
    if cfg.get("provider") != "claude" and not model.startswith("claude-"):
        return unknown
    read = number(prices.get("cached_input"))
    return read, 2 * number(prices.get("input")) - read, number(prices.get("output"))


def refetch_tokens(call: Call, following: Call, chars: int, repeated: int) -> float:
    # Split the next write by visible characters, after allowing for the model's own output.
    # Bound by input growth (cache misses), then by half a token per character (mixed text and images).
    growth = following.tokens("input_tokens") - call.tokens("input_tokens")
    written = following.tokens("cache_write_tokens")
    output = call.tokens("output_tokens")
    if not math.isfinite(growth + written + output):
        return math.nan
    budget = max(0, min(growth, written) - output)
    return round(repeated * min(0.5, budget / chars))


def fmt(value: float, spec: str = "") -> str:
    return format(value, spec) if math.isfinite(value) else "?"


def usage(row: Counter) -> str:
    return (f"output={fmt(row['output'])} thinking={fmt(row['thinking'])}"
            f" model_s={fmt(row['model_s'], '.1f')} tool_s={fmt(row['tool_s'], '.1f')}")


def estimates(row: Counter) -> str:
    return (f"refetch_chars={fmt(row['chars'])} refetch_tokens~{fmt(row['tokens'])}  1h USD est:"
            f" reads_saved={fmt(row['reads'], '.4f')} overhead={fmt(row['overhead'], '.4f')}"
            f" refetch={fmt(row['refetch'], '.4f')} net={fmt(row['net'], '+.4f')}")


def summary(counts: Counter) -> None:
    written = sum(counts[k] for k in BUCKETS)
    buckets = " ".join(f"{k}={fmt(counts[k])}" for k in BUCKETS)
    print(f"  cache_writes={fmt(written)} by subsequent cached calls: {buckets}")
    print(f"  rewind attempts: cuts={counts['cuts']} failed={counts['failed']} retries={counts['retries']}"
          f"  {usage(counts)}")
    if counts["cuts"] or counts["failed"]:
        print("    " + estimates(counts))


def report(directory: Path, trace: Trace, project: Path | None) -> Counter:
    calls = trace.calls
    counts = lifetimes(calls)
    if not any(c.attempt for c in calls):
        summary(counts)
        return counts
    cuts = [c for c in calls if c.edit]
    if project:
        fill_thinking(directory, project, calls)
    matches = refetches(directory, cuts) if cuts and not trace.other_edits else None
    read, premium, output = rates(directory, calls)
    # The no-rewind comparison omits all attempt calls. Don't count their reads a second time.
    later = 0
    for call in reversed(calls):
        call.later = later
        later += not call.attempt
    pairs = {c.turn: (c, following) for c, following in zip(calls, calls[1:])}
    for i, call in enumerate(calls):
        if not call.attempt:
            continue
        retry = i > 0 and calls[i - 1].failed is not None
        dest = target(call.edit["rewound_to"]) if call.edit else call.failed
        label = "cut" if call.edit else "failed"
        row = Counter(cuts=int(bool(call.edit)), failed=int(not call.edit), retries=int(retry),
                      output=call.tokens("output_tokens"), thinking=call.thinking,
                      model_s=number(call.event.get("latency_s")), tool_s=number(call.tool_s))
        drop = written = math.nan
        if i + 1 < len(calls):
            following = calls[i + 1]
            drop = call.tokens("input_tokens") - following.tokens("input_tokens")
            written = following.tokens("cache_write_tokens")
        # Price all inputs as reads plus a write premium. The work preceding this attempt would
        # still be written once; only the *following* write (notes or failed cell) goes away.
        row["reads"] = drop * call.later * read
        row["overhead"] = call.tokens("input_tokens") * read + row["output"] * output + written * premium
        at = []
        if call.edit and matches is None:
            row.update(chars=math.nan, tokens=math.nan, refetch=math.nan)
        elif call.edit:
            chars, repeated = matches
            for turn, size in sorted(repeated[call.turn].items()):
                if turn not in pairs or pairs[turn][0].attempt:
                    continue
                source, following = pairs[turn]
                tokens = refetch_tokens(source, following, chars[turn], size)
                row["chars"] += size
                row["tokens"] += tokens
                row["refetch"] += tokens * (premium + source.later * read)
                at.append(f"T{turn}:{fmt(tokens)}")
        row["net"] = row["reads"] - row["overhead"] - row["refetch"] if not trace.other_edits else math.nan
        counts.update(row)
        print(f"  T{call.turn} {'retry ' if retry else ''}{label} -> {dest}  drop={fmt(drop)} later={call.later}"
              f" next_write={fmt(written)}  {usage(row)}")
        print("    " + estimates(row))
        if at:
            print("    refetch by result turn (est. tokens): " + " ".join(at))
    summary(counts)
    return counts
