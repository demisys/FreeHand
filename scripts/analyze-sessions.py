"""Inspect Freehand sessions offline. Counts come from the full journal, even after transcript edits."""
from __future__ import annotations

import argparse
import ast
import re
import sys
import warnings
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from freehand import export, session
from freehand.runtime import compaction, context_edit

import rewind_report
import trim_report


GIT_STATUS = re.compile(r"\bgit\s+status\b")


def called_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id
    return None


def parse_cell(code: str | None) -> ast.Module | None:
    try:
        # Parser warnings can quote a line of the recorded source.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(code) if isinstance(code, str) else None
    except (SyntaxError, ValueError, RecursionError):
        return None


class Activity(ast.NodeVisitor):
    """Count source patterns, not executions. A loop counts once and a function body isn't a new cell."""

    def __init__(self):
        self.imports = set()
        self.helpers = set()
        self.reads = set()
        self.names = defaultdict(Counter)

    def cell(self, tree: ast.Module | None, result: dict, counts: Counter) -> None:
        counts["python"] += 1
        if result.get("reused_worker") and not result.get("reset"):
            counts["reused"] += 1
        else:
            self.imports.clear()
            self.helpers.clear()
        if result.get("reset"):
            counts["resets"] += 1
        if result.get("exit_code") or result.get("killed") or result.get("crashed"):
            counts["errors"] += 1
        if tree is None:
            counts["unparsed"] += 1
            return
        self.counts = counts
        self.earlier = self.helpers.copy()
        if tree.body and isinstance(tree.body[-1], ast.Expr) and called_name(tree.body[-1].value) == "read_file":
            counts["displayed"] += 1
        self.visit(tree)

    def record(self, kind: str, name: str, key: str) -> None:
        self.counts[key] += 1
        self.names[kind, name][key] += 1

    def visit_Import(self, node):
        for alias in node.names:
            name = alias.name
            if isinstance(node, ast.ImportFrom):
                name = "." * node.level + (node.module + "." if node.module else "") + name
            self.record("import", name, "imports")
            if name in self.imports:
                self.record("import", name, "reimports")
            self.imports.add(name)

    visit_ImportFrom = visit_Import

    def visit_FunctionDef(self, node):
        self.record("helper", node.name, "defs")
        if node.name in self.helpers:
            self.record("helper", node.name, "redefs")
        self.helpers.add(node.name)
        self.earlier.discard(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        pass

    def visit_Lambda(self, node):
        pass

    def visit_Compare(self, node):
        if (isinstance(node.left, ast.Constant) and node.left.value == "context"
                and isinstance(node.ops[0], (ast.In, ast.NotIn)) and called_name(node.comparators[0]) == "globals"):
            self.counts["guards"] += 1
        self.generic_visit(node)

    def visit_Call(self, node):
        name = called_name(node)
        if name in self.helpers:
            self.record("helper", name, "calls")
            if name in self.earlier:
                self.record("helper", name, "later")
        elif name == "read_file":
            self.read(node)
        elif name == "print":
            self.counts["printed"] += sum(called_name(arg) == "read_file" for arg in node.args)
        elif name == "bash" and node.args and isinstance(node.args[0], ast.Constant):
            if GIT_STATUS.search(str(node.args[0].value)):
                self.counts["git_status"] += 1
        self.generic_visit(node)

    def read(self, node: ast.Call) -> None:
        self.counts["reads"] += 1
        args = dict(zip(("path", "start", "end"), node.args))
        args.update((kw.arg, kw.value) for kw in node.keywords)
        numbered = args.get("numbered")
        if isinstance(numbered, ast.Constant) and numbered.value is True:
            self.counts["numbered"] += 1
        key = tuple(ast.dump(args[k]) if k in args else None for k in ("path", "start", "end"))
        if key in self.reads:
            self.counts["rereads"] += 1
        self.reads.add(key)


EVENTS = {"user": "user", "assistant": "reply", "transcript_edit": "edits", "compaction": "compactions",
          "reasoning": "summaries", "rewind": "rewinds", "interrupt": "interrupts"}
TOKENS = ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")


def prefix_mismatches(entries) -> set[str]:
    if not isinstance(entries, list):
        return set()
    return {entry["id"] for entry in entries
            if isinstance(entry, dict) and entry.get("type") == "reasoning" and entry.get("action") == "removed"
            and entry.get("reason") == "prefix_mismatch" and isinstance(entry.get("id"), str)}


def steps(directory: Path, trace: rewind_report.Trace | None = None, trims: trim_report.Trace | None = None):
    """Group by journal turn, not by tool call. Compaction can add requests to the same turn."""
    activity = Activity()
    rows = []
    first_mismatch = {}
    previous = set()
    for turn, events in groupby(export.journal(directory), key=lambda e: e.get("turn", 0)):
        if type(turn) is not int:
            continue
        counts = Counter()
        removed = set()
        pending = None
        for event in events:
            kind = event.get("kind")
            if not isinstance(kind, str):
                continue
            if trace is not None:
                trace.record(turn, event, pending)
            if trims is not None:
                trims.record(turn, event)
            if kind in EVENTS:
                counts[EVENTS[kind]] += 1
            if kind == "model_call":
                counts["model_calls"] += 1
                for key in TOKENS:
                    value = event.get(key)
                    if type(value) is int:
                        counts[key] += value
            elif kind == "input_transformations":
                removed.update(prefix_mismatches(event.get("entries")))
            elif kind == "tool_call":
                pending = event
            elif kind in ("tool_error", "interrupt", "assistant", "finish", "turn_end"):
                pending = None
            elif kind == "tool_result":
                tool = event.get("tool")
                raw = pending.get("args") if pending and pending.get("tool") == tool else None
                pending = None
                if event.get("interrupted"):
                    continue
                args = export._args(raw) if isinstance(raw, str) else {}
                if tool == "python":
                    tree = parse_cell(args.get("code"))
                    activity.cell(tree, event, counts)
                    if trims is not None:
                        trims.cell(tree, event)
                elif tool == "bash":
                    command = str(args.get("command", ""))
                    if GIT_STATUS.search(command):
                        counts["git_status"] += 1
                    if trims is not None and "$FREEHAND_CONTEXT" in command:
                        lines = command.strip().split("\n")
                        if lines[0] == "python3 \"$FREEHAND_CONTEXT\" <<'PY'" and lines[-1] == "PY":
                            trims.cell(parse_cell("\n".join(lines[1:-1])), event)
        new = removed - previous
        counts["mismatch"] = len(removed)
        counts["new"] = len(new)
        counts["gone"] = len(previous - removed)
        for identifier in new:
            first_mismatch.setdefault(identifier, turn)
        previous = removed
        rows.append((turn, counts))
    return rows, first_mismatch, activity.names


def item_labels(item: dict, first_mismatch: dict[str, int]):
    """Collapse calls into their results. Never emit arbitrary item types, message text or provider IDs."""
    kind = item.get("type")
    role = item.get("role")
    content = item.get("content")
    text = compaction.text(content)
    if kind == "reasoning":
        turn = first_mismatch.get(str(item.get("id")))
        yield "R" if turn is None else f"R!{turn}"
    elif role == "assistant":
        if any(item.get(key) for key in ("reasoning", "reasoning_content", "reasoning_details")):
            yield "R"
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("thinking", "redacted_thinking"):
                    yield "R"
        if text:
            yield "summary" if text.startswith("[Tool summary] ") else "A"
    elif kind in context_edit.RESPONSE_CALLS or item.get("tool_calls"):
        return
    elif refs := list(context_edit.result_refs(item)):
        for ref in refs:
            yield "t" + ref
    elif kind in context_edit.RESPONSE_RESULTS or role == "tool":
        yield "t?"
    elif text.startswith(compaction.PREFIX):
        yield "compact"
    elif text.startswith("[harness] turn "):
        yield "status"
    elif text.startswith("[harness] loaded your edited"):
        yield "edit"
    elif role in ("developer", "system") or text.startswith("[harness]"):
        yield "note"
    else:
        yield "user" if role == "user" else "?"


def schedule(directory: Path, first_mismatch: dict[str, int]) -> str:
    items = session._transcript_items(directory)
    return " ".join(label for item in items for label in item_labels(item, first_mismatch)) or "(unavailable)"


SUMMARY = (("model_calls", *TOKENS),
           ("summaries", "edits", "compactions", "mismatch_ids"),
           ("python", "reused", "resets", "errors", "unparsed", "imports", "reimports", "guards", "git_status"),
           ("defs", "redefs", "calls", "later", "reads", "rereads", "numbered", "printed", "displayed"))


def print_summary(title: str, counts: Counter) -> None:
    print(title)
    for fields in SUMMARY:
        print("  " + " ".join(f"{k}={counts[k]}" for k in fields))


def print_steps(rows) -> None:
    columns = (*TOKENS, "model_calls", "summaries", "mismatch", "new", "gone")
    print("turn   input  cached    rTok summ  drop  +new -gone  activity")
    for turn, row in rows:
        activity = " ".join(f"{k}={v}" if v > 1 else k for k, v in row.items() if v and k not in columns)
        print(f"{turn:4} {row['input_tokens']:7} {row['cached_tokens']:7} {row['reasoning_tokens']:7}"
              f" {row['summaries']:4} {row['mismatch']:5} {row['new']:5} {row['gone']:5}  {activity}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Python counts are static patterns in cells with recorded results, not executions. "
        "Function bodies are skipped. 'later' counts helper calls in later cells on the same worker. "
        "See docs/benchmarks.md for the counters and examples."))
    parser.add_argument("roots", nargs="+", type=Path, help="session directories or parents to search recursively")
    parser.add_argument("--steps", action="store_true", help="per-turn usage, reasoning prefix mismatches and activity")
    parser.add_argument("--schedule", action="store_true",
                        help="retained transcript: R reasoning, R!5 first mismatch on turn 5, t tool result, A reply")
    parser.add_argument("--names", action="store_true", help="include import and helper identifiers across sessions")
    parser.add_argument("--trims", action="store_true",
                        help="mid-turn trims, model calls per trim, net context changes and Responses cache boundaries")
    parser.add_argument("--rewinds", action="store_true",
                        help="context.rewind attempts, cache write lifetimes, refetches and estimated 1h savings")
    parser.add_argument("--claude-project", type=Path, metavar="DIR",
                        help="with --rewinds, match thinking tokens in this local Claude Code project directory")
    args = parser.parse_args()
    if args.claude_project and (not args.rewinds or not args.claude_project.is_dir()):
        parser.error("--claude-project requires --rewinds and a local project directory")
    sessions = set()
    for root in args.roots:
        found = {p.resolve().parent.parent for p in root.rglob("log/journal.jsonl") if p.is_file()}
        if not found:
            parser.error(f"no Freehand sessions found under {root}")
        sessions.update(found)

    totals = Counter()
    rewind_totals = Counter()
    trim_totals = Counter()
    names = defaultdict(Counter)
    for directory in sorted(sessions):
        trace = rewind_report.Trace() if args.rewinds else None
        trims = trim_report.Trace() if args.trims else None
        try:
            rows, first_mismatch, identifiers = steps(directory, trace, trims)
        except (OSError, ValueError, RecursionError):
            print(f"Skipping unreadable session: {directory}", file=sys.stderr)
            continue
        counts = Counter(sessions=1, mismatch_ids=len(first_mismatch))
        for _, row in rows:
            counts.update(row)
        totals.update(counts)
        print_summary(str(directory), counts)
        if args.steps:
            print_steps(rows)
        if args.schedule:
            print("schedule:", schedule(directory, first_mismatch))
        if trims is not None:
            trim_totals.update(trim_report.report(directory, trims))
        if trace is not None:
            rewind_totals.update(rewind_report.report(directory, trace, args.claude_project))
        if args.names:
            for key, values in identifiers.items():
                names[key].update(values)
                names[key]["sessions"] += 1
    if not totals:
        parser.error("no readable Freehand sessions")
    if totals["sessions"] > 1:
        print_summary(f"Total ({totals['sessions']} sessions)", totals)
        if args.trims:
            trim_report.summary(trim_totals)
        if args.rewinds:
            rewind_report.summary(rewind_totals)
    for (kind, name), counts in sorted(names.items()):
        keys = ("imports", "reimports") if kind == "import" else ("defs", "redefs", "calls", "later")
        print(kind, name, " ".join(f"{k}={counts[k]}" for k in ("sessions", *keys)))


if __name__ == "__main__":
    main()
