"""Preview the ten-turn benchmark for Claude Code offline, or run one tool setup with its own sign-in."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, suppress
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import threading
import time

SCRIPTS = Path(__file__).resolve().parent
TASKS = runpy.run_path(str(SCRIPTS / "benchmark-harnesses.py"))
MODEL = "claude-opus-5-6"
EFFORT = "high"
MAX_COST = 3.0
TURN_TIMEOUT_S = 900
CORE = "Bash,Read,Edit,Write"
# Claude Code's defaults also describe agents, workflows and more. The minimal setup separates the cost of those
# descriptions from the effect of replacing the shell and file tools with Python.
MODES = {"standard": ("default", False), "minimal": (CORE, False),
         "standard-python": ("default", True), "python": ("", True)}
USAGE = {"uncached": "inputTokens", "cache_write": "cacheCreationInputTokens", "cached": "cacheReadInputTokens",
         "output": "outputTokens"}


def command(mode, model, effort, max_cost, claude="claude"):
    tools, python = MODES[mode]
    servers = {"repl": {"command": sys.executable, "args": [str(SCRIPTS / "python-mcp.py")], "alwaysLoad": True}}
    allowed = ",".join(filter(None, [CORE if tools else "", "mcp__repl__python" if python else ""]))
    return [claude, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--model", model, "--effort", effort, "--max-budget-usd", str(max_cost), "--tools", tools,
            "--allowedTools", allowed, "--permission-mode", "dontAsk", "--no-session-persistence",
            # Leave out personal instructions, hooks, plugins and other MCP servers.
            "--setting-sources", "", "--strict-mcp-config",
            "--mcp-config", json.dumps({"mcpServers": servers if python else {}})]


def environment():
    return dict(TASKS["environment"](), CLAUDE_CODE_EXPERIMENTAL_CODE_MODE="0", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
                CLAUDE_CODE_MCP_AUTO_BACKGROUND_MS="0", DISABLE_AUTOUPDATER="1")


class Session:
    """One Claude Code process for all questions, so that the Python state and the conversation both persist."""

    def __init__(self, proc, events):
        self._proc = proc
        self._events = events
        self.setup = {}
        self.tools = Counter()
        self.errors = 0
        self.context = {}  # by message ID: one reply arrives as several events that repeat its usage
        self.usage = dict.fromkeys(USAGE, 0)
        self.cost = 0.0

    def submit(self, question):
        message = {"type": "user", "message": {"role": "user", "content": question}}
        try:
            print(json.dumps(message), file=self._proc.stdin, flush=True)
        except BrokenPipeError:             # it ended before it could read the question
            return "disconnected", ""
        watchdog = threading.Timer(TURN_TIMEOUT_S, self._proc.kill)
        watchdog.start()
        try:
            for line in self._proc.stdout:
                self._events.write(line)
                try:
                    event = json.loads(line)
                except ValueError:          # not from Claude Code, e.g. from a wrapper script
                    continue
                if event["type"] == "result":
                    self._total(event)
                    status = event["subtype"] if event["subtype"] != "success" else (
                        "error" if event["is_error"] else "replied")
                    return status, event.get("result") or ""
                self._observe(event)
        finally:
            watchdog.cancel()
        return "disconnected", ""

    def _observe(self, event):
        if event["type"] == "system" and event.get("subtype") == "init":
            self.setup = {key: event.get(key) for key in ("model", "tools", "mcp_servers", "claude_code_version")}
        if event["type"] not in ("assistant", "user") or not isinstance(event["message"]["content"], list):
            return
        if event["type"] == "assistant":
            usage = event["message"]["usage"]
            self.context[event["message"]["id"]] = sum(usage.get(key) or 0 for key in (
                "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        for block in event["message"]["content"]:
            if block["type"] == "tool_use":
                self.tools[block["name"]] += 1
            elif block["type"] == "tool_result":
                self.errors += bool(block.get("is_error"))

    def _total(self, result):
        # Unlike the result's own usage, this covers the whole session so far, including any subagents.
        if not result.get("modelUsage"):    # an error can come without it: what was counted before stays
            return
        models = result["modelUsage"].values()
        self.usage = {name: sum(model[key] for model in models) for name, key in USAGE.items()}
        self.cost = result.get("total_cost_usd", self.cost)

    def totals(self):
        return dict(self.usage, estimated_usd=round(self.cost, 8), model_calls=len(self.context),
                    tool_calls=self.tools.total(), tool_errors=self.errors)


@contextmanager
def claude_code(args, work, out):
    with (out / "events.jsonl").open("w", encoding="utf-8") as events, (out / "stderr.txt").open("wb") as errors, \
            subprocess.Popen(args, cwd=work, env=environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=errors, encoding="utf-8") as proc:
        try:
            yield Session(proc, events)
        finally:
            with suppress(BrokenPipeError):
                proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def run(mode, out, model=MODEL, effort=EFFORT, max_cost=MAX_COST, claude="claude"):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    stages = []
    with tempfile.TemporaryDirectory(prefix="claude-") as directory:
        work = Path(directory) / "work"
        work.mkdir()
        questions = TASKS["prepare"](work)
        dataset = work / "requests.jsonl"
        original = dataset.read_bytes()
        full, winners = TASKS["audit_reference"](dataset)

        def grade(name, reply, expected):
            if expected is not None:
                return {"answer": TASKS["matches"](reply, expected)}
            checks = TASKS["check_code"](work, name)
            if name == "audit":
                flags = ["--paired", "--by", "path", "--by", "region", "--by", "tier"]
                intact = dataset.is_file() and dataset.read_bytes() == original
                checks["full_dataset"] = intact and TASKS["check_cli"](work, flags, original.decode(), full)
                checks["answer"] = TASKS["matches"](reply, winners)
            return checks

        with claude_code(command(mode, model, effort, max_cost, claude), work, out) as session:
            for name, (question, expected) in zip(TASKS["NAMES"], questions, strict=True):
                previous, start = session.totals(), time.monotonic()
                status, reply = session.submit(question)
                elapsed = round(time.monotonic() - start, 3)
                checks = grade(name, reply, expected) if status == "replied" else {}
                totals = session.totals()
                passed = bool(checks) and all(checks.values())
                stages.append(dict(stage=name, status=status, passed=passed, checks=checks, elapsed_s=elapsed,
                                   **{key: round(value - previous[key], 8) for key, value in totals.items()}))
                result = dict(mode=mode, model=model, effort=effort, data_sha256=hashlib.sha256(original).hexdigest(),
                              passed=len(stages) == len(TASKS["NAMES"]) and all(s["passed"] for s in stages),
                              elapsed_s=round(sum(s["elapsed_s"] for s in stages), 3), **totals,
                              max_context=max(session.context.values(), default=0), tools=dict(session.tools),
                              setup=session.setup, stages=stages)
                (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                print(f"{mode} {name}: {status}, passed={passed}, {elapsed:.1f}s, cumulative "
                      f"${totals['estimated_usd']:.4f}", flush=True)
                if status != "replied":
                    break
        program = work / "report.py"
        if program.is_file() and not program.is_symlink():
            shutil.copyfile(program, out / "report.py")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=MODES, help="spend plan quota on one trial (default is offline)")
    parser.add_argument("--out", type=Path, help="results root, with a new subdirectory for each setup")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--effort", default=EFFORT)
    parser.add_argument("--max-cost", type=float, default=MAX_COST, help="estimated API price in USD, not a charge")
    args = parser.parse_args()
    if not args.run:
        print(f"Preview only. {args.model} at {args.effort} effort, up to ${args.max_cost:.2f} estimated per session.")
        for mode, (tools, python) in MODES.items():
            print(f"{mode}: built-in tools {tools or 'none'}{', Python over MCP' if python else ''}")
        print("Stages:", " -> ".join(TASKS["NAMES"]))
        return 0
    if not args.out:
        parser.error("--run requires --out")
    if not args.max_cost > 0:
        parser.error("--max-cost must be above 0")
    target = args.out.resolve() / args.run
    if target.exists():
        parser.error(f"trial already exists: {target}")
    if not shutil.which("claude"):
        parser.error("claude is missing from PATH")
    return 0 if run(args.run, target, args.model, args.effort, args.max_cost)["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
