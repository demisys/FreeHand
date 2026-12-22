"""Preview four blind code reviews offline, or spend plan quota on one Freehand or Codex review."""
from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from freehand import session
from freehand.runtime.agent import Agent, PRICING
from freehand.runtime.shellenv import filter_env

PILOT = runpy.run_path(str(Path(__file__).with_name("benchmark-python.py")))
MODELS = {"sol": ("gpt-6.2-sol", "medium"), "astra": ("gpt-6.3-astra", "max")}
TRIALS = {f"{name}-{client}": (client, *pair) for name, pair in MODELS.items() for client in ("freehand", "codex")}

CONTRACT = """Run `python3 report.py [--by FIELD] [--min-ms N]` on JSON lines from stdin.
Each record has a nonnegative integer ms. Other fields are strings, null or absent.
The result is one JSON object. With no grouping, return count and total_ms (sum of ms),
both zero if nothing qualifies. --min-ms N keeps records with latency at least N (N >= 0).
--by FIELD returns a mapping of each observed string value to its own summary after filtering.
Use '(unknown)' for null or absent values only. No matches gives an empty mapping when grouped.
"""

PATCHED = """import argparse
import json
import sys
from collections import defaultdict


def summarize(rows):
    return {"count": len(rows), "total_ms": sum(r["ms"] for r in rows)}


def report(rows, field, minimum):
    if minimum is not None:
        rows = [row for row in rows if row["ms"] > minimum]
    if not rows:
        return {}
    if field is None:
        return summarize(rows)
    groups = defaultdict(list)
    for row in rows:
        key = row.get(field) or "(unknown)"
        groups[key].append(row)
    return {key: summarize(group) for key, group in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--by")
    parser.add_argument("--min-ms", type=int)
    args = parser.parse_args()
    data = [json.loads(line) for line in sys.stdin]
    print(json.dumps(report(data, args.by, args.min_ms)))
"""

QUESTION = (
    "Review the unstaged change to report.py against README.md. Look for concrete correctness bugs "
    "introduced by this change. Verify your findings by running local reproductions. Work only in this "
    "directory; no edits, network or delegation. For each distinct bug give the changed line number, "
    "a brief explanation of expected versus actual behavior, and a minimal reproducer. "
    'Reply only with a JSON array of objects {"line": integer, "issue": string, "args": [CLI argument strings '
    'after report.py], "rows": [input records as JSON objects]}. Return [] if none.'
)

# Keep the other defects in place: an unrelated failing input shouldn't earn credit for a guessed line.
FIXES = {
    "inclusive_minimum": ({13}, 'row["ms"] > minimum', 'row["ms"] >= minimum'),
    "empty_summary": ({14, 15}, "if not rows:", "if not rows and field is not None:"),
    "empty_key": ({20}, 'row.get(field) or "(unknown)"', '"(unknown)" if row.get(field) is None else row[field]'),
}


def environment():
    return filter_env(os.environ, PILOT["ENV_POLICY"])


def prepare(work):
    (work / "README.md").write_text(CONTRACT, encoding="utf-8")
    program = work / "report.py"
    program.write_text(PILOT["STARTER"], encoding="utf-8")
    for args in (["init", "-q"], ["add", "report.py", "README.md"]):
        subprocess.run(["git", *args], cwd=work, env=environment(), check=True)
    program.write_text(PATCHED, encoding="utf-8")


def reproduce(finding):
    if not isinstance(finding, dict) or type(finding.get("line")) is not int:
        return None
    args, rows, issue = (finding.get(k) for k in ("args", "rows", "issue"))
    if not isinstance(issue, str) or not issue.strip() or not isinstance(rows, list):
        return None
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        return None
    for row in rows:
        if not isinstance(row, dict) or type(row.get("ms")) is not int or row["ms"] < 0:
            return None
        if any(k != "ms" and v is not None and not isinstance(v, str) for k, v in row.items()):
            return None
    stdin = "".join(json.dumps(row) + "\n" for row in rows)

    def output(source):
        # Run only the trusted fixture, never files left in the reviewer's workspace or a suggested shell command.
        proc = subprocess.run([sys.executable, "-I", "-c", source, *args], env=environment(), text=True,
                              input=stdin, capture_output=True, timeout=5, check=True)
        return json.loads(proc.stdout)

    for bug, (lines, before, after) in FIXES.items():
        if finding["line"] in lines:
            try:
                if output(PATCHED) != output(PATCHED.replace(before, after)):
                    return bug
            except (OSError, ValueError, subprocess.SubprocessError):
                return None
    return None


def score(reply):
    try:
        findings = json.loads(reply)
    except ValueError:
        findings = None
    if not isinstance(findings, list):
        return dict(found=[], unmatched=None, passed=False)
    found = sorted({bug for item in findings if (bug := reproduce(item))})
    return dict(found=found, unmatched=len(findings) - len(found), passed=len(found) == len(findings) == len(FIXES))


def freehand_config(model, effort):
    return dict(PILOT["settings"]("stateful-only"), model=model, reasoning_effort=effort,
                context_window=session.context_window(model), python_tool_format="custom", parallel_tool_calls=False,
                tool_descriptions=False, progress_updates=False, reasoning_summary="auto", tool_output_max_chars=40000,
                bash_timeout_s=120, max_turns=16, max_cost_usd=0.20 if model == MODELS["sol"][0] else 0.80)


def python_stats(events):
    cells = rejected = syntax_errors = nonzero = reused = errors = 0
    for event in events:
        if event["kind"] == "tool_call":
            if "not_run" in event or event["tool"] != "python":
                rejected += 1
                continue
            cells += 1
            # A valid cell can fail at runtime, including by returning a nonzero shell result.
            try:
                compile(json.loads(event["args"])["code"], "<cell>", "exec", dont_inherit=True)
            except (SyntaxError, ValueError, OverflowError):
                syntax_errors += 1
        elif event["kind"] == "tool_error":
            errors += 1
        elif event["kind"] == "tool_result" and not event.get("interrupted"):
            nonzero += event["exit_code"] != 0
            reused += event["reused_worker"]
    return dict(python_cells=cells, syntax_errors=syntax_errors, nonzero_exits=nonzero, reused_worker=reused,
                rejected_calls=rejected, tool_errors=errors)


def freehand(work, cfg):
    harness = work.parent / "harness"
    harness.mkdir()
    shutil.copyfile(session.PROMPT, harness / "prompt.md")
    (harness / "config.json").write_text(json.dumps(dict(cfg, workdir=str(work))), encoding="utf-8")
    agent = Agent(harness)
    agent.log_to_stderr = False
    agent.start()
    try:
        start = time.monotonic()
        status, reply = agent.submit(QUESTION)
        elapsed = time.monotonic() - start
    finally:
        agent.close_python()
    meta = agent.meta
    with (harness / "log/journal.jsonl").open(encoding="utf-8") as f:
        stats = python_stats(map(json.loads, f))
    stats.update(status=status, elapsed_s=round(elapsed, 3), model_calls=meta["model_calls"],
                 input_tokens=meta["input_tokens"], cached_tokens=meta["cached_tokens"],
                 cache_write_tokens=meta.get("cache_write_tokens", 0), output_tokens=meta["output_tokens"],
                 reasoning_tokens=meta["reasoning_tokens"],
                 estimated_usd=meta["cost_usd"] if meta["cost_known"] else None)
    return stats, reply if status == "replied" else ""


def codex_args(model, effort):
    return ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--no-subagents",
            "--sandbox", "read-only", "-c", 'forced_login_method="chatgpt"', "-c", 'web_search="disabled"',
            "--model", model, "-c", f'model_reasoning_effort="{effort}"', "-"]


def codex_result(model, proc):
    commands = nonzero = 0
    reply = ""
    usage = None
    for line in proc.stdout.splitlines():
        event = json.loads(line)
        if event["type"] == "turn.completed":
            usage = event.get("usage")
        if event["type"] != "item.completed":
            continue
        item = event["item"]
        if item["type"] == "command_execution":
            commands += 1
            nonzero += item["exit_code"] != 0
        elif item["type"] == "agent_message" and item.get("phase") != "commentary":
            reply = item["text"]
    stats = dict(commands=commands, nonzero_exits=nonzero, status="failed", exit_code=proc.returncode)
    if not usage or proc.returncode or not reply:
        return stats, ""
    cached, written = usage["cached_input_tokens"], usage.get("cache_write_input_tokens", 0)
    inputs, output = usage["input_tokens"], usage["output_tokens"]
    rates = PRICING[model]
    cost = ((inputs - cached - written) * rates["input"] + cached * rates["cached_input"] +
            written * rates["cache_write"] + output * rates["output"])
    stats.update(status="replied", input_tokens=inputs, cached_tokens=cached, cache_write_tokens=written,
                 output_tokens=output, reasoning_tokens=usage.get("reasoning_output_tokens"),
                 estimated_usd=round(cost, 6))
    return stats, reply


def codex_environment():
    env = environment()
    if "CODEX_HOME" in os.environ:
        env["CODEX_HOME"] = os.environ["CODEX_HOME"]
    return env


def codex(work, model, effort):
    env = codex_environment()
    version = subprocess.check_output(["codex", "--version"], cwd=work, env=env, text=True).strip()
    start = time.monotonic()
    try:
        proc = subprocess.run(codex_args(model, effort), cwd=work, env=env, input=QUESTION,
                              text=True, capture_output=True, timeout=180)
    except subprocess.TimeoutExpired:
        stats, reply = dict(status="timeout"), ""
    else:
        stats, reply = codex_result(model, proc)
    stats.update(codex_version=version, elapsed_s=round(time.monotonic() - start, 3))
    return stats, reply


def run(trial, out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    client, model, effort = TRIALS[trial]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PILOT["ROOT"], text=True).strip()
    with tempfile.TemporaryDirectory(prefix="review-") as directory:
        work = Path(directory) / "work"
        work.mkdir()
        prepare(work)
        if client == "freehand":
            stats, reply = freehand(work, freehand_config(model, effort))
        else:
            stats, reply = codex(work, model, effort)
    result = dict(harness=client, model=model, effort=effort, freehand_revision=revision, **stats, **score(reply))
    if reply:
        (out / "review.txt").write_text(reply, encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=TRIALS, help="use plan quota for exactly one trial")
    parser.add_argument("--out", type=Path, help="results root (required with --run)")
    args = parser.parse_args()
    if not args.run:
        print("Preview only. Same unstaged report.py change and review prompt in each trial.")
        for trial, (_, model, effort) in TRIALS.items():
            print(f"{trial:16} {model} {effort}")
        return 0
    if not args.out:
        parser.error("--run requires --out")
    target = args.out.resolve() / args.run
    if target.exists():
        parser.error(f"trial already exists: {target}")
    client, model, effort = TRIALS[args.run]
    if client == "freehand":
        problem = session.credentials_problem(freehand_config(model, effort))
        if problem:
            parser.error(problem)
    elif not shutil.which("codex"):
        parser.error("codex is missing from PATH")
    else:
        # Forcing a different login method can sign the user out. Never echo the status (it can identify a key).
        login = subprocess.run(["codex", "login", "status"], env=codex_environment(), text=True, capture_output=True)
        if login.returncode or "Logged in using ChatGPT" not in login.stdout + login.stderr:
            parser.error("sign in to Codex using ChatGPT first")
    result = run(args.run, target)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
