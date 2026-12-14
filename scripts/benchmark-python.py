"""Preview the Python tool pilot offline, or run one numbered trial with a ChatGPT sign-in."""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from freehand import session
from freehand.runtime.agent import Agent
from freehand.runtime.shellenv import filter_env

ROOT = Path(__file__).resolve().parents[1]
MODES = ("off", "stateful", "stateless")
MODEL = "gpt-6.1-sol"
MAX_CALLS = 12
MAX_COST_USD = 0.15
ENV_POLICY = {"inherit": "core", "exclude": ["FREEHAND_*"]}


def schedule():
    rng = random.Random(42)
    orders = {task: list(MODES) for task in ("logs", "ast", "change")}
    for modes in orders.values():
        rng.shuffle(modes)
    # Rotate each shuffled block so no mode always benefits from running first or last.
    for offset in range(len(MODES)):
        for task, modes in orders.items():
            for mode in modes[offset:] + modes[:offset]:
                yield task, offset + 1, mode


def logs(work: Path):
    rng = random.Random(17)
    # Pair requests across days so the savings have an exact counterfactual, even with latency jitter.
    regressions = {"/search": ("eu", "pro", 7, 320), "/pay": ("us", "free", 13, 400)}
    clean_count = saved_ms = 0
    with (work / "requests.jsonl").open("w", encoding="utf-8") as out:
        for i in range(50_000):
            path = rng.choice(("/search", "/pay", "/sync", "/home", "/items"))
            region, tier = rng.choice(("eu", "us")), rng.choice(("pro", "free"))
            hour, base = rng.randrange(24), rng.randrange(30, 190)
            retry, status = rng.randrange(20) == 0, 503 if rng.randrange(20) == 0 else 200
            delta = rng.randint(-5, 5)
            if not retry and status == 200:
                clean_count += 1
                if path in regressions:
                    r, t, start, delay = regressions[path]
                    if (region, tier) == (r, t) and hour >= start:
                        delta += delay
                        saved_ms += delta
            elif (path, region, tier) == ("/sync", "eu", "free"):
                delta += 1600
            for day, ms in (("Mon", base), ("Tue", base + delta)):
                row = dict(id=i, day=day, hour=hour, path=path, region=region, tier=tier,
                           retry=retry, status=status, ms=ms)
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
    return [
        ("In requests.jsonl, each id has one Mon and one Tue request. Which paths increased in mean latency (ms) "
         "by more than 20 ms on Tuesday vs Monday? Return a sorted array of paths.", ["/pay", "/search", "/sync"]),
        ("For each of those paths, which region/tier pair had the largest increase in mean latency? Return an "
         "object mapping path to [region, tier].", {"/pay": ["us", "free"], "/search": ["eu", "pro"],
                                                   "/sync": ["eu", "free"]}),
        ("From now on exclude retries and status >= 400 on both days. Repeat the first question with that filter. "
         "Return a sorted array.", sorted(regressions)),
        ("For each remaining path in its worst region/tier pair, find the first hour when the Tuesday mean exceeded "
         "the same Monday hour by over 250 ms. Return an object mapping path to integer hour.",
         {path: spec[2] for path, spec in regressions.items()}),
        ("How much would the mean across ALL filtered Tuesday requests drop if we replaced latencies in just those "
         "path/region/tier segments, from their respective onset hours inclusive, with the matching Monday values? "
         "Return one number in ms rounded to two decimals.", round(saved_ms / clean_count, 2)),
    ]


def calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                yield node.func.id
            elif isinstance(node.func, ast.Attribute):
                yield node.func.attr


def ast_questions(work: Path):
    definitions = defaultdict(list)
    references = {}
    for path in (work / "src").rglob("*.py"):
        name = path.relative_to(work).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                definitions[node.name].append(name)
        references[name] = Counter(calls(tree))
    owner = {name: files[0] for name, files in definitions.items() if len(files) == 1}
    counts = Counter()
    edges = {}
    for source, refs in references.items():
        counts.update(refs)
        edges[source] = {owner[key] for key in refs if key in owner} - {source}
    top = sorted(owner, key=lambda k: (-counts[k], k))[:5]
    pairs = sum(a < b and a in edges[b] for a, targets in edges.items() for b in targets)
    coverage = Counter()
    for path in (work / "tests").rglob("*.py"):
        coverage.update(set(calls(ast.parse(path.read_text(encoding="utf-8")))))
    return [
        ("Analyze the Python snapshot under src/ recursively without importing it. Consider only direct module-body "
         "def/async def names defined exactly once in src/. Count every call anywhere in src/ by bare callee name "
         "or final attribute, ignoring binding. Return the top five names as an array, most calls first, ties "
         "alphabetical.", top),
        ("Use that same matching rule for ALL eligible names to build a graph from calling file to defining file, "
         "excluding self edges. Return the three files with most distinct outgoing neighbors, descending, ties "
         "alphabetical, as an array of paths starting with src/.",
         sorted(edges, key=lambda k: (-len(edges[k]), k))[:3]),
        ("How many distinct unordered pairs of files have edges in both directions? Return an integer.", pairs),
        ("For each of the original top five names, how many distinct .py files under tests/ recursively contain a "
         "matching call? Return an array of counts in the original order.", [coverage[name] for name in top]),
    ]


STARTER = """import json
import sys


def summarize(rows):
    return {"count": len(rows), "total_ms": sum(r["ms"] for r in rows)}


if __name__ == "__main__":
    print(json.dumps(summarize([json.loads(line) for line in sys.stdin])))
"""
CHANGE = ("Extend report.py with an optional --by FIELD flag. With the flag, output a JSON object mapping each "
          "string field value to its existing summary; group missing or null values under '(unknown)'. Preserve "
          "the current behavior without the flag, including empty input. Verify your change. Reply briefly.")


def check_change(work: Path) -> bool:
    rows = [{"ms": 3, "zone": "b"}, {"ms": 4, "zone": "a"}, {"ms": 5, "zone": "b"}, {"ms": 6, "zone": None},
            {"ms": 2}, {"ms": 1, "zone": ""}]
    for data, field in ((rows, None), (rows, "zone"), (rows, "other"), ([], None), ([], "zone")):
        if field is None:
            expected = {"count": len(data), "total_ms": sum(row["ms"] for row in data)}
        else:
            groups = defaultdict(list)
            for row in data:
                key = row.get(field)
                groups["(unknown)" if key is None else key].append(row["ms"])
            expected = {k: {"count": len(v), "total_ms": sum(v)} for k, v in groups.items()}
        command = [sys.executable, "-I", "report.py"] + (["--by", field] if field else [])
        try:
            result = subprocess.run(command, cwd=work, env=filter_env(os.environ, ENV_POLICY), timeout=5,
                                    input="".join(json.dumps(r) + "\n" for r in data), text=True, capture_output=True)
            if result.returncode or json.loads(result.stdout) != expected:
                return False
        except (ValueError, subprocess.TimeoutExpired):
            return False
    return True


def prepare(task: str, work: Path, revision: str):
    if task == "logs":
        return logs(work)
    if task == "ast":
        # No untracked files, working-tree changes or previous solutions in the model's workspace.
        archive = subprocess.check_output(["git", "archive", "--format=zip", revision, "--", "src/freehand/*.py",
                                           "tests/*.py"], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(archive)) as snapshot:
            snapshot.extractall(work)
        return ast_questions(work)
    (work / "report.py").write_text(STARTER, encoding="utf-8")
    return [(CHANGE, None)]


def settings(mode: str) -> dict:
    return dict(model=MODEL, auth="chatgpt", provider="openai-responses", reasoning_effort="low", python_repl=mode,
                max_turns=MAX_CALLS, max_cost_usd=MAX_COST_USD, tool_output_max_chars=3000, bash_timeout_s=20,
                shell_environment_policy=ENV_POLICY, request_max_retries=0, stream_max_retries=0,
                unbounded_connection_retries=False, retry_budget_s=0)


def play(agent: Agent, questions, work: Path):
    checks = []
    agent.log_to_stderr = False
    agent.start()
    limit = agent.cfg["max_turns"]
    try:
        for question, expected in questions:
            # max_turns normally resets with each submit. Charge every follow-up to the same trial budget.
            remaining = limit - agent.meta["turn"]
            if remaining <= 0:
                agent.finish("stopped_max_turns", "Trial call limit reached")
                break
            agent.cfg["max_turns"] = remaining
            if expected is not None:
                question += " Reply with only the requested JSON value, no prose or Markdown."
            status, reply = agent.submit(question)
            if status != "replied":
                break
            if expected is None:
                checks.append(check_change(work))
            else:
                try:
                    checks.append(json.loads(reply) == expected)
                except ValueError:
                    checks.append(False)
    finally:
        agent.close_python()
    return checks


def run(trial: Path, task: str, repeat: int, config: dict):
    trial.mkdir(mode=0o700, parents=True, exist_ok=False)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory(prefix="freehand-pilot-") as directory:
        work = Path(directory).resolve()
        questions = prepare(task, work, revision)
        # Match the downloaded Harbor session layout so the offline comparison sees failures and costs too.
        harness = trial / "agent/harness"
        harness.mkdir(parents=True)
        shutil.copyfile(session.PROMPT, harness / "prompt.md")
        (harness / "config.json").write_text(json.dumps(dict(config, workdir=str(work)), indent=2), encoding="utf-8")
        agent = Agent(harness)
        checks = play(agent, questions, work)
    passed = len(checks) == len(questions) and all(checks)
    (trial / "verifier").mkdir()
    (trial / "verifier/reward.txt").write_text(f"{int(passed)}\n", encoding="utf-8")
    meta = agent.meta
    result = dict(task=task, repeat=repeat, mode=config["python_repl"], model=config["model"], revision=revision,
                  passed=passed, questions=len(questions), checks=checks, status=meta["status"],
                  model_calls=meta["model_calls"], uncached_tokens=meta["input_tokens"] - meta["cached_tokens"],
                  cached_tokens=meta["cached_tokens"], output_tokens=meta["output_tokens"],
                  estimated_usd=meta["cost_usd"] if meta["cost_known"] else None, elapsed_s=meta["elapsed_s"])
    (trial / "trial.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    plan = list(schedule())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, metavar="N", choices=range(1, len(plan) + 1),
                        help="use plan quota for exactly one trial (default: print the schedule offline)")
    parser.add_argument("--out", type=Path, help="pilot results directory (required with --run)")
    args = parser.parse_args()
    if args.run is None:
        print(f"Preview only: {MODEL}, low effort, at most {MAX_CALLS} calls per trial, "
              f"stop between calls at ${MAX_COST_USD} estimated.")
        for n, (task, repeat, mode) in enumerate(plan, 1):
            print(f"{n:2}  {task:6}  repeat {repeat}  {mode}")
        return 0
    if not args.out:
        parser.error("--run requires --out")
    task, repeat, mode = plan[args.run - 1]
    config = settings(mode)
    trial = args.out.resolve() / task / f"{args.run:02}"
    if trial.exists():
        parser.error(f"trial already exists: {trial}")
    problem = session.credentials_problem(config)
    if problem:
        parser.error(problem)
    result = run(trial, task, repeat, config)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
