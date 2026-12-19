"""Preview a ten-turn coding benchmark offline or run one harness with a ChatGPT sign-in."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

from freehand import session
from freehand.runtime.agent import Agent, LONG_CONTEXT_ABOVE, PRICING
from freehand.runtime.shellenv import filter_env

PILOT = runpy.run_path(str(Path(__file__).with_name("benchmark-python.py")))
MODEL = "gpt-6.3-astra"
EFFORT = "max"
MODES = ("freehand-bash", "freehand-python", "async-agent", "async-agent-min")
MAX_CALLS = 72
MAX_COST = 3.0
NAMES = ("paths", "segments", "clean", "onsets", "impact", "group", "pair", "nest", "files", "audit")
JSON_ONLY = " Reply with only the requested JSON value, no prose or Markdown."
RULES = ("Work locally in this working directory for the whole session. Keep requests.jsonl unchanged. "
         "Use local tools only, no network or delegation. ")
PAIR = (
    "Add --paired to report.py. Join Mon and Tue rows on id in either order, at most one per day per id. "
    "Skip incomplete pairs and any pair where either row has retry true or status >= 400. Count pairs and "
    "sum signed Tue minus Mon latency in total_ms. Group by the Tue row if --by is given. Preserve existing "
    "modes. Keep report.py self-contained and standard library only throughout. Verify your changes and reply briefly."
)
NEST = (
    "Allow repeated --by FIELD in every mode. Nest the JSON objects in flag order, with existing summaries "
    "at leaves. Missing and null map to '(unknown)' at every level. Preserve empty strings. "
    "Verify the interaction with --paired and normal mode. Reply briefly."
)
FILES = (
    "Add positional input paths to report.py. Treat them as one stream, so pairs may span files. Read .gz paths "
    "as gzip, other paths as plain text, and '-' as stdin. With no paths keep reading stdin. Accept UTF-8 JSON "
    "lines and skip blank lines. Keep all previous features. Test mixed files including gzip and reply briefly."
)
AUDIT = (
    "Now run the finished report.py on requests.jsonl with --paired --by path --by region --by tier. "
    "For each path in the data return the segment with the highest mean signed delta, breaking ties by the "
    "lexicographically smallest (region, tier). Return an object mapping path to [region, tier, count, total_ms] "
    "for that segment." + JSON_ONLY
)


def environment():
    return filter_env(os.environ, PILOT["ENV_POLICY"])


def prepare(work):
    questions = PILOT["logs"](work)
    questions = [(q + JSON_ONLY, answer) for q, answer in questions]
    questions[0] = (RULES + questions[0][0], questions[0][1])
    (work / "report.py").write_text(PILOT["STARTER"], encoding="utf-8")
    for args in (["init", "-q"], ["add", "report.py", "requests.jsonl"]):
        subprocess.run(["git", *args], cwd=work, env=environment(), check=True)
    return questions + [(q, None) for q in (PILOT["CHANGE"], PAIR, NEST, FILES, AUDIT)]


def audit_reference(path):
    # The generator writes adjacent Mon/Tue pairs. The smaller fixtures below test non-adjacent joins.
    groups = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as data:
        for monday, tuesday in zip(data, data):
            mon, tue = json.loads(monday), json.loads(tuesday)
            if any(r["retry"] or r["status"] >= 400 for r in (mon, tue)):
                continue
            groups[tue["path"]][tue["region"], tue["tier"]].append(tue["ms"] - mon["ms"])
    full, winners = {}, {}
    for route, segments in groups.items():
        full[route] = {}
        for (region, tier), values in segments.items():
            full[route].setdefault(region, {})[tier] = {"count": len(values), "total_ms": sum(values)}
        best = min(segments, key=lambda key: (-sum(segments[key]) / len(segments[key]), key))
        winners[route] = [*best, len(segments[best]), sum(segments[best])]
    return full, winners


def matches(text, expected):
    try:
        return json.loads(text) == expected
    except ValueError:
        return False


def lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def check_cli(work, args, data, expected):
    try:
        result = subprocess.run([sys.executable, "-I", "report.py", *args], cwd=work, env=environment(),
                                input=data, capture_output=True, encoding="utf-8", timeout=10)
        return result.returncode == 0 and matches(result.stdout, expected)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


def check_code(work, name):
    checks = {"original_and_grouped": PILOT["check_change"](work)}
    if name == "group":
        return checks

    # Cases for shuffled days, missing partners, errors on either day, negative deltas and Tue-only labels.
    rows = []
    for k, (before, after) in enumerate(((9, 3), (4, 8), (2, 6), (5, 4), (1, 9), (1, 7), (9, 2), (3, 5))):
        for day, ms in (("Mon", before), ("Tue", after)):
            rows.append(dict(id=k, day=day, ms=ms, retry=False, status=200, zone="mon", tier="m"))
    rows[1].update(zone="β", tier="")
    rows[3].update(zone="β", tier=None)
    rows[5].pop("zone")
    rows[7].update(zone=None, tier="m")
    rows[8]["retry"] = rows[11]["retry"] = True
    rows[12]["status"], rows[15]["status"] = 400, 503
    left, right = rows[1::2] + [dict(rows[0], id=20)], rows[::2][::-1] + [dict(rows[1], id=21)]
    data = lines(left + right)
    total = {"count": 4, "total_ms": 1}
    grouped = {"β": {"count": 2, "total_ms": -2}, "(unknown)": {"count": 2, "total_ms": 3}}
    checks["pairs"] = check_cli(work, ["--paired"], data, total)
    checks["paired_group"] = check_cli(work, ["--by", "zone", "--paired"], data, grouped)
    checks["no_pairs"] = check_cli(work, ["--paired"], lines(left[:3]), {"count": 0, "total_ms": 0})
    if name == "pair":
        return checks

    flags = ["--by", "zone", "--by", "tier"]
    nested = {"β": {"": {"count": 1, "total_ms": -6}, "(unknown)": {"count": 1, "total_ms": 4}},
              "(unknown)": {"m": {"count": 2, "total_ms": 3}}}
    checks["nested"] = check_cli(work, flags, lines(left[:2]),
                                 {"β": {"": {"count": 1, "total_ms": 3}, "(unknown)": {"count": 1, "total_ms": 8}}})
    checks["paired_nested"] = check_cli(work, ["--paired", *flags], data, nested)
    checks["empty"] = check_cli(work, flags, "", {})
    if name == "nest":
        return checks

    with tempfile.TemporaryDirectory() as tmp:
        plain, zipped = Path(tmp) / "left file.jsonl", Path(tmp) / "right.jsonl.gz"
        plain.write_text("\n" + lines(left[1:]), encoding="utf-8")
        zipped.write_bytes(gzip.compress(lines(right).encode()))
        checks["mixed"] = check_cli(work, ["--paired", *flags, str(plain), "-", str(zipped)],
                                    lines(left[:1]) + "  \n", nested)
        checks["gzip"] = check_cli(work, [str(zipped)], "", {"count": len(right), "total_ms": sum(
            r["ms"] for r in right)})
    return checks


class Meter:
    """Normalize token accounting. The Responses API includes cache reads in input, Async Agent subtracts them."""

    def __init__(self):
        self.stage = ""
        self.calls = []
        self.tools = Counter()
        self.helpers = Counter()
        self.errors = 0
        self.trims = 0

    def add(self, model, plain, cached, written, output):
        inputs = plain + cached + written
        if plain < 0 or inputs <= 0:
            raise ValueError("Missing or invalid request usage")
        rates = PRICING[MODEL]
        if inputs > LONG_CONTEXT_ABOVE:
            rates = rates["long"]
        cost = (plain * rates["input"] + cached * rates["cached_input"] +
                written * rates["cache_write"] + output * rates["output"])
        self.calls.append(dict(stage=self.stage, model=model, context=inputs, uncached=plain, cached=cached,
                               cache_write=written, output=output, estimated_usd=round(cost, 8)))
        print(f"{self.stage} #{len(self.calls)} {model} in={plain}+{cached} cached out={output}", flush=True)

    def cost(self):
        return round(sum(call["estimated_usd"] for call in self.calls), 8)

    def exhausted(self):
        return len(self.calls) >= MAX_CALLS or self.cost() >= MAX_COST

    def totals(self):
        totals = {key: sum(call[key] for call in self.calls) for key in ("uncached", "cached", "cache_write", "output")}
        return dict(**totals, estimated_usd=self.cost(), model_calls=len(self.calls),
                    tools=dict(self.tools), tool_calls=self.tools.total(), tool_errors=self.errors,
                    js_helper_mentions=dict(self.helpers), transcript_edits=self.trims)


class MeasuredAgent(Agent):
    def __init__(self, root, meter):
        super().__init__(root)
        self.meter = meter

    def journal(self, kind, **fields):
        super().journal(kind, **fields)
        if kind == "model_call":
            cached, written = fields["cached_tokens"], fields["cache_write_tokens"]
            self.meter.add(fields["model"], fields["input_tokens"] - cached - written, cached, written,
                           fields["output_tokens"])
        elif kind == "tool_call":
            self.meter.tools[fields["tool"]] += 1
        elif kind == "transcript_edit":
            self.meter.trims += 1
        elif kind == "tool_error" or (kind == "tool_result" and fields.get("exit_code")):
            self.meter.errors += 1


def freehand_config(mode):
    cfg = PILOT["settings"]("stateful" if mode == "freehand-python" else "off")
    return dict(cfg, model=MODEL, reasoning_effort=EFFORT, max_turns=MAX_CALLS, max_cost_usd=MAX_COST)


@contextmanager
def freehand(work, meter, cfg):
    harness = work.parent / "harness"
    harness.mkdir()
    shutil.copyfile(session.PROMPT, harness / "prompt.md")
    (harness / "config.json").write_text(json.dumps(dict(cfg, workdir=str(work))), encoding="utf-8")
    agent = MeasuredAgent(harness, meter)
    agent.log_to_stderr = False
    agent.start()

    def submit(question):
        agent.cfg["max_turns"] = MAX_CALLS - len(meter.calls)
        return agent.submit(question)

    try:
        yield submit
    finally:
        agent.close_python()


def rpc_send(proc, command, **fields):
    print(json.dumps(dict(type=command, **fields)), file=proc.stdin, flush=True)


def rpc_turn(proc, meter, question):
    rpc_send(proc, "prompt", message=question)
    reply, status = "", "incomplete"
    for line in proc.stdout:
        event = json.loads(line)
        kind = event["type"]
        if kind == "response" and not event["success"]:
            return "rejected", ""
        if kind == "agent_end":
            return status, reply
        if kind == "tool_execution_end":
            meter.tools[event["toolName"]] += 1
            meter.errors += bool(event.get("isError"))
        if kind != "message_end" or event["message"]["role"] != "assistant":
            continue
        message = event["message"]
        usage = message["usage"]
        if usage.get("input") or usage.get("cacheRead") or usage.get("output"):
            meter.add(message.get("responseModel") or message["model"], usage["input"], usage["cacheRead"],
                      usage.get("cacheWrite", 0), usage["output"])
        elif message["stopReason"] != "error":
            return "missing_usage", ""
        for block in message["content"]:
            if block["type"] == "toolCall":
                # Syntactic hints only. JS can batch calls, loop, alias a helper, or mention one in a string.
                code = block["arguments"].get("code", "")
                meter.helpers.update(re.findall(r"\b(edit(?:\.batch)?|bash|sh|Bun\.file|Bun\.write)\s*\(", code))
        if message["stopReason"] == "stop":
            reply = "".join(c["text"] for c in message["content"] if c["type"] == "text")
            status = "replied"
        elif meter.exhausted():
            return "budget", ""
        else:
            status = message["stopReason"]
    return "disconnected", ""


@contextmanager
def async_agent(work, meter, mode):
    args = [mode, "--mode", "rpc", "--no-session", "--provider", "openai-codex", "--model", MODEL,
            "--thinking", EFFORT, "--cwd", str(work)]
    env = dict(environment(), DO_NOT_TRACK="1", PI_SKIP_VERSION_CHECK="1")
    with subprocess.Popen(args, cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
                          stderr=subprocess.DEVNULL) as proc:
        try:
            # Confirm the provider, model and clamped effort before sending a billable prompt.
            rpc_send(proc, "get_state")
            state = json.loads(proc.stdout.readline())["data"]
            model = state["model"]
            if (model["provider"], model["id"], state["thinkingLevel"]) != ("openai-codex", MODEL, EFFORT):
                raise RuntimeError("Unexpected RPC model or effort")
            yield lambda question: rpc_turn(proc, meter, question)
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def run(mode, out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    meter = Meter()
    stages = []
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PILOT["ROOT"], text=True).strip()
    with tempfile.TemporaryDirectory(prefix="harness-") as directory:
        work = Path(directory) / "work"
        work.mkdir()
        questions = prepare(work)
        dataset = work / "requests.jsonl"
        digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
        full, winners = audit_reference(dataset)
        if mode.startswith("freehand"):
            client = freehand(work, meter, freehand_config(mode))
        else:
            client = async_agent(work, meter, mode)
        start = time.monotonic()
        with client as submit:
            setup_s = round(time.monotonic() - start, 3)
            for name, (question, expected) in zip(NAMES, questions, strict=True):
                if meter.exhausted():
                    break
                meter.stage = name
                previous = meter.totals()
                start = time.monotonic()
                status, reply = submit(question)
                elapsed = time.monotonic() - start
                checks = {}
                if status == "replied":
                    if expected is not None:
                        checks["answer"] = matches(reply, expected)
                    else:
                        checks = check_code(work, name)
                    if name == "audit":
                        flags = ["--paired", "--by", "path", "--by", "region", "--by", "tier"]
                        intact = dataset.is_file() and hashlib.sha256(dataset.read_bytes()).hexdigest() == digest
                        checks["full_dataset"] = intact and check_cli(work, flags, dataset.read_text(), full)
                        checks["answer"] = matches(reply, winners)
                totals = meter.totals()
                delta = {key: round(value - previous[key], 8) for key, value in totals.items()
                         if not isinstance(value, dict)}
                passed = bool(checks) and all(checks.values())
                stages.append(dict(stage=name, status=status, passed=passed, checks=checks, elapsed_s=round(elapsed, 3),
                                   **delta))
                print(f"{mode} {name}: {status}, passed={passed}, {elapsed:.1f}s, cumulative ${meter.cost():.4f}",
                      flush=True)
                result = dict(harness=mode, model=MODEL, effort=EFFORT, freehand_revision=revision, data_sha256=digest,
                              passed=len(stages) == len(NAMES) and all(s["passed"] for s in stages),
                              elapsed_s=round(sum(s["elapsed_s"] for s in stages), 3), setup_s=setup_s,
                              **totals, stages=stages, per_call=meter.calls)
                # Keep a checkpoint of counts and verdicts without messages, command text or raw provider events.
                staging = out / "metrics.tmp"
                staging.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                staging.replace(out / "metrics.json")
                if status != "replied":
                    break
        program = work / "report.py"
        if program.is_file() and not program.is_symlink():
            shutil.copyfile(program, out / "report.py")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=MODES, help="spend plan quota on one trial (default is offline)")
    parser.add_argument("--out", type=Path, help="results root, with a new subdirectory for each harness")
    args = parser.parse_args()
    if not args.run:
        print(f"Preview only. {MODEL} at {EFFORT} effort. Stop between calls at {MAX_CALLS} requests or "
              f"${MAX_COST:.2f} estimated per session.")
        print("Harnesses:", ", ".join(MODES))
        print("Stages:", " -> ".join(NAMES))
        return 0
    if not args.out:
        parser.error("--run requires --out")
    target = args.out.resolve() / args.run
    if target.exists():
        parser.error(f"trial already exists: {target}")
    if args.run.startswith("freehand"):
        problem = session.credentials_problem(freehand_config(args.run))
        if problem:
            parser.error(problem)
    elif not shutil.which(args.run):
        parser.error(f"{args.run} is missing from PATH")
    result = run(args.run, target)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
