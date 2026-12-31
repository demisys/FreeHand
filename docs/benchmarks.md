# Running benchmarks

For a local comparison using a ChatGPT sign-in, see [the Python tool pilot](#local-python-tool-pilot),
[the ten-turn harness benchmark](#ten-turn-harness-benchmark) or [the reviewer pilot](#reviewer-pilot).

Use the [headless runtime](../src/freehand/runtime/) inside each task environment. If your benchmark uses Harbor,
[the adapter](#using-harbor) sets up the session and collects the results for you. Otherwise, your runner can start
Freehand directly. Either way, the evaluation framework supplies the task, enforces resource and time limits, and
scores the result. Freehand runs the agent loop.

For everyday scripts, [`freehand -p`](usage.md) runs without an interactive interface but still reads local settings.
It can also include project instructions and skills. For controlled evaluations, start a fresh session per trial in an
isolated environment without your personal configuration. See [Security](security.md) before running untrusted tasks.

## Using other evaluation frameworks

The default Responses API path needs Bash and Python 3.9+ with only the standard library. You do not need Harbor or
the Freehand CLI. Use the same Freehand revision for the runtime and prompt:

| Session path | Contents |
| --- | --- |
| `src/` | The contents of [`src/freehand/runtime/`](../src/freehand/runtime/), including `run.sh` |
| `prompt.md` | The [base system prompt](../src/freehand/prompt.md) |
| `task.md` | The first user message, supplied by your runner |
| `config.json` | The model, endpoint, working directory and other runtime settings for this trial |

### Run a sample task

Run this from the Freehand repository root **inside an isolated task environment**. Set `API_BASE` to the URL of a
Responses-compatible proxy reachable from that environment, including `/v1`. The example assumes the proxy handles
authentication. Keep credentials out of the session files and logs.

```bash
session=$(mktemp -d)
export FREEHAND_SESSION="$session" FREEHAND_HOME="$session/home"
cp -R src/freehand/runtime "$session/src"
cp src/freehand/prompt.md "$session/prompt.md"
mkdir "$session/work"
printf '%s\n' 'Create hello.txt containing hello in the working directory.' > "$session/task.md"

python3 - "${API_BASE:?Set API_BASE to the proxy URL including /v1}" <<'PY'
import json, os, sys
from pathlib import Path

session = Path(os.environ["FREEHAND_SESSION"])
config = {
    "workdir": str(session / "work"),
    "model": "gpt-6-astra",
    "reasoning_effort": "high",
    "api_base": sys.argv[1],
    "auth": "api_key",
    "stream": False,
    "prompt_cache_key": False,
}
(session / "config.json").write_text(json.dumps(config))
PY

bash "$session/src/run.sh" && cat "$session/log/result.md"
```

### Configure and collect each trial

For a real task, point `workdir` at the prepared workspace and replace `task.md` with the task instructions.
`FREEHAND_SESSION` selects the session directory, not the workspace. Reusing the directory resumes the previous
session instead of starting a new task. Record the Freehand revision, model, reasoning effort and runtime settings
alongside each result. To compare runners, match the task text (including any environment notes) and settings.

- Check `$session/work/hello.txt` in the sample or run your evaluator against the task workspace. A successful process
  exit does not mean the task passed.
- Read `log/result.md` for the final reply and `.state/meta.json` for `status`, `input_tokens`, `cached_tokens`,
  `output_tokens` and `cost_usd`. Treat the cost as unknown if `cost_known` is false.
- Collect `transcript.json` and `log/` if you need to inspect a run. Keep these private: they can contain task data
  and command output.

## Using Harbor

The built-in adapter is `freehand.integrations.harbor:FreehandAgent`. It copies the runtime and prompt into the task
container, writes `task.md` and `config.json`, and starts the same `src/run.sh` as above. It reports token counts
and cost to Harbor and downloads the session to the `harness/` subdirectory of the trial's agent logs.

Harbor is not a dependency of Freehand. Install it alongside Freehand on the host running the benchmark (Python 3.12+).
Set `TASK_DIR` to the Harbor task directory and `API_BASE` to the proxy URL as above. If the proxy handles
authentication, leave `OPENAI_API_KEY` unset inside the task container.

```bash
pip install git+https://github.com/microsoft/FreeHand harbor
harbor run -p "$TASK_DIR" -a freehand.integrations.harbor:FreehandAgent -m gpt-6-astra \
  --ak reasoning_effort=high --ak api_base="$API_BASE"
```

The adapter fixes a few settings so that runs are comparable with each other:

- one JSON response per request (no streaming) and no `prompt_cache_key`;
- the API key from the environment (`auth=api_key`), never a ChatGPT sign-in.

A benchmark session has no context window recorded, so the status line shows the context size without `/ <window>`.

## Cost estimates

Harbor reports the same cost estimate the runtime uses for the model's status line. Freehand applies the selected
model's rates to the token counts reported by the API, including cache reads, cache writes and long-context pricing
where applicable. It uses its built-in prices first, then `models.json` if available inside the task container.
The adapter does not copy your local price catalog into the container.

If no prices are available, Freehand uses the cost reported by the API when provided. Otherwise the session cost is
unknown (`null` in Harbor), not zero.

To reproduce the previous flat rates ($10 / $1 / $50 per million input / cached input / output tokens), add this
option to `harbor run`. Prices are in USD **per token** and override the model's rates for the entire run.
Omitting `cache_write` prices cache writes as ordinary input.

```bash
--ak 'pricing_per_token={"input":0.00001,"cached_input":0.000001,"output":0.00005}'
```

## Python tool

Compare three settings of [`python_repl`](config.md#experimental-python-tool) without changing the task prompt:

| Mode | Comparison |
|---|---|
| `off` | Baseline: Bash alone (including Python invoked through Bash) |
| `stateful` | Experimental: Bash and a persistent interpreter |
| `stateless` | Control: Bash and the same Python tool with a fresh interpreter per call |

To try only the Python tool in Harbor, set `mode=stateful-only` or `mode=stateless-only`. Both include shell and
file helpers as Python globals. The offline comparison groups these separately; calls to `bash()` inside Python
are Python code, not native Bash calls. The local pilot below still schedules the original three modes.

Start with one small data investigation, one ordinary code change and one task that edits a previously imported
module. Run each in a fresh workspace for every mode. For example, with this checkout installed alongside Harbor,
run the following once per combination, varying `task` and `mode`:

```bash
task=tasks/my-task
mode=stateful
harbor run -p "$task" -a freehand.integrations.harbor:FreehandAgent -m gpt-6-astra \
  --ak reasoning_effort=high --ak python_repl="$mode"
```

For a [raw Python](config.md#raw-python-on-responses) comparison, use the same Python-only mode for both runs
and add `--ak python_tool_format=custom` to one and `--ak python_tool_format=function` to the other. Pass
`--ak parallel_tool_calls=false --ak tool_descriptions=false` to both. `scripts/compare-python.py` reports
raw calls separately under `stateful-only-custom` or `stateless-only-custom` and groups runs that changed
formats under `mixed`.

These are **billable API runs**, not ChatGPT subscription requests. Keep the model version, effort, budgets,
container image and task inputs fixed. Randomize the order within each task and repetition. Don't tell the model
which tool to use. If the pilot looks useful, try five tasks each for logs, CSV/statistics, AST investigation,
ordinary changes, debugging and stale-state cases. Three repetitions across all three modes give 270 runs.

### Local Python tool pilot

From a checkout with `uv` and a Freehand ChatGPT sign-in, preview the schedule, then explicitly choose **one**
trial. The preview and comparison are offline. `--run` uses **ChatGPT plan quota**, never an API key. These are
local Freehand sessions, not Harbor containers: commands and the coding verifier run as you, **not in a sandbox**.
Use a trusted checkout. Keep the results directory private; it includes the session transcripts and tool output.

```bash
out="$HOME/.freehand/benchmarks/python-pilot"
uv run python scripts/benchmark-python.py                         # offline schedule
uv run python scripts/benchmark-python.py --out "$out" --run 1   # one live trial: logs, stateful
uv run python scripts/compare-python.py "$out/logs"               # offline, including any controls run later
```

Trials 2 and 3 are the matching `off` and `stateless` controls. Change the number in `--run` to select one.
There is no automatic next trial, and the runner refuses to overwrite an existing trial. The schedule has three
repetitions of each task and mode (27 trials). The initial order is seeded per task and rotated so each mode
occupies each position once. Keep the checkout and environment fixed within a comparison.

| Task | What gets scored |
|---|---|
| `logs` | Five follow-ups on 100,000 seeded request records, from latency regressions to estimated savings |
| `ast` | Four questions on call counts, file coupling, mutual dependencies and test references in a Git snapshot |
| `change` | A grouping option for a small JSONL reporting CLI, checked on grouped, ungrouped and empty inputs |

Each trial uses a fresh temporary workspace and a single live agent. Questions arrive separately, with the same
wording in each mode and no tool hints. All requested JSON answers must match or all CLI checks must pass.
`trial.json` records the revision, per-question checks and usage. A budget stop is a failed trial, not a cheap success.
The raw session and binary reward use the same directory layout as Harbor downloads.

The pilot pins `gpt-6.1-sol` at low effort with a 12-iteration limit **across all questions** and a $0.15 estimated
cost threshold. The threshold is checked **between** calls, so the last response can go over. The dollar amount is
an API-price estimate, not a charge or a conversion to subscription quota. Check how often trials hit the limit
before interpreting token differences. Compare one task directory at a time, not just the pooled totals.

### Ten-turn harness benchmark

Run the same ten follow-ups in one session per harness with GPT-6.3 Astra at maximum reasoning effort.
The first five investigate the pilot's 100,000 latency records. The next four extend a Python CLI to group
records, join days, nest groups and read multiple inputs including gzip. The final request uses that CLI on
the full dataset. The runner checks each stage separately and keeps the results hidden from the model.
Later changes have to preserve earlier CLI behavior.

```bash
uv run python scripts/benchmark-harnesses.py  # offline preview
out="$HOME/.freehand/benchmarks/astra-01"
uv run python scripts/benchmark-harnesses.py --out "$out" --run freehand-python
```

Each `--run` spends plan quota on **one** session and refuses to overwrite a trial. Repeat with the same output
root and a different harness. Use a new root for each repetition. The generated code and shell commands run locally
with your permissions. Each trial gets a separate temporary Git workspace.

| Harness | Setup |
|---|---|
| `freehand-bash` | Freehand ChatGPT login, Bash only |
| `freehand-python` | Same login, Bash plus stateful Python |
| `async-agent` | Signed-in Async Agent CLI on PATH with `openai-codex/gpt-6.3-astra` available |
| `async-agent-min` | Local minimal fork on PATH with the same model and RPC interface |

The two Freehand modes inherit the pilot's 3,000-character tool output limit. Async Agent uses its own tool
output handling. The runner uses one RPC process per Async Agent session and verifies the selected effort
before the first prompt. It checks the 72-call and $3 estimated limits between requests. A final call may
cross a limit. A partial run fails the benchmark.

Each trial folder holds `metrics.json` and the resulting `report.py`. Elapsed time sums the ten agent turns,
excluding setup and independent verification. Costs use Freehand's API price estimates and include cache reads.
The subscription's actual quota usage can differ. Each JavaScript cell counts as one tool call even when it
invokes several helpers. `js_helper_mentions` counts matching text in JavaScript, so loops and aliases can
make execution counts differ. Compare model calls and input and output tokens alongside tool counts.

### Reviewer pilot

Can a model use raw Python to review a small change? Each trial gets the same temporary Git workspace, with a
CLI contract and an unstaged `report.py` patch. The reviewer must find correctness bugs and supply concrete CLI
arguments and JSON records for each, without being told the bug count. The task is identical across four trials:

```bash
uv run python scripts/benchmark-review.py  # offline preview
out="$HOME/.freehand/benchmarks/review-01"
uv run python scripts/benchmark-review.py --out "$out" --run sol-freehand
uv run python scripts/benchmark-review.py --out "$out" --run sol-codex
uv run python scripts/benchmark-review.py --out "$out" --run astra-freehand
uv run python scripts/benchmark-review.py --out "$out" --run astra-codex
```

Each `--run` spends ChatGPT plan quota on **one** review. Use a new root for repetitions and alternate which
harness goes first. Sol is `gpt-6.2-sol` at medium effort, Astra is `gpt-6.3-astra` at max.

- Freehand uses `stateful-only`, `custom` Python with tool descriptions and progress updates off. Shell and file
  helpers are available inside Python. Generated code runs locally **with your permissions**. The runner limits
  Freehand to 16 model calls and checks estimated cost between calls ($0.20 for Sol, $0.80 for Astra).
- Codex requires a ChatGPT sign-in and `codex` on PATH. It runs `codex exec` in ephemeral read-only mode with user
  config, web search and subagents disabled. The CLI has a 180-second timeout, not a per-call cost limit.

Each trial saves `metrics.json` and, on reply, `review.txt`. The grader checks the reported line and replays the
structured input against the original patch and a copy with **just that defect** fixed. A pass requires all three
defects with no duplicate or unmatched findings. Inspect the prose separately: this check does not grade explanations
or prove that the reviewer actually ran the examples.

For Freehand, `syntax_errors` counts cells that do not compile. `nonzero_exits` includes syntax failures, runtime
errors and nonzero shell results. Codex counts completed commands, not Python cells or tool wrappers. Compare token
usage, elapsed time and estimated API prices, not raw command counts or subscription charges. This is a smoke test
of tool use and straightforward bug detection, not a measure of recall on real reviews.

### Analyze session activity offline

To see when the model edited its context, what it kept and which Python helpers it reused:

```bash
uv run python scripts/analyze-sessions.py --steps --schedule ~/.freehand/sessions/SESSION_ID
uv run python scripts/analyze-sessions.py --names jobs/pilot-a jobs/pilot-b
```

Pass session directories or parent directories. The script finds `log/journal.jsonl` recursively and counts
overlapping paths once. Forks still share history, so including both branches counts the common prefix twice.
The per-session reports and totals include activity removed by later edits. The script never runs recorded code
or prints messages or tool output. `--names` also prints imported names and helper identifiers.

- `--steps` groups usage and events by journal turn, including compaction requests. `cached` is part of `input`;
  `rTok` counts reasoning tokens and `summ` counts reasoning summary events, not reasoning blocks. `drop` counts
  distinct reasoning IDs the API reported removing for a prefix mismatch. `+new` and `-gone` compare that set
  with the preceding turn. Disappearance does not imply restoration: the item may have been edited out locally.
- `--schedule` shows only the **current** `transcript.json`, in order. `R` is retained reasoning; `R!12` means
  the first recorded mismatch for that item was on turn 12. `t5.1` represents the first tool result on turn 5,
  `A` an assistant message and `summary` a tool summary.
- `--names` groups definitions, calls and imports by name across sessions. `later` counts calls in a later cell
  than the most recent definition, on the same worker. A reset or new worker clears the helper and import history
  used for `later`, `redefs` and `reimports`.

Python statistics count source patterns in cells with recorded results, including failed cells. Missing or
unparseable source counts as `unparsed`. A loop counts once; function and class bodies are skipped. `rereads`
matches identical `read_file` path and range expressions, not resolved paths. `numbered`, `printed` and `displayed`
count `numbered=True`, direct arguments to `print` and final expressions, respectively. `guards` counts checks
for `'context' in globals()` or its negation. `git_status` matches text in Bash calls and literal `bash()` commands.

#### How often did a trim take one call, and what was cached afterward?

```bash
uv run python scripts/analyze-sessions.py --trims ~/.freehand/sessions/SESSION_ID
```

Each `T` row is a model turn with a mid-turn transcript edit, excluding image views and rewinds. Direct file
edits count too. `calls` estimates the number of model calls from `context.beginTrim()` through `context.save()`,
inclusive. Multiple saves in one turn count as one edit, from the earliest matched `beginTrim()`. The report
recognizes direct top-level calls in successful Python cells and the documented `$FREEHAND_CONTEXT` Bash
example. It does not execute code or infer what a helper did. `single` and `multi` count known spans;
`extra_calls` counts calls beyond one in each. A `?` means there wasn't enough evidence.

`input`, `cached` and `uncached` are journal tokens on the next metered call. `net` is its input minus the input
on the editing turn (negative means smaller). `measured` counts comparable pairs; these columns sum over those
pairs only. They include new work and harness notes, not just the effect of the edit. Uncached input isn't a
measure of avoidable cost or of subscription usage. Pairs are excluded if the Responses trace shows a missing
cache count. Without that evidence, `cached=0` can mean the provider omitted the count rather than a cache miss.

For Responses, the report also looks for the session's `requests.jsonl` trace, not the content blobs.
`boundary=#N` identifies the longest intact earlier request in an uninterrupted chain with the same request frame.
`expected` is the cached count observed when a successful append first extended that request, **not** its full
input size. The prediction uses only observations before the post-trim call. Gaps (including retries), changed
settings, provider transformations or missing metering can leave the boundary unknown. A prefix restored after
an earlier edit broke it is not tracked.

`idle_s` is time since the append or the last exact post-trim match for that boundary. `recent` means under 30
minutes, `stale` 30 minutes or more. This is an exploratory comparison, not a provider expiration rule. `exact`
means the next cached count matched, `zero` a cache miss, and `different` any other positive count. The totals
give matches / predictions for each age group and the number of trims without predictions (`unknown`).

#### What did rewinding cost?

```bash
uv run python scripts/analyze-sessions.py --rewinds jobs/pilot-a jobs/pilot-b
uv run python scripts/analyze-sessions.py --rewinds --claude-project ~/.claude/projects/PROJECT \
  ~/.freehand/sessions/SESSION_ID
```

`--rewinds` adds a row per `context.rewind()` attempt and a summary per session and across sessions.
It distinguishes successful cuts from failed cells containing a direct, top-level rewind call. The latter
is a source-code heuristic: the cell may have failed before reaching the call. `retry` means the next model
call also attempted a rewind. A user's undo is not a model rewind.

- `drop` is the change in input tokens from this call to the next, **after** adding notes and kept results.
  A failed attempt can grow the context (negative drop). `next_write` is the cache write on that next call.
  `later` counts subsequent model calls excluding all rewind attempts.
- `output`, `thinking`, `model_s` and `tool_s` cover the entire attempt, including any other work in the same
  call. Thinking is part of output. The Claude provider records a placeholder zero for reasoning. Optionally
  pass the local Claude Code project directory to look up thinking tokens for the sessions named in
  `.state/claude-sessions.txt`. Matches must agree on input, cache reads, writes, output and thinking.
  This does not change the ordinary journal counters. `?` means unknown, including in totals.
- `cache_writes` groups written tokens by how many consecutive later model calls read them from cache.
  Each call's cached prefix can retain part of an earlier write. A cache miss ends its lifetime even if
  the text is unchanged. The last write goes in bucket `0`.
- `refetch_chars` counts text from discarded tool results that reappears in later tool results, regardless of
  command or helper. It compares the pre-cut snapshots in `log/outputs/rewind-*.json` and the final transcript,
  not the untruncated files on disk. It matches runs of whole lines spanning at least 200 characters, counts
  overlapping matches once and excludes passages still present in retained results or rewind notes (including
  `keep`). Each match is charged to the most recent cut that removed it. Images, short excerpts and changed
  lines can be missed; boilerplate can match by coincidence. Missing snapshots make refetches unknown.
  `refetch_tokens` apportions the next write by visible result characters, bounded by input growth, less
  the model's output, with a cap of half a token per character. `T8:150` means an estimated 150 tokens
  resurfaced in results produced on turn 8.

**Estimated savings, not a bill.** The USD comparison assumes the same sequence of work without rewind
attempts or the refetches attributed to them. It uses a single Claude model's flat prices from the session's
`pricing_per_token` or Freehand's built-in table, with one-hour writes at twice the input price.
`reads_saved` prices `drop` over `later` calls. `overhead` prices the attempt's input as cached reads, its
output, and the premium for writing rather than reading `next_write`. This leaves the preceding work's
original write in both scenarios. `refetch` prices that same premium plus subsequent reads for repeated text.
`net = reads_saved - overhead - refetch`; positive means the rewind saved money under these assumptions.
Other edits such as compaction or undo make the net estimate unavailable. The comparison ignores context
limits, cache expiry and changes in what the model might actually do.
Calls spent rediscovering lost context still contribute to `later`, even if they would not have
happened without a cut. Compare actual costs across trials before inferring that a change saves money.

### Rewind experiments with the Claude provider

`benchmark-rewind.py` changes the prompt and Python interface **only in its temporary benchmark session**.
These previews are offline:

```bash
uv run python scripts/benchmark-rewind.py --queue
uv run python scripts/benchmark-rewind.py --language
```

`--queue` presents 28 planted bugs in one request, one report at a time. It needs the git history including
`ed03269`. `--language` instead builds an interpreter over 46 requests, checking all earlier features after
each extension. The hidden checks run in a separate directory and do not feed answers to the model.

**A live trial spends Claude plan quota and executes generated code with your permissions.** Use an isolated
environment with a memory limit for the whole process tree. Run one trial at a time. On Linux, live runs and
replays from the same checkout take an exclusive lock. Benchmark Python workers, their children and hidden
graders get at most 1 GiB of virtual address space **per process**. This does not limit total memory, the
controller or Claude Code. The lock and address-space limits are Linux-only. Neither is a sandbox.

```bash
# One live trial. Use a new results directory for each run.
uv run python scripts/benchmark-rewind.py --run freehand-rewind --variant current --queue \
  --model claude-opus-5-6 --effort medium --max-cost 9 --out "$out"
```

The `freehand-rewind` variants are `current`, `off` (neither trimming nor rewind guidance or reminders),
`short` (short guide, existing API) and `incremental` (short guide with optional rewind target). In the last
variant `context.rewind("notes")` keeps the previous rewind's notes and copies, or the first request if there
are none. An explicit `to=` still names an ordinary cut. `--run freehand` is a different control: it teaches
trimming. Check `metrics.json` for completion, grades, tool calls and usage. `--max-cost` checks estimated
API prices between calls, not subscription charges. A queue trial's debrief is separate from the task cost.

```bash
trial="$out/freehand-rewind"
uv run python scripts/analyze-sessions.py --rewinds "$trial/session"  # includes the debrief
uv run python scripts/replay-rewind.py "$trial"                      # list reminder numbers offline
```

For a trusted `current` trial only, add `--point 1 --run incremental --out "$sample"` to the replay command
to spend quota on **one response** at that reminder, without executing its tool calls. Use a new sample
directory and select `current`, `short` or `incremental`. This sends the recorded history as labelled text
to a fresh Claude session, not a native continuation. A long prefix may be billed as a new cache write.
`sample.json` classifies direct literal rewinds; computed arguments need manual inspection. This tests
the immediate decision, not later refetches or task quality. Do not replay private sessions.

See the [December screening results](plans/claude-provider.md#shorter-rewind-guides-2026-12-28).

### Compare recorded sessions offline

From this checkout, pass individual Freehand session directories or directories containing Harbor jobs:

```bash
uv run python scripts/compare-python.py jobs/pilot-a jobs/pilot-b jobs/pilot-c
```

This reads `config.json`, `.state/meta.json` and `log/journal.jsonl` recursively, without calling a model or
printing code or replies. The JSON groups sessions by mode. Use separate inputs for different models, efforts or
task categories. Count the expected trials first: a trial without a downloaded session cannot be included.
The script skips unreadable configuration or counters and reports the count on stderr. Invalid recorded modes
are treated as `off`, as in the runtime. Harbor rejects invalid mode overrides before a trial starts.

Use fresh sessions, not forks: branches copy the original counters and journal, so including both counts shared
history twice. Overlapping paths to the same session are counted only once. A session with a Python result that
contradicts the final configured mode is reported under `mixed`. Changes without Python results cannot be detected.

- `runs` counts sessions; `finished` counts normal completion (`done` or interactive `idle`, excluding a final
  interrupt), **not correctness**.
  For `agent/harness` downloads, `scored` and `mean_reward` use the trial's `result.json` field
  `verifier_result.rewards.reward` or `verifier/reward.txt`. `passed` counts scores of exactly 1. For a binary
  verifier, `cost_per_pass_usd` divides total cost, including failures, by passes. It is `null` with no passes,
  missing scores or unknown costs. For other scoring rules, use the verifier's own report.
- `turn`, model/tool calls, tokens, estimated cost and `elapsed_s` are **totals**. Divide by `runs` for per-run
  means. Input tokens include cached tokens. Session elapsed time includes idle time in interactive sessions.
- `python_runs` and `repeat_python_runs` count sessions executing Python at least once or twice. `reused_worker`
  counts calls to an existing interpreter, not proof of object reuse. `python_via_bash` counts Bash calls matching
  a Python invocation pattern, not a full shell parse. `python_source_chars` measures native source length, not
  model tokens. These source measures use calls with a recorded result, excluding blocked or rejected requests.
  Legacy truncated arguments may only have a prefix available. `peak_worker_bytes` is the largest worker peak RSS
  reported by a completed cell, not a sum. Zero means no reading (including missing `/proc` on Linux).
- `tool_errors` counts nonzero exits, timeouts, crashes and recorded tool exceptions. Inspect `timeouts`, Python
  `resets` and `crashes` separately. Review traces for actual recovery attempts, reused objects and stale-state
  mistakes: e.g. a successful test against an old import can look like a normal call.

Compare paired task results, not just aggregate totals. Stateful vs. off tests the overall change; stateless vs.
off measures the dedicated tool; stateful vs. stateless includes both state reuse and avoided interpreter starts.
