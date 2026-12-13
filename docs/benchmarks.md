# Benchmark runs (Harbor)

The runtime in `src/freehand/runtime/` is standard-library Python that runs on 3.9, so it can be copied into a task
container as it is. `freehand.integrations.harbor:FreehandAgent` is the Harbor adapter.

Harbor is not a dependency of Freehand; install it next to Freehand in the environment that runs the benchmark
(it needs Python 3.12 or later):

```bash
pip install git+https://github.com/microsoft/FreeHand harbor
harbor run -p tasks/<task> -a freehand.integrations.harbor:FreehandAgent -m gpt-6-astra \
  --ak reasoning_effort=high --ak api_base=http://<proxy>/v1
```

`api_base` includes `/v1`.

The adapter fixes a few settings so that runs are comparable with each other:

- one JSON response per request (no streaming) and no `prompt_cache_key`;
- the API key from the environment (`auth=api_key`), never a ChatGPT sign-in;
- flat prices for the cost in the model's status line ($10 / $1 / $50 per million input / cached input / output
  tokens), whatever the built-in price table says.

A benchmark session has no context window recorded, so the status line shows the context size without `/ <window>`.

## Python tool

Compare three settings of [`python_repl`](config.md#experimental-python-tool) without changing the task prompt:

| Mode | Comparison |
|---|---|
| `off` | Baseline: Bash alone (including Python invoked through Bash) |
| `stateful` | Experimental: Bash and a persistent interpreter |
| `stateless` | Control: Bash and the same Python tool with a fresh interpreter per call |

Start with one small data investigation, one ordinary code change and one task that edits a previously imported
module. Run each in a fresh workspace for every mode. For example, with this checkout installed alongside Harbor,
run the following once per combination, varying `task` and `mode`:

```bash
task=tasks/my-task
mode=stateful
harbor run -p "$task" -a freehand.integrations.harbor:FreehandAgent -m gpt-6-astra \
  --ak reasoning_effort=high --ak python_repl="$mode"
```

These are **billable API runs**, not ChatGPT subscription requests. Keep the model version, effort, budgets,
container image and task inputs fixed. Randomize the order within each task and repetition. Don't tell the model
which tool to use. If the pilot looks useful, try five tasks each for logs, CSV/statistics, AST investigation,
ordinary changes, debugging and stale-state cases. Three repetitions across all three modes give 270 runs.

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
