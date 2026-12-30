#!/usr/bin/env python3
"""Freehand runtime: one ReAct loop; the model decides everything else, including what stays in its context.

A run lives in a session directory, $FREEHAND_SESSION (default /freehand). Only transcript edits are adopted at run
time:

  prompt.md         system prompt; loaded once at startup
  config.json       runtime settings; loaded once at startup (each key documented in the file)
  task.md           the task statement (first user message)
  transcript.json   the input items sent to the model, rewritten after every turn; an edited file replaces the in-memory
                    transcript before the next call (reverted, with the error shown, if the API rejects it)
  src/              this code when the runtime is copied into a container; edits are not reloaded
  log/              journal.jsonl (every call/tool/note), harness.log, outputs/ (full tool outputs), result.md

The call trace (every request as sent, every outcome, every context edit: calltrace.py) is kept outside this tree, in
calltrace.trace_dir(root), where the model does not look for the context it removed.
  .state/           meta.json (counters, hashes), transcript.last_good.json, last_error.txt

Standard library only, Python 3.9+: the runtime is copied into task containers that only have a system python3.
"""
from __future__ import annotations

import contextlib
import errno
import getpass
import hashlib
import http.client
import json
import os
import random
import re
import shlex
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, NamedTuple

try:                                   # imported as freehand.runtime.agent
    from . import auth as _auth
    from . import providers as _providers
    from . import compaction as _compaction
    from . import context_edit as _context_edit
    from . import filetools as _filetools
    from . import images as _image_data
    from . import progress as _progress
    from . import python_repl as _python_repl
    from . import shellenv as _shellenv
    from . import osutil as _osutil
    from . import calltrace as _trace
    from . import imagefiles as _images
except ImportError:                    # run as a script (container mode): its own directory holds the siblings
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import auth as _auth  # noqa: E402
    import providers as _providers  # noqa: E402
    import compaction as _compaction  # noqa: E402
    import context_edit as _context_edit  # noqa: E402
    import filetools as _filetools  # noqa: E402
    import images as _image_data  # noqa: E402
    import progress as _progress  # noqa: E402
    import python_repl as _python_repl  # noqa: E402
    import shellenv as _shellenv  # noqa: E402
    import osutil as _osutil  # noqa: E402
    import calltrace as _trace  # noqa: E402
    import imagefiles as _images  # noqa: E402
# Re-exported: the stream helpers live with the providers.
StreamFailure, StreamInterrupted = _providers.StreamFailure, _providers.StreamInterrupted
iter_sse, read_stream = _providers.iter_sse, _providers.read_stream
image_mime, image_part, image_size = _image_data.image_mime, _image_data.image_part, _image_data.image_size

VERSION = "0.2.1"
H = Path(os.environ.get("FREEHAND_SESSION", "/freehand"))
RUNTIME_DIR = Path(__file__).resolve().parent
RETRY_DELAY_S = 0.2
CONNECTION_RETRY_DELAY_S = 5.0
WS_COOLDOWN_S = 300
NETWORK_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError)
NON_RETRYABLE_CODES = _providers.NON_RETRYABLE_CODES
USAGE_LIMIT_CODE = "subscription_sharing_usage_limit_exceeded"

def _per_million(inp: float, cached: float, write: float, out: float) -> dict[str, float]:
    return {"input": inp / 1e6, "cached_input": cached / 1e6, "cache_write": write / 1e6, "output": out / 1e6}


# USD per token, the prices the model sees in its status line; unknown models show no cost rather than a wrong one.
# Official standard rates (developers.openai.com/api/docs/pricing, read 2026-10-11): input, cached input, cache write,
# output. A request with more than LONG_CONTEXT_ABOVE input tokens is billed entirely at its "long" rates.
# Prices change: pricing_per_token in a session's config.json overrides this table.
LONG_CONTEXT_ABOVE = 272_000
_ASTRA_6_2_RATES = {**_per_million(8, 0.40, 10, 40), "long": _per_million(16, 0.80, 20, 60)}
PRICING: dict[str, dict[str, Any]] = {
    "gpt-6.3-astra": _ASTRA_6_2_RATES,
    "gpt-6.2-astra": _ASTRA_6_2_RATES,
    "gpt-6.2-sol": {**_per_million(2, 0.10, 2.50, 10), "long": _per_million(4, 0.20, 5, 15)},
    "gpt-6.1-sol": {**_per_million(2, 0.10, 2.50, 10), "long": _per_million(4, 0.20, 5, 15)},
    "gpt-6.1-terra": {**_per_million(1, 0.05, 1.25, 5), "long": _per_million(2, 0.10, 2.50, 7.50)},
    "gpt-6-astra": {**_per_million(10, 1, 12.50, 50), "long": _per_million(20, 2, 25, 75)},
    "gpt-6-sol": {**_per_million(2, 0.20, 2.50, 10), "long": _per_million(4, 0.40, 5, 15)},
    "gpt-6-luna": {**_per_million(0.10, 0.01, 0.125, 0.50), "long": _per_million(0.20, 0.02, 0.25, 0.75)},
    "gpt-5.6-sol": {**_per_million(4, 0.40, 5, 20), "long": _per_million(8, 0.80, 10, 30)},   # promotional price
    "gpt-5.6-terra": {**_per_million(2, 0.20, 2.50, 12), "long": _per_million(4, 0.40, 5, 18)},
    "gpt-5.6-luna": {**_per_million(0.20, 0.02, 0.25, 1.20), "long": _per_million(0.40, 0.04, 0.50, 1.80)},
    # Anthropic list prices (read 2026-10-06; 5.5 and 5.6 on 2026-12-23): input, cache read, 5-minute cache write,
    # output. token_cost() knows the price of the one-hour cache.
    "claude-fable-5-2": _per_million(8, 0.20, 10, 40),
    "claude-fable-5-1": _per_million(10, 0.25, 12.50, 50),
    "claude-fable-5": _per_million(10, 1, 12.50, 50),
    "claude-opus-5-6": _per_million(4, 0.20, 5, 20),
    "claude-opus-5-5": _per_million(4, 0.20, 5, 20),
    "claude-opus-5": _per_million(5, 0.50, 6.25, 25),
    "claude-opus-4-8": _per_million(5, 0.50, 6.25, 25),
    "claude-opus-4-7": _per_million(5, 0.50, 6.25, 25),
    "claude-opus-4-6": _per_million(5, 0.50, 6.25, 25),
    "claude-sonnet-4-6": _per_million(3, 0.30, 3.75, 15),
    "claude-sonnet-5-6": _per_million(2, 0.10, 2.50, 10),
    "claude-sonnet-5-5": _per_million(2, 0.10, 2.50, 10),
    "claude-sonnet-5": _per_million(2, 0.20, 2.50, 10),
    "claude-haiku-5-5": {**_per_million(0.10, 0.01, 0.125, 0.50), "long": _per_million(0.50, 0.05, 0.625, 2.50),
                         "long_above": 100_000},
    "claude-haiku-4-5": _per_million(1, 0.10, 1.25, 5),
    "claude-sonnet-4-5": _per_million(3, 0.30, 3.75, 15),
    "claude-opus-4-5": _per_million(5, 0.50, 6.25, 25),
    # Google Gemini, DeepSeek, Moonshot/Kimi, Z.ai/GLM, MiniMax, xAI: input, cache read, cache write, output.
    "gemini-4-neon": _per_million(3.00, 0.15, 3.00, 15.00),
    "gemini-4-hydrogen": _per_million(1.50, 0.075, 1.50, 7.50),
    "gemini-4-carbon": _per_million(2.00, 0.10, 2.00, 10.00),
    "gemini-4-argon": _per_million(2.00, 0.10, 2.00, 10.00),
    "gemini-2.5-pro": {**_per_million(1.25, 0.125, 1.25, 10), "long": _per_million(2.50, 0.25, 2.50, 15),
                       "long_above": 200_000},
    "gemini-2.5-flash": _per_million(0.30, 0.03, 0.30, 2.50),
    "gemini-2.5-flash-lite": _per_million(0.10, 0.01, 0.10, 0.40),
    "deepseek-v4-pro": _per_million(0.66, 0.022, 0.66, 1.98),
    "deepseek-v4.1-flash": _per_million(0.15, 0.003, 0.15, 0.60),
    "deepseek-v4-flash": _per_million(0.15, 0.003, 0.15, 0.60),
    "deepseek-chat": _per_million(0.28, 0.028, 0.28, 0.42),
    "deepseek-reasoner": _per_million(0.28, 0.028, 0.28, 0.42),
    "kimi-k3.1-pro": _per_million(2.00, 0.20, 2.00, 10.00),
    "kimi-k3": _per_million(2.00, 0.20, 3.00, 10.00),
    "kimi-k2.7-code": _per_million(0.60, 0.10, 0.60, 3.50),
    "kimi-k2.6": _per_million(0.60, 0.10, 0.60, 3.00),
    "qwen3.8-max": _per_million(2.00, 0.25, 2.50, 6.00),
    "qwen3.8-flash": _per_million(0.15, 0.016, 0.20, 0.47),
    "glm-5.3": _per_million(1.40, 0.26, 1.40, 4.40),
    "glm-5": _per_million(1.00, 0.20, 1.00, 3.20),
    "glm-4.7": _per_million(0.60, 0.11, 0.60, 2.20),
    "minimax-m3": {**_per_million(0.30, 0.06, 0.30, 1.20), "long": _per_million(0.60, 0.12, 0.60, 2.40),
                   "long_above": 512_000},
    "minimax-m3.1-flash": _per_million(0.15, 0.015, 0.15, 0.60),
    "mistral-large-4": _per_million(0.70, 0.07, 0.70, 2.10),
    "gpt-oss-120b": _per_million(0.15, 0.075, 0.15, 0.60),
    "grok-4.7": {**_per_million(2.00, 0.50, 2.00, 6.00), "long": _per_million(4.00, 1.00, 4.00, 12.00),
                 "long_above": 200_000},
    "grok-4": _per_million(3.00, 0.75, 3.00, 15.00),
}


def token_cost(rate: dict[str, Any], inp: int, cached: int, written: int, out: int, written_1h: int = 0) -> float:
    """What tokens cost at *rate*. *inp* includes *cached* and *written*, and *written* includes *written_1h*: what
    went into Anthropic's one-hour cache, which costs twice the input price."""
    price = float(rate.get("input", 0))
    return (max(inp - cached - written, 0) * price + cached * float(rate.get("cached_input", 0))
            + (written - written_1h) * float(rate.get("cache_write", price)) + written_1h * 2 * price
            + out * float(rate.get("output", 0)))


def request_cost(pricing: dict[str, Any], usage: dict[str, Any]) -> float:
    """What one request costs, given its normalized usage: a long one is billed at its "long" rates."""
    details = usage.get("input_tokens_details") or {}
    inp = int(usage.get("input_tokens") or 0)
    long = pricing.get("long") and inp > int(pricing.get("long_above") or LONG_CONTEXT_ABOVE)
    return token_cost(pricing["long"] if long else pricing, inp, int(details.get("cached_tokens") or 0),
                      int(details.get("cache_write_tokens") or 0), int(usage.get("output_tokens") or 0),
                      int(details.get("cache_write_1h_tokens") or 0))


def cached_pricing(model: str) -> dict[str, Any] | None:
    """Per-token pricing from models.json (populated by `freehand models --sync`), when not in PRICING."""
    try:
        data = json.loads(_osutil.read_text((_auth.home() / "models.json")))
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, dict):
            return None
        bm = base_model(model)
        for key in (model, bm, bm.lower()):
            entry = models.get(key)
            if isinstance(entry, dict) and isinstance(entry.get("pricing"), dict):
                return entry["pricing"]
    except (OSError, ValueError):
        pass
    return None


def base_model(model: Any) -> str:
    """The model's own name without a gateway or provider prefix, for the built-in tables: gw-gpt-6-astra ->
    gpt-6-astra, deepseek/deepseek-reasoner -> deepseek-reasoner, my-gateway-claude-opus-5-5 -> claude-opus-5-5."""
    name = str(model or "").split("@", 1)[0]
    slug = name.rsplit("/", 1)[-1].split(":", 1)[0]
    low = slug.lower()
    if low in PRICING:
        return low
    for fam in ("claude-", "gemini-", "deepseek-", "kimi-", "qwen", "glm-", "minimax-", "grok-"):
        i = low.find(fam)
        if i >= 0:
            short = re.sub(r"(-20\d{6})?(\[1m\])?$", "", low[i:])       # claude-haiku-4-5-20251001
            return short if short in PRICING else low[i:]
    return max((k for k in PRICING if low.endswith("-" + k)), key=len, default=slug)

DEFAULT_CONFIG: dict[str, Any] = {
    "model": "gpt-6-astra",
    "api_base": "https://api.openai.com/v1",
    "provider": "openai-responses",
    "api_key_env": "OPENAI_API_KEY",
    "auth": "auto",
    "stream": True,
    "websocket_continuation": False,
    "websocket_fragmentation": False,
    "websocket_compression": False,
    "http_zstd": False,
    "prompt_cache_key": True,
    "reasoning_effort": "high",
    "reasoning_summary": None,
    "service_tier": None,
    "progress_updates": False,
    "tool_descriptions": False,
    "max_output_tokens": None,
    "parallel_tool_calls": True,
    "keep_reasoning_items": True,
    "compaction": dict(_compaction.DEFAULTS),
    "workdir": "/app",
    "bash_timeout_s": 120,
    "cache_keepalive_s": 240,
    "cache_keepalive_max": None,
    "python_repl": "off",
    "python_tool_format": "function",
    "file_tools": {"enabled": False},
    "tool_output_max_chars": 40000,
    "image_max_bytes": 4000000,
    "status_line": None,
    "max_turns": 1000,
    "max_cost_usd": None,
    "pricing_per_token": None,
    "context_window": None,
    "shell_environment_policy": None,
    "send_reasoning": "auto",
    "request_extra": None,
    "accounts": None,
    "claude_api_settings": False,
    "context_rewind": True,
    "retry_budget_s": None,
    "request_max_retries": 4,
    "stream_max_retries": 5,
    "unbounded_connection_retries": True,
    "stream_idle_timeout_ms": 300000,
    "_doc": {
        "model": "logical model name sent to the API (the proxy at api_base maps it to deployments)",
        "api_base": "OpenAI-compatible Responses API base URL including the version; POST {api_base}/responses",
        "provider": "openai-responses | anthropic | openai-chat | copilot | claude: the API, and the native format of "
                    "transcript.json",
        "api_key_env": "environment variable holding the API key; unset = no key (e.g. behind a proxy)",
        "auth": "auto | chatgpt | api_key | google | none: auto uses the ChatGPT sign-in (`freehand login`) when there "
                "is one, otherwise the API key from api_key_env, otherwise no Authorization header; google sends an "
                "access token from the Google Cloud sign-in (Vertex AI)",
        "stream": "stream responses as server-sent events; always on with a ChatGPT sign-in, which requires it",
        "prompt_cache_key": "send the session ID as prompt_cache_key and as the session_id header, so the provider routes "
                            "every turn of the session to the same prompt cache",
        "reasoning_effort": "reasoning effort or persistent on supported Responses models",
        "reasoning_summary": "auto | concise | detailed: ask for reasoning summaries to show the person; null = none",
        "service_tier": "openai-responses: processing tier sent unchanged, e.g. priority; null = omit the field",
        "progress_updates": "progress instructions and bounded silence reminders; interactive sessions default to true",
        "tool_descriptions": "ask for a brief title with each tool call; interactive sessions default to true",
        "max_output_tokens": "cap on output tokens per model call; null = no cap",
        "parallel_tool_calls": "whether the model may emit several tool calls in one turn (they run in order)",
        "keep_reasoning_items": "keep encrypted reasoning items in the transcript (continuity of reasoning across turns)",
        "workdir": "cwd of bash and the base for relative paths",
        "bash_timeout_s": "default seconds before a tool is killed (override with timeout_s per call)",
        "python_repl": "off | stateful | stateless | stateful-only | stateless-only: experimental Python tool",
        "python_tool_format": "function | custom: raw Python on Responses in Python-only modes (experimental)",
        "file_tools": "enabled: expose write_file, edit_file and apply_patch (Python-only modes always use globals)",
        "cache_keepalive_s": "anthropic: while a command runs, refresh the prompt cache this many seconds after the "
                             "last request began, so that a wait longer than the cache's five-minute lifetime does "
                             "not make the next call write the whole context again; null or 0 = never",
        "cache_keepalive_max": "most refreshes during one command; null = as many as cost less than writing the "
                               "context again at the model's prices",
        "tool_output_max_chars": "a tool result longer than this is truncated in the middle in the transcript; "
                                 "the full text is saved under log/outputs/",
        "image_max_bytes": "largest image file attached from the person's message (pasted, dropped or named)",
        "websocket_continuation": "reuse the latest WebSocket response within a turn when history only grew",
        "websocket_fragmentation": "split outgoing WebSocket messages into frames of at most 1 MiB",
        "websocket_compression": "offer permessage-deflate on Responses WebSockets",
        "http_zstd": "compress direct ChatGPT Responses HTTP uploads when Python provides compression.zstd",
        "status_line": "send turn, context size, tokens, cost and elapsed time between calls; null = model default",
        "max_turns": "maximum loop iterations per run or user message; null = unlimited",
        "max_cost_usd": "the loop stops when the accumulated cost exceeds this; null = unlimited",
        "pricing_per_token": "USD per token used for the cost shown to you: input, cached_input, output and optionally "
                             "cache_write (default: the input rate); null = the built-in price of the model (a gateway "
                             "prefix such as gw- is ignored), or no cost shown when the model is unknown",
        "context_window": "the model's context window in tokens, shown to you in the status line; null = not shown",
        "shell_environment_policy": "Subprocess env filter: inherit (all|core|none), "
                                    "ignore_default_excludes, exclude, include_only, set",
        "send_reasoning": "openai-chat: auto | true | false: send earlier reasoning back where the model expects it",
        "request_extra": "openai-chat: extra request fields for the service, e.g. {\"reasoning\": {\"effort\": \"high\"}}",
        "retry_budget_s": "optional cap on accumulated retry waits per model call, excluding request time; "
                          "null = use retry counts and keep waiting for a lost network",
        "request_max_retries": "HTTP request retries (0-100, default 4)",
        "stream_max_retries": "stream reconnection retries per transport (0-100, default 5)",
        "unbounded_connection_retries": "keep waiting for failed remote connections until cancelled",
        "stream_idle_timeout_ms": "milliseconds without response data before reconnecting (default 300000)",
        "claude_api_settings": "claude: true passes ANTHROPIC_API_KEY and other API settings of the environment on to "
                               "Claude Code, which then bills the API instead of the Claude plan",
        "context_rewind": "claude: the model manages its context with context.rewind(), and is asked about it once for "
                          "every further 100,000 tokens; false = with the trim functions, as with other providers",
        "accounts": "gateway prefix -> one account behind it, e.g. {\"gw-\": \"team-a\"}: gw-gpt-6-astra is "
                    "requested as gw/gpt-6-astra@team-a (LiteLLM deployment names); null = the gateway picks",
    },
}


def tool_specs(user: str = "root", python_repl: str = "off", *,
               tool_descriptions: bool = False, file_tools: bool = False) -> list[dict[str, Any]]:
    """Fresh schemas for the tools available in this session."""
    specs = _tool_specs(user)
    params = specs[0]["parameters"]
    params["properties"]["description"] = {
        "type": "string",
        "description": (
            "Required: a clear, concise description of what this command does, in active voice and in the "
            "person's language. Never use words like 'complex' or 'risk'; just describe what it does. "
            "Use plain words, not internal reasoning. Do not echo the command's text, flags or file paths: "
            "the person often reads this description without seeing the command. "
            "For simple commands (git, npm, standard CLI tools), keep it brief (about 5–10 English words, "
            "or similarly concise in the person's language): "
            "ls → 'List files in current directory'; git status → 'Show working tree status'; "
            "npm install → 'Install package dependencies'. "
            "For commands harder to parse at a glance (pipes, obscure flags, etc.), add enough context to "
            "clarify what they do: find . -name '*.tmp' -delete → 'Find and delete temporary files recursively'; "
            "git reset --hard origin/main → 'Discard all local changes and match remote main'; "
            "curl -s url | jq '.data[]' → 'Fetch JSON from URL and extract data array elements'."
        ),
    }
    params["required"].append("description")
    only = _python_repl.python_only(python_repl)
    if only:
        specs.clear()
    mode = _python_repl.lifetime(python_repl)
    if mode != "off":
        lifetime = ("Variables and imports persist across calls in this live session, including after exceptions. "
                    "Reset, timeout, interruption, crash, rewind, undo, file restore, terminal session switch or "
                    "restart discards the interpreter."
                    if mode == "stateful" else "Each call starts a fresh interpreter.")
        specs.append({
            "type": "function", "name": "python",
            "description": (f"Run Python 3 as {user}, initially in the configured workdir. Returns combined stdout and "
                            f"stderr and displays the last expression unless it is None. {lifetime} "
                            "Processes left in the interpreter's process group are stopped when it closes."),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "description": {"type": "string", "description": (
                        "Required: briefly describe what this code does in active voice and in the person's language. "
                        "Use plain words, not code or internal reasoning.")},
                    "timeout_s": {"type": "integer", "description": "seconds before the interpreter is killed"},
                    "reset": {"type": "boolean", "description": "start fresh before running code (default false)"},
                },
                "required": ["code", "description"], "additionalProperties": False,
            },
        })
        if only or file_tools:
            specs[-1]["description"] += (
                " Globals: bash(command, cwd=None, check=False) runs bash -lc. The last expression displays its "
                "output and reports its exit code. Assign it to reuse .stdout, .stderr, .returncode, .lines() or "
                ".json(); check=True raises on failure. bash.last holds the last result. "
                + ("bash.get('35.1', index=-1) retrieves a result from a previous cell. " if mode == "stateful" else "")
                + "read_file(path, start=1, end=None, *, numbered=False) reads UTF-8 lines (1-based, inclusive; "
                "-1 is the last line). Examples: read_file('app.py', end=40) for the first 40 lines, "
                "read_file('app.py', -20) for the last 20, read_file('app.py', 40, 80, numbered=True) for "
                "lines 40–80, read_file('app.py', [(40, 80), (120, -1)]) for several ranges, displayed with -- "
                "between. As the last expression it displays the selected text. Numbering affects only "
                "the display, not .text or .lines() (lines without terminators). "
                "write_file(path, content, mode='overwrite' or 'append'), edit_file(path, old, new, "
                "replace_all=False) "
                "or edit_file(path, [(old, new), ...]) save UTF-8 atomically and return diffs. Matches must be unique "
                "unless replace_all. Both accept the previous full text to reject stale writes: "
                "source = read_file('app.py'); edit_file('app.py', 'old', 'new', expected=source.text). "
                "apply_patch(patch) validates all files first. "
                + _filetools.PATCH_FORMAT + ' Example:\napply_patch("""*** Begin Patch\n*** Update File: app.py\n'
                '@@\n def timeout():\n-    return 10\n+    return 20\n*** End Patch""")')
            if mode == "stateful":
                specs[-1]["description"] += (
                    " task = background(command, cwd=None) starts bash -lc without blocking; tasks end with the "
                    "interpreter. background.list() and background.get(task.id) recover handles. "
                    "task.returncode is None while running. Completions are reported automatically between "
                    "calls; no polling needed. task.wait(timeout=30) returns its exit code; "
                    "background.wait_any(timeout=30) returns the next task not collected by either wait. "
                    "Both return None on timeout (seconds, capped by cell budget) or if nothing remains. "
                    "task.read() gets new combined output; task.tail(lines=20) previews recent lines. "
                    "Each returns up to 16 KiB of text; last 1 MiB retained per task. "
                    "task.stop() kills its process group then waits. Run foreground commands; "
                    "leftover group members are killed when the shell exits. "
                    "task.wait_for(text, timeout=30) checks retained and new output for literal text without "
                    "consuming it; returns True on match, False at EOF or timeout (capped by cell budget).")
    if file_tools and not only:
        specs.extend(_filetools.specs())
    if not tool_descriptions:
        # Omit the argument entirely so the model gets neither the instructions nor an optional field to fill.
        for spec in specs:
            params = spec["parameters"]
            del params["properties"]["description"]
            params["required"].remove("description")
    return specs


def _tool_specs(user: str) -> list[dict[str, Any]]:
    return [
    {
        "type": "function",
        "name": "bash",
        "description": (
            f"Run a bash command (bash -lc) as {user} in the workdir from config.json. Returns combined stdout+stderr and the "
            "exit code; the process group is killed after timeout_s seconds (default from config.json). For a job that "
            "should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_s": {"type": "integer", "description": "seconds before the command is killed"},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
    ]


TOOLS: list[dict[str, Any]] = tool_specs("root")


# ----------------------------------------------------------------------------------------------------------------- #
def now() -> float:
    return time.time()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(_osutil.read_text(path))
    except FileNotFoundError:
        return default


def json_bytes(data: Any) -> bytes:
    return (json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def write_bytes(path: Path, raw: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    _osutil.replace(tmp, path)


def write_json(path: Path, data: Any) -> bytes:
    raw = json_bytes(data)
    write_bytes(path, raw)
    return raw


def src_hash(src: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(src.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(src)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


REQUIRED_ARGS = {"bash": ("command",), "python": ("code",), "write_file": ("path", "content"),
                 "edit_file": ("path",), "apply_patch": ("patch",)}
DISABLED_PYTHON = "python (disabled)"
NO_RESULT = "[harness] this tool call has no result: the agent process stopped before it returned"
# The APIs' answers to a tool call without a result (Messages, Responses, Chat Completions).
UNPAIRED = re.compile(r"`tool_use` ids were found without `tool_result` blocks|"
                      r"No tool output found for (?:function|custom tool) call|"
                      r"must be followed by tool messages responding to each|number of function response parts|"
                      r"not the same number of function calls and responses", re.I)


def command_tail(result: dict[str, Any]) -> str:
    """The same exit and state-loss details in the live result and replayed history."""
    if result.get("interrupted"):
        return "[stopped]"
    rc = result.get("exit_code")
    persistent = _python_repl.lifetime(result.get("mode", "off")) == "stateful"
    if result.get("crashed"):
        lost = "; state discarded" if persistent else ""
        return f"[Python interpreter crashed (exit {rc}){lost}]"
    if result.get("killed"):
        lost = "; Python state discarded" if persistent else ""
        limit = result.get("timeout_s", result.get("duration_s"))
        return f"[killed after {limit}s timeout{lost}]"
    return f"[exit {rc}, {float(result.get('duration_s') or 0):.1f}s]"


def invalid_arguments(name: str | None, args: Any) -> str | None:
    """Why a tool call cannot run as given, or None. Streamed tool inputs can arrive truncated or mistyped."""
    if not isinstance(args, dict):
        return f"{name}: arguments must be a JSON object; nothing was run"
    missing = [k for k in REQUIRED_ARGS.get(str(name), ()) if not isinstance(args.get(k), str)]
    if missing:
        return f"{name}: missing or invalid argument(s) {', '.join(missing)}; nothing was run. Received: {json.dumps(args)[:500]}"
    if name == "python" and args.get("reset") is not None and not isinstance(args["reset"], bool):
        return "python: reset must be true or false; nothing was run"
    t = args.get("timeout_s") if name in ("bash", "python") else None
    if t is not None and not (isinstance(t, (int, float)) or (isinstance(t, str) and t.strip().isdigit())):
        return f"{name}: timeout_s must be a number of seconds; nothing was run"
    return None


IMAGE_TOKENS_EST = 1500                # a rough per-image figure for the display's estimate (not billed, not sent)


def text_size(value: Any) -> tuple[int, int]:
    """(JSON characters without image data, number of images) of transcript items. An image is hundreds of KB of
    base64 but only a thousand or two tokens, so a context estimate scaled by bytes must leave images out."""
    images = 0

    def strip(v: Any) -> Any:
        nonlocal images
        if isinstance(v, dict):
            if v.get("type") in ("input_image", "image", "image_url"):
                images += 1
                return {"type": v.get("type")}
            return {k: strip(x) for k, x in v.items()}
        if isinstance(v, list):
            return [strip(x) for x in v]
        return v

    return len(json.dumps(strip(value), ensure_ascii=False)), images


def estimate_tokens(t0: int, before: list[Any], after: list[Any], fixed: int = 0) -> tuple[int | None, int, int]:
    """The context after an edit, from the context before it (*t0* tokens): text scaled by its size, images counted.
    *fixed* tokens of it, the prompt and the tools, stay. Returns (estimate, images before, images after)."""
    (b, bi), (a, ai) = text_size(before), text_size(after)
    if not t0 or not b:
        return None, bi, ai
    fixed = min(fixed, t0)
    text = max(t0 - fixed - bi * IMAGE_TOKENS_EST, 0)
    return round(fixed + text * a / b + ai * IMAGE_TOKENS_EST), bi, ai


def grown_unknown(meta: dict[str, Any]) -> dict[str, Any]:
    """meta's "growth" after a change to the transcript: the next request says how large the context is now."""
    return {**(meta.get("growth") or {}), "tokens": 0}


IMAGE_TYPES = ("input_image", "image", "image_url")     # Responses, Messages, Chat Completions
TEXT_TYPES = (None, "text", "input_text", "output_text")
VIEW_LABEL_CHARS = 400                 # text a model may add beside the images it views ("[screenshot of ...]")


def image_payload(part: dict[str, Any]) -> str:
    """An image part's data (a data: URL, base64, or a URL), whichever of the three formats it is in."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        return str(src.get("data") or src.get("url") or "")
    url = part.get("image_url")
    return str((url.get("url") if isinstance(url, dict) else url) or "")


def _edit_tokens(value: Any, out: list[tuple[str, str]]) -> None:
    """A transcript flattened for comparing two versions of it: ("t", text), ("i", image data), ("u", a user
    message's own fields) and ("o", anything else's own fields). A string content and a list of one text block are
    the same text, so turning one into the other is not a change."""
    if isinstance(value, str):
        out.append(("t", value))
    elif isinstance(value, list):
        for v in value:
            _edit_tokens(v, out)
    elif isinstance(value, dict):
        if value.get("type") in IMAGE_TYPES:
            out.append(("i", image_payload(value)))
        elif value.get("type") in TEXT_TYPES and isinstance(value.get("text"), str) and "content" not in value:
            out.append(("t", value["text"]))
        else:
            own = {k: v for k, v in value.items() if k != "content"}
            out.append(("u" if own.get("role") == "user" and own.get("type") in (None, "message") else "o",
                        json.dumps(own, sort_keys=True, ensure_ascii=False)))
            _edit_tokens(value.get("content"), out)
    elif value is not None:
        out.append(("o", json.dumps(value)))


def _image_message(item: dict[str, Any]) -> bool:
    """A user image with optional text, independent of the journal's label limit and image deduplication."""
    if item.get("role") != "user" or item.get("type") not in (None, "message"):
        return False
    parts: list[tuple[str, str]] = []
    _edit_tokens(item.get("content"), parts)
    return any(k == "i" for k, _ in parts) and all(k in ("i", "t") for k, _ in parts)


def viewed_images(before: list[Any], after: list[Any]) -> list[dict[str, int]] | None:
    """When an edit only puts images into the transcript, the way the prompt tells the model to view one, the new
    images' sizes; None when it changed anything else. Short labels beside the images, a user message holding them,
    and images taken out at the same time (swapping a screenshot for a newer one) still count as viewing."""
    a: list[tuple[str, str]] = []
    b: list[tuple[str, str]] = []
    _edit_tokens(before, a)
    _edit_tokens(after, b)
    had = {d for k, d in a if k == "i"}
    added = [d for k, d in b if k == "i" and d not in had]
    if not added:
        return None
    a, b = [t for t in a if t[0] != "i"], [t for t in b if t[0] != "i"]
    i, label = 0, 0
    for t in b:
        if i < len(a) and t == a[i]:
            i += 1
        elif t[0] == "t":
            label += len(t[1])
        elif t[0] != "u":
            return None
    if i < len(a) or label > VIEW_LABEL_CHARS:
        return None
    return [image_size(d) for d in added]


def strip_image_parts(items: list[dict[str, Any]]) -> int:
    """Replace every input_image part in *items* with a short text stand-in. Returns how many were removed."""
    removed = 0
    for it in items:
        content = it.get("content")
        if not isinstance(content, list):
            continue
        kept: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_image":
                removed += 1
                kept.append({"type": "input_text", "text": "[harness] an attached image was removed because the API "
                                                           "rejected it as invalid image data]"})
            else:
                kept.append(part)
        it["content"] = kept
    return removed


def strip_reasoning_items(items: list[dict[str, Any]]) -> int:
    """Remove every reasoning item from *items* in place. Returns how many were removed."""
    kept = [it for it in items if it.get("type") != "reasoning"]
    removed = len(items) - len(kept)
    items[:] = kept
    return removed


def dev_message(text: str) -> dict[str, Any]:
    return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}


def user_message(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"type": "message", "role": "user", "content": parts}


def truncate_middle(text: str, limit: int, full_path: str | None) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    removed = len(text) - head - tail
    where = f"; full output: {full_path}" if full_path else ""
    return text[:head] + f"\n…[{removed} chars truncated{where}]…\n" + text[-tail:]


class ModelError(Exception):
    """An API call that failed for good. *status* 0: no answer at all (the connection, not the service)."""

    def __init__(self, status: int, body: str, *, incremental: bool = False):
        super().__init__(f"HTTP {status}: {body[:2000]}" if status else body[:2000])
        self.status = status
        self.body = body
        self.code = _auth.error_code(body)
        self.provider_error: dict[str, Any] | None = None
        self.provider_detail: str | None = None
        self.incremental = incremental
        self.retried_s = 0.0

    def rejects_image(self) -> bool:
        # A delta can fail because the server lost its copy. Only a full request can
        # establish that we need to remove an attachment from the saved conversation.
        if self.incremental:
            return False
        if self.status in (400, 422) and re.search(r"\b(?:image|vision|multimodal)\b", self.body, re.I):
            return True
        return self.status in (200, 400, 422) and image_input_error(self.body)

    def rejects_transcript_edit(self) -> bool:
        if self.status == 400:
            return True
        if self.status == 422:
            # Only content-schema diagnostics identify the edited history, not tool definitions or model settings.
            message = error_detail(self.body)
            return bool(re.search(r"\b(?:messages|input)(?:\[\d+\]|\.\d+)(?:\.content)?(?=\s|:|$)", message, re.I)
                        and re.search(r"\b(?:missing field|invalid type|unknown variant|unknown field)\b",
                                      message, re.I))
        # A gateway can accept the HTTP request and reject its tool history inside the stream.
        if self.status != 200 or self.code not in ("validation_error", "invalid_request_error"):
            return False
        message = error_detail(self.body)
        return (bool(re.search(r"no tool call found for (?:function|custom tool) call output", message, re.I))
                or bool(UNPAIRED.search(message)))


def image_input_error(body: str) -> bool:
    """Some gateways report image validation as an HTTP 200 stream with an unknown error code."""
    # A generic processing failure can also be transient. Only treat an explicit input rejection as permanent.
    if _auth.error_code(body) == "invalid_request_error" and re.fullmatch(
            r"could not process (?:the )?image[.!]?", error_detail(body), re.I):
        return True
    return _providers.INVALID_IMAGE.search(body) is not None


def _network_details(exc: BaseException, progress: dict[str, Any]) -> dict[str, Any]:
    """Keep machine-readable causes separate from free-form error text, which can include private data."""
    cause = exc.reason if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException) else exc
    if isinstance(exc, StreamInterrupted) and isinstance(exc.__context__, OSError):
        cause = exc.__context__
    details = {**progress, "cause": type(cause).__name__}
    if isinstance(cause, ssl.SSLError):
        # SSL error numbers belong to OpenSSL, not the system errno table.
        reason = getattr(cause, "reason", None)
        if isinstance(reason, str) and re.fullmatch(r"[A-Z0-9_]{1,80}", reason):
            details["ssl_reason"] = reason
        if isinstance(getattr(cause, "verify_code", None), int):
            details["verify_code"] = cause.verify_code
    elif isinstance(cause, OSError) and isinstance(cause.errno, int):
        details["errno"] = cause.errno
    if isinstance(getattr(exc, "status", None), int):
        details["status"] = exc.status
    return details


def _connection_problem(exc: BaseException | None) -> str:
    """What went wrong with a connection, in words rather than an exception's repr."""
    if isinstance(exc, StreamInterrupted):
        return "the connection was cut before the reply was finished"
    if isinstance(exc, _providers.StreamStalled):
        return f"the service did not answer in time ({exc})"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "the service did not answer in time"
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, ConnectionRefusedError):
            return "the connection was refused (is the service running at that address?)"
        if isinstance(reason, socket.gaierror):
            return "the service's address could not be found (DNS); check the network or api_base"
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "the service did not answer in time"
        return f"could not reach the service: {reason}"
    if isinstance(exc, (ConnectionError, http.client.HTTPException)):
        return f"the connection failed ({type(exc).__name__}: {exc})" if str(exc) else "the connection failed"
    return str(exc) if exc else "no answer"


LOCAL_REFUSED_TRIES = 3          # attempts at an address on this machine that refuses, before the turn says so


def refused_here(exc: BaseException, api_base: Any) -> bool:
    """A connection refused by an address on this machine (localhost, 127.x, ::1): nothing listens there."""
    from urllib.parse import urlparse
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    refused = isinstance(reason, ConnectionRefusedError) or "connection refused" in str(exc).lower() \
        or "errno 61" in str(exc).lower() or "errno 111" in str(exc).lower()
    host = (urlparse(str(api_base or "")).hostname or "").lower()
    return refused and (host in ("localhost", "::1", "0.0.0.0") or host.startswith("127."))


def error_detail(body: str, *, message_only: bool = False, outer_message: Any = None) -> str:
    """The message inside a service's error body: {"error": {"message"}} (OpenAI, Anthropic, most gateways), a list
    of those (Google), {"message"} or {"detail"}; an HTML page by its title; anything else as it came, cut short."""
    text = (body or "").strip()
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        data = None
    if isinstance(data, list) and data:
        data = data[0]
    if isinstance(data, dict):
        inner = data.get("error", data)
        if isinstance(inner, str):
            return _innermost(inner)
        if isinstance(inner, dict) and (message := _providers.error_message(inner)):
            return _innermost(message)
        if message_only:
            # Outer gateway text is for display only, never for retry or transcript repair decisions.
            message = outer_message or data.get("message")
            if isinstance(message, str) and message.strip():
                return _innermost(message)
        if isinstance(data.get("detail"), str):
            return _innermost(data["detail"])
    if message_only and isinstance(data, (dict, list)):
        return "no details"
    title = re.search(r"<title>(.*?)</title>", text, re.I | re.S)
    if title:
        return title.group(1).strip()[:200]
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()
    return text[:400] or "no details"


def stream_event_label(info: dict[str, Any]) -> str:
    """Safe to include on a shareable trace row."""
    event = info.get("event")
    if event not in ("error", "response.failed"):
        return ""
    sequence = info.get("sequence_number")
    return f"{event} sequence {sequence}" if type(sequence) is int and 0 <= sequence < 2**31 else event


def _provider_context(info: dict[str, Any] | None, request: int | None) -> str:
    if info is None:
        return ""
    transport = info.get("transport", "").upper()
    if transport == "WEBSOCKET":
        transport = "WebSocket delta" if info.get("incremental") else "WebSocket full"
    context = [f"trace #{request}" if request is not None else "", transport, stream_event_label(info)]
    context.extend(f"{key}={info[key]}" for key in ("param", "request_id", "response_id") if key in info)
    return " [" + " · ".join(filter(None, context)) + "]" if any(context) else ""


def _provider_failure_text(host: str, info: dict[str, Any], detail: str, retried_s: float, context: str) -> str:
    code, kind = info.get("code"), info.get("type")
    labels = [code] if code else []
    if kind and kind not in (code, "error"):
        labels.append(kind)
    rejections = ("invalid_request_error", "content_policy_violation", "validation_error")
    # Gateways also put invalid_request_error on throttles and outages.
    rejected = info.get("blocked") or (not _providers.is_service_error(code) and any(k in rejections for k in labels))
    action = "rejected the request" if rejected else "reported an error"
    if retried_s:
        action += f" after retrying for {retried_s:.1f}s"
    if labels:
        action += f" ({', '.join(labels)})"
    if info.get("blocked") and not info.get("param") and (not labels or labels == ["invalid_request_error"]):
        detail += " The service gave no more specific reason."

    return f"{host} {action}: {detail}{context}"


def _innermost(message: str) -> str:
    """A gateway (LiteLLM, say) puts the service's whole error body inside its own message: "litellm.APIError: …
    {"error": {"message": "You have exceeded your monthly quota"}} … model group failed". The service's message is
    the one that says what is wrong."""
    start = message.find("{")
    if start >= 0:
        try:
            inner, _ = json.JSONDecoder().raw_decode(message[start:])
            deeper = error_detail(json.dumps(inner))
            if deeper != "no details" and not deeper.startswith("{"):
                return deeper
        except (ValueError, RecursionError):
            pass  # An unreadable embedded error must not interrupt the normal retry decision.
    return re.sub(r"\s+", " ", message).strip()[:400]


def retry_delay(attempt: int) -> float:
    return RETRY_DELAY_S * 2 ** min(attempt, 32) * random.uniform(0.9, 1.1)


def connection_failure(exc: BaseException) -> bool:
    cause = getattr(exc, "reason", exc)
    return isinstance(cause, (ConnectionError, socket.gaierror)) or getattr(cause, "errno", None) in (
        errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH)


class Cancelled(Exception):
    """The person stopped the turn (Agent.cancel from another thread)."""


class Resume(NamedTuple):
    """Retry this failed model call, not a new message from the person."""
    turn: int


class SessionBusy(RuntimeError):
    """Another Freehand process is currently running a turn in this session directory."""


# ----------------------------------------------------------------------------------------------------------------- #
def plan_signs(cfg: dict[str, Any]) -> bool:
    """Whether the ChatGPT sign-in signs this config's calls. Only OpenAI's own address gets it, and not when the
    config names a key of its own (`--api-key-env`): a gateway or a local server set as api_base must never be sent
    the person's ChatGPT token. auth "chatgpt" asks for it outright."""
    if str(cfg.get("provider") or _providers.RESPONSES) != _providers.RESPONSES:
        return False
    mode = str(cfg.get("auth") or "auto")
    if mode != "auto":
        return mode == "chatgpt"
    default = _providers.get(_providers.RESPONSES)
    if str(cfg.get("api_base") or default.api_base).rstrip("/") != default.api_base.rstrip("/"):
        return False
    env = cfg.get("api_key_env")
    if env and env != default.api_key_env and _providers.api_key(str(env)):
        return False
    return _auth.Store().has_login()


def supports_persistent(cfg: dict[str, Any]) -> bool:
    # The model name alone does not establish hosted clock support on a gateway or a ChatGPT plan.
    api = _providers.Responses
    return ((cfg.get("provider") or api.name) == api.name and cfg.get("model") in api.PERSISTENT_MODELS
            and not cfg.get("gateway") and str(cfg.get("api_base") or api.api_base).rstrip("/") == api.api_base
            and (cfg.get("auth") or "auto") in ("auto", "api_key") and not plan_signs(cfg))


def latest_deadline(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((it for it in reversed(items) if it.get("type") == "reasoning_deadline" and it.get("deadline")), None)


PERSISTENT_UNAVAILABLE = "Persistent requires a supported model and an OpenAI Responses API key."
DEADLINE_EXPIRED = "The Persistent reasoning deadline expired."


class Agent:
    # Session metadata can retain an older version after an upgrade.
    user_agent = f"freehand/{VERSION}"

    def __init__(self, root: Path = H) -> None:
        self.h = root
        self.log_dir = root / "log"
        self.state_dir = root / ".state"
        self.out_dir = self.log_dir / "outputs"
        for d in (self.log_dir, self.state_dir, self.out_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.cfg: dict[str, Any] = dict(DEFAULT_CONFIG)
        self.prompt: str = ""
        self.items: list[dict[str, Any]] = []
        self.transcript_sha: str = ""
        self.saved_len: int = 0             # number of items in the transcript.json we last wrote
        self.saved_bytes: int = 0           # its size
        self.edited_pending: bool = False   # an edited transcript has not yet been accepted by the API
        self._edit_tail: list[dict[str, Any]] = []  # current turn items outside the provisional edit
        self.context_est: int | None = None # the estimated context after an edit, until a request reports usage
        self.trim_model: str | None = None  # a pending trim; a model switch makes cache usage incomparable
        self.trim_name = "trim"             # or "rewind", in the report about it
        self.trim_report: str = ""
        self.notes: list[str] = []          # harness notes queued for the next turn
        self.asked: list[dict[str, Any]] = []       # messages of the person that the running turn has to answer
        self.state_loaded = False           # start() has read the session's transcript and metadata
        self.meta: dict[str, Any] = {
            "turn": 0, "t0": now(), "status": "running", "finish_summary": None, "model_calls": 0,
            "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
            "cost_usd": 0.0,
            "last_context_tokens": 0, "model_latency_s": 0.0, "throttle_waits": 0, "throttle_wait_s": 0.0,
            "tool_calls": 0, "bash_calls": 0, "patches": 0, "images": 0,
            "restarts": 0, "crashes": 0, "transcript_edits": 0, "config_reloads": 0, "prompt_reloads": 0,
            "src_hash": "", "transcript_sha": "", "version": VERSION, "cost_known": True, "growth": {},
            "session_id": uuid.uuid4().hex, "auth": None,
        }
        self.stream_listener: Callable[[str, dict[str, Any]], Any] | None = None   # sees every streamed event
        self._pending_summaries: list[str] = []
        self._cancel = threading.Event()     # set by cancel() from another thread; checked at every step
        self._cancel_lock = threading.Lock() # synchronizes cancel() with _proc / _abort registration
        self._proc: subprocess.Popen | None = None    # only while executing, so cancel() leaves idle Python alone
        self._python: _python_repl.Worker | None = None
        self._interrupts = _python_repl.InterruptHold()
        self._resp: Any = None                         # the open model response, so cancel() can cut it
        self._abort: Callable[[], None] | None = None  # cuts the active network socket even before headers arrive
        self._steer: Any = None                        # while a steerable call runs: sends a message into it
        self.tools_gate: Any = None                    # an Event set once the files' snapshot is taken (see ui)
        self.steerable = False                         # set by an interface someone types into (see Responses)
        self._reset_websocket()
        self._service: tuple[Any, ...] | None = None   # as config.json last named it, to notice another process's move
        self._inbox: list[tuple[str, list[dict[str, Any]]]] = []  # keep each message paired with its images
        self._inbox_lock = threading.Lock()
        self.trace = _trace.Trace(_trace.trace_dir(root))   # what each call sent and got back; out of the model's view
        self._req: int | None = None                    # the request being sent in this attempt (trace number)
        self._summary = ""                              # the reasoning summary part being streamed
        self._compacting = False
        self._summary_key = ""
        self._summary_request: Any = None
        self.request_ends: list[int] = []               # message counts of the last requests (Claude cache points)
        self._last_wire: dict[str, Any] | None = None  # exact cached prefix, only while running tools
        self._cache_t0 = 0.0
        self._last_cache_tokens = 0
        self._keepalive_off = False
        self.observer: Callable[[str, dict[str, Any]], Any] | None = None   # a display: model calls, tools, edits, logs
        self.pre_bash_hook: Callable[[str], str | None] | None = None
        self.post_bash_hook: Callable[[str, int, float], Any] | None = None
        self.log_to_stderr = True
        self.login_hint = "`freehand login`"          # how the person signs in again where they are (ui: /login)
        try:
            self.user = getpass.getuser()
        except Exception:  # noqa: BLE001
            self.user = "the current user"
        self.provider: Any = _providers.get(None)
        self.user_input: Any = None  # only interfaces that can collect answers install this tool
        self._interactive = True

    @property
    def _user_input_enabled(self) -> bool:
        return self._interactive and self.user_input is not None and self.cfg.get("request_user_input", True) is True

    @property
    def tools(self) -> list[dict[str, Any]]:
        mode = self.cfg.get("python_repl", "off")
        specs = tool_specs(self.user, mode, tool_descriptions=self.cfg.get("tool_descriptions") is True,
                           file_tools=self.file_tools)
        if _providers.python_tool_format(self.cfg) == "custom":
            python, = specs
            python["type"] = "custom"
            del python["parameters"]
        if self._user_input_enabled:
            specs.append(self.user_input.spec)
        if self.rewinds:
            for spec in specs:              # it means the person's; context.rewind() leaves the interpreter alone
                spec["description"] = spec["description"].replace("crash, rewind,", "crash, the user's own /rewind,")
        return specs

    @property
    def file_tools(self) -> bool:
        config = self.cfg.get("file_tools")
        return _filetools.valid_config(config) and config["enabled"]

    # ---- files -------------------------------------------------------------------------------------------------- #
    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        with open(self.log_dir / "harness.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.log_to_stderr:
            print(line, file=sys.stderr, flush=True)
        self.observe("log", message=msg)

    def observe(self, kind: str, **data: Any) -> None:
        if self.observer:
            try:
                self.observer(kind, data)
            except Exception:  # noqa: BLE001  (a display problem must never stop the agent)
                pass

    # ---- control from another thread (interactive UI) ------------------------------------------------------------ #
    def reset_cancel(self) -> None:
        with self._cancel_lock:
            self._cancel.clear()

    def _set_abort(self, fn: Callable[[], None] | None) -> None:
        with self._cancel_lock:
            self._abort = fn
            cancelled = self._cancel.is_set()
        if fn is not None and cancelled:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    def cancel(self) -> None:
        """Stop the running turn: cut the model response, kill the running command; submit() raises Cancelled."""
        with self._cancel_lock:
            self._cancel.set()
            proc, resp, abort = self._proc, self._resp, self._abort
        if proc is not None:
            _osutil.kill_tree(proc)
        if abort is not None:
            try:
                abort()
            except Exception:  # noqa: BLE001
                pass
        elif resp is not None:
            try:
                sock = resp.fp.raw._sock
            except Exception:  # noqa: BLE001
                sock = None
            if sock is not None:
                _osutil.abort_socket(sock)                     # unblocks a read that is waiting on the network
            else:
                try:
                    resp.close()
                except Exception:  # noqa: BLE001
                    pass

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()

    def _sleep(self, seconds: float) -> None:
        if self._cancel.wait(seconds):
            raise Cancelled()

    def set_steering(self, steer: Callable[[str], bool] | None) -> None:
        with self._inbox_lock:
            self._steer = steer
            if steer is not None:
                # Before response.create, seed the socket's early queue with messages from the handshake.
                for text, images in self._inbox:
                    if images:
                        break
                    steer(text)

    def queue_message(self, text: str, images: list[dict[str, Any]] | None = None) -> None:
        """Keep a whole message for the next call. Only text-only messages use the live steering transport."""
        with self._inbox_lock:
            self._inbox.append((text, list(images or [])))
            # Do not let a later text steer overtake an image waiting for the next call.
            steer = self._steer if not any(parts for _, parts in self._inbox) else None
        if steer is not None:
            steer(text)

    def steered(self, texts: list[str]) -> None:
        """Messages the running response took in mid-turn: out of the inbox, into the journal where they went in."""
        with self._inbox_lock:
            for text in texts:
                if (text, []) in self._inbox:
                    self._inbox.remove((text, []))
        for text in texts:
            self.journal("user", text=text, queued=True, steered=True)
            self.observe("delivered", text=text, steered=True)

    def unqueue(self, text: str) -> bool:
        return self.withdraw_pending(text) is not None

    def withdraw_pending(self, text: str) -> list[dict[str, Any]] | None:
        """Take back the latest matching message. An empty list means text only, None means not withdrawn."""
        with self._inbox_lock:
            for i in range(len(self._inbox) - 1, -1, -1):
                queued, images = self._inbox[i]
                if queued == text:
                    if self._steer is not None and not images:  # the live transport may already have it
                        return None
                    del self._inbox[i]
                    return images
            return None

    def take_pending(self, limit: int | None = None) -> list[tuple[str, list[dict[str, Any]]]]:
        """Take queued messages with their image parts, in delivery order."""
        with self._inbox_lock:
            taken = self._inbox[:limit]
            del self._inbox[:limit]
            return taken

    def take_inbox(self) -> list[str]:
        """The terminal interface's text-only inbox."""
        return [text for text, _ in self.take_pending()]

    def _on_stream(self, kind: str, data: dict[str, Any]) -> None:
        self._check_cancel()
        if self._compacting:
            return
        if kind == "response.reasoning_summary_text.delta":
            self._summary += str(data.get("delta") or "")
        elif kind == "response.reasoning_summary_part.done" and self._summary:
            self.trace.note(self._req, "summary", text=self._summary)
            # A failed attempt's thoughts must not reappear after reloading the conversation.
            self._pending_summaries.append(self._summary[:20000])
            self._summary = ""
        if self.stream_listener:
            self.stream_listener(kind, data)
        self.observe("stream", event=kind, data=data)

    def journal(self, kind: str, **fields: Any) -> None:
        rec = {"ts": round(now(), 3), "turn": self.meta["turn"], "kind": kind, **fields}
        with open(self.log_dir / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def load_config(self) -> None:
        p = self.h / "config.json"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            raw = write_json(p, DEFAULT_CONFIG)
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("config.json must be a JSON object")
            _compaction.validate(data.get("compaction"))
            for key in ("progress_updates", "request_user_input"):
                if key in data and type(data[key]) is not bool:
                    raise ValueError(f"{key} must be true or false")
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"[harness] config.json is not valid JSON ({exc}); the previous settings stay in effect.")
            return
        if "tool_descriptions" in data and type(data["tool_descriptions"]) is not bool:
            # On first load, discarding the whole config would lose the saved endpoint and project trust decision.
            self.log("tool_descriptions must be true or false; keeping the previous value (off on first load)")
            data["tool_descriptions"] = self.cfg["tool_descriptions"]
        if "file_tools" in data and not _filetools.valid_config(data["file_tools"]):
            self.log("file_tools.enabled must be true or false; file tools disabled")
            del data["file_tools"]
        if data.get("python_repl", "off") not in _python_repl.MODES:
            self.log(f"python_repl must be one of {', '.join(_python_repl.MODES)}; Python tool disabled")
            data["python_repl"] = "off"
        if data.get("python_tool_format", "function") not in _python_repl.TOOL_FORMATS:
            self.log("python_tool_format must be function or custom; using function")
            del data["python_tool_format"]
        self._service = self._service_of(data)
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(data)
        # Interactive sessions predating the switch always requested descriptions. Bare runs have no session.json.
        if "tool_descriptions" not in data and (self.h / "session.json").is_file():
            try:
                info = read_json(self.h / "session.json", {})
            except (OSError, ValueError):
                info = {}
            cfg["tool_descriptions"] = isinstance(info, dict) and info.get("interactive") is True
        if not data.get("api_key_env"):
            # Not DEFAULT_CONFIG's OPENAI_API_KEY for a config that names none: key_env() decides, by the address.
            cfg["api_key_env"] = None
        if not data.get("api_base") and cfg["provider"] in (_providers.COPILOT, _providers.CLAUDE):
            cfg["api_base"] = _providers.get(cfg["provider"]).api_base      # their only one; the default is OpenAI's
        self.cfg = cfg

    @property
    def rewinds(self) -> bool:
        return self.provider.name == _providers.CLAUDE and self.cfg.get("context_rewind") is not False

    @property
    def pricing(self) -> dict[str, Any] | None:
        model = str(self.cfg.get("model"))
        return self.cfg.get("pricing_per_token") or PRICING.get(base_model(model)) or cached_pricing(model)

    def _rewind_costs(self) -> tuple[int, int]:
        """What a copied and a written token cost, in cached reads. Claude Code uses the one-hour cache, and what the
        model writes also has to be added to it."""
        for rate in (self.pricing or {}, PRICING["claude-opus-5-6"]):
            read = float(rate.get("cached_input") or 0)
            if read and rate.get("input") and rate.get("output"):
                break
        copied = token_cost(rate, 1, 0, 1, 0, written_1h=1) / read
        return round(copied), round(copied + float(rate["output"]) / read)

    def load_prompt(self) -> None:
        p = self.h / "prompt.md"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            raw = b"You are a coding agent.\n"
            p.write_bytes(raw)
        python_repl = self.cfg.get("python_repl", "off")
        text = raw.decode("utf-8")
        if self.rewinds:
            text = _context_edit.rewind_prompt(text, *self._rewind_costs(),
                                               bash=_python_repl.lifetime(python_repl) == "off")
            text = text.replace("{outputs_path}", str(self.out_dir))
        if _providers.is_astra_63(self.cfg) and not _providers.model_status_enabled(self.cfg):
            # Match the stock sentence in session copies too, without changing a rewritten instruction.
            text = text.replace("After each turn the framework appends one line with the turn number, the current "
                                "context size, tokens and cost so far, and elapsed time. ", "", 1)
        trim_start, trim_end = _context_edit.example_frame(_python_repl.lifetime(python_repl))
        reasoning_edits = ""
        if (self.provider.name in (_providers.RESPONSES, _providers.CLAUDE)
                and self.cfg.get("keep_reasoning_items", True)):
            reasoning_edits = _context_edit.REASONING_EDITS
        # The transcript uses the active API's native format, which can change during a session.
        schema = self.provider.transcript_schema
        if _providers.python_tool_format(self.cfg) == "custom":
            schema = self.provider.custom_transcript_schema
        self.prompt = (text.replace("{transcript_schema}", schema)
                       .replace("{image_part}", self.provider.image_part)
                       .replace("{trim_start}", trim_start).replace("{trim_end}", trim_end)
                       .replace("{reasoning_edits}", reasoning_edits)
                       .replace("{transcript_path}", str(self.h / "transcript.json")))
        names = [spec["name"] for spec in self.tools]
        if names != ["bash"]:
            label = "Tool" if len(names) == 1 else "Tools"
            self.prompt = re.sub(r"(?m)^Tool: bash\.$", f"{label}: {', '.join(names)}.", self.prompt, count=1)
        if hasattr(self.provider, "adapt_prompt"):
            self.prompt = self.provider.adapt_prompt(self.prompt)
        if self.cfg.get("progress_updates") is True:
            self.prompt += _progress.PROMPT

    def switch_api(self, model: str, provider: str, *, removed: Iterable[str] = (), **settings: Any) -> None:
        """Interactive, between turns: move the session to another API (a /model pick of a model that another API
        serves, e.g. Claude after GPT through one gateway). transcript.json is converted to that API's format, earlier
        reasoning is left out (it only verifies for the model that wrote it), and the model is told. The new
        service's *settings* are saved, and those it does not set are *removed*.
        Call it within between_turns(): another process may have the session open."""
        self.load_transcript_if_edited(when="between turns")
        old = self.provider.name
        saved = read_json(self.h / "config.json", {})  # first: a damaged one must stop this early
        items = _providers.convert(_images.capture(self), old, provider)
        if items is None:
            raise ValueError(f"a session cannot move from {old} to {provider}; start a new one with /new")
        if provider == old and any(settings[k] != self.cfg.get(k) for k in ("api_base", "api_key_env", "auth")
                                   if k in settings):
            # Another service or account cannot verify this one's reasoning, and it is not that service's to see.
            items = json.loads(json.dumps(items))
            self.provider.strip_reasoning(items)
        before, previous = len(self.items), self.cfg.get("model")
        self.items = items
        self.meta.pop("pending_status_line", None)
        self.meta.pop("growth", None)                  # counted by the old service
        self.meta["auth"] = None
        for config in (self.cfg, saved):
            config.update(model=model, provider=provider, **settings)
            for key in removed:
                config.pop(key, None)
        # Here, while the session's lock is held: another process must not find one of the two files as it was.
        write_json(self.h / "config.json", saved)
        self._service = self._service_of(saved)
        if hasattr(self.provider, "close"):
            self.provider.close()
        self.provider = _providers.get(provider)
        self.load_prompt()
        self.request_ends = []
        self._last_wire, self._keepalive_off = None, False
        self.edited_pending = False
        self._edit_tail.clear()
        self.trim_model = None
        self._reset_websocket()
        if before and provider != old:
            self.notes.append(f"[harness] the person switched the model from {previous} to {model}. "
                              f"{self.h / 'transcript.json'} was converted to the "
                              f"{_providers.FORMAT_NAMES.get(provider, provider)} API format; earlier reasoning could "
                              f"not be carried over.")
        if before:
            self.journal("api_switch", model=model, before=old, after=provider, items_before=before,
                         items_after=len(items))
            self.save_transcript()
            self.save_meta()

    def append_note(self, text: str) -> None:
        """A harness note to the model: a developer message, on Claude a mid-conversation system message where the
        model takes one (else user text), on Chat Completions user text."""
        self.provider.add_note(self, text)

    def flush_notes(self) -> None:
        if self._python is not None:
            self.notes.extend(self._python.completions())
        # The transcript can survive a restart or rewind. Its interpreter cannot.
        if self.meta.get("python_state") and self._python is None:
            next_call = "" if self.cfg.get("python_repl") == "off" else " The next Python call starts fresh."
            self.notes.append("[harness] Python interpreter state was discarded." + next_call)
            self.meta["python_state"] = False
        if self.notes:
            self.append_note("\n".join(self.notes))
            self.notes = []

    def repair_tool_pairs(self) -> int:
        """Give tool calls left without a result (a crash mid-turn) an error result, so the next request is valid."""
        added = self.provider.pair_calls(self.items, NO_RESULT)
        if added:
            self.notes.append(f"[harness] {added} tool call(s) had no result because the agent process stopped "
                              "before they returned; each got an error result. Re-run them if still needed.")
            self.journal("tool_result_repair", added=added)
            self.save_transcript()
            self.save_meta()
        return added

    # ---- classifier refusals ------------------------------------------------------------------------------------- #
    def handle_refusal(self, resp: dict[str, Any]) -> str | None:
        """A response that a safety classifier stopped ends the turn: none of it is
        kept in the transcript or run, and the request is not retried or sent to another model. Returns what the
        person is told, or None when the response is not a refusal."""
        details = _providers.refusal_details(resp)
        if details is None:
            return None
        category = details.get("category") if isinstance(details, dict) else None
        self.journal("refusal", details=details, discarded_blocks=len(resp.get("output") or []))
        self.trace.note(self._req, "refusal", category=category, discarded_blocks=len(resp.get("output") or []))
        self.log(f"classifier refusal [{category or 'unknown'}] on {self.cfg['model']}: stopped")
        return ("the model's safety classifier declined this turn" + (f" ({category})" if category else "")
                + "; nothing from that response was kept or run")

    def save_transcript(self, good: bool = True, *, with_meta: bool = False) -> None:
        if hasattr(self, "provider"):
            self.items = _images.capture(self)
        self.meta["transcript_edit_pending"] = self.edited_pending
        if self.edited_pending and self._edit_tail:
            self.meta["transcript_edit_tail"] = self._edit_tail.copy()
        else:
            self.meta.pop("transcript_edit_tail", None)
        if not self.edited_pending:
            self.meta.pop("pending_compaction_items", None)
        self.meta["transcript_edit_tokens"] = self.context_est if self.edited_pending else None
        raw = json_bytes({"items": self.items})
        digest = sha(raw)
        if with_meta:
            # A continuation's status (or its removal on handoff) belongs to this exact transcript.
            self._stage_meta(digest)
        write_bytes(self.h / "transcript.json", raw)
        self.saved_bytes = len(raw)
        self.transcript_sha = digest
        self.saved_len = len(self.items)
        self.meta["transcript_sha"] = digest
        if with_meta:
            self._publish_meta()
        # An edited transcript becomes "last good" only once the API has accepted it; a crashed turn never does.
        if good and not self.edited_pending:
            shutil.copyfile(self.h / "transcript.json", self.state_dir / "transcript.last_good.json")

    def rollback_items(self, last_good: Path) -> list[dict[str, Any]]:
        """What a rejected edit goes back to: the last accepted transcript and the input added since the edit."""
        # A compaction knows where that input begins, notes included. After a hand edit only the input is known.
        boundary = self.meta.get("pending_compaction_items")
        added = self._edit_tail if boundary is None else self.items[boundary:]
        return json.loads(_osutil.read_text(last_good))["items"] + added

    def _checkpoint_accepted_edit(self) -> None:
        """The API accepted an edited transcript: a later edit, even in this response, goes back to it."""
        # transcript.json may already hold a newer edit. Input that isn't saved yet belongs to that edit's tail.
        write_json(self.state_dir / "transcript.last_good.json", {"items": self.items[:self.saved_len]})
        self.edited_pending = False
        # After a crash the edit still counts as pending. The checkpoint already has the input saved with it.
        self._edit_tail.clear()
        self.meta.pop("transcript_edit_tail", None)
        if "pending_compaction_items" in self.meta:
            self.meta["pending_compaction_items"] = self.saved_len
        self.save_meta()

    def _rewind(self, items: list[dict[str, Any]], tail: list[dict[str, Any]], request: dict[str, Any],
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Carry out context.rewind(): the shorter transcript, what this turn adds to it, and facts for the journal."""
        if not self.rewinds:
            raise ValueError("context.rewind() is not available in this session")
        if not any(request["ref"] in _context_edit.result_refs(item) for item in tail):
            raise ValueError(f"there is no result of {request['ref']}")     # it ended later, in the background
        arrived = {id(item) for item in tail}
        asked = [message for message in self.asked if id(message) not in arrived]
        tail = _context_edit.rewrite(tail, {}, {request["ref"]})
        if any(request["ref"] in _context_edit.result_refs(item) for item in tail):
            raise ValueError("the call that asked for the rewind failed")
        if not any(_compaction.calls_and_results(item)[0] for item in tail):
            tail = [item for item in tail if item.get("role") != "assistant"]   # what it said along with the call
        kept, repeated = _compaction.rewind(items, request["to"], asked)
        told = self.provider.user([{"type": "input_text",
                                    "text": _compaction.rewound_text(request, bool(repeated))}])
        return [*kept, told, *repeated], tail, {"rewound_to": request["to"], "notes_chars": len(request["notes"]),
                                                "kept_chars": len(request["kept"]),
                                                "archive": str(self._archive("rewind", self.items))}

    def load_transcript_if_edited(self, when: str = "before the call") -> None:
        """Adopt an edited transcript.json and keep the current turn's unsaved output, except calls retired by
        context.save(). An append-only image edit follows that output so it preserves the conversation prefix of
        reasoning already generated."""
        p = self.h / "transcript.json"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            return
        if sha(raw) == self.transcript_sha:
            return
        tail = self.items[self.saved_len:]
        try:
            items = self._transcript_items(raw)
            views = []
            staged = json.loads(raw) if when == "mid-turn" else None
            rewound: dict[str, Any] = {}
            if isinstance(staged, dict):
                if staged.get("_context_rewind"):
                    try:
                        items, tail, rewound = self._rewind(items, tail, staged["_context_rewind"])
                    except ValueError as exc:
                        self.notes.append(f"[harness] Nothing was rewound: {exc}.")
                        if (items == self.items[:self.saved_len]
                                and not (staged.get("_context_views") or staged.get("_context_editors"))):
                            self.transcript_sha = sha(raw)
                            return
                if staged.get("_context_editors"):
                    tail = _context_edit.rewrite(tail, {}, set(staged["_context_editors"]))
                for part in staged.get("_context_views", []):
                    label = _context_edit.image_label(part["_context_image"])
                    views.append(self.provider.user([{"type": "input_text", "text": label}, part]))
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"[harness] transcript.json was edited but could not be loaded ({exc}); the previous transcript is used.")
            self.transcript_sha = sha(raw)
            return
        before, bytes_before = self.saved_len, self.saved_bytes
        old = self.items[:before]
        extra = items[before:]
        append_view = (when == "mid-turn" and bool(extra) and items[:before] == old
                       and all(_image_message(item) for item in extra))
        if self.provider.name == _providers.RESPONSES:
            # The editing turn also reasoned against the original history. A view alone adds images
            # after that turn, leaving its prefix intact.
            prior_tail = self.items[before:] if append_view or old == items else None
            self.provider.strip_reasoning(items, keep_prefix_of=old)
            self.provider.strip_reasoning(tail, keep_prefix_of=prior_tail)
        # Keep all parallel results together before showing any of their images. The edit accounting
        # compares only the saved history, excluding this turn's calls and results as for direct edits.
        edited = items + views
        self.trace.edit(self.meta["turn"], when, old, edited)
        if not self.edited_pending:
            self._edit_tail = tail
        before_edit, self.items = self.items, (old + tail + extra if append_view else items + tail) + views
        self.asked = _compaction.same_messages(self.asked, before_edit, self.items)
        self.transcript_sha = sha(raw)
        if not append_view:
            # What the file now holds, so that a second edit before the next save takes only the items added after it.
            self.saved_len, self.saved_bytes = len(items), len(raw)
        self.meta.pop("pending_compaction_items", None)
        self.edited_pending = True
        self.meta["transcript_edits"] += 1
        kept = f"; the {len(tail)} items of the current turn were appended after them" if tail and not append_view else ""
        if not rewound:                     # else the message with its notes says so
            self.notes.append(f"[harness] loaded your edited transcript.json ({before} -> {len(items)} items{kept}).")
        # tokens: the context before the edit (the last request's real input, or the previous edit's estimate when
        # two edits come before the next request), and an estimate of the edited context until the next request
        t0 = self.context_est or int(self.meta.get("last_context_tokens") or 0)
        fixed = _compaction.estimate([self.prompt, self.tools]) if self.rewinds else 0
        t1, i0, i1 = estimate_tokens(t0, old, edited, fixed)
        self.context_est = t1
        self.meta["growth"] = {**grown_unknown(self.meta), **({"restart": True} if rewound else {})}
        # the model viewing images (adding them, as the prompt says to) rather than editing what it has seen
        if views and old == items:
            # Explicit views may repeat identical bytes or have more than VIEW_LABEL_CHARS of captions.
            viewed = [image_size(image_payload(v["content"][-1])) for v in views]
        else:
            viewed = viewed_images(old, edited) if when != "between turns" else None
        if not viewed:
            # Compare with the last request, not the previous edit: a second edit can undo a trim.
            trimmed = t1 is not None and t1 < self.meta["last_context_tokens"]
            self.trim_model = self.cfg.get("model") if trimmed else None
            self.trim_name = "rewind" if rewound else "trim"
        self.journal("transcript_edit", when=when, items_before=before, items_after=len(edited), tail=len(tail),
                     bytes_before=bytes_before, bytes_after=len(raw), tokens_before=t0 or None, tokens_after_est=t1,
                     images_before=i0, images_after=i1, viewed=viewed, **rewound)
        self.observe("transcript_edit", when=when, before=before, after=len(edited), bytes_before=bytes_before,
                     bytes_after=len(raw), tokens_before=t0 or None, tokens_after_est=t1, images_before=i0,
                     images_after=i1, viewed=viewed, rewound_to=rewound.get("rewound_to"))

    def staged_views(self, ref: str) -> list[str]:
        """The data: URLs of the snapshots that context.view() in call *ref* put in line for the next request."""
        try:
            raw = (self.h / "transcript.json").read_bytes()
            if b'"_context_views"' not in raw:      # don't parse a long transcript after every call
                return []
            return [part["image_url"] for part in json.loads(raw)["_context_views"]
                    if part["_context_image"]["ref"].startswith(ref + ".")]
        except (OSError, ValueError, KeyError, TypeError):
            return []       # load_transcript_if_edited() reports an unusable file

    def sync(self) -> bool:
        """Between turns: take up what another Freehand process did with this session since this one last saved it
        (the terminal and the browser both open on it). That process saved its transcript and, with it, its hash in
        meta.json; a person's edit of transcript.json leaves meta.json as it was, and is taken up as an edit."""
        self._follow_move()                 # whatever the transcript says: between two services of one API it can stay
        disk = self._read_meta()
        if not isinstance(disk, dict):
            return False
        # A billed summary can fail validation without changing a byte of the transcript. Don't reload
        # the transcript (or discard live Python) just to pick up a newer accounting checkpoint.
        if disk.get("model_calls", 0) > self.meta["model_calls"]:
            for key in ("model_calls", "input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens",
                        "reasoning_tokens", "cost_usd", "cost_known", "model_latency_s", "throttle_waits",
                        "throttle_wait_s"):
                if key in disk:
                    self.meta[key] = disk[key]
        theirs = disk.get("transcript_sha")
        if not theirs:
            return False
        if theirs == self.transcript_sha:
            # A rewind in another window can restore the same prefix but retire its pending status.
            self.meta.pop("pending_status_line", None)
            if "pending_status_line" in disk:
                self.meta["pending_status_line"] = disk["pending_status_line"]
            return False
        try:
            if sha((self.h / "transcript.json").read_bytes()) != theirs:
                return False
        except FileNotFoundError:
            return False
        self.load_state()
        return True

    @staticmethod
    def _service_of(cfg: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(cfg.get(k) for k in ("provider", "connection_id", "api_base", "api_key_env"))

    def _follow_move(self) -> None:
        """Another process may have moved the session to another service, and with it the transcript's format."""
        try:
            saved = read_json(self.h / "config.json", None)
        except (OSError, ValueError):
            return
        if (not isinstance(saved, dict) or self._service_of(saved) == self._service
                or saved.get("provider") not in _providers.PROVIDERS):
            return
        if hasattr(self.provider, "close"):
            self.provider.close()
        self.load_config()
        self.provider = _providers.get(self.cfg["provider"])
        self.load_prompt()
        self.request_ends = []
        self.edited_pending = False
        self.context_est = self.trim_model = None
        self._reset_websocket()

    def _stage_meta(self, digest: str) -> None:
        self.meta["elapsed_s"] = round(now() - self.meta["t0"], 1)
        write_json(self.state_dir / "meta.next.json", {**self.meta, "transcript_sha": digest})

    def _publish_meta(self) -> None:
        _osutil.replace(self.state_dir / "meta.next.json", self.state_dir / "meta.json")

    def save_meta(self) -> None:
        self._stage_meta(self.meta["transcript_sha"])
        self._publish_meta()

    def _read_meta(self) -> dict[str, Any] | None:
        # If a process died between the two renames, the transcript decides which generation won.
        staged = read_json(self.state_dir / "meta.next.json", None)
        if isinstance(staged, dict) and staged.get("transcript_sha"):
            try:
                if sha((self.h / "transcript.json").read_bytes()) == staged["transcript_sha"]:
                    return staged
            except FileNotFoundError:
                pass
        return read_json(self.state_dir / "meta.json", None)

    @staticmethod
    def _transcript_items(raw: bytes) -> list[dict[str, Any]]:
        data = json.loads(raw.decode("utf-8"))
        items = data["items"] if isinstance(data, dict) else data
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise ValueError("expected {\"items\": [ {...}, ... ]}")
        return items

    def _recover_turn(self) -> int:
        # A crash can leave an output on disk before the corresponding journal entry or counter update.
        last = 0
        for path in self.out_dir.iterdir():
            match = re.fullmatch(r"t([0-9]+)_c[0-9]+\.txt", path.name)
            if match:
                last = max(last, int(match[1]))
        journal = self.log_dir / "journal.jsonl"
        if journal.is_file():
            with journal.open("rb") as records:
                for line in records:
                    try:
                        record = json.loads(line)
                    except (ValueError, RecursionError):  # The last write may have been interrupted.
                        continue
                    if isinstance(record, dict) and type(record.get("turn")) is int:
                        last = max(last, record["turn"])
        return last

    def load_state(self) -> bool:
        """Resume after a restart. Returns True when a previous state existed."""
        self.close_python()
        meta = self._read_meta()
        if not isinstance(meta, dict):
            meta = {}
        self.meta.pop("pending_compaction_items", None)
        self.meta.pop("pending_status_line", None)
        self.meta.update(meta)
        if type(meta.get("turn")) is not int or meta["turn"] < 0:
            self.meta["turn"] = self._recover_turn()
        self.edited_pending = bool(self.meta.get("transcript_edit_pending"))
        self._edit_tail = list(meta.get("transcript_edit_tail", ())) if self.edited_pending else []
        self.context_est = meta.get("transcript_edit_tokens") if self.edited_pending else None
        self.trim_model = None
        p = self.h / "transcript.json"
        if not p.exists():
            return bool(meta)
        raw = _osutil.read_bytes(p)
        try:
            self.items = self._transcript_items(raw)
            self.transcript_sha = sha(raw)
        except (ValueError, KeyError):
            good = self.state_dir / "transcript.last_good.json"
            self.items = self._transcript_items(_osutil.read_bytes(good))
            self.transcript_sha = ""
        self.saved_len = len(self.items)
        # A crash can leave the conversation on disk before its counters. Missing spend isn't zero spend.
        if self.items and "cost_usd" not in meta:
            self.meta["cost_known"] = False
        return bool(meta or self.items)

    # ---- model ------------------------------------------------------------------------------------------------------ #
    def credentials(self, force_refresh: bool = False) -> tuple[str | None, str]:
        """The secret for the next call and which credential it is: "chatgpt", "google", "api_key" or "none", or that
        another program signs it: "copilot", "claude" (with the person's plan) or "claude_api"."""
        if self.provider.name == _providers.COPILOT:
            return None, "copilot"
        if self.provider.name == _providers.CLAUDE:
            return None, "claude_api" if self.cfg.get("claude_api_settings") is True else "claude"
        mode = str(self.cfg.get("auth") or "auto")
        if mode == "google":
            return _auth.google_token(force_refresh), "google"
        if plan_signs(self.cfg):
            return _auth.Store().access_token(force_refresh), "chatgpt"
        if mode in ("auto", "api_key"):
            key = _providers.request_key(_providers.key_env(self.cfg, self.provider))
            if key:
                return key, "api_key"
        return None, "none"

    def _retry_limit(self, key: str) -> int:
        value = self.cfg.get(key)
        default = DEFAULT_CONFIG[key]
        return min(100, max(0, int(default if value is None else value)))

    def _backoff(self, wait: float, reason: str, attempt: int, status: int | None = None, detail: str = "",
                 *, layer: str = "stream", max_retries: int | None = None) -> bool:
        # An explicitly configured legacy budget remains an additional cap on waits, not a request deadline.
        budget = self.cfg.get("retry_budget_s")
        if budget is not None and self._retry_waited + wait > float(budget):
            return False
        self.log(f"model call failed ({reason}); retrying in {wait:g}s ({layer} retry {attempt + 1})")
        self.observe("retry", reason=reason, status=status, wait_s=wait, attempt=attempt + 1,
                     detail=detail[:2000], layer=layer, max_retries=max_retries,
                     retry_at=time.time() + wait, waiting_for_network=layer == "connection")
        self._sleep(wait)
        self._retry_waited += wait
        if status == 429 or (status is not None and status >= 500):
            self.meta["throttle_waits"] += 1
            self.meta["throttle_wait_s"] += wait
        return True

    def _reset_websocket(self) -> None:
        self._ws_off = False
        self._ws_worked = False
        self._ws_retry_at: float | None = None

    @property
    def _ws_probing(self) -> bool:
        return not self._ws_off and self._ws_retry_at is not None

    def fallback_http(self, detail: str, exc: Exception | None = None, *, recoverable: bool = False) -> None:
        probing = self._ws_probing
        self._ws_off = True
        retry = recoverable and _providers.ws_continuation(self)
        self._ws_retry_at = time.monotonic() + WS_COOLDOWN_S if retry else None
        # A failed upgrade and the HTTP retry can share one request number and a successful outcome.
        if self._req is not None:
            network = _network_details(exc, self._network_trace) if exc else self._network_trace
            self.trace.note(self._req, "transport_fallback", network=network,
                            cooldown_s=WS_COOLDOWN_S if retry else None)
        # Don't repeat the notice during an outage unless the UI needs to clear partial output or a retry.
        if not probing or self._response_started or self._retry_waited:
            message = "Falling back from WebSockets to HTTPS transport."
            self.log(f"{message} {detail}")
            self.observe("transport_fallback", message=message, detail=detail[:2000])
        self._requested_at_ms = int(now() * 1000)  # The HTTP retry can reuse the WebSocket trace without sending().

    def _network_error(self, exc: BaseException) -> bool:
        # After a successful WebSocket send, recv failures already arrive as StreamInterrupted.
        # A timeout in local I/O (e.g. writing the trace) must not start another generation.
        if self._last_transport == "websocket" and self._response_started:
            return False
        return connection_failure(exc) or isinstance(exc, (
            urllib.error.URLError, TimeoutError, http.client.HTTPException, ssl.SSLError))

    def _send_once(self, token: str | None, kind: str) -> dict[str, Any]:
        t1 = now()
        self._req, self._summary = None, ""
        self._requested_at_ms: int | None = None
        self._pending_summaries = []
        self._response_started = False
        self._last_transport = "http"
        self._network_trace: dict[str, Any] = {}
        try:
            out = self.provider.send(self._summary_request or self, token, kind)
        except BaseException as exc:
            network = (isinstance(exc, StreamInterrupted)
                       or isinstance(exc, NETWORK_ERRORS) and self._network_error(exc))
            diagnostics = {}
            if isinstance(exc, StreamFailure):
                info = exc.details
                info["transport"] = self._network_trace.get("transport", self._last_transport)
                if self._last_transport == "websocket":
                    info["incremental"] = exc.incremental
                if "request_id" in self._network_trace:
                    info["request_id"] = self._network_trace["request_id"]
                diagnostics["provider_error"] = info
            elif network:
                diagnostics["network"] = _network_details(exc, self._network_trace)
            self._outcome(False, latency_s=round(now() - t1, 3), error_type=type(exc).__name__,
                          status=getattr(exc, "status", None), code=getattr(exc, "code", None),
                          error=str(getattr(exc, "body", None) or exc), **diagnostics)
            raise
        out["_latency_s"] = now() - t1
        if self._last_transport != "websocket":  # A steered chain reports each response as it finishes.
            usage = out.get("usage") or {}
            missing = usage.pop("_unreported", ())
            self.observe_usage(usage, self._requested_at_ms, missing)
        self._outcome(True, latency_s=round(out["_latency_s"], 3), status=out.get("status"),
                      output=out.get("output"), usage=out.get("usage"),
                      **{k: out[k] for k in ("incomplete_details", "refusal", "stop_reason") if out.get(k)})
        for summary in self._pending_summaries:
            self.journal("reasoning", text=summary)
        self._pending_summaries = []
        return out

    def _send_request(self, token: str | None, kind: str) -> dict[str, Any]:
        limit = self._retry_limit("request_max_retries")
        for attempt in range(limit + 1):
            self._check_cancel()
            try:
                return self._send_once(token, kind)
            except _providers.HTTPStatusError as exc:
                err = ModelError(exc.status, exc.body)
                # Some servers (Apple's `fm serve`) report an overflow as a 5xx; resending cannot make it fit.
                if (exc.final or exc.status < 500 or err.code in NON_RETRYABLE_CODES or _compaction.overflow(err)
                        or attempt == limit):
                    raise
                wait = exc.retry_after if exc.retry_after is not None else retry_delay(attempt)
                if not self._backoff(wait, f"HTTP {exc.status}", attempt, exc.status, error_detail(exc.body),
                                     layer="request", max_retries=limit):
                    raise self._gave_up(err) from None
            except NETWORK_ERRORS as exc:
                self._check_cancel()
                if not self._network_error(exc):
                    raise
                cause = getattr(exc, "reason", exc)
                if isinstance(cause, ssl.SSLCertVerificationError):
                    raise ModelError(0, _connection_problem(exc)) from None
                if self._response_started:
                    raise StreamInterrupted(_connection_problem(exc)) from None
                local = refused_here(exc, self.cfg.get("api_base"))
                if local and attempt >= LOCAL_REFUSED_TRIES - 1:
                    raise self._gave_up(exc, local=True) from None
                if attempt == limit:
                    raise
                if not self._backoff(retry_delay(attempt), _connection_problem(exc), attempt,
                                     layer="request", max_retries=min(limit, 2) if local else limit):
                    raise self._gave_up(exc) from None
        raise AssertionError("request retry loop exhausted")

    def _gave_up(self, last: Exception | None, local: bool = False) -> ModelError:
        waited = f"after retrying for {self._retry_waited:.0f}s"
        if isinstance(last, ModelError):
            err = last
        elif local:
            from urllib.parse import urlparse
            where = urlparse(str(self.cfg.get("api_base") or ""))
            err = ModelError(0, f"nothing is listening at {where.netloc or where.path} (the connection was refused). "
                                "That address is on this machine: start the server there (a gateway such as LiteLLM, "
                                "or Ollama), or point api_base at the right port. Not retried for longer, because "
                                "waiting does not start a server")
        else:
            err = ModelError(0, _connection_problem(last))
        err.retried_s = self._retry_waited
        if err.provider_error is not None:
            self.log(f"model call failed: {self.failure_text(err)}")
        else:
            self.log(f"model call failed {waited}: {err}")
        return err

    def failure_text(self, exc: ModelError) -> str:
        """A failed model call in words the person can act on: who answered, what it means, the service's own
        message, and what to do; the raw body stays in the call trace."""
        from urllib.parse import urlparse
        host = urlparse(str(self.cfg.get("api_base") or "")).hostname or "the service"
        detail = exc.provider_detail
        if detail is None:
            detail = error_detail(exc.body, message_only=exc.provider_error is not None) if exc.status else exc.body
        # a sentence ends with a full stop, unless it ends with a link, which the stop would break when clicked
        detail = detail if detail.endswith((".", "!", "?")) or re.search(r"https?://\S+$", detail) else detail + "."
        chatgpt = self.meta.get("auth") == "chatgpt"
        env = _providers.key_env(self.cfg, self.provider)
        retried = f", still after retrying for {exc.retried_s:.0f}s" if exc.retried_s else ""
        status = exc.status
        if self.provider.name == _providers.CLAUDE:         # Claude Code's own words, or claude.py's
            advise = status == 401 and "`claude`" not in detail
            return detail + (" Run `claude` in a terminal to sign in again." if advise else "")
        if status == 0:
            return f"No answer from {host}{retried}: {detail}"
        context = _provider_context(exc.provider_error, self._req)
        if exc.code == "invalid_prompt":
            return f"{host} rejected the prompt (invalid_prompt): {detail}{context}"
        if status == 401 and self.provider.name == _providers.COPILOT:
            return "GitHub Copilot sign-in was not accepted. Run `freehand login copilot` to sign in again."
        if status == 401:
            if not chatgpt and not env:
                # nothing was sent to refuse: the provider's own key stays with the provider's own address
                return (f"{host} asked for an API key and none was sent (HTTP 401): {detail} Name the variable that "
                        'holds the key for this address with --api-key-env (or "api_key_env" in config.json).')
            fix = (f"Run {self.login_hint} to sign in again." if chatgpt else
                   f"Check the key in ${env}, or save a new one with {self.login_hint}.")
            return f"{host} did not accept the {'ChatGPT sign-in' if chatgpt else 'API key'} (HTTP 401): {detail} {fix}"
        if status == 402 or exc.code == "insufficient_quota":
            http = f" (HTTP {status})" if exc.provider_error is None else ""
            return f"{host} says the account has no credit or quota left{http}: {detail}{context}"
        if status == 403:
            return f"{host} refused the request (HTTP 403): {detail}"
        if status == 404:
            return (f"{host} does not know the model {self.cfg.get('model')!s} or the address (HTTP 404): {detail} "
                    "Pick another model with /model, or check api_base.")
        if status == 413:
            return f"The request is too large for {host} (HTTP 413): {detail}"
        if status == 429:
            return f"{host} is limiting requests from this account (HTTP 429){retried}: {detail}{context}"
        if status >= 500:
            return f"{host} is failing (HTTP {status}){retried}: {detail}"
        if status == 200 and exc.provider_error is not None:
            return _provider_failure_text(host, exc.provider_error, detail, exc.retried_s, context)
        if status == 200:
            return f"{host} sent a reply that could not be read{retried}: {detail}"
        return f"{host} answered HTTP {status}: {detail}"

    def call_model(self) -> dict[str, Any]:
        # Only a new foreground call can try WebSockets again, never a nested HTTP retry or a summary.
        if (self._ws_retry_at is None or self._summary_request or time.monotonic() < self._ws_retry_at
                or not _providers.ws_continuation(self) or not self.provider.steerable(self, ignore_fallback=True)):
            return self._call_model()
        self._check_cancel()
        self._ws_retry_at = time.monotonic() + WS_COOLDOWN_S
        self._ws_off = False
        try:
            return self._call_model()
        finally:
            # Only a WebSocket result or an explicit refusal clears the deadline. Even cancellation
            # or a terminal error must not leave WebSockets enabled for the next call.
            if self._ws_retry_at is not None:
                self._ws_off = True

    def _call_model(self) -> dict[str, Any]:
        persistent = self.cfg.get("reasoning_effort") == "persistent"
        if persistent and not supports_persistent(self.cfg):
            raise ModelError(0, PERSISTENT_UNAVAILABLE)
        force_refresh = refreshed = False
        unreadable = retries = connection_retries = 0
        limit = self._retry_limit("stream_max_retries")
        self._retry_waited = 0.0
        last: Exception | None = None
        while True:
            self._check_cancel()
            retry_after, status, detail = None, None, ""
            try:
                token, kind = self.credentials(force_refresh)
                if persistent and kind != "api_key":
                    raise ModelError(0, PERSISTENT_UNAVAILABLE)
            except _auth.NeedLogin:
                raise
            except _auth.AuthError as exc:
                self._check_cancel()
                if retries >= limit or not self._backoff(retry_delay(retries), f"sign-in refresh: {exc}", retries,
                                                         max_retries=limit):
                    raise self._gave_up(exc) from None
                retries += 1
                continue
            force_refresh = False
            self.meta["auth"] = kind
            try:
                return self._send_request(token, kind)
            except json.JSONDecodeError as exc:
                self._check_cancel()
                unreadable += 1
                last = ModelError(200, f"the API returned a response that could not be parsed ({exc})")
                if unreadable > 1:
                    raise last from None
                reason, status = "the response could not be read", 200
                if self._ws_probing and self._response_started and retries < limit:
                    # Spend the existing parse retry on the working transport, not another probe.
                    self.fallback_http(reason, recoverable=True)
            except _providers.HTTPStatusError as exc:
                self._check_cancel()
                last = ModelError(exc.status, exc.body)
                if exc.status == 401 and kind in ("chatgpt", "google") and not refreshed:
                    refreshed = force_refresh = True
                    continue
                if exc.final or last.code in NON_RETRYABLE_CODES:
                    raise last from None
                # HTTP 5xx has already used its request retries. Only server advice permits another batch.
                rate_limit = last.code in ("rate_limit_exceeded", "rate_limit_error")
                if not (exc.status in (408, 409) or (exc.status == 429 and rate_limit)
                        or (exc.status == 429 or exc.status >= 500) and exc.retry_after is not None):
                    raise self._gave_up(last) from None
                retry_after, status = exc.retry_after, exc.status
                reason, detail = f"HTTP {status}", error_detail(exc.body)
            except StreamFailure as exc:
                self._check_cancel()
                last = ModelError(429 if exc.code == USAGE_LIMIT_CODE else 200, exc.body, incremental=exc.incremental)
                last.provider_error = exc.details
                last.provider_detail = error_detail(exc.body, message_only=True, outer_message=exc.outer_message)
                if (exc.code in NON_RETRYABLE_CODES or last.rejects_image() or _compaction.overflow(last)
                        or (self.edited_pending and last.rejects_transcript_edit())):
                    raise last from None
                retry_after = exc.retry_after
                if exc.code in ("server_overloaded", "policy_capacity_unavailable") and retry_after is None:
                    raise last from None
                status, reason = last.status, "the stream failed"
                if exc.details.get("code"):
                    reason += f" ({exc.details['code']})"
                detail = last.provider_detail
            except StreamInterrupted as exc:
                self._check_cancel()
                last, reason = exc, _connection_problem(exc)
                detail = str(exc)
            except Cancelled:
                raise
            except NETWORK_ERRORS as exc:
                self._check_cancel()
                last, reason = exc, _connection_problem(exc)
                if refused_here(exc, self.cfg.get("api_base")):
                    raise self._gave_up(exc, local=True) from None
                if not self._network_error(exc):
                    raise
                # Timeouts have a bounded stream budget; a lost network can recover without a new user turn.
                if connection_failure(exc) and self.cfg.get("unbounded_connection_retries", True):
                    wait = min(CONNECTION_RETRY_DELAY_S * 2 ** min(connection_retries, 4), 60.0)
                    if not self._backoff(wait, reason, connection_retries, detail=reason, layer="connection"):
                        break
                    connection_retries += 1
                    continue
            except Exception:
                self._check_cancel()
                raise
            self._check_cancel()
            # A protocol violation rules out this transport, even when it happens during a recovery probe.
            protocol_error = isinstance(last, _providers.StreamProtocolError)
            if retries >= limit or protocol_error or (self._ws_probing and isinstance(last, StreamInterrupted)):
                if self._last_transport == "websocket" and not self._ws_off:
                    if retry_after is not None:
                        if not self._backoff(retry_after, reason, retries, status, detail, max_retries=limit):
                            break
                    self.fallback_http(detail or reason, recoverable=self._ws_probing and not protocol_error)
                    if retries >= limit:
                        retries = 0
                    continue
                break
            wait = retry_after if retry_after is not None else retry_delay(retries)
            if not self._backoff(wait, reason, retries, status, detail, max_retries=limit):
                break
            retries += 1
        raise self._gave_up(last)

    def sending(self, body: dict[str, Any], key: str, cache_points: list[int] | None = None) -> None:
        """Record the full request before any WebSocket continuation; `key` names its item list, and
        `cache_points` the items sent with a prompt-cache breakpoint on their last block (Claude)."""
        self._req = self.trace.request(body, key, self.meta["turn"], cache_points)
        self._requested_at_ms = int(now() * 1000)

    def _outcome(self, ok: bool, **fields: Any) -> None:
        if self._req is not None:
            self.trace.response(self._req, ok, **fields)

    def observe_usage(self, usage: dict[str, Any], requested_at_ms: int | None, missing: Collection[str] = ()) -> None:
        # A summary request counts toward billing, but doesn't measure the conversation's context.
        if usage.get("last_request"):
            usage = usage["last_request"]
            missing = usage.get("_unreported", ())
        if self._compacting or usage.get("input_tokens") is None or "input_tokens" in missing:
            return
        details = usage.get("input_tokens_details") or {}
        self.observe("model_usage", input_tokens=usage["input_tokens"], requested_at_ms=requested_at_ms,
                     cached_tokens=None if "cached_tokens" in missing else details.get("cached_tokens"),
                     cache_write_tokens=None if "cache_write_tokens" in missing else details.get("cache_write_tokens"))

    def _rates(self, inp: int) -> dict[str, Any]:
        pr = self.pricing or {}
        return pr["long"] if pr.get("long") and inp > int(pr.get("long_above") or LONG_CONTEXT_ABOVE) else pr

    def account(self, resp: dict[str, Any], *, keepalive: bool = False) -> None:
        u = resp.get("usage") or {}
        inp = int(u.get("input_tokens") or 0)
        cached = int(((u.get("input_tokens_details") or {}).get("cached_tokens")) or 0)
        written = int(((u.get("input_tokens_details") or {}).get("cache_write_tokens")) or 0)
        out = int(u.get("output_tokens") or 0)
        reasoning = int(((u.get("output_tokens_details") or {}).get("reasoning_tokens")) or 0)
        priced = str(self.cfg.get("model"))
        pr = self.pricing
        m = self.meta
        reported_cost = u.get("cost_usd")
        if pr:
            cost = sum(request_cost(pr, each) for each in u.get("requests") or [u])
            has_cost = True
        elif isinstance(reported_cost, (int, float)):
            cost = float(reported_cost)
            has_cost = True
        else:
            cost = 0.0
            has_cost = False
            m["cost_known"] = False
        m["input_tokens"] += inp
        m["cached_tokens"] += cached
        m["cache_write_tokens"] = m.get("cache_write_tokens", 0) + written
        m["output_tokens"] += out
        m["reasoning_tokens"] += reasoning
        m["cost_usd"] = round(m["cost_usd"] + cost, 6)
        if keepalive:
            # Even a partial rewrite can cost more than many reads. Don't pay for another one.
            hit = cached >= self._last_cache_tokens and not written and not out
            if not hit:
                self._last_wire = None
            m["cache_keepalives"] = m.get("cache_keepalives", 0) + 1
            m["cache_keepalive_cost_usd"] = round(m.get("cache_keepalive_cost_usd", 0.0) + cost, 6)
            self.journal("cache_keepalive", ok=True, hit=hit, input_tokens=inp, cached_tokens=cached,
                         cache_write_tokens=written, output_tokens=out, cost_usd=round(cost, 6) if has_cost else None)
            return
        m["model_calls"] += 1
        context = resp.get("_provider_context_tokens") if self.cfg.get("provider") == _providers.COPILOT else None
        if type(context) is not int or context <= 0:
            context = int((u.get("last_request") or u).get("input_tokens") or 0)    # one call can be several requests
        if not self._compacting:
            self.trim_report = ""
            if self.trim_model == priced and inp:
                # Both requests include more than the edited text. Report their net change, not a cost of editing.
                delta = context - m["last_context_tokens"]
                sign = "−" if delta < 0 else "+"
                self.trim_report = (f" | after {self.trim_name}: context {sign}{abs(delta):,} net; "
                                    f"{max(inp - cached, 0):,} uncached this call")
            self.trim_model = None
            if context:
                self._measure_growth(context)
        m["last_context_tokens"] = context
        self.context_est = None
        m["model_latency_s"] = round(m["model_latency_s"] + float(resp.get("_latency_s") or 0), 1)
        self.journal("model_call", request=self._req, model=resp.get("model"), request_model=priced,
                     **({"purpose": "compaction"} if self._compacting else {}),
                     status=resp.get("status"), input_tokens=inp, cached_tokens=cached,
                     cache_write_tokens=written,
                     output_tokens=out, reasoning_tokens=reasoning, cost_usd=round(cost, 6) if has_cost else None,
                     latency_s=round(float(resp.get("_latency_s") or 0), 1), incomplete=resp.get("incomplete_details"))

    def _budget_stop(self) -> str | None:
        limit = self.cfg.get("max_cost_usd")
        if limit is None:
            return None
        if not self.meta.get("cost_known", True):
            return (f"Cannot enforce max_cost_usd={limit}: past spending is unknown. "
                    "Start a new session with known pricing (pricing_per_token) and a remaining budget. "
                    "Setting prices now cannot recover past costs.")
        if self.meta["cost_usd"] >= float(limit):
            return f"max_cost_usd={limit} reached"
        return None

    def _measure_growth(self, context: int) -> None:
        """How much the context has grown since the start or the model's last rewind, for the question whether to
        rewind. A context that is smaller than it was then (the person went back, a summary) starts the count again."""
        growth, turn = self.meta.get("growth") or {}, self.meta["turn"]
        if "from" not in growth or growth["restart"] or context < growth["from"]:
            growth = {"from": context, "since": turn}
        tokens = context - growth["from"]
        # A context that shrinks a little and grows again is not asked about again.
        every = _context_edit.REWIND_QUESTION_TOKENS
        asked = {kind: min(growth.get(kind, 0), (tokens + every // 2) // every)
                 for kind in _context_edit.REWIND_QUESTIONS}
        self.meta["growth"] = {**growth, **asked, "restart": False, "tokens": tokens, "turns": turn - growth["since"]}

    def _rewind_question(self, kind: str) -> str:
        """The question whether to rewind, once for every so many tokens and each of its two places, or ""."""
        growth = self.meta.get("growth") or {}
        due = growth.get("tokens", 0) // _context_edit.REWIND_QUESTION_TOKENS
        if not self.rewinds or "context.rewind(" not in self.prompt or due <= growth.get(kind, 0):
            return ""
        self.meta["growth"] = {**growth, kind: due}
        return _context_edit.REWIND_QUESTIONS[kind].format(**growth)

    def _archive(self, kind: str, items: list[dict[str, Any]]) -> Path:
        """Keep a transcript that is about to be cut, so that the person can go back to a message in it."""
        path = self.out_dir / f"{kind}-{self.meta['turn']:04d}-{uuid.uuid4().hex[:8]}.json"
        write_json(path, {"items": items, "provider": self.provider.name})
        return path

    def compaction_event(self, kind: str, **fields: Any) -> None:
        self.journal(kind, **fields)
        self.observe(kind, **fields)

    def compact(self, focus: str = "", *, clear_cancel: bool = True) -> bool:
        """An explicit, between-turn edit, not a user message or a continuation of the task."""
        with self.between_turns():
            if clear_cancel:
                self.reset_cancel()
            self._check_cancel()
            self.load_transcript_if_edited(when="between turns")
            return self.compact_context(focus=focus)

    def compact_context(self, *, force: bool = False, focus: str | None = None) -> bool:
        opts = _compaction.settings(self.cfg)
        before = _compaction.context_tokens(self)
        manual = focus is not None
        if focus is not None:
            starts = _compaction.boundaries(self.items)
            if not starts:
                self.compaction_event("compaction_failed", error="no complete messages to compact")
                return False
            # Without rolling summaries there may be no usage checkpoint; don't ignore measured input.
            before = max(before, self.context_est or self.meta["last_context_tokens"])
            reason, summary_key = "manual", None
            tasks = [(_compaction.manual_prompt(self.items, starts, self.provider, focus), False)]
        else:
            # With rolling summaries off, only the last-resort window edge applies.
            limit = _compaction.threshold(self.cfg, opts if opts["enabled"] else {**opts, "threshold_tokens": None})
            if not force and (limit is None or before <= limit):
                return False
            prepared = _compaction.prepare(self.items, opts["keep_recent_tokens"])
            if prepared is None:
                return False
            reason = "overflow" if force else "threshold" if opts["enabled"] else "fallback"
            # A follow-up may change the retained tail without changing the paid summary request at all.
            summary_key = _compaction.fingerprint([self.provider.name, self.cfg.get("model"), self.cfg.get("api_base"),
                                                   prepared["previous"], prepared["history"], prepared["prefix"]])
            if summary_key == self.meta.get("rejected_compaction"):
                return False
            kept = prepared["kept"]
            tasks = []
            if prepared["history"] or prepared["previous"]:
                tasks.append((_compaction.prompt(prepared["history"], self.provider, prepared["previous"]), False))
            if prepared["prefix"]:
                tasks.append((_compaction.prompt(prepared["prefix"], self.provider, split=True), True))
        self._check_cancel()
        original, original_cfg = self.items, self.cfg
        last_context, context_est = self.meta["last_context_tokens"], self.context_est
        original_sha = self.transcript_sha
        self.observe("compaction_start", tokens_before=before, reason=reason)
        summary = ""
        try:
            self._compacting = True
            request = self._summary_request = _compaction.SummaryRequest(self, manual=manual)
            parts = []
            for content, split in tasks:
                # A split summary can have spent the budget on its first part.
                if stop := self._budget_stop():
                    raise ValueError(stop)
                question = self.provider.user([{"type": "input_text", "text": content}])
                request.items = [*original, question] if manual else [question]
                cap = int(original_cfg.get("max_output_tokens") or 16384)
                window = original_cfg.get("context_window")
                if window:
                    prefix = before if manual else _compaction.estimate(request.prompt)
                    cap = min(cap, int(window) - prefix - _compaction.estimate(question) - 1024)
                if cap < 256:
                    raise ValueError("not enough context space to generate a summary")
                extra = dict(original_cfg.get("request_extra") or {})
                for key in ("tools", "tool_choice", "parallel_tool_calls", "messages", "input", "system",
                            "instructions", "max_tokens", "max_completion_tokens", "max_output_tokens",
                            "response_format", "text"):
                    extra.pop(key, None)
                request.cfg = {**original_cfg, "mid_turn_steering": "off", "status_line": False,
                               "request_extra": extra}
                if self.provider.name != _providers.COPILOT:
                    request.cfg["max_output_tokens"] = cap
                if not manual:
                    request.cfg["parallel_tool_calls"] = True
                resp = self.call_model()
                self.account(resp)
                self.meta["last_context_tokens"], self.context_est = last_context, context_est
                _, calls, reply = self.provider.digest(resp, False)
                if (resp.get("status") != "completed" or calls or not reply.strip()
                        or resp.get("refusal") or resp.get("stop_reason") == "refusal"
                        or any(p.get("type") == "refusal" for item in resp.get("output") or []
                               if isinstance(item, dict) for p in item.get("content") or []
                               if isinstance(p, dict))):
                    raise ValueError("the summary was empty, incomplete, refused, or contained tool calls")
                parts.append(("## Current Task (Early Messages)\n" if split else "") + reply.strip())
            summary = "\n\n".join(parts)
            if manual:
                summary, kept = _compaction.manual_edit(original, starts, summary)
        except Cancelled:
            raise
        except (ModelError, _auth.NeedLogin, ValueError, OSError) as exc:
            # Keep the error out of model context; the person's original history remains authoritative.
            error = self.failure_text(exc) if isinstance(exc, ModelError) else str(exc)
            self.compaction_event("compaction_failed", error=error)
            return False
        finally:
            self._compacting = False
            self._summary_request = None
            self.meta["last_context_tokens"], self.context_est = last_context, context_est
            self.save_meta()
        self._check_cancel()
        # A recovery can replace content or remove fields in place. Keep the rollback history untouched.
        kept = [item.copy() for item in kept]
        if self.provider.name in (_providers.ANTHROPIC, _providers.RESPONSES):
            # Signed thinking and encrypted reasoning belong to the prefix the summary replaced.
            self.provider.strip_reasoning(kept)
        replacement = [self.provider.user([{"type": "input_text", "text":
                                           _compaction.PREFIX + summary + _compaction.SUFFIX}]), *kept]
        if original_cfg.get("reasoning_effort") == "persistent":
            deadline = latest_deadline(original)
            if deadline and deadline not in kept:
                replacement.insert(1, deadline)
        if not summary or _compaction.estimate(replacement) >= _compaction.estimate(original):
            self.compaction_event("compaction_failed", error="the summary would not reduce the context")
            return False
        # A concurrent transcript edit must win over the summary of the old version.
        self.load_transcript_if_edited()
        if self.transcript_sha != original_sha:
            self.compaction_event("compaction_failed", error="the transcript changed while summarizing; kept the edit")
            return False
        archive = self._archive("compaction", original)
        # Archiving can take time. A cancellation before the commit wins; never notify listeners under
        # the cancellation lock, as a listener can itself interrupt the agent.
        with self._cancel_lock:
            if self._cancel.is_set():
                archive.unlink(missing_ok=True)
                raise Cancelled()
            last_good = self.state_dir / "transcript.last_good.json"
            if self.edited_pending and last_good.is_file():
                # This replaces an edit the API has not accepted yet. Input sent since that edit must survive a revert.
                write_json(last_good, {"items": self.rollback_items(last_good)})
                self._edit_tail = []
            self.trace.edit(self.meta["turn"], "compaction", original, replacement)
            self._summary_key = summary_key
            self.items = replacement
            self.request_ends = []
            self.meta.pop("compaction_usage", None)
            self.context_est = _compaction.context_tokens(self)
            self.meta["growth"] = grown_unknown(self.meta)
            self.edited_pending = True
            self.meta["pending_compaction_items"] = len(replacement)
            self.trim_model = None               # the summary replaced the edit
            self.save_transcript()
            self.save_meta()
        self.compaction_event("compaction", tokens_before=before, estimated_tokens_after=self.context_est,
                              old_items=len(original), new_items=len(replacement), archive=str(archive),
                              reason=reason, fallback=not manual and not opts["enabled"])
        return True

    # ---- tools ------------------------------------------------------------------------------------------------------ #
    def tool_ref(self, k: int) -> str:
        return f"{self.meta['turn']}.{k}"

    def out_path(self, k: int) -> Path:
        return self.out_dir / f"t{self.meta['turn']:03d}_c{k}.txt"

    def close_python(self) -> None:
        with self._cancel_lock:
            worker, self._python = self._python, None
        if worker is not None:
            worker.close()
            if worker.proc.returncode != 0 and _python_repl.lifetime(self.cfg["python_repl"]) == "stateful":
                with contextlib.suppress(OSError):
                    self.log(f"Python shutdown ended with status {worker.proc.returncode}; writes may be incomplete")

    def _run_python(self, args: dict[str, Any], outfile: Path, cwd: str, env: dict[str, str],
                    timeout: int, report: dict[str, Any]) -> _python_repl.Result:
        self._check_cancel()  # A slow policy hook can be cancelled without disturbing the live namespace.
        mode = self.cfg["python_repl"]
        persistent = _python_repl.lifetime(mode) == "stateful"
        helpers = _python_repl.python_only(mode) or self.file_tools
        if args.get("reset") or not persistent:
            self.close_python()
        existing = self._python
        worker = existing or _python_repl.Worker(cwd, env, outfile, helpers, persistent and helpers)
        try:
            with self._cancel_lock:
                self._check_cancel()
                self._python = worker
                self._proc = worker.proc
        except BaseException:
            if existing is None:  # cancellation during spawn, before the agent took ownership
                worker.close()
            raise
        self.meta["python_state"] = persistent
        try:
            try:
                result = worker.execute(args["code"], outfile, timeout, final=not persistent,
                                        ref=env["FREEHAND_TOOL_REF"], report=report)
            finally:
                with self._cancel_lock:
                    self._proc = None
            self._check_cancel()
        except BaseException:
            self.close_python()
            raise
        if not persistent or result.timed_out or result.crashed:
            self.close_python()
            self.meta["python_state"] = False
        return result

    def _run_bash(self, shell: str, cmd: str, outfile: Path, cwd: str, env: dict[str, str],
                  timeout: int) -> tuple[int, bool]:
        with open(outfile, "wb") as f:
            f.write(f"$ {cmd}\n".encode())
            f.flush()
            env = _osutil.bash_env(env)
            argv = _osutil.bash_argv(shell, cmd, env)
            p = _osutil.popen(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, env=env)
            with self._cancel_lock:
                self._proc = p
                cancelled = self._cancel.is_set()
            if cancelled:
                _osutil.kill_tree(p)
            killed = False
            try:
                rc = self._wait_command(p, timeout)
            except KeyboardInterrupt:          # the person interrupted: the command's own session never sees Ctrl-C
                _osutil.kill_tree(p)
                p.wait()
                raise
            except subprocess.TimeoutExpired:
                killed = True
                _osutil.kill_tree(p)
                rc = p.wait()
            finally:
                with self._cancel_lock:
                    self._proc = None
        return rc, killed

    def tool_bash(self, args: dict[str, Any], k: int) -> str:
        if _python_repl.python_only(self.cfg["python_repl"]):
            return "unknown tool bash"
        return self._command("bash", args, k)

    def tool_python(self, args: dict[str, Any], k: int, report: dict[str, Any] | None = None) -> str:
        if _python_repl.lifetime(self.cfg["python_repl"]) == "off":
            return "unknown tool python"
        if report is None:
            try:
                return self.tool_python(args, k, {})
            finally:
                self._interrupts.release()
        started = now()
        details: dict[str, Any] = {}
        try:
            result = self._command("python", args, k, details)
        except (Cancelled, KeyboardInterrupt):
            # Keep confirmed edits and visible output for the interfaces. Only interrupted() pairs the
            # unfinished tool call in the model transcript, with its usual interruption notice.
            self._interrupts.hold()  # another Ctrl+C must not separate the record from the display
            text = ""
            if "output" in details:  # no new log before the snapshot gate or the command policy hook
                with contextlib.suppress(OSError):
                    text, details["output_bytes"] = self._command_output(Path(details["output"]), "# python\n")
            self.journal("tool_result", tool="python", interrupted=True, ok=False, duration_s=round(now() - started, 1),
                         **details)
            shown = (text.rstrip("\n") + "\n" if text else "") + "[stopped]"
            self.observe("tool_end", name="python", args=args, result=shown, interrupted=True, **details)
            raise
        report.update({key: details[key] for key in ("edits", "edits_truncated") if key in details})
        return result

    def _wait_for_snapshot(self) -> None:
        gate = self.tools_gate
        while gate is not None and not gate.wait(0.2):   # no command before the snapshot it could be undone to
            self._check_cancel()
        self._check_cancel()

    def _post_hook(self, cmd: str, rc: int, duration: float) -> None:
        if self.post_bash_hook:
            try:
                self.post_bash_hook(cmd, rc, duration)
            except Exception:  # noqa: BLE001
                pass

    def tool_file(self, name: str, args: dict[str, Any], k: int) -> str:
        if name not in _filetools.NAMES or not self.file_tools or _python_repl.python_only(self.cfg["python_repl"]):
            return f"unknown tool {name}"
        self._wait_for_snapshot()
        cmd = shlex.join([name, json.dumps(args, ensure_ascii=False)])
        blocked = self.pre_bash_hook(cmd) if self.pre_bash_hook else None
        self._check_cancel()
        started = now()
        files: tuple[str, ...] = ()
        if blocked:
            text, rc = f"{name}: blocked by hook: {blocked}", 1
        else:
            try:
                changes = _filetools.run(name, args, Path(self.cfg.get("workdir") or "/app"), self._check_cancel)
                text, files, rc = changes.diff, changes.files, 0
            except (ValueError, OSError) as exc:
                text, rc = f"{name}: {type(exc).__name__}: {exc}", 1
        duration = now() - started
        if not blocked:
            self._post_hook(cmd, rc, duration)
        outfile = self.out_path(k)
        outfile.write_bytes(text.encode("utf-8"))
        self.meta["patches"] += int(bool(files))
        details = {"exit_code": rc, "duration_s": round(duration, 1), "files": files, "ok": not rc}
        self.journal("tool_result", tool=name, chars=len(text), output=str(outfile), **details)
        self._check_cancel()
        shown = truncate_middle(text, int(self.cfg.get("tool_output_max_chars") or 40000), str(outfile))
        return shown + "\n" + command_tail(details)

    @staticmethod
    def _command_output(outfile: Path, prefix: str) -> tuple[str, int]:
        size = outfile.stat().st_size
        with open(outfile, "rb") as f:
            if size <= 4_000_000:
                raw = f.read(size)
            else:
                omitted = f"\n…[{size - 4_000_000} bytes omitted here; full output: {outfile}]…\n"
                raw = f.read(2_000_000) + omitted.encode()
                f.seek(size - 2_000_000)
                raw += f.read(2_000_000)
        text = raw.decode("utf-8", errors="replace")
        text = text[len(prefix):] if text.startswith(prefix) else text
        return text, size

    def _command(self, name: str, args: dict[str, Any], k: int, report: dict[str, Any] | None = None) -> str:
        self._wait_for_snapshot()
        raw_timeout = args.get("timeout_s") if args.get("timeout_s") is not None else (
            self.cfg.get("bash_timeout_s") or 120)
        try:
            timeout = int(float(raw_timeout))
        except (TypeError, ValueError, OverflowError):
            return (f"{name}: timeout_s must be a number of seconds, got {json.dumps(raw_timeout)[:200]}; "
                    "the command was not run")
        if timeout < 1 or timeout > 86400:
            return f"{name}: timeout_s must be between 1 and 86400 seconds, got {timeout}; the command was not run"
        cwd = self.cfg.get("workdir") or "/app"
        Path(cwd).mkdir(parents=True, exist_ok=True)
        outfile = self.out_path(k)
        env = _shellenv.filter_env(dict(os.environ), self.cfg.get("shell_environment_policy"))
        env["FREEHAND_SESSION"] = str(self.h.absolute())
        env["FREEHAND_CONTEXT"] = str(RUNTIME_DIR / "context_edit.py")
        env["FREEHAND_TOOL_REF"] = self.tool_ref(k)
        # Existing command policy hooks see the equivalent invocation, never a shell interpolation of the code.
        cmd = shlex.join(["python3", "-c", args["code"]]) if name == "python" else str(args.get("command") or "")
        if self.pre_bash_hook:
            blocked = self.pre_bash_hook(cmd)
            if blocked:
                return f"{name}: blocked by hook: {blocked}"
        t1 = now()
        details: dict[str, Any] = {}
        if report is None:
            report = {}
        if name == "python":
            prefix = "# python\n"
            reset = bool(args.get("reset"))
            notice = ""
            if not reset and self._python is not None and self._python.proc.poll() is not None:
                self.close_python()
                notice = "[Python interpreter exited between calls; state discarded, starting fresh]\n"
            outfile.write_text(prefix + notice, encoding="utf-8")
            reused = self._python is not None and not reset
            report["output"] = str(outfile)
            result = self._run_python(args, outfile, cwd, env, timeout, report)
            rc, killed = result.exit_code, result.timed_out
            details.update(report)
            details.update(mode=self.cfg["python_repl"], tool_format=_providers.python_tool_format(self.cfg),
                           reset=reset, reused_worker=reused, crashed=result.crashed, peak_bytes=result.peak_bytes)
        else:
            prefix = f"$ {cmd}\n"
            shell = _osutil.find_bash()
            if shell is None and _osutil.WINDOWS:
                return f"bash: {_osutil.NO_BASH}; the command was not run"
            rc, killed = self._run_bash(shell or "bash", cmd, outfile, cwd, env, timeout)
            details["output"] = str(outfile)
        dur = now() - t1
        self._check_cancel()  # A cancelled command's output is not shown to the model.
        self._post_hook(cmd, rc, dur)
        text, size = self._command_output(outfile, prefix)
        details.update(exit_code=rc, killed=killed, duration_s=round(dur, 1))
        if name == "python":
            details["output_bytes"] = size  # inherited descriptors may still append after this call returns
        if killed:
            details["timeout_s"] = timeout
        shown = truncate_middle(text, int(self.cfg.get("tool_output_max_chars") or 40000), str(outfile))
        tail = command_tail(details)
        if name == "python":
            self._check_cancel()  # Stop may have arrived during a post hook or while reading the log.
            # From here on the call has this one outcome. run_turn() lets go once the transcript and display have it.
            self._interrupts.hold()
        self.journal("tool_result", tool=name, chars=len(text), **details)
        counter = f"{name}_calls"
        self.meta[counter] = self.meta.get(counter, 0) + 1
        return (shown.rstrip("\n") + "\n" if shown.strip() else "") + tail

    def _wait_command(self, p: subprocess.Popen, timeout: int) -> int:
        deadline = time.monotonic() + timeout
        interval = self.cfg.get("cache_keepalive_s")
        if not self._last_wire or type(interval) not in (int, float) or not 0 < interval < 300:
            return _osutil.wait(p, timeout=timeout)
        rates = self._rates(self.meta["last_context_tokens"])
        read = float(rates.get("cached_input") or 0)
        write = float(rates.get("cache_write", rates.get("input")) or 0)
        if not 0 < read < write:
            return _osutil.wait(p, timeout=timeout)
        # A refresh is only useful while its cost is less than the write it can save.
        cap = self.cfg.get("cache_keepalive_max")
        stop_at = self.meta["cost_usd"] + self._last_cache_tokens * (write - read)
        budget = self.cfg.get("max_cost_usd")
        for _ in range(cap if isinstance(cap, int) else 200):
            due = max(0.0, self._cache_t0 + interval - time.monotonic())
            if not self._last_wire or due >= deadline - time.monotonic():
                break
            try:
                return _osutil.wait(p, timeout=due)
            except subprocess.TimeoutExpired:
                pass
            after = self.meta["cost_usd"] + self._last_cache_tokens * read
            if after >= stop_at or (budget and after > float(budget)):
                break
            if time.monotonic() - self._cache_t0 >= 300:  # already expired: refreshing would buy another write
                break
            if self._cancel.is_set() or p.poll() is not None or time.monotonic() >= deadline:
                break
            try:
                self._refresh_cache(p, deadline)
            except Exception as exc:  # noqa: BLE001 -- even failure to start the worker must not abandon the process
                self._last_wire = None
                self.log(f"prompt cache keep-alive failed ({exc.__class__.__name__})")
        return _osutil.wait(p, timeout=max(0.0, deadline - time.monotonic()))

    def _refresh_cache(self, p: subprocess.Popen, deadline: float) -> None:
        # Only the command's owner updates the session. A stalled request must never delay killing the process.
        wire, refresh = self._last_wire, self.provider.keepalive
        usage, status = None, None

        def send() -> None:
            nonlocal usage, status
            try:
                token, _ = self.credentials()
                if token:
                    usage = refresh(self, token, wire, tracker)
            except Exception as exc:  # noqa: BLE001 -- don't log provider error bodies or fail the command
                status = getattr(exc, "status_code", None)

        self._cache_t0 = time.monotonic()
        with _providers._SocketTracker(self) as tracker:
            worker = threading.Thread(target=send, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    left = deadline - time.monotonic()
                    if left <= 0 or self._cancel.is_set() or p.poll() is not None:
                        self._last_wire = None
                        return
                    worker.join(min(left, 0.05))
            finally:
                tracker.abort()
        if usage is None:
            self._last_wire = None
            self._keepalive_off = status in (400, 404, 422)
            self.journal("cache_keepalive", ok=False, status=status)
            return
        self.account({"usage": usage}, keepalive=True)

    @contextlib.contextmanager
    def between_turns(self) -> Iterator[None]:
        """Refresh under the same lock as the write: even a failed compaction can change usage."""
        with self._session_lock():
            self.sync()
            yield

    @contextlib.contextmanager
    def _session_lock(self) -> Iterator[None]:
        """Advisory lock per session directory so two processes (e.g. CLI and Web) cannot corrupt one session."""
        if not _osutil.can_lock():
            yield
            return
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = _osutil.session_lock_path(self.h, _auth.home())
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a+") as f:
            try:
                _osutil.lock(f, blocking=False)
            except BlockingIOError:
                raise SessionBusy(f"session {self.h.name} is already running in another Freehand process") from None
            try:
                yield
            finally:
                _osutil.unlock(f)

    # ---- loop ----------------------------------------------------------------------------------------------------------- #
    def status_line(self) -> str:
        m = self.meta
        cost = f" | ${m['cost_usd']:.2f}" if m.get("cost_known", True) else ""
        window = f" / {int(self.cfg['context_window']):,}" if self.cfg.get("context_window") else ""
        used = m["last_context_tokens"]
        if self.cfg.get("provider") == _providers.COPILOT and self.context_est is not None:
            used = self.context_est
        size = f"{used:,}"
        if self.rewinds and self.edited_pending and self.context_est is not None:
            size = f"about {self.context_est:,}"        # the last request was before the edit
        return (f"[harness] turn {m['turn']} | context {size}{window} tokens | total in {m['input_tokens']:,} "
                f"(cached {m['cached_tokens']:,}) out {m['output_tokens']:,}{cost} | "
                f"{(now() - m['t0']) / 60:.1f} min elapsed{self.trim_report}")

    def finish(self, status: str, summary: str) -> None:
        self.meta["status"] = status
        self.meta["finish_summary"] = summary
        (self.log_dir / "result.md").write_text(f"# {status}\n\n{summary}\n", encoding="utf-8")
        self.journal("finish", status=status, summary=summary[:2000])
        self.save_transcript()
        self.save_meta()
        cost = f"${self.meta['cost_usd']:.2f}" if self.meta.get("cost_known", True) else "cost unknown"
        self.log(f"finished: {status} after {self.meta['turn']} turns, {cost}")

    def start(self) -> bool:
        """Load state, config and prompt. Returns whether an earlier run of this session was resumed."""
        resumed = self.load_state()
        self.state_loaded = True
        self.load_config()
        previous = getattr(self, "provider", None)
        if hasattr(previous, "close"):
            previous.close()
        self.provider = _providers.get(self.cfg.get("provider"))
        if self.provider.name == _providers.COPILOT:
            self.provider.apply_window(self)
        self.load_prompt()
        self.meta["src_hash"] = src_hash(RUNTIME_DIR)   # the code running now is what is on disk
        if resumed:
            # An edit made while stopped is already in self.items. Only compare with a checkpoint
            # known to be the version that was on disk before the edit.
            expected = self.meta.get("transcript_sha")
            good = self.state_dir / "transcript.last_good.json"
            if (self.provider.name == _providers.RESPONSES and expected and self.transcript_sha
                    and self.transcript_sha != expected and good.is_file()):
                saved = good.read_bytes()
                if sha(saved) == expected:
                    self.provider.strip_reasoning(self.items, keep_prefix_of=json.loads(saved)["items"])
                    self.saved_len = len(self.items)
            self.repair_tool_pairs()
        return resumed

    def run(self) -> int:
        """Headless: work on task.md until the model replies without a tool call or a stop condition is reached."""
        with self._session_lock():
            resumed = self.start()
            if not resumed:
                tf = self.h / "task.md"
                task = tf.read_text(encoding="utf-8") if tf.exists() else "No task given."
                self.items = [self.provider.user([{"type": "input_text", "text": task}])]
                self.save_transcript()
                self.log(f"start: model={self.cfg['model']} effort={self.cfg['reasoning_effort']} "
                         f"api={self.cfg['api_base']}")
            else:
                self.log(f"resumed at turn {self.meta['turn']} ({len(self.items)} items)")
            self.asked = self._open_requests()
            self._note_asked()
            try:
                status, summary = self.run_turn(interactive=False)
            finally:
                self.close_python()
                self._rest()
            if status == "done":
                self.meta["asked"] = []
            self.finish(status, summary)
            return 1 if status in ("error", "stopped_usage_limit") else 0

    def _append_user(self, text: str, images: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        item = self.provider.user([{"type": "input_text", "text": text}, *(images or [])])
        if self.edited_pending and images:
            # The recovery tail and the transcript must share the snapshot, not the inline attachment.
            item = _images.capture(self, pending=item)[0]
        self.items.append(item)
        if self.edited_pending:
            self._edit_tail.append(item)
        return item

    def cut_items(self, cut: int) -> None:
        """Drop the items from *cut* on. A pending edit stays revertible only if they were all added after it:
        otherwise the last accepted transcript would bring them back."""
        removed, self.items = self.items[cut:], self.items[:cut]
        boundary = self.meta.get("pending_compaction_items")
        if boundary is not None:
            self.edited_pending = self.edited_pending and cut >= boundary
            return
        for item in reversed(removed):
            if self._edit_tail and self._edit_tail[-1] == item:
                self._edit_tail.pop()
            elif _compaction.user_start(item):
                self.edited_pending = False

    @property
    def has_user_turn(self) -> bool:
        # Shared shell output alone is not a turn. Older sessions only recorded the loop counter.
        return bool(self.items and self.meta.get("has_user_turn", self.meta["turn"]))

    def _open_requests(self) -> list[dict[str, Any]]:
        """What the person has said that no turn has replied to yet, for a rewind to repeat."""
        return _compaction.unanswered(self.items, self.meta.get("asked") or []) if self.rewinds else []

    def _note_asked(self) -> None:
        """For the next turn, should this one end without a reply."""
        if self.rewinds:
            self.meta["asked"] = [_compaction.fingerprint(message) for message in self.asked]

    def add_user_context(self, text: str) -> None:
        """Interactive, between turns: something the person shares without asking for a turn (e.g. `!command`).
        Raises SessionBusy while another Freehand process runs a turn of this session."""
        # Unlocked, this save could land inside another process's turn and replace what that turn had written.
        with self.between_turns():
            self.load_transcript_if_edited(when="between turns")
            self._append_user(text)
            self.journal("user", text=text, context_only=True)
            self.save_transcript()
            self.save_meta()

    def can_resume(self, turn: int) -> bool:
        return bool(self.items) and self.meta.get("status") == "error" and self.meta["turn"] == turn

    def submit(self, text: str | Resume, images: list[dict[str, Any]] | None = None, clear_cancel: bool = True,
               on_cancel: Callable[[], None] | None = None, *, interactive: bool = True) -> tuple[str, str]:
        """Submit a new message or resume a failed call. Returns (status, summary or reply text).
        A turn the person stops is tidied here (*on_cancel*, by default interrupted()) before Cancelled or
        KeyboardInterrupt goes on to the caller."""
        with self._session_lock():
            started = False
            try:
                self.sync()                 # first, so that a stop before the turn began tidies the session as it is
                if clear_cancel:
                    self.reset_cancel()
                self._check_cancel()
                self.load_transcript_if_edited(when="between turns")    # e.g. edited by the person with /context
                # Another process may have advanced the session since the button was clicked.
                if isinstance(text, Resume) and not self.can_resume(text.turn):
                    raise ValueError("This failed request is no longer current.")
                self.flush_notes()
                question = ""
                self.asked = self._open_requests()
                if isinstance(text, Resume):
                    self.journal("turn_resume")
                    self.observe("turn_resume")
                else:
                    self.asked.append(self._append_user(text, images))
                    self._note_asked()
                    question = self._rewind_question("with_request")
                    if question:
                        self.append_note(f"[harness] {question}")
                    self.journal("user", text=text, images=len(images or []))
                    self.meta["has_user_turn"] = True
                self.meta["status"] = "running"
                self.save_transcript(with_meta=bool(question) or self.edited_pending)
                started = True
                status, summary = self.run_turn(interactive=interactive)
                if status == "done":  # A headless follow-up still replies within a resumable session.
                    status = "replied"
            except (Cancelled, KeyboardInterrupt):
                # Saved while the lock is still held: once it is free another process may start a turn, and a save
                # from here after that would put this process's older transcript over that turn's.
                (on_cancel or self.interrupted)()
                raise
            except Exception as exc:
                if not started:  # A stale resume or failed setup must not overwrite the previous turn's outcome.
                    raise
                # A live error alone disappears on reload. Never persist arbitrary SDK diagnostics in history.
                status, summary = "error", f"The turn failed unexpectedly ({type(exc).__name__})."
            finally:
                self._rest()
            if status in ("replied", "done"):
                self.meta["asked"] = []
            self.meta["status"] = "idle" if status in ("replied", "done") else status
            self.meta["finish_summary"] = None if status in ("replied", "done") else summary
            if status == "error":
                self.journal("turn_end", status=status, summary=summary)
            self.save_meta()
            return status, summary

    def _rest(self) -> None:
        """The turn has ended: a provider that keeps a process for the conversation need not keep it for long."""
        if hasattr(self.provider, "rest"):
            self.provider.rest()

    def _note_lost_edits(self) -> None:
        """Tell the model of a trim or rewind waiting in transcript.json, which saving the transcript now overwrites."""
        try:
            raw = (self.h / "transcript.json").read_bytes()
            data = json.loads(raw)
        except (OSError, ValueError):
            return
        if sha(raw) == self.transcript_sha or not isinstance(data, dict):     # the same: carried out or refused
            return
        why = "the turn ended before that could be done."
        if data.get("_context_editors"):
            self.notes.append(f"[harness] Your last trim was not applied: {why}")
        if data.get("_context_rewind") and self.rewinds:
            self.notes.append(f"[harness] Nothing was rewound: {why}")

    def interrupted(self) -> None:
        """The person stopped the turn. Close tool calls left without a result so the transcript stays valid.
        submit() calls this itself, under the session lock; call it only for a turn that did not go through it."""
        text = "[interrupted by the user before this finished]"
        if self.provider.name == _providers.RESPONSES:
            # Only the original call tells us which kind of output to send, not its ID or the current tools.
            self.provider.pair_calls(self.items, text)
        else:
            for call_id in self.provider.open_calls(self.items):
                self.items.append(self.provider.tool_result(call_id, text))
        self.notes.append("[harness] the user interrupted your previous turn.")
        self._note_lost_edits()
        self.journal("interrupt")
        self.meta["status"] = "idle"
        self._cancel.clear()
        self.save_transcript()
        self.save_meta()

    def run_turn(self, interactive: bool = False) -> tuple[str, str]:
        """Call the model and run its tools until the turn ends; returns (status, summary). A turn ends when the model
        replies without a tool call (summary = the reply; status "done" headless, "replied" interactive) or a stop
        condition is reached."""
        # A session can move between an interactive interface and a headless script.
        if self._interactive != interactive:
            self._interactive = interactive
            if self.user_input is not None:
                self.load_prompt()
        persistent = self.cfg.get("reasoning_effort") == "persistent"
        deadline = latest_deadline(self.items) if persistent and not interactive else None
        # Keep session-wide turn numbers while giving each run its own loop budget.
        start_turn = self.meta["turn"]
        empty_replies = 0
        progress = _progress.Reminder() if self.cfg.get("progress_updates") is True else None
        rollback: tuple[list[dict[str, Any]], bool] | None = None
        while True:
            m = self.meta
            if m["turn"] - start_turn >= int(self.cfg.get("max_turns") or 10**9):
                return "stopped_max_turns", f"max_turns={self.cfg.get('max_turns')} reached"
            if reason := self._budget_stop():
                return "stopped_max_cost", reason
            self._check_cancel()
            self.load_transcript_if_edited()
            if deadline and latest_deadline(self.items) != deadline:
                return "error", "The edited transcript changed the Persistent deadline. Restore it to continue."
            # Older histories and offline edits may still refer to local files. Freeze them before the first send.
            frozen = _images.capture(self)
            if frozen is not self.items:
                self.items = frozen
                self.save_transcript()
            self.flush_notes()
            pending = self.take_pending()
            for text, images in pending:
                message = self._append_user(text, images)
                self.asked.append(message)
                if rollback is not None:  # A message arrived while the forced summary was running.
                    rollback[0].append(message.copy())
            # Once a message is shown as delivered, a failed request must be resumable even after a restart.
            if pending:
                self._note_asked()
                self.save_transcript()
                self.save_meta()
            for text, images in pending:
                self.journal("user", text=text, queued=True, images=len(images))
                self.observe("delivered", text=text, images=images)
            m["turn"] += 1
            if rollback is None:
                # The last accepted file can predate queued input or an unverified edit. Compaction replaces the list.
                before = self.items, self.edited_pending
                if self.compact_context():
                    rollback = before
            if reason := self._budget_stop():
                return "stopped_max_cost", reason
            if progress is not None:
                note = progress.note()
                if note:
                    self.append_note(note)
                    self.journal("progress_reminder", count=progress.sent)
                    self.save_transcript()
            self.observe("model_call", turn=m["turn"])
            checkpoint = _compaction.usage_checkpoint(self) if _compaction.settings(self.cfg)["enabled"] else None
            try:
                resp = self.call_model()
            except ModelError as exc:
                if exc.code == "invalid_prompt":
                    # Even a help URL mentioning "reasoning" can trigger HTTP 400 history repair below.
                    self.observe("invalid_prompt")
                    return "error", self.failure_text(exc)
                if persistent and exc.code == "reasoning_deadline_exceeded":
                    return "error", DEADLINE_EXPIRED
                if (persistent and exc.status in (200, 400, 422)
                        and re.search(r"persistent|clock|reasoning_deadline", exc.body, re.I)):
                    return "error", "Persistent reasoning was rejected: " + self.failure_text(exc)
                # An effort validation error cannot be repaired by rewriting the conversation or dropping thinking.
                if exc.status == 400 and re.search(r"\beffort\b|\breasoning_effort\b", exc.body, re.I):
                    return "error", self.failure_text(exc)
                if _compaction.overflow(exc):
                    if rollback is None and self.compact_context(force=True):
                        rollback = before
                        continue
                    window = f" of {int(self.cfg['context_window']):,}" if self.cfg.get("context_window") else ""
                    return "context_full", (f"the context no longer fits the model's window{window} tokens "
                                            f"(last request: {m['last_context_tokens']:,} tokens before this turn)")
                last_good = self.state_dir / "transcript.last_good.json"
                # What this run compacted itself is settled last, once the usual repairs have failed.
                revert = (rollback is None and self.edited_pending and exc.rejects_transcript_edit()
                          and last_good.is_file())
                # A user attachment can fail independently of /compact. For arbitrary transcript edits,
                # keep reverting first: the edit itself might have injected the invalid image.
                if (exc.rejects_image() and (not revert or "pending_compaction_items" in m)
                        and self.provider.strip_images(self.items)):
                    # A rejected image part poisons every later request, including crash resumes: drop the attachments
                    # and keep going rather than losing the run.
                    # strip_images already leaves the existing rejection marker in place of each image.
                    if exc.status in (400, 422):
                        self.append_note(f"[harness] the API rejected an attached image (HTTP {exc.status}), "
                                         "so every image attached so far was removed from your transcript. "
                                         "Inspect such files with bash before viewing them. Error: " + exc.body[:1000])
                    self.journal("image_strip", error=exc.body[:1000])
                    self.save_transcript()
                    self.save_meta()
                    continue
                if revert:
                    rejected_len = len(self.items)
                    self.items = self.rollback_items(last_good)
                    shift = len(self.items) - rejected_len if "pending_compaction_items" in m else 0
                    self._edit_tail = []
                    self.context_est = None
                    reason = f"HTTP {exc.status}" if exc.status in (400, 422) else "stream validation"
                    self.append_note(f"[harness] the API rejected your edited transcript ({reason}); "
                                     f"the last accepted transcript was restored. Error: {exc.body[:1500]}")
                    self.journal("transcript_revert", error=exc.body[:1500], checkpoint_shift=shift)
                    self.edited_pending = False
                    self.trim_model = None
                    if "from" in (m.get("growth") or {}):       # a rewind that was not accepted did not happen
                        m["growth"] = {**m["growth"], "restart": False}
                    self.save_transcript()
                    self.save_meta()
                    continue
                if exc.status == 400 and UNPAIRED.search(exc.body) and self.repair_tool_pairs():
                    continue
                if (exc.status == 400 and re.search(r"reasoning|encrypted|thinking|signature|thought", exc.body, re.I)
                        and self.provider.strip_reasoning(self.items)):
                    # Encrypted reasoning only verifies for the model that produced it, e.g. after /model.
                    self.append_note("[harness] the API rejected earlier reasoning items (HTTP 400), so "
                                     "they were removed from your transcript. Error: " + exc.body[:1000])
                    self.journal("reasoning_strip", error=exc.body[:1000])
                    self.save_transcript()
                    self.save_meta()
                    continue
                if rollback is not None and exc.rejects_transcript_edit():
                    # Retrying the restored, over-threshold history would pay for the same summary again.
                    self.meta["rejected_compaction"] = self._summary_key
                    self.items, self.edited_pending = rollback
                    self.meta.pop("pending_compaction_items", None)   # the position in the summary, now gone
                    if not self.edited_pending:
                        self._edit_tail.clear()
                    self.context_est = _compaction.context_tokens(self)
                    self.journal("transcript_revert", reason="compaction", error=exc.body[:1500])
                    self.save_transcript()
                    self.save_meta()
                    return "error", ("The service rejected the compacted conversation. Restored the original and "
                                     "stopped to avoid repeated summary charges. " + self.failure_text(exc))
                if exc.code == USAGE_LIMIT_CODE:
                    context = _provider_context(exc.provider_error, self._req)
                    return "stopped_usage_limit", ("Usage limit reached on your ChatGPT plan (or on Freehand's share "
                                                   f"of it). Manage usage: {_auth.USAGE_URL}{context}")
                if exc.code == _providers.CLAUDE_LIMIT_CODE:
                    return "stopped_usage_limit", self.failure_text(exc)
                if exc.code == "context_length_exceeded" or re.search(
                        r"context (length|window)|maximum context|prompt is too long|input token count.*exceeds|"
                        r"exceeded the model's context size",
                        exc.body, re.I):
                    window = f" of {int(self.cfg['context_window']):,}" if self.cfg.get("context_window") else ""
                    return "context_full", (f"the context no longer fits the model's window{window} tokens "
                                            f"(last request: {m['last_context_tokens']:,} tokens before this turn)")
                return "error", self.failure_text(exc)
            except _auth.NeedLogin as exc:
                return "error", f"{exc}"
            self.meta.pop("rejected_compaction", None)
            if self.edited_pending:
                self._checkpoint_accepted_edit()
            if resp.get("_steered"):
                self.steered(list(resp["_steered"]))
            self.account(resp)
            rollback = None
            if checkpoint is not None:
                self.meta["compaction_usage"] = {**checkpoint, "tokens": m["last_context_tokens"]}
            refused = self.handle_refusal(resp)
            if refused:
                m.pop("pending_status_line", None)
                self.save_transcript()
                self.save_meta()
                return "stopped_refusal", refused
            if persistent and (resp.get("incomplete_details") or {}).get("reason") == "reasoning_deadline_exceeded":
                return "error", DEADLINE_EXPIRED
            keep_reasoning = persistent or bool(self.cfg.get("keep_reasoning_items", True))
            new_items, calls, reply = self.provider.digest(resp, keep_reasoning)
            transformations = resp.get("input_transformations")
            if transformations:                           # reasoning/thinking blocks the API dropped (e.g. after edits)
                self.journal("input_transformations", entries=transformations)
            prune = None
            if isinstance(transformations, list) and transformations:
                prune = getattr(self.provider, "prune_transformations", None)
            if persistent:
                deadline = latest_deadline(new_items) or deadline
                if not deadline:
                    return "error", "No Persistent deadline returned. Check whether this connection supports it."
            # The output limit can cut off a reply without a tool call. The model still needs another call.
            finished = not calls and resp.get("status") != "incomplete"
            if finished and not reply.strip():
                # A completed API request can still contain no answer. Retry without adding empty assistant turns
                # or extra harness notes to the context; the trace and usage keep every attempt.
                empty_replies += 1
                kept_new = [item for item in new_items if persistent or item.get("role") in ("user", "system")
                            or _compaction.calls_and_results(item)[0]]      # calls that Claude Code refused
                self.items.extend(kept_new)
                if prune is not None:  # The retry must honor input removals, but not drop what this response added.
                    prune(self.items, transformations, {
                        it["id"] for it in kept_new
                        if it.get("type") == "reasoning" and isinstance(it.get("id"), str)})
                self.save_transcript()
                self.save_meta()
                if empty_replies >= 3:
                    return "error", ("the model returned no assistant text or tool calls in 3 consecutive responses; "
                                     "no final answer was received")
                self.log(f"model returned no assistant text or tool calls; retrying in {RETRY_DELAY_S:g}s "
                         f"({empty_replies}/2)")
                self.observe("retry", reason="the model sent an empty reply", status=None, wait_s=RETRY_DELAY_S,
                             attempt=empty_replies, max_retries=2, layer="empty")
                self._sleep(RETRY_DELAY_S)
                continue
            empty_replies = 0
            m.pop("pending_status_line", None)
            if progress is not None:
                progress.observe(reply)
            response_start = len(self.items)
            self.items.extend(new_items)
            if resp.get("status") == "incomplete":
                self.notes.append(f"[harness] the model response was cut off: {json.dumps(resp.get('incomplete_details'))}")
            if reply:
                self.journal("assistant", text=reply)
            enabled = {spec["name"]: spec["type"] for spec in self.tools}
            for k, call in enumerate(calls, 1):
                self._check_cancel()
                name = call.get("name")
                custom = call.get("custom", False)
                form = "custom" if custom else "function"
                disabled = (custom or name in REQUIRED_ARGS) and enabled.get(name) != form
                try:
                    args = json.loads(call.get("arguments") or "{}")
                except json.JSONDecodeError as exc:
                    args, result = {}, f"{name}: arguments are not valid JSON ({exc})"
                else:
                    if disabled and isinstance(args, dict):
                        result = call.get("invalid") or f"unknown tool {name}"
                    else:
                        result = call.get("invalid") or invalid_arguments(name, args)
                m["tool_calls"] += 1
                # Keep unsupported requests distinct from commands in both the live display and replay.
                label = f"{name} (disabled)" if disabled else name
                refusal = {"not_run": result} if disabled or (result and (custom or name in _filetools.NAMES)) else {}
                if name in _filetools.NAMES and not disabled:
                    refusal["native"] = True
                self.journal("tool_call", tool=label, args=json.dumps(args, ensure_ascii=False), **refusal)
                shown_args = args if isinstance(args, dict) else {}
                self.observe("tool_start", name=label, args=shown_args,
                             output=str(self.out_path(k)) if name in ("bash", "python") and not result else None)
                report: dict[str, Any] = {}
                try:
                    if result is None:
                        try:
                            if name == "bash":
                                result = self.tool_bash(args, k)
                            elif name == "python":
                                result = self.tool_python(args, k, report)
                            elif name == "request_user_input" and self._user_input_enabled:
                                result = self.user_input(args, self._check_cancel)
                                self.journal("tool_result", tool=name, result=result)
                            elif name in _filetools.NAMES:
                                result = self.tool_file(name, args, k)
                            else:
                                result = f"unknown tool {name}"
                        except Cancelled:
                            raise
                        except Exception as exc:  # noqa: BLE001  -- a tool error is the model's to see, not a crash
                            result = f"{name}: the tool call failed ({exc.__class__.__name__}: {exc})"
                            self.journal("tool_error", tool=name, error=result[:3000])
                    tagged = result
                    if name in enabled:
                        tagged += f"\n[tool {self.tool_ref(k)}]"
                    self.items.append(self.provider.tool_result(call.get("call_id"), tagged, custom=custom))
                    self.observe("tool_end", name=label, args=shown_args, result=result, ref=self.tool_ref(k),
                                 **report)
                finally:
                    self._interrupts.release()
            # The next disposable session imports the new tool output too. Keep this estimate out of billing.
            if calls and self.cfg.get("provider") == _providers.COPILOT:
                self.context_est = m["last_context_tokens"] + _compaction.estimate(self.items[response_start:])
            self.load_transcript_if_edited(when="mid-turn")
            if prune is not None:
                new_ids = {
                    it["id"] for it in new_items
                    if isinstance(it, dict) and it.get("type") == "reasoning" and isinstance(it.get("id"), str)
                }
                prune(self.items, transformations, new_ids)
            self.flush_notes()
            status = self.status_line()
            question = "" if finished else self._rewind_question("after_call")
            show_status = _providers.model_status_enabled(self.cfg)
            if question and not show_status:
                self.append_note(f"[harness] {question}")
            elif question:
                status += f" | {question}"
            if not finished and show_status:
                if self.provider.name == _providers.RESPONSES:
                    # Keep the next request's reading across restarts without growing the editable history.
                    m["pending_status_line"] = status
                else:
                    self.append_note(status)
            self.save_transcript(with_meta=True)
            self.log(status[10:] + f" | {len(calls)} tool calls | {len(self.items)} items")
            if finished:
                return ("replied" if interactive else "done"), reply


def main() -> int:
    agent = Agent()
    try:
        return agent.run()
    except SystemExit:
        raise
    except SessionBusy as exc:
        # Another process owns the session. Its files are current; this process loaded nothing to save.
        agent.log(f"not started: {exc}")
        return 2
    except BaseException:  # noqa: BLE001
        tb = traceback.format_exc()
        agent.log("crash:\n" + tb)
        agent.meta["status"] = "error"
        agent.meta["crashes"] += 1
        agent.meta["finish_summary"] = "harness process crashed; see .state/last_error.txt"
        if agent.state_loaded:
            try:
                agent.save_transcript(good=False)
                agent.save_meta()
            except Exception:  # noqa: BLE001
                pass
        (agent.state_dir / "last_error.txt").write_text(tb, encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())
