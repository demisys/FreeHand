"""Model providers: how the transcript is sent to an API and how the reply is added back to it.

Each provider keeps the transcript in its own API's native format, so what the model edits in transcript.json is what
is sent. The agent loop only uses this interface:

  transcript_format           whose native format its transcript has: RESPONSES, ANTHROPIC or CHAT
  image_part                  what an image is called in this API's transcript format (fills {image_part} in the prompt)
  transcript_schema           the item fields and tool pairing keys for this API (fills {transcript_schema})
  user(parts)                 a user message from Responses-style parts (input_text / input_image)
  note(text)                  a harness note or status line; add_note(agent, text) appends one where the API allows
  tool_result(call_id, text, custom=False)  the result of one tool call
  digest(resp)                (items to append, tool calls, reply text) from a normalized response
  open_calls(items)           call IDs that have no result yet
  pair_calls(items, text)     give unanswered calls an error result in place (crash or interrupt); return count
  strip_images / strip_reasoning(items)   recoveries after the API rejects an image or a reasoning item
  send(agent, token, kind)    one model call; returns the normalized response or raises

A normalized response is a dict with "output" (provider-native output), "usage" in the Responses shape
(input_tokens incl. cached, input_tokens_details.cached_tokens / cache_write_tokens, output_tokens), "status"
("completed" or "incomplete"), "incomplete_details" and "model".

Standard library only, except the Anthropic provider, which imports the official `anthropic` SDK when it is used.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, NamedTuple

try:                                   # imported as freehand.runtime.providers
    from . import auth as _auth, imagefiles, osutil as _osutil
    from .calltrace import mark_cache_points
    from .compaction import SummaryRequest, fingerprint, overflow, user_start
    from .context_edit import RESPONSE_CALLS, RESPONSE_RESULTS, map_content, valid_call_id, without_costs
    from .images import image_mime
    from .claude import RESULT_CHARS, TOOL_PREFIX, hour_tokens, remember_usage, sound_time
    from .python_repl import python_only
except ImportError:                    # run as a script (container mode)
    import auth as _auth  # noqa: E402
    import imagefiles  # noqa: E402
    import osutil as _osutil  # noqa: E402
    from calltrace import mark_cache_points  # noqa: E402
    from compaction import SummaryRequest, fingerprint, overflow, user_start  # noqa: E402
    from context_edit import (RESPONSE_CALLS, RESPONSE_RESULTS, map_content, valid_call_id,  # noqa: E402
                              without_costs)
    from images import image_mime  # noqa: E402
    from claude import RESULT_CHARS, TOOL_PREFIX, hour_tokens, remember_usage, sound_time  # noqa: E402
    from python_repl import python_only  # noqa: E402

COPILOT, CLAUDE = "copilot", "claude"
CLAUDE_LIMIT_CODE = "claude_plan_limit_reached"     # the error code of a call that the limits of a Claude plan ended
RESPONSES, ANTHROPIC, CHAT = "openai-responses", "anthropic", "openai-chat"

# Error codes retrying cannot fix (Sign in with ChatGPT, API quota/auth, and rejected requests).
NON_RETRYABLE_CODES = {
    "subscription_sharing_usage_limit_exceeded", "subscription_sharing_user_not_eligible",
    "subscription_sharing_unsupported_capability", "subscription_sharing_route_not_supported",
    "subscription_sharing_invalid_user", "chatpass_v2_scope_not_authorized",
    "chatpass_v2_invalid_authorization_context", "insufficient_quota",
    "quota_exceeded", "usage_limit_reached", "billing_hard_limit_reached", "invalid_api_key",
    "authentication_error", "permission_error", "invalid_request_error", "context_length_exceeded",
    "model_not_found", "content_policy_violation", "invalid_prompt", "reasoning_deadline_exceeded",
}

SERVICE_ERROR_CODES = ("rate_limit_exceeded", "rate_limit_error", "server_overloaded", "policy_capacity_unavailable",
                       "server_error", "service_unavailable")


_ERROR_ID = re.compile(r"[a-zA-Z0-9_.-]{1,160}")
_ERROR_PARAM = re.compile(r"[a-zA-Z0-9_.\[\]-]{1,160}")


def error_message(error: dict[str, Any]) -> str | None:
    for key in ("message", "detail", "error_description"):
        value = error.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def stream_error_details(event: Any, code: Any) -> dict[str, Any]:
    """Keep correlation fields even when a response.failed event is reduced to its error for retry checks.
    Old traces may have the event only as a JSON string. Never copy response output or arbitrary headers."""
    if isinstance(event, str):
        try:
            event = json.loads(event)
        except (ValueError, RecursionError):
            event = {}
    if not isinstance(event, dict):
        event = {}
    response = event if event.get("object") == "response" else event.get("response")
    if not isinstance(response, dict):
        response = {}
    error = response.get("error") or event.get("error") or event
    if not isinstance(error, dict):
        error = {"message": error}

    # Some readers pass the generic error type as the retry code. Prefer a gateway service code for display only.
    code = code or error.get("code")
    candidate = code
    if not error.get("code") and not _specific_error_type(error.get("type")):
        candidate = event.get("code", code)
    if isinstance(candidate, str):
        candidate = candidate.strip()
    if is_service_error(candidate):
        code = candidate
    if isinstance(code, (int, float)):
        code = str(code)

    info: dict[str, Any] = {}
    if event.get("type") in ("error", "response.failed"):
        info["event"] = event["type"]
    sequence = event.get("sequence_number")
    if type(sequence) is int and 0 <= sequence < 2**31:
        info["sequence_number"] = sequence
    if (error_message(error) or event.get("message")) == "Request blocked.":
        info["blocked"] = True
    for key, value in (
        ("code", code), ("type", error.get("type")),
        ("param", error.get("param") or event.get("param")),
        ("response_id", event.get("response_id") or response.get("id")),
        ("request_id", event.get("request_id") or error.get("request_id")),
    ):
        pattern = _ERROR_PARAM if key == "param" else _ERROR_ID
        if isinstance(value, str) and pattern.fullmatch(value):
            info[key] = value
    return info


class StreamFailure(Exception):
    """The stream reported a failure (`response.failed` or an `error` event) after the HTTP 200."""

    def __init__(self, code: str | int | float | None, body: str, retry_after: float | None = None, *,
                 incremental: bool = False, event: dict[str, Any] | None = None):
        super().__init__(f"{code or 'error'}: {body[:2000]}")
        self.code = code
        self.body = body
        self.details = stream_error_details(event if event is not None else body, code)
        # response.failed may put the only explanation outside the error we retain for retry checks.
        self.outer_message = event.get("message") if event else None
        self.incremental = incremental
        self.retry_after = retry_after
        if retry_after is None:
            try:
                data = json.loads(body)
                error = data.get("error") or data
                self.retry_after = _retry_after({"Retry-After": float(error["retry_after_ms"]) / 1000})
            except (ValueError, TypeError, KeyError, AttributeError):
                pass


class StreamInterrupted(Exception):
    """The stream ended before its final event; the request did not succeed."""


class StreamProtocolError(StreamInterrupted):
    """A malformed WebSocket reply; retrying the same protocol won't help."""


class StreamStalled(TimeoutError):
    """The connection stayed alive on keep-alives, but no part of the reply came within the idle limit."""


def iter_sse(lines: Any) -> Iterator[tuple[str | None, str]]:
    """(event, data) pairs from a server-sent-events byte stream."""
    event: str | None = None
    data: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = None, []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


def refusal_details(response: dict[str, Any]) -> Any:
    """A refusal is terminal even when another part of the response is unusable."""
    if response.get("refusal") is not None:
        return response["refusal"]
    for item in response.get("output") or []:
        if isinstance(item, dict) and item.get("type") == "message" and any(
                isinstance(p, dict) and p.get("type") == "refusal" for p in item.get("content") or []):
            return {"type": "refusal"}
    return None


class _ResponseStream:
    """Collect completed items for one Responses reply, shared by SSE and WebSocket."""

    def __init__(self) -> None:
        # A missing index gives arrival order, not an identity that can replace an indexed item.
        self.items: dict[tuple[int, bool], dict[str, Any]] = {}
        self.inputs: list[dict[str, Any]] = []
        self.conflict = False
        self.refused = False
        self.highest_index = -1
        self.announced: dict[int, dict[str, Any]] = {}
        self.ambiguous = False

    def complete_for_reuse(self) -> bool:
        # A gateway may omit terminal output. Every index it advertised (including a trailing
        # item.added without item.done) must be accounted for before trusting its copy of history.
        if self.conflict or self.ambiguous or self.highest_index >= len(self.items):
            return False
        for i in range(len(self.items)):
            item = self.items.get((i, True))
            if not isinstance(item, dict) or any(item.get(k) != v for k, v in self.announced.get(i, {}).items()):
                return False
        return True

    def add(self, kind: str, event: dict[str, Any]) -> None:
        index = event.get("output_index")
        if type(index) is int and index >= 0:
            self.highest_index = max(self.highest_index, index)
            if kind == "response.output_item.added":
                item = event.get("item")
                if index in self.announced or (index, True) in self.items or not isinstance(item, dict):
                    self.ambiguous = True
                else:
                    # Content and arguments can change as the item streams, but its identity cannot.
                    self.announced[index] = {k: item[k] for k in ("type", "id", "call_id") if item.get(k) is not None}
        elif kind == "response.output_item.added":
            self.ambiguous = True
        if kind == "response.custom_tool_call_input.done":
            self.inputs.append(event)
        elif kind == "response.output_item.done":
            item = event.get("item")
            if not isinstance(item, dict):
                self.conflict = True
                return
            if refusal_details({"output": [item]}) is not None:
                self.refused = True
            if index is None:
                self.items[len(self.items), False] = item
            elif type(index) is not int or index < 0:
                self.conflict = True
            else:
                # A replayed event replaces the item, but never the source of a call with another one.
                before = self.items.get((index, True), item)
                if item != before:
                    self.ambiguous = True
                    if "custom_tool_call" in (before.get("type"), item.get("type")):
                        self.conflict = True
                self.items[index, True] = item

    def finish(self, kind: str, event: dict[str, Any]) -> dict[str, Any]:
        final = dict(event.get("response") or {})
        if kind == "response.incomplete":
            final["status"] = "incomplete"
        if refusal_details(final) is not None:
            return final
        if self.refused:
            return {**final, "refusal": {"type": "refusal"}, "output": list(self.items.values())}

        # Some services only send the terminal output, others only the done events. When both are
        # present, a valid Python prefix must never take precedence over conflicting final source.
        terminal = final.get("output") or []
        if not self.items:
            self.items = {(i, True): it for i, it in enumerate(terminal)}
        elif terminal:
            stated = {i: it for i, it in enumerate(terminal)
                      if isinstance(it, dict) and it.get("type") == "custom_tool_call"}
            keys = {key[0]: key for key, it in self.items.items() if it.get("type") == "custom_tool_call"}
            if stated.keys() != keys.keys():
                self.conflict = True
            for i in stated.keys() & keys.keys():
                call, other = self.items[keys[i]], stated[i]
                if any(call.get(k) != other.get(k) for k in ("call_id", "name", "input")):
                    self.conflict = True
                if "id" in call and "id" in other and call["id"] != other["id"]:
                    self.conflict = True
                if other.get("status", "completed") != "completed":
                    self.items[keys[i]] = {**call, "status": "incomplete"}
        for done in self.inputs:
            index = done.get("output_index")
            item = self.items.get((index, True)) if type(index) is int else None
            if (not isinstance(item, dict) or item.get("type") != "custom_tool_call"
                    or done.get("input") != item.get("input") or done.get("item_id") != item.get("id")):
                self.conflict = True
        # Keep the usage of a finished but unusable response for the normal bounded empty-reply path.
        final["output"] = [] if self.conflict else [self.items[key] for key in sorted(self.items, key=lambda k: k[0])]
        return final


def read_stream(lines: Any, listener: Callable[[str, dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """Assemble a streamed Responses API call into the response object a non-streamed call returns.
    Output items come from `response.output_item.done` (complete items, including encrypted reasoning); the final
    `response.completed` (or `response.incomplete`) supplies status and usage. Anything else is a failure."""
    stream = _ResponseStream()
    for event, data in iter_sse(lines):
        if data.strip() == "[DONE]":
            break
        try:
            d = json.loads(data)
        except json.JSONDecodeError:
            continue
        kind = d.get("type") or event or ""
        if listener:
            listener(kind, d)
        stream.add(kind, d)
        if kind in ("response.completed", "response.incomplete"):
            return stream.finish(kind, d)
        elif kind == "response.failed":
            err = (d.get("response") or {}).get("error") or {}
            raise StreamFailure(err.get("code"), json.dumps({"error": err}), event={**d, "type": kind})
        elif kind == "error":
            raise StreamFailure(d.get("code") or (d.get("error") or {}).get("code"), data, event={**d, "type": kind})
    raise StreamInterrupted("the stream ended before response.completed")


def check_json_reply(data: Any, complete: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    """A non-streamed reply that came with HTTP 200. Some services (gateways, compatible APIs) report failures in a
    200 body, or a connection cut short leaves a body that parses but is not a finished response: an "error" body is
    a StreamFailure, anything *complete* does not accept a StreamInterrupted, so the call is retried rather than a
    partial reply kept in the transcript."""
    if not isinstance(data, dict):
        raise StreamInterrupted(f"the API returned {type(data).__name__} instead of a response object")
    if data.get("error"):
        err = data["error"] if isinstance(data["error"], dict) else {"message": str(data["error"])}
        raise StreamFailure(err.get("code") or err.get("type"), json.dumps({"error": err}), event=data)
    if not complete(data):
        raise StreamInterrupted("the API returned an unfinished response: " + json.dumps(data)[:500])
    return data


_REDIRECT_ERROR = "The API returned a redirect. Configure the final API address instead."


class HTTPStatusError(Exception):
    """An API answered with an error status. call_model turns it into a ModelError and decides on retries."""

    """*final*: not to be sent again, e.g. because the program that sent it has retried already."""

    def __init__(self, status: int, body: str, retry_after: float | None = None, final: bool = False) -> None:
        super().__init__(f"HTTP {status}")
        self.status, self.body, self.retry_after, self.final = status, body, retry_after, final


def _retry_after(headers: Any) -> float | None:
    raw = headers.get("Retry-After") if headers else None
    if raw is None and headers:
        raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(str(raw)).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def token_usage(input_tokens: Any, output_tokens: Any, cached: Any, written: Any,
                *, separate_cache: bool = False) -> dict[str, Any]:
    """Traces and accounting need numeric counts; live observations must distinguish missing counts from zero."""
    counts = {"input_tokens": input_tokens, "cached_tokens": cached, "cache_write_tokens": written}
    read, write = int(cached or 0), int(written or 0)
    usage: dict[str, Any] = {
        "input_tokens": int(input_tokens or 0) + (read + write if separate_cache else 0),
        "input_tokens_details": {"cached_tokens": read, "cache_write_tokens": write},
        "output_tokens": int(output_tokens or 0),
    }
    missing = [name for name, count in counts.items()
               if type(count) is not int and not (isinstance(count, str) and count.strip().isdecimal())]
    if missing:
        usage["_unreported"] = missing
    return usage


def response_timeout(agent: Any) -> float:
    value = agent.cfg.get("stream_idle_timeout_ms")
    return max(0.001, float(300000 if value is None else value) / 1000)


# A model can be quiet for minutes while the service shows it is alive: Claude thinking with the thinking text omitted
# sends nothing but pings until the block is signed, and a long tool argument is held back until it is whole. So a
# connection with keep-alives gets several times the silent one's limit, enough for any reply, but not forever.
KEEPALIVE_GRACE = 4


def stall_timeout(agent: Any) -> float:
    """Seconds a stream may carry keep-alives without any part of the reply."""
    return response_timeout(agent) * KEEPALIVE_GRACE


def _image_info(part: dict[str, Any]) -> dict[str, Any]:
    """Carry ownership across native format conversions, never infer it from a caption or URL."""
    return {"_context_image": part["_context_image"]} if "_context_image" in part else {}


def _wire_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Image references and converted call formats belong to the transcript, not the wire schemas."""
    def clean(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not any(isinstance(p, dict) and ("_context_image" in p or "_custom_tool" in p) for p in parts):
            return parts
        return [{k: v for k, v in p.items() if k not in ("_context_image", "_custom_tool")}
                if isinstance(p, dict) else p for p in parts]

    out = []
    for item in items:
        item = map_content(item, clean)
        if item.get("tool_calls"):
            calls = clean(item["tool_calls"])
            if calls is not item["tool_calls"]:
                item = {**item, "tool_calls": calls}
        out.append(item)
    return out


def _data_url(url: str) -> tuple[str, str] | None:
    """(media type, base64 data) from a data: URL."""
    if not url.startswith("data:") or ";base64," not in url:
        return None
    head, data = url[5:].split(";base64,", 1)
    return head, data


def _text(parts: Any) -> str:
    if isinstance(parts, str):
        return parts
    return "".join(p.get("text", "") for p in parts or [] if isinstance(p, dict) and p.get("type") in ("text", "output_text"))


IMAGE_REMOVED = "[harness] an attached image was removed because the API rejected it as invalid image data]"


# ----------------------------------------------------------------------------------------------------------------- #
def is_astra_63(cfg: dict[str, Any]) -> bool:
    return (cfg.get("provider") or RESPONSES) == RESPONSES and cfg.get("model") == "gpt-6.3-astra"


def model_status_enabled(cfg: dict[str, Any]) -> bool:
    """A transient reading prevents the next request from extending this one. A session override wins."""
    if cfg.get("status_line") is not None:
        return bool(cfg["status_line"])
    return not is_astra_63(cfg) or cfg.get("reasoning_effort") == "persistent"


def python_tool_format(cfg: dict[str, Any]) -> str:
    """The effective format, including after a provider switch or when reading a recorded run."""
    if ((cfg.get("provider") or RESPONSES) == RESPONSES and python_only(cfg.get("python_repl", "off"))
            and cfg.get("python_tool_format") == "custom"):
        return "custom"
    return "function"


def _valid_calls(output: list[dict[str, Any]]) -> bool:
    # A result can only be paired unambiguously with one call in this response.
    seen = set()
    item_ids = set()
    for item in output:
        if not isinstance(item, dict):
            return False
        if item.get("type") not in RESPONSE_CALLS:
            continue
        item_id = item.get("id")
        if item_id is not None:
            if not valid_call_id(item_id) or item_id in item_ids:
                return False
            item_ids.add(item_id)
        call_id = item.get("call_id")
        if not valid_call_id(call_id) or not valid_call_id(item.get("name")) or call_id in seen:
            return False
        seen.add(call_id)
    return True


def _response_arguments(item: dict[str, Any]) -> str:
    """Only execution and conversion to other APIs need JSON arguments. Keep native source on Responses."""
    if item.get("type") == "custom_tool_call":
        return json.dumps({"code": item.get("input")}, ensure_ascii=False)
    return item.get("arguments") or "{}"


class _WSParent(NamedTuple):
    """The last completed response is usable only on its own connection, within one user turn."""
    ws: Any
    opened: float
    settings: str
    prefix: list[str]
    response_ids: tuple[str, ...]
    call_items: dict[str, set[str | None]]

    def replays_call(self, item: Any) -> bool:
        # Gateways can recycle an answered call_id. Only a distinct item ID disambiguates it
        # from a delayed tool call, even when the terminal response has the expected ID.
        if not isinstance(item, dict) or item.get("type") not in RESPONSE_CALLS:
            return False
        call_id = item.get("call_id")
        prior = self.call_items.get(call_id) if valid_call_id(call_id) else None
        if not prior:
            return False
        item_id = item.get("id")
        return not valid_call_id(item_id) or None in prior or item_id in prior

    def matches_event(self, kind: str, event: dict[str, Any], current: str | None, streaming: bool) -> bool:
        if kind in ("error", "response.failed"):  # Errors can precede creation.
            return True
        if kind == "response.created":
            new_id = (event.get("response") or {}).get("id")
            return (valid_call_id(new_id) and new_id not in self.response_ids and new_id != current
                    and (current is None or not streaming))
        if kind in ("response.completed", "response.incomplete"):
            return streaming and current is not None and (event.get("response") or {}).get("id") == current
        return "response_id" not in event or event["response_id"] == current

    def mismatch(self, settings: str, items: list[str], tracker: _SocketTracker) -> str:
        if settings != self.settings:
            return "settings_changed"
        if len(items) <= len(self.prefix) or items[:len(self.prefix)] != self.prefix:
            return "history_changed"
        if not 0 <= time.time() - self.opened < 55 * 60:
            return "expired"
        # The original call's cancel hook and stall watch no longer own this socket.
        tracker.track(self.ws.sock)
        try:
            if self.ws.ready():
                return ""
        except (_wsclient().Closed, OSError):
            pass
        return "stale"


def _ws_output(response: dict[str, Any]) -> list[str]:
    """Match server state, NOT digest(): if the agent drops an item or field, the next prefix must fail.
    Only item IDs and completion status are transport metadata absent from the next input."""
    output = response.get("output")
    if (response.get("status") != "completed" or not valid_call_id(response.get("id")) or not output
            or response.get("input_transformations") or refusal_details(response) is not None
            or not _valid_calls(output)):
        return []
    hashes = []
    for item in output:
        kind = item.get("type")
        if (kind not in ("message", "reasoning", *RESPONSE_CALLS)
                or item.get("status", "completed") != "completed"
                or (kind == "message" and item.get("role") != "assistant")
                or (kind == "reasoning" and not item.get("encrypted_content"))):
            return []
        hashes.append(fingerprint({k: v for k, v in item.items() if k not in ("id", "status")}))
    return hashes


class _WSRejected(Exception):
    """A continuation was explicitly rejected before the response started."""


# Some gateways report image validation failures with an unknown error code. Before repairing the local
# transcript for one of these, make sure it wasn't just the server's copy of the image that went missing.
INVALID_IMAGE = re.compile(r"input_image image_url normalization error|\binvalid_image(?:_[a-z]+)?\b|"
                           r"\binvalid image\b|\bimage data\b.*\b(?:invalid|valid image|decode)\b", re.I)


def _ws_status(value: Any) -> str | None:
    # A gateway may serialize the same HTTP status as 429, 429.0 or a string.
    if not isinstance(value, (str, int, float)):
        return None
    match = re.fullmatch(r"(\d+)(?:\.0+)?", str(value).strip())
    return match[1] if match else None


def is_service_error(code: Any) -> bool:
    return code in SERVICE_ERROR_CODES or re.fullmatch(r"429|5\d\d", _ws_status(code) or "") is not None


def _specific_error_type(kind: Any) -> bool:
    # Gateways also use invalid_request_error and authentication_error on ordinary throttles.
    return isinstance(kind, str) and (
        kind in ("server_overloaded", "policy_capacity_unavailable")
        or kind in NON_RETRYABLE_CODES and kind not in ("invalid_request_error", "authentication_error"))


def _ws_error(event: dict[str, Any], incremental: bool, started: bool) -> StreamFailure:
    """Keep the original detail for status checks even if a provider code replaces its numeric code."""
    error = (event.get("response") or {}).get("error") or event.get("error") or event
    if not isinstance(error, dict):
        error = {"message": error}
    # Keep more specific types so the agent can stop on quota or require retry advice on overload.
    code = error.get("code")
    kind = error.get("type")
    if not code and not _specific_error_type(kind) and re.fullmatch(r"429|5\d\d", _ws_status(event.get("code")) or ""):
        code = event["code"]
    if kind == "authentication_error" and (not code or _ws_status(code) == "401"):
        code = "authentication_error"
    for value in (code, event.get("code")):
        if isinstance(value, str) and value.strip() and _ws_status(value) is None:
            code = value.strip()
            break

    # ModelError reads the body, whereas stream retry policy reads StreamFailure.code.
    detail = {**error, "code": code} if code else error
    if event["type"] == "response.failed" or error is event:
        body = {"error": detail}
    else:
        body = {**event, "error": detail}
    failure = StreamFailure(code or kind, json.dumps(body), incremental=incremental, event=event)
    if incremental and not started and _ws_rejected(event, error, failure):
        raise _WSRejected()
    return failure


def _ws_rejected(event: dict[str, Any], error: dict[str, Any], failure: StreamFailure) -> bool:
    """Only retry a rejected parent or invalid input, never a throttle, auth or service failure."""
    response = event.get("response") or {}
    if response.get("usage") or response.get("output"):
        return False
    allowed = ("400", "404", "422")
    if event.get("status") is not None and _ws_status(event["status"]) not in allowed:
        return False
    for value in (event.get("code"), error.get("code"), error.get("status")):
        status = _ws_status(value)
        if status is not None and status not in allowed:
            return False
    code = error.get("type") if _ws_status(failure.code) else failure.code
    if code in ("previous_response_not_found", "websocket_connection_limit_reached", "invalid_request_error",
                "context_length_exceeded", "invalid_value", "invalid_previous_response_id", "validation_error"):
        return True
    if code == "unsupported_parameter":
        return (error.get("param") or event.get("param")) == "previous_response_id"
    # Even a gateway-specific error can explicitly diagnose a broken image. Don't let
    # incidental image references override a known auth, throttle or service failure.
    if code in NON_RETRYABLE_CODES or code in SERVICE_ERROR_CODES:
        return False
    return INVALID_IMAGE.search(failure.body) is not None


def ws_continuation(agent: Any) -> bool:
    return agent.cfg.get("websocket_continuation") is True and agent.cfg.get("reasoning_effort") != "persistent"


def _ws_close(agent: Any, code: int, started: bool) -> None:
    agent._network_trace["close_code"] = code
    if code == 1009 and not started:
        raise _wsclient().MessageTooLarge("WebSocket message too large (close 1009).") from None


def _send_create(agent: Any, ws: Any, request: dict[str, Any], incremental: bool, reason: str) -> int:
    ws_mod = _wsclient()
    before = time.monotonic()
    try:
        return ws.send_json(request)
    except (ws_mod.MessageTooLarge, ws_mod.Closed, OSError) as exc:
        agent._check_cancel()
        skipped = isinstance(exc, ws_mod.MessageTooLarge)
        reply = None if skipped else ws.pending_rejection()
        agent._check_cancel()
        # sendall cannot tell us how many bytes made it onto the wire. Keep failed attempts
        # separate from websocket_send, including when a rejection leads to a successful retry.
        code = reply if isinstance(reply, int) else None
        if skipped:
            agent._network_trace["phase"] = "preflight"
        agent.trace.note(agent._req, "websocket_send_failed", incremental=incremental, reason=reason or "initial",
                         items=len(request["input"]), phase="preflight" if skipped else "write",
                         planned_bytes=ws.last_json_bytes, limit_bytes=ws.max_message_bytes,
                         elapsed_ms=round((time.monotonic() - before) * 1000), close_code=code,
                         cause=type(exc).__name__, errno=getattr(exc, "errno", None))
        if code is not None:
            _ws_close(agent, code, started=False)
        if isinstance(reply, dict):
            try:
                failure = _ws_error(reply, incremental, started=False)
            except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
                pass  # A malformed error can't supersede the original write failure.
            else:
                if failure.code is None or isinstance(failure.code, (str, int, float)):
                    raise failure from None
        if skipped or not incremental:
            raise
        raise StreamInterrupted(f"the reused WebSocket failed while sending ({exc})") from None


class Responses:
    """OpenAI Responses API (also the ChatGPT sign-in route). The transcript is the `input` item list."""

    name = transcript_format = RESPONSES
    PERSISTENT_MODELS = {"gpt-6.3-astra"}
    TIMING = ("reasoning_deadline", "current_time_reminder", "clock_call", "clock_call_output")
    api_base = "https://api.openai.com/v1"
    api_key_env = "OPENAI_API_KEY"
    _parent: _WSParent | None = None
    image_part = "an input_image part"
    transcript_schema = (
        "Common `type` values are message (role, content array), reasoning, function_call (name, arguments as\n"
        "a JSON string) and function_call_output (output). Calls and results share call_id."
    )
    custom_transcript_schema = (
        "Common `type` values are message (role, content array), reasoning, custom_tool_call (name, input as\n"
        "raw Python source) and custom_tool_call_output (output). Calls and results share call_id."
    )

    def close(self) -> None:
        parent, self._parent = self._parent, None
        if parent is not None:
            parent.ws.close()

    rest = close       # Never hold a connection open waiting for the person's next message.

    def user(self, parts: list[dict[str, Any]]) -> dict[str, Any]:
        return {"type": "message", "role": "user", "content": parts}

    def note(self, text: str) -> dict[str, Any]:
        return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}

    def add_note(self, agent: Any, text: str) -> None:
        agent.items.append(self.note(text))

    @staticmethod
    def _unanswered(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # The same session may contain both wire formats, even for the same tool name.
        pending = {}
        for item in items:
            kind, call_id = item.get("type"), item.get("call_id")
            if not valid_call_id(call_id):
                continue
            if kind in RESPONSE_CALLS:
                pending[kind + "_output", call_id] = item
            elif kind in RESPONSE_RESULTS:
                pending.pop((kind, call_id), None)
        return list(pending.values())

    def open_calls(self, items: list[dict[str, Any]]) -> list[str]:
        return [item.get("call_id") for item in self._unanswered(items)]

    def pair_calls(self, items: list[dict[str, Any]], text: str) -> int:
        """Each output goes after the run of calls and outputs its call belongs to."""
        missing = {id(item) for item in self._unanswered(items)}
        if not missing:
            return 0
        out: list[dict[str, Any]] = []
        pending = []
        for it in items:
            if it.get("type") not in RESPONSE_CALLS + RESPONSE_RESULTS:
                out.extend(pending)
                pending.clear()
            out.append(it)
            if id(it) in missing:
                pending.append(self.tool_result(it.get("call_id"), text, custom=it["type"] == "custom_tool_call"))
        items[:] = out + pending
        return len(missing)

    def tool_result(self, call_id: str, output: str, *, custom: bool = False) -> dict[str, Any]:
        kind = "custom_tool_call_output" if custom else "function_call_output"
        return {"type": kind, "call_id": call_id, "output": output}

    def digest(self, resp: dict[str, Any], keep_reasoning: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        kept: list[dict[str, Any]] = []
        calls = []
        text = ""
        output = resp.get("output") or []
        # Completed attempts incur usage, even if none of their calls can be safely dispatched. Use the
        # bounded empty-reply retry after accounting and refusal handling, not a transport retry.
        if not _valid_calls(output):
            return [i for i in output if isinstance(i, dict) and i.get("role") == "user"], [], ""
        for it in output:
            t = it.get("type")
            if t in RESPONSE_RESULTS:
                # Only the local executor can supply the result of a tool call.
                continue
            if t == "reasoning":
                if keep_reasoning and it.get("encrypted_content"):
                    kept.append({k: it[k] for k in ("type", "id", "summary", "encrypted_content", "content") if k in it})
            elif t == "message" and it.get("role") == "user":     # steered in mid-turn: the person's words
                kept.append(it)
            elif t == "message":
                msg = {"type": "message", "role": it.get("role", "assistant"), "id": it.get("id"),
                       "content": it.get("content", [])}
                if isinstance(it.get("phase"), str) and it["phase"]:
                    msg["phase"] = it["phase"]
                kept.append(msg)
                text += _text(it.get("content"))
            elif t in RESPONSE_CALLS:
                custom = t == "custom_tool_call"
                field = "input" if custom else "arguments"
                native = {k: it[k] for k in ("type", "id", "call_id", "name", field) if k in it}
                call = {"call_id": it.get("call_id"), "name": it.get("name"), "arguments": _response_arguments(it)}
                if custom:
                    call["custom"] = True
                    # A truncated prefix may itself be valid Python with side effects.
                    if resp.get("status") != "completed" or it.get("status", "completed") != "completed":
                        call["invalid"] = "the response was cut off before this call was complete; it was not run"
                    if not isinstance(it.get("input"), str):
                        native["input"] = ""  # Never resend a non-text input in the next request.
                kept.append(native)
                calls.append(call)
            else:
                kept.append(it)
        return kept, calls, text

    def strip_images(self, items: list[dict[str, Any]]) -> int:
        removed = 0
        for it in items:
            content = it.get("content")
            if not isinstance(content, list):
                continue
            kept: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "input_image":
                    removed += 1
                    kept.append({"type": "input_text", "text": IMAGE_REMOVED})
                else:
                    kept.append(part)
            it["content"] = kept
        return removed

    def strip_reasoning(self, items: list[dict[str, Any]], *,
                        keep_prefix_of: list[dict[str, Any]] | None = None) -> int:
        # Replaying reasoning outside its original prefix can cause prefix_mismatch even for later responses.
        prefix = 0
        for old, new in zip(keep_prefix_of or (), items):
            if old != new:
                break
            prefix += 1
        before = len(items)
        items[prefix:] = [it for it in items[prefix:] if it.get("type") != "reasoning"]
        return before - len(items)

    @staticmethod
    def prune_transformations(items: list[dict[str, Any]], entries: list[Any],
                              keep_ids: set[str] | None = None) -> int:
        """Drop reasoning items the API already removed from the request (prefix or organization mismatch)."""
        removed_ids = {
            e["id"] for e in entries
            if isinstance(e, dict) and e.get("type") == "reasoning" and e.get("action") == "removed"
            and isinstance(e.get("id"), str) and e["id"]
        }
        if keep_ids:
            removed_ids -= keep_ids
        if not removed_ids:
            return 0
        kept = [it for it in items
                if not (isinstance(it, dict) and it.get("type") == "reasoning" and it.get("id") in removed_ids)]
        dropped = len(items) - len(kept)
        if dropped:
            items[:] = kept
        return dropped

    # Output items go back without their IDs: with store=false nothing refers to them, and an
    # upstream that pools connections rejects an ID minted on another connection
    # ("input item ID does not belong to this connection", 2 of 6 replays of one request, 0 of 6 without IDs).
    UNSENT_ID = ("message", "reasoning", *RESPONSE_CALLS)

    @staticmethod
    def sendable(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """What of the transcript can go out. With store=false a reasoning item verifies only by its encrypted content,
        so one without it (cut off, or written by hand) would fail every later request; it stays in the transcript."""
        return [it for it in items if not (it.get("type") == "reasoning" and not it.get("encrypted_content"))
                and (it.get("type") not in RESPONSE_CALLS + RESPONSE_RESULTS or valid_call_id(it.get("call_id")))]

    def body(self, agent: Any, plan: bool) -> dict[str, Any]:
        cfg = agent.cfg
        effort = cfg.get("reasoning_effort") or "medium"
        persistent = effort == "persistent"
        items = [{k: v for k, v in it.items() if k != "id"} if it.get("type") in self.UNSENT_ID and "id" in it else it
                 for it in self.sendable(_wire_items(imagefiles.outgoing(agent, self.transcript_format)))
                 if persistent or it.get("type") not in self.TIMING]
        status = agent.meta.get("pending_status_line")
        if status and model_status_enabled(cfg):
            # Keep even queued messages and attachments in the stable prefix when this reading expires.
            items.append(self.note(status))
        tools = agent.tools
        body: dict[str, Any] = {
            "model": deployment(cfg["model"], cfg.get("accounts")), "instructions": agent.prompt, "input": items,
            "tools": tools,
            "parallel_tool_calls": bool(cfg.get("parallel_tool_calls", True)) and not any(
                t["type"] == "custom" for t in tools),
            "reasoning": {"effort": effort},
            "store": False, "include": ["reasoning.encrypted_content"],
            "stream": bool(cfg.get("stream", True)) or plan,       # a ChatGPT sign-in requires streaming
        }
        separate_summary = getattr(agent, "_compacting", False) and not getattr(agent, "extends_conversation", False)
        # Astra renders top-level instructions after the last cacheable message. Keep the prefix off the transcript.
        if (cfg.get("cache_instructions") is True and body["model"] == "gpt-6.3-astra" and agent.prompt
                and not persistent and not separate_summary):
            items.insert(0, self.note(agent.prompt))
            body["instructions"] = ""
        if persistent:
            # A separate summary request must not start its own clock. The task replays its original cutoff.
            if getattr(agent, "_compacting", False):
                body.pop("reasoning")
            else:
                body["reasoning"] = {"experimental": {"persistent": {"deadline": "24h"}}}
                body["tools"] = [*tools, {"type": "clock"}]
        if cfg.get("service_tier") is not None:
            body["service_tier"] = cfg["service_tier"]
        if cfg.get("reasoning_summary") and "reasoning" in body:
            body["reasoning"]["summary"] = cfg["reasoning_summary"]
        if cfg.get("prompt_cache_key", True):
            body["prompt_cache_key"] = agent.meta["session_id"]
        if cfg.get("max_output_tokens") and not plan:            # rejected with a ChatGPT sign-in
            body["max_output_tokens"] = int(cfg["max_output_tokens"])
        return body

    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        cfg = agent.cfg
        body = self.body(agent, kind == "chatgpt")
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if cfg.get("prompt_cache_key", True):
            # Session affinity. Without this header the ChatGPT sign-in route sent each call to a different cache:
            # 0 of 4 calls hit it on a 8K-token prefix; with it, 98% of the prefix was cached (2026-10-11).
            headers["session_id"] = str(uuid.UUID(agent.meta["session_id"]))
        url = str(cfg["api_base"]).rstrip("/") + "/responses"
        agent.sending(body, "input")
        if self.steerable(agent):
            ws = _wsclient()
            if agent._ws_probing:
                agent.trace.note(agent._req, "websocket_recovery")
            try:
                return self.send_ws(agent, url, headers, body)
            except ws.MessageTooLarge as exc:
                agent._check_cancel()
                # Even a completed write can be rejected before there's any output for the UI to clear.
                agent._response_started = False
                # A later trim can fit even if the very first request didn't.
                agent.fallback_http(str(exc), exc, recoverable=True)
            except ws.HandshakeError as exc:
                agent._check_cancel()
                retry_after = _retry_after(exc.headers)
                # A transient gateway failure on a probe shouldn't cost the working HTTP request its retries.
                gateway = (agent._ws_probing and 500 <= exc.status < 600 and retry_after is None
                           and _auth.error_code(exc.body) not in NON_RETRYABLE_CODES and not overflow(exc))
                if exc.status in (401, 429) or (exc.status >= 500 and not gateway):
                    raise HTTPStatusError(exc.status, exc.body, retry_after) from None
                # Not Implemented and HTTP Version Not Supported are explicit refusals.
                transient = gateway and exc.status not in (501, 505)
                agent.fallback_http(f"WebSocket mode refused (HTTP {exc.status}).", exc, recoverable=transient)
            except (ws.Closed, OSError, TimeoutError) as exc:
                agent._check_cancel()
                if agent._response_started:
                    # A local failure (e.g. writing the trace) after sending must not start a second generation.
                    raise
                # Corporate proxies or firewalls often block WebSocket upgrades or direct TCP; fall back to HTTP SSE.
                permanent = isinstance(exc, (ssl.SSLCertVerificationError, ws.ProtocolError))
                transient = (agent._ws_worked or agent._ws_probing) and not permanent
                agent.fallback_http(f"WebSocket connection failed ({exc}).", exc, recoverable=transient)
        agent._last_transport = "http"
        agent._response_started = False
        # This is a backend-specific HTTP feature, not a WebSocket extension or an API-key default.
        zstd = cfg.get("http_zstd") is True and kind == "chatgpt" and url == _auth.RESOURCE + "/responses"
        out = _post(agent, url, headers, body, lambda resp: read_stream(resp, agent._on_stream), zstd)
        # read_stream returns only a completed or incomplete response; a service that ignored "stream" (or a JSON
        # route) answers with one object, which must be one too.
        return check_json_reply(out, lambda d: d.get("status") in ("completed", "incomplete")
                                and isinstance(d.get("output", []), list))


    def steerable(self, agent: Any, *, ignore_fallback: bool = False) -> bool:
        """Whether this call goes over the WebSocket mode, where a message typed while the model works steers the
        running response (`response.steer`) instead of waiting for the next call. Only for an interface someone types
        into, and by default only where it exists: the GPT-6 family at OpenAI itself. `mid_turn_steering`: "auto",
        true or false."""
        cfg = agent.cfg
        setting = cfg.get("mid_turn_steering", "auto")
        if not ignore_fallback and getattr(agent, "_ws_off", False):
            return False
        if setting in (False, "off") or not getattr(agent, "steerable", False):
            return False
        if setting in (True, "on"):
            return True
        host = urllib.parse.urlparse(str(cfg.get("api_base") or "")).hostname
        slug = str(cfg.get("model") or "").split("/")[-1].lower()
        return host == "api.openai.com" and bool(re.match(r"gpt-(?:[6-9]|\d{2,})(?:[.\-]|$)", slug))

    def send_ws(self, agent: Any, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        """Borrow the last response's socket only for an exact extension of its input and output.
        Keep hashes, not a second copy of the images or references into the editable transcript."""
        enabled = ws_continuation(agent)
        params = {k: v for k, v in body.items() if k != "input"}
        fragmentation = agent.cfg.get("websocket_fragmentation") is True
        compression = agent.cfg.get("websocket_compression") is True
        settings = (fingerprint([url, headers, response_timeout(agent), params, fragmentation, compression])
                    if enabled else "")
        items = [fingerprint(item) for item in body["input"]] if enabled else []
        request = {k: v for k, v in params.items() if k not in ("stream", "background")}
        request["type"] = "response.create"
        ws_mod = _wsclient()
        with _SocketTracker(agent) as tracker:
            agent._last_transport = "websocket"
            parent, self._parent = self._parent, None
            reason = "initial" if enabled or fragmentation or compression else ""
            if parent is not None:
                try:
                    reason = parent.mismatch(settings, items, tracker)
                except BaseException:
                    parent.ws.close()
                    raise
                if reason:
                    parent.ws.close()
                    parent = None
            while True:
                agent._response_started = False
                agent._network_trace = {"transport": "websocket", "phase": "connect"}
                if parent is not None:
                    ws, opened = parent.ws, parent.opened
                    reason = "extension"
                    create = {**request, "previous_response_id": parent.response_ids[-1],
                              "input": body["input"][len(parent.prefix):]}
                else:
                    agent._check_cancel()
                    opened = time.time()
                    ws = ws_mod.WebSocket("ws" + url[len("http"):] if url.startswith("http") else url, headers,
                                          timeout=response_timeout(agent), on_socket=tracker.track,
                                          check_cancel=getattr(agent, "_check_cancel", None),
                                          fragmentation=fragmentation, compression=compression)
                    create = {**request, "input": body["input"]}
                try:
                    agent._check_cancel()
                    result, clean = self._exchange_ws(agent, ws, tracker, create, parent, reason)
                    agent._ws_worked = True
                    agent._ws_retry_at = None
                    if enabled and clean:
                        output = _ws_output(result)
                        if output:
                            ids = parent.response_ids if parent is not None else ()
                            calls = parent.call_items if parent is not None else {}
                            for item in result["output"]:
                                if item["type"] in RESPONSE_CALLS:
                                    calls.setdefault(item["call_id"], set()).add(item.get("id"))
                            self._parent = _WSParent(ws, opened, settings, items + output, (*ids, result["id"]), calls)
                    return result
                except _WSRejected:
                    # Only an explicit rejection before generation. A lost reply takes the normal bounded retry path.
                    parent, reason = None, "rejected"
                    agent._requested_at_ms = int(time.time() * 1000)
                finally:
                    if self._parent is None:
                        ws.close()

    def _exchange_ws(self, agent: Any, ws: Any, tracker: _SocketTracker, request: dict[str, Any],
                     parent: _WSParent | None, reason: str) -> tuple[dict[str, Any], bool]:
        """One model call over a WebSocket, steerable while it runs. A message the person sends meanwhile goes out as
        `response.steer`; once accepted, the service ends the response at its current item and continues in a new
        one that has the message. The responses of such a chain come back as one: their output items in order, with
        each steered message as a user message where it went in (`_steered` lists them, so the agent takes them out
        of its inbox), and the last one's status and usage (the earlier ones are counted here). A response that ends
        in a tool call is not continued by the service: what was steered at it stays in the inbox for the next call."""
        ws_mod = _wsclient()
        incremental = parent is not None
        interleaved = False
        started = False
        lock = threading.Lock()
        state: dict[str, Any] = {"current": None, "pending": [], "accepted": [], "early": [],
                                 "open": True, "steered": False}
        requested_at_ms = agent._requested_at_ms

        def send_steer(text: str) -> bool:        # with the lock held
            state["steered"] = True    # Even a failed steer can leave late events on the connection.
            sent_at_ms = int(time.time() * 1000)
            try:
                ws.send_json({"type": "response.steer", "previous_response_id": state["current"], "input": text})
            except Exception:  # noqa: BLE001  -- not steered: it waits in the inbox for the next call
                return False
            state["pending"].append((text, sent_at_ms))
            return True

        def steer(text: str) -> bool:
            with lock:
                if not state["open"]:
                    return False
                if state["current"] is None:      # before the response has an id: sent as soon as it has one
                    state["early"].append(text)
                    return True
                return send_steer(text)

        output: list[dict[str, Any]] = []
        consumed: list[str] = []
        stream = _ResponseStream()
        last: dict[str, Any] | None = None
        streaming = True                                  # a response of the chain is under way
        agent._resp = ws
        watch = _StallWatch(tracker, stall_timeout(agent))     # recv_json answers pings without returning
        try:
            agent.set_steering(steer)
            agent._network_trace["phase"] = "send"
            size = _send_create(agent, ws, request, incremental, reason)
            agent._response_started = True
            agent._network_trace["phase"] = "response"
            if reason:
                agent.trace.note(agent._req, "websocket_send", incremental=incremental, reason=reason,
                                 items=len(request["input"]), bytes=size, limit_bytes=ws.max_message_bytes,
                                 frames=ws.last_frames, payload_bytes=ws.last_payload_bytes, compression=ws.compression)
            watch.start()
            while True:
                try:
                    d = ws.recv_json()
                except (ws_mod.Closed, OSError) as exc:
                    if watch.fired:       # like a silent socket: a retry here, not the fallback to HTTP
                        raise StreamInterrupted(f"the WebSocket stalled: {watch.error()}") from None
                    if isinstance(exc, ws_mod.ProtocolError):
                        raise StreamProtocolError(f"WebSocket protocol error ({exc}).") from None
                    if isinstance(exc, ws_mod.Closed) and exc.code is not None:
                        _ws_close(agent, exc.code, started)
                    raise StreamInterrupted(f"the WebSocket closed before the response finished ({exc})") from None
                watch.data()
                if not isinstance(d, dict):
                    continue
                kind = str(d.get("type") or "")
                failure = None
                if kind in ("error", "response.failed"):
                    failure = _ws_error(d, incremental, started)
                if kind.startswith("response."):
                    started = True
                ended = False
                if kind == "response.steer.accepted":
                    with lock:
                        if state["pending"]:
                            state["accepted"].append(state["pending"].pop(0))
                elif kind == "response.steer.failed":
                    with lock:
                        if state["pending"]:
                            state["pending"].pop(0)
                else:
                    if parent is not None and not parent.matches_event(kind, d, state["current"], streaming):
                        agent._check_cancel()
                        # Drop foreign items before listeners see them, but let a matched refusal end the
                        # turn. On a bad response boundary we cannot count on another terminal event.
                        boundary = kind in ("response.created", "response.completed", "response.incomplete")
                        if boundary and not stream.refused:
                            raise StreamInterrupted("unmatched response on the reused WebSocket")
                        interleaved = True
                        continue
                    if kind == "response.created":
                        with lock:
                            if state["current"] is not None:      # a continuation: it carries what was steered in
                                accepted, state["accepted"] = state["accepted"], []
                                # Only a uniquely matched steer establishes a continuation's request time.
                                requested_at_ms = accepted[0][1] if len(accepted) == 1 else None
                                for text, _ in accepted:
                                    output.append(self.user([{"type": "input_text", "text": text}]))
                                    consumed.append(text)
                            state["current"] = (d.get("response") or {}).get("id")
                            early, state["early"] = state["early"], []
                            for text in early:
                                send_steer(text)
                        stream, streaming = _ResponseStream(), True
                    # Drain a contaminated attempt for refusals and usage, not for display.
                    if interleaved:
                        agent._check_cancel()
                    else:
                        agent._on_stream(kind, d)
                    stream.add(kind, d)
                    if kind in ("response.completed", "response.incomplete"):
                        final = stream.finish(kind, d)
                        agent.observe_usage(final.get("usage") or {}, requested_at_ms)
                        if last is not None:
                            agent.account(last)               # an earlier response of the chain
                        items = final.get("output") or []
                        # Only the assembled output can dispatch tools. Checking earlier could retry
                        # a refusal or reject an item superseded by a later done event.
                        if (parent is not None and refusal_details(final) is None
                                and (interleaved or any(parent.replays_call(item) for item in items))):
                            agent.account(final)
                            raise StreamInterrupted("interleaved response or replayed call on the reused WebSocket")
                        output.extend(items)
                        last, streaming = final, False
                        ended = True
                    elif failure is not None:
                        raise failure
                if not streaming and (ended or kind.startswith("response.steer.")):
                    with lock:
                        calls = any(isinstance(it, dict) and it.get("type") in RESPONSE_CALLS
                                    for it in last.get("output") or [])
                        waiting = state["pending"] or state["accepted"]
                        if calls or refusal_details(last) is not None or not waiting:
                            # Only continue a single unambiguous generation. A terminal event may omit output,
                            # but if present it must agree with the items we assembled from the stream.
                            terminal = (d.get("response") or {}).get("output")
                            clean = (ended and not state["steered"] and stream.complete_for_reuse()
                                     and state["current"] == last.get("id") and (not terminal or terminal == output))
                            state["current"], state["open"] = None, False   # what is left waits in the inbox
                            break
                        # else a steer is still to be answered, or its continuation is still to come
        finally:
            watch.stop()
            with lock:
                state["open"] = False
            agent.set_steering(None)
            agent._resp = None
        result = dict(last or {})
        result["output"] = output
        result["_steered"] = consumed
        return result, clean and not watch.fired


def _wsclient() -> Any:
    try:
        from . import wsclient
    except ImportError:                  # the runtime run as a script: its own directory holds the siblings
        import wsclient  # type: ignore[no-redef]
    return wsclient


def _abort_socket(sock: Any) -> None:
    """Wake a thread blocked in connect/handshake/recv without waiting for a socket timeout."""
    _osutil.abort_socket(sock)


class _SocketTracker:
    """Tracks live sockets of one in-flight call so cancel() cuts it even before response headers arrive."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self._lock = threading.Lock()
        self._socks: list[Any] = []
        self._aborted = False

    def track(self, sock: Any) -> Any:
        if sock is None:
            return sock
        with self._lock:
            if self._aborted or (hasattr(self.agent, "_cancel") and self.agent._cancel.is_set()):
                _abort_socket(sock)
                raise OSError("cancelled")
            self._socks.append(sock)
        return sock

    def abort(self) -> None:
        with self._lock:
            self._aborted = True
            live = list(self._socks)
        for sock in live:
            _abort_socket(sock)

    def __enter__(self) -> _SocketTracker:
        setter = getattr(self.agent, "_set_abort", None)
        if setter is not None:
            setter(self.abort)
        return self

    def __exit__(self, *_: Any) -> None:
        setter = getattr(self.agent, "_set_abort", None)
        if setter is not None:
            setter(None)


_KEEPALIVE_DATA = re.compile(rb'data:\s*\{\s*"type"\s*:\s*"(?:ping|keepalive)"')


class _StallWatch:
    """The idle limit of a stream, counted in reply data rather than in bytes.

    The socket timeout is reset by anything that arrives, and a service (or a proxy in front of it) that has stopped
    producing a reply can go on sending keep-alives for hours: SSE comments, ping events, WebSocket pings. The call
    then neither fails nor is retried, and the session waits until the person stops it. data() is called for what
    belongs to the reply; once none has come for *limit* seconds (stall_timeout) the call's sockets are cut, and
    what the blocked read then reports becomes the timeout a silent connection would have raised."""

    def __init__(self, tracker: _SocketTracker, limit: float) -> None:
        self._tracker, self._limit = tracker, limit
        self._seen = time.monotonic()
        self._lock = threading.Lock()
        self._done = threading.Event()
        self.fired = False

    def data(self) -> None:
        self._seen = time.monotonic()

    def lines(self, lines: Any) -> Iterator[bytes]:
        """The lines of an SSE body, counting as data the `data:` lines of everything but a ping or keepalive event."""
        for raw in lines:
            if raw.startswith(b"data:") and not _KEEPALIVE_DATA.match(raw):
                self.data()
            yield raw
        self.ended()

    def ended(self) -> None:
        """The stream ended without an error: a socket cut here can read as a clean end of the body."""
        if self.fired:
            raise self.error()

    def error(self) -> StreamStalled:
        return StreamStalled(f"only keep-alives and no reply data for {self._limit:g} s")

    def _run(self) -> None:
        while True:
            left = self._seen + self._limit - time.monotonic()
            if left > 0:
                if self._done.wait(left):
                    return
                continue
            with self._lock:                     # not after the call is over: its sockets are no longer ours to cut
                if self._done.is_set():
                    return
                self.fired = True
            self._tracker.abort()
            return

    def start(self) -> _StallWatch:
        self.data()
        threading.Thread(target=self._run, name="stream-stall-watch", daemon=True).start()
        return self

    def stop(self) -> None:
        with self._lock:
            self._done.set()

    def __enter__(self) -> _StallWatch:
        return self.start()

    def __exit__(self, _kind: Any, exc: Any, _tb: Any) -> None:
        self.stop()
        # A failure the service reported is kept; anything else after the cut is the cut itself.
        if self.fired and isinstance(exc, Exception) and not isinstance(exc, (StreamFailure, HTTPStatusError)):
            raise self.error() from None


def _abortable_opener(tracker: _SocketTracker, network: dict[str, Any]) -> urllib.request.OpenerDirector:
    return _auth.api_opener(track=tracker.track, check_cancel=getattr(tracker.agent, "_check_cancel", None),
                            progress=network)


class _TrackedNetStream:
    """Wraps an httpcore NetworkStream so raw and TLS-upgraded sockets are registered for cancel()."""

    def __init__(self, inner: Any, track: Callable[[Any], Any]) -> None:
        self._inner = inner
        self._track = track
        sock = getattr(inner, "_sock", None)
        if sock is None and hasattr(inner, "get_extra_info"):
            sock = inner.get_extra_info("socket")
        track(sock)

    def start_tls(self, *args: Any, **kwargs: Any) -> Any:
        return _TrackedNetStream(self._inner.start_tls(*args, **kwargs), self._track)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _hook_httpx_sockets(client: Any, tracker: _SocketTracker) -> None:
    http_client = getattr(client, "_client", None)
    if http_client is None:
        return
    transports = [getattr(http_client, "_transport", None)]
    mounts = getattr(http_client, "_mounts", None)
    if isinstance(mounts, dict):
        transports.extend(mounts.values())
    seen: set[int] = set()
    for transport in transports:
        backend = getattr(getattr(transport, "_pool", None), "_network_backend", None)
        if backend is None or id(backend) in seen or not hasattr(backend, "connect_tcp"):
            continue
        seen.add(id(backend))
        orig = backend.connect_tcp

        def connect_tcp(*args: Any, _orig: Any = orig, **kwargs: Any) -> Any:
            return _TrackedNetStream(_orig(*args, **kwargs), tracker.track)

        backend.connect_tcp = connect_tcp


def _post(agent: Any, url: str, headers: dict[str, str], body: dict[str, Any], read_stream: Any,
          use_zstd: bool = False) -> dict[str, Any]:
    """POST a JSON body; read a stream when one was asked for (the ChatGPT route sends no Content-Type), else JSON."""
    data = json.dumps(body).encode("utf-8")
    if use_zstd:
        if sys.version_info >= (3, 14):
            try:
                import compression.zstd as zstd
            except ImportError:
                pass  # Optional even on Python 3.14, e.g. in minimal container builds.
            else:
                data = zstd.compress(data, level=3)
                headers = {**headers, "Content-Encoding": "zstd"}
        agent.trace.note(agent._req, "http_upload", encoding=headers.get("Content-Encoding", "identity"),
                         planned_bytes=len(data))
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    if not req.has_header("User-agent"):
        req.add_header("User-Agent", agent.user_agent)
    try:
        with _SocketTracker(agent) as tracker:
            agent._network_trace = {}
            opener = _abortable_opener(tracker, agent._network_trace)
            with opener.open(req, timeout=response_timeout(agent)) as resp:
                agent._response_started = True
                agent._resp = resp
                try:
                    request_id = resp.headers.get("X-Request-Id")
                    if isinstance(request_id, str) and _ERROR_ID.fullmatch(request_id):
                        agent._network_trace["request_id"] = request_id
                    ctype = resp.headers.get("Content-Type") or ""
                    if "event-stream" in ctype or (body.get("stream") and "json" not in ctype):
                        try:
                            with _StallWatch(tracker, stall_timeout(agent)) as watch:
                                return read_stream(watch.lines(resp))
                        except StreamFailure as exc:
                            if exc.retry_after is None:
                                exc.retry_after = _retry_after(resp.headers)
                            raise
                    return json.loads(resp.read().decode("utf-8"))
                finally:
                    agent._resp = None
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            exc.close()
            raise HTTPStatusError(exc.code, _REDIRECT_ERROR) from None
        raise HTTPStatusError(exc.code, exc.read().decode("utf-8", "replace"), _retry_after(exc.headers)) from None


# ----------------------------------------------------------------------------------------------------------------- #
_INTERLEAVED_HOSTS = ("deepseek.com", "moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com", "bigmodel.cn", "z.ai",
                      "minimax.io", "minimax.cn", "minimaxi.com", "aliyuncs.com", "qwencloud.com")
_INTERLEAVED_RE = re.compile(
    r"^(?:deepseek-(?:reasoner|r\d|v3\.2|v[4-9]|flash)|kimi-k[2-9]|glm-(?:4\.[5-9]|[5-9])|"
    r"minimax-m[2-9]|qwen[3-9]|qwq)", re.I)
_MISTRAL_MODELS = ("mistral", "codestral", "devstral", "ministral", "pixtral")


def _chat_target(api_base: Any, model: Any) -> tuple[str, str, str]:
    host = (urllib.parse.urlparse(str(api_base or "")).hostname or "").lower()
    raw = str(model or "").lower()
    slug = raw.rsplit("/", 1)[-1].split("@", 1)[0]
    return host, raw, slug


def _chat_sends_reasoning(setting: Any, host: str, slug: str, items: list[dict[str, Any]]) -> tuple[bool, bool]:
    """(send_reasoning, fill_empty_on_tool_calls). DeepSeek, Moonshot/Kimi, Z.ai/GLM, MiniMax and Qwen expect earlier
    `reasoning_content` back during tool-call turns (DeepSeek and Kimi reject a missing field with HTTP 400); OpenRouter
    verifies `reasoning_details`. Generic compatible servers often reject unknown fields on assistant messages."""
    interleaved = (any(host.endswith(h) for h in _INTERLEAVED_HOSTS)
                   or bool(_INTERLEAVED_RE.match(slug))
                   or any(isinstance(i, dict) and i.get("reasoning_details") for i in items))
    fill_empty = (any(host.endswith(h) for h in ("deepseek.com", "moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com",
                                                 "bigmodel.cn", "z.ai"))
                  or bool(re.match(r"^(?:deepseek-(?:reasoner|r\d|v[4-9])|kimi-k[2-9]|glm-)", slug)))
    if setting in (True, "on", "true", "always"):
        return True, fill_empty
    if setting in (False, "off", "false", "never"):
        return False, False
    return interleaved or "openrouter.ai" in host, fill_empty


def _chat_effort(effort: Any, host: str, slug: str) -> dict[str, Any]:
    """Use the provider's field names without changing effort levels. `request_extra` overrides these fields."""
    if not effort:
        return {}
    eff = str(effort)
    off = eff in ("none", "off")
    if "openrouter.ai" in host:
        return {"reasoning": {"effort": "none" if off else eff}}
    if host.endswith(".mistral.ai") and slug.startswith("deepseek-v4"):
        # Hosted DeepSeek takes Mistral's effort field, not the native DeepSeek thinking toggle.
        return {"reasoning_effort": "none" if off else eff}
    if host.endswith("deepseek.com") or slug.startswith(("deepseek-reasoner", "deepseek-v3.2", "deepseek-v4")):
        if off:
            return {"thinking": {"type": "disabled"}}
        out: dict[str, Any] = {"thinking": {"type": "enabled"}}
        if slug.startswith(("deepseek-v4", "deepseek-flash")):
            out["reasoning_effort"] = eff
        return out
    if host.endswith(("moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com")) or slug.startswith(("kimi-k2", "kimi-k3")):
        if slug.startswith("kimi-k3"):
            return {} if off else {"reasoning_effort": eff}
        if slug.startswith("kimi-k2.7"):
            return {"thinking": {"type": "enabled"}}
        if slug.startswith(("kimi-k2.5", "kimi-k2.6")):
            return {"thinking": {"type": "disabled" if off else "enabled"}}
        return {}
    if host.endswith(("bigmodel.cn", "z.ai")) or slug.startswith(("glm-4.5", "glm-4.6", "glm-4.7", "glm-5")):
        if re.match(r"glm-(?:5\.[3-9]|[6-9])", slug):     # GLM-5.3 and later always think; disabled -> error
            return {"thinking": {"type": "enabled"}} if off else {"thinking": {"type": "enabled"},
                                                                  "reasoning_effort": eff}
        if slug.startswith("glm-5.2") and not off:
            return {"thinking": {"type": "enabled"}, "reasoning_effort": eff}
        return {"thinking": {"type": "disabled" if off else "enabled"}}
    if slug == "minimax-m4" and host in ("api.minimax.io", "api.minimax.cn", "api.minimaxi.com"):
        # M4 always reasons adaptively; off/none are not valid effort values.
        return {"reasoning_effort": eff} if eff in ("low", "medium", "high", "xhigh", "max") else {}
    if host.endswith(("minimax.io", "minimax.cn", "minimaxi.com")) or slug.startswith(("minimax-m2", "minimax-m3")):
        if slug.startswith("minimax-m3.1"):                # always thinks, low to max; disabled/none -> 400
            return {} if off else {"reasoning_effort": eff}
        if slug.startswith("minimax-m3"):
            return {"thinking": {"type": "disabled" if off else "adaptive"}}
        return {}                                              # MiniMax-M2.x always thinks
    if host.endswith(("aliyuncs.com", "qwencloud.com")):
        if off:
            return {"enable_thinking": False}
        qwen_out: dict[str, Any] = {"enable_thinking": True}
        if slug.startswith(("qwen3.8", "qwen4")):
            qwen_out["reasoning_effort"] = eff
        return qwen_out
    if host.endswith("mistral.ai") or slug.startswith(("mistral-large-4", "mistral-medium-26", "mistral-medium-3")):
        if slug.startswith("mistral-large-4"):
            return {} if off else {"reasoning_effort": eff}
        if slug.startswith(("mistral-medium-26", "mistral-medium-3")):
            return {"reasoning_effort": "none" if off else eff}
        return {}
    if host.endswith("groq.com") and slug.startswith(("gpt-oss", "qwen3")):
        if off:
            return {"reasoning_effort": "none"} if slug.startswith("qwen3") else {}
        return {"reasoning_effort": eff}
    if ("generativelanguage.googleapis.com" in host or slug.startswith(("gemini-2.5", "gemini-3", "gemini-4",
                                                                         "o1", "o3", "o4", "gpt-5", "gpt-6",
                                                                         "grok-3-mini", "grok-4", "qwen3", "qwen4"))):
        if off and "generativelanguage.googleapis.com" in host:
            return {}
        return {"reasoning_effort": eff}
    return {}


def _mistral_id(raw: Any, mapping: dict[str, str]) -> str:
    s = str(raw or "")
    if s in mapping:
        return mapping[s]
    clean = "".join(ch for ch in s if ch.isalnum())
    digest = hashlib.sha256(s.encode("utf-8")).hexdigest()
    cand = (clean[:9] if len(clean) >= 9 else (clean + digest)[:9]) or "call00001"
    used = set(mapping.values())
    while cand in used:
        cand = hashlib.sha256((cand + "x").encode("utf-8")).hexdigest()[:9]
    mapping[s] = cand
    return cand


def _merge_stream_list(acc: list[dict[str, Any]], incoming: Any) -> None:
    """Accumulate streamed indexed dicts (such as OpenRouter `reasoning_details`)."""
    if not isinstance(incoming, list):
        return
    for item in incoming:
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < len(acc) and acc[idx].get("type") == item.get("type"):
            cur = acc[idx]
            for k, v in item.items():
                if k in ("text", "summary", "data", "signature") and isinstance(v, str):
                    cur[k] = str(cur.get(k) or "") + v
                elif v is not None:
                    cur[k] = v
        else:
            acc.append(dict(item))


def _chat_mark_anthropic_cache(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenRouter forwards Anthropic `cache_control` breakpoints on `anthropic/*` models."""
    out = [dict(m) for m in messages]
    targets = [0] + ([len(out) - 1] if len(out) > 1 else [])
    for idx in targets:
        c = out[idx].get("content")
        if isinstance(c, str) and c:
            out[idx] = {**out[idx], "content": [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]}
        elif isinstance(c, list) and c and isinstance(c[-1], dict) and "cache_control" not in c[-1]:
            blocks = list(c)
            blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
            out[idx] = {**out[idx], "content": blocks}
    return out


class Chat:
    """OpenAI-compatible Chat Completions (OpenRouter, Gemini, DeepSeek, Kimi, Qwen, vLLM, Ollama, ...). The transcript
    is the `messages` list without the system message, which comes from prompt.md."""

    name = transcript_format = CHAT
    api_base = ""                 # no default: set api_base for the service you use
    api_key_env = "OPENAI_API_KEY"
    image_part = "an image_url part"
    transcript_schema = (
        "Messages have role and content. Each assistant tool_calls entry (id, function.name, function.arguments)\n"
        "pairs with a tool message whose tool_call_id matches its id."
    )

    def user(self, parts: list[dict[str, Any]]) -> dict[str, Any]:
        if all(p.get("type") == "input_text" for p in parts):
            return {"role": "user", "content": "".join(p.get("text", "") for p in parts)}
        content = []
        for p in parts:
            if p.get("type") == "input_image":
                content.append({"type": "image_url", "image_url": {"url": p.get("image_url")}, **_image_info(p)})
            else:
                content.append({"type": "text", "text": p.get("text", "")})
        return {"role": "user", "content": content}

    def note(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def add_note(self, agent: Any, text: str) -> None:
        agent.items.append(self.note(text))

    def tool_result(self, call_id: str, output: str, *, custom: bool = False) -> dict[str, Any]:
        return {"role": "tool", "tool_call_id": call_id, "content": output}

    def pair_calls(self, items: list[dict[str, Any]], text: str) -> int:
        """Missing tool messages go right after their assistant message, which must be followed by tool messages."""
        missing = set(self.open_calls(items))
        added = 0
        i = 0
        while i < len(items):
            ids = [c.get("id") for c in items[i].get("tool_calls") or []] if items[i].get("role") == "assistant" else []
            new = [{"role": "tool", "tool_call_id": c, "content": text} for c in ids if c in missing]
            items[i + 1:i + 1] = new
            added += len(new)
            i += 1 + len(new)
        return added

    def digest(self, resp: dict[str, Any], keep_reasoning: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        msg = dict(resp.get("output") or {"role": "assistant", "content": ""})
        if not keep_reasoning:
            for k in ("reasoning_content", "reasoning", "reasoning_details"):
                msg.pop(k, None)
        calls = [{"call_id": c.get("id"), "name": (c.get("function") or {}).get("name"),
                  "arguments": (c.get("function") or {}).get("arguments") or "{}"} for c in msg.get("tool_calls") or []]
        return [msg], calls, _text(msg.get("content"))

    def open_calls(self, items: list[dict[str, Any]]) -> list[str]:
        answered = {i.get("tool_call_id") for i in items if i.get("role") == "tool"}
        return [c.get("id") for i in items if i.get("role") == "assistant" for c in i.get("tool_calls") or []
                if c.get("id") not in answered]

    def strip_images(self, items: list[dict[str, Any]]) -> int:
        removed = 0
        for it in items:
            if isinstance(it.get("content"), list):
                new = []
                for part in it["content"]:
                    if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image"):
                        removed += 1
                        new.append({"type": "text", "text": IMAGE_REMOVED})
                    else:
                        new.append(part)
                it["content"] = new
        return removed

    def strip_reasoning(self, items: list[dict[str, Any]]) -> int:
        removed = 0
        for it in items:
            for key in ("reasoning_content", "reasoning", "reasoning_details"):
                if key in it:
                    del it[key]
                    removed += 1
        return removed

    def tools(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["parameters"]}} for t in specs]

    @staticmethod
    def normalize_parts(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Repair known content-part wrappers on send; the editable transcript keeps the original attachments
        and block names."""
        def part(block: Any) -> Any:
            if not isinstance(block, dict):
                return block
            kind = block.get("type")
            cache = {"cache_control": block["cache_control"]} if "cache_control" in block else {}
            if kind in ("input_text", "output_text") and isinstance(block.get("text"), str):
                return {"type": "text", "text": block["text"], **cache}
            if kind not in ("image_url", "input_image", "image"):
                return block
            raw = block.get("image_url")
            if (kind == "image_url" and isinstance(raw, dict)
                    and isinstance(raw.get("url"), str) and raw["url"]):
                return block
            detail = block.get("detail")
            if kind == "image":
                source = block.get("source")
                raw = None
                if Anthropic.valid_image_source(source):
                    raw = (source["url"] if source["type"] == "url" else
                           f"data:{source['media_type']};base64,{source['data']}")
            # Models sometimes paste an entire image block into its own image_url field.
            while isinstance(raw, dict):
                detail = raw.get("detail", detail)
                if isinstance(raw.get("url"), str) and raw["url"]:
                    raw = raw["url"]
                    break
                raw = raw.get("image_url")
            if isinstance(raw, str) and raw:
                url = {"url": raw}
                if detail in ("auto", "low", "high"):
                    url["detail"] = detail
                return {"type": "image_url", "image_url": url, **cache}
            return {"type": "text", "text": "[harness] image not sent: missing or invalid image URL or source.",
                    **cache}

        return [{**m, "content": [part(b) for b in m["content"]]} if isinstance(m.get("content"), list) else m
                for m in items]

    def body(self, agent: Any) -> dict[str, Any]:
        cfg = agent.cfg
        host, raw, slug = _chat_target(cfg.get("api_base"), cfg.get("model"))
        send_reasoning, fill_empty = _chat_sends_reasoning(cfg.get("send_reasoning", "auto"), host, slug, agent.items)
        mistral = host.endswith("mistral.ai") or slug.startswith(_MISTRAL_MODELS)
        id_map: dict[str, str] = {}
        messages: list[dict[str, Any]] = [{"role": "system", "content": agent.prompt}]
        for it in self.normalize_parts(_wire_items(imagefiles.outgoing(agent, self.transcript_format))):
            role = it.get("role")
            if role == "assistant":
                m = dict(it) if send_reasoning else {
                    k: v for k, v in it.items() if k not in ("reasoning_content", "reasoning", "reasoning_details")}
                has_reasoning = bool(m.get("reasoning_content") or m.get("reasoning") or m.get("reasoning_details"))
                if not m.get("content") and not m.get("tool_calls") and not (send_reasoning and has_reasoning):
                    continue                # nothing to send (a cut-off reply); most APIs reject it
                if m.get("content") is None:
                    m["content"] = ""       # several OpenAI-compatible gateways reject null assistant content
                if send_reasoning and fill_empty and m.get("tool_calls") and "reasoning_content" not in m:
                    m["reasoning_content"] = str(m.get("reasoning") or "")
                if mistral and m.get("tool_calls"):
                    m["tool_calls"] = [{**tc, "id": _mistral_id(tc.get("id"), id_map)} for tc in m["tool_calls"]]
                messages.append(m)
            elif role == "tool" and mistral:
                messages.append({**it, "tool_call_id": _mistral_id(it.get("tool_call_id"), id_map)})
            else:
                if mistral and role == "user" and messages and messages[-1].get("role") == "tool":
                    messages.append({"role": "assistant", "content": "Done."})
                # A tool result the model wrote as content parts is refused by a gateway that wants a
                # string there; the transcript keeps what the model wrote.
                messages.append({**it, "content": _plain(it.get("content"))} if role == "tool" else it)
        if "openrouter.ai" in host and ("anthropic/" in raw or slug.startswith("claude-")):
            messages = _chat_mark_anthropic_cache(messages)
        stream = bool(cfg.get("stream", True))
        body: dict[str, Any] = {"model": deployment(cfg["model"], cfg.get("accounts")), "messages": messages,
                                "tools": self.tools(agent.tools), "stream": stream}
        if stream and not getattr(agent, "_no_stream_options", False):
            body["stream_options"] = {"include_usage": True}
        if cfg.get("max_output_tokens"):
            key = "max_completion_tokens" if slug.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")) else "max_tokens"
            body[key] = int(cfg["max_output_tokens"])
        body.update(_chat_effort(cfg.get("reasoning_effort"), host, slug))
        extra = dict(cfg.get("request_extra") or {})
        if python_only(cfg.get("python_repl", "off")):
            # An override must not advertise or force a tool the dispatcher has disabled.
            for key in ("tools", "tool_choice", "functions", "function_call"):
                extra.pop(key, None)
        body.update(extra)
        return body

    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        if not agent.cfg.get("api_base"):
            raise HTTPStatusError(400, json.dumps({"error": {"message": "openai-chat needs api_base, e.g. "
                                                             "https://openrouter.ai/api/v1"}}))
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if "openrouter.ai" in (urllib.parse.urlparse(str(agent.cfg["api_base"])).hostname or "").lower():
            headers["x-session-id"] = str(uuid.UUID(agent.meta["session_id"]))
        url = str(agent.cfg["api_base"]).rstrip("/") + "/chat/completions"
        body = self.body(agent)
        agent.sending(body, "messages")
        try:
            out = _post(agent, url, headers, body, lambda resp: self.read_stream(resp, agent))
        except HTTPStatusError as exc:
            if exc.status == 400 and "stream_options" in exc.body and body.get("stream_options"):
                agent._no_stream_options = True
                body = self.body(agent)
                agent.sending(body, "messages")
                out = _post(agent, url, headers, body, lambda resp: self.read_stream(resp, agent))
            else:
                raise
        if isinstance(out, dict) and "output" in out and "usage" in out:   # assembled by read_stream
            return out
        # A service that ignored "stream" answers with one JSON response, which must be a finished one.
        return self.from_json(check_json_reply(out, lambda d: bool(d.get("choices")) and isinstance(
            (d["choices"][0] or {}).get("message"), dict) and (d["choices"][0] or {}).get("finish_reason") is not None))

    def from_json(self, data: dict[str, Any]) -> dict[str, Any]:
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        out: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            out["tool_calls"] = msg["tool_calls"]
        if msg.get("reasoning_content") or msg.get("reasoning"):
            out["reasoning_content"] = msg.get("reasoning_content") or msg.get("reasoning")
        if msg.get("reasoning_details"):
            out["reasoning_details"] = msg["reasoning_details"]
        return {"output": out, "usage": self.usage(data.get("usage") or {}), "model": data.get("model"),
                "status": "incomplete" if choice.get("finish_reason") == "length" else "completed",
                "refusal": {"type": "refusal"} if msg.get("refusal") or choice.get("finish_reason") == "content_filter"
                else None,
                "incomplete_details": {"reason": "length"} if choice.get("finish_reason") == "length" else None}

    @staticmethod
    def usage(u: dict[str, Any]) -> dict[str, Any]:
        details = u.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        if cached is None:
            cached = u.get("prompt_cache_hit_tokens")
        out = token_usage(u.get("prompt_tokens"), u.get("completion_tokens"), cached, details.get("cache_write_tokens"))
        out["output_tokens_details"] = {"reasoning_tokens": int(
            (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)}
        if isinstance(u.get("cost"), (int, float)):
            out["cost_usd"] = float(u["cost"])
        return out

    def read_stream(self, lines: Any, agent: Any) -> dict[str, Any]:
        content, reasoning, model, finish = "", "", None, None
        reasoning_details: list[dict[str, Any]] = []
        calls: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        done = False
        started_reasoning = False
        refused = False
        for _event, data in iter_sse(lines):
            if data.strip() == "[DONE]":
                done = True
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("error"):
                err = chunk["error"] if isinstance(chunk["error"], dict) else {"message": str(chunk["error"])}
                raise StreamFailure(err.get("code") or err.get("type"), json.dumps({"error": err}), event=chunk)
            model = chunk.get("model") or model
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                refused = refused or bool(delta.get("refusal"))
                if delta.get("reasoning_details"):
                    _merge_stream_list(reasoning_details, delta["reasoning_details"])
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(piece, str):
                        if not started_reasoning:
                            started_reasoning = True
                            agent._on_stream("response.reasoning_summary_part.added", {})
                        reasoning += piece
                        agent._on_stream("response.reasoning_summary_text.delta", {"delta": piece})
                if delta.get("content"):
                    content += delta["content"]
                    agent._on_stream("response.output_text.delta", {"delta": delta["content"]})
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(int(tc.get("index", len(calls))),
                                            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
                    # Keep vendor tool-call fields (e.g. Gemini 2.5/3 `extra_content.google.thought_signature`).
                    for k, v in tc.items():
                        if k not in ("index", "id", "type", "function") and v is not None:
                            if isinstance(v, dict) and isinstance(slot.get(k), dict):
                                slot[k] = {**slot[k], **v}
                            else:
                                slot[k] = v
                finish = choice.get("finish_reason") or finish
        if not done and finish is None:
            raise StreamInterrupted("the stream ended before its final chunk")
        if started_reasoning:
            agent._on_stream("response.reasoning_summary_part.done", {})
        agent._on_stream("response.output_item.done", {})
        agent._on_stream("response.completed", {})
        msg: dict[str, Any] = {"role": "assistant", "content": content or ("" if calls else None)}
        if calls:
            msg["tool_calls"] = [calls[i] for i in sorted(calls)]
            for n, c in enumerate(msg["tool_calls"]):
                c["id"] = c["id"] or f"call_{n}"
        if reasoning:
            msg["reasoning_content"] = reasoning
        if reasoning_details:
            msg["reasoning_details"] = reasoning_details
        return {"output": msg, "usage": self.usage(usage), "model": model,
                "status": "incomplete" if finish == "length" else "completed",
                "refusal": {"type": "refusal"} if refused or finish == "content_filter" else None,
                "incomplete_details": {"reason": "length"} if finish == "length" else None}

# ----------------------------------------------------------------------------------------------------------------- #
# Claude: adaptive thinking without block_binding (thinking blocks are kept with their signatures, and an edited
# transcript keeps them as it keeps reasoning items on GPT), the model's maximum output, harness notes as
# mid-conversation system messages, and prompt-cache breakpoints where the last requests ended. A response that a
# safety classifier stops ends the turn (agent.handle_refusal); it is never retried on another model.
MAX_TOKENS = 128000                    # max_output_tokens null = the model's maximum
CACHE_BREAKPOINTS = 4                  # the API's limit per request, the top-level automatic breakpoint included
# Models that take mid-conversation system messages; the others get harness notes as user text.
SYSTEM_MESSAGES = ("claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-sonnet-5-5", "claude-haiku-5-5",
                   "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-mythos")


def claude_name(model: Any) -> str:
    """The Claude model name inside a gateway's (my-gateway-claude-opus-5-5 -> claude-opus-5-5)."""
    name = str(model or "")
    i = name.find("claude-")
    return name[i:] if i >= 0 else name


def deployment(model: Any, accounts: Any) -> str:
    """The name a request carries for *model*. *accounts* (config "accounts") maps a gateway prefix to one account
    behind it; LiteLLM names that deployment <prefix without its dash>/<model>@<account>:
    {"gw-": "team-a"} sends gw-gpt-6-astra as gw/gpt-6-astra@team-a. Everything else (display, price,
    context window) keeps the configured name; a model under no listed prefix goes as it is."""
    name = str(model or "")
    for prefix, account in (accounts or {}).items() if isinstance(accounts, dict) else ():
        if prefix and account and name.startswith(prefix) and len(name) > len(prefix):
            return f"{prefix.rstrip('-')}/{name[len(prefix):]}@{account}"
    return name


def takes_system(model: str) -> bool:
    name = claude_name(model).lower()
    return name.startswith(SYSTEM_MESSAGES) or bool(
        re.match(r"^claude-(?:opus|sonnet|haiku|fable)-(?:[6-9]|\d{2,})", name)
    )


NO_ADAPTIVE_THINKING = ("claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-5", "claude-opus-4-1", "claude-opus-4-0",
                        "claude-sonnet-4-0", "claude-3")


VERTEX = re.compile(r"(?P<root>https?://[^/]+/v1)/projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)/?")


def anthropic_client(api_key: str, base_url: str, max_retries: int = 0, timeout: float = 300,
                     google: bool = False) -> Any:
    """An SDK client. Loopback addresses (a local gateway, a test double) never go through a proxy: the SDK mounts the
    system proxy for every host, and unlike urllib it ignores the macOS proxy exception list, so 127.0.0.1 would be
    sent to the proxy. A mount of None is httpx's own "no proxy" rule (the same one NO_PROXY produces).

    *google*: *api_key* is a Google access token and *base_url* a Vertex AI location
    (https://aiplatform.googleapis.com/v1/projects/<project>/locations/<location>); the SDK's Vertex client puts
    the model in the path and the API version in the body."""
    import anthropic
    kwargs: dict[str, Any] = {"base_url": base_url, "max_retries": max_retries, "timeout": timeout}
    vertex = VERTEX.fullmatch(base_url) if google else None
    if google and not vertex:
        raise ValueError(f"{base_url} is not a Vertex AI address like "
                         "https://aiplatform.googleapis.com/v1/projects/<project>/locations/global")
    # The SDK normally follows redirects. Match the endpoint policy of the standard-library transport.
    mounts = {}
    if urllib.parse.urlsplit(base_url).hostname in ("127.0.0.1", "localhost", "::1"):
        mounts = {"all://127.0.0.1": None, "all://localhost": None, "all://[::1]": None}
    kwargs["http_client"] = anthropic.DefaultHttpxClient(follow_redirects=False, mounts=mounts)
    if vertex:
        return anthropic.AnthropicVertex(access_token=api_key, project_id=vertex["project"],
                                         region=vertex["location"], **{**kwargs, "base_url": vertex["root"]})
    return anthropic.Anthropic(api_key=api_key, **kwargs)


class Anthropic:
    """Claude through the Messages API, using the official `anthropic` SDK. The transcript is the `messages` list
    (assistant turns are kept exactly as returned, thinking blocks and signatures included)."""

    name = transcript_format = ANTHROPIC
    api_base = "https://api.anthropic.com"
    api_key_env = "ANTHROPIC_API_KEY"
    image_part = "an image block"
    transcript_schema = (
        "Messages have role and content. In content blocks, assistant tool_use (id, name, input) pairs with\n"
        "user tool_result (tool_use_id, content) by ID."
    )

    def user(self, parts: list[dict[str, Any]]) -> dict[str, Any]:
        content = []
        for p in parts:
            if p.get("type") == "input_image" and _data_url(str(p.get("image_url", ""))):
                media, data = _data_url(str(p["image_url"]))  # type: ignore[misc]
                content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data},
                                **_image_info(p)})
            else:
                content.append({"type": "text", "text": p.get("text", "")})
        return {"role": "user", "content": content}

    def note(self, text: str) -> dict[str, Any]:
        # A text block after the tool results, earlier copies left in place: append-only, so later thinking stays valid.
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def add_note(self, agent: Any, text: str) -> None:
        """A mid-conversation system message where the model takes one: only after a user message (one right after a
        system message is merged into it). Anywhere else the note is user text."""
        items = agent.items
        last = items[-1] if items else {}
        system = takes_system(agent.cfg["model"])
        if system and last.get("role") == "system" and isinstance(last.get("content"), str):
            last["content"] += "\n" + text
        elif system and last.get("role") == "user":
            items.append({"role": "system", "content": text})
        else:
            items.append(self.note(text))

    def pair_calls(self, items: list[dict[str, Any]], text: str) -> int:
        """Missing results go in a user message right after their assistant message. On the wire it is joined with
        the results that follow (joined_results), and the API merges it with a user message after it, so the
        tool_result blocks come first, as they must."""
        missing = set(self.open_calls(items))
        added = 0
        i = 0
        while i < len(items):
            content = items[i].get("content")
            ids = [b.get("id") for b in content if isinstance(b, dict) and b.get("type") == "tool_use"] \
                if items[i].get("role") == "assistant" and isinstance(content, list) else []
            blocks = [{"type": "tool_result", "tool_use_id": t, "content": text, "is_error": True}
                      for t in ids if t in missing]
            if blocks:
                items.insert(i + 1, {"role": "user", "content": blocks})
                added += len(blocks)
                i += 1
            i += 1
        return added

    @staticmethod
    def cache_points(ends: list[int], messages: list[dict[str, Any]]) -> list[int]:
        """Messages that get an explicit prompt-cache breakpoint: where each of the last three requests ended.

        The top-level automatic breakpoint caches every request whole, but a read only finds an entry written at an
        earlier breakpoint within about 20 blocks. When the transcript is edited near its end (the model swapping images
        in and out through transcript.json), the last request's entry no longer matches and the edit is usually
        further back than that, so the whole prefix would be written again at the cache-write price. A breakpoint
        where each earlier request ended leaves an entry from before the edit. Breakpoints already in the transcript
        count against the API's limit."""
        def cacheable(m: dict[str, Any]) -> bool:
            c = m.get("content")
            if m.get("role") not in ("user", "assistant") or not isinstance(c, list) or not c:
                return False
            last = c[-1]
            return (isinstance(last, dict) and last.get("type") not in ("thinking", "redacted_thinking")
                    and not (last.get("type") == "text" and not last.get("text")) and "cache_control" not in last)
        used = sum(1 for m in messages if isinstance(m.get("content"), list)
                   for b in m["content"] if isinstance(b, dict) and "cache_control" in b)
        points: list[int] = []
        for end in sorted(set(ends), reverse=True):
            if len(points) >= CACHE_BREAKPOINTS - 1 - used:
                break
            i = min(end - 1, len(messages) - 2)       # the final message has the automatic breakpoint
            while i >= 0 and not cacheable(messages[i]):
                i -= 1
            if i >= 0 and i not in points:
                points.append(i)
        return sorted(points)

    def tool_result(self, call_id: str, output: str, *, custom: bool = False) -> dict[str, Any]:
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}]}

    @staticmethod
    def clean_block(block: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in block.items() if v is not None}

    def digest(self, resp: dict[str, Any], keep_reasoning: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        blocks = [self.clean_block(b) for b in resp.get("output") or []
                  if keep_reasoning or b.get("type") not in ("thinking", "redacted_thinking")]
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        calls = []
        cut = resp.get("stop_reason") in ("max_tokens", "refusal", "model_context_window_exceeded")
        for b in blocks:
            if b.get("type") == "tool_use":
                calls.append({"call_id": b.get("id"), "name": b.get("name"), "arguments": json.dumps(b.get("input")),
                              "invalid": "the response was cut off before this call was complete; it was not run"
                              if cut else (resp.get("invalid_inputs") or {}).get(b.get("id"))})
        return ([{"role": "assistant", "content": blocks}] if blocks else []), calls, text

    def open_calls(self, items: list[dict[str, Any]]) -> list[str]:
        answered = {b.get("tool_use_id") for i in items if i.get("role") == "user" and isinstance(i.get("content"), list)
                    for b in i["content"] if isinstance(b, dict) and b.get("type") == "tool_result"}
        return [b.get("id") for i in items if i.get("role") == "assistant" and isinstance(i.get("content"), list)
                for b in i["content"] if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") not in answered]

    def strip_images(self, items: list[dict[str, Any]]) -> int:
        removed = 0

        def clean(content: list[Any]) -> list[Any]:
            nonlocal removed
            out = []
            for b in content:
                if isinstance(b, dict) and b.get("type") == "image":
                    removed += 1
                    out.append({"type": "text", "text": IMAGE_REMOVED})
                elif isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                    out.append({**b, "content": clean(b["content"])})
                else:
                    out.append(b)
            return out

        for it in items:
            if isinstance(it.get("content"), list):
                it["content"] = clean(it["content"])
        return removed

    def strip_reasoning(self, items: list[dict[str, Any]]) -> int:
        removed = 0
        for it in items:
            if it.get("role") == "assistant" and isinstance(it.get("content"), list):
                kept = [b for b in it["content"] if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))]
                removed += len(it["content"]) - len(kept)
                it["content"] = kept
        return removed

    @staticmethod
    def sendable(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """What of the transcript can go out; the transcript itself keeps everything. The API rejects a thinking block
        without its signature (a reply cut off mid-thinking), redacted thinking without data and an empty text block,
        and a message left with no content; any of them would fail every later request of the session."""
        def ok(b: Any) -> bool:
            if not isinstance(b, dict):
                return True
            kind = b.get("type")
            if kind == "thinking":
                return bool(b.get("signature"))
            if kind == "redacted_thinking":
                return bool(b.get("data"))
            if kind == "text":
                return bool(b.get("text"))
            return True
        out = []
        for m in items:
            c = m.get("content")
            if isinstance(c, list):
                kept = [b for b in c if ok(b)]
                if not kept:
                    continue
                m = m if len(kept) == len(c) else {**m, "content": kept}
            elif not c:
                continue
            out.append(m)
        return out

    @staticmethod
    def joined_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Consecutive user messages made only of tool results go out as one; the transcript keeps one per result.
        Anthropic's API joins them itself. An Anthropic-compatible endpoint that does not finds the later results of
        parallel calls missing from the message after the calls and refuses every request of the session."""
        def results(m: dict[str, Any]) -> bool:
            c = m.get("content")
            return (m.get("role") == "user" and isinstance(c, list) and bool(c)
                    and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in c))
        out: list[dict[str, Any]] = []
        for m in messages:
            if out and results(m) and results(out[-1]):
                out[-1] = {**out[-1], "content": out[-1]["content"] + m["content"]}
            else:
                out.append(m)
        return out

    def tools(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Streamed requests: tool inputs (patches can be long) stream as generated; they are validated before running.
        return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"],
                 "eager_input_streaming": True} for t in specs]

    @staticmethod
    def valid_image_source(source: Any) -> bool:
        """Check the source schema, not the payload: existing API-native images must keep their bytes and URLs."""
        if not isinstance(source, dict):
            return False
        if source.get("type") == "url":
            return isinstance(source.get("url"), str) and bool(source["url"])
        return (source.get("type") == "base64"
                and source.get("media_type") in ("image/png", "image/jpeg", "image/gif", "image/webp")
                and isinstance(source.get("data"), str) and bool(source["data"]))

    def materialize_images(self, items: list[dict[str, Any]], workdir: str) -> list[dict[str, Any]]:
        """Resolve local image blocks only on the wire, so a bad attachment cannot poison later turns."""
        def image(block: dict[str, Any]) -> dict[str, Any]:
            if self.valid_image_source(block.get("source")):
                return block
            cache = {"cache_control": block["cache_control"]} if "cache_control" in block else {}

            def unavailable(reason: str) -> dict[str, Any]:
                return {"type": "text", "text": "[harness] image not sent: " + reason, **cache}

            raw = block.get("path")
            if not isinstance(raw, str) or not raw:
                return unavailable("missing or invalid source and no local image path.")
            try:
                data = imagefiles.local_data(raw, Path(workdir))
                mime = image_mime(data)
            except (OSError, ValueError, RuntimeError) as exc:
                return unavailable(str(exc))
            return {"type": "image", "source": {"type": "base64", "media_type": mime,
                                               "data": base64.b64encode(data).decode("ascii")}, **cache}

        def content(blocks: list[Any]) -> list[Any]:
            out = []
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "image":
                    out.append(image(b))
                elif isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                    out.append({**b, "content": content(b["content"])})
                else:
                    out.append(b)
            return out

        return [{**m, "content": content(m["content"])} if isinstance(m.get("content"), list) else m for m in items]

    def params(self, agent: Any) -> dict[str, Any]:
        cfg = agent.cfg
        model = cfg["model"]
        old = claude_name(model).startswith(NO_ADAPTIVE_THINKING)
        max_tokens = int(cfg.get("max_output_tokens") or (64000 if old else MAX_TOKENS))
        outgoing = _wire_items(imagefiles.outgoing(agent, self.transcript_format))
        messages = self.materialize_images(self.joined_results(self.sendable(outgoing)),
                                           cfg.get("workdir") or "/app")
        system = takes_system(model)
        # A system message must precede an assistant message or end the list. One that does not (the person's next
        # message, or an item the model appended to its transcript, follows it), and every one on a model that takes
        # none, goes as user text on the wire; the transcript keeps it as it is.
        messages = [dict(m, role="user") if m.get("role") == "system" and not (
            system and (i + 1 == len(messages) or messages[i + 1].get("role") == "assistant")) else m
            for i, m in enumerate(messages)]
        params: dict[str, Any] = {
            "model": deployment(model, cfg.get("accounts")), "max_tokens": max_tokens, "system": agent.prompt, "messages": messages,
            "tools": self.tools(agent.tools), "cache_control": {"type": "ephemeral"},
        }
        effort = str(cfg.get("reasoning_effort") or "medium")
        if not old and effort in ("none", "off"):    # Claude has no "none" effort: thinking is turned off instead
            params["thinking"] = {"type": "disabled"}
        elif not old:
            thinking: dict[str, Any] = {"type": "adaptive"}
            if cfg.get("reasoning_summary"):
                thinking["display"] = "summarized"
            params["thinking"] = thinking
            params["output_config"] = {"effort": effort}
        if not cfg.get("parallel_tool_calls", True):
            params["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        return params

    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        try:
            import anthropic
            import httpx2
        except ImportError:
            raise HTTPStatusError(400, json.dumps({"error": {"message": "the Anthropic provider needs the anthropic "
                                                             "package: pip install anthropic"}})) from None
        if not token:
            env = key_env(agent.cfg, self)
            need = f"set {env}" if env else 'name the variable that holds the key for this address ("api_key_env")'
            raise HTTPStatusError(401, json.dumps({"error": {"type": "authentication_error", "message": need}}))
        client = anthropic_client(token, str(agent.cfg.get("api_base") or self.api_base),
                                  timeout=response_timeout(agent), google=agent.cfg.get("auth") == "google")
        params = self.params(agent)
        points = self.cache_points(agent.request_ends, params["messages"])
        agent.sending(params, "messages", points)  # the SDK's own serialization may differ from json.dumps(params)
        wire = {**params, "messages": mark_cache_points(params["messages"], points)} if points else params
        try:
            with _SocketTracker(agent) as tracker:
                _hook_httpx_sockets(client, tracker)
                started = time.monotonic()  # generation time counts against the cache lifetime
                with client.beta.messages.stream(**wire) as stream:
                    agent._response_started = True
                    agent._resp = stream
                    try:
                        kinds: dict[int, str] = {}
                        fragments: dict[int, list[str]] = {}
                        # The SDK drops ping events and SSE comments, so only reply events reach this loop.
                        with _StallWatch(tracker, stall_timeout(agent)) as watch:
                            for event in stream:
                                watch.data()
                                self.relay(agent, event, kinds)
                                if event.type == "content_block_delta" and event.delta.type == "input_json_delta":
                                    fragments.setdefault(event.index, []).append(event.delta.partial_json)
                            watch.ended()
                        msg = stream.get_final_message()
                    finally:
                        agent._resp = None
        except anthropic.APIStatusError as exc:
            if 300 <= exc.status_code < 400:
                raise HTTPStatusError(exc.status_code, _REDIRECT_ERROR) from None
            body = json.dumps(exc.body) if isinstance(exc.body, (dict, list)) else str(exc.body or exc.message)
            raise HTTPStatusError(exc.status_code, body, _retry_after(getattr(exc.response, "headers", None))) from None
        except anthropic.APITimeoutError:
            agent._check_cancel()
            raise TimeoutError("the Anthropic API timed out") from None
        except anthropic.APIConnectionError as exc:
            agent._check_cancel()
            cause = f" ({exc.__cause__})" if exc.__cause__ else ""     # "Connection refused" is said only there
            raise ConnectionError(f"Anthropic API connection failed: {exc}{cause}") from None
        except Exception as exc:
            agent._check_cancel()                 # a stream closed by cancel() surfaces as some transport error
            # Once the SDK has returned the stream, its reads can fail without an APIConnectionError wrapper.
            if isinstance(exc, (httpx2.ReadError, httpx2.ReadTimeout, httpx2.RemoteProtocolError)):
                raise StreamInterrupted(f"{type(exc).__name__}: {exc}") from None
            raise
        finally:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        data = msg.to_dict()
        if not data.get("stop_reason"):
            # The SDK assembles whatever arrived: a stream cut before message_delta/message_stop (a dropped connection,
            # a proxy that closes cleanly on an upstream failure) yields a message with no stop reason, often a thinking
            # block without its signature. It is not a reply; retry rather than keep it.
            agent._check_cancel()
            raise StreamInterrupted("the stream ended before message_stop (no stop_reason)")
        agent.request_ends = (agent.request_ends + [len(params["messages"])])[-3:]
        usage = self.usage(data)
        # The SDK accepts partial JSON while streaming. Never execute a prefix that happens to satisfy a
        # tool schema (e.g. the first of two edits), even when the server sent a normal stop reason.
        invalid_inputs = {}
        for index, pieces in fragments.items():
            block = data["content"][index]
            if block["type"] == "tool_use":
                try:
                    block["input"] = json.loads("".join(pieces))
                except ValueError:
                    block["input"] = {}
                    invalid_inputs[block["id"]] = "tool arguments are not valid JSON; this call was not run"
        stop = data.get("stop_reason")
        agent._last_wire = None
        if stop == "tool_use" and agent.cfg.get("cache_keepalive_s") and not agent._keepalive_off:
            tokens = usage["input_tokens_details"]
            agent._last_cache_tokens = tokens["cached_tokens"] + tokens["cache_write_tokens"]
            if agent._last_cache_tokens:
                # The transcript can change after the call. A different prefix would pay for a new write.
                agent._last_wire = copy.deepcopy(wire)
                agent._cache_t0 = started
        details = {"reason": stop, **({"stop_details": data["stop_details"]} if data.get("stop_details") else {})}
        return {"output": data.get("content") or [], "model": data.get("model"), "stop_reason": stop,
                "invalid_inputs": invalid_inputs,
                "status": "incomplete" if stop in ("max_tokens", "model_context_window_exceeded") else "completed",
                "incomplete_details": details if stop in ("max_tokens", "refusal", "model_context_window_exceeded")
                else None,
                "refusal": (data.get("stop_details") or {"type": "refusal"}) if stop == "refusal" else None,
                "input_transformations": data.get("input_transformations"), "usage": usage}

    @staticmethod
    def usage(data: dict[str, Any]) -> dict[str, Any]:
        u = data.get("usage") or {}
        usage = token_usage(u.get("input_tokens"), u.get("output_tokens"), u.get("cache_read_input_tokens"),
                            u.get("cache_creation_input_tokens"), separate_cache=True)
        usage["output_tokens_details"] = {"reasoning_tokens": 0}
        return usage

    def keepalive(self, agent: Any, token: str, wire: dict[str, Any], tracker: _SocketTracker) -> dict[str, Any]:
        # The zero-output Messages API is non-streaming. Never fall back to generating a reply.
        url = str(agent.cfg.get("api_base") or self.api_base)
        google = agent.cfg.get("auth") == "google"
        with anthropic_client(token, url, timeout=min(response_timeout(agent), 30), google=google) as client:
            _hook_httpx_sockets(client, tracker)
            msg = client.beta.messages.create(**{**wire, "max_tokens": 0})
            return self.usage(msg.to_dict())

    @staticmethod
    def relay(agent: Any, event: Any, kinds: dict[int, str]) -> None:
        """Pass streamed events on in the Responses event names the display understands."""
        t = getattr(event, "type", "")
        if t == "content_block_start":
            kinds[event.index] = event.content_block.type
            if event.content_block.type == "thinking":
                agent._on_stream("response.reasoning_summary_part.added", {})
        elif t == "content_block_delta":
            d = event.delta
            if d.type == "text_delta":
                agent._on_stream("response.output_text.delta", {"delta": d.text})
            elif d.type == "thinking_delta":
                agent._on_stream("response.reasoning_summary_text.delta", {"delta": d.thinking})
            else:
                agent._check_cancel()
        elif t == "content_block_stop":
            kind = kinds.get(event.index)
            agent._on_stream("response.reasoning_summary_part.done" if kind == "thinking"
                             else "response.output_item.done", {})
        elif t == "message_stop":
            agent._on_stream("response.completed", {})
        else:
            agent._check_cancel()


class Copilot(Chat):
    """Official SDK inference, using Chat-shaped editable history and Freehand-owned tool execution."""

    name = COPILOT
    api_base = "https://api.githubcopilot.com"
    api_key_env = "COPILOT_GITHUB_TOKEN"

    def __init__(self) -> None:
        self.bridge = None
        self._applied: tuple[Any, Any] | None = None
        self._ceiling = 0

    def apply_window(self, agent: Any) -> None:
        cfg = agent.cfg
        sample = agent.meta.get("copilot_window")
        if not isinstance(sample, dict) or sample.get("model") != cfg.get("model"):
            return
        limit = sample.get("limit")
        if type(limit) is not int or limit <= 0:
            return
        # A previous measurement must not become a permanent ceiling if the active tier changes.
        if self._applied != (cfg["model"], cfg.get("context_window")):
            configured = cfg.get("context_window")
            try:
                self._ceiling = int(configured) if not isinstance(configured, bool) else 0
            except (TypeError, ValueError, OverflowError):
                self._ceiling = 0
        cfg["context_window"] = min(limit, self._ceiling) if self._ceiling > 0 else limit
        self._applied = (cfg["model"], cfg["context_window"])

    def close(self) -> None:
        if self.bridge is not None:
            self.bridge.close()

    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        try:
            from . import copilot
        except ImportError:
            import copilot
        cfg = agent.cfg
        if (cfg.get("gateway") or (cfg.get("api_base") or self.api_base).rstrip("/") != self.api_base
                or cfg.get("auth") not in (None, "auto") or cfg.get("request_extra")
                or cfg.get("max_output_tokens")):
            raise HTTPStatusError(400, "Copilot uses the official SDK sign-in; custom endpoints, authentication "
                                  "modes, request_extra and max_output_tokens are not supported.")
        if self.bridge is None:
            self.bridge = copilot.Bridge()
        body = {"model": cfg["model"], "prompt": agent.prompt,
                "items": _wire_items(imagefiles.outgoing(agent, self.transcript_format)),
                "tools": agent.tools, "effort": cfg.get("reasoning_effort")}
        agent.sending(body, "items")
        agent._last_transport = "copilot-sdk"
        agent._resp = self.bridge

        def notify(message: dict[str, Any]) -> None:
            if message.get("event"):
                agent._response_started = True
                agent._on_stream(message["event"], message.get("data") or {})
        try:
            result = self.bridge.request("call", body, timeout=response_timeout(agent), notify=notify,
                                         check=agent._check_cancel)
            limit = result.get("_provider_context_window")
            if type(limit) is int and limit > 0 and cfg.get("model") == body["model"]:
                agent.meta["copilot_window"] = {"model": body["model"], "limit": limit}
                self.apply_window(agent)
            return result
        except copilot.CopilotError as exc:
            agent._check_cancel()
            raise HTTPStatusError(exc.status, str(exc)) from None
        finally:
            agent._resp = None


TOLD = "[harness] Earlier part of this conversation, oldest first, shown as text. The tool calls in it have already run"
TOLD_CALLS = "; make new ones with the tool, not in this format."
TOLD_OPEN = " If its latest user request is unfinished, continue with it."
MEANWHILE = "[harness] The user sent this message while you were working:"


class Claude(Anthropic):
    """The Claude Code that the person installed and signed in to (claude.py), with Anthropic's transcript format.

    Claude Code keeps the conversation itself and only takes new messages. So each call compares the transcript with
    what was delivered before. New items at its end are passed on. After an edit, a copy of Claude Code's session goes
    on from the last position before it, or a new session starts, and the rest is told as text."""

    name = CLAUDE
    api_key_env = None                      # Claude Code signs in by itself
    IDLE_SECONDS = 300                      # a waiting process takes memory; starting one takes a second
    ATTEMPTS = 3                            # positions to try before a new session
    # What prompt.md says about being sent the transcript, and what is true here.
    RESENT = ("if the file changes, your version is what gets sent next.",
              "if the file changes, the conversation goes on from\n"
              "your version. Everything from your first change onward is then sent to you again as text.")
    FRAMEWORK = ("The framework writes it after every turn", "Freehand, the framework that runs your tool calls, "
                 "writes it after every turn")

    def __init__(self) -> None:
        self._code: Any = None
        self._settings: Any = None          # what the process was started with
        self._state_id: str | None = None   # the state on disk that describes the process
        self._idle: threading.Timer | None = None
        self._limit: dict[str, Any] = {}    # the plan's, as reported last during this call
        self._lock = threading.Lock()

    def close(self) -> None:
        if self._idle is not None:
            self._idle.cancel()
        code, self._code = self._code, None
        if code is not None:
            code.close()

    def rest(self) -> None:
        """The turn has ended. The next message is the person's: it cannot go into the result of a call that Claude
        Code may still wait for."""
        code = self._code
        if code is None or code.calls:
            self.close()
            return

        def expire() -> None:
            with self._lock:
                if self._idle is timer:             # else the next message has come first
                    self.close()
        timer = self._idle = threading.Timer(self.IDLE_SECONDS, expire)
        timer.daemon = True
        timer.start()

    def add_note(self, agent: Any, text: str) -> None:
        # Always an item of its own: adding to one that has been delivered would be an edit.
        agent.items.append({"role": "system", "content": text})

    def adapt_prompt(self, prompt: str) -> str:
        """prompt.md as it is true with Claude Code, which introduces the model itself and has its own tool names."""
        prompt = re.sub(r"\AYou are a coding agent\. You run inside a minimal framework.*\n+", "", prompt)
        for general, here in (self.RESENT, self.FRAMEWORK):
            prompt = prompt.replace(general, here, 1)

        def full_names(line: re.Match[str]) -> str:
            return line[1] + ", ".join(TOOL_PREFIX + name for name in line[2].split(", ")) + "."
        return re.sub(r"(?m)^(Tools?: )([\w, ]+)\.$", full_names, prompt, count=1)

    @staticmethod
    def without_known(text: str) -> str:
        """A session's first message without the lines about the environment that Claude Code gives the model as well.
        The transcript keeps them for other providers, which a session can switch to."""
        found = re.match(r"<context>\n<environment>\n(.*?)</environment>", text, re.DOTALL)
        if not found:
            return text
        return text[:found.start(1)] + re.sub(r"(?m)^(cwd|os|date): .*\n", "", found[1]) + text[found.end(1):]

    def digest(self, resp: dict[str, Any],
               keep_reasoning: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        items, calls, text = [], [], ""
        for message in resp.get("output") or []:
            if message["role"] == "system":
                items.append(message)
                continue
            blocks, called, said = super().digest({**resp, "output": message["content"]}, keep_reasoning)
            items += [{**item, "role": message["role"]} for item in blocks]
            if message["role"] == "assistant":
                calls += [call for call in called if call["call_id"] in resp["calls"]]
                text += said
        return items, calls, text

    # ---- what is compared and sent -------------------------------------------------------------------------------- #
    @staticmethod
    def check_items(items: list[dict[str, Any]]) -> None:
        """Refuse a badly edited transcript as the API does, so that the agent goes back to the one before."""
        def wrong(where: str, what: str) -> HTTPStatusError:
            return HTTPStatusError(400, f"{where}: {what}", final=True)

        def check(content: Any, where: str) -> None:
            if content is None or isinstance(content, str):
                return
            if not isinstance(content, list):
                raise wrong(where, "must be a string or a list of content blocks")
            for i, block in enumerate(content):
                at = f"{where}.{i}"
                if not isinstance(block, dict):
                    raise wrong(at, "must be a content block (an object)")
                kind = block.get("type")
                if kind not in ("text", "image", "document", "search_result", "tool_use", "tool_result", "thinking",
                                "redacted_thinking"):
                    raise wrong(at, f"unknown content block type {kind!r}")
                if kind == "text" and not isinstance(block.get("text"), str):
                    raise wrong(at, "text must be a string")
                if kind == "tool_use" and not (isinstance(block.get("id"), str) and isinstance(block.get("name"), str)):
                    raise wrong(at, "tool_use needs id and name")
                if kind == "tool_result":
                    if not isinstance(block.get("tool_use_id"), str):
                        raise wrong(at, "tool_result needs tool_use_id")
                    check(block.get("content"), f"{at}.content")

        for i, item in enumerate(items):
            if item.get("role") not in ("user", "assistant", "system"):
                raise wrong(f"messages.{i}", "role must be user, assistant or system")
            check(item.get("content"), f"messages.{i}.content")

    def plain(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The transcript as it matters to Claude Code: without reasoning, which it keeps itself and which nobody can
        change. `asked` marks the person's own messages."""
        out = []
        for raw, item in zip(items, _wire_items(items)):
            content = item.get("content")
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
            out.append({"role": item.get("role"), "asked": user_start(raw), "content": [
                {k: v for k, v in block.items() if k != "cache_control"} for block in blocks
                if block["type"] not in ("thinking", "redacted_thinking")]})
        for item in out:            # the output of a `!command` can come before the first message
            if item["role"] == "assistant":
                break               # what looks like it later was pasted by the person
            for block in item["content"][:1]:
                if block["type"] == "text":
                    block["text"] = self.without_known(block["text"])
        return self.sendable(out)

    @staticmethod
    def marks(items: list[dict[str, Any]]) -> list[str]:
        return [fingerprint([item["role"], item["content"]])[:16] for item in items]

    def with_images(self, items: list[dict[str, Any]], workdir: str) -> list[dict[str, Any]]:
        def inline(blocks: list[Any]) -> list[Any]:
            told = {"type": "text", "text": "[harness] image not sent: only a file or inline data can be, not a URL."}
            return [told if isinstance(b, dict) and b.get("type") == "image" and b["source"]["type"] == "url" else b
                    for b in blocks]
        return [map_content(item, inline) for item in self.materialize_images(items, workdir)]

    @staticmethod
    def told(items: list[dict[str, Any]], aside: bool = False) -> list[dict[str, Any]]:
        """Items as one user message: up to the model's last words or tool result as text, the rest as it is.
        *aside*: a side request, which neither calls tools nor goes on with the task."""
        def is_history(item: dict[str, Any]) -> bool:
            return item["role"] == "assistant" or any(b.get("type") == "tool_result" for b in item["content"])

        end = max((i + 1 for i, item in enumerate(items) if is_history(item)), default=0)
        heading = TOLD + ("." if aside else TOLD_CALLS)
        if not aside and not any(item["asked"] for item in items[end:]):
            heading += TOLD_OPEN
        blocks: list[dict[str, Any]] = [{"type": "text", "text": heading}] if end else []

        def tell(label: str, content: Any) -> None:
            for block in [{"type": "text", "text": content}] if isinstance(content, str) else content:
                if block.get("type") == "text":
                    text = block["text"] if block["text"].startswith("[harness]") else f"[{label}]: {block['text']}"
                    if blocks[-1]["type"] == "text":
                        blocks[-1] = {"type": "text", "text": f"{blocks[-1]['text']}\n\n{text}"}
                    else:
                        blocks.append({"type": "text", "text": text})
                elif block.get("type") == "tool_use":
                    arguments = json.dumps(block.get("input"), ensure_ascii=False)
                    name = str(block.get("name")).removeprefix(TOOL_PREFIX)     # an edit can have added it
                    tell("Assistant tool call", f"{TOOL_PREFIX}{name}({arguments})")
                elif block.get("type") == "tool_result":
                    tell("Tool result", block.get("content") or "(no output)")
                else:
                    blocks.append(block)

        for item in items[:end]:
            tell(str(item["role"]).title(), item["content"])
        blocks += [block for item in items[end:] for block in item["content"]]
        # A message that begins with a line like "/compact" can be taken as a command of Claude Code.
        return [{**b, "text": "\n" + b["text"]} if b.get("type") == "text" and b["text"].startswith("/") else b
                for b in blocks]

    @staticmethod
    def results(calls: list[str], items: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        """The tool results that Claude Code waits for, or None if the items are not just those. What else has come
        since travels with the last one: Claude Code takes no message before the calls have ended. None also if that
        is not possible, because a result can only hold text and images."""
        found: dict[str, dict[str, Any]] = {}
        others: list[dict[str, Any]] = []
        for item in items:
            if item["role"] == "assistant":
                return None
            if item["asked"]:
                others.append({"type": "text", "text": MEANWHILE})
            for block in item["content"]:
                if block.get("type") != "tool_result":
                    others.append(block)
                elif block.get("tool_use_id") in calls and block["tool_use_id"] not in found:
                    found[block["tool_use_id"]] = block
                else:
                    return None
        held = [b for result in found.values() if isinstance(result.get("content"), list) for b in result["content"]]
        if found.keys() != set(calls) or any(b.get("type") not in ("text", "image") for b in held + others):
            return None
        last = found[calls[-1]]
        longest = max(len(_text(result.get("content"))) for result in found.values())
        if longest + len(_text(others)) > RESULT_CHARS:     # Claude Code would put it in a file
            return None
        if others:
            content = last.get("content") or []             # an empty text is refused by the API
            found[calls[-1]] = {**last, "content": [
                *([{"type": "text", "text": content}] if isinstance(content, str) else content), *others]}
        return [found[call] for call in calls]

    # ---- one call ------------------------------------------------------------------------------------------------- #
    @staticmethod
    def check_settings(cfg: dict[str, Any]) -> str | None:
        if (cfg.get("gateway") or cfg.get("request_extra") or cfg.get("auth") not in (None, "auto")
                or str(cfg.get("api_base") or Claude.api_base).rstrip("/") != Claude.api_base):
            return ("The Claude subscription is used through Claude Code and its own sign-in; custom endpoints, "
                    "gateways, authentication modes and request_extra are not supported.")
        if not cfg.get("parallel_tool_calls", True):
            return "Claude Code cannot turn off parallel tool calls (parallel_tool_calls)."
        return None

    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        try:
            from . import claude
        except ImportError:
            import claude
        problem = self.check_settings(agent.cfg)
        if problem:
            raise HTTPStatusError(0, problem, final=True)
        self.check_items(agent.items)
        with self._lock:
            plain = self.plain(agent.items)
            wire = self.with_images(imagefiles.outgoing(agent, self.transcript_format, plain),
                                    agent.cfg.get("workdir") or "/app")
            agent.sending({"model": agent.cfg["model"], "effort": agent.cfg.get("reasoning_effort"),
                           "system": agent.prompt, "tools": agent.tools,
                           "messages": [{"role": m["role"], "content": m["content"]} for m in wire]}, "messages")
            agent._last_transport = "claude-code"
            self._limit = {}
            try:
                if isinstance(agent, SummaryRequest):
                    return self._summarize(claude, agent, plain, wire)
                return self._converse(claude, agent, plain, wire)
            except claude.ClaudeError as exc:
                self._count_failed(agent, exc)
                agent._check_cancel()               # stopping can surface as an error of the closed process
                # An overloaded server is reported as "rejected", too, but without saying which limit it was.
                if exc.status == 429 and self._limit.get("status") == "rejected" and self._limit.get("rateLimitType"):
                    raise HTTPStatusError(429, json.dumps({"error": {
                        "code": CLAUDE_LIMIT_CODE, "message": self.limit_text(str(exc), self._limit.get("resetsAt"))}}),
                        final=True) from None
                raise HTTPStatusError(exc.status, str(exc), final=True) from None

    def _start(self, claude: Any, agent: Any, tools: list[dict[str, Any]], resume: tuple[str, str] | None,
               **options: Any) -> Any:
        cfg = agent.cfg
        keep_as = None                              # side requests leave nothing behind
        if not isinstance(agent, SummaryRequest):
            keep_as = str(uuid.uuid4())
            try:                                    # `freehand stats` counts these from Freehand's own records
                with open(agent.state_dir / claude.SESSIONS_FILE, "a", encoding="utf-8") as f:
                    f.write(keep_as + "\n")
            except OSError:
                pass
        code = claude.ClaudeCode(
            cfg.get("workdir") or "/app", cfg["model"], cfg.get("reasoning_effort"), agent.prompt, tools,
            use_api_settings=cfg.get("claude_api_settings") is True, resume=resume,
            summaries=bool(cfg.get("reasoning_summary")), max_output_tokens=cfg.get("max_output_tokens"),
            keep_as=keep_as, **options)
        code.start(agent._check_cancel)
        return code

    def _open(self, claude: Any, agent: Any, points: list[Any], new_tools: list[dict[str, Any]],
              **options: Any) -> tuple[Any, Any]:
        """A process that goes on in a copy of a session, from the last of *points* that can be used, or else in a new
        session with *new_tools*; and that point."""
        left, failed = points[-self.ATTEMPTS:], False
        while left:
            try:
                return self._start(claude, agent, agent.tools, (left[-1][1], left[-1][2]), **options), left[-1]
            except claude.ClaudeError as exc:
                if exc.status:
                    raise
                # Its session can be deleted, or lack the message because the process was killed right after it.
                # Another failure may not come again; if it does, a new session is left.
                if claude.LOST.search(str(exc)):
                    left = left[:-1]
                elif failed:
                    left = []
                else:
                    failed = True
        return self._start(claude, agent, new_tools, None, **options), None

    def _compare(self, agent: Any, marks: list[str]) -> tuple[dict[str, Any], int, list[Any]]:
        """What was delivered, how much of it is unchanged, and the positions from which a session can go on."""
        state = self._read(agent.state_dir / "claude.json",
                           fingerprint([without_costs(agent.prompt), agent.tools, agent.cfg.get("workdir")]))
        old = state["items"]
        same = next((i for i, (a, b) in enumerate(zip(old, marks)) if a != b), min(len(old), len(marks)))
        # Something has to be left to send: after an empty reply, the message before it is sent again.
        return state, same, [point for point in state["points"] if point[0] <= same and point[0] < len(marks)]

    @staticmethod
    def _refuses_old(exc: BaseException, claude: Any) -> bool:
        """Whether the API may object to what a resumed session holds, so that a new one can help."""
        return (isinstance(exc, claude.ClaudeError) and exc.status == 400
                and not overflow(HTTPStatusError(400, str(exc))))

    def _summarize(self, claude: Any, agent: Any, plain: list[dict[str, Any]],
                   wire: list[dict[str, Any]]) -> dict[str, Any]:
        """A side request, in a process of its own: the conversation's goes on as if it had not been. /compact asks
        about the conversation, which a copy of its session has in the prompt cache. The tools are part of what is
        cached; nobody runs a call, and the process ends with it. Other side requests bring all they need."""
        _, _, points = self._compare(agent, self.marks(plain))
        while True:
            # A summary that was cut off is of no use: Claude Code need not go on with it.
            code, point = self._open(claude, agent, points, [], ends=("refusal", "max_tokens"))
            start = point[0] if point else 0
            try:
                agent.trace.note(agent._req, "claude_code_aside", how="resumed" if point else "new", kept=start,
                                 sent=len(wire) - start)
                reply = code.send(self.told(wire[start:], aside=True), **self._waiting(agent))
                return self._response(agent, reply, set())
            except claude.ClaudeError as exc:
                if not (point and self._refuses_old(exc, claude)):
                    raise
                self._count_failed(agent, exc)
                points = []
            finally:
                code.close()

    def _converse(self, claude: Any, agent: Any, plain: list[dict[str, Any]],
                  wire: list[dict[str, Any]]) -> dict[str, Any]:
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        path = agent.state_dir / "claude.json"
        settings = [agent.cfg.get(key) for key in ("model", "reasoning_effort", "reasoning_summary",
                                                   "max_output_tokens", "claude_api_settings")]
        marks = self.marks(plain)
        state, same, points = self._compare(agent, marks)
        if self._code is not None and not (self._settings == settings and self._state_id == state["id"]
                                           and same == len(state["items"]) < len(marks)):
            self.close()
        results = None
        if self._code is not None and self._code.calls:
            results = self.results(self._code.calls, wire[same:])
            if results is None:
                self.close()
        waiting = self._waiting(agent)
        while True:
            point, how = None, "continued"
            if self._code is None:
                self._code, point = self._open(claude, agent, points, agent.tools)
                how = "resumed" if point else "new"
                self._settings = settings
                state = {**state, "items": marks[:point[0]] if point else [],
                         "points": [p for p in points if p[0] <= point[0]] if point else []}
            start = len(state["items"])
            message = self.told(wire[start:])
            agent.trace.note(agent._req, "claude_code", how=how, kept=start, sent=len(marks) - start)
            try:
                if results is not None:
                    reply = self._code.answer(results, **waiting)
                else:
                    reply = self._code.send(message, **waiting)
                break
            except BaseException as exc:
                code, self._code = self._code, None
                code.close()
                if code.answered:                           # the results have arrived, whatever became of the reply
                    self._write(path, state, marks, [[len(marks), code.session, code.answered]])
                if point and self._refuses_old(exc, claude):
                    self._count_failed(agent, exc)
                    points = []
                elif not (how == "continued" and getattr(exc, "ended", False) and not exc.usage and not code.answered):
                    raise
                # else it has died while it waited, before it asked the model anything: go on in a new process
                results = None
                agent._check_cancel()
        code = self._code
        resp = self._response(agent, reply, {b.get("tool_use_id") for m in plain for b in m["content"]
                                             if b.get("type") == "tool_result"})
        after = marks + self.marks(self.plain(self.digest(resp)[0]))
        reached = [[len(marks), code.session, code.answered]] if code.answered else []
        if resp["refusal"]:                 # the agent keeps nothing of the reply, and the process has ended
            self._code, after = None, marks
        elif code.said and not code.calls:
            reached.append([len(after), code.session, code.said])
        self._write(path, state, after, reached)
        return resp

    @staticmethod
    def _read(path: Path, frame: str) -> dict[str, Any]:
        """What Claude Code has of this conversation: a mark for each transcript item, and the positions from which a
        session can go on, as [number of items, session, message]."""
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["frame"] == frame and all(len(point) == 3 for point in state["points"]):
                return {"id": state["id"], "frame": frame, "items": list(state["items"]), "points": state["points"]}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return {"id": None, "frame": frame, "items": [], "points": []}

    def _write(self, path: Path, state: dict[str, Any], items: list[str], points: list[Any]) -> None:
        # The ID tells whether another window has used the conversation since.
        state = {**state, "id": uuid.uuid4().hex, "items": items, "points": state["points"] + points}
        temp = path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(state), encoding="utf-8")
            os.replace(temp, path)
        except OSError:                 # the reply matters more; the next call finds an older state and goes on from it
            pass
        self._state_id = state["id"]

    def _count_failed(self, agent: Any, exc: Any) -> None:
        """Requests that were answered before the one that failed."""
        if exc.usage:
            agent.account({"usage": self.usage(exc.usage), "model": agent.cfg["model"], "status": "failed"})

    def _waiting(self, agent: Any) -> dict[str, Any]:
        kinds: dict[int, str] = {}

        def notify(event: dict[str, Any]) -> None:
            if event["type"] == "stream_event":
                agent._response_started = True
                self.relay(agent, json.loads(json.dumps(event["event"]), object_hook=lambda d: SimpleNamespace(**d)),
                           kinds)
            elif event["type"] == "rate_limit_event":
                self._limit = event.get("rate_limit_info") or {}
                remember_usage(self._limit)
            elif event.get("subtype") == "api_retry":
                agent._summary, agent._pending_summaries = "", []       # the reply starts again
                wait, status = float(event.get("retry_delay_ms") or 0) / 1000, event.get("error_status")
                reason = f"HTTP {status}" if status else "no answer from the API"
                attempt, limit = event.get("attempt") or 1, event.get("max_retries")
                if status == 429 or (status or 0) >= 500:               # as Agent._backoff counts them
                    agent.meta["throttle_waits"] += 1
                    agent.meta["throttle_wait_s"] += wait
                agent.log(f"model call failed ({reason}); Claude Code retries in {wait:.1f}s")
                agent.observe("retry", reason=reason, status=status, wait_s=wait, attempt=attempt, max_retries=limit,
                              detail=str(event.get("error") or ""), layer="request", retry_at=time.time() + wait,
                              waiting_for_network=False)
        return {"check": agent._check_cancel, "notify": notify, "timeout": stall_timeout(agent)}

    @staticmethod
    def limit_text(words: str, resets_at: Any) -> str:
        """Claude Code's own words about a reached limit, with the time it resets if they lack it."""
        if "reset" in words or not sound_time(resets_at):
            return words
        at = time.strftime("%Y-%m-%d at %H:%M", time.localtime(resets_at))
        return f"{words.rstrip('.')}. The limit resets on {at}."

    def _response(self, agent: Any, reply: dict[str, Any], answered: set[Any]) -> dict[str, Any]:
        """*reply* as a normalized response. Claude Code refuses a call of an unknown tool, but can say so only after
        the results of the other calls. The transcript gets that at once, so that no call is without a result."""
        messages = []
        for message in reply["messages"]:
            content = [b for b in message["content"]
                       if b["type"] != "tool_result" or b.get("tool_use_id") not in answered]
            if content:
                messages.append({"role": message["role"], "content": content})
        settled = {b.get("tool_use_id") for m in messages for b in m["content"] if b["type"] == "tool_result"}
        refused = [{"type": "tool_result", "tool_use_id": b["id"], "is_error": True,
                    "content": f"No such tool available: {b['name']}"}
                   for m in messages for b in m["content"]
                   if b["type"] == "tool_use" and b["id"] not in settled and b["id"] not in reply["calls"]]
        if refused:
            messages.append({"role": "user", "content": refused})
        # What Claude Code itself tells the model, e.g. after the output limit, is not the person's.
        messages = [m if m["role"] == "assistant" or any(b["type"] == "tool_result" for b in m["content"]) else
                    {"role": "system", "content": _text(m["content"])} for m in messages]
        stop = reply["stop_reason"]
        cut = stop in ("max_tokens", "model_context_window_exceeded")
        return {"output": messages, "calls": reply["calls"], "model": agent.cfg["model"], "stop_reason": stop,
                "status": "incomplete" if cut else "completed",
                "incomplete_details": {"reason": stop} if cut or stop == "refusal" else None,
                "refusal": {"type": "refusal"} if stop == "refusal" else None, "usage": self.usage(reply["usage"])}

    @staticmethod
    def usage(requests: list[dict[str, Any]]) -> dict[str, Any]:
        """The sum of several requests, and each of them: they are billed one by one. The context is as large as the
        input of the last: it holds the others."""
        each = [token_usage(u.get("input_tokens"), u.get("output_tokens"), u.get("cache_read_input_tokens"),
                            u.get("cache_creation_input_tokens"), separate_cache=True) for u in requests]
        for usage, reported in zip(each, requests):
            usage["input_tokens_details"]["cache_write_1h_tokens"] = hour_tokens(reported)
        usage = token_usage(sum(u["input_tokens"] for u in each), sum(u["output_tokens"] for u in each),
                            sum(u["input_tokens_details"]["cached_tokens"] for u in each),
                            sum(u["input_tokens_details"]["cache_write_tokens"] for u in each))
        usage["output_tokens_details"] = {"reasoning_tokens": 0}
        if each:
            usage["last_request"], usage["requests"] = each[-1], each
        return usage


PROVIDERS = {RESPONSES: Responses, CHAT: Chat, ANTHROPIC: Anthropic, COPILOT: Copilot, CLAUDE: Claude}


# ---- switching APIs mid-session (/model across Responses, Anthropic Messages and Chat Completions) ----------------- #
FORMAT_NAMES = {RESPONSES: "OpenAI Responses", ANTHROPIC: "Anthropic Messages", CHAT: "Chat Completions",
                CLAUDE: "Anthropic Messages"}
_OTHER_URL_IMAGE = "[harness] an image that was not inline data was left out when the transcript changed format"
_ANTHROPIC_TOOL_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _anthropic_id(raw: Any, mapping: dict[str, str]) -> str:
    """Anthropic rejects tool_use IDs outside `^[a-zA-Z0-9_-]{1,64}$` (Responses IDs may have `|` or >64 chars)."""
    s = str(raw or "")
    if s in mapping:
        return mapping[s]
    if _ANTHROPIC_TOOL_ID.match(s) and s not in mapping.values():
        mapping[s] = s
        return s
    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", s)[:48].strip("_") or "call"
    cand = f"{stem}_{hashlib.sha256(s.encode('utf-8')).hexdigest()[:12]}"[:64]
    mapping[s] = cand
    return cand


def _plain(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(str(p.get("text") or "") for p in content or []
                   if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"))


def _anthropic_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    out: list[dict[str, Any]] = []
    for p in content or []:
        t = p.get("type") if isinstance(p, dict) else None
        if t in ("input_text", "output_text", "text") and p.get("text"):
            out.append({"type": "text", "text": p["text"]})
        elif t == "refusal" and p.get("refusal"):
            out.append({"type": "text", "text": p["refusal"]})
        elif t in ("input_image", "image_url"):
            raw_url = p.get("image_url")
            url = raw_url.get("url") if isinstance(raw_url, dict) else raw_url
            if isinstance(url, str) and url.startswith(imagefiles.PREFIX):
                out.append({"type": "image", "source": {"type": "url", "url": url}, **_image_info(p)})
                continue
            data = _data_url(str(url or ""))
            out.append({"type": "image", "source": {"type": "base64", "media_type": data[0], "data": data[1]},
                        **_image_info(p)} if data else {"type": "text", "text": _OTHER_URL_IMAGE})
    return out


def to_anthropic(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A Responses transcript as Messages API messages. Encrypted reasoning only works for the model that wrote it,
    so it is left out; calls and their outputs become tool_use / tool_result blocks with valid IDs."""
    out: list[dict[str, Any]] = []
    id_map: dict[str, str] = {}

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if role == "assistant" and out and out[-1]["role"] == "assistant":
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for it in items:
        t, role = it.get("type"), it.get("role")
        if t in RESPONSE_CALLS:
            try:
                inp = json.loads(_response_arguments(it))
            except ValueError:
                inp = {}
            block = {"type": "tool_use", "id": _anthropic_id(it.get("call_id"), id_map),
                     "name": it.get("name"), "input": inp if isinstance(inp, dict) else {}}
            if t == "custom_tool_call":
                block["_custom_tool"] = True
            push("assistant", [block])
        elif t in RESPONSE_RESULTS:
            o = it.get("output")
            push("user", [{"type": "tool_result", "tool_use_id": _anthropic_id(it.get("call_id"), id_map),
                           "content": o if isinstance(o, str) else (_anthropic_parts(o) or "")}])
        elif t == "reasoning":
            continue
        elif role in ("developer", "system"):
            out.append({"role": "system", "content": _plain(it.get("content"))})
        elif role in ("user", "assistant"):
            push(role, _anthropic_parts(it.get("content")))
    return out


def _responses_parts(blocks: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for b in blocks:
        t = b.get("type") if isinstance(b, dict) else None
        if t in ("text", "input_text", "output_text") and b.get("text"):
            out.append({"type": "input_text", "text": b["text"]})
        elif t == "image":
            src = b.get("source") or {}
            if src.get("type") == "url" and str(src.get("url")).startswith(imagefiles.PREFIX):
                out.append({"type": "input_image", "image_url": src["url"], **_image_info(b)})
                continue
            out.append({"type": "input_image", "image_url": f"data:{src.get('media_type')};base64,{src.get('data')}",
                        **_image_info(b)}
                       if src.get("type") == "base64" else {"type": "input_text", "text": _OTHER_URL_IMAGE})
        elif t == "image_url":
            raw_url = b.get("image_url")
            url = raw_url.get("url") if isinstance(raw_url, dict) else raw_url
            if url:
                out.append({"type": "input_image", "image_url": str(url), **_image_info(b)})
        elif t == "input_image" and b.get("image_url"):
            out.append({"type": "input_image", "image_url": str(b["image_url"]), **_image_info(b)})
    return out


def _restore_call(call: dict[str, Any], name: str, arguments: str, custom: set[str]) -> dict[str, Any]:
    # Python function calls can also have just a code argument. Never infer the original form from its shape.
    key = call.get("id")
    if call.get("_custom_tool"):
        try:
            args = json.loads(arguments)
        except (TypeError, ValueError):
            args = None
        if isinstance(args, dict) and set(args) == {"code"} and isinstance(args["code"], str):
            custom.add(key)
            return {"type": "custom_tool_call", "call_id": key, "name": name, "input": args["code"]}
    return {"type": "function_call", "call_id": key, "name": name, "arguments": arguments}


def _restore_result(key: str, output: str, custom: set[str]) -> dict[str, Any]:
    kind = "custom_tool_call_output" if key in custom else "function_call_output"
    custom.discard(key)  # A later turn can reuse the same ID for a different call.
    return {"type": kind, "call_id": key, "output": output}


def to_responses(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A Messages API transcript as Responses items. Thinking blocks only verify for the model that wrote them, so
    they are left out; an image inside a tool result follows the output as a user message."""
    out: list[dict[str, Any]] = []
    custom: set[str] = set()
    for it in items:
        role, c = it.get("role"), it.get("content")
        if role == "system":
            out.append({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": _plain(c)}]})
            continue
        blocks = [{"type": "text", "text": c}] if isinstance(c, str) else [b for b in c or [] if isinstance(b, dict)]
        if role == "assistant":
            texts: list[dict[str, Any]] = []
            for b in blocks:
                if b.get("type") == "text" and b.get("text"):
                    texts.append({"type": "output_text", "text": b["text"]})
                elif b.get("type") == "tool_use":
                    if texts:
                        out.append({"type": "message", "role": "assistant", "content": texts})
                        texts = []
                    out.append(_restore_call(b, b.get("name"), json.dumps(b.get("input") or {}), custom))
            if texts:
                out.append({"type": "message", "role": "assistant", "content": texts})
        elif role == "user":
            parts: list[dict[str, Any]] = []
            for b in blocks:
                if b.get("type") == "tool_result":
                    rc = b.get("content")
                    sub = _responses_parts(rc) if isinstance(rc, list) else []
                    text = _plain(rc) if isinstance(rc, list) else str(rc or "")
                    out.append(_restore_result(b.get("tool_use_id"), text, custom))
                    images = [p for p in sub if p["type"] == "input_image"]
                    if images:
                        out.append({"type": "message", "role": "user", "content": images})
                else:
                    parts += _responses_parts([b])
            if parts:
                out.append({"type": "message", "role": "user", "content": parts})
    return out


def responses_to_chat(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A Responses transcript as Chat Completions messages. Encrypted reasoning is dropped."""
    out: list[dict[str, Any]] = []
    chat = Chat()
    for it in items:
        t, role = it.get("type"), it.get("role")
        if t == "reasoning":
            continue
        if t in RESPONSE_CALLS:
            call = {"id": it.get("call_id"), "type": "function",
                    "function": {"name": it.get("name") or "", "arguments": _response_arguments(it)}}
            if t == "custom_tool_call":
                call["_custom_tool"] = True
            if out and out[-1].get("role") == "assistant":
                out[-1].setdefault("tool_calls", []).append(call)
            else:
                out.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif t in RESPONSE_RESULTS:
            o = it.get("output")
            out.append({"role": "tool", "tool_call_id": it.get("call_id"),
                        "content": o if isinstance(o, str) else _plain(o)})
        elif role in ("developer", "system"):
            out.append(chat.note(_plain(it.get("content"))))
        elif role == "user":
            c = it.get("content")
            out.append({"role": "user", "content": c} if isinstance(c, str) else chat.user(_responses_parts(c or [])))
        elif role == "assistant":
            text = _plain(it.get("content"))
            if text:
                if out and out[-1].get("role") == "assistant" and not out[-1].get("tool_calls"):
                    out[-1]["content"] = (out[-1].get("content") or "") + text
                else:
                    out.append({"role": "assistant", "content": text})
    return out


def chat_to_responses(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A Chat Completions transcript as Responses items. Vendor-specific reasoning fields are left out."""
    out: list[dict[str, Any]] = []
    custom: set[str] = set()
    for it in items:
        role, c = it.get("role"), it.get("content")
        if role in ("system", "developer"):
            out.append({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": _plain(c)}]})
        elif role == "user":
            parts = [{"type": "input_text", "text": c}] if isinstance(c, str) else _responses_parts(c or [])
            if parts:
                out.append({"type": "message", "role": "user", "content": parts})
        elif role == "assistant":
            text = _plain(c)
            if text:
                out.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]})
            for tc in it.get("tool_calls") or []:
                fn = tc.get("function") or {}
                out.append(_restore_call(tc, fn.get("name"), fn.get("arguments") or "{}", custom))
        elif role == "tool":
            out.append(_restore_result(it.get("tool_call_id"), c if isinstance(c, str) else _plain(c), custom))
    return out


def convert(items: list[dict[str, Any]], src: str, dst: str) -> list[dict[str, Any]] | None:
    """*items* in the transcript format of *dst*, or None when *src* or *dst* is unknown."""
    if src == dst and src in PROVIDERS:
        return items
    old, new = transcript_format(src), transcript_format(dst)
    if old == new == ANTHROPIC:
        kept = json.loads(json.dumps(items))
        Anthropic().strip_reasoning(kept)
        kept = Anthropic.sendable(kept)
        if dst == ANTHROPIC:                    # which takes a system message only after one of the user
            for before, item in zip(kept, kept[1:]):
                if item.get("role") == "system" and before.get("role") == "assistant":
                    item["role"], said = "user", _plain(item.get("content"))
                    if not said.startswith("[harness]"):        # Claude Code's words, not the person's
                        item["content"] = "[harness] " + said
        return kept
    to_resp = {RESPONSES: Responses.sendable, ANTHROPIC: to_responses, CHAT: chat_to_responses}.get(old)
    from_resp = {RESPONSES: lambda x: x, ANTHROPIC: to_anthropic, CHAT: responses_to_chat}.get(new)
    return from_resp(to_resp(items)) if to_resp and from_resp else None


def transcript_format(name: Any) -> str | None:
    """Whose native format a transcript of provider *name* has; None for a provider this version does not know."""
    return getattr(PROVIDERS.get(name), "transcript_format", None)


def get(name: str | None) -> Any:
    try:
        return PROVIDERS[name or RESPONSES]()
    except KeyError:
        raise ValueError(f"unknown provider {name!r}; choose one of {', '.join(PROVIDERS)}") from None


def key_env(cfg: dict[str, Any], provider: Any) -> str | None:
    """The variable that holds the API key of a session with this config. One the config names is used as named. The
    provider's own (OPENAI_API_KEY, ANTHROPIC_API_KEY) stands in only at the provider's own address: that key is
    that service's, and an address set for another service must name the key it is to be sent."""
    named = cfg.get("api_key_env")
    if named:
        return str(named)
    own = str(provider.api_base or "").rstrip("/")
    return provider.api_key_env if own and str(cfg.get("api_base") or own).rstrip("/") == own else None


def api_key(env_name: str | None) -> str | None:
    """The key named *env_name*: from the environment, else the one saved under that name with `freehand login
    <provider>` (auth.json)."""
    if not env_name:
        return None
    value = os.environ.get(env_name)
    if not value:
        try:
            value = _auth.Store().api_keys().get(env_name)
        except Exception:  # noqa: BLE001  (a task container without a home directory has no saved keys)
            return None
    return value.strip() if value else None


def request_key(env_name: str | None) -> str | None:
    """Validate only the selected key, not unrelated settings checked while choosing a sign-in."""
    key = api_key(env_name)
    # HTTP header errors can include the entire value. Reject it before handing it to the transport.
    if key is not None and (not key or not key.isascii() or not key.isprintable()):
        raise _auth.NeedLogin(f"Invalid API key for {env_name}; check the value for unexpected characters.")
    return key

