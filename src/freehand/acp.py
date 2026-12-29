"""ACP v1 over newline-delimited JSON-RPC on stdio; no changes to the agent's tools or loop."""
from __future__ import annotations

import base64
import binascii
import contextlib
import json
import os
import queue
import re
import select
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

from freehand import __version__, acp_mcp, connections, control, mcp, session, ui, usercommands
from freehand.runtime import claude, osutil, providers
from freehand.runtime.agent import image_part

TURN_FAILED = "The Freehand turn failed or reached a usage limit."
SESSION_IN_USE = 1001  # Application errors live outside the JSON-RPC and ACP reserved ranges.
PROMPT_NOT_SENT = "Session is running in another Freehand process; the prompt was not sent."
EFFORT_SETTING = "reasoning_effort"
MAX_BYTES = 16 * 1024 * 1024
ENVELOPE_BYTES = 1024                   # room in a message of MAX_BYTES for all but the content of a tool update
ACP_COMMANDS = {
    "compact": {"description": "Ask the model to trim its context for the next turn",
                "input": {"hint": "Optional instructions about what to keep"},
                "_meta": {"freehand/command": {"kind": "builtin"}}},
}


class RpcError(Exception):
    def __init__(self, code: int, message: str, **data: Any):
        self.error: dict[str, Any] = {"code": code, "message": message}
        if data:
            self.error["data"] = data


def string(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RpcError(-32602, f"{key} must be a nonempty string.")
    return value


def session_id(params: dict[str, Any]) -> str:
    sid = string(params, "sessionId")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sid):
        raise RpcError(-32602, "Invalid sessionId.")
    return sid


def content(blocks: Any) -> tuple[list[str], list[tuple[str, bytes]], int | None]:
    if not isinstance(blocks, list) or not blocks:
        raise RpcError(-32602, "prompt must be a nonempty list of content blocks.")
    texts, images = [], []
    first_text = None
    for block in blocks:
        if not isinstance(block, dict):
            raise RpcError(-32602, "Content blocks must be objects.")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RpcError(-32602, "Text content must be a string.")
            # Resource labels and contents also go into texts, but only an explicit text block can invoke a command.
            if first_text is None:
                first_text = len(texts)
            texts.append(text)
        elif kind == "resource_link":
            texts.append(f"{string(block, 'name')}: {string(block, 'uri')}")
        elif kind in ("image", "resource"):
            resource = block if kind == "image" else block.get("resource")
            if not isinstance(resource, dict):
                raise RpcError(-32602, "resource must be an object.")
            label = "image" if kind == "image" else string(resource, "uri")
            if kind == "resource" and isinstance(resource.get("text"), str):
                texts.append(f"{label}:\n{resource['text']}")
                continue
            try:
                data = base64.b64decode(string(resource, "data" if kind == "image" else "blob"), validate=True)
            except (ValueError, binascii.Error):
                raise RpcError(-32602, "Invalid base64 content.") from None
            mime = resource.get("mimeType", "")
            if isinstance(mime, str) and mime.startswith("image/"):
                part = image_part(data)
                if not part or not part["image_url"].startswith(f"data:{mime};"):
                    raise RpcError(-32602, "Unsupported image format or mismatched MIME type.")
                images.append((label, data))
            elif kind == "resource":
                try:
                    texts.append(f"{label}:\n{data.decode('utf-8')}")
                except UnicodeDecodeError:
                    raise RpcError(-32602, "Binary resources other than images are not supported.") from None
            else:
                raise RpcError(-32602, "Image content requires a supported image MIME type.")
        else:
            raise RpcError(-32602, "Unsupported prompt content type.")
    if len(images) > control.IMAGES_MAX or not (images or any(t.strip() for t in texts)):
        raise RpcError(-32602, "The prompt is empty or contains too many images (maximum 8).")
    return texts, images, first_text


MODELS_WAIT_S = 3                       # for a connection without a saved list: opening a session waits for its service


# Never send a provider response, an OS error or unexpected exception text as a protocol diagnostic.
COMPACTION_DIAGNOSTICS = {ui.compaction_note({"error": reason}) for reason in (
    "no complete messages to compact", "not enough context space to generate a summary",
    "the summary was empty, incomplete, refused, or contained tool calls",
    "the model did not return a compaction plan", "invalid summary or group numbers",
    "the summary would not reduce the context", "the transcript changed while summarizing; kept the edit",
)}


def edit_content(edits: list[dict]) -> list[dict]:
    blocks = []
    for edit in edits:
        if not isinstance(edit, dict):
            continue
        path, patch = edit.get("path"), edit.get("patch")
        if not isinstance(path, str) or not isinstance(patch, str):
            continue
        if edit.get("hidden") or edit.get("truncated"):
            # Only the headers and counts: an entry in an older journal can also have a part of the body.
            headers = re.match(r"(?:diff --git .*\n)?--- .*\n\+\+\+ .*(?:\n|$)", patch)
            edit = {"path": path, "patch": headers[0] if headers else "", "truncated": True,
                    **({"hidden": True} if edit.get("hidden") else {}),
                    **{k: edit[k] for k in ("added", "removed") if type(edit.get(k)) is int and edit[k] >= 0}}
            # Equal sides prevent clients without metadata support from inferring a deletion.
            placeholder = "[Diff hidden]" if edit.get("hidden") else "[Diff truncated]"
            blocks.append({"type": "diff", "path": path, "oldText": placeholder, "newText": placeholder,
                           "_meta": {"freehand/patch": edit}})
            continue
        # Other clients can compare the excerpts; the patch preserves exact file ranges, moves and deletions.
        old, new = [], []
        sides: list[list[str]] = []
        for line in patch.partition("\n@@")[2].split("\n")[1:]:
            if line.startswith("@@"):
                old.append("…\n")
                new.append("…\n")
            elif line.startswith("\\") and sides:
                for side in sides:
                    side[-1] = side[-1].removesuffix("\n")
            elif line:
                sides = [old, new] if line[0] == " " else [old] if line[0] == "-" else [new]
                for side in sides:
                    side.append(line[1:] + "\n")
        blocks.append({"type": "diff", "path": path, "oldText": None if patch.startswith("--- /dev/null\n")
                       else "".join(old), "newText": "".join(new), "_meta": {"freehand/patch": edit}})
    return blocks


def image_content(data_urls: list[str], max_bytes: int) -> list[dict]:
    """Images that fit in *max_bytes* of JSON, and a count of the others. A client can drop an oversized message whole,
    and with it the tool's final status."""
    blocks = []
    omitted = 0
    for url in data_urls:
        mime, _, data = url.removeprefix("data:").partition(";base64,")
        block = {"type": "content", "content": {"type": "image", "mimeType": mime, "data": data}}
        size = len(json.dumps(block))
        if size > max_bytes:
            omitted += 1
            continue
        max_bytes -= size
        blocks.append(block)
    if omitted:
        text = f"[{omitted} viewed image{'s' * (omitted != 1)} not shown: the message would be too large]"
        blocks.append({"type": "content", "content": {"type": "text", "text": text}})
    return blocks


class Conversation:
    def __init__(self, ctl: control.Controller, broker: acp_mcp.Broker, write: Callable[[dict], None]):
        self.ctl, self.broker, self.write = ctl, broker, write
        self.sent: dict[str, tuple[str | None, str]] = {}      # model -> its other connection, the session's own then
        self.lock = threading.RLock()
        self.active = False
        self.cancelled = False
        self.cancel_done = threading.Event()
        self.cancel_done.set()
        self.status = "error"
        self.error_message = ""
        self.not_sent = False               # the turn ended before the prompt was recorded
        self.thought_state: Literal["streaming", "ended"] | None = None
        self.partial_answer = False         # the current model call has shown text that a retry may repeat
        self.tool: str | None = None
        self.output = ""
        self.steers: dict[str, Callable[[str], None]] = {}
        self.finished: threading.Thread | None = None
        ctl.listeners.append(self.event)

    def trusted(self) -> bool:
        # A rejected session config leaves the runtime defaults without a project trust decision.
        return self.ctl.agent.cfg.get("project_instructions") is True

    def available_commands(self) -> list[dict]:
        commands = [{"name": name, **spec} for name, spec in ACP_COMMANDS.items()]
        for cmd in usercommands.available(self.ctl.cwd, self.trusted(), ACP_COMMANDS):
            source = {"kind": cmd["kind"]}
            if cmd["kind"] == "skill":
                source["scope"] = cmd["scope"]
                path = str(Path(cmd["path"]).absolute())
                # Undecodable file names must not break the UTF-8 stream or point the client to a different file.
                with contextlib.suppress(UnicodeEncodeError):
                    path.encode("utf-8")
                    source["path"] = path
            commands.append({"name": cmd["name"], "description": cmd["description"],
                             "input": {"hint": "Optional arguments"}, "_meta": {"freehand/command": source}})
        return commands

    def expand(self, texts: list[str], first_text: int | None) -> str:
        if first_text is not None and texts[first_text].startswith("/"):
            # A template can repeat $ARGUMENTS; attachments and later blocks must only be sent once.
            command = texts[first_text]
            texts[first_text] = usercommands.expand(self.ctl.cwd, command, self.trusted(), ACP_COMMANDS) or command
        return "\n\n".join(texts)

    def config_options(self) -> dict:
        models = self.models()
        with self.ctl.lock:
            cfg = self.ctl.next_config()
            levels = session.model_efforts(cfg)
            effort = session.fit_effort(self.ctl.pending.get(EFFORT_SETTING, cfg[EFFORT_SETTING]), levels)
        options = []
        # A client accepts only a current value that is among the options.
        if not cfg["model"]:
            models.insert(0, ("", None, "no model chosen yet"))
        elif cfg["model"] not in [name for name, _, _ in models]:
            models.insert(0, (cfg["model"], None, ""))
        if levels:
            options.append({"id": "effort", "category": "thought_level", "type": "select",
                            "name": "Reasoning effort", "currentValue": effort,
                            "options": [{"value": v, "name": ui.effort_label(v, levels).title()} for v in levels]})
        options.append({"id": "model", "category": "model", "type": "select", "name": "Model",
                        "currentValue": cfg["model"] or "",
                        "options": [{"value": name, "name": name or "None", **({"description": where} if where else {})}
                                    for name, _, where in models]})
        return {"configOptions": options}

    def models(self) -> list[tuple[str, str | None, str]]:
        """The models to choose from: the session's connection's, its current one always, then the other ones'."""
        cfg = dict(self.ctl.agent.cfg)
        own = connections.saved_models(cfg)
        if own is None:
            got: list[str] = []

            def fetch() -> None:
                with contextlib.suppress(Exception):    # not signed in, or no network: the prompt says so
                    got.extend(ui.models_now(cfg))
            # Not a daemon if it may renew the ChatGPT sign-in: cut off in that, it would sign the person out.
            fetching = threading.Thread(target=fetch, name="freehand-models",
                                        daemon=cfg.get("provider") != providers.RESPONSES)
            fetching.start()
            fetching.join(MODELS_WAIT_S)                # a slow one is there at the next change of an option
            own = list(got)
        if cfg["model"] and cfg["model"] not in own:
            own.insert(0, cfg["model"])
        offered = connections.offered(cfg, own)
        here = str(cfg.get("connection_id") or "current")
        chosen = self.ctl.pending.get("model")          # still means what it did when it was picked
        kept = {chosen: self.sent[chosen]} if chosen in self.sent else {}
        self.sent = {**{name: (cid, here) for name, cid, _ in offered}, **kept}
        return offered

    def model_connection(self, model: str) -> str | None:
        """The other connection a model was offered from. Going by what was sent, a pick means what the client showed,
        also when a move or a slow model list came in between."""
        cid, here = self.sent.get(model, (None, ""))
        if cid is None and here and here != (self.ctl.agent.cfg.get("connection_id") or "current"):
            return here
        return cid

    def set_config_option(self, key: str, value: str) -> dict:
        if self.ctl.locked_elsewhere():
            raise RpcError(SESSION_IN_USE, "Session is running in another Freehand process.")
        if key == "model":
            if value not in self.sent:
                raise RpcError(-32602, "Unsupported model.")
            connection = self.model_connection(value)
            try:
                self.ctl.configure("model", value, connection)
            except control.ControlError as exc:         # Freehand's own words (what to sign in to, or to set)
                raise RpcError(-32602, str(exc)) from None
            except (OSError, ValueError):
                raise RpcError(-32602, "The session could not be moved to this model.") from None
            return self.config_options()
        if key != "effort":
            raise RpcError(-32602, "Unsupported session option.")
        try:
            self.ctl.configure(EFFORT_SETTING, value)
        except control.ControlError:
            raise RpcError(-32602, "Unsupported reasoning effort.") from None
        return self.config_options()

    def update(self, **update: Any) -> None:
        if update["sessionUpdate"] != "agent_thought_chunk":
            self.thought_state = None
        self.write({"jsonrpc": "2.0", "method": "session/update",
                    "params": {"sessionId": self.ctl.dir.name, "update": update}})

    def usage(self, kind: str, used: int | None, **counts: int | None) -> None:
        agent = self.ctl.agent
        size = agent.cfg.get("context_window")
        if type(size) is not int or size <= 0 or type(used) is not int or used < 0:
            return
        meta = {"kind": kind, "turn": agent.meta["turn"], "capturedAt": time.time_ns() // 1_000_000}
        model = agent.cfg.get("model")
        if isinstance(model, str) and model:
            meta["model"] = model
        meta.update({key: value for key, value in counts.items() if type(value) is int and value >= 0})
        self.update(sessionUpdate="usage_update", used=used, size=size, _meta={"freehand/usage": meta})

    def text(self, kind: str, text: str, *, complete: bool = False) -> None:
        if not text:
            return
        if kind == "agent_thought_chunk":
            # ACP clients concatenate adjacent chunks; only separate distinct summary parts.
            if self.thought_state == "ended":
                text = "\n\n" + text
            self.thought_state = "ended" if complete else "streaming"
        self.update(sessionUpdate=kind, content={"type": "text", "text": text})

    def start_tool(self, event: dict[str, Any]) -> None:
        self.tool = uuid.uuid4().hex
        self.output = ""
        args = event.get("args") or {}
        name = event.get("name", "tool")
        self.update(sessionUpdate="tool_call", toolCallId=self.tool, title=str(args.get("description") or name),
                    kind="execute" if name in ("bash", "python") else "other",
                    status="in_progress", rawInput=args)

    def tool_update(self, text: str, status: str, event: dict[str, Any] | None = None) -> None:
        if self.tool:
            blocks = [{"type": "content", "content": {"type": "text", "text": text}}]
            meta = {}
            if event:
                if isinstance(event.get("edits"), list):
                    blocks.extend(edit_content(event["edits"]))
                if event.get("viewed_images"):
                    room = MAX_BYTES - ENVELOPE_BYTES - len(json.dumps(blocks))
                    blocks.extend(image_content(event["viewed_images"], room))
                if event.get("interrupted"):
                    meta["freehand/interrupted"] = True
                if event.get("edits_truncated"):
                    meta["freehand/editsTruncated"] = True
            self.update(sessionUpdate="tool_call_update", toolCallId=self.tool, status=status, content=blocks,
                        **({"_meta": meta} if meta else {}))

    def end_tool(self, event: dict[str, Any]) -> None:
        text = event.get("output", "")
        if event.get("interrupted") and not text:
            text = self.output
        self.tool_update(text, "completed" if event.get("ok") else "failed", event)
        self.tool = None

    def event(self, event: dict[str, Any]) -> None:
        with self.lock:
            if not self.active:
                return
            kind = event["type"]
            if kind == "user":
                self.status = "running"
                receipt = self.steers.pop(event.get("queue_id"), None)
                if receipt:
                    receipt("injected")
            elif kind == "model_usage":
                self.usage("model_call", event["input_tokens"], requestedAt=event["requested_at_ms"],
                           cachedTokens=event["cached_tokens"], cacheWriteTokens=event["cache_write_tokens"])
            elif kind == "context_edit":
                before, after = event.get("tokens_before"), event.get("tokens_after")
                if before is not None and after is not None and after < before:
                    self.usage("transcript_edit", after, tokensBefore=before)
            elif kind == "compaction":
                if event["success"]:
                    self.usage("compaction", event["tokens_after"], tokensBefore=event["tokens_before"])
                if not event.get("manual"):
                    return
                self.status = "replied" if event["success"] else "compaction_failed"
                if event["success"]:
                    self.text("agent_message_chunk", event["note"])
                else:
                    note = event["note"]
                    self.error_message = (note if note in COMPACTION_DIAGNOSTICS else
                                          "Freehand could not compact the context.")
            elif kind == "idle" and event.get("problem"):   # a model chosen mid-turn was refused: say what it is on
                self.update(sessionUpdate="config_option_update", **self.config_options())
            elif kind == "invalid_prompt":
                self.error_message = "The provider rejected the prompt (invalid_prompt). Try a different prompt."
            elif kind in ("model_call", "compaction_start"):
                self.partial_answer = False
            elif kind in ("text", "reasoning"):
                if kind == "text" and event.get("delta", "").strip():
                    self.partial_answer = True
                self.text("agent_message_chunk" if kind == "text" else "agent_thought_chunk", event.get("delta", ""))
            elif kind == "block_end" and self.thought_state == "streaming":
                self.thought_state = "ended"
            elif kind in ("retry", "transport_fallback"):
                # ACP chunks cannot be retracted; separate a restarted response from its partial predecessor.
                # ACP has no transient status for the other retries, and a message for each would stay in the chat.
                if self.partial_answer:
                    self.partial_answer = False
                    self.text("agent_message_chunk",
                              "\n\n[Retrying the model request; partial output may repeat.]\n\n")
                elif self.thought_state == "streaming":
                    self.thought_state = "ended"
            elif kind == "tool_start":
                self.start_tool(event)
            elif kind == "tool_output" and self.tool:
                self.output = (self.output + event.get("delta", ""))[:control.OUTPUT_MAX]
                self.tool_update(self.output, "in_progress")
            elif kind == "tool_end":
                self.end_tool(event)
            elif kind == "turn_end":
                self.status = event["status"]
                # Only the ACP client may start the next prompt with unread input, not Controller.work.
                if self.steers and self.status in ("replied", "done"):
                    self.ctl.agent.take_pending()
                # only a session another process took first ends in an error with the message handed back
                self.not_sent = self.status == "error" and bool(event.get("not_sent"))
                if self.status not in ("replied", "interrupted", "error"):
                    self.text("agent_message_chunk", event.get("summary", ""))

    def prompt(self, rid: Any, blocks: Any, finish: Callable[[Any, dict], None]) -> None:
        texts, images, first_text = content(blocks)
        compact = re.match(r"^/compact(?:\s|$)", texts[0] if texts else "")
        if compact and any(block["type"] != "text" for block in blocks):
            raise RpcError(-32602, "/compact does not accept attachments.")
        with self.lock:
            if self.active:
                raise RpcError(SESSION_IN_USE, "A prompt is already running in this session.")
            self.ctl.require_credentials()
            self.thought_state = None
            self.active, self.cancelled, self.status, self.not_sent = True, False, "error", False
            self.error_message = TURN_FAILED
        try:
            if compact:
                self.ctl.send("\n\n".join(texts)[compact.end():], compact=True)
            else:
                self.ctl.send(self.expand(texts, first_text), images)
        except Exception:
            self.active = False
            raise

        def wait() -> None:
            self.ctl.worker.join()
            while True:
                self.cancel_done.wait()
                with self.lock:
                    if not self.cancel_done.is_set():
                        continue
                    if self.tool:
                        self.tool_update(self.output, "failed")
                        self.tool = None
                    reasons = {"replied": "end_turn", "done": "end_turn", "stopped_refusal": "refusal",
                               "stopped_max_turns": "max_turn_requests", "context_full": "max_tokens"}
                    if self.not_sent:
                        reply = {"error": {"code": SESSION_IN_USE, "message": PROMPT_NOT_SENT}}
                    elif compact and self.status == "replied":
                        # The transcript is already committed, even if a late cancel crossed its receipt.
                        reply = {"result": {"stopReason": "end_turn"}}
                    elif self.cancelled or self.status == "interrupted":
                        reply = {"result": {"stopReason": "cancelled"}}
                    elif self.status in reasons:
                        reply = {"result": {"stopReason": reasons[self.status]}}
                    else:
                        message = self.error_message
                        if (message == TURN_FAILED and self.status == "error"
                                and self.ctl.agent.provider.name == providers.CLAUDE):
                            message += (" If Claude Code is not signed in, `freehand login claude` in a terminal "
                                        "says so.")
                        reply = {"error": {"code": -32603, "message": message}}
                    # Return unread messages to the client before it closes the turn or retries them.
                    self.ctl.agent.take_pending()
                    for receipt in self.steers.values():
                        receipt("promptRequired")
                    self.steers.clear()
                    self.active = False
                    finish(rid, reply)
                    return

        self.finished = threading.Thread(target=wait, name="freehand-acp-prompt", daemon=True)
        self.finished.start()

    def steer(self, blocks: Any, receipt: Callable[[str], None]) -> None:
        texts, images, first_text = content(blocks)
        text = self.expand(texts, first_text)
        # Controller.send starts a new worker when idle. Check and enqueue under the same lock, in event order.
        with self.ctl.lock, self.lock:
            if not self.active or self.cancelled or self.status != "running" or not self.ctl.busy:
                receipt("promptRequired")
                return
            self.ctl.send(text, images, mode="steer")
            self.steers[self.ctl.waiting[-1]["id"]] = receipt

    def cancel(self) -> None:
        with self.lock:
            if not self.active:
                return
            self.cancelled = True
            self.cancel_done.clear()
        try:
            self.ctl.interrupt()
            self.broker.cancel()
        finally:
            self.cancel_done.set()

    def replay(self) -> None:
        for event in control.history(self.ctl.dir, include_edits=True):
            kind = event["type"]
            if kind in ("user", "assistant", "thought"):
                self.text({"user": "user_message_chunk", "assistant": "agent_message_chunk",
                           "thought": "agent_thought_chunk"}[kind], event.get("text", ""), complete=True)
                for name in event.get("pictures", []):
                    data, mime = self.ctl.image_file(str(self.ctl.dir / "images" / name))
                    self.update(sessionUpdate="user_message_chunk", content={"type": "image", "mimeType": mime,
                                                                            "data": base64.b64encode(data).decode()})
            elif kind == "tool":
                self.start_tool(event)
                self.end_tool(event)

    def close(self) -> None:
        self.cancel()
        self.ctl.close()
        if self.ctl.tail:
            self.ctl.tail.set()
        if self.finished:
            self.finished.join(10)
        self.broker.close()
        self.ctl.listeners.remove(self.event)


class Server:
    def __init__(self, write: Callable[[dict], None], overrides: dict[str, Any] | None = None):
        self.write, self.overrides = write, overrides or {}
        self.initialized = False
        self.is_orca = False
        self.sessions: dict[str, Conversation] = {}
        self.pending: set[Any] = set()
        self.lock = threading.Lock()

    def finish(self, rid: Any, reply: dict[str, Any]) -> None:
        error = reply.get("error")
        if self.is_orca and error and error["code"] == SESSION_IN_USE:
            # Orca recognizes this code and phrase as temporary, keeping the saved session on a refused load.
            error.update(code=-32603, message=error["message"] + " Retry when the session is idle.")
        with self.lock:
            self.write({"jsonrpc": "2.0", "id": rid, **reply})
            self.pending.discard(rid)

    def receive(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)
                or ("id" in msg and type(msg["id"]) not in (int, str, type(None)))):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}})
            return
        method, rid = msg["method"], msg.get("id")
        notification = "id" not in msg
        if notification and method != "session/cancel":
            return
        if not notification:
            with self.lock:
                if rid in self.pending:
                    # Do not send a second response bearing the id of the still-running request.
                    self.write({"jsonrpc": "2.0", "id": None,
                                "error": {"code": -32600, "message": "Duplicate outstanding request id"}})
                    return
                self.pending.add(rid)
        try:
            params = msg.get("params", {})
            if not isinstance(params, dict):
                raise RpcError(-32602, "params must be an object.")
            result = self.dispatch(method, params, rid)
            if method in ("session/prompt", "_session/steering"):
                return
            reply = {"result": result}
        except RpcError as exc:
            reply = {"error": exc.error}
        except control.AuthenticationRequired as exc:
            message = "Authentication required. Run `freehand login` in a terminal first."
            if str(exc) == claude.INSTALL:                  # Freehand's own words
                message = claude.INSTALL
            reply = {"error": {"code": -32000, "message": message}}
        except control.SessionInUse:
            reply = {"error": {"code": SESSION_IN_USE, "message": PROMPT_NOT_SENT}}
        except acp_mcp.BindingInUse as exc:
            reply = {"error": {"code": SESSION_IN_USE, "message": str(exc)}}
        except ValueError:
            reply = {"error": {"code": -32602, "message": "Invalid session or MCP configuration."}}
        except Exception:
            # Client MCP values and provider errors may carry secrets. Protocol diagnostics must not echo them.
            reply = {"error": {"code": -32603, "message": "Freehand could not complete the request."}}
        if not notification:
            self.finish(rid, reply)

    def dispatch(self, method: str, params: dict[str, Any], rid: Any) -> dict[str, Any]:
        if method == "initialize":
            if self.initialized:
                raise RpcError(-32600, "Already initialized.")
            if type(params.get("protocolVersion")) is not int or params["protocolVersion"] < 1:
                raise RpcError(-32602, "protocolVersion must be a positive integer.")
            if not isinstance(params.get("clientCapabilities", {}), dict):
                raise RpcError(-32602, "clientCapabilities must be an object.")
            client = params.get("clientInfo")
            self.is_orca = isinstance(client, dict) and client.get("name") == "orca"
            self.initialized = True
            return {"protocolVersion": 1, "agentInfo": {"name": "freehand", "version": __version__},
                    "_meta": {"steering": {"supported": True, "acknowledgesDelivery": True},
                              "compaction": {"supported": True}},
                    "agentCapabilities": {"loadSession": True,
                                          "promptCapabilities": {"image": True, "embeddedContext": True},
                                          "mcpCapabilities": {"http": True, "sse": False}}, "authMethods": []}
        if not self.initialized:
            raise RpcError(-32600, "Initialize the connection first.")
        if method in ("session/new", "session/load"):
            return self.open(params, load=method == "session/load")
        if method not in ("session/set_config_option", "session/prompt", "session/cancel", "_session/steering"):
            raise RpcError(-32601, "Method not found")
        sid = session_id(params)
        conv = self.sessions.get(sid)
        if conv is None:
            raise RpcError(-32002, "Unknown sessionId; create or load the session first.", sessionId=sid)
        if method == "session/set_config_option":
            return conv.set_config_option(string(params, "configId"), string(params, "value"))
        if method == "_session/steering":
            conv.steer(params.get("prompt"), lambda outcome: self.finish(rid, {"result": {"outcome": outcome}}))
        elif method == "session/cancel":
            conv.cancel()
        else:
            conv.prompt(rid, params.get("prompt"), self.finish)
        return {}

    def open(self, params: dict[str, Any], *, load: bool) -> dict[str, Any]:
        if len(self.sessions) >= 64 and (not load or params.get("sessionId") not in self.sessions):
            raise RpcError(-32001, "Too many open sessions; start another ACP connection.")
        cwd = Path(string(params, "cwd"))
        if not cwd.is_absolute() or not cwd.is_dir():
            raise RpcError(-32602, "cwd must be an existing absolute directory.")
        cwd = cwd.resolve()
        specs = acp_mcp.validate(params.get("mcpServers"), cwd)
        if load:
            sid = session_id(params)
            directory = session.sessions_dir() / sid
            if directory.is_symlink() or not (directory / "config.json").is_file():
                raise RpcError(-32002, "Session not found.", sessionId=sid)
            config = json.loads(osutil.read_text((directory / "config.json")))
            if Path(config["workdir"]).resolve() != cwd:
                raise RpcError(-32602, "cwd does not match the saved session directory.")
            old = self.sessions.get(sid)
            if old and old.active:
                raise RpcError(SESSION_IN_USE, "Cannot load a session while a prompt is running.")
            # Don't tear down the current connection or publish a new binding for a locked session.
            if control.session_locked(directory):
                raise RpcError(SESSION_IN_USE, "Session is running in another Freehand process.")
            if old:
                old.close()
                del self.sessions[sid]
        else:
            directory = session.create(cwd, interactive=True, overrides=self.overrides, orca=self.is_orca)
        broker = acp_mcp.Broker(directory, specs)
        try:
            ctl = control.Controller(directory, cwd, persist_user_defaults=False, include_edits=True,
                                     include_viewed_images=True)
            if ctl.locked_elsewhere():
                ctl.closed = True
                raise RpcError(SESSION_IN_USE, "Session is running in another Freehand process.")
            known = acp_mcp.servers(session.load_settings(), directory)
            names = [name for name, spec in known.items() if not spec.get("_acp_removed")]
            ctl.mcp_names = names
            if load and ctl.agent.has_user_turn:
                ctl.mcp_refresh = ("<context>\nMCP connections have been refreshed for this session. "
                                   "The current server list replaces the earlier list.\n"
                                   + (mcp.note(names, session.own_command() + " mcp") if names else "No MCP servers.")
                                   + "\n</context>")
            conv = Conversation(ctl, broker, self.write)
            if load:
                conv.replay()
            conv.update(sessionUpdate="available_commands_update", availableCommands=conv.available_commands())
            result = conv.config_options()
            self.sessions[directory.name] = conv
        except Exception:
            if "ctl" in locals():
                ctl.closed = True
                ctl.suggestions.cancel()
            broker.close()
            raise
        if not load:
            result["sessionId"] = directory.name
        return result

    def close(self) -> None:
        for conv in self.sessions.values():
            conv.cancel()
        for conv in self.sessions.values():
            conv.close()


class Stdio:
    """Bounded output: memory stays bounded however slowly the client reads, and a client that stops reading holds up a
    sender (and with it a cancellation) for at most STALL_S, after which it counts as gone."""
    STALL_S = 5                      # how long the client may leave one message unread before it counts as gone

    def __init__(self):
        self.queue: queue.Queue[bytes] = queue.Queue(maxsize=128)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.write, name="freehand-acp-stdout", daemon=True)
        self.thread.start()

    def send(self, msg: dict[str, Any]) -> None:
        if self.stopped.is_set():
            return
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        # A burst, such as the replay of a long session on session/load, outruns the writer even while the client
        # reads: wait for room. write() decides when the client has stopped reading, and sets stopped then.
        while not self.stopped.is_set():
            with contextlib.suppress(queue.Full):
                self.queue.put(data, timeout=.1)
                return

    def write(self) -> None:
        fd = sys.stdout.fileno()
        os.set_blocking(fd, False)
        try:
            while not self.stopped.is_set():
                try:
                    data = memoryview(self.queue.get(timeout=.1))
                except queue.Empty:
                    if self.done.is_set():
                        return
                    continue
                deadline = time.monotonic() + self.STALL_S
                while data and not self.stopped.is_set():
                    if time.monotonic() > deadline:
                        self.stopped.set()
                        break
                    if select.select([], [fd], [], .1)[1]:
                        try:
                            data = data[os.write(fd, data):]
                        except BlockingIOError:
                            continue
        except OSError:
            pass
        finally:
            self.stopped.set()                 # however the writer ends, no sender is left waiting for room


def run(overrides: dict[str, Any] | None = None) -> int:
    wire = Stdio()
    server = Server(wire.send, overrides)
    buffer = b""
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        fd = sys.stdin.fileno()
        while not wire.stopped.is_set():
            if not select.select([fd], [], [], .1)[0]:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                if len(raw) > MAX_BYTES:
                    raise RpcError(-32600, "ACP message exceeds 16 MiB.")
                server.receive(raw)
            if len(buffer) > MAX_BYTES:
                raise RpcError(-32600, "ACP message exceeds 16 MiB.")
    except RpcError as exc:
        wire.send({"jsonrpc": "2.0", "id": None, "error": exc.error})
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        with contextlib.suppress(KeyboardInterrupt):
            server.close()
        wire.done.set()
        wire.thread.join(6)
        signal.signal(signal.SIGTERM, previous)
    return 0
