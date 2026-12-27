"""Runs the Claude Code that the person installed and signed in to, and leaves its tool calls to Freehand's own loop.

Claude Code has a loop of its own. Here it carries single model calls: its only tools are Freehand's, offered by an MCP
server in this process, and a call is not answered until Freehand has run the tool. Freehand never signs in to Claude,
and never keeps credentials or the account details that Claude Code reports. Standard library only.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

try:
    from . import auth
except ImportError:
    import auth

TESTED_VERSION = (2, 1, 354)        # older ones are refused: this depends on details that change between versions
START_SECONDS = 60
STOP_SECONDS = 2                    # to save the conversation, which takes it about 0.2
SERVER = "freehand"
TOOL_PREFIX = f"mcp__{SERVER}__"    # how Claude Code names this server's tools to the model
RESULT_CHARS = 500_000              # the most that Claude Code allows before it puts a result in a file instead
INSTALL = "Claude Code is not installed. See https://code.claude.com/docs/en/setup, then run `claude` and sign in."

# Set when Freehand itself runs inside Claude Code: they describe that session, not the one started here.
SURROUNDING_SESSION = ("CLAUDECODE", "CLAUDE_AGENT_SDK_VERSION", "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_ENTRYPOINT",
                       "CLAUDE_CODE_EXECPATH", "CLAUDE_CODE_MESSAGING_SOCKET", "CLAUDE_CODE_MESSAGING_TOKEN",
                       "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_SSE_PORT", "CLAUDE_PID")
# The person's settings for their own use of Claude Code: these would win over what Freehand passes, or change what it
# relies on (saved sessions, the sign-in).
OWN_SETTINGS = ("CLAUDE_CODE_EFFORT_LEVEL", "CLAUDE_EFFORT", "CLAUDE_CODE_DISABLE_THINKING", "MAX_THINKING_TOKENS",
                "CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING", "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_EXTRA_BODY",
                "CLAUDE_CODE_SIMPLE", "CLAUDE_CODE_SKIP_PROMPT_HISTORY")
HOLD_CALLS = {
    "CLAUDE_CODE_MCP_AUTO_BACKGROUND_MS": "0",
    "CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT": "0",
    "MCP_TOOL_TIMEOUT": str(2 ** 31 - 1),               # the longest a JavaScript timer can take, about 24 days
    "MAX_MCP_OUTPUT_TOKENS": "1000000",
    "CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH": "100000",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "DISABLE_AUTO_COMPACT": "1",                        # the context is the model's and the person's to manage
    "DISABLE_AUTOUPDATER": "1",
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",             # "@name" in a message is text, not a file to read and add
}
SESSIONS_FILE = "claude-sessions.txt"   # in a session's .state: the IDs of all its Claude Code sessions, one a line
LOST = re.compile(r"No (message|conversation) found")


class ClaudeError(Exception):
    """*status*: the API's; 0 when the problem is not an answer of the API. *usage*: of the requests that Claude Code
    had made for the same reply before. `ended`: the process is gone, without a word about why."""
    ended = False

    def __init__(self, message: str, status: int = 0, usage: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.usage = usage or []


def find_program() -> str | None:
    """Claude Code on PATH, or where its installers put it: started from the desktop, Freehand can have a short PATH."""
    found = shutil.which("claude")
    if found:
        return os.path.abspath(found)       # it is started in another folder
    places = [Path.home() / ".local" / "bin", Path.home() / ".claude" / "local", Path("/opt/homebrew/bin"),
              Path("/usr/local/bin")]
    node = shutil.which("node")
    if node:
        places.append(Path(os.path.realpath(node)).parent)
    return next((str(place / "claude") for place in places
                 if (place / "claude").is_file() and os.access(place / "claude", os.X_OK)), None)


def environment(use_api_settings: bool = False) -> dict[str, str]:
    """The environment for Claude Code. API keys and other API settings meant for Freehand or other programs would make
    it bill those instead of the person's plan, so they are left out unless the person wants them used."""
    env = {key: value for key, value in os.environ.items() if key not in SURROUNDING_SESSION + OWN_SETTINGS}
    if not use_api_settings:
        env = {key: value for key, value in env.items() if not key.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))}
    return {**env, **HOLD_CALLS}


def hour_tokens(usage: dict[str, Any]) -> int:
    """How many tokens a request put into the one-hour cache, from its usage as the Messages API reports it. That is the
    cache Claude Code uses with a plan; a usage that does not say which one it was is taken to mean it."""
    written = int(usage.get("cache_creation_input_tokens") or 0)
    split = usage.get("cache_creation")
    if not isinstance(split, dict) or "ephemeral_1h_input_tokens" not in split:
        return written
    return min(written, int(split["ephemeral_1h_input_tokens"] or 0))


def sound_time(value: Any) -> bool:
    """Whether a reported time can be shown: time.localtime() fails on absurd ones."""
    return isinstance(value, (int, float)) and 0 < value < 1e11


def usage_path() -> Path:
    return auth.home() / "claude-usage.json"


def remember_usage(info: dict[str, Any]) -> None:
    """Keep what Claude Code reports about the plan's limits (rate_limit_info, with the first reply and when it has
    changed): how much of each window is used and when it resets, and nothing else that is in it."""
    windows = {}
    reported = info.get("unifiedWindows")
    for name, window in (reported.items() if isinstance(reported, dict) else ()):
        used, resets = (window.get("utilization"), window.get("resetsAt")) if isinstance(window, dict) else (None, None)
        if isinstance(used, (int, float)):
            windows[str(name)] = {"used": used, "resets_at": resets if sound_time(resets) else None}
    if not windows:
        return
    path = usage_path()
    temp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    with contextlib.suppress(OSError):                  # only for display: the reply matters more
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            temp.write_text(json.dumps({"reported": time.time(), "windows": windows}), encoding="utf-8")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def known_usage() -> dict[str, Any]:
    """What remember_usage() kept last; {} if nothing."""
    try:
        data = json.loads(usage_path().read_text(encoding="utf-8"))
        whole = (isinstance(data, dict) and isinstance(data.get("reported"), (int, float))
                 and isinstance(data.get("windows"), dict) and all(isinstance(w, dict) and isinstance(
                     w.get("used"), (int, float)) and (w.get("resets_at") is None or sound_time(w["resets_at"]))
                         for w in data["windows"].values()))
        return data if whole else {}
    except (OSError, ValueError):
        return {}


def describe(use_api_settings: bool = False) -> dict[str, Any]:
    """The plan's name ("" if Claude Code does not say) and the models it offers, as [{"slug", "name"}]. Makes no model
    call. Raises ClaudeError if Freehand could not use this Claude Code, e.g. because nobody has signed in."""
    code = ClaudeCode(tempfile.gettempdir(), "default", None, "", [], use_api_settings)
    try:
        code.start()
        return {"plan": code.plan, "models": code.models}
    finally:
        code.close()


def _offered(models: Any) -> list[dict[str, str]]:
    """Claude Code's model list by full names. It has some models twice: as "default" or "opus", say."""
    found: dict[str, str] = {}
    entries = [m for m in models if isinstance(m, dict)] if isinstance(models, list) else []
    for entry in sorted(entries, key=lambda m: m.get("value") == "default"):    # last: its name says less
        slug = entry.get("resolvedModel") or entry.get("value")
        if isinstance(slug, str) and slug:
            found.setdefault(slug, str(entry.get("displayName") or slug))
    return [{"slug": slug, "name": name} for slug, name in found.items()]


def without_addresses(text: str) -> str:
    """Claude Code's messages about a problem can name the account, and they end up in logs and transcripts."""
    # A name before the @ makes it an address, unlike in "node_modules/@anthropic-ai"; its host can lack a dot.
    return re.sub(r"[^\s@\"<>()\[\]/:,;=]{1,64}@[\w-]+(\.[\w-]+)*|@[\w-]+(\.[\w-]+)+", "…", text)


def mcp_result(block: dict[str, Any]) -> dict[str, Any]:
    """A tool_result block of the transcript as the MCP result of that call."""
    content = block.get("content") or ""
    parts = []
    for part in [{"type": "text", "text": content}] if isinstance(content, str) else content:
        source = part.get("source") or {}
        if part.get("type") == "text":
            parts.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "image" and source.get("type") == "base64":
            parts.append({"type": "image", "data": source["data"], "mimeType": source["media_type"]})
        else:
            raise ClaudeError("Tool results for Claude Code can only contain text and inline images.")
    return {"content": parts, "isError": bool(block.get("is_error"))}


class ClaudeCode:
    """One Claude Code process and its conversation.

    start() makes no model call. send() passes on a user message and returns the model's reply. If that asks for tools,
    Claude Code waits for as long as they take: answer() passes on their results and returns the next reply. An error,
    or an exception raised by `check` while waiting, ends the process. close() may be called from any thread.

    `resume` is the session and message of an earlier process to go on from, in a copy of that session. The copy keeps
    the system prompt it had. If Claude Code no longer has them, start() fails with an error that matches LOST. The
    positions to resume from are `session` with `answered` (the last results passed to the model) or `said` (its last
    message; only when that ended the turn).

    `keep_as` is the ID (a UUID) under which Claude Code saves the conversation, so that it can be resumed. Without one
    it saves nothing.

    Claude Code goes on by itself after a safety stop or the output limit. It is not let do that after the stop reasons
    in `ends`: the reply is returned as it is then, and the process has ended."""

    def __init__(self, workdir: str, model: str, effort: str | None, prompt: str, tools: list[dict[str, Any]],
                 use_api_settings: bool = False, resume: tuple[str, str] | None = None, summaries: bool = False,
                 max_output_tokens: int | None = None, ends: tuple[str, ...] = ("refusal",),
                 keep_as: str | None = None) -> None:
        self._workdir, self._model, self._effort, self._prompt = workdir, model, effort, prompt
        self._tools = tools
        self._names = [TOOL_PREFIX + tool["name"] for tool in tools]
        self._use_api_settings = use_api_settings
        self._resume, self._summaries, self._max_output_tokens = resume, summaries, max_output_tokens
        self._ends, self._keep_as = ends, keep_as
        self.plan, self.models = "", []                 # what Claude Code says about them when it starts
        self.session: str | None = None
        self.answered: str | None = None
        self.said: str | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._folder: Path | None = None
        self._listener: socket.socket | None = None
        self._connection: socket.socket | None = None
        self._closed = False
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._usage: list[dict[str, Any]] = []          # of the requests for the reply being waited for
        self.calls: list[str] = []                      # tool_use IDs of the last reply that need a result
        self._held: dict[str, Any] = {}                 # tool_use ID -> the MCP request that waits for its result
        self._results: dict[str, dict[str, Any]] = {}   # tool_use ID -> a result that has not been asked for yet

    # ---- for the caller ------------------------------------------------------------------------------------------ #
    def start(self, check: Callable[[], Any] | None = None) -> None:
        with self._closing_on_error():
            self._launch()
            self._write({"type": "control_request", "request_id": "start", "request": {"subtype": "initialize"}})
            described = listed = False
            deadline = time.monotonic() + START_SECONDS
            # Without its tools listed, Claude Code would send the first message all the same, and the model would
            # find that it has none.
            while not (described and listed):
                try:
                    kind, event = self._next_event(check, deadline - time.monotonic())
                except ClaudeError as exc:
                    if exc.status == 408 and described:
                        raise ClaudeError("Claude Code did not ask for Freehand's tools. Settings of your organization "
                                          "for Claude Code may forbid MCP servers.", 408) from None
                    raise
                if kind == "listed":
                    listed = True
                elif event.get("type") == "control_response":
                    self._check_response(event.get("response") or {})
                    described = True
                elif event.get("type") == "result":     # nothing was asked: the session to resume cannot be used
                    raise ClaudeError(self._problem(event))

    def send(self, content: Any, check: Callable[[], Any] | None = None,
             notify: Callable[[dict[str, Any]], Any] | None = None, timeout: float = 600) -> dict[str, Any]:
        """The reply to a user message (text or Messages API content blocks); see _next_reply."""
        with self._closing_on_error():
            self._usage = []
            if self.calls:
                raise ClaudeError("Claude Code is waiting for tool results.")
            self._results = {}
            self.answered = self.said = None
            self._write({"type": "user", "message": {"role": "user", "content": content}})
            return self._next_reply(set(), check, notify, timeout)

    def answer(self, results: list[dict[str, Any]], check: Callable[[], Any] | None = None,
               notify: Callable[[dict[str, Any]], Any] | None = None, timeout: float = 600) -> dict[str, Any]:
        """The reply to the tool_result blocks for all `calls` of the last reply; see _next_reply."""
        with self._closing_on_error():
            self._usage = []
            self.answered = self.said = None
            answers = {block["tool_use_id"]: mcp_result(block) for block in results}
            if not answers or answers.keys() != set(self.calls):
                raise ClaudeError("These are not the tool results that Claude Code is waiting for.")
            with self._lock:
                # It asks for one call at a time; the others are answered as it gets to them.
                self._results = {call: result for call, result in answers.items() if call not in self._held}
                ready = [(request, answers[call]) for call, request in self._held.items()]
                self._held = {}
            self._in_background(lambda: [self._respond(request, result=result) for request, result in ready])
            return self._next_reply(set(answers), check, notify, timeout)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        atexit.unregister(self.close)
        try:
            if self._keep_as and self._reader is not None:
                # It saves a message a moment after it reports it. Killed before that, it has lost the message. If that
                # had a call, it makes up the call when the session is resumed, even from an earlier position, and says
                # that its outcome is unknown. Its tools must not end first: it could tell the model that they failed.
                with contextlib.suppress(ProcessLookupError):
                    os.kill(self._process.pid, signal.SIGTERM)
                self._reader.join(STOP_SECONDS)         # until its output ends
        finally:
            if self._process is not None:
                self._kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._process.wait(timeout=5)
                with contextlib.suppress(OSError):
                    self._process.stdin.close()
            if self._listener is not None:
                self._listener.close()
            if self._folder is not None:
                shutil.rmtree(self._folder, ignore_errors=True)

    # ---- the process --------------------------------------------------------------------------------------------- #
    @contextlib.contextmanager
    def _closing_on_error(self) -> Any:
        try:
            yield
        except BaseException as exc:
            if isinstance(exc, ClaudeError):
                exc.usage = exc.usage or self._usage
            self.close()
            raise

    def _launch(self) -> None:
        program = find_program()
        if program is None:
            raise ClaudeError(INSTALL)
        with self._lock:                                # so that close() finds either nothing or everything
            if self._closed:
                raise ClaudeError("Claude Code was closed.")
            atexit.register(self.close)
            try:
                # Private to this user (0700), which is what protects the socket. Its path has to be short on macOS.
                self._folder = Path(tempfile.mkdtemp(prefix="freehand-claude-",
                                                     dir="/tmp" if os.access("/tmp", os.W_OK) else None))
                self._listener = socket.socket(socket.AF_UNIX)
                self._listener.bind(str(self._folder / "tools.sock"))
                self._listener.listen(1)
                (self._folder / "prompt.md").write_text(self._prompt, encoding="utf-8", errors="replace")
                with (self._folder / "stderr.log").open("wb") as errors:
                    self._process = subprocess.Popen(
                        self._command(program, self._folder), cwd=self._workdir, stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=errors, start_new_session=True,
                        env=self._environment(program))
            except OSError as exc:
                raise ClaudeError(f"Claude Code could not be started: {exc}") from None
        self._reader = self._in_background(self._read_output)
        self._in_background(self._serve_tools)

    def _environment(self, program: str) -> dict[str, str]:
        env = environment(self._use_api_settings)
        # As a script it needs node, which is often next to it and not on a desktop application's PATH.
        env["PATH"] = os.pathsep.join(filter(None, [env.get("PATH"), os.path.dirname(program)]))
        if self._effort in ("none", "off"):
            env.update(CLAUDE_CODE_DISABLE_THINKING="1", MAX_THINKING_TOKENS="0")
        if self._max_output_tokens:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self._max_output_tokens)
        return env

    def _command(self, program: str, folder: Path) -> list[str]:
        # The desktop application's executable is no Python: its entry point (desktop/bundle_entry.py) runs the relay.
        relay = [*(["__claude_relay__"] if getattr(sys, "frozen", False)
                   else ["-I", str(Path(__file__).with_name("claude_relay.py"))]), str(folder)]
        servers = {SERVER: {"command": sys.executable, "args": relay, "alwaysLoad": True}}
        return [program, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--include-partial-messages", "--model", self._model,
                *(["--effort", self._effort] if self._effort not in (None, "", "none", "off") else []),
                *(["--settings", json.dumps({"showThinkingSummaries": True})] if self._summaries else []),
                *(["--resume", self._resume[0], "--resume-session-at", self._resume[1], "--fork-session"]
                  if self._resume else []),
                *(["--session-id", self._keep_as] if self._keep_as else ["--no-session-persistence"]),
                "--system-prompt-file", str(folder / "prompt.md"), "--setting-sources", "", "--disable-slash-commands",
                "--tools", "", "--allowedTools", ",".join(self._names),
                "--permission-mode", "dontAsk", "--strict-mcp-config",
                "--mcp-config", json.dumps({"mcpServers": servers})]

    def _check_response(self, response: dict[str, Any]) -> None:
        """Refuse a Claude Code that is too old, or that would not use the person's plan."""
        if response.get("subtype") == "error":
            raise ClaudeError(f"Claude Code could not be started: {without_addresses(str(response.get('error')))}")
        info = response.get("response") or {}
        version = str(info.get("claude_code_version") or "unknown")
        if tuple(int(number) for number in re.findall(r"\d+", version)[:3]) < TESTED_VERSION:
            needed = ".".join(map(str, TESTED_VERSION))
            raise ClaudeError(f"Claude Code {version} is too old; Freehand needs {needed}. Run `claude update`.")
        self.models = _offered(info.get("models"))
        if self._use_api_settings:
            return
        account = info.get("account")
        if not isinstance(account, dict) or not account:
            raise ClaudeError("This version of Claude Code does not say how it is signed in, so Freehand cannot tell "
                              "whether it would use your Claude plan.")
        self.plan = str(account.get("subscriptionType") or "")
        if account.get("tokenSource") == "none":
            raise ClaudeError("Claude Code is not signed in. Run `claude` in a terminal and sign in.", 401)
        if account.get("apiKeySource", "none") != "none" or account.get("apiProvider") != "firstParty":
            raise ClaudeError("Claude Code is not signed in with a Claude plan, so its use would be billed separately. "
                              "Run `claude` in a terminal and sign in with your plan.", 401)

    def _in_background(self, action: Callable[[], Any]) -> threading.Thread:
        def run() -> None:
            with contextlib.suppress(OSError, ValueError):      # the other end was closed, which its reader reports
                action()
        thread = threading.Thread(target=run, name="freehand-claude", daemon=True)
        thread.start()
        return thread

    def _write(self, message: dict[str, Any]) -> None:
        def write() -> None:
            self._process.stdin.write(json.dumps(message).encode() + b"\n")
            self._process.stdin.flush()
        self._in_background(write)              # a long message can block, and the caller has to stay cancellable

    def _read_output(self) -> None:
        with self._process.stdout as output:
            for line in output:
                with contextlib.suppress(ValueError):           # not from Claude Code, e.g. from a wrapper script
                    event = json.loads(line)
                    if isinstance(event, dict):
                        self._events.put(("event", event))
        self._end("Claude Code stopped")

    def _kill(self) -> None:
        if self._process.returncode is not None:        # close() has waited for it: the number may be reused
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):  # macOS reports EPERM for a zombie-only group
            os.killpg(self._process.pid, signal.SIGKILL)

    def _end(self, reason: str) -> None:
        """Called by the threads that notice the end. Claude Code must not go on once Freehand cannot follow it."""
        if not self._closed:                            # else close() ends it, once it has saved the conversation
            self._kill()
        detail = ""
        with contextlib.suppress(OSError):
            detail = (self._folder / "stderr.log").read_bytes()[-4000:].decode("utf-8", "replace").strip()
        detail = without_addresses(detail)[-1000:]
        self._events.put(("end", f"{reason}: {detail}" if detail else f"{reason}."))

    def _next_event(self, check: Callable[[], Any] | None, timeout: float) -> tuple[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            if check:
                check()
            if self._closed:
                raise ClaudeError("Claude Code was closed.")
            try:
                kind, event = self._events.get(timeout=0.1)
            except queue.Empty:
                if time.monotonic() > deadline:
                    raise ClaudeError("Claude Code did not respond in time.", 408) from None
                continue
            if kind == "end":
                if check:
                    check()                     # stopping the turn also ends the process: that is no error
                raise self._last_words(event)
            return kind, event

    def _last_words(self, reason: str) -> ClaudeError:
        """The error for an ended process. When it says why it ends, the loss of its tools can be noticed first."""
        self._reader.join(1)
        while not self._events.empty():
            kind, event = self._events.get()
            if kind == "event" and event.get("type") == "result" and event.get("is_error"):
                return ClaudeError(self._problem(event), int(event.get("api_error_status") or 0))
        error = ClaudeError(reason)
        error.ended = True
        return error

    # ---- replies ------------------------------------------------------------------------------------------------- #
    def _next_reply(self, answered: set[str], check: Callable[[], Any] | None,
                    notify: Callable[[dict[str, Any]], Any] | None, timeout: float) -> dict[str, Any]:
        """What the model says until it waits for a tool or ends its turn, as Messages API messages.

        That is one assistant message, except when Claude Code goes on by itself: after the output limit or a dropped
        connection, or when the model calls a tool that does not exist. Claude Code answers such a call
        itself, sometimes only at the start of the next reply, so `calls` lists the tool_use IDs that answer() needs
        results for. `usage` has an entry for every API request. `notify` gets the streamed API events, retries and
        rate limit reports as Claude Code sends them."""
        unseen = set(answered)
        messages: list[dict[str, Any]] = []
        calls: list[str] = []
        usage = self._usage
        stop_reason = held = streamed = whole = None    # the last two: IDs of the last API message of either kind
        complete = False
        while True:
            if complete and stop_reason in self._ends:
                calls = []
                self.close()
                break
            # A call arrives over another channel than the message it belongs to, and can be earlier.
            if held in calls and complete and (not whole or self._quiet()):
                break
            kind, event = self._next_event(check, timeout)
            if kind == "held":
                held = event
                continue
            type_, subtype = event.get("type"), event.get("subtype")
            self.session = event.get("session_id") or self.session
            if notify and (type_ in ("stream_event", "rate_limit_event") or subtype == "api_retry"):
                notify(event)
            if type_ == "stream_event":
                part = event["event"]
                if part["type"] == "message_start":
                    complete, streamed, whole = False, part["message"].get("id"), None
                    usage.append(dict(part["message"].get("usage") or {}))
                elif part["type"] == "message_delta":
                    stop_reason = part["delta"].get("stop_reason")
                    usage[-1].update({k: v for k, v in (part.get("usage") or {}).items() if v is not None})
                elif part["type"] == "message_stop":
                    complete = True
            elif type_ in ("assistant", "user"):
                message = event["message"]
                if message.get("model") == "<synthetic>":       # Claude Code's own words about an error, which follows
                    continue
                if type_ == "assistant" and message.get("id") not in (streamed, whole):
                    # Where streaming fails, Claude Code asks again without it. No event then marks the end.
                    complete, whole, stop_reason = True, message.get("id"), message.get("stop_reason")
                    usage.append(dict(message.get("usage") or {}))
                self._add(messages, calls, message, answered)
                if type_ == "assistant":
                    self.said = event.get("uuid")
                elif self.said is None and isinstance(message["content"], list):
                    unseen -= {block.get("tool_use_id") for block in message["content"]}
                    if answered and not unseen:
                        self.answered = event.get("uuid")
            elif subtype == "init":
                missing = set(self._names) - set(event.get("tools") or [])
                if missing:
                    raise ClaudeError(f"Claude Code did not load Freehand's tools: {', '.join(sorted(missing))}.")
            elif type_ == "result":
                if event.get("is_error") or subtype != "success":
                    raise ClaudeError(self._problem(event), int(event.get("api_error_status") or 0), usage)
                calls = []
                break
        self.calls = calls
        return {"messages": messages, "calls": calls, "stop_reason": stop_reason, "usage": usage}

    @staticmethod
    def _problem(result: dict[str, Any]) -> str:
        return without_addresses(result.get("result") or "; ".join(result.get("errors") or [])
                                 or str(result.get("subtype")))

    def _quiet(self) -> bool:
        """Whether Claude Code has said all it had to: it reports a whole message at once, before it calls a tool."""
        time.sleep(0.1)
        return self._events.empty()

    def _add(self, messages: list[dict[str, Any]], calls: list[str], message: dict[str, Any],
             answered: set[str]) -> None:
        content = message["content"]
        blocks = []
        for block in [{"type": "text", "text": content}] if isinstance(content, str) else content:
            if block["type"] == "tool_result":
                if block["tool_use_id"] in self._results:       # never asked for, so refused, e.g. by a hook
                    raise ClaudeError("Claude Code refused a tool call that Freehand has already run. Settings of "
                                      "your organization for Claude Code probably forbid it.")
                if block["tool_use_id"] in answered:
                    continue
                if block["tool_use_id"] in calls:
                    calls.remove(block["tool_use_id"])          # refused before Freehand has run it
            elif block["type"] == "tool_use" and block["name"] in self._names:
                calls.append(block["id"])
                block = {**block, "name": block["name"][len(TOOL_PREFIX):]}
            blocks.append(block)
        if messages and messages[-1]["role"] == message["role"]:
            messages[-1]["content"] += blocks           # it comes block by block
        elif blocks:
            messages.append({"role": message["role"], "content": blocks})

    # ---- the MCP server ------------------------------------------------------------------------------------------ #
    def _serve_tools(self) -> None:
        self._listener.settimeout(0.1)                  # closing it elsewhere would not wake accept()
        while self._connection is None:
            with contextlib.suppress(socket.timeout):
                self._connection, _ = self._listener.accept()
        self._listener.close()                          # nothing else may connect
        with self._connection, self._connection.makefile("rb") as messages:
            try:
                self._connection.sendall(f"{self._process.pid}\n".encode())
                for line in messages:
                    self._handle(json.loads(line))
            finally:                    # before the connection closes: the relay then removes the folder with the log
                self._end("Claude Code lost its connection to Freehand's tools")

    def _respond(self, request: Any, **body: Any) -> None:
        with self._send_lock:
            self._connection.sendall(json.dumps({"jsonrpc": "2.0", "id": request, **body}).encode() + b"\n")

    def _handle(self, message: dict[str, Any]) -> None:
        method, request, params = message.get("method"), message.get("id"), message.get("params") or {}
        if method == "notifications/cancelled" and params.get("requestId") in self._held.values():
            self._end("Claude Code gave up waiting for a tool")
        elif request is None:
            return
        elif method == "initialize":
            self._respond(request, result={"protocolVersion": params.get("protocolVersion"),
                                           "capabilities": {"tools": {}},
                                           "serverInfo": {"name": SERVER, "version": "1"}})
        elif method == "tools/list":
            self._respond(request, result={"tools": [
                {"name": tool["name"], "description": tool["description"], "inputSchema": tool["parameters"],
                 "_meta": {"anthropic/maxResultSizeChars": RESULT_CHARS}} for tool in self._tools]})
            self._events.put(("listed", None))
        elif method == "tools/call":
            call = (params.get("_meta") or {}).get("claudecode/toolUseId")
            if not call:
                self._end("This version of Claude Code does not say which tool call it means")
                return
            with self._lock:
                result = self._results.pop(call, None)
                if result is None:
                    self._held[call] = request
            if result is None:
                self._events.put(("held", call))
            else:
                self._respond(request, result=result)
        elif method == "ping":
            self._respond(request, result={})
        else:
            self._respond(request, error={"code": -32601, "message": f"Unknown method: {method}"})
