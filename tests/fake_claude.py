"""A stand-in for the `claude` program, run as a script: it behaves as Claude Code 2.1.354 was seen to behave.

It reads its part from $FAKE_CLAUDE/script.json: {"replies": [{"content": [...], "stop": ..., "whole": true (as after a
failed stream), "cut": true (the connection drops at the end), or "error": [status, text]}], and optionally "version",
"account", "refuses" (to start), "forbids" (tool_use IDs, as an organization's hook does), "relay" (false: its MCP
server fails to start), "noise", "exit_after" (replies), "loses" (this many of its last messages are not saved yet when
it is killed; SIGTERM lets it save them), "stubborn" (it ignores SIGTERM), "models"; a reply can also have "usage"
(more of it) and "limits" (a plan limit report, sent before it).
What it would send to the API goes to requests.jsonl there, one line per request; its arguments and environment to
start.json. Its sessions are in sessions/, a file of messages for each. A
request without a scripted reply is answered with "(unscripted)", so a test can see that it was made.
"""
import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

HOME = Path(os.environ["FAKE_CLAUDE"])
SCRIPT = json.loads((HOME / "script.json").read_text())
PREFIX = "mcp__freehand__"


SESSION = sys.argv[sys.argv.index("--session-id") + 1] if "--session-id" in sys.argv else str(uuid.uuid4())
MODELS = [
    {"value": "default", "resolvedModel": "claude-opus-5-6", "displayName": "Default (recommended)"},
    {"value": "opus", "resolvedModel": "claude-opus-5-6", "displayName": "Opus 5.6"},
    {"value": "sonnet", "resolvedModel": "claude-sonnet-5-6", "displayName": "Sonnet 5.6"},
    {"value": "claude-haiku-4-5-20251001", "resolvedModel": "claude-haiku-4-5-20251001", "displayName": "Haiku 4.5"}]


def emit(**event):
    mark = str(uuid.uuid4())
    print(json.dumps({**event, "uuid": mark, "session_id": SESSION}), flush=True)
    return mark


class Conversation:
    """The messages of the session, saved with the uuid under which each was reported."""

    def __init__(self, arguments):
        self.saved, self.folder = [], HOME / "sessions"
        self.folder.mkdir(exist_ok=True)
        if "--resume" in arguments:
            session, mark = (arguments[arguments.index(flag) + 1] for flag in ("--resume", "--resume-session-at"))
            assert "--fork-session" in arguments
            try:
                saved = json.loads((self.folder / session).read_text())
            except FileNotFoundError:
                self.refuse(f"No conversation found with session ID: {session}")
            if mark not in [entry["uuid"] for entry in saved["messages"]]:
                self.refuse(f"No message found with message.uuid of: {mark}")
            self.saved = saved["messages"][:[entry["uuid"] for entry in saved["messages"]].index(mark) + 1]
            self.system = saved["system"]               # a copy keeps the prompt it had
            self.make_up_calls(session, saved["messages"])
        else:
            self.system = Path(arguments[arguments.index("--system-prompt-file") + 1]).read_text()

    @staticmethod
    def refuse(problem):
        emit(type="result", subtype="error_during_execution", is_error=True, errors=[problem])
        sys.exit(problem)

    def make_up_calls(self, session, saved):
        """Claude Code notes a call at once and saves its message later. It adds those it finds without a message."""
        known = [block.get("id") for entry in saved for block in entry["content"]]
        begun = self.folder.parent / f"{session}.calls"
        for call in map(json.loads, begun.read_text().splitlines() if begun.exists() else []):
            if call["id"] not in known:
                lost = {"type": "tool_result", "tool_use_id": call["id"], "content": "[Tool call interrupted]"}
                self.saved += [{"uuid": str(uuid.uuid4()), "role": role, "content": [block]}
                               for role, block in (("assistant", call), ("user", lost))]

    def add(self, mark, role, content):
        self.saved.append({"uuid": mark, "role": role, "content": content})
        self.save(SCRIPT.get("loses", 0))

    def save(self, unsaved=0):
        if "--no-session-persistence" in sys.argv:
            return
        kept = self.saved[:len(self.saved) - unsaved]
        whole = self.folder / f"{SESSION}.tmp"           # it can be killed at any moment
        whole.write_text(json.dumps({"system": self.system, "messages": kept}))
        whole.replace(self.folder / SESSION)

    @property
    def messages(self):
        """As the API gets them: neighbours of one role are one message."""
        joined = []
        for entry in self.saved:
            if joined and joined[-1]["role"] == entry["role"]:
                joined[-1]["content"] = joined[-1]["content"] + entry["content"]
            else:
                joined.append({"role": entry["role"], "content": entry["content"]})
        return joined


class Server:
    """The connection to the MCP server from --mcp-config."""

    def __init__(self, arguments):
        config = json.loads(arguments[arguments.index("--mcp-config") + 1])["mcpServers"]["freehand"]
        command = [config["command"], *config["args"]] if SCRIPT.get("relay", True) else ["false"]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        (HOME / "relay.pid").write_text(str(self.process.pid))
        self.count = 0
        started = self.request("initialize", protocolVersion="2025-11-25", capabilities={}, clientInfo={})
        self.tools = self.request("tools/list")["tools"] if started else []

    def write(self, message):
        try:
            self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            pass

    def ask(self, method, **params):
        self.count += 1
        self.write({"id": self.count, "method": method, "params": params})
        return self.count

    def wait(self, request):
        line = self.process.stdout.readline()
        if not line:
            return None
        message = json.loads(line)
        assert message["id"] == request
        return message["result"]

    def request(self, method, **params):
        return self.wait(self.ask(method, **params))


def blocks(result):
    """An MCP result as Messages API content."""
    return [{"type": "image", "source": {"type": "base64", "media_type": part["mimeType"], "data": part["data"]}}
            if part["type"] == "image" else {"type": "text", "text": part["text"]} for part in result["content"]]


def run_calls(server, talk, content, begun):
    """Run the calls of a message one after the other, as Claude Code does. `begun`: the first one, already sent."""
    results = []
    for call in (block for block in content if block["type"] == "tool_use"):
        if not call["name"].startswith(PREFIX):
            result = {"content": f"<tool_use_error>Error: No such tool available: {call['name']}</tool_use_error>",
                      "is_error": True}
        elif call["id"] in SCRIPT.get("forbids", []):
            result = {"content": "<tool_use_error>PreToolUse hook error: not here</tool_use_error>", "is_error": True}
        else:
            answer = server.wait(begun if begun is not None else begin(server, call))
            begun = None
            result = ({"content": "Connection closed", "is_error": True} if answer is None
                      else {"content": blocks(answer), "is_error": answer["isError"]})
        results.append({"type": "tool_result", "tool_use_id": call["id"], **result})
        talk.add(emit(type="user", message={"role": "user", "content": results[-1:]}), "user", results[-1:])
    return results


def begin(server, call):
    with (HOME / f"{SESSION}.calls").open("a") as log:
        log.write(json.dumps(call) + "\n")
    return server.ask("tools/call", name=call["name"][len(PREFIX):], arguments=call["input"],
                      _meta={"claudecode/toolUseId": call["id"]})


def turn(server, talk, model):
    tools = [{**tool, "name": PREFIX + tool["name"]} for tool in server.tools]
    while True:
        with (HOME / "requests.jsonl").open("a") as log:
            log.write(json.dumps({"system": talk.system, "tools": tools, "model": model,
                                  "messages": talk.messages}) + "\n")
        made = len((HOME / "requests.jsonl").read_text().splitlines())
        replies = SCRIPT["replies"]
        reply = replies[made - 1] if made <= len(replies) else {"content": [{"type": "text", "text": "(unscripted)"}]}
        if "limits" in reply:
            emit(type="rate_limit_event", rate_limit_info=reply["limits"])
        if "error" in reply:
            status, text = reply["error"]
            emit(type="system", subtype="api_retry", attempt=1, max_retries=1, error_status=status)
            emit(type="assistant", message={"role": "assistant", "model": "<synthetic>",
                                            "content": [{"type": "text", "text": f"API Error: {text}"}]})
            emit(type="result", subtype="success", is_error=True, api_error_status=status, result=f"API Error: {text}")
            return
        content = reply["content"]
        ours = [block for block in content if block["type"] == "tool_use" and block["name"].startswith(PREFIX)]
        stop = reply.get("stop") or ("tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn")
        streamed = not reply.get("whole")
        usage = {"input_tokens": 100, "cache_read_input_tokens": 850, "output_tokens": 1 if streamed else 40,
                 **reply.get("usage", {})}
        report = {"id": f"msg_{made}", "role": "assistant", "model": model, "usage": usage,
                  "stop_reason": None if streamed else stop}
        if streamed:
            emit(type="stream_event", event={"type": "message_start", "message": report})
        begun = None
        for index, block in enumerate(content):
            if block["type"] == "text" and streamed:
                emit(type="stream_event", event={"type": "content_block_start", "index": index,
                                                 "content_block": {"type": "text", "text": ""}})
                emit(type="stream_event", event={"type": "content_block_delta", "index": index,
                                                 "delta": {"type": "text_delta", "text": block["text"]}})
                emit(type="stream_event", event={"type": "content_block_stop", "index": index})
            if streamed and ours and block is ours[0] and content[0] is not block and block is content[-1]:
                begun = begin(server, block)            # the real one, too, can call before it reports the message
            talk.add(emit(type="assistant", message={**report, "content": [block]}), "assistant", [block])
        if streamed and not reply.get("cut"):
            emit(type="stream_event", event={"type": "message_delta", "delta": {"stop_reason": stop},
                                             "usage": {"output_tokens": 40, "input_tokens": None}})
        if streamed:                                    # also when the API did not send it
            emit(type="stream_event", event={"type": "message_stop"})
        if SCRIPT.get("exit_after") == made:
            sys.exit("claude: something broke for someone@example.com")
        if run_calls(server, talk, content, begun):
            pass
        elif stop in ("max_tokens", "refusal") or reply.get("cut"):
            message = {"role": "user", "content": [{"type": "text", "text": "(Claude Code says why it goes on)"}]}
            talk.add(emit(type="user", message=message, isSynthetic=True), "user", message["content"])
        else:
            emit(type="result", subtype="success", is_error=False, result="done")
            return


def main():
    arguments = sys.argv[1:]
    (HOME / "start.json").write_text(json.dumps({"arguments": arguments, "environment": dict(os.environ),
                                                "pid": os.getpid(), "cwd": os.getcwd()}))
    if SCRIPT.get("noise"):
        print("a wrapper script says hello", flush=True)
        sys.stderr.write("warning\n" * 200_000)
    talk = Conversation(arguments)

    def stop(*_):
        talk.save()
        sys.exit(143)
    signal.signal(signal.SIGTERM, signal.SIG_IGN if SCRIPT.get("stubborn") else stop)
    server = Server(arguments)
    for line in sys.stdin:
        event = json.loads(line)
        if event["type"] == "control_request":
            info = {"claude_code_version": SCRIPT.get("version", "2.1.354"), "account": SCRIPT.get("account", {
                "email": "someone@example.com", "apiProvider": "firstParty", "subscriptionType": "Claude Max"}),
                    "models": SCRIPT.get("models", MODELS)}
            emit(type="control_response", response={"request_id": event["request_id"], **(
                {"subtype": "error", "error": SCRIPT["refuses"]} if "refuses" in SCRIPT
                else {"subtype": "success", "response": info})})
            continue
        content = event["message"]["content"]
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        talk.add(str(uuid.uuid4()), "user", blocks)
        emit(type="system", subtype="init", tools=[PREFIX + tool["name"] for tool in server.tools])
        turn(server, talk, arguments[arguments.index("--model") + 1])


if __name__ == "__main__":
    main()
