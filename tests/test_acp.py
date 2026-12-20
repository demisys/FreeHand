"""ACP is tested through its real stdio entry point, with offline providers and MCP servers."""
from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time

import pytest

from fakes import FakeResponses, call, say
from freehand import export, session
from freehand.runtime.agent import Agent

pytestmark = pytest.mark.skipif(os.name == "nt", reason="ACP is not available on Windows yet")


class Peer:
    def __init__(self):
        env = {k: v for k, v in os.environ.items()
               if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
        env["ACP_TEST_KEY"] = "offline-test"
        self.proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.inbox = queue.Queue()
        self.seen = []
        self.n = 0
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                self.inbox.put({"invalid_stdout": line.decode(errors="replace")})
        self.inbox.put({"eof": True})

    def send(self, method, params=None, *, notification=False):
        self.n += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notification:
            msg["id"] = self.n
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()
        return self.n

    def until(self, predicate, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.inbox.get(timeout=max(.01, deadline - time.monotonic()))
            self.seen.append(msg)
            assert not msg.get("invalid_stdout"), msg
            assert not msg.get("eof"), self.proc.stderr.read().decode()
            if predicate(msg):
                return msg
        raise AssertionError("ACP response did not arrive")

    def response(self, rid):
        return self.until(lambda m: m.get("id") == rid)

    def request(self, method, params=None):
        msg = self.response(self.send(method, params))
        assert "error" not in msg, msg
        return msg["result"]

    def initialize(self):
        return self.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

    def new(self, cwd, servers=None):
        return self.request("session/new", {"cwd": str(cwd), "mcpServers": servers or []})["sessionId"]

    def prompt(self, sid, text):
        return self.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}]})

    def send_steer(self, sid, text):
        params = {"sessionId": sid, "prompt": [{"type": "text", "text": text}]}
        return self.send("_session/steering", params)

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise AssertionError("ACP did not stop on EOF")
        err = self.proc.stderr.read().decode()
        assert "Traceback" not in err, err
        assert self.proc.returncode == 0, err


@pytest.fixture
def peers():
    made = []

    def make():
        peer = Peer()
        made.append(peer)
        return peer

    yield make
    for peer in made:
        peer.close()


@pytest.fixture
def manual_skill(isolated_home):
    skill = isolated_home / "skills" / "verify-fix" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: verify-fix\ndescription: Verify a fix\ndisable-model-invocation: true\n---\nSteps")
    return skill


def configure(srv, **overrides):
    session.write_settings({"api_base": srv.url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                            "model": "offline", "session_titles": "off", **overrides})


def updates(peer, kind):
    return [m["params"]["update"] for m in peer.seen if m.get("method") == "session/update"
            and m["params"]["update"]["sessionUpdate"] == kind]


def test_initialize_validation_and_stdout(peers, tmp_path):
    peer = peers()
    early = peer.response(peer.send("session/new", {"cwd": str(tmp_path), "mcpServers": []}))
    assert early["error"]["code"] == -32600
    hello = peer.initialize()
    assert hello["protocolVersion"] == 1
    assert hello["agentCapabilities"]["loadSession"]
    assert hello["agentCapabilities"]["mcpCapabilities"] == {"http": True, "sse": False}
    assert peer.response(peer.send("not/a/method"))["error"]["code"] == -32601
    for params in ({"cwd": ".", "mcpServers": []}, {"cwd": str(tmp_path), "mcpServers": [{}]}):
        assert peer.response(peer.send("session/new", params))["error"]["code"] == -32602
    sid = peer.new(tmp_path)
    assert (session.sessions_dir() / sid / "config.json").is_file()
    prompt = (session.sessions_dir() / sid / "prompt.md").read_text()
    assert "<details>" not in prompt and "orca orchestration" not in prompt
    assert not json.loads((session.sessions_dir() / sid / "config.json").read_text())["project_instructions"]


def test_new_session_refuses_invalid_defaults_edited_after_initialization(peers, tmp_path):
    endpoint = "http://127.0.0.1:1"
    session.save_setting("api_base", endpoint)
    session.set_trust(tmp_path, True)
    valid = session.read_settings()
    peer = peers()
    peer.initialize()
    session.write_settings({**valid, "tool_descriptions": "false"})
    reply = peer.response(peer.send("session/new", {"cwd": str(tmp_path), "mcpServers": []}))
    assert reply.get("error", {}).get("code") == -32602
    assert not list(session.sessions_dir().glob("*"))
    session.write_settings({**valid, "tool_descriptions": False})
    sid = peer.new(tmp_path)
    cfg = json.loads((session.sessions_dir() / sid / "config.json").read_text())
    assert cfg["api_base"] == endpoint and cfg["project_instructions"] is True
    assert cfg["tool_descriptions"] is False


def test_only_new_orca_sessions_get_details_and_orchestration_notes(peers, tmp_path):
    editor = peers()
    editor.request("initialize", {"protocolVersion": 1, "clientInfo": {"name": "editor", "version": "1"}})
    old = editor.new(tmp_path)
    editor.close()
    saved = session.sessions_dir() / old / "prompt.md"
    base = session.PROMPT.read_text()
    assert saved.read_text() == base + session.INTERACTIVE_NOTE

    orca = peers()
    orca.request("initialize", {"protocolVersion": 1, "clientInfo": {"name": "orca", "version": "1"}})
    orca.request("session/load", {"sessionId": old, "cwd": str(tmp_path), "mcpServers": []})
    assert saved.read_text() == base + session.INTERACTIVE_NOTE
    new = orca.new(tmp_path)
    prompt = (session.sessions_dir() / new / "prompt.md").read_text()
    assert "<details>" in prompt and "<summary>" in prompt and "collapsed by default" in prompt
    assert "orca orchestration worker-start" in prompt and "--inline" in prompt
    assert "orca skills get orchestration" in prompt
    assert prompt == base + session.DETAILS_NOTE + session.ORCA_NOTE + session.INTERACTIVE_NOTE


def test_effort_applies_to_next_prompt_and_only_this_session(peers, tmp_path):
    srv = FakeResponses([[say("First")], [say("Second")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        params = {"cwd": str(tmp_path), "mcpServers": []}
        opened = peer.request("session/new", params)
        sid = opened["sessionId"]
        option, = opened["configOptions"]
        assert option["category"] == "thought_level"
        assert option["currentValue"] == "high"
        assert {item["value"] for item in option["options"]} >= {"high", "low"}
        assert peer.response(peer.prompt(sid, "first"))["result"]["stopReason"] == "end_turn"
        change = {"sessionId": sid, "configId": "effort", "value": "low"}
        changed = peer.request("session/set_config_option", change)
        assert changed["configOptions"][0]["currentValue"] == "low"
        bad = peer.send("session/set_config_option", {**change, "value": "invalid"})
        assert peer.response(bad)["error"]["code"] == -32602
        assert peer.response(peer.prompt(sid, "second"))["result"]["stopReason"] == "end_turn"
        assert [req["reasoning"]["effort"] for req in srv.requests] == ["high", "low"]
        assert peer.request("session/load", {**params, "sessionId": sid}) == changed
        assert peer.request("session/new", params)["configOptions"] == opened["configOptions"]
    finally:
        srv.close()


def test_prompt_bash_stream_and_reload(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="printf acp-demo > result.txt; printf running")],
                         [say("Done ✓")], [say("Resumed")]])
    configure(srv, model="gpt-6.3-astra", context_window=272000)
    try:
        peer = peers()
        peer.request("initialize", {"protocolVersion": 1, "clientInfo": {"name": "orca", "version": "1"}})
        sid = peer.new(tmp_path)
        started = time.time_ns() // 1_000_000
        rid = peer.prompt(sid, "write a file")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        assert len(updates(peer, "usage_update")) == 1
        assert peer.response(rid)["result"] == {"stopReason": "end_turn"}
        first, second = updates(peer, "usage_update")
        for turn, update, used in ((1, first, 1000), (2, second, 1001)):
            usage = update["_meta"]["freehand/usage"]
            assert started <= usage["requestedAt"] <= usage["capturedAt"] <= time.time_ns() // 1_000_000
            assert update == {"sessionUpdate": "usage_update", "used": used, "size": 272000,
                              "_meta": {"freehand/usage": {"kind": "model_call", "turn": turn,
                                        "model": "gpt-6.3-astra", "cachedTokens": 900,
                                        "requestedAt": usage["requestedAt"], "capturedAt": usage["capturedAt"]}}}
            started = usage["capturedAt"]
        assert (tmp_path / "result.txt").read_text() == "acp-demo"
        assert "Done ✓" in "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk"))
        starts = updates(peer, "tool_call")
        ends = updates(peer, "tool_call_update")
        assert starts[0]["kind"] == "execute"
        assert ends[-1]["toolCallId"] == starts[0]["toolCallId"] and ends[-1]["status"] == "completed"
        peer.close()
        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert updates(resumed, "user_message_chunk") and updates(resumed, "tool_call")
        assert not updates(resumed, "usage_update")
        assert len(srv.requests) == 2
        assert resumed.response(resumed.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        assert len(srv.requests) == 3
    finally:
        srv.close()


def test_steered_responses_report_usage_before_the_continuation(peers, tmp_path):
    from fake_ws import FakeResponsesWS
    srv = FakeResponsesWS([{"output": [say("First")], "hold": True, "continue": [say("Second")]}])
    configure(srv, context_window=272000)
    try:
        peer = peers()
        peer.initialize()
        sid = session.create(tmp_path, interactive=True, overrides={"mid_turn_steering": True}).name
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        rid = peer.prompt(sid, "hello")
        assert srv.holding.wait(10)
        peer.send_steer(sid, "continue")
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        events = [m["params"]["update"] for m in peer.seen if m.get("method") == "session/update"]
        first, second = updates(peer, "usage_update")
        assert (first["used"], second["used"]) == (100, 120)
        assert events.index(first) < events.index(updates(peer, "agent_message_chunk")[-1]) < events.index(second)
        for update in (first, second):
            details = update["_meta"]["freehand/usage"]
            assert details["turn"] == 1 and "cachedTokens" not in details and "cacheWriteTokens" not in details
    finally:
        srv.close()


def prompt_usage(peers, tmp_path, srv, provider, window=272000):
    try:
        configure(srv, provider=provider, context_window=window)
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "hello"))["result"]["stopReason"] == "end_turn"
        return updates(peer, "usage_update")
    finally:
        srv.close()


def test_usage_tracks_the_successful_request_and_omits_unreported_cache_counts(peers, tmp_path):
    from fake_providers import FakeChat
    times = []

    def reject(_):
        time.sleep(.01)  # Keep the two attempts in distinct milliseconds even on loopback.
        times.append(time.time_ns() // 1_000_000)
        return "error", 400, {"error": {"message": "Unknown parameter: stream_options"}}

    def accept(_):
        times.append(time.time_ns() // 1_000_000)
        return {"content": "Done"}

    srv = FakeChat([reject, accept], usage={"prompt_tokens": 123, "prompt_tokens_details": {"cached_tokens": 0}})
    update, = prompt_usage(peers, tmp_path, srv, "openai-chat")
    usage = update["_meta"]["freehand/usage"]
    assert times[0] <= usage["requestedAt"] <= times[1] <= usage["capturedAt"]
    assert update["used"] == 123 and usage["cachedTokens"] == 0 and "cacheWriteTokens" not in usage


@pytest.mark.parametrize("reported, expected", [
    ({"prompt_tokens": "1234", "prompt_tokens_details": {"cached_tokens": "800", "cache_write_tokens": "0"}},
     (1234, 800, 0)),
    ({"prompt_tokens": 0}, (0, None, None)),
    ({"prompt_tokens": 1234, "prompt_tokens_details": {"cached_tokens": "", "cache_write_tokens": False}},
     (1234, None, None)),
])
def test_chat_usage_distinguishes_numeric_strings_zero_and_missing_counts(peers, tmp_path, reported, expected):
    from fake_providers import FakeChat
    srv = FakeChat([{"content": "Done"}], usage=reported)
    update, = prompt_usage(peers, tmp_path, srv, "openai-chat")
    usage = update["_meta"]["freehand/usage"]
    assert (update["used"], usage.get("cachedTokens"), usage.get("cacheWriteTokens")) == expected
    assert None not in usage.values()


@pytest.mark.parametrize("uncached", [{}, {"input_tokens": 0}])
def test_anthropic_partial_usage_counts_cache_but_requires_a_known_total_for_acp(peers, tmp_path, uncached):
    from fake_providers import FakeAnthropic, text
    srv = FakeAnthropic([[text("Done")]], usage={**uncached, "cache_read_input_tokens": 500,
                                                 "cache_creation_input_tokens": 200})
    configure(srv, provider="anthropic", context_window=272000)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "hello"))["result"]["stopReason"] == "end_turn"
        assert [u["used"] for u in updates(peer, "usage_update")] == ([700] if uncached else [])
        record, = (e for e in export.journal(session.sessions_dir() / sid) if e["kind"] == "model_call")
        assert (record["input_tokens"], record["cached_tokens"], record["cache_write_tokens"]) == (700, 500, 200)
    finally:
        srv.close()


def test_usage_includes_cache_reads_and_writes_once(peers, tmp_path):
    from fake_providers import FakeAnthropic, text
    srv = FakeAnthropic([[text("Done")]], usage={"input_tokens": 1000, "cache_read_input_tokens": 196000,
                                                "cache_creation_input_tokens": 16000})
    update, = prompt_usage(peers, tmp_path, srv, "anthropic")
    usage = update["_meta"]["freehand/usage"]
    assert update["used"] == 213000 and usage["cachedTokens"] == 196000 and usage["cacheWriteTokens"] == 16000


@pytest.mark.parametrize("window, usage", [
    (None, {"prompt_tokens": 123}), (272000, {}), (272000, {"prompt_tokens": ""}), (272000, {"prompt_tokens": False}),
])
def test_usage_requires_both_window_and_input_count(peers, tmp_path, window, usage):
    from fake_providers import FakeChat
    srv = FakeChat([{"content": "Done"}], usage=usage)
    assert not prompt_usage(peers, tmp_path, srv, "openai-chat", window)


def test_reasoning_summary_paragraphs_live_and_replayed(peers, tmp_path, monkeypatch):
    import fakes
    original = fakes.stream_events

    def streaming(resp):
        for event in original(resp):
            yield event
            if event["type"] == "response.output_item.added" and event["item"]["type"] == "reasoning":
                for title in ("First", "Second"):
                    yield {"type": "response.reasoning_summary_part.added"}
                    yield {"type": "response.reasoning_summary_text.delta", "delta": "**" + title}
                    yield {"type": "response.reasoning_summary_text.delta", "delta": " step**"}
                    yield {"type": "response.reasoning_summary_part.done"}

    monkeypatch.setattr(fakes, "stream_events", streaming)
    srv = FakeResponses([[say("Done")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "go"))["result"]["stopReason"] == "end_turn"
        expected = "**First step**\n\n**Second step**"
        assert "".join(u["content"]["text"] for u in updates(peer, "agent_thought_chunk")) == expected
        peer.seen.clear()
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert "".join(u["content"]["text"] for u in updates(peer, "agent_thought_chunk")) == expected
    finally:
        srv.close()


@pytest.mark.parametrize("reason", ["refusal", "end_turn"])
def test_prompt_returns_unread_steers_to_the_client_once(peers, tmp_path, reason):
    entered, release = threading.Event(), threading.Event()

    def finish(_):
        entered.set()
        assert release.wait(10)
        if reason == "refusal":
            return [{**say(""), "content": [{"type": "refusal", "refusal": "Declined."}]}]
        return [say("Done")]

    srv = FakeResponses([finish, [say("Noted")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "work")
        assert entered.wait(5)
        review = peer.send_steer(sid, "Review complete")
        follow_up = peer.send_steer(sid, "Check this too")
        # A synchronous request proves both steers reached the running prompt before it ended.
        assert peer.response(peer.prompt(sid, "still busy"))["error"]["code"] == 1001
        release.set()
        assert peer.response(rid)["result"] == {"stopReason": reason}
        assert [(m["id"], m["result"]) for m in peer.seen if m.get("id") in (review, follow_up)] == [
            (review, {"outcome": "promptRequired"}), (follow_up, {"outcome": "promptRequired"})]
        assert peer.response(peer.prompt(sid, "Review complete"))["result"] == {"stopReason": "end_turn"}
        sent = json.dumps(srv.requests[1]["input"])
        assert sent.count("Review complete") == 1 and "Check this too" not in sent
    finally:
        release.set()
        srv.close()


def test_steering_joins_the_next_model_call_without_restarting_the_prompt(peers, tmp_path, manual_skill):
    command = "while [ ! -f release ]; do sleep 0.05; done; printf finished"
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Noted")]])
    configure(srv)
    try:
        peer = peers()
        hello = peer.request("initialize", {"protocolVersion": 1, "clientInfo": {"name": "orca", "version": "1"}})
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "run a command")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")

        assert hello["_meta"]["steering"] == {"supported": True, "acknowledgesDelivery": True}
        review = peer.send_steer(sid, "Review complete")
        blocks = [{"type": "resource_link", "name": "diff", "uri": "file:///change.diff"},
                  {"type": "text", "text": "/verify-fix Check this too"}]
        follow_up = peer.send("_session/steering", {"sessionId": sid, "prompt": blocks})
        assert peer.response(peer.prompt(sid, "still busy"))["error"]["code"] == -32603
        assert not any(m.get("id") in (review, follow_up) for m in peer.seen)
        (tmp_path / "release").touch()
        assert peer.response(rid)["result"] == {"stopReason": "end_turn"}
        assert [m["result"] for m in peer.seen if m.get("id") in (review, follow_up)] == [
            {"outcome": "injected"}, {"outcome": "injected"}]
        assert peer.response(peer.send_steer(sid, "too late"))["result"]["outcome"] == "promptRequired"
        assert len(srv.requests) == 2
        *items, status = srv.requests[1]["input"]
        assert status["role"] == "developer" and status["content"][0]["text"].startswith("[harness] turn 1 |")
        assert any(i["type"] == "function_call_output" and "finished" in i["output"] for i in items[:-2])
        expanded = f"Use the `verify-fix` skill: read {manual_skill} first and follow it.\n\nCheck this too"
        assert [(i["role"], i["content"][0]["text"]) for i in items[-2:]] == [
            ("user", "Review complete"), ("user", "diff: file:///change.diff\n\n" + expanded)]
    finally:
        (tmp_path / "release").touch()
        srv.close()


def test_cancel_running_command_and_continue(peers, tmp_path):
    command = "echo $$ > command.pid; printf started; sleep 20; touch should-not-exist"
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Again")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.until(lambda m: any(c.get("content", {}).get("text") == "started"
                                 for c in m.get("params", {}).get("update", {}).get("content", [])
                                 if isinstance(c, dict)))
        pid = int((tmp_path / "command.pid").read_text())
        os.kill(pid, 0)
        change = peer.send("session/set_config_option", {"sessionId": sid, "configId": "effort", "value": "low"})
        assert peer.response(change)["result"]["configOptions"][0]["currentValue"] == "low"
        busy = peer.response(peer.prompt(sid, "must not steer"))
        assert busy["error"]["code"] == 1001
        steer = peer.send_steer(sid, "cancel this steer too")
        load = peer.send("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert peer.response(load)["error"]["code"] == 1001
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(steer)["result"] == {"outcome": "promptRequired"}
        assert peer.response(rid)["result"] == {"stopReason": "cancelled"}
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert not (tmp_path / "should-not-exist").exists()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        assert "cancel this steer too" not in json.dumps(srv.requests[1]["input"])
        assert [req["reasoning"]["effort"] for req in srv.requests] == ["high", "low"]
        fresh = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        assert fresh["configOptions"][0]["currentValue"] == "high"
    finally:
        srv.close()


def test_session_mcp_stdio_is_real_private_and_literal(peers, tmp_path, monkeypatch):
    import shlex
    from test_mcp import STDIO_SERVER
    script = tmp_path / "mcp.py"
    script.write_text(STDIO_SERVER)
    # The host's literal ${...} must not be expanded using the agent's environment.
    monkeypatch.setenv("LOCAL_VALUE", "must-not-expand")
    command = session.own_command() + ' mcp call host echo ' + shlex.quote('{"text": "from ACP"}')
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Called host")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [{"name": "host", "command": sys.executable, "args": [str(script)],
                                   "env": [{"name": "FAKE_TOKEN", "value": "${LOCAL_VALUE}"}]}])
        assert peer.response(peer.prompt(sid, "use host"))["result"]["stopReason"] == "end_turn"
        output = next(i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output")
        assert "from ACP | roots: -32601 | token: ${LOCAL_VALUE}" in output
        initial = srv.requests[0]["input"][0]["content"][0]["text"]
        assert "\n- host\n" in initial and "FAKE_TOKEN" not in initial
        assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash"]
        directory = session.sessions_dir() / sid
        assert "FAKE_TOKEN" not in (directory / "config.json").read_text()
        assert "FAKE_TOKEN" not in (directory / ".state/acp-mcp.json").read_text()
        assert "mcp_servers" not in session.load_settings()
        peer.close()
        env = {**os.environ, "FREEHAND_SESSION": str(directory)}
        result = subprocess.run([sys.executable, "-m", "freehand", "mcp", "tools", "host"],
                                env=env, capture_output=True, timeout=5)
        assert result.returncode == 1 and b"reconnect" in result.stderr
    finally:
        srv.close()


def test_image_and_embedded_context_survive_reload(peers, tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    srv = FakeResponses([[say("Saw context")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        blocks = [{"type": "image", "mimeType": "image/png", "data": png},
                  {"type": "resource", "resource": {"uri": "file:///demo.py", "text": "print('demo')"}},
                  {"type": "resource_link", "uri": "file:///reference.md", "name": "reference"}]
        peer.request("session/prompt", {"sessionId": sid, "prompt": blocks})
        parts = srv.requests[0]["input"][0]["content"]
        assert any(p["type"] == "input_image" for p in parts)
        assert "print('demo')" in parts[0]["text"] and "file:///reference.md" in parts[0]["text"]
        peer.close()
        peer = peers()
        peer.initialize()
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert any(u["content"].get("data") == png for u in updates(peer, "user_message_chunk"))
    finally:
        srv.close()


def test_load_replays_original_images_with_each_message(peers, tmp_path):
    d = session.create(tmp_path, interactive=True)
    agent = Agent(d)
    images = [b"\x89PNG\r\n\x1a\n" + bytes([i]) * 32 for i in range(4)]
    for data in images:
        export.store_image(d, data)
    (d / "images" / "0001.png").unlink()
    agent.journal("user", text="First", images=2, ts=1)
    agent.journal("user", text="Discarded", images=1, ts=1)
    agent.journal("rewind", users=1)
    agent.journal("user", text="Replacement", images=1, ts=1)

    peer = peers()
    peer.initialize()
    peer.request("session/load", {"sessionId": d.name, "cwd": str(tmp_path), "mcpServers": []})
    chunks = [u["content"] for u in updates(peer, "user_message_chunk")]
    assert [c["text"] if c["type"] == "text" else base64.b64decode(c["data"]) for c in chunks] == [
        "First", images[1], "Replacement", images[3]]


def test_load_refreshes_only_session_mcp_names(peers, tmp_path):
    srv = FakeResponses([[say("First")], [say("Second")], [say("Third")]])
    configure(srv)
    before = session.settings_path().read_bytes()
    spec = {"name": "old", "command": sys.executable, "args": ["-c", "pass"], "env": []}
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [spec])
        peer.response(peer.prompt(sid, "one"))
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path),
                                      "mcpServers": [{**spec, "name": "new"}]})
        peer.response(peer.prompt(sid, "two"))
        latest = [i for i in srv.requests[1]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "\n- new\n" in latest and "\n- old\n" not in latest and latest.endswith("two")
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        peer.response(peer.prompt(sid, "three"))
        latest = [i for i in srv.requests[2]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "No MCP servers." in latest and latest.endswith("three")
        assert session.settings_path().read_bytes() == before
    finally:
        srv.close()


def test_load_replays_a_history_longer_than_the_output_queue(peers, tmp_path):
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    peer.close()
    turns = 150                      # 300 replayed messages, more than the 128 the output queue holds at once
    with open(session.sessions_dir() / sid / "log" / "journal.jsonl", "a", encoding="utf-8") as f:
        for n in range(turns):
            f.write(json.dumps({"kind": "user", "text": f"question {n}"}) + "\n")
            f.write(json.dumps({"kind": "assistant", "text": f"answer {n}"}) + "\n")
    resumed = peers()
    resumed.initialize()
    resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
    asked = [u["content"]["text"] for u in updates(resumed, "user_message_chunk")]
    answered = [u["content"]["text"] for u in updates(resumed, "agent_message_chunk")]
    assert asked == [f"question {n}" for n in range(turns)]
    assert answered == [f"answer {n}" for n in range(turns)]


def test_prompt_rejects_bad_content_and_load_rejects_traversal(peers, tmp_path):
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    for blocks in ([], [{"type": "audio", "data": "AA==", "mimeType": "audio/wav"}],
                   [{"type": "image", "data": "not base64", "mimeType": "image/png"}],
                   [{"type": "text", "text": 1}], [{"type": "resource", "resource": {}}]):
        reply = peer.response(peer.send("session/prompt", {"sessionId": sid, "prompt": blocks}))
        assert reply["error"]["code"] == -32602
    for bad in ("../elsewhere", "..", "/tmp"):
        reply = peer.response(peer.send("session/load", {"sessionId": bad, "cwd": str(tmp_path), "mcpServers": []}))
        assert reply["error"]["code"] == -32602
    missing = peer.send("session/load", {"sessionId": "not-found", "cwd": str(tmp_path), "mcpServers": []})
    for rid in (missing, peer.prompt("not-found", "hello")):
        error = peer.response(rid)["error"]
        assert error["code"] == -32002 and error["data"] == {"sessionId": "not-found"}
    reply = peer.response(peer.send("session/load", {"sessionId": sid, "cwd": "/tmp", "mcpServers": []}))
    assert reply["error"]["code"] == -32602
    assert peer.response(peer.prompt(sid, "no credentials"))["error"]["code"] == -32000


def test_cancel_model_wait_and_stream_then_continue(peers, tmp_path, monkeypatch):
    import fakes
    original = fakes.stream_events
    entered, release = threading.Event(), threading.Event()
    count = 0

    def streaming(resp):
        nonlocal count
        count += 1
        for event in original(resp):
            yield event
            if count == 1 and event["type"] == "response.output_text.delta":
                entered.set()
                release.wait(5)

    monkeypatch.setattr(fakes, "stream_events", streaming)
    srv = FakeResponses([[say("partial")], [say("complete")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "stream")
        assert entered.wait(3)
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("content", {}).get("text") == "partial")
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "again"))["result"]["stopReason"] == "end_turn"
    finally:
        release.set()
        srv.close()


def test_eof_during_a_command_stops_it(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 20; touch should-not-exist")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.close()
        assert not (tmp_path / "should-not-exist").exists()
    finally:
        srv.close()


def test_two_prompts_run_concurrently_with_distinct_cwds_and_mcp(peers, tmp_path):
    from test_acp_mcp import http_server
    barrier = threading.Barrier(2)
    command = session.own_command() + ' mcp call host echo "{}"; pwd > cwd.txt'

    def first(_):
        barrier.wait(4)
        return [call("bash", 1, command=command)]

    left, right = FakeResponses([first, [say("left finished")]]), FakeResponses([first, [say("right finished")]])
    a, b = tmp_path / "left", tmp_path / "right"
    a.mkdir()
    b.mkdir()
    try:
        peer = peers()
        peer.initialize()
        with http_server("left-only") as (spec1, _, _, _), http_server("right-only") as (spec2, _, _, _):
            configure(left)
            sid1 = peer.new(a, [spec1])
            configure(right)
            sid2 = peer.new(b, [spec2])
            r1, r2 = peer.prompt(sid1, "left"), peer.prompt(sid2, "right")
            pending = {r1, r2}
            while pending:
                msg = peer.until(lambda m: m.get("id") in pending)
                assert msg["result"]["stopReason"] == "end_turn"
                pending.remove(msg["id"])
            for provider, word, folder in ((left, "left-only", a), (right, "right-only", b)):
                output = next(i["output"] for i in provider.requests[1]["input"]
                              if i.get("type") == "function_call_output")
                assert word in output
                assert (folder / "cwd.txt").read_text().strip() == str(folder)
            assert {m["params"]["sessionId"] for m in peer.seen if m.get("method") == "session/update"} == {sid1, sid2}
    finally:
        left.close()
        right.close()


def test_bad_json_notifications_and_large_frame(peers):
    peer = peers()
    peer.proc.stdin.write(b'{bad json}\n[]\n')
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32700)["id"] is None
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.initialize()
    peer.send("unknown/notification", notification=True)
    peer.send("session/cancel", {"sessionId": "not-found"}, notification=True)
    before = len(peer.seen)
    assert peer.response(peer.send("unknown/request"))["error"]["code"] == -32601
    assert len(peer.seen) == before + 1
    peer.proc.stdin.write(b" " * (16 * 1024 * 1024 + 1))
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.close()


@pytest.mark.parametrize("compact", [False, True])
def test_cancel_while_waiting_for_model_response(peers, tmp_path, compact):
    entered, release = threading.Event(), threading.Event()

    def wait(_):
        entered.set()
        release.wait(5)
        return [say("late")]

    initial = [[say("keep this answer")]] if compact else []
    srv = FakeResponses([*initial, wait, [say("continued")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        if compact:
            peer.response(peer.prompt(sid, "original"))
        rid = peer.prompt(sid, "/compact" if compact else "wait for model")
        assert entered.wait(3)
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        if compact:
            assert "keep this answer" in str(srv.requests[-1]["input"])
    finally:
        release.set()
        srv.close()


def test_a_client_that_does_not_read_stdout_cannot_hold_the_agent_open():
    env = {k: v for k, v in os.environ.items()
           if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
    proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        payload = b'{"jsonrpc":"2.0","id":1,"method":"unknown"}\n' * 2000
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        assert proc.wait(8) == 0
        assert b"Traceback" not in proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def test_busy_session_is_retryable_not_missing_or_signed_out(peers, tmp_path):
    import fcntl
    srv = FakeResponses([[say("done")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        directory = session.sessions_dir() / sid
        load = {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []}
        option = {"sessionId": sid, "configId": "effort", "value": "low"}
        with (directory / ".state" / "session.lock").open("a+") as elsewhere:
            fcntl.flock(elsewhere, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert peer.response(peer.send("session/load", load))["error"]["code"] == 1001
            assert peer.response(peer.send("session/set_config_option", option))["error"]["code"] == 1001
            assert peer.response(peer.prompt(sid, "not sent"))["error"]["code"] == 1001
            assert not srv.requests
        orca = peers()
        orca.request("initialize", {"protocolVersion": 1, "clientInfo": {"name": "orca", "version": "1"}})
        # Orca retries this exact combination rather than replacing the saved session.
        error = orca.response(orca.send("session/load", load))["error"]
        assert error["code"] == -32603 and "when the session is idle" in error["message"]
        peer.close()
        with (directory / ".state" / "session.lock").open("a+") as elsewhere:
            fcntl.flock(elsewhere, fcntl.LOCK_EX | fcntl.LOCK_NB)
            error = orca.response(orca.send("session/load", load))["error"]
            assert error["code"] == -32603 and "when the session is idle" in error["message"]
        assert orca.request("session/load", load)["configOptions"][0]["currentValue"] == "high"
        assert orca.response(orca.prompt(sid, "retry"))["result"]["stopReason"] == "end_turn"
    finally:
        srv.close()


@pytest.fixture
def local_prompt(tmp_path):
    from freehand import acp
    srv = FakeResponses([[say("sent on retry")]])
    configure(srv)
    out = []
    server = acp.Server(out.append)

    def ask(rid, method, params):
        server.receive(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode())
        deadline = time.monotonic() + 10
        while not any(m.get("id") == rid for m in out):
            assert time.monotonic() < deadline, "ACP response did not arrive"
            time.sleep(.01)
        return next(m for m in out if m.get("id") == rid)

    try:
        ask(1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = ask(2, "session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]["sessionId"]

        def prompt(rid):
            return ask(rid, "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "send once"}]})

        yield prompt, server.sessions[sid].ctl, srv
    finally:
        server.close()
        srv.close()


def test_a_prompt_another_process_took_first_is_reported_as_not_sent(local_prompt):
    import fcntl
    from freehand import control
    prompt, ctl, srv = local_prompt
    work = ctl.work

    def taken_first(*args):
        # another Freehand process takes the session after send() found it free and before the turn locks it
        ctl.work = work
        with open(ctl.dir / ".state" / "session.lock", "a+") as elsewhere:
            fcntl.flock(elsewhere, fcntl.LOCK_EX | fcntl.LOCK_NB)
            work(*args)

    ctl.work = taken_first
    error = prompt(3)["error"]
    assert error["code"] == 1001 and "not sent" in error["message"]
    assert not srv.requests
    assert [e for e in control.history(ctl.dir) if e["type"] == "user"] == []
    ctl.worker.join(5)
    assert prompt(4)["result"] == {"stopReason": "end_turn"}
    assert [e["text"] for e in control.history(ctl.dir) if e["type"] == "user"] == ["send once"]


def test_credentials_lost_after_prompt_preflight(local_prompt, monkeypatch):
    prompt, _, srv = local_prompt
    with monkeypatch.context() as patch:
        # ACP sees a usable account, but by the time the controller checks, the user has signed out.
        checks = iter([None])
        patch.setattr(session, "credentials_problem", lambda cfg: next(checks, "private provider detail"))
        error = prompt(3)["error"]
        assert error["code"] == -32000 and "freehand login" in error["message"]
        assert "private provider detail" not in error["message"]
        assert prompt(4)["error"] == error
        assert not srv.requests
    assert prompt(5)["result"] == {"stopReason": "end_turn"}


def test_a_sender_waiting_for_room_is_released_when_the_client_stops_reading(monkeypatch):
    from freehand import acp
    read_end, write_end = os.pipe()                    # a client that never reads: the pipe fills, then nothing moves
    monkeypatch.setattr(sys, "stdout", os.fdopen(write_end, "w"))
    monkeypatch.setattr(acp.Stdio, "STALL_S", .3)
    wire = acp.Stdio()
    # far more than the pipe and the queue hold; in a thread, so that a sender left waiting fails the test, not hangs it
    sender = threading.Thread(target=lambda: [wire.send({"n": n, "text": "x" * 1000}) for n in range(1000)],
                              daemon=True)
    try:
        sender.start()
        sender.join(3)
        assert not sender.is_alive() and wire.stopped.is_set()
    finally:
        wire.done.set()
        wire.thread.join(2)
        os.close(read_end)
        sys.stdout.close()


def test_invalid_prompt_reports_a_safe_error_without_websocket_fallback(peers, tmp_path, monkeypatch):
    import fake_ws

    def rejected(resp):
        error = {"type": "invalid_request_error", "code": "invalid_prompt", "message": "private-provider-detail"}
        yield {"type": "error", "error": error}

    srv = fake_ws.FakeResponsesWS([[]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        settings = {"mid_turn_steering": True, "stream_max_retries": 0}
        sid = session.create(tmp_path, interactive=True, overrides=settings).name
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        monkeypatch.setattr(fake_ws, "stream_events", rejected)
        reply = peer.response(peer.prompt(sid, "hello"))
        assert len(srv.creates) == 1 and not srv.http
        assert not updates(peer, "agent_message_chunk")
        assert reply["error"]["code"] == -32603 and "invalid_prompt" in reply["error"]["message"]
        assert "private-provider-detail" not in json.dumps(peer.seen)
    finally:
        srv.close()


@pytest.mark.parametrize("event", ["retry", "transport_fallback"])
def test_retry_notice_separates_repeated_partial_text_without_echoing_errors(tmp_path, event):
    from types import SimpleNamespace
    from freehand.acp import Conversation
    messages = []
    ctl = SimpleNamespace(dir=tmp_path, listeners=[])
    conv = Conversation(ctl, None, messages.append)
    conv.active = True
    conv.event({"type": "text", "delta": "partial"})
    conv.event({"type": event, "error": "private-provider-credential", "message": "private-provider-credential"})
    conv.event({"type": "text", "delta": "replacement"})
    text = "".join(m["params"]["update"]["content"]["text"] for m in messages)
    assert "retry" in text.lower() and "private-provider-credential" not in text
    assert text.startswith("partial") and text.endswith("replacement")


def test_disabled_python_is_a_failed_non_command_live_and_on_load(peers, tmp_path):
    srv = FakeResponses([[call("python", 1, code="42")], [say("done")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "try Python"))["result"]["stopReason"] == "end_turn"
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        calls = updates(peer, "tool_call")
        results = updates(peer, "tool_call_update")
        assert len(calls) == len(results) == 2
        for start, end in zip(calls, results):
            assert start["kind"] == "other" and start["rawInput"] == {"code": "42"}
            assert end["toolCallId"] == start["toolCallId"] and end["status"] == "failed"
            assert end["content"][0]["content"]["text"] == "unknown tool python"
    finally:
        srv.close()


def test_python_cells_use_execute_events_and_keep_state_across_prompts(peers, tmp_path):
    srv = FakeResponses([[call("python", 1, code="x = 21")], [say("first")],
                         [call("python", 2, code="2 * x")], [say("second")]])
    configure(srv)
    session.save_setting("python_repl", "stateful")
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        for text in ("first", "second"):
            assert peer.response(peer.prompt(sid, text))["result"]["stopReason"] == "end_turn"
        calls = updates(peer, "tool_call")
        assert [c["kind"] for c in calls] == ["execute", "execute"]
        assert calls[1]["rawInput"]["code"] == "2 * x"
        assert updates(peer, "tool_call_update")[-1]["content"][0]["content"]["text"] == "42"
    finally:
        srv.close()


def test_skill_commands_are_advertised_on_new_and_load(peers, tmp_path, isolated_home, manual_skill, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FREEHAND_HOME", isolated_home.name)  # Relative to the agent process, not the project.
    peer = peers()
    peer.initialize()
    sid = peer.new(project)
    peer.request("session/load", {"sessionId": sid, "cwd": str(project), "mcpServers": []})
    opened, loaded = updates(peer, "available_commands_update")
    assert opened == loaded
    commands = {c["name"]: c for c in opened["availableCommands"]}
    assert commands["verify-fix"] == {
        "name": "verify-fix", "description": "Verify a fix", "input": {"hint": "Optional arguments"},
        "_meta": {"freehand/command": {"kind": "skill", "scope": "personal", "path": str(manual_skill)}},
    }
    for name in ("compact", "init", "review"):
        assert commands[name]["_meta"] == {"freehand/command": {"kind": "builtin"}}
    assert "Steps" not in json.dumps(opened)


@pytest.mark.skipif(sys.platform != "linux", reason="Requires support for non-UTF-8 file names")
def test_undecodable_skill_path_does_not_break_the_menu(peers, tmp_path, isolated_home):
    skill = isolated_home / "skills" / os.fsdecode(b"copy-\xff") / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: check\ndescription: Check the project\n---\nSteps")
    peer = peers()
    peer.initialize()
    peer.new(tmp_path)
    menu, = updates(peer, "available_commands_update")
    check, = [c for c in menu["availableCommands"] if c["name"] == "check"]
    assert check["_meta"] == {"freehand/command": {"kind": "skill", "scope": "personal"}}


@pytest.mark.parametrize("trusted", [False, True])
def test_skill_metadata_and_expansion_use_the_winning_installation(peers, tmp_path, isolated_home, trusted):
    personal = isolated_home / "skills" / "mine" / "SKILL.md"
    personal.parent.mkdir(parents=True)
    personal.write_text("---\nname: review\ndescription: review the uncommitted changes\n---\nPrivate steps")
    project = tmp_path / ".agents" / "skills" / "linked copy" / "SKILL.md"
    project.parent.parent.mkdir(parents=True)
    project.parent.symlink_to(personal.parent, target_is_directory=True)
    winner, hidden = (project, personal) if trusted else (personal, project)
    srv = FakeResponses([[say("Checked")]])
    configure(srv)
    try:
        session.set_trust(tmp_path, trusted)
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        session.set_trust(tmp_path, not trusted)
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        opened, loaded = updates(peer, "available_commands_update")
        assert opened == loaded
        review, = [c for c in opened["availableCommands"] if c["name"] == "review"]
        assert review["description"] == "review the uncommitted changes"
        assert review["_meta"] == {"freehand/command": {
            "kind": "skill", "scope": "project" if trusted else "personal", "path": str(winner),
        }}
        assert str(hidden) not in json.dumps(opened) and "Private steps" not in json.dumps(opened)
        assert peer.response(peer.prompt(sid, "/review staged"))["result"]["stopReason"] == "end_turn"
        sent = srv.requests[0]["input"][0]["content"][0]["text"]
        assert sent.endswith(f"Use the `review` skill: read {winner} first and follow it.\n\nstaged")
    finally:
        srv.close()


def test_markdown_overrides_replace_skill_metadata_on_load(peers, tmp_path, isolated_home):
    for name in ("review", "help"):
        skill = isolated_home / "skills" / name / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("---\ndescription: review the uncommitted changes\n---\nPrivate steps")
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    commands = isolated_home / "commands"
    commands.mkdir()
    (commands / "review.md").write_text("---\ndescription: review the uncommitted changes\n---\nPrivate template")
    (commands / "help.md").write_text("")
    peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
    opened, loaded = updates(peer, "available_commands_update")
    for name, description in (("review", "review the uncommitted changes"), ("help", "")):
        before, = [c for c in opened["availableCommands"] if c["name"] == name]
        after, = [c for c in loaded["availableCommands"] if c["name"] == name]
        assert before["_meta"]["freehand/command"]["kind"] == "skill"
        assert after == {"name": name, "description": description, "input": {"hint": "Optional arguments"},
                         "_meta": {"freehand/command": {"kind": "file"}}}
    assert str(isolated_home) not in json.dumps(loaded) and "Private" not in json.dumps(loaded)


def test_explicit_skill_prompt_keeps_arguments_and_attachments(peers, tmp_path, manual_skill):
    srv = FakeResponses([[say("Checked")], [say("Noted")], [say("Literal")], [say("Literal")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        blocks = [{"type": "text", "text": "/verify-fix"}, {"type": "text", "text": "check this"},
                  {"type": "resource_link", "name": "change", "uri": "file:///change.py"}]
        peer.request("session/prompt", {"sessionId": sid, "prompt": blocks})
        first = srv.requests[0]["input"][0]["content"][0]["text"]
        assert "verify-fix" not in first.split("</context>")[0]
        assert first.endswith(f"Use the `verify-fix` skill: read {manual_skill} first and follow it.\n\n"
                              "check this\n\nchange: file:///change.py")
        assert peer.response(peer.prompt(sid, " /verify-fix is literal"))["result"]["stopReason"] == "end_turn"
        assert srv.requests[1]["input"][-1]["content"][0]["text"] == "/verify-fix is literal"
        link = {"type": "resource_link", "name": "/verify-fix this", "uri": "file:///x"}
        peer.request("session/prompt", {"sessionId": sid, "prompt": [link]})
        assert srv.requests[2]["input"][-1]["content"][0]["text"] == "/verify-fix this: file:///x"
        literal = [{"type": "text", "text": "Example:"}, {"type": "text", "text": "/verify-fix"}]
        peer.request("session/prompt", {"sessionId": sid, "prompt": literal})
        assert srv.requests[3]["input"][-1]["content"][0]["text"] == "Example:\n\n/verify-fix"
    finally:
        srv.close()


@pytest.mark.parametrize("attachment, prefix", [
    ({"type": "resource_link", "name": "change", "uri": "file:///x"}, "change: file:///x"),
    ({"type": "resource", "resource": {"uri": "file:///x", "text": "/echo now"}}, "file:///x:\n/echo now"),
    ({"type": "resource", "resource": {"uri": "file:///x", "blob": "YWJj"}}, "file:///x:\nabc"),
])
def test_command_expands_in_place_after_an_attachment(peers, tmp_path, isolated_home, attachment, prefix):
    commands = isolated_home / "commands"
    commands.mkdir(parents=True)
    (commands / "echo.md").write_text("Echo $ARGUMENTS, again $ARGUMENTS.")
    srv = FakeResponses([[say("Done")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        blocks = [attachment, {"type": "text", "text": "/echo now"},
                  {"type": "resource_link", "name": "ref", "uri": "file:///y"}, {"type": "text", "text": "later"}]
        peer.request("session/prompt", {"sessionId": sid, "prompt": blocks})
        sent = srv.requests[0]["input"][0]["content"][0]["text"]
        assert sent.endswith(f"{prefix}\n\nEcho now, again now.\n\nref: file:///y\n\nlater")
    finally:
        srv.close()


@pytest.mark.parametrize("relative", ["commands/pipe.md", "skills/pipe/SKILL.md"])
def test_command_discovery_skips_named_pipes(peers, tmp_path, isolated_home, manual_skill, relative):
    pipe = isolated_home / relative
    pipe.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(pipe)
    peer = peers()
    peer.initialize()
    rid = peer.send("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    try:
        response = peer.until(lambda m: m.get("id") == rid, timeout=5)
    except queue.Empty:
        peer.proc.terminate()  # Interrupt the blocked open so the peer can shut down.
        pytest.fail(f"session/new waited for a writer on {relative}")
    assert response["result"]["sessionId"]
    menu, = updates(peer, "available_commands_update")
    names = {c["name"] for c in menu["availableCommands"]}
    assert "pipe" not in names and "verify-fix" in names


@pytest.mark.parametrize("load", [False, True])
def test_invalid_config_never_grants_project_commands(tmp_path, manual_skill, load):
    from freehand import acp
    commands = tmp_path / ".freehand" / "commands"
    commands.mkdir(parents=True)
    (commands / "local.md").write_text("Project instructions")
    session.set_trust(tmp_path, False)
    session.save_setting("progress_updates", "false")  # Not a boolean: the runtime falls back to defaults.
    params = {"cwd": str(tmp_path), "mcpServers": []}
    if load:
        params["sessionId"] = session.create(tmp_path, interactive=True).name
    wire = []
    server = acp.Server(wire.append)
    try:
        server.open(params, load=load)
        conv, = server.sessions.values()
        saved = json.loads((conv.ctl.dir / "config.json").read_text())
        assert saved["project_instructions"] is False
        menu = wire[-1]["params"]["update"]["availableCommands"]
        names = {c["name"] for c in menu}
        assert {"verify-fix", "compact", "review"} <= names
        assert "local" not in names
        assert conv.expand(["/local"], 0) == "/local"
        assert str(manual_skill) in conv.expand(["/verify-fix"], 0)
    finally:
        server.close()


@pytest.mark.parametrize("trusted", [False, True])
def test_loaded_commands_use_the_sessions_original_trust(peers, tmp_path, trusted):
    skill = tmp_path / ".agents" / "skills" / "deploy" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: deploy\ndescription: Deploy the project\n---\nSteps")
    commands = tmp_path / ".freehand" / "commands"
    commands.mkdir(parents=True)
    (commands / "focus.md").write_text("/compact keep $ARGUMENTS")
    srv = FakeResponses([[say("First")], [say("Second")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        session.set_trust(tmp_path, trusted)
        sid = peer.new(tmp_path)
        session.set_trust(tmp_path, not trusted)
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        for update in updates(peer, "available_commands_update"):
            names = {c["name"] for c in update["availableCommands"]}
            assert ("deploy" in names) is trusted
            assert ("focus" in names) is trusted
        assert peer.response(peer.prompt(sid, "/deploy staging"))["result"]["stopReason"] == "end_turn"
        first = srv.requests[0]["input"][0]["content"][0]["text"]
        assert first.endswith(f"{skill} first and follow it.\n\nstaging" if trusted else "/deploy staging")
        assert peer.response(peer.prompt(sid, "/focus tests"))["result"]["stopReason"] == "end_turn"
        expected = "/compact keep tests" if trusted else "/focus tests"
        assert srv.requests[1]["input"][-1]["content"][0]["text"] == expected
    finally:
        srv.close()


def assert_edit_usage(update, sid, kind):
    edit, = (e for e in export.journal(session.sessions_dir() / sid) if e["kind"] == kind)
    after = edit["estimated_tokens_after" if kind == "compaction" else "tokens_after_est"]
    captured = update["_meta"]["freehand/usage"]["capturedAt"]
    assert round(edit["ts"] * 1000) - 1 <= captured <= time.time_ns() // 1_000_000
    assert update == {"sessionUpdate": "usage_update", "used": after, "size": 272000,
                      "_meta": {"freehand/usage": {"kind": kind, "turn": edit["turn"], "model": "offline",
                                "capturedAt": captured, "tokensBefore": edit["tokens_before"]}}}


@pytest.mark.parametrize("kind", ["compaction", "transcript_edit"])
def test_usage_reports_context_reductions_before_the_next_model_response(peers, tmp_path, kind):
    srv = FakeResponses([[say("earlier answer")], [say("checkpoint")], [say("continued")]])
    configure(srv, context_window=272000, compaction={"enabled": kind == "compaction", "threshold_tokens": 1000,
                                                     "keep_recent_tokens": 1})
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "original " + "x" * 8000))["result"]["stopReason"] == "end_turn"
        if kind == "transcript_edit":
            transcript = session.sessions_dir() / sid / "transcript.json"
            transcript.write_text(transcript.read_text().replace("x" * 8000, "shorter"))
        peer.seen.clear()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        edit, response = updates(peer, "usage_update")
        assert_edit_usage(edit, sid, kind)
        assert response["_meta"]["freehand/usage"]["kind"] == "model_call"
        assert response["used"] == 1000 + len(srv.requests) - 1
    finally:
        srv.close()


def test_manual_compaction_is_a_command_not_a_conversation_turn(peers, tmp_path, isolated_home):
    commands = isolated_home / "commands"
    commands.mkdir(parents=True)
    (commands / "compact.md").write_text("Shadow the built-in")
    plan = json.dumps({"keep": [], "summary": "Ready to resume the review."})
    srv = FakeResponses([[say("original reply")], [say(plan)], [say("continued")]])
    configure(srv, context_window=272000)
    try:
        peer = peers()
        assert peer.initialize()["_meta"]["compaction"]["supported"]
        sid = peer.new(tmp_path)
        menu = updates(peer, "available_commands_update")[-1]["availableCommands"]
        assert menu[0]["name"] == "compact" and sum(c["name"] == "compact" for c in menu) == 1
        assert menu[0]["input"]["hint"] == "Optional instructions about what to keep"
        assert menu[0]["_meta"] == {"freehand/command": {"kind": "builtin"}}
        assert peer.response(peer.prompt(sid, "review " + "x" * 8000))["result"]["stopReason"] == "end_turn"
        peer.seen.clear()
        result = peer.response(peer.prompt(sid, "/compact keep the review decisions"))
        assert result["result"]["stopReason"] == "end_turn"
        receipt = "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk"))
        assert receipt.startswith("Context compacted:") and "Ready to resume" not in receipt
        update, = updates(peer, "usage_update")
        assert_edit_usage(update, sid, "compaction")
        assert "keep the review decisions" in str(srv.requests[1]["input"][-1])
        peer.seen.clear()
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert len(updates(peer, "user_message_chunk")) == 1
        assert updates(peer, "agent_message_chunk")[0]["content"]["text"] == "original reply"
        assert not updates(peer, "usage_update")
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        resumed = str(srv.requests[2]["input"])
        assert "Ready to resume" in resumed and "original reply" not in resumed and "/compact" not in resumed
    finally:
        srv.close()


def test_manual_compaction_rejects_attachments_and_never_runs_tools(peers, tmp_path):
    srv = FakeResponses([[say("done")], [call("bash", 1, command="touch should-not-exist")]])
    configure(srv, context_window=272000)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        peer.response(peer.prompt(sid, "original"))
        peer.seen.clear()
        blocks = [{"type": "text", "text": "/compact"}, {"type": "resource_link", "name": "file", "uri": "file:/x"}]
        reply = peer.response(peer.send("session/prompt", {"sessionId": sid, "prompt": blocks}))
        assert reply["error"]["code"] == -32602
        reply = peer.response(peer.prompt(sid, "/compact"))
        assert "contained tool calls" in reply["error"]["message"]
        assert not updates(peer, "usage_update")
        assert len(srv.requests) == 2 and not (tmp_path / "should-not-exist").exists()
    finally:
        srv.close()


def test_leading_space_escapes_a_literal_compaction_prompt(peers, tmp_path):
    srv = FakeResponses([[say("Understood.")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, " /compact is what I meant"))["result"]["stopReason"] == "end_turn"
        assert srv.requests[0]["input"][0]["content"][0]["text"].endswith("/compact is what I meant")
    finally:
        srv.close()


@pytest.fixture
def compact_conversation(tmp_path, monkeypatch):
    from freehand import acp, acp_mcp, control
    monkeypatch.setattr(session, "credentials_problem", lambda cfg: None)
    d = session.create(tmp_path, interactive=True)
    ctl = control.Controller(d, tmp_path)
    wire = []
    conv = acp.Conversation(ctl, acp_mcp.Broker(d, {}), wire.append)
    ctl.agent.add_user_context("before compaction " + "x" * 8000)
    try:
        yield conv, wire
    finally:
        conv.close()


@pytest.mark.parametrize("provider", [True, False])
def test_manual_compaction_redacts_errors_on_the_wire(compact_conversation, provider):
    from freehand.runtime.agent import ModelError
    conv, wire = compact_conversation

    def fail():
        if provider:
            raise ModelError(400, "private-provider-detail")
        raise RuntimeError("private-unexpected-detail")

    conv.ctl.agent.call_model = fail
    conv.prompt(1, [{"type": "text", "text": "/compact"}], lambda rid, reply: wire.append(reply))
    conv.finished.join(5)
    assert wire[-1]["error"]["code"] == -32603
    assert "private-" not in json.dumps(wire)


@pytest.mark.parametrize("committed", [False, True])
def test_manual_compaction_cancel_matches_the_saved_transcript(compact_conversation, monkeypatch, committed):
    from freehand.runtime import agent
    from fakes import transcript
    conv, wire = compact_conversation
    a = conv.ctl.agent
    original = transcript(a.h)
    a.call_model = lambda: {"status": "completed", "output": [say('{"keep":[],"summary":"checkpoint"}')]}
    paused, resume = threading.Event(), threading.Event()
    write = agent.write_json

    def pause():
        paused.set()
        resume.wait(5)

    def archive(path, data):
        raw = write(path, data)
        if path.name.startswith("compaction-"):
            pause()
        return raw

    if committed:
        conv.ctl.listeners.append(lambda e: pause() if e["type"] == "compaction" else None)
    else:
        monkeypatch.setattr(agent, "write_json", archive)
    conv.prompt(1, [{"type": "text", "text": "/compact"}], lambda rid, reply: wire.append(reply))
    try:
        assert paused.wait(5)
        conv.cancel()
    finally:
        resume.set()
    conv.finished.join(5)
    assert (transcript(a.h) != original) == committed
    assert ("Context compacted:" in json.dumps(wire)) == committed
    assert wire[-1]["result"]["stopReason"] == ("end_turn" if committed else "cancelled")
