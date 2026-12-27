"""Running Claude Code without its loop: offline, and never with an account.

Most tests run twice: with a stand-in for `claude`, and, if FREEHAND_TEST_CLAUDE is the path of a real one, with that
against a local fake API, a fake key and an empty home folder. Run the latter whenever Claude Code has been updated.
"""
from __future__ import annotations

import base64
import functools
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import zlib

import pytest

from fake_providers import FakeAnthropic, text, tool_use
from freehand.runtime import claude
from freehand.runtime.agent import tool_specs
from repl_driver import wait_until

TOOLS = [*tool_specs("tester", "stateful", file_tools=True),
         {"type": "function", "name": "long", "description": "d" * 9000, "parameters": {"type": "object"}}]

def png(width, height):
    def chunk(kind, data):
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
    rows = b"".join(b"\0" + bytes((x * y) % 251 for x in range(width * 3)) for y in range(height))
    header = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0])
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
                            + chunk(b"IEND", b"")).decode()


def bash(n):
    return tool_use("mcp__freehand__bash", n, command=f"echo {n}")


def plain(blocks):
    """Without what Claude Code adds to the blocks it reports and sends."""
    return [{key: block[key] for key in ("type", "text", "id", "name", "input") if key in block} for block in blocks]


def results(request):
    """The tool results in the last message of an API request: (ID, text, images, failed)."""
    found = []
    for block in request["messages"][-1]["content"]:
        if block["type"] == "tool_result":
            parts = [text(block["content"])] if isinstance(block["content"], str) else block["content"]
            found.append((block["tool_use_id"], "".join(part.get("text", "") for part in parts),
                          [part["source"]["data"] for part in parts if part["type"] == "image"],
                          bool(block.get("is_error"))))
    return found


def tokens(reply):
    return [(use["input_tokens"], use["cache_read_input_tokens"], use["output_tokens"]) for use in reply["usage"]]


def result(call, content, **more):
    return {"type": "tool_result", "tool_use_id": call["id"], "content": content, **more}


class StandIn:
    use_api_settings = False

    def __init__(self, folder, monkeypatch):
        self.folder = folder
        monkeypatch.setenv("FAKE_CLAUDE", str(folder))

    def install(self, path):
        path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).with_name("fake_claude.py")}" "$@"\n')
        path.chmod(0o755)

    def script(self, *replies, **options):
        (self.folder / "script.json").write_text(json.dumps({"replies": replies, **options}))

    @property
    def requests(self):
        log = self.folder / "requests.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    @property
    def started(self):
        return json.loads((self.folder / "start.json").read_text())

    def close(self):
        pass


class Real:
    use_api_settings = True

    def __init__(self, folder, monkeypatch):
        self.api = FakeAnthropic([])
        self.usage = self.api.usage
        for key in list(os.environ):
            if key.startswith(("CLAUDE", "ANTHROPIC", "MCP")):
                monkeypatch.delenv(key)
        for key, value in {"CLAUDE_CONFIG_DIR": str(folder / "config"), "ANTHROPIC_API_KEY": "sk-ant-fake",
                           "ANTHROPIC_BASE_URL": self.api.url, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                           "CLAUDE_CODE_MAX_RETRIES": "1"}.items():
            monkeypatch.setenv(key, value)

    def install(self, path):
        path.symlink_to(os.environ["FREEHAND_TEST_CLAUDE"])

    def script(self, *replies):
        self.api.script[:] = []
        for reply in replies:
            if "error" in reply:
                self.api.script.append(("error", reply["error"][0], {"error": {"message": reply["error"][1]}}))
            elif reply.get("whole"):                    # it asks again without streaming when that is not found
                message = {"id": f"msg_whole_{len(self.api.script)}", "type": "message", "role": "assistant",
                           "model": "claude-opus-5-6", "content": reply["content"], "stop_reason": reply["stop"],
                           "stop_sequence": None, "usage": {**self.api.usage, "output_tokens": 40}}
                self.api.script += [("error", 404, {"error": {"message": "no streaming"}}), ("error", 200, message)]
            elif reply.get("cut"):
                self.api.script.append(("cut", reply["content"]))
            else:
                self.api.script.append(functools.partial(self._reply, reply))

    def _reply(self, reply, body):
        self.api.usage = {**self.usage, **reply.get("usage", {})}
        return reply["content"], reply.get("stop")

    @property
    def requests(self):
        return self.api.requests

    def close(self):
        self.api.close()


def installed(kind, tmp_path, monkeypatch):
    service = kind(tmp_path, monkeypatch)
    (tmp_path / "bin").mkdir()
    (tmp_path / "work").mkdir()
    service.install(tmp_path / "bin" / "claude")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    return service


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    return installed(StandIn, tmp_path, monkeypatch)


@pytest.fixture(params=[StandIn, Real], ids=["stand-in", "real"])
def service(request, tmp_path, monkeypatch):
    if request.param is Real and not os.environ.get("FREEHAND_TEST_CLAUDE"):
        pytest.skip("Set FREEHAND_TEST_CLAUDE to the path of an installed Claude Code")
    service = installed(request.param, tmp_path, monkeypatch)
    yield service
    service.close()


@pytest.fixture
def client(tmp_path):
    """Makes clients, and checks at the end that nothing of them is left."""
    made = []

    def make(service, tools=TOOLS):
        made.append(claude.ClaudeCode(str(tmp_path / "work"), "claude-opus-5-6", "high", "Exact Freehand prompt.",
                                      tools, use_api_settings=service.use_api_settings))
        return made[-1]
    yield make
    for one in made:
        one.close()
        assert_gone(one)


def assert_gone(one):
    if one._process:
        wait_until(lambda: not running(one._process.pid), what="the end of Claude Code and its relay")
    assert not (one._folder and one._folder.exists())


def running(group):
    try:
        os.killpg(group, 0)
        return True
    except (ProcessLookupError, PermissionError):       # macOS reports EPERM when only zombies are left
        return False


# ---- with both ----------------------------------------------------------------------------------------------------- #
def test_tool_calls_wait_for_freehand_and_get_their_own_results(service, client):
    first, second = bash(1), tool_use("mcp__freehand__python", 2, code="1", description="d")
    service.script({"content": [text("Working"), first, second]}, {"content": [text("Done")]},
                   {"content": [text("Again")]})
    one, events = client(service), []
    one.start()
    assert service.requests == []
    reply = one.send("Look into it", notify=events.append)
    assert [message["role"] for message in reply["messages"]] == ["assistant"]
    assert plain(reply["messages"][0]["content"]) == [text("Working"), {**first, "name": "bash"},
                                                      {**second, "name": "python"}]
    assert reply["calls"] == [first["id"], second["id"]] and reply["stop_reason"] == "tool_use"
    assert tokens(reply) == [(100, 850, 40)]
    assert "Working" in [event["event"]["delta"].get("text") for event in events if event["type"] == "stream_event"
                         and event["event"]["type"] == "content_block_delta"]
    time.sleep(0.5)
    assert len(service.requests) == 1
    # Claude Code asks for the second one only when it has the first.
    reply = one.answer([result(second, "two"), result(first, "one")])
    assert [plain(message["content"]) for message in reply["messages"]] == [[text("Done")]]
    assert reply["calls"] == [] and reply["stop_reason"] == "end_turn"
    assert results(service.requests[1]) == [(first["id"], "one", [], False), (second["id"], "two", [], False)]
    assert plain(one.send([text("And now?")])["messages"][0]["content"]) == [text("Again")]
    assert len(service.requests) == 3


def test_the_model_gets_freehands_prompt_and_tools(service, client):
    service.script({"content": [text("ok")]})
    one = client(service)
    one.start()
    one.send("hi")
    request, = service.requests
    assert "Exact Freehand prompt." in json.dumps(request["system"])
    # Claude Code adds a placeholder of its own.
    offered = {tool["name"]: tool for tool in request["tools"] if tool["name"].startswith("mcp__")}
    assert offered.keys() == {f"mcp__freehand__{tool['name']}" for tool in TOOLS}
    for tool in TOOLS:
        assert offered[f"mcp__freehand__{tool['name']}"]["description"] == tool["description"]


def test_results_arrive_whole(service, client):
    calls = [bash(n) for n in range(4)]
    service.script({"content": calls}, {"content": [text("ok")]})
    one = client(service)
    one.start()
    one.send("go")
    long = "line\n" * 60_000
    picture = png(640, 400)
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": picture}}
    one.answer([result(calls[0], long), result(calls[1], [text("seen"), image]),
                result(calls[2], "failed: é \ud800", is_error=True), result(calls[3], "")])
    whole, seen, failed, empty = results(service.requests[1])
    assert whole[1] == long
    assert seen[1].startswith("seen") and seen[2] == [picture]
    assert failed[1].startswith("failed: é") and failed[3]
    assert not empty[2] and not empty[3]


def test_replies_that_claude_code_continues_by_itself(service, client):
    call = bash(1)
    service.script({"content": [text("One, ")], "stop": "max_tokens"}, {"content": [text("two")]},
                   {"content": [tool_use("bash", 9, command="x")]}, {"content": [text("Right"), call]})
    one = client(service)
    one.start()
    reply = one.send("count")
    # The one in between is Claude Code's own, telling the model what happened.
    assert [message["role"] for message in reply["messages"]] == ["assistant", "user", "assistant"]
    assert [plain(message["content"]) for message in reply["messages"][::2]] == [[text("One, ")], [text("two")]]
    assert len(reply["usage"]) == 2 and reply["stop_reason"] == "end_turn"
    reply = one.send("with a tool that does not exist")
    assert [message["role"] for message in reply["messages"]] == ["assistant", "user", "assistant"]
    assert "No such tool" in json.dumps(reply["messages"][1])
    assert plain(reply["messages"][2]["content"]) == [text("Right"), {**call, "name": "bash"}]
    assert reply["stop_reason"] == "tool_use" and len(service.requests) == 4


@pytest.mark.parametrize("whole", [False, True])
def test_a_safety_stop_ends_the_process(service, client, whole):
    service.script({"content": [text("Bad")], "stop": "refusal", "whole": whole}, {"content": [bash(1)]})
    one = client(service)
    one.start()
    reply = one.send("go", timeout=20)
    assert [plain(message["content"]) for message in reply["messages"]] == [[text("Bad")]]
    assert reply["stop_reason"] == "refusal" and reply["calls"] == [] and len(reply["usage"]) == 1
    assert_gone(one)


def test_a_call_that_claude_code_refuses_is_not_left_to_freehand(service, client):
    ours, refused = bash(1), tool_use("bash", 2, command="rm -rf build")
    service.script({"content": [ours, refused]}, {"content": [text("ok")]})
    one = client(service)
    one.start()
    assert one.send("go")["calls"] == [ours["id"]]
    refusal, last = one.answer([result(ours, "ran")])["messages"]
    assert refusal["role"] == "user" and [block["tool_use_id"] for block in refusal["content"]] == [refused["id"]]
    assert plain(last["content"]) == [text("ok")]
    assert [(call, "No such tool" in told) for call, told, _, _ in results(service.requests[1])] == [
        (ours["id"], False), (refused["id"], True)]


def test_replies_without_streaming(service, client):
    calls = [bash(1), bash(2)]
    service.script({"content": [text("a"), *calls], "stop": "tool_use", "whole": True},
                   {"content": [text("b")], "stop": "end_turn", "whole": True})
    one = client(service)
    one.start()
    reply = one.send("go", timeout=20)
    assert reply["calls"] == [call["id"] for call in calls] and len(reply["messages"][0]["content"]) == 3
    assert reply["stop_reason"] == "tool_use" and tokens(reply) == [(100, 850, 40)]
    reply = one.answer([result(call, "ok") for call in calls])
    assert plain(reply["messages"][0]["content"]) == [text("b")]
    assert reply["stop_reason"] == "end_turn" and tokens(reply) == [(100, 850, 40)]


def test_an_output_limit_inside_a_call_still_waits_for_it(service, client):
    call = bash(1)
    service.script({"content": [text("Now"), call], "stop": "max_tokens"}, {"content": [text("ok")]})
    one = client(service)
    one.start()
    assert one.send("go")["stop_reason"] == "max_tokens"
    one.answer([result(call, "not run: cut off", is_error=True)])
    assert results(service.requests[1]) == [(call["id"], "not run: cut off", [], True)]


def test_a_dropped_connection_does_not_lose_the_reply(service, client):
    call = bash(1)
    service.script({"content": [text("Now"), call], "cut": True}, {"content": [text("One, ")], "cut": True},
                   {"content": [text("two")]})
    one = client(service)
    one.start()
    reply = one.send("go", timeout=20)
    assert plain(reply["messages"][0]["content"]) == [text("Now"), {**call, "name": "bash"}]
    assert reply["calls"] == [call["id"]] and len(service.requests) == 1
    reply = one.answer([result(call, "ran")], timeout=20)
    assert [message["role"] for message in reply["messages"]] == ["assistant", "user", "assistant"]
    assert [plain(message["content"]) for message in reply["messages"][::2]] == [[text("One, ")], [text("two")]]
    assert reply["stop_reason"] == "end_turn" and len(service.requests) == 3


def test_api_errors_keep_their_status(service, client):
    service.script({"error": [400, "prompt is too long: 2 tokens > 1 maximum"]})
    one = client(service)
    one.start()
    with pytest.raises(claude.ClaudeError, match="rompt is too long") as caught:
        one.send("go")
    assert caught.value.status == 400
    assert_gone(one)
    with pytest.raises(claude.ClaudeError, match="closed"):
        one.send("go")


@pytest.mark.parametrize("when", ["starting", "waiting", "holding"])
def test_stopping_leaves_nothing_behind(service, client, when):
    class Stop(Exception):
        pass

    def stop():
        raise Stop
    call = bash(1)
    service.script({"content": [text("a"), call]}, {"content": [text("b")]})
    one = client(service)
    if when == "starting":
        with pytest.raises(Stop):
            one.start(check=stop)
    else:
        one.start()
        if when == "holding":
            one.send("go")
            one.close()
        else:
            with pytest.raises(Stop):
                one.send("go", check=stop)
    assert_gone(one)
    assert len(service.requests) <= 1
    one.close()


@pytest.mark.parametrize("last", ["call", "text"])
def test_the_last_message_is_saved_when_it_is_stopped(service, tmp_path, last):
    """Otherwise a session that goes on from it is lost, and one that goes on from before it gets a made-up call."""
    def opened(**options):
        one = claude.ClaudeCode(str(tmp_path / "work"), "claude-opus-5-6", "high", "prompt", TOOLS,
                                use_api_settings=service.use_api_settings, keep_as=str(uuid.uuid4()), **options)
        one.start()
        return one
    service.script({"content": [bash(1)]}, {"content": [bash(2) if last == "call" else text("two")]},
                   {"content": [text("done")]}, **({"loses": 1} if isinstance(service, StandIn) else {}))
    one = opened()
    one.send("go")
    one.answer([result(bash(1), "ran")])
    one.close()                                         # at once
    assert_gone(one)
    again = opened(resume=(one.session, one.said if last == "text" else one.answered))
    assert again.send("on")["calls"] == []
    again.close()
    said = [block for message in service.requests[2]["messages"] for block in message["content"]
            if isinstance(block, dict)]
    assert [block["id"] for block in said if block["type"] == "tool_use"] == [bash(1)["id"]]
    assert ("two" in [block.get("text") for block in said]) == (last == "text")


def test_a_claude_code_that_does_not_stop_is_killed(stand_in, tmp_path, monkeypatch):
    monkeypatch.setattr(claude, "STOP_SECONDS", 0.2)
    stand_in.script({"content": [bash(1)]}, stubborn=True)
    one = claude.ClaudeCode(str(tmp_path / "work"), "claude-opus-5-6", None, "prompt", TOOLS,
                            keep_as=str(uuid.uuid4()))
    one.start()
    one.send("go")
    one.close()
    assert_gone(one)


def test_an_interrupted_stop_still_ends_everything(stand_in, tmp_path, monkeypatch):
    stand_in.script({"content": [bash(1)]}, stubborn=True)
    one = claude.ClaudeCode(str(tmp_path / "work"), "claude-opus-5-6", None, "prompt", TOOLS,
                            keep_as=str(uuid.uuid4()))
    one.start()

    def interrupted(timeout):
        raise KeyboardInterrupt
    monkeypatch.setattr(one._reader, "join", interrupted)
    with pytest.raises(KeyboardInterrupt):
        one.close()
    assert_gone(one)


def test_closing_from_another_thread_ends_the_wait(service, client):
    call = bash(1)
    service.script({"content": [text("a"), call]})
    one = client(service)
    one.start()
    one.send("go")
    blocked = threading.Timer(0.3, one.close)
    blocked.start()
    with pytest.raises(claude.ClaudeError):
        one._next_event(None, 20)
    blocked.join()
    assert_gone(one)


HOST = """
import json, sys, time
from freehand.runtime.claude import ClaudeCode
tools = [{"name": "bash", "description": "d", "parameters": {"type": "object"}}]
one = ClaudeCode(sys.argv[1], "claude-opus-5-6", None, "prompt", tools, use_api_settings=sys.argv[2] == "True")
one.start()
if sys.argv[3] != "idle":
    one.send("go")
print(json.dumps([one._process.pid, str(one._folder)]), flush=True)
if sys.argv[3] == "exit":
    sys.exit()
time.sleep(60)
"""


@pytest.mark.parametrize("end", ["held", "idle", "exit"])
def test_claude_code_ends_with_freehand(service, tmp_path, end):
    service.script({"content": [text("a"), bash(1)]}, {"content": [text("alone")]})
    host = subprocess.Popen([sys.executable, "-c", HOST, str(tmp_path / "work"), str(service.use_api_settings), end],
                            stdout=subprocess.PIPE)
    try:
        group, folder = json.loads(host.stdout.readline())
        if end != "exit":
            assert running(group)
            host.send_signal(signal.SIGKILL)
        host.wait(timeout=20)
        wait_until(lambda: not running(group), what="the end of Claude Code")
        assert len(service.requests) == (0 if end == "idle" else 1)
        assert not Path(folder).exists()
    finally:
        host.kill()
        host.stdout.close()


def test_losing_the_relay_ends_claude_code(service, client):
    service.script({"content": [text("a"), bash(1)]}, *[{"content": [text("alone")]}] * 3)
    one = client(service)
    one.start()
    one.send("go")
    processes = subprocess.check_output(["ps", "-ww", "-eo", "pid,args"], text=True).splitlines()
    relay, = [int(line.split()[0]) for line in processes
              if "claude_relay.py" in line and str(one._folder) in line and "mcp-config" not in line]
    os.kill(relay, signal.SIGKILL)
    wait_until(lambda: not one._events.empty())
    with pytest.raises(claude.ClaudeError, match="connection to Freehand|stopped"):
        one.answer([result(bash(1), "late")])
    assert_gone(one)


# ---- with the stand-in --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("options, message", [
    ({"version": "2.1.353"}, "2.1.353 is too old.*claude update"),
    ({"version": None}, "too old"),
    ({"account": {"tokenSource": "none", "apiProvider": "firstParty"}}, "not signed in. Run"),
    ({"account": {"apiKeySource": "/login managed key", "apiProvider": "firstParty"}}, "billed separately"),
    ({"account": {"apiProvider": "bedrock"}}, "billed separately"),
    ({"refuses": "no such request, someone@example.com"}, "no such request, …"),
    ({"relay": False}, "did not ask for Freehand's tools"),
    ({"account": {}}, "does not say how it is signed in"),
    ({"account": {"subscriptionType": "max"}}, "billed separately"),
])
def test_no_message_is_sent_before_everything_is_right(stand_in, client, options, message, monkeypatch):
    if "relay" in options:
        monkeypatch.setattr(claude, "START_SECONDS", 1)
    stand_in.script({"content": [text("ok")]}, **options)
    one = client(stand_in)
    with pytest.raises(claude.ClaudeError, match=message) as caught:
        one.start()
    assert "example.com" not in str(caught.value)
    assert_gone(one)
    assert stand_in.requests == []


def test_claude_code_is_found_or_the_person_is_told(stand_in, client, tmp_path, monkeypatch):
    stand_in.script({"content": [text("ok")]})
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(claude.ClaudeError, match="not installed"):
        client(stand_in).start()
    (tmp_path / ".local" / "bin").mkdir(parents=True)
    (tmp_path / "bin" / "claude").rename(tmp_path / ".local" / "bin" / "claude")
    assert claude.find_program() == str(tmp_path / ".local" / "bin" / "claude")
    client(stand_in).start()
    monkeypatch.chdir(tmp_path / ".local")              # a relative entry of PATH: it is started in another folder
    monkeypatch.setenv("PATH", "bin:/usr/bin:/bin")
    assert claude.find_program() == str(tmp_path / ".local" / "bin" / "claude")
    client(stand_in).start()
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    (tmp_path / ".local" / "bin" / "claude").unlink()
    (tmp_path / ".local" / "bin" / "claude").mkdir()
    assert claude.find_program() is None


@pytest.mark.parametrize("use_api_settings", [False, True])
def test_environment(stand_in, client, monkeypatch, use_api_settings):
    api = {"ANTHROPIC_API_KEY": "sk-ant-fake", "ANTHROPIC_BASE_URL": "http://127.0.0.1:1",
           "CLAUDE_CODE_USE_BEDROCK": "1"}
    kept = {"CLAUDE_CONFIG_DIR": "/config", "CLAUDE_CODE_OAUTH_TOKEN": "fake", "HTTPS_PROXY": "http://proxy"}
    dropped = {"CLAUDECODE": "1", "CLAUDE_CODE_SESSION_ID": "outer", "CLAUDE_CODE_ENTRYPOINT": "cli",
               "CLAUDE_EFFORT": "low", "MAX_THINKING_TOKENS": "0", "CLAUDE_CODE_SIMPLE": "1",
               "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "100"}
    for key, value in {**api, **kept, **dropped, "MCP_TOOL_TIMEOUT": "1000"}.items():
        monkeypatch.setenv(key, value)
    stand_in.script()
    stand_in.use_api_settings = use_api_settings
    client(stand_in).start()
    seen = stand_in.started["environment"]
    assert {key: seen.get(key) for key in api} == (api if use_api_settings else dict.fromkeys(api))
    assert {key: seen.get(key) for key in kept} == kept
    assert not dropped.keys() & seen.keys()
    assert int(seen["MCP_TOOL_TIMEOUT"]) > 10 ** 9


def test_arguments(stand_in, tmp_path):
    stand_in.script()
    one = claude.ClaudeCode(str(tmp_path / "work"), "claude-haiku-5-5", None, "Prompt \udcff", TOOLS[:1])
    one.start()
    arguments = stand_in.started["arguments"]
    assert "--effort" not in arguments and stand_in.started["cwd"] == str(tmp_path / "work")
    assert arguments[arguments.index("--tools") + 1] == arguments[arguments.index("--setting-sources") + 1] == ""
    assert arguments[arguments.index("--allowedTools") + 1] == "mcp__freehand__bash"
    assert oct(one._folder.stat().st_mode & 0o777) == "0o700"
    one.close()
    assert_gone(one)


def test_noise_and_a_sudden_exit(stand_in, client):
    call = bash(1)
    stand_in.script({"content": [text("a"), call]}, {"content": [text("x" * 3_000_000)]}, {"content": [text("c")]},
                    noise=True, exit_after=3)
    one = client(stand_in)
    one.start()
    one.send("go")
    assert len(one.answer([result(call, "ok")])["messages"][0]["content"][0]["text"]) == 3_000_000
    with pytest.raises(claude.ClaudeError, match="something broke for …") as caught:
        one.send("again")
    assert "example.com" not in str(caught.value)


def test_why_it_ended_is_told_also_when_the_loss_of_the_tools_is_noticed_first(stand_in, client):
    stand_in.script()
    one = client(stand_in)
    one.start()
    one._events.put(("end", "Claude Code lost its connection to Freehand's tools."))
    one._events.put(("event", {"type": "result", "is_error": True, "errors": ["No message found"]}))
    one._reader = threading.Thread()
    one._reader.start()
    with pytest.raises(claude.ClaudeError, match="No message found") as caught:
        one._next_event(None, 5)
    assert not caught.value.ended


def test_a_relay_without_freehand_still_ends_claude_code(tmp_path):
    (tmp_path / "given").mkdir()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(tmp_path / "given" / "tools.sock"))
        listener.listen(1)
        relay = subprocess.Popen([sys.executable, claude.__file__.replace("claude.py", "claude_relay.py"),
                                  str(tmp_path / "given")], stdin=subprocess.PIPE, start_new_session=True)
        listener.accept()[0].close()                    # gone before it could name the group
    assert relay.wait(10) == -signal.SIGKILL and not (tmp_path / "given").exists()
    relay.stdin.close()


def test_the_log_is_read_before_the_relay_removes_it(stand_in, client, monkeypatch):
    kill = claude.ClaudeCode._kill

    def broken(self, message):
        raise ValueError("not a message")

    def slow(self):
        time.sleep(0.3)
        kill(self)
    stand_in.script(noise=True)
    monkeypatch.setattr(claude.ClaudeCode, "_handle", broken)
    monkeypatch.setattr(claude.ClaudeCode, "_kill", slow)
    with pytest.raises(claude.ClaudeError, match="lost its connection to Freehand's tools: \\s*warning"):
        client(stand_in).start()


def test_a_call_that_a_hook_forbids(stand_in, client):
    stand_in.script({"content": [bash(1), bash(2)]}, {"content": [bash(3), bash(4)]}, {"content": [text("ok")]},
                    forbids=[bash(1)["id"], bash(4)["id"]])
    one = client(stand_in)
    one.start()
    reply = one.send("go")
    assert reply["calls"] == [bash(2)["id"]] and [message["role"] for message in reply["messages"]] == [
        "assistant", "user"]
    # This one comes to light only when Freehand has run both: Claude Code gets to a call when it has the one before.
    assert one.answer([result(bash(2), "ran")])["calls"] == [bash(3)["id"], bash(4)["id"]]
    with pytest.raises(claude.ClaudeError, match="refused a tool call that Freehand has already run"):
        one.answer([result(bash(3), "ran"), result(bash(4), "ran")])
    assert_gone(one)


@pytest.mark.parametrize("answer", [
    lambda one: one.answer([result(bash(1), "only one of two")]),
    lambda one: one.answer([result(bash(n), "one too many") for n in (1, 2, 3)]),
    lambda one: one.answer([]),
    lambda one: one.send("a message instead"),
])
def test_results_must_fit_the_calls(stand_in, client, answer):
    stand_in.script({"content": [bash(1), bash(2)]})
    one = client(stand_in)
    one.start()
    one.send("go")
    with pytest.raises(claude.ClaudeError, match="waiting for"):
        answer(one)
    assert_gone(one)
    assert len(stand_in.requests) == 1


def test_only_text_and_inline_images_can_be_results():
    with pytest.raises(claude.ClaudeError, match="inline images"):
        claude.mcp_result(result(bash(1), [{"type": "image", "source": {"type": "url", "url": "http://x"}}]))


def test_addresses_do_not_leave_claude_codes_messages():
    message = ("some.one+x@mail.example.com: see node_modules/@anthropic-ai/x.js @example.com "
               "o'some@example.com <a@host>")
    assert claude.without_addresses(message) == "…: see node_modules/@anthropic-ai/x.js … … <…>"
    started = time.monotonic()
    claude.without_addresses("x" * 1_000_000)
    assert time.monotonic() - started < 5


def test_only_one_relay_can_connect(stand_in, client):
    import socket
    stand_in.script()
    one = client(stand_in)
    one.start()
    with socket.socket(socket.AF_UNIX) as other, pytest.raises(OSError):
        other.connect(str(one._folder / "tools.sock"))
