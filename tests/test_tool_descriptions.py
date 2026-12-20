"""Tool descriptions are optional, independently of progress updates, with no extra model calls."""
from __future__ import annotations

import json

import pytest

from fake_providers import FakeAnthropic, FakeChat, text, tool_use
from fakes import FakeResponses, call, say
from test_progress_updates import agent
from freehand.control import doing
from freehand.runtime.agent import Agent, tool_specs


def test_enabled_tool_protocol_requires_description_and_returns_fresh_specs():
    specs = tool_specs("someone", tool_descriptions=True)
    params = specs[0]["parameters"]
    assert set(params["properties"]) == {"command", "timeout_s", "description"}
    assert params["required"] == ["command", "description"]
    description = params["properties"]["description"]
    assert description["type"] == "string"
    for guidance in ("active voice", "person's language", "Do not echo", "5–10", "pipes", "Discard all local changes"):
        assert guidance in description["description"]
    params["properties"].pop("description")
    params["required"].remove("description")
    fresh = tool_specs("someone", tool_descriptions=True)
    assert fresh[0]["parameters"]["required"] == ["command", "description"]


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
@pytest.mark.parametrize("descriptions", [False, True])
def test_provider_schemas_ignore_progress_toggle_without_extra_requests(tmp_path, provider, descriptions):
    args = {"command": "printf actual-output"}
    if descriptions:
        args["description"] = "检查回归测试"
    script = {"openai-responses": [[call("bash", 1, **args)], [say("Done")]],
              "openai-chat": [{"tool_calls": [("bash", args)]}, {"content": "Done"}],
              "anthropic": [[tool_use("bash", 1, **args)], [text("Done")]]}[provider]
    srv = {"openai-responses": FakeResponses, "openai-chat": FakeChat, "anthropic": FakeAnthropic}[provider](script * 2)
    try:
        a = agent(tmp_path, srv, provider, progress_updates=False, tool_descriptions=descriptions,
                  python_repl="stateless")
        seen = []
        a.observer = lambda kind, data: seen.append((kind, data))
        assert a.submit("check") == ("replied", "Done")
        assert len(srv.requests) == 2
        a.cfg["progress_updates"] = True
        a.load_prompt()
        assert a.submit("check again") == ("replied", "Done")
        assert len(srv.requests) == 4
        for request in srv.requests:
            tools = [t.get("function", t) for t in request["tools"]]
            assert [t["name"] for t in tools] == ["bash", "python"]
            for tool, source in zip(tools, ("command", "code")):
                schema = tool.get("parameters", tool.get("input_schema"))
                assert schema["required"] == [source] + (["description"] if descriptions else [])
                if descriptions:
                    assert schema["properties"]["description"]["type"] == "string"
                else:
                    assert "description" not in schema["properties"]
        assert next(d for k, d in seen if k == "tool_start")["args"] == args
        assert "actual-output" in next(d for k, d in seen if k == "tool_end")["result"]
    finally:
        srv.close()


def test_runtime_default_and_invalid_description_setting(tmp_path):
    a = Agent(tmp_path)
    a.load_config()
    assert "description" not in a.tools[0]["parameters"]["properties"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"tool_descriptions": True}))
    a.load_config()
    assert "description" in a.tools[0]["parameters"]["required"]
    path.write_text(json.dumps({"tool_descriptions": "false"}))
    a.load_config()
    assert "tool_descriptions must be true or false" in (a.log_dir / "harness.log").read_text()
    assert "description" in a.tools[0]["parameters"]["required"]


def test_activity_prefers_a_bounded_plain_text_description_and_keeps_command_fallback():
    event = {"type": "tool_start", "name": "bash", "args": {"command": "  pytest -q\nmore"}}
    assert doing(event, None) == {"kind": "command", "text": "pytest -q"}
    for value in (None, {}, 5, "  "):
        event["args"]["description"] = value
        assert doing(event, None)["text"] == "pytest -q"
    event["args"]["description"] = "  检查\n 回归测试 "
    assert doing(event, None)["text"] == "检查 回归测试"
    event["args"]["description"] = "x" * 500
    assert len(doing(event, None)["text"]) == 120
