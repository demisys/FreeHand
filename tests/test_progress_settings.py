"""Settings for interactive progress reports and tool descriptions take effect between turns."""
from __future__ import annotations

import json

import pytest

import test_server as api
from freehand import cli, session
from freehand.runtime import progress
from freehand.runtime.agent import Agent

client = api.client


def create(client, tmp_path):
    session.set_trust(tmp_path, True)
    status, made = client.request("/api/sessions", {})
    assert status == 200
    return made["id"], client.hub.controller(made["id"])


def test_default_is_on_and_new_sessions_inherit_the_explicit_choice(client, tmp_path):
    assert client.request("/api/settings")[1]["values"]["progress_updates"] is None
    sid, first = create(client, tmp_path)
    assert first.state()["progress_updates"] is True and progress.PROMPT in first.agent.prompt
    for value in (False, True, None):
        status, saved = client.request("/api/settings", {"key": "progress_updates", "value": value})
        assert status == 200 and saved["values"]["progress_updates"] is value
        _, controller = create(client, tmp_path)
        assert controller.state()["progress_updates"] is (value is not False)
        assert (progress.PROMPT in controller.agent.prompt) is (value is not False)
    assert client.request(f"/api/sessions/{sid}")[1]["state"]["progress_updates"] is True


def test_headless_and_older_sessions_stay_off(tmp_path):
    d = session.create(tmp_path, interactive=False)
    assert "progress_updates" not in json.loads((d / "config.json").read_text())
    assert progress.PROMPT not in Agent(d).prompt
    d = session.create(tmp_path, interactive=True)
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["progress_updates"] is True
    del cfg["progress_updates"]                      # written before interactive sessions defaulted to on
    (d / "config.json").write_text(json.dumps(cfg))
    assert progress.PROMPT not in Agent(d).prompt


@pytest.mark.parametrize("key", ["progress_updates", "tool_descriptions"])
@pytest.mark.parametrize("value", [1, 0, "true", "false", {}, []])
def test_settings_reject_non_booleans(client, key, value):
    assert client.request("/api/settings", {"key": key, "value": value})[0] == 400


@pytest.mark.parametrize("value", ["false", 0, None])
def test_invalid_description_default_blocks_startup_without_overwriting_settings(client, tmp_path, capsys, value):
    session.set_trust(tmp_path, False)
    session.save_setting("tool_descriptions", value)
    original = session.settings_path().read_bytes()
    assert client.request("/api/sessions", {})[0] == 409
    assert cli.main(["sessions"]) == 2
    assert "tool_descriptions must be true or false" in capsys.readouterr().err
    assert session.settings_path().read_bytes() == original


def test_invalid_session_description_never_discards_project_trust_or_route(client, tmp_path):
    session.set_trust(tmp_path, False)
    endpoint = "http://127.0.0.1:1"
    d = session.create(tmp_path, interactive=True, overrides={"api_base": endpoint, "model": "custom"})
    path = d / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "tool_descriptions": "false"}))
    c = client.hub.controller(d.name)
    assert c.agent.cfg.get("project_instructions", True) is False
    assert c.agent.cfg["model"] == "custom" and c.agent.cfg["api_base"] == endpoint
    assert c.agent.cfg["workdir"] == str(tmp_path)
    assert "description" not in c.agent.tools[0]["parameters"]["properties"]
    assert c.state()["progress_updates"] is True


def test_current_session_can_enable_disable_and_resume_without_rewriting_prompt_file(client, tmp_path):
    sid, c = create(client, tmp_path)
    prompt = (c.dir / "prompt.md").read_text()
    for value in (True, False):
        status, result = client.request(f"/api/sessions/{sid}/config", {"key": "progress_updates", "value": value})
        assert status == 200 and result["state"]["progress_updates"] is value
        assert (progress.PROMPT in c.agent.prompt) is value
        assert (c.dir / "prompt.md").read_text() == prompt
        assert session.read_settings()["progress_updates"] is value
        assert json.loads((c.dir / "config.json").read_text())["progress_updates"] is value
        c.agent.start()
        assert (progress.PROMPT in c.agent.prompt) is value
    assert client.request(f"/api/sessions/{sid}/config", {"key": "progress_updates", "value": 1})[0] == 409


def test_busy_session_defers_prompt_change_until_the_turn_ends(client, tmp_path):
    sid, c = create(client, tmp_path)
    original = c.agent.prompt
    with c.lock:
        c.busy = True
    status, result = client.request(f"/api/sessions/{sid}/config", {"key": "progress_updates", "value": False})
    assert status == 200 and result["state"]["pending"]["progress_updates"] is False
    assert c.agent.prompt == original and c.state()["progress_updates"] is True
    assert session.read_settings().get("progress_updates") is None
    with c.lock:
        c.busy = False
    assert c.apply_pending() is None
    assert c.state()["progress_updates"] is False
    assert progress.PROMPT not in c.agent.prompt and session.read_settings()["progress_updates"] is False


def test_description_defaults_and_explicit_choices_for_new_sessions(client, tmp_path):
    key = "tool_descriptions"
    assert client.request("/api/settings")[1]["values"][key] is None
    sid, original = create(client, tmp_path)
    assert original.state()[key] is True
    for value in (None, False, True, None):
        status, saved = client.request("/api/settings", {"key": key, "value": value})
        assert status == 200 and saved["values"][key] is value
        _, c = create(client, tmp_path)
        assert c.state()[key] is (value is not False)
        assert ("description" in c.agent.tools[0]["parameters"]["required"]) is (value is not False)
        headless = Agent(session.create(tmp_path, interactive=False))
        headless.start()
        assert ("description" in headless.tools[0]["parameters"]["properties"]) is (value is True)
        assert client.request(f"/api/sessions/{sid}")[1]["state"][key] is True


@pytest.mark.parametrize("interactive", [True, False])
def test_older_sessions_use_their_original_mode_not_current_defaults(tmp_path, interactive):
    d = session.create(tmp_path, interactive=interactive)
    path = d / "config.json"
    cfg = json.loads(path.read_text())
    cfg.pop("tool_descriptions", None)
    path.write_text(json.dumps(cfg))
    session.save_setting("tool_descriptions", not interactive)
    a = Agent(d)
    a.start()
    assert ("description" in a.tools[0]["parameters"]["required"]) is interactive
    assert json.loads(path.read_text()) == cfg


def test_busy_session_defers_description_change_and_resumes_without_changing_progress(client, tmp_path):
    sid, c = create(client, tmp_path)
    url = f"/api/sessions/{sid}/config"
    key = "tool_descriptions"
    assert client.request(url, {"key": key, "value": 1})[0] == 409
    original = c.agent.prompt
    with c.lock:
        c.busy = True
    status, result = client.request(url, {"key": key, "value": False})
    assert status == 200 and result["state"]["pending"][key] is False
    assert c.state()[key] is True and "description" in c.agent.tools[0]["parameters"]["required"]
    assert key not in session.read_settings()
    with c.lock:
        c.busy = False
    assert c.apply_pending() is None
    assert c.state()[key] is False and session.read_settings()[key] is False
    assert "description" not in c.agent.tools[0]["parameters"]["properties"]
    c.agent.start()
    assert c.state()[key] is False and c.agent.prompt == original
    assert client.request(url, {"key": key, "value": True})[0] == 200
    assert "description" in c.agent.tools[0]["parameters"]["required"]
    assert c.state()["progress_updates"] is True and c.agent.prompt == original


@pytest.mark.parametrize("another_service", [False, True])
def test_newer_defaults_only_choice_survives_a_pending_session_change(client, tmp_path, another_service):
    key = "tool_descriptions"
    session.save_setting(key, True)
    sid, c = create(client, tmp_path)
    with c.lock:
        c.busy = True
    status, result = client.request(f"/api/sessions/{sid}/config", {"key": key, "value": False})
    assert status == 200 and result["state"]["pending"][key] is False
    writer = api.Client(tmp_path) if another_service else client
    try:
        assert writer.request("/api/settings", {"key": key, "value": True})[0] == 200
    finally:
        if another_service:
            writer.close()
    with c.lock:
        c.busy = False
        assert c.apply_pending() is None
    assert c.state()[key] is False
    assert create(client, tmp_path)[1].state()[key] is True


def test_automatic_title_call_does_not_inherit_progress_or_tool_descriptions(client, tmp_path):
    from fakes import FakeResponses, say

    srv = FakeResponses([[say("The result.")], [say("A useful title")]])
    try:
        session.save_setting("api_base", srv.url)
        session.save_setting("progress_updates", True)
        session.save_setting("tool_descriptions", True)
        _, c = create(client, tmp_path)
        assert c.agent.submit("check this") == ("replied", "The result.")
        assert session.auto_title(c.dir) == "A useful title"
        assert progress.PROMPT in srv.requests[0]["instructions"]
        assert srv.requests[1]["instructions"] == session.TITLE_PROMPT
        assert "description" in srv.requests[0]["tools"][0]["parameters"]["required"]
        assert "description" not in srv.requests[1]["tools"][0]["parameters"]["properties"]
    finally:
        srv.close()
