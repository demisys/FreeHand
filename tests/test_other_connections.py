"""Models of the other saved connections: listed and taken by `freehand models`, --model, /model and ACP."""
from __future__ import annotations

import json

import pytest

import test_acp
import test_claude_provider
from fake_providers import FakeAnthropic, FakeChat, text
from fakes import FakeResponses, call, say
from freehand import cli, connections, session, ui
from freehand.runtime import auth, providers
from freehand.runtime.agent import Agent
from repl_driver import Driver, wait_until

peers, offline = test_acp.peers, test_claude_provider.offline


@pytest.fixture
def services():
    gpt = FakeResponses([[call("bash", 1, command="echo hi")], [say("GPT here.")], [say("GPT again.")]])
    claude = FakeAnthropic([[text("Claude here.")], [text("Claude again.")]])
    auth.Store().set_api_key("FIRST_KEY", "first")
    auth.Store().set_api_key("SECOND_KEY", "second")
    yield gpt, claude
    gpt.close()
    claude.close()


def configure(first, second, *, active="one", **extra):
    """Two connections with saved lists; `extra` are more profiles."""
    profiles = {"one": {"name": "First", "config": first, "models": ["gpt-one", "gpt-two", "shared"]},
                "two": {"name": "Second", "config": second, "models": ["claude-one", "shared"]}, **extra}
    session.write_settings({**profiles[active]["config"], "active_connection": active, "connections": profiles})


def pair(services, **more):
    gpt, claude = services
    configure({"provider": "openai-responses", "api_base": gpt.url + "/v1", "api_key_env": "FIRST_KEY",
               "auth": "api_key", "model": "gpt-one", "reasoning_effort": "low", "service_tier": "priority"},
              {"provider": "anthropic", "api_base": claude.url, "api_key_env": "SECOND_KEY", "auth": "api_key",
               "model": "claude-one", "reasoning_effort": "high"}, **more)


def config(d):
    return json.loads((d / "config.json").read_text())


def test_models_lists_every_saved_connection_without_asking_a_service(services, monkeypatch, capsys):
    damaged = {"odd": {"name": "Odd", "config": {"provider": "from-the-future", "model": "x"}},
               "bad-list": {"name": "Bad", "config": {"provider": "openai-chat", "model": "own"}, "models": [1]},
               "no-model": {"name": "None", "config": {"provider": "openai-chat"}}}
    pair(services, **damaged)
    monkeypatch.setattr(ui, "_fetch_models", lambda cfg: pytest.fail("asked the service"))
    assert cli.main(["models"]) == 0
    assert capsys.readouterr().out.split() == ["gpt-one", "gpt-two", "shared", "claude-one", "own"]
    assert connections.other_models({}, {"connections": "junk"}) == []


def test_models_lists_the_others_when_the_default_one_cannot_be_asked(services, monkeypatch, capsys):
    pair(services)
    settings = session.read_settings()
    del settings["connections"]["one"]["models"]
    session.write_settings(settings)
    monkeypatch.setattr(auth, "list_models", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    assert cli.main(["models"]) == 0
    out, err = capsys.readouterr()
    assert out.split() == ["claude-one", "shared"] and "Could not reach the service" in err


def test_a_model_of_another_connection_starts_the_session_there(services, tmp_path, monkeypatch):
    pair(services)
    before = session.read_settings()

    def new(**overrides):
        return session.new_config(tmp_path, interactive=True, overrides=overrides)
    other = new(model="claude-one")
    assert (other["connection_id"], other["provider"], other["api_key_env"], other["reasoning_effort"]) == (
        "two", "anthropic", "SECOND_KEY", "high") and not other.get("service_tier")
    for own in ("gpt-two", "shared", "not-listed-anywhere"):
        assert (new(model=own)["connection_id"], new(model=own)["model"]) == ("one", own)
    assert new(model="claude-one", provider="openai-responses")["connection_id"] == "one"
    assert session.read_settings() == before
    # without a saved list the service is asked, and a name it lists, or nobody can tell, stays
    del before["connections"]["one"]["models"]
    session.write_settings(before)
    for answer, expected in ((["claude-one"], "one"), (["gpt-one"], "two"), (OSError("down"), "one")):
        def listed(cfg):
            if isinstance(answer, Exception):
                raise answer
            return answer
        monkeypatch.setattr(ui, "models_now", listed)
        assert new(model="claude-one")["connection_id"] == expected


def test_naming_a_model_of_another_connection_moves_the_conversation_and_back(services, tmp_path):
    gpt, claude = services
    pair(services)
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    settings = session.read_settings()
    driver.turn("run something")
    driver.send("/model claude-one\r")
    wait_until(lambda: "Model: claude-one · Second" in driver.out, what="the move")
    cfg = config(driver.app.dir)
    assert (cfg["provider"], cfg["connection_id"], cfg["api_key_env"]) == ("anthropic", "two", "SECOND_KEY")
    assert "service_tier" not in cfg
    driver.turn("your turn")
    assert "encrypted_content" not in json.dumps(claude.requests[0]) and "echo hi" in json.dumps(claude.requests[0])
    driver.send("/model gpt-two\r")
    wait_until(lambda: "Model: gpt-two · First" in driver.out, what="the move back")
    driver.turn("and again")
    assert gpt.requests[-1]["model"] == "gpt-two" and gpt.requests[-1]["service_tier"] == "priority"
    assert session.read_settings() == settings
    driver.quit()


def test_a_move_that_cannot_work_changes_nothing(services, tmp_path):
    pair(services)
    auth.Store().set_api_key("SECOND_KEY", None)
    settings = session.read_settings()
    settings["connections"]["two"]["config"].update(api_base=providers.Anthropic.api_base,
                                                    api_key_env="ANTHROPIC_API_KEY")
    session.write_settings(settings)
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    before = config(driver.app.dir)
    assert connections.other_models(before) == []           # nobody has signed in there, so it is not offered
    driver.app.move_connection("two", "Second", "claude-one")
    assert "Sign in to Second" in driver.out
    assert config(driver.app.dir) == before and session.read_settings() == settings
    assert driver.app.agent.provider.name == "openai-responses"
    driver.quit()


def test_a_claude_subscription_nobody_signed_in_to_is_not_moved_to(offline, services, tmp_path):
    pair(services, plan={"name": "Plan", "config": {"provider": "claude", "model": "claude-opus-5-6"}})
    offline.script(account={"tokenSource": "none"})
    agent = Agent(session.create(tmp_path, interactive=True))
    agent.start()
    before = config(agent.h)
    with pytest.raises(ValueError, match="not signed in"):
        connections.move(agent, "plan", "claude-opus-5-6")
    assert config(agent.h) == before and agent.provider.name == "openai-responses"
    with pytest.raises(ValueError, match="parallel"):
        connections.prepare_move({**agent.cfg, "parallel_tool_calls": False}, "plan", "claude-opus-5-6")


def test_a_sign_in_elsewhere_replaces_an_unused_claude_session(offline, services, tmp_path):
    offline.script(account={"tokenSource": "none"})
    session.set_default_provider("claude")
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    pair(services)
    assert driver.app.adopt_credentials("openai-responses") and config(driver.app.dir)["provider"] == "claude"
    assert driver.app.adopt_credentials("claude") and config(driver.app.dir)["provider"] == "openai-responses"
    driver.quit()


def test_a_model_picked_in_a_session_from_before_connections_becomes_the_default(services, tmp_path):
    pair(services)
    settings = {**session.read_settings(), "active_connection": "current"}
    session.write_settings(settings)
    cfg = session.new_config(tmp_path, interactive=True)
    del cfg["connection_id"]                            # as sessions had it before there were connections
    session.save_session_setting(cfg, "model", "gpt-two")
    assert session.read_settings()["model"] == "gpt-two"


def test_new_after_a_move_of_this_session_only_goes_back_to_the_command_line(services, tmp_path):
    pair(services)
    overrides = {"model": "local", "provider": "openai-chat", "api_base": "http://127.0.0.1:9", "auth": "none"}
    driver = Driver(session.create(tmp_path, interactive=True, overrides=overrides), tmp_path)
    driver.app.overrides = dict(overrides)
    driver.app.move_connection("two", "Second", "claude-one")
    assert "Model: claude-one" in driver.out and driver.app.overrides == overrides
    driver.quit()


def test_new_after_a_move_drops_the_address_given_on_the_command_line(services, tmp_path):
    pair(services)
    overrides = {"model": "gpt-one", "api_base": services[0].url + "/v1", "api_key_env": "FIRST_KEY"}
    d = session.create(tmp_path, interactive=True, overrides=overrides)
    driver = Driver(d, tmp_path)
    driver.app.overrides = overrides
    driver.send("/model claude-one\r")
    wait_until(lambda: "Model: claude-one" in driver.out, what="the move")
    driver.send("/new\r")
    wait_until(lambda: driver.app.dir != d, what="the new session")
    new = config(driver.app.dir)
    assert (new["connection_id"], new["model"], new["api_base"]) == ("two", "claude-one", services[1].url)
    driver.quit()


def test_reasoning_does_not_go_to_another_address_of_the_same_api(tmp_path):
    first, second = FakeChat([]), FakeChat([])
    try:
        configure({"provider": "openai-chat", "api_base": first.url, "auth": "none", "model": "gpt-one"},
                  {"provider": "openai-chat", "api_base": second.url, "auth": "none", "model": "claude-one"})
        agent = Agent(session.create(tmp_path, interactive=True))
        agent.start()
        agent.items = [{"role": "user", "content": "hi"},
                       {"role": "assistant", "content": "yes", "reasoning_content": "private"}]
        assert not connections.move(agent, "two", "claude-one")
        assert agent.items == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}]
        assert not agent.notes                          # nothing was converted, so the model is not told so
    finally:
        first.close()
        second.close()


def test_acp_offers_and_changes_the_model_of_an_open_session(services, peers, tmp_path):
    gpt, claude = services
    pair(services)
    before = session.read_settings()
    peer = peers()
    peer.initialize()
    opened = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    sid = opened["sessionId"]

    def option(result, name):
        return next(o for o in result["configOptions"] if o["id"] == name)
    model = option(opened, "model")
    assert model["category"] == "model" and model["currentValue"] == "gpt-one"
    assert [(o["value"], o.get("description")) for o in model["options"]] == [
        ("gpt-one", None), ("gpt-two", None), ("shared", None), ("claude-one", "Second")]
    assert peer.response(peer.prompt(sid, "first"))["result"]["stopReason"] == "end_turn"
    change = {"sessionId": sid, "configId": "model", "value": "claude-one"}
    changed = peer.request("session/set_config_option", change)
    assert option(changed, "model")["currentValue"] == "claude-one"
    assert option(changed, "effort")["currentValue"] == "low"
    assert "gpt-one" in [o["value"] for o in option(changed, "model")["options"]]
    assert peer.response(peer.prompt(sid, "second"))["result"]["stopReason"] == "end_turn"
    assert claude.requests[0]["model"] == "claude-one"
    refused = peer.response(peer.send("session/set_config_option", {**change, "value": "nobody"}))
    assert refused["error"]["code"] == -32602
    loaded = peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
    assert option(loaded, "model")["currentValue"] == "claude-one"
    assert session.read_settings() == before            # only this session's


def test_acp_moves_after_the_turn_that_is_running(peers, services, tmp_path):
    gpt, claude = services
    gpt.script[:] = [[call("bash", 1, command="sleep 1")], [say("Done.")]]
    pair(services)
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    running = peer.prompt(sid, "first")
    peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
    for key, value in (("model", "claude-one"), ("effort", "low")):
        got = peer.request("session/set_config_option", {"sessionId": sid, "configId": key, "value": value})
    assert [(o["id"], o["currentValue"]) for o in got["configOptions"]] == [("effort", "low"), ("model", "claude-one")]
    assert not claude.requests
    assert peer.response(running)["result"]["stopReason"] == "end_turn"
    assert peer.response(peer.prompt(sid, "second"))["result"]["stopReason"] == "end_turn"
    assert claude.requests[0]["model"] == "claude-one"
    assert not any("second" in json.dumps(r["input"]) for r in gpt.requests)
    assert config(session.sessions_dir() / sid)["reasoning_effort"] == "low"


def test_a_claude_subscription_session_goes_to_gpt_and_back(offline, services, tmp_path):
    gpt, _ = services
    gpt.script[:] = [[say("GPT here.")]]
    offline.script({"content": [text("Claude here.")]}, {"content": [text("Claude again.")]})
    session.save_setting("auto_title", False)
    configure({"provider": "openai-responses", "api_base": gpt.url + "/v1", "api_key_env": "FIRST_KEY",
               "auth": "api_key", "model": "gpt-one"},
              {"provider": "claude", "auth": "auto", "model": "claude-one"}, active="two")
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    for name, where in ((None, None), ("gpt-one", "First"), ("claude-one", "Second")):
        if name:
            driver.send(f"/model {name}\r")
            wait_until(lambda: f"Model: {name} · {where}" in driver.out, what="the move")
        driver.turn("a question")
    driver.quit()
    assert "GPT here." in driver.out and "Claude again." in driver.out
    assert "Claude here." in json.dumps(gpt.requests[0]["input"]) and "GPT here." in json.dumps(offline.requests[-1])


def test_the_unsaved_default_connection_can_be_gone_to(services, tmp_path, monkeypatch):
    """Without config.json, or a valid default in it, the flat settings are a connection that was never written."""
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    other = {"name": "Kept", "config": {"provider": "anthropic", "model": "claude-one"}}
    for settings in ({}, {"connections": {"current": other}, "active_connection": "gone"}):
        session.write_settings(settings)
        agent = Agent(session.create(tmp_path, interactive=True, overrides={"provider": "anthropic"}))
        agent.start()
        rows = [row for row in connections.other_models(agent.cfg) if row[2] == "OpenAI"]
        assert len(rows) == 1 and rows == [r for r in connections.other_models(agent.cfg) if r[2] == "OpenAI"]
        assert connections.move(agent, rows[0][1], rows[0][0])
        assert config(agent.h)["provider"] == "openai-responses"


def test_which_connections_are_offered(services, tmp_path):
    auth.Store().set_api_key("GW_KEY", "g")
    gateway = {"api_base": "http://127.0.0.1:9/v1", "api_key_env": "GW_KEY"}
    pair(services, gw={"name": "Gateway", "config": {"gateway": gateway, "model": "gw-claude-x"}},
         keyless={"name": "Local", "config": {"provider": "openai-chat", "api_base": "http://127.0.0.1:9/v1",
                                              "model": "local"}},
         unsigned={"name": "Unsigned", "config": {"provider": "openai-chat", "api_base": "http://127.0.0.1:9/v1",
                                                  "api_key_env": "NOT_SAVED", "model": "unsigned"}},
         automatic={"name": "Automatic", "config": {"provider": "openai-chat", "api_base": "http://127.0.0.1:9/v1",
                                                    "api_key_env": "FREEHAND_CONNECTION_X_API_KEY", "model": "auto"}},
         listed={"name": "Listed", "config": {"provider": ["openai-chat"], "model": "damaged"}},
         nameless={"config": {"provider": "openai-chat", "model": "nameless"}}, junk="junk")
    cfg = session.new_config(tmp_path, interactive=True)
    assert [name for name, _, _ in connections.other_models(cfg)] == ["claude-one", "shared", "gw-claude-x", "local",
                                                                         "auto"]
    routed = session.new_config(tmp_path, interactive=True, overrides={"model": "gw-claude-x"})
    assert (routed["provider"], routed["api_key_env"], routed["connection_id"]) == ("anthropic", "GW_KEY", "gw")


def test_an_unknown_list_never_moves_a_session_unasked(services, tmp_path, monkeypatch):
    pair(services)
    settings = session.read_settings()
    settings["connections"]["one"].pop("models")
    settings["connections"]["one"]["config"]["model"] = settings["model"] = "shared"
    session.write_settings(settings)
    monkeypatch.setattr(ui, "list_models", lambda cfg: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(ui, "models_now", lambda cfg: [])
    assert session.new_config(tmp_path, interactive=True, overrides={"model": "claude-one"})["connection_id"] == "one"
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    asked = []

    def choose(title, rows, initial=0, **more):
        asked.append((title, rows[initial]))
        return 1 if title.startswith("Where") else initial
    monkeypatch.setattr(driver.app, "select", choose)
    driver.send("/model\r")                                 # Enter on the current one, which Second has, too
    wait_until(lambda: "Model: shared" in driver.out, what="the kept model")
    driver.send("/model claude-one\r")
    wait_until(lambda: "Model: claude-one" in driver.out, what="the model on its own connection")
    driver.quit()
    assert asked == [("Model", ("shared", "current")),
                     ("Where to use claude-one?", ("Second", "another saved connection"))]
    assert config(driver.app.dir)["connection_id"] == "one"
    assert session.read_settings()["active_connection"] == "one"


def test_two_accounts_at_one_address_have_their_own_lists(services, tmp_path, monkeypatch):
    base = services[0].url + "/v1"
    first, second = ({"provider": "openai-responses", "api_base": base, "api_key_env": key, "auth": "api_key",
                      "model": model} for key, model in (("FIRST_KEY", "gpt-one"), ("SECOND_KEY", "claude-one")))
    configure(first, second)
    settings = session.read_settings()
    for profile in settings["connections"].values():
        del profile["models"]
    session.write_settings(settings)
    monkeypatch.setattr(ui, "list_models", lambda cfg: [cfg["api_key_env"]])
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    assert driver.app.models() == ["FIRST_KEY"]
    driver.app.move_connection("two", "Second", "claude-one")
    assert driver.app.models() == ["SECOND_KEY"]
    driver.quit()


def test_a_second_process_follows_the_move(services, tmp_path):
    gpt, claude = services
    gpt.script[:] = [[say("GPT here.")]]
    session.save_setting("auto_title", False)
    pair(services)
    here = Agent(session.create(tmp_path, interactive=True))
    here.start()
    there = Agent(here.h)
    there.start()
    connections.move(here, "two", "claude-one")             # before anything is said, so no transcript tells of it
    there.sync()
    assert there.provider.name == "anthropic"
    connections.move(there, "one", "gpt-one")
    assert here.submit("first") == ("replied", "GPT here.")
    connections.move(here, "two", "claude-one")
    assert there.submit("second") == ("replied", "Claude here.")
    assert there.provider.name == "anthropic" and "GPT here." in json.dumps(claude.requests[0])


def test_acp_says_when_a_model_chosen_in_a_turn_was_refused(peers, services, tmp_path):
    gpt, _ = services
    gpt.script[:] = [[call("bash", 1, command="sleep 2")], [say("Done.")]]
    pair(services)
    settings = session.read_settings()
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    running = peer.prompt(sid, "first")
    peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
    peer.request("session/set_config_option", {"sessionId": sid, "configId": "model", "value": "claude-one"})
    del settings["connections"]["two"]
    session.write_settings(settings)
    peer.request("session/set_config_option", {"sessionId": sid, "configId": "effort", "value": "medium"})
    update = peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "config_option_update")
    assert update["params"]["update"]["configOptions"][-1]["currentValue"] == "gpt-one"
    assert peer.response(running)["result"]["stopReason"] == "end_turn"


def test_a_default_connection_nobody_signed_in_to_gives_way(services, tmp_path):
    pair(services)
    settings = session.read_settings()
    settings["connections"]["one"] = {"name": "First", "config": {"provider": "openai-responses", "model": "gpt-one"}}
    session.write_settings({"active_connection": "one", "connections": settings["connections"],
                            "provider": "openai-responses", "model": "gpt-one"})
    assert session.new_config(tmp_path, interactive=True, overrides={"model": "claude-one"})["connection_id"] == "two"


def test_a_name_typed_while_the_list_was_missing_is_not_the_list(services, tmp_path, monkeypatch):
    pair(services)
    settings = session.read_settings()
    del settings["connections"]["one"]["models"]
    session.write_settings(settings)
    monkeypatch.setattr(ui, "list_models", lambda cfg: (_ for _ in ()).throw(OSError("down")))
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    monkeypatch.setattr(driver.app, "select", lambda *a, **k: "typed")
    driver.send("/model\r")
    wait_until(lambda: "Model: typed" in driver.out, what="the typed model")
    assert driver.app.models() == []
    driver.quit()


def test_a_deleted_session_is_not_written_again(services, tmp_path):
    pair(services)
    agent = Agent(session.create(tmp_path, interactive=True))
    agent.start()
    (agent.h / "config.json").unlink()
    agent.sync()
    assert not (agent.h / "config.json").exists() and agent.cfg["connection_id"] == "one"
