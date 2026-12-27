"""The Claude subscription as a connection: signing in, listing models, costs, plan limits and `freehand stats`.

Offline, with the stand-in for `claude` (fake_claude.py); a few also with a real one, like test_claude.py.
"""
from __future__ import annotations

import json
import shutil
import time

import pytest

from fake_providers import text
from freehand import cli, connections, export, limits, server, session, stats, ui
from freehand.runtime import auth, claude, providers
from freehand.runtime.agent import base_model
import test_claude_provider
from test_claude import bash

# the fixtures, under their own names here
open_agent, offline, either = test_claude_provider.open_agent, test_claude_provider.offline, test_claude_provider.either

HOUR = {"input_tokens": 1000, "cache_read_input_tokens": 10_000, "cache_creation_input_tokens": 2000,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 2000}}
PRICE = (1000 * 4 + 10_000 * 0.20 + 2000 * 8 + 40 * 20) / 1e6           # Opus 5.6, 40 tokens of output


def report(status="allowed", resets=None, used=0.31):
    resets = resets or time.time() + 7200
    return {"status": status, "resetsAt": resets, "rateLimitType": "five_hour", "unifiedWindows": {
        "seven_day": {"utilization": 0.12, "resetsAt": resets + 400_000}, "five_hour": {
            "utilization": used, "resetsAt": resets}}, "usageScopes": {"others": {"a1b2c3": {"utilization": 0.02}}}}


@pytest.fixture(autouse=True)
def no_cached_limits():
    limits._cache.clear()
    yield
    limits._cache.clear()


# ---- signing in, status, models, check ----------------------------------------------------------------------------- 
def test_login_only_checks_the_sign_in(offline, capsys):
    offline.script()
    assert cli.main(["login", "claude"]) == 0
    said = capsys.readouterr().out
    assert "signed in (Claude Max)" in said and "example.com" not in said
    assert session.load_settings() == {} and offline.requests == []
    assert "--no-session-persistence" in offline.started["arguments"]
    assert cli.main(["login", "claude", "--default"]) == 0
    assert session.load_settings()["provider"] == "claude"
    assert [p["name"] for p in session.load_settings()["connections"].values()][-1] == "Claude subscription"
    with pytest.raises(SystemExit):
        cli.main(["logout", "claude"])


@pytest.mark.parametrize("options, said", [
    ({"account": {"tokenSource": "none"}}, "Run `claude` in a terminal and sign in"),
    ({"account": {"apiKeySource": "key", "email": "someone@example.com"}}, "billed separately"),
    ({"version": "2.0.0"}, "claude update"),
])
def test_login_models_and_check_say_what_is_wrong(offline, capsys, options, said):
    offline.script(**options)
    for command in (["login", "claude", "--default"], ["models", "--provider", "claude"],
                    ["check", "--provider", "claude"]):
        assert cli.main(command) == 1
        shown = "".join(capsys.readouterr())
        assert said in shown and "example.com" not in shown
    assert session.load_settings() == {} and offline.requests == []


def test_login_with_the_api_settings_of_the_environment(offline, capsys):
    session.write_settings({"claude_api_settings": True})
    offline.script(account={"tokenSource": "none"})
    assert cli.main(["login", "claude"]) == 0
    said = capsys.readouterr().out
    assert "billed to an API account" in said and "signed in" not in said


def test_a_missing_claude_code(offline, tmp_path, capsys):
    (tmp_path / "bin" / "claude").unlink()
    for command in (["login", "claude"], ["models", "--provider", "claude"], ["check", "--provider", "claude"]):
        assert cli.main(command) == 1
        assert claude.INSTALL in capsys.readouterr().err
    cli.main(["status"])
    assert "Claude Code" not in capsys.readouterr().out
    assert connections.credential({"provider": "claude"})["ready"] is False
    assert limits.read("claude")["state"] == "missing"


def test_the_models_are_those_claude_code_offers(either, capsys):
    either.script()
    session.write_settings({"claude_api_settings": either.use_api_settings})
    assert cli.main(["models", "--provider", "claude"]) == 0
    lines = capsys.readouterr().out.splitlines()
    names = [line.split("  (")[0] for line in lines]
    assert lines[0].startswith("claude-opus-5-6  (Opus") and "claude-sonnet-5-6" in names
    assert len(names) == len(set(names)) and "default" not in names
    assert ui.list_models({"provider": "claude", "claude_api_settings": either.use_api_settings}) == names
    assert either.requests == []


def test_the_check_command_runs_with_claude_code_alone(either, capsys, monkeypatch):
    session.write_settings({"claude_api_settings": either.use_api_settings})
    monkeypatch.setattr(session, "refresh_models", lambda *a, **k: pytest.fail("asked the API"))
    call = {**bash(1), "input": {"command": "echo freehand-check && cat check_token.txt"}}
    either.script({"content": [text("Checking"), call]}, {"content": [text("done")]})
    code = cli.main(["check", "--provider", "claude"])
    said = capsys.readouterr().out
    assert code == 0 and "All checks passed." in said and "Claude subscription" in said
    assert " models listed (sample: claude-opus-5-6" in said


def test_status_tells_the_usage_reported_last(offline, open_agent, capsys):
    offline.script()
    cli.main(["status"])
    assert "Claude Code: installed" in capsys.readouterr().out
    session.write_settings({"provider": "claude"})
    assert cli.main(["status"]) == 0
    said = capsys.readouterr().out
    assert "Claude Code: ready." in said and "Claude plan" not in said
    offline.script(account={"tokenSource": "none"})
    assert cli.main(["status"]) == 1 and "Claude Code is not signed in" in capsys.readouterr().out
    offline.script({"content": [text("ok")], "limits": report()})
    open_agent(offline).submit("go")
    before = len(offline.requests)
    limits._cache.clear()
    cli.main(["status"])
    said = capsys.readouterr().out
    assert "5 hours 31% used (resets " in said and "week 12% used" in said and len(offline.requests) == before


def test_a_key_that_is_saved_does_not_replace_claude(offline):
    session.write_settings({"provider": "claude"})
    cli.save_key("Anthropic", "anthropic", "ANTHROPIC_API_KEY", "sk-ant-fake", service="anthropic")
    assert session.load_settings()["provider"] == "claude"
    auth.Store().set_api_key("ANTHROPIC_API_KEY", None)
    server.Hub.save_key(server.Hub.__new__(server.Hub), "anthropic", "sk-ant-fake")
    assert session.load_settings()["provider"] == "claude"


# ---- the connection -------------------------------------------------------------------------------------------------
def test_a_saved_connection_has_no_key(offline):
    config = {"provider": "claude", "model": "claude-opus-5-6", "api_key_env": "FREEHAND_CONNECTION_OLD_API_KEY"}
    cid = connections.mutate({"name": "Claude", "config": config})["id"]
    saved = session.load_settings()["connections"][cid]["config"]
    assert "api_key_env" not in saved and connections.credential(saved) == {
        "source": "sign-in", "variable": "", "ready": True, "saved": False}
    for change in ({"key": "sk-x"}, {"remove_key": True}):
        with pytest.raises(ValueError, match="signs in by itself"):
            connections.mutate({"id": cid, "name": "Claude", "config": config, **change})
    session.set_default_provider(providers.CLAUDE)          # finds it instead of adding another
    assert session.load_settings()["active_connection"] == cid


def test_labels(offline, open_agent, tmp_path):
    agent = open_agent(offline, claude_api_settings=False)
    offline.script({"content": [text("ok")], "usage": HOUR})
    for _ in range(2):                                      # before and after the first call
        assert ui.service_text(agent.cfg, agent.meta.get("auth") or "") == "Claude subscription"
        assert ui.plan_text(agent) == ("Using Claude subscription · runs the Claude Code installed on this computer")
        if not agent.meta["model_calls"]:
            agent.cfg["pricing_per_token"] = None
            (agent.h / "config.json").write_text(json.dumps({**agent.cfg}))
            agent.submit("go")
    assert "Claude subscription" in ui.PLAN_SERVICES and connections.label({"provider": "claude"}) in ui.PLAN_SERVICES
    assert ui.cost_text(agent) == f"≈${PRICE:.2f} at API prices"
    assert "API settings" in ui.service_text({"provider": "claude", "claude_api_settings": True})
    agent.cfg["claude_api_settings"] = True                 # then it is a bill, no estimate
    assert agent.credentials() == (None, "claude_api") and "claude_api" not in session.PLAN_SIGN_INS
    (agent.h / "session.json").write_text('{"id": "x"}')
    assert " at API prices" in export.export_html(agent.h)
    row = {"meta": agent.meta, "turns": 1, "title": "t", "asked": 0, "updated": 0, "cwd": str(tmp_path), "id": "x"}
    assert f"≈${PRICE:.2f}" in str(ui.session_rows([row]))


# ---- costs ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("split, write", [
    ({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 2000}, 8),
    ({"ephemeral_5m_input_tokens": 2000, "ephemeral_1h_input_tokens": 0}, 5),
    ({"ephemeral_5m_input_tokens": 500, "ephemeral_1h_input_tokens": 1500}, 7.25),
    (None, 8),
])
def test_cache_writes_cost_what_their_cache_costs(offline, open_agent, split, write):
    agent = open_agent(offline, pricing_per_token=None)
    offline.script({"content": [text("ok")], "usage": {**HOUR, "cache_creation": split}})
    agent.submit("go")
    assert agent.meta["cost_usd"] == pytest.approx((1000 * 4 + 10_000 * 0.20 + 2000 * write + 40 * 20) / 1e6)
    assert agent.meta["cost_known"] and agent.meta["cache_write_tokens"] == 2000
    # The direct API, which Freehand asks for the five-minute cache, has the same tokens at its own price.
    usage = {"input_tokens": 13_000, "output_tokens": 40,
             "input_tokens_details": {"cached_tokens": 10_000, "cache_write_tokens": 2000}}
    before = agent.meta["cost_usd"]
    agent.account({"usage": usage})
    assert agent.meta["cost_usd"] - before == pytest.approx((1000 * 4 + 10_000 * 0.20 + 2000 * 5 + 40 * 20) / 1e6)


def test_the_requests_of_a_reply_are_billed_one_by_one(offline, open_agent):
    """Haiku 5.5 costs five times as much from 100,000 tokens on: two of 60,000 are not one of 120,000."""
    agent = open_agent(offline, pricing_per_token=None, model="claude-haiku-5-5")
    usage = {"input_tokens": 60_000, "cache_read_input_tokens": 0}
    offline.script({"content": [text("One, ")], "stop": "max_tokens", "usage": usage},
                   {"content": [text("two")], "usage": usage})
    assert agent.submit("count") == ("replied", "One, two")
    assert agent.meta["cost_usd"] == pytest.approx(2 * (60_000 * 0.10 + 40 * 0.50) / 1e6)


def test_models_have_prices_and_windows():
    for model in ("claude-opus-5-6", "claude-sonnet-5-6"):
        assert session.context_window(model) == 1_000_000
    assert session.new_config(auth.home(), interactive=False, overrides={"provider": "claude"})[
        "context_window"] == 1_000_000
    assert stats.estimate("claude-sonnet-5-6", 3_000_000, 1_000_000, 1_000_000, 1_000_000) == pytest.approx(14.6)
    assert stats.estimate("claude-sonnet-5-6", 1_000_000, 0, 1_000_000, 0, 1_000_000) == pytest.approx(4)
    assert stats.estimate("claude-haiku-4-5-20251001", 1_000_000, 0, 0, 0) == pytest.approx(1)      # a dated name
    assert base_model("claude-opus-5-6[1m]") == "claude-opus-5-6"
    assert base_model("gw-claude-3-7-sonnet-20250219") == "claude-3-7-sonnet-20250219"      # the catalog's name


# ---- the plan's limits ----------------------------------------------------------------------------------------------
def test_the_limits_come_from_the_last_report(offline, open_agent):
    assert limits.read("claude")["state"] == "unknown"              # nothing is known yet, and nothing is asked
    agent = open_agent(offline)
    sent = report()
    offline.script({"content": [text("ok")], "limits": sent},
                   {"content": [text("ok")], "limits": {"status": "allowed"}})      # one that says nothing
    agent.submit("go")
    agent.submit("on")
    found = limits.read("claude", fresh=True)
    assert found["state"] == "ok" and found["service"] == "Claude subscription"
    assert found["windows"] == [
        {"id": "five_hour", "minutes": 300, "used_percent": 31, "resets_at": sent["resetsAt"]},
        {"id": "seven_day", "minutes": 10080, "used_percent": 12, "resets_at": sent["resetsAt"] + 400_000}]
    assert time.time() - 60 < found["checked"] <= time.time() and "a1b2c3" not in claude.usage_path().read_text()
    claude.remember_usage(report(resets=time.time() - 10))          # this window has started again since
    assert [w["id"] for w in limits.read("claude", fresh=True)["windows"]] == ["seven_day"]
    for damaged in ("{", "[]", '{"windows": {"five_hour": 3}, "reported": 1}', '{"windows": {}}',
                    '{"windows": {"five_hour": {"used": 1, "resets_at": "soon"}}, "reported": 1}',
                    '{"windows": {"five_hour": {"used": 1, "resets_at": 1e20}}, "reported": 1}'):
        claude.usage_path().write_text(damaged)
        assert limits.read("claude", fresh=True)["state"] == "unknown"


@pytest.mark.parametrize("words, shown", [
    ("You\'ve hit your 5-hour limit · resets 1:55am (America/Toronto)", "resets 1:55am"),
    ("You\'ve hit your limit", "The limit resets on 20"),
])
def test_a_reached_limit_ends_the_turn_with_the_time_it_resets(offline, open_agent, words, shown):
    agent = open_agent(offline)
    offline.script({"error": [429, words], "limits": report("rejected", used=1)})
    status, message = agent.submit("go")
    assert status == "stopped_usage_limit" and shown in message and message.count("reset") == 1
    assert "ChatGPT" not in message and "openai" not in message and len(offline.requests) == 1
    assert limits.read("claude")["windows"][0]["used_percent"] == 100
    # Another problem afterwards is not taken for the limit, though Claude Code calls it "rejected", too.
    offline.script({}, {"error": [429, "Server is temporarily limiting requests (not your usage limit)"],
                        "limits": {"status": "rejected", "isUsingOverage": False}})
    assert agent.submit("again")[0] == "error"
    assert providers.Claude.limit_text("Limit", 1e20) == "Limit"


# ---- freehand stats -------------------------------------------------------------------------------------------------
def entry(request, model="claude-opus-5-6", **more):
    return json.dumps({"type": "assistant", "requestId": f"req_{request}", "message": {
        "id": f"msg_{request}", "model": model, "usage": {**HOUR, "output_tokens": 40}}, **more}) + "\n"


def test_stats_count_every_request_once(offline, open_agent, tmp_path, monkeypatch):
    home = session.create(tmp_path / "work", interactive=False, overrides={"provider": "claude"})
    agent = open_agent(offline, home)
    offline.script({"content": [text("ok")], "usage": HOUR}, {"content": [text("ok")], "usage": HOUR})
    agent.submit("go")
    agent.prompt += "\nA new rule."                             # forgets the positions, and starts a second session
    agent.submit("on")
    ours = (agent.state_dir / claude.SESSIONS_FILE).read_text().split()
    assert len(set(ours)) == 2
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "elsewhere"))
    folder = tmp_path / "elsewhere" / "projects" / "-work"
    folder.mkdir(parents=True)
    for name in ours:
        (folder / f"{name}.jsonl").write_text(entry(name))
    (folder / "own.jsonl").write_text(entry(1) + entry(1) + entry(2))       # a message comes block by block
    (folder / "copy.jsonl").write_text(entry(1) + entry(2) + entry(3))      # goes on from the other
    by = stats.collect(7)
    assert by["Freehand|claude-opus-5-6"].calls == 2 and by["Claude Code|claude-opus-5-6"].calls == 3
    assert by["Freehand|claude-opus-5-6"].cost == pytest.approx(2 * PRICE)
    (folder / "resumed.jsonl").write_text(entry(ours[0]) + entry(4))        # one of Freehand's, resumed by the person
    assert stats.collect(7)["Claude Code|claude-opus-5-6"].calls == 4
    (folder / "resumed.jsonl").unlink()
    assert by["Claude Code|claude-opus-5-6"].cost == pytest.approx(3 * PRICE)
    # The first sessions have only their positions.
    (agent.state_dir / claude.SESSIONS_FILE).unlink()
    assert stats.collect(7)["Claude Code|claude-opus-5-6"].calls == 4       # one of the two is still among them
    # Once Freehand's session is gone, Claude Code's files are the only record of it.
    shutil.rmtree(home)
    assert stats.collect(7)["Claude Code|claude-opus-5-6"].calls == 5


def test_a_title_leaves_no_session_behind(offline, open_agent, tmp_path):
    home = session.create(tmp_path / "work", interactive=False, overrides={"provider": "claude"})
    agent = open_agent(offline, home)
    offline.script({"content": [text("Use a bisect.")]}, {"content": [text("Finding a slow commit")]})
    agent.submit("Which commit made the tests slow?")
    assert session.auto_title(home) == "Finding a slow commit"
    asked = offline.requests[-1]
    assert asked["system"] == session.TITLE_PROMPT and "Which commit" in json.dumps(asked["messages"])
    assert [path.name for path in (tmp_path / "sessions").iterdir()] == (
        agent.state_dir / claude.SESSIONS_FILE).read_text().split()


def test_stats_price_an_older_session_like_a_new_one(tmp_path):
    home = session.create(tmp_path, interactive=False, overrides={"provider": "claude"})
    (home / ".state").mkdir()
    (home / ".state" / "meta.json").write_text(json.dumps({
        "turn": 1, "model_calls": 1, "input_tokens": 13_000, "cached_tokens": 10_000, "cache_write_tokens": 2000,
        "output_tokens": 40, "cost_usd": 0, "cost_known": False}))
    by: dict = {}
    stats.freehand(0, by)
    assert by["Freehand|claude-opus-5-6"].cost == pytest.approx(PRICE)
