"""The Claude subscription in the terminal and browser interfaces, over ACP and from the packaged application.

Offline, with the stand-in for `claude` (fake_claude.py).
"""
from __future__ import annotations

import json
import time

import pytest

import test_acp
import test_claude_provider
import test_packaging
import test_web_e2e as e2e
import test_workbench as wb
from fake_providers import text, tool_use
from freehand import cli, connections, limits, session, ui
from freehand.runtime import auth, claude, providers
from repl_driver import Driver, wait_until
from test_web_workbench import start

# the fixtures, under their own names here
offline, open_agent = test_claude_provider.offline, test_claude_provider.open_agent
client, chrome_page, peers, frozen_cli = wb.client, e2e.chrome_page, test_acp.peers, test_packaging.frozen_cli
SIGNED_OUT = {"account": {"tokenSource": "none", "email": "someone@example.com"}}


@pytest.fixture(autouse=True)
def no_cached_limits():
    limits._cache.clear()
    yield
    limits._cache.clear()


def report(**used):
    """Keep a report of the plan's limits, by window."""
    claude.remember_usage({"unifiedWindows": {name: {"utilization": value, "resetsAt": time.time() + 9000}
                                              for name, value in used.items()}})


# ---- the terminal ----------------------------------------------------------------------------------------------- #
@pytest.fixture
def terminal(tmp_path):
    opened = []

    def make(**config):
        opened.append(Driver(session.create(tmp_path, interactive=True, overrides=config), tmp_path))
        return opened[-1]
    yield make
    for driver in opened:
        driver.quit()


def say(driver, command, answer):
    driver.send(command + "\r")
    wait_until(lambda: answer in " ".join(driver.out.split()), what=repr(answer))


def test_the_first_start_offers_the_subscription(offline, terminal, monkeypatch):
    offline.script()
    picks = []
    monkeypatch.setattr(ui.Interactive, "select", lambda self, title, rows, **more: picks.append(rows) or 5)
    driver = terminal()                     # nothing to sign requests with yet, so it opens on the choices
    assert picks[0][5][0] == "Use your Claude subscription" and len(picks) == 1
    assert "signed in (Claude Max)" in driver.out and "example.com" not in driver.out
    assert session.load_settings()["provider"] == driver.app.agent.provider.name == "claude"
    assert offline.requests == []


def test_login_in_the_terminal_says_what_is_wrong(offline, terminal, monkeypatch):
    offline.script(**SIGNED_OUT)
    driver = terminal(provider="claude")
    monkeypatch.setattr(driver.app, "select", lambda *_, **__: 5)
    say(driver, "/login", "Run `claude` in a terminal and sign in.")
    assert "provider" not in session.load_settings() and "example.com" not in driver.out


def test_model_effort_usage_and_status_in_the_terminal(offline, terminal):
    offline.script()
    driver = terminal(provider="claude")
    say(driver, "/model claude-sonnet-5-6", "Model: claude-sonnet-5-6")
    say(driver, "/effort low", "Reasoning effort: low")
    say(driver, "/effort none", "claude-sonnet-5-6 takes the effort low, medium, high, xhigh or max")
    say(driver, "/usage", "usage is not known yet")
    report(five_hour=0.31, seven_day=0.12, seven_day_opus=1.04)
    say(driver, "/usage", "week · Opus 104% used")
    assert "5 hours 31% used" in " ".join(driver.out.split())
    say(driver, "/status", "Claude Code's own sign-in (in use)")
    say(driver, "/logout", "run `claude` to change it")
    assert "A key in the environment" not in driver.out and offline.requests == []


def test_status_leaves_claude_code_out_where_it_is_not_used(offline, terminal, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    driver = terminal()
    say(driver, "/status", "OPENAI_API_KEY in the environment")
    assert "Claude Code" not in driver.out


# ---- limits and the server -------------------------------------------------------------------------------------- #
def test_windows_of_one_length_have_different_names(offline):
    report(seven_day_overage_included=0.2, seven_day=0.1, seven_day_opus=0.3, five_hour=0.4, monthly=0.5)
    found = limits.read("claude")["windows"]
    assert [(w["id"], w["minutes"], w.get("part")) for w in found] == [
        ("five_hour", 300, None), ("seven_day_overage_included", 10080, "Overage included"),
        ("seven_day", 10080, None), ("seven_day_opus", 10080, "Opus"), ("monthly", None, "Monthly")]


def test_the_server_lists_it_without_starting_claude_code(offline, client, monkeypatch, tmp_path):
    monkeypatch.setattr(claude.ClaudeCode, "_launch", lambda self: pytest.fail("started Claude Code"))
    client.hub.use_service("claude")
    shown = client.hub.settings(None)
    row = next(r for r in shown["credentials"] if r["id"] == "claude")
    assert row["present"] and shown["current"] == shown["provider"] == "claude"
    assert [r["state"] for r in wb.get(client, "limits")[1]["items"] if r["id"] == "claude"] == ["unknown"]
    assert next(p for p in connections.overview()["presets"] if p["id"] == "claude")["installed"]
    session.write_settings({})                      # installed, but never used from Freehand
    assert not [r for r in wb.get(client, "limits")[1]["items"] if r["id"] == "claude"]
    for damaged in ("{", '{"connections": {"x": {"config": "claude"}, "y": 3}}'):
        session.settings_path().write_text(damaged)
        assert wb.get(client, "limits")[0] == 200
    session.settings_path().write_text("{}")
    (tmp_path / "bin" / "claude").unlink()
    assert not next(r for r in client.hub.credentials() if r["id"] == "claude")["present"]


# ---- the browser ------------------------------------------------------------------------------------------------ #
def click(page, words, inside="document"):
    find = f"[...{inside}.querySelectorAll('button')].find(b => b.textContent.trim() === {json.dumps(words)})"
    page.wait_for(f"Boolean({find})")
    page.eval(find + ".click()")


ROW = ".model-conn:has(.svc-default)"          # the connection that new conversations use


def states(page):
    return page.eval("[document.querySelector('.models-hero .status').textContent.split(' · ').pop(),"
                     f" document.querySelector('{ROW} .state').textContent]")


def test_adding_it_in_the_browser(offline, client, chrome_page):
    offline.script()
    page = chrome_page
    start(page, client, wb.create(client))
    page.eval("void openSettings('account', 'pick')")
    tile = "document.querySelector('.service-tile[data-service=claude]')"
    page.wait_for(f"Boolean({tile})")
    assert page.eval(tile + ".textContent") == "Claude subscriptionYour Claude plan, through Claude Code"
    page.eval(tile + ".click()")
    page.wait_for("document.querySelector('.models-simple').textContent.includes('count toward your Claude plan')")
    assert not page.eval("Boolean(document.querySelector('.models-simple input[type=password]'))")
    click(page, "Add connection")
    page.wait_for("document.querySelector('.connection-check-status')?.textContent.includes('3 models found')")
    assert states(page) == ["Ready", "Ready"]
    saved = session.load_settings()
    assert saved["provider"] == "claude" and "api_key_env" not in saved
    models = "[...document.querySelector('.conn-sub select[aria-label=Model]').options].map(o => o.value)"
    assert "claude-sonnet-5-6" in page.eval(models)
    # Saving the advanced settings unchanged keeps the connection as it is, and asks for no key.
    before = session.load_settings()["connections"][saved["active_connection"]]["config"]
    click(page, "Advanced settings")
    page.wait_for("document.querySelector('.connection-editor select[aria-label=Protocol]')?.value === 'claude'")
    assert page.eval("document.querySelector('.connection-editor input[aria-label=\"API key\"]')"
                     ".closest('.card').hidden")
    click(page, "Save", "document.querySelector('.connection-editor')")
    page.wait_for("[...document.querySelectorAll('#toasts *')].some(n => n.textContent.includes('saved'))")
    after = session.load_settings()["connections"][saved["active_connection"]]["config"]
    assert after["provider"] == "claude" and not after.get("api_base") and before["provider"] == "claude"
    assert offline.requests == [] and not page.exceptions


@pytest.mark.parametrize("language, state, advice", [
    ("en", "Not ready", "Claude Code is not signed in. Run `claude`"),
    ("zh", "尚不可用", "Claude Code 暂时无法使用")])
def test_a_signed_out_claude_code_in_the_browser(offline, client, chrome_page, language, state, advice):
    offline.script(**SIGNED_OUT)
    session.set_default_provider(providers.CLAUDE)
    page = chrome_page
    start(page, client, wb.create(client))
    page.eval(f"freehandLanguage('{language}'); void openSettings('account')")
    page.wait_for(f"document.querySelector('.models-hero .status')?.textContent.endsWith({json.dumps(state)})")
    page.eval(f"document.querySelector('{ROW}').click()")
    page.wait_for(f"document.querySelector('.connection-check-status')?.textContent.includes({json.dumps(advice)})")
    assert states(page) == [state, state]
    assert "example.com" not in page.eval("document.body.textContent") and not page.exceptions
    # Signed in since, as the page advised: opening it again is enough.
    offline.script()
    page.eval("void openSettings('usage')")
    page.wait_for("Boolean(document.querySelector('.usage-overview'))")
    page.eval("void openSettings('account')")
    page.wait_for("Boolean(document.querySelector('.models-hero .status.ok'))")


def test_a_check_that_takes_too_long_does_not_say_it_is_not_ready(offline, client, chrome_page):
    session.set_default_provider(providers.CLAUDE)
    page = chrome_page
    start(page, client, wb.create(client))
    page.eval("""(() => {
      const real = window.setTimeout, fetching = window.fetch;
      window.setTimeout = (run, wait, ...more) => real(run, wait === 5000 ? 50 : wait, ...more);
      window.fetch = (path, options) => String(path).startsWith('/api/workbench/connection-models')
        ? new Promise(() => {}) : fetching(path, options);
    })()""")
    page.eval("void openSettings('account')")
    page.wait_for(f"Boolean(document.querySelector('{ROW}'))")
    page.eval(f"document.querySelector('{ROW}').click()")
    page.wait_for("document.querySelector('.connection-check-status')?.textContent.includes('timed out')")
    assert states(page) == ["Installed", "Installed"]


def test_a_saved_key_is_never_kept_silently_when_its_removal_was_asked_for(offline, client, chrome_page):
    offline.script()
    auth.Store().set_api_key("OPENAI_API_KEY", "sk-saved")
    page = chrome_page
    start(page, client, wb.create(client))
    page.eval("void openSettings('account', 'advanced')")
    editor = "document.querySelector('.connection-editor')"
    remove = f"{editor}?.querySelector('[aria-label=\"Remove saved key\"]')"
    page.wait_for(f"Boolean({remove})")
    page.eval(f"""(() => {{
      {remove}.click();
      const protocol = {editor}.querySelector('select[aria-label=Protocol]');
      protocol.value = 'claude';
      protocol.dispatchEvent(new Event('change', {{bubbles: true}}));
    }})()""")
    click(page, "Save", editor)
    page.wait_for("document.body.textContent.includes('Claude Code signs in by itself')")
    assert auth.Store().api_keys() and session.load_settings().get("provider") != "claude"


def test_a_key_typed_before_changing_to_it_is_not_sent(offline, client, chrome_page):
    offline.script()
    page = chrome_page
    start(page, client, wb.create(client))
    page.eval("void openSettings('account', 'advanced')")
    editor = "document.querySelector('.connection-editor')"
    page.wait_for(f"Boolean({editor}?.querySelector('input[aria-label=\"API key\"]'))")
    page.eval(f"""(() => {{
      {editor}.querySelector('input[aria-label="API key"]').value = 'sk-typed';
      const protocol = {editor}.querySelector('select[aria-label=Protocol]');
      protocol.value = 'claude';
      protocol.dispatchEvent(new Event('change', {{bubbles: true}}));
    }})()""")
    click(page, "Save", editor)
    wait_until(lambda: session.load_settings().get("provider") == "claude", what="the saved connection")
    assert not auth.Store().api_keys() and not page.exceptions


def test_its_limits_in_the_browser(offline, client, chrome_page):
    session.set_default_provider(providers.CLAUDE)
    page = chrome_page
    start(page, client, wb.create(client))
    page.eval("void openSettings('usage')")
    page.wait_for("document.querySelector('.usage-limit-hint')?.textContent.includes('Not known yet')")
    report(five_hour=0.31, seven_day=0.12, seven_day_opus=1.04)
    click(page, "Check again", "document.querySelector('.usage-limits')")
    page.wait_for("document.querySelectorAll('.usage-limit').length === 3")
    assert page.eval("[...document.querySelectorAll('.usage-limit')].map(r => [r.querySelector('.what b').textContent,"
                     " r.querySelector('.left').textContent])") == [
        ["5h limit", "69% left"], ["Weekly limit", "88% left"], ["Weekly limit · Opus", "0% left"]]
    assert "Reported by Claude Code with its last reply" in page.eval(
        "document.querySelector('.usage-limits').textContent")
    page.eval("serviceLimits.name = null; serviceLimits.asking = false; void drawService(view.state.service)")
    page.wait_for("document.querySelectorAll('#service-card .row').length === 3")
    lefts = "[...document.querySelectorAll('#service-card .row .left')].map(n => n.textContent)"
    assert page.eval(lefts)[2] == "0% left"
    assert not page.exceptions


# ---- ACP and the packaged application --------------------------------------------------------------------------- #
def test_a_turn_over_acp(offline, peers, tmp_path):
    session.write_settings({"provider": "claude", "session_titles": "off"})
    offline.script({"content": [tool_use("mcp__freehand__bash", 1, command="echo over-$((40 + 2))")]},
                   {"content": [text("All done.")]})
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    done = peer.response(peer.prompt(sid, "go"))
    assert done["result"]["stopReason"] == "end_turn"
    said = "".join(u["content"]["text"] for u in test_acp.updates(peer, "agent_message_chunk"))
    assert "All done." in said and "over-42" in json.dumps(offline.requests[-1]["messages"])


def test_acp_says_how_to_see_what_is_wrong(offline, peers, tmp_path):
    session.write_settings({"provider": "claude", "session_titles": "off"})
    offline.script(**SIGNED_OUT)
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    assert "freehand login claude" in peer.response(peer.prompt(sid, "go"))["error"]["message"]
    offline.script({"error": [429, "You've hit your limit"], "limits": {
        "status": "rejected", "rateLimitType": "five_hour"}})
    assert "login" not in peer.response(peer.prompt(sid, "go"))["error"]["message"]
    (tmp_path / "bin" / "claude").unlink()
    assert "Claude Code is not installed" in peer.response(peer.prompt(sid, "go"))["error"]["message"]


def test_the_packaged_application_starts_the_relay(offline, open_agent, frozen_cli, capsys):
    offline.script({"content": [tool_use("mcp__freehand__bash", 1, command="echo packed-$((40 + 2))")]},
                   {"content": [text("done")]})
    assert cli.main(["models", "--provider", "claude"]) == 0 and "claude-sonnet-5-6" in capsys.readouterr().out
    agent = open_agent(offline)
    assert agent.submit("go")[0] == "replied"
    assert "packed-42" in json.dumps(offline.requests[-1]["messages"])
