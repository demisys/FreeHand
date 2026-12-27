# Claude subscription (experimental)

Freehand can use your Claude plan by running the **Claude Code** that you installed and signed in to, unmodified. It
does not sign in to Claude itself, read or store Claude credentials, or call Anthropic's API with a plan's token.
Freehand keeps its own loop, tools, prompt, transcript and interfaces.

This connection depends on details of Claude Code that can change with any update, some of them undocumented. If it
stops working after one, run the contract test described below. Anthropic's
[terms](https://code.claude.com/docs/en/legal-and-compliance) do not describe this kind of use; read them before you
rely on it. To use an API key instead, choose the `anthropic` provider.

A subscription is for the person who has it. Everybody who uses this provider needs their own Claude Code, signed in to
their own account: do not run Freehand as a service through which other people use yours.

## Install and sign in

[Install Claude Code](https://code.claude.com/docs/en/setup) 2.1.354 or newer, run `claude` once and sign in with
your plan. Freehand needs nothing else:

```bash
freehand login claude --default     # checks the sign-in; new sessions use the plan
freehand models --provider claude   # the models Claude Code offers
freehand --provider claude          # for one session, without changing the default
```

`login claude` and `models` make no model call. The default model is `claude-opus-5-6`; `--model` and `/model` select
another. In the terminal, `/login` also offers the subscription. In the browser or desktop interface, open
**Models → Add connection → Claude subscription**.

Signing out, or changing the account, is done in Claude Code; Freehand has no logout command for it. Freehand looks
for `claude` on `PATH` and in the usual install folders.

## What runs where

Freehand runs the tools, keeps the transcript and decides when to make the next model call. For a session it starts
one `claude -p` process:

1. Claude Code gets Freehand's system prompt and, as its only tools, those of the session. Its built-in tools, slash
   commands, automatic compaction and memory are off, and it does not load your Claude Code settings or `CLAUDE.md`
   files. Freehand itself loads `AGENTS.md` or `CLAUDE.md`, as in every session.
2. When the model calls a tool, Claude Code asks Freehand for the result over MCP. Freehand runs the tool like any
   other, then answers. The call is held for as long as that takes.
3. A reply without tool calls ends the turn. The process waits five minutes for your next message, then ends; a later
   message starts a new one that continues the conversation.

If you stop a turn, or Freehand crashes, Claude Code is ended as well, so that it does not carry on alone.

Claude Code keeps the conversation in session files of its own, under `~/.claude/projects`, and Freehand neither
changes nor removes them. **Deleting a Freehand session, or part of its transcript, does not remove Claude Code's
copies**, images included. There can be several, because each new process and each edit goes on in a copy. The IDs
are in the session's `.state/claude-sessions.txt`; `claude purge FOLDER` removes all sessions Claude Code has of a
project folder, also those that are not Freehand's.

If the transcript is
edited, it continues a copy from the last unchanged message and sends the rest again as text; if nothing is left to
continue from, a new Claude Code session gets the whole history as text. From the edit onward, earlier reasoning is
lost. This is why the model [rewinds the conversation](usage.md#rewinding-with-claude-code) here instead of trimming
it.

Claude Code adds a few things that Freehand cannot remove: a line saying that the model is an agent built on the
Claude Agent SDK, a short description of the environment, and, when signed in, **your account's email address**, with
the request to keep it private. Freehand does not log or store the account details that Claude Code reports to it. An
organization's managed Claude Code settings still apply, and can refuse tools.

Custom `api_base`, gateways, other `auth` modes, `request_extra` and `"parallel_tool_calls": false` are not supported.

## Usage and costs

- Requests count toward your plan's limits, together with your other use of Claude. Costs that Freehand shows are
  estimates at API prices ("≈"), not a bill.
- Claude Code reports with its replies how much of the plan's limits is used. `freehand status`, `/usage` and the
  browser interface show the last report; Freehand makes no request just to ask. When a limit is reached, the turn
  ends with the time it resets.
- One model call in Freehand can be several requests, because Claude Code retries by itself and continues after an
  output limit. Freehand counts them all, except those of a reply that you stop.
- `freehand stats` counts these sessions once, as Freehand's, although Claude Code has files of them, too.
- `ANTHROPIC_API_KEY` and other `ANTHROPIC_*` or `CLAUDE_CODE_USE_*` variables are kept from Claude Code, because they
  would make it bill an API account instead of the plan. To pass them on, set `"claude_api_settings": true` in
  `~/.freehand/config.json`. A token in `CLAUDE_CODE_OAUTH_TOKEN` is always passed on.
  Variables that set up your own use of Claude Code, such as `MAX_THINKING_TOKENS`, are not.

## Limits

- With a small `max_output_tokens`, Claude Code continues a cut reply three times, then the turn ends with an error.
- Images over 2,000 pixels wide or high are scaled down by Claude Code. Tool results can hold only text and images.
- `freehand trace` records what Freehand gave to Claude Code, not the exact request sent to Anthropic.

## Verification

The normal tests are offline and use a stand-in for `claude`:

```bash
uv run pytest -q tests/test_claude.py tests/test_claude_provider.py tests/test_context_rewind.py \
  tests/test_claude_accounting.py tests/test_claude_interfaces.py
```

The contract test runs the same scenarios with the real program against a local fake API. It uses a fake key and an
empty home folder, so it neither needs your sign-in nor uses your plan. Run it after an update of Claude Code:

```bash
FREEHAND_TEST_CLAUDE=$(command -v claude) \
  uv run pytest -q tests/test_claude.py tests/test_claude_provider.py tests/test_context_rewind.py
```

`freehand check --provider claude` is a live check of your own sign-in. It makes a model call and uses your plan.
