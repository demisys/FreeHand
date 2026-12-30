# Configuration

Freehand stores its files under `~/.freehand/` (or `$FREEHAND_HOME`). The default profile also reads shared
personal skills from `~/.agents/skills/`. Set `FREEHAND_HOME` to a different directory for an isolated profile
that uses only its own personal skills. Trusted project skills are still available.

| Path | Contents |
|---|---|
| `config.json` | your settings: the defaults of new sessions, and how the interface looks |
| `auth.json` | credentials (mode 0600): the ChatGPT sign-in and API keys saved with `freehand login` |
| `AGENTS.md` | your own instructions, given to the model at the start of every session |
| `skills/` | your skills (see [Skills](usage.md#skills)) |
| `sessions/` | one directory per session |
| `workspaces/` | persistent working directories for No project sessions; kept when conversations are deleted |
| `models.json` | cached model list and context windows |
| `history` | what you typed, for the up arrow |

## `config.json`

One JSON object. Every key is optional. Slash commands write some of them (`/model`, `/effort`, `/theme`,
`/thinking`), and so does the question about trusting a folder.

A file that is not valid JSON stops Freehand at startup with the line and column of the mistake. It is never
replaced by defaults and never written over.

### Editor completion and validation

In the web or desktop app, go to **Settings → About → Open file** to open your user `config.json` with the default
app for JSON files on the computer running Freehand. If the file does not exist, Freehand creates it with `{}`.
**Copy path** and a link to this reference are in the same row.

To get suggestions, descriptions and value checks in an editor such as VS Code, add the optional
`$schema` key to that file. For example, these settings also customize the [sidebar](#sidebar-lists):

```json
{
  "$schema": "https://raw.githubusercontent.com/microsoft/FreeHand/main/docs/config.schema.json",
  "web_sidebar_limits": {
    "conversations": 3,
    "sessions": 5,
    "projects": 6
  }
}
```

Merge the keys into the existing object rather than replacing your settings. The editor fetches the
[JSON Schema](config.schema.json) from `main`, which may be newer than your installation. For offline use,
save a local copy of the schema next to your user settings and use `"$schema": "./config.schema.json"`.
Freehand itself does not download the schema or need it to apply your settings. Do not use it for a session's
own `config.json`.

### Model and provider

| Key | Values | Default | Meaning |
|---|---|---|---|
| `provider` | `openai-responses`, `anthropic`, `openai-chat` | `openai-responses` | the API of new sessions; `--provider` overrides it for one |
| `model` | a model name | `gpt-6.1-sol`, or `claude-opus-5-5` with `anthropic` | written by `/model`; `--model` overrides it |
| `reasoning_effort` | `low`, `medium`, `high`, `xhigh`, `max`, `persistent` | `high` | `/effort`, `--effort` |
| `service_tier` | a tier name or `null` | none | `openai-responses` only: explicit processing tier; unset omits it |
| `api_base` | a URL | the provider's own | final API URL (no redirects); OpenAI URLs include `/v1` |
| `api_key_env` | a variable name | the provider's own, at its own address | which key signs requests (see below) |
| `auth` | `auto`, `chatgpt`, `api_key`, `none` | `auto` | `auto` uses the ChatGPT sign-in when there is one, else the key |
| `request_extra` | an object | none | `openai-chat` only: extra fields for every request |
| `mid_turn_steering` | `auto`, `true`, `false` | `auto` | send a message typed while the model works into its running response (Responses WebSocket mode); `auto`: the GPT-6 family at `api.openai.com`, in interactive sessions (see [usage](usage.md#steering-a-running-response)) |
| `websocket_continuation` | boolean | `false` | [incremental uploads](usage.md#websocket-continuation) (beta) |
| `websocket_fragmentation` | boolean | `false` | [1 MiB WebSocket frames](usage.md#upload-experiments) |
| `websocket_compression` | boolean | `false` | [WebSocket permessage-deflate](usage.md#upload-experiments) |
| `http_zstd` | boolean | `false` | [Zstd for direct ChatGPT HTTP requests](usage.md#upload-experiments) |
| `bash_timeout_s` | seconds | `120` | how long a command runs when the model does not say |
| `cache_instructions` | boolean | `false` | let GPT-6.3 Astra cache fixed instructions (see below) |
| `cache_keepalive_s` | seconds | `240` | Anthropic cache refresh interval during commands; `0` or `null` disables it |
| `cache_keepalive_max` | count or `null` | `null` | optional cap on refreshes per command |
| `instruction_fallbacks` | list of file names | `["CLAUDE.md"]` | in a trusted folder, a directory with no `AGENTS.md` reads the first of these that exists instead; never both. `[]` turns it off |
| `request_max_retries` | 0–100 | `4` | retries for HTTP 5xx and failed request connections |
| `stream_max_retries` | 0–100 | `5` | retries for interrupted responses, per transport |
| `unbounded_connection_retries` | boolean | `true` | keep waiting for a lost remote network until stopped |
| `stream_idle_timeout_ms` | milliseconds | `300000` | timeout waiting for response data; a connection that sends only keep-alives gets four times as long |
| `retry_budget_s` | seconds or `null` | `null` | optional cap on accumulated retry waits, excluding request time |
| `gateway` | an object | none | one service for several model families: see [gateway.md](gateway.md) |
| `mcp_servers` | `{"<name>": {...}}` | none | MCP servers, written by `freehand mcp add`: see [MCP servers](usage.md#mcp-servers) |

`model`, `api_base`, `api_key_env`, `auth`, `request_extra` and `service_tier` belong to the `provider` in the same
file; a session started with another `--provider` does not take them.

Set `"cache_instructions": true` in `~/.freehand/config.json` to opt in for new sessions. When the Responses API
request names `gpt-6.3-astra` exactly, Freehand sends the same fixed instructions as the first developer message
instead of in the top-level `instructions` field. This changes instruction order so later calls can reuse the prefix.
It does not change the saved transcript or status messages. Persistent mode and automatic compaction keep the original
layout. `/compact` continues the conversation, so it uses the session's layout and its cache. Leave this off for
gateways that require nonempty top-level instructions.

### Models settings (web and desktop)

**Settings → Models** manages named connections, each with its own protocol, endpoint, authentication,
default model, effort and model-specific overrides. **Add connection** starts with a built-in service,
ChatGPT sign-in, Ollama, LM Studio or a custom compatible endpoint. Give each connection a recognizable name;
two connections may use the same model ID without sharing their settings.

1. Choose a preset and name the connection. Expand **Connection & authentication** to edit the protocol,
   endpoint, key variable, gateway JSON or extra request parameters. New connections show these fields immediately.
2. Save a key, refer to an environment variable, sign in with ChatGPT through **Accounts and keys**, or use
   no authentication for a local OpenAI-compatible server. ChatGPT sign-in requires the official Responses
   endpoint; Anthropic Messages currently requires an API key.
3. Save the connection. **Load models** explicitly refreshes **that saved connection's** model list, even when
   another connection is the default. Save connection or credential changes first. Select a model or type its exact ID.
   Discovery is not an inference request and cannot prove that a returned model will accept an inference call.
4. Save the chosen model, then choose **Make default**. Adding or editing a non-default connection does not
   silently change the default. A new connection can instead opt into **Use for new conversations** when saving.

Selecting another saved connection edits it; it does not activate it. Switching defaults retains every connection's
settings. The default connection cannot be deleted until another default is selected. Deleting a profile retains
its saved keys (which may be shared) and existing conversations. Unsaved edits are confirmed before switching
connections or service presets, and failed saves retain the draft and typed key.

On the new-session page, browse saved connections at the top of the composer's model picker or search across
connections. Picking a model from another connection makes that connection the default, like **Make default**
here, and uses the model for the new conversation. A connection without a default model gets the picked model
saved as its default in the same step.

In a conversation, the same picker and the terminal's `/model` offer the other saved connections' models as well.
The terminal shows one connection's list at a time: ←/→ or Tab move between connections, and typing searches every
connection at once and names the connection of each match.
Picking one moves that conversation alone: its next request goes to that connection's endpoint with that
connection's credential, and the default for new conversations stays as it was. The transcript is converted when
the two connections speak different API formats, and earlier reasoning, which only its own service can read, is left
out. A pick
made while the model works takes effect when the turn is over. A connection without a usable credential is refused
and the conversation stays where it is.

**Model list** under an open connection keeps the connection's own model list: tick the models to offer (what the
last connection check found, plus names typed into **Add model ID**) and **Save list**. The list is stored beside
the profile's `name` and `config` in `config.json` (a `models` key), and the composer's model picker — in a
conversation and on the new-session page — and the terminal's `/model` then offer exactly that list without asking
the service. **Use the service's list** removes the key and pickers ask the service again; the connection check and
**Load models** always ask the service live.

**Model limits** are visible beside the model picker. Choosing or typing a known model ID fills its context
window and output token limit from a bundled models.dev snapshot and the local metadata cache. This also works
before a new connection is saved, without fetching a remote model list. Unknown IDs remain usable: enter the
service's limits yourself or leave them empty. No model request or catalog download happens to fill these fields.

Automatic values, including edits to those suggestions, are saved **for the selected model only**. Existing
connection-wide limits and manual entries are kept; switching models never overwrites a manual edit. The
**Per-model overrides** editor also accepts effort, Responses processing tiers and Chat Completions request
parameters for exact model IDs.
Empty override fields inherit the connection default. An extra-parameters object replaces the connection-level
object rather than deep-merging it. An empty context window uses the model catalog; an empty output limit uses
the runtime default. ChatGPT sign-in ignores the output-token request limit. Extra request parameters are Chat
Completions only, not a generic parameter surface for every protocol.

Catalog values are suggestions, not a guarantee of your endpoint's allowance. When the same model ID has
conflicting catalog entries, the snapshot uses the smallest reported limit; adjust it to match your service.
Freehand refreshes local context windows, output limits, capabilities and pricing from `model_catalog_url` in the
background when the terminal or the web interface starts and its copy is more than a day old, so a model newer than
your release is priced without an update; `freehand models --sync` does it at once. A failed attempt is silent and
is not repeated for an hour. Where providers list one model name at different prices, the model maker's own
listing is used, otherwise the price most providers ask; set `pricing_per_token` when your service bills another.
Saved model overrides still take precedence and are not rewritten by a sync. Context lookup retains its existing
cache and built-in-table precedence, with the bundled snapshot as an additional offline fallback. This does not
enable context compaction; that remains a separate setting.

The snapshot ships with the Python package and desktop app; builds and normal use do not download it. Maintainers
can update it with `uv run python scripts/model-metadata.py`, or generate it offline with
`uv run python scripts/model-metadata.py --source /path/to/api.json`. The same input produces the same file.
Custom request headers, capability declarations, pricing editors and named parameter variants are not implemented.

Connection changes in Settings affect **new conversations only**; an existing conversation retains its connection
snapshot, including gateway routes and model overrides, until a model of another connection is picked in
it. Picking a model in an older, different connection does not replace
the current new-conversation default. Explicit model/effort selections in a session on the unchanged active
connection retain the existing CLI behavior of also updating new-session defaults.

ACP clients list the other connections' models as well (each one's saved **Model list**, or its configured model
without a list; connections without a sign-in are left out). Whether anybody has signed in to a Claude subscription
only Claude Code knows: picking one is refused if nobody has. `/model NAME` in the terminal also finds a model that
only another connection offers. `freehand models` prints the models of all connections, and `--model` with one that
only another connection offers starts the session there; a name both have stays with the default connection, and
`--provider`, `--api-base`, `--api-key-env` or `--auth` turn this off.

Credentials are stored in `auth.json`, not profile configuration. Custom connections without an explicit key
variable receive a separate generated variable. Environment variables take precedence over saved keys; the UI
shows which source is used but never returns the key. An empty key field preserves the saved key. The optional
**Remove saved key** switch applies on save: it does not unset an environment variable, and all connections and
existing conversations sharing that variable will be affected. Credential and configuration files are separate
writes; a configuration-write failure after a credential change is reported explicitly, not treated as an atomic save.

Existing flat configuration is shown as a current connection without changing the file. The first explicit
connection save or switch preserves it as a profile. `connections` and `active_connection` retain saved profiles;
the active profile's fields remain at the top level for existing CLI/config workflows. **Advanced** edits that
active connection alongside retry and shell limits. Gateway JSON still routes by model name and takes precedence
over the endpoint. No connection discovery or inference is automatically run merely by opening Settings.

### Responses processing tier

**Settings → Models → Processing tier** sets `service_tier` for an OpenAI Responses connection, independently of
model and reasoning effort. Web and desktop use the same setting; the conversation's model picker is unchanged.
**Unspecified (server default)** removes the setting and omits the request field. It is not the same as explicitly
choosing **Standard (default)**. A per-model tier overrides the connection's tier; **Inherit connection** (an absent
or `null` model option) restores inheritance. Switching models restores that model's override or the connection default.
Saving affects new conversations only; existing conversations retain their connection snapshot.

For CLI/headless use, set this in `~/.freehand/config.json` for new sessions, or in a session's `config.json` before
resuming it:

```json
{
  "provider": "openai-responses",
  "service_tier": "priority"
}
```

Unset or `null` omits `service_tier`; an explicit value is sent unchanged, including over WebSocket transport.
Freehand does not change model, effort or authentication, silently downgrade the tier, or retry a rejected tier
without it. The service decides availability and actual processing; requesting a tier does not guarantee it is used.
`request_extra` remains Chat Completions only; this setting does not add a tier to Chat or Anthropic requests.

Authentication differences (official documentation checked 2026-12-03; no live inference probe):

- **OpenAI API key:** [Fast mode](https://developers.openai.com/api/docs/guides/fast-mode) documents both
  `priority` and `fast` on supported models, at a per-token premium over Standard. The
  [Responses reference](https://developers.openai.com/api/reference/resources/responses/methods/create) also lists
  `auto`, `default`, `flex`, `scale` and `ultrafast`; access and availability vary. With no tier supplied, OpenAI uses
  project defaults, which may themselves enable Fast mode. Its response can report a different actual tier, for
  example `default` after a service-side downgrade. Freehand's local token-cost estimates are not a tier-aware bill.
- **ChatGPT sign-in:** uses the same public Responses endpoint but draws on ChatGPT plan usage, not API-key billing.
  The [plan API requirements](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)
  require `store: false` and `stream: true`, and reject fields such as `max_output_tokens`; Freehand preserves these
  restrictions. They do not list `service_tier` as unsupported, but do not explicitly confirm `priority` availability
  or its plan-usage treatment either. **Priority on ChatGPT plans is unconfirmed**, not implied by API-key support.
  Freehand forwards an explicitly chosen tier with either authentication method and surfaces any service rejection;
  it never falls back to an API key to obtain a tier. Leave it unspecified if unsure.
- **Compatible Responses services:** support and pricing are defined by that service. Saved tier names not in the
  dropdown are preserved; Freehand does not maintain a model-specific tier allowlist.

### Retries and recovery

Requests use exponential backoff starting at 200 ms with ±10% jitter. Server `Retry-After` seconds or HTTP dates
are respected without shortening a long delay. After HTTP retries, only server advice permits another batch of
5xx requests. Typed rate limits and interrupted streams use the stream retry count; quota, authentication and
invalid-request errors stop. An expired ChatGPT access token is refreshed once.

When a remote connection cannot be established, the default is to keep the turn alive: after request retries,
wait 5, 10, 20, 40, then 60 seconds between new batches. Stop interrupts the wait immediately. Set
`unbounded_connection_retries` to `false` for bounded unattended runs. A refused local endpoint stops after
three attempts so the missing server can be fixed. A configured `retry_budget_s`, including an older session's
300-second default, remains an additional cap on waits; it is not a wall-clock deadline. Existing sessions keep
their saved configuration; Settings → Endpoint & gateway sets defaults for new conversations.

WebSocket failures can fall back to HTTPS; the interface announces the switch. Browser/desktop and terminal
show retry counts, waits and diagnostics. Browser reconnections restore the live retry state. Failed streamed
blocks are removed together before a new attempt; completed tool results stay. Final errors keep the provider's
details. **Try again** retries the failed model request with the saved conversation, including completed tool
results. It does not rewind the conversation or files, resend your message, or add a new one.

### Reasoning effort

For providers with an effort field, Freehand sends the selected `reasoning_effort` unchanged. It does not
upgrade or downgrade levels to fit a model. An unsupported level can return a provider error; choose a supported
level explicitly. Provider-specific field names still differ. Models with only a thinking on/off switch do not
have a numeric or named effort control. For Chat Completions, `request_extra` remains an explicit wire override.

### Persistent

For `gpt-6.3-astra` on the OpenAI Responses API with an API key, select **Persistent** in the reasoning
picker, use `/effort persistent`, or start `freehand --model gpt-6.3-astra --effort persistent`.
This is an opt-in [native mode](https://developers.openai.com/api/docs/guides/persistent-reasoning), not a
higher fixed effort. A task can run for up to 24 hours and use substantially more tokens. Existing turn
and cost limits still apply. Switch back with `/effort high`.

Freehand sends the hosted clock and a 24-hour deadline instead of `reasoning.effort`. Tool continuations
replay the original cutoff. Freehand does not renew it, emulate a clock, or retry expired tasks at another
effort. A new user turn after a final answer can receive a new deadline from the service. ChatGPT sign-in
and custom endpoints are not supported for this mode.

### Progress updates

Interactive sessions (terminal, browser and desktop) give brief progress updates by default: one short sentence
before the first tool call, then meaningful updates at findings, changes of direction or blockers, without narrating
internal deliberation. The extra instructions, messages and reminders use a few more tokens; turn it off in
**Settings → General → Progress updates**. Headless runs (`freehand -p`) and runs of the bare runtime leave it off
unless their config sets it.

With a conversation open, choose **This conversation and new ones** or **New conversations**. A change to a working
conversation takes effect after its current turn; other existing conversations keep their configuration. The same
setting can be written as `"progress_updates": true` in `~/.freehand/config.json` for new sessions, or in a session's
`config.json` before resuming it. Set it to `false` to disable it. Sessions created before it became the default
keep it off until it is turned on.

When enabled, the runtime also adds a reminder to an existing continuation request after five consecutive responses
without assistant text, or after at least one such response and 60 seconds without an update. A reminder re-arms both
thresholds; at most three are sent until the next assistant update. Each user turn starts fresh. Tool output and
reasoning do not count as progress reports. Reminders do not start extra model calls, interrupt running tools or
force the model to continue after a final reply. A long-running tool can delay the next opportunity to remind it.

When disabled, neither the extra prompt nor new reminders are added; earlier conversation history is left intact.

### Tool descriptions

**Settings → General → Tool descriptions** asks the model for a short title in your language with each Bash or
Python call. This uses output tokens on the existing call, not a separate model request. The setting is independent
of [progress updates](#progress-updates) and reasoning summaries.

Descriptions default to **on** in interactive sessions, including older interactive sessions, and **off** for
headless runs (`freehand -p`) and the bare runtime. Set `"tool_descriptions": false` or `true` in
`~/.freehand/config.json` to override both defaults for new sessions, or in a session's `config.json` before
resuming it. In the settings panel, choose **This conversation and new ones** or **New conversations**. Changes to
a working conversation take effect after its current turn. Other conversations keep their settings.

When enabled, the tools require a `description` string. Web and desktop show it as the running status, in Activity
and as the step title. Open the step for the original command or code and its output. The latest description stays
visible until another replaces it or the turn ends. The description never participates in execution.

Turning this off removes the argument and its instructions from both tool schemas. Calls without descriptions show
**Working** and use the command or first line of Python code as the step title. Earlier descriptions stay in history.
The experimental [raw Python format](#raw-python-on-responses) always uses this fallback.

### Questions from the model

Set `"request_user_input": false` in `~/.freehand/config.json` to turn off
[structured questions](usage.md#questions-from-the-model) for new terminal, web and desktop sessions.
For an existing session, edit its own `config.json` before resuming it. The default is `true`.
When disabled, the model can still ask a question in a normal reply, which ends the turn.

### Optional next-question suggestions (web and desktop)

**Settings → General → Next question** is off by default and has its own cost confirmation and scope selector.
Choose **This conversation and new ones** or **New conversations**; other existing conversations are unchanged.
The setting is `"next_question": true` in the user or session `config.json`. It has no effect on headless or terminal
agent runs.

After a successful reply, an open conversation with an empty composer may request one short suggestion from its
own model, using only bounded, recent user/assistant text. This is a separate inference request, not free UI
completion: it cannot be assumed to reuse the main conversation's prompt cache. It uses the same service and
sign-in as the conversation, and may incur extra charges or subscription usage. Its usage is **not included** in
the conversation's token/cost counter. Cancelling cannot refund tokens already processed by the service.

A suggestion appears in grey, not in the draft or transcript. Only **Tab** or **Right** accepts it into the
editor; clicking only focuses the editor. **Enter does not accept or send a grey suggestion**. Type, attach a file,
use an IME, press Escape or disable the feature to dismiss it. Switching conversations only hides an already-generated suggestion: returning restores
it from that conversation's cache, with no new model request. A still-pending request is cancelled when leaving.
An accepted suggestion still needs a normal Send/Enter.
If you clear the editor after accepting, the same suggestion reappears without another model request. Escape
explicitly dismisses it for this turn.

Each completed turn permits at most one attempt. The service caches the result (including empty, failed and
cancelled attempts) so reloads, reconnects and multiple tabs do not start another request for that turn. Background
requests have no tools or hooks, do not edit the main context, do not retry, and are cancelled after 15 seconds.
A model may return nothing when no natural follow-up is implied; suggestions are never a promise of a next task.

### Optional context compaction

Context remains model-managed by default: Freehand does not summarize or remove history on a schedule. With a Claude
subscription, the model [rewinds the conversation](usage.md#rewinding-with-claude-code) when it decides to;
`"context_rewind": false` makes it trim, as with the other providers. The one exception is a last-resort fallback,
described below, for a context that would no longer fit the model's window.

To compact just once between turns, use `/compact` in the terminal, browser, desktop app or an ACP chat. You can
add a focus, for example `/compact keep the failing test, decisions and remaining work`. This makes a billable
request to the current model, with the conversation's normal prompt prefix so a provider can reuse its cache.
The model chooses which messages and tool exchanges to keep verbatim, summarizes other useful details and can
omit obsolete ones. Freehand runs no tools, archives the original transcript and only applies a valid, shorter
result. Your visible chat history stays intact. The request itself needs room in the context window, so use it
before the window fills. It does not enable automatic summaries or require them to be enabled.

To opt into rolling automatic summaries, use **Settings → Context** in the browser or desktop app, or add this
object to `~/.freehand/config.json` for new sessions:

```json
{
  "compaction": {
    "enabled": true,
    "threshold_tokens": 100000,
    "reserve_tokens": 16384,
    "keep_recent_tokens": 20000
  }
}
```

| Key inside `compaction` | Default | Meaning |
|---|---|---|
| `enabled` | `false` | opt into automatic summaries; `false` preserves model-managed context |
| `threshold_tokens` | `null` | fixed absolute token threshold; `null` uses the model window minus reserve |
| `reserve_tokens` | `16384` | headroom below the model's context window, not the summary's output length |
| `keep_recent_tokens` | `20000` | recent tokens retained, rounded to safe message boundaries |
| `model_overrides` | `{}` | token-budget overrides keyed by exact `provider/model` |

When a context window is known, the effective threshold is the smaller of `threshold_tokens` and
`context_window - reserve_tokens`. Without a known window, set an explicit threshold. The check runs before
ordinary model requests; it triggers when context **exceeds** the threshold, not at a fixed percentage. The last
successful request's token usage plus estimates for subsequent messages is preferred; after edits or a model
switch, Freehand falls back to approximate character-based counting. This is not a precise tokenizer or a
hard upper bound, especially for images and non-English text. Use enough headroom for your workload.

The current model and provider generate a structured summary of older messages, updating any previous summary.
Recent messages keep their native API format and tool calls stay with their results. For Anthropic Messages,
Freehand omits thinking and redacted thinking blocks tied to the replaced history from the active conversation.
If a long task must be split, its early messages get a separate summary. The summarizer has no
tools and cannot receive live steering; messages typed during it remain queued for the task. This works with
Responses, Anthropic Messages and Chat Completions, including compatible gateways; it does not use a provider's
native compact endpoint or automatically select a different model.

**Fallback.** While `enabled` is `false`, Freehand still summarizes the same way as a last resort, but only when
the context exceeds the model's window less `reserve_tokens` (`threshold_tokens` is ignored; without a known window,
only an overflow error triggers it), or when the service reports an overflow. A turn that reaches that point would
otherwise end as *context full*; a model that keeps its own context short never reaches it. Small models with short
windows are the case it is for.

Summaries are **lossy** and incur additional model usage, included in normal totals and marked as `compaction`
in the model-call journal. Thinking blocks are excluded from summary input; each older tool result is limited
to its first 2,000 characters. File paths and operations are retained through the summary, not inferred from
arbitrary shell commands. Unsuccessful, refused, incomplete, non-shrinking or cancelled summaries do not replace
the original context. With compaction enabled, a context-overflow error can trigger one compaction and retry;
a sole oversized message or history with no safe removable prefix can still overflow. If the service rejects the
compacted history as invalid, Freehand restores the pre-compaction conversation and stops the turn rather than
paying to summarize it again.

Before replacement, the entire original transcript is archived under
`<session>/log/outputs/compaction-*.json`. Conversation history in the interface is retained. The model's active
`transcript.json` becomes a summary user message followed by the recent native messages, and the model can still
edit it. Setting `enabled` back to `false` stops future automatic summaries; it does not undo past ones.

For different models, for example:

```json
{
  "compaction": {
    "enabled": true,
    "threshold_tokens": 100000,
    "model_overrides": {
      "anthropic/claude-opus-5-5": {
        "threshold_tokens": 150000,
        "keep_recent_tokens": 30000
      }
    }
  }
}
```

The Context settings page can save only new-session defaults, or apply to the current session and new defaults.
Changes to a running session take effect after its current turn. Terminal users can edit the defaults file for
new sessions, or the existing session's `config.json` while it is idle; the next turn reloads it. No main prompt,
tool description, or status-line format is changed by this setting.

### Credentials

A key is looked up by the name in `api_key_env`: first in the environment, then among the keys saved with
`freehand login openai`, `freehand login anthropic` or `freehand login --key-env NAME`. A saved key sits in
`auth.json`, which only your account can read; a key in the environment is passed on to every command the model
runs (unless `shell_environment_policy` leaves it out). `freehand status` shows which credentials are there without showing them.

`OPENAI_API_KEY` and `ANTHROPIC_API_KEY` are sent only to OpenAI's and Anthropic's own addresses. With an `api_base`
of your own (a gateway, a proxy, a local server, any `openai-chat` service) no key is sent unless `api_key_env`
names one, so a key is never handed to a service it was not issued for. To send the OpenAI key through a proxy of
yours, say so: `"api_key_env": "OPENAI_API_KEY"`.

### Experimental Python tool

To select a Python mode for **new sessions**, choose **Settings → General →
Commands and network → Python tool (experimental)** in the browser or desktop app, or add this to
`~/.freehand/config.json`:

```json
{
  "python_repl": "stateful-only"
}
```

| `python_repl` | What the model gets |
|---|---|
| `"off"` (default) | Bash alone, with the original prompt and tool definition |
| `"stateful"` | Bash and Python; imports and variables persist between calls and messages in a live session |
| `"stateless"` | The same two tools, but a fresh interpreter for every Python call |
| `"stateful-only"` | Only Python, with a persistent interpreter and the shell and file helpers below |
| `"stateless-only"` | Only Python, with the same helpers in a fresh interpreter for each call |

Python-only modes do not register or execute separate Bash or file tools, even if `file_tools.enabled` is true.
They ignore `tools`, `tool_choice`, `functions` and `function_call` in Chat Completions `request_extra`.
`freehand check` uses Python instead of Bash in these modes.
This is a choice of interface, not a sandbox. No IPython, shell magic or other package is required.

Python starts on the first call in the session working directory. It uses `python3` (3.9 or later) on the
filtered `PATH`, not the login shell's `PATH`. Relative entries are resolved from the working directory.
If no `python3` is found, the CLI can use its own Python. The bundled desktop app needs a separate `python3`.
A broken launcher or unsupported interpreter reports an error instead of silently switching environments.
Packages must be installed for that interpreter. Activating a virtual environment in a Bash call does not change it.

By default (`"python_tool_format": "function"`), a call takes `code`, with optional `timeout_s` and `reset`.
It also requires `description` when [tool descriptions](#tool-descriptions) are on. The result combines stdout
and stderr, displays the final expression unless it is `None`, and reports the exit status. Like Bash, it
uses `bash_timeout_s` (120 seconds by default) and `tool_output_max_chars` (40,000 by default). Full output is saved
in the session's `log/outputs/` directory. Standard input is unavailable. Code, output and exceptions can appear
in history and exports; don't put secrets in them.

In stateful modes, the interpreter keeps the source of cells that define functions, lambdas or other nested
code for its lifetime. Trimming the transcript does not clear this state. `inspect.getsource(fn)` can still
retrieve a trimmed definition. If the function raises an exception, its traceback can show the original source
line and any comments on it. Freehand sends this output to the current provider, even if you switched providers
after trimming.

#### Raw Python on Responses

To try generating Python directly instead of encoding it in JSON arguments, set both options in
`~/.freehand/config.json` for new sessions, or in a session's `config.json` before resuming it:

```json
{
  "python_repl": "stateful-only",
  "python_tool_format": "custom"
}
```

This requires an `openai-responses` endpoint and model that support custom tools. It also works with
`"stateless-only"`. Other providers and modes keep the normal function format. If a Responses endpoint rejects
custom tools, switch back to `"function"`; Freehand does not retry with a different tool format.

The tool input is plain Python source. It uses the same interpreter and helpers, but there are no separate
`timeout_s`, `reset` or `description` arguments. The configured `bash_timeout_s` applies to every cell.
Freehand disables parallel tool calls for this format and does not run code from incomplete calls or responses.

#### Shell and file helpers

Both Python-only modes include these globals. In the two Bash + Python modes, enable
[File tools](#file-tools) to add the same globals alongside the native tools.

```python
changes = bash("git status --porcelain", check=True)
changes.lines()[:10]
```

`bash(command, *, cwd=None, check=False, timeout=None)` runs a new login shell in the current directory unless
`cwd` overrides it. It returns `.stdout` and `.stderr` as separate strings and `.returncode` as an integer.
`.lines()` and `.json()` split or parse stdout. As a cell's final expression, the result displays stdout then
stderr and sets the cell's exit code. Assign it to work on the full result without printing it. Use `check=True`
to raise on a nonzero exit even in the middle of a cell.

All commands share the cell's time budget. By default, `bash()` stops about 0.5–2 seconds before the cell
deadline to leave time for cleanup and a reply. Set `timeout=` to a positive number of seconds for a shorter
limit. A longer value cannot extend the cell. To let a test suite keep running across cells, use
[`background()`](#background-tasks) instead.

A separate supervisor enforces the limit even if Python is busy, for example in a signal handler.
It kills the command's process group on timeout. A command that finished on time keeps its exit code
even if Python receives the result late.

On timeout, `bash()` raises `subprocess.TimeoutExpired` even with `check=False`. The assignment in
`r = bash(...)` doesn't happen. In stateful mode you can inspect `bash.last` in the next cell without
losing your variables or other jobs. The partial result has `.timed_out == True`, `.returncode == -9`
and any stdout and stderr captured so far. You can also catch the exception:

```python
import subprocess
try:
    result = bash("make test", timeout=60)
except subprocess.TimeoutExpired as exc:
    if exc.timeout == 0:
        raise  # No command was started.
    print(exc.result.stderr[-2000:])
```

If there is no time left to start a command, `bash()` raises `subprocess.TimeoutExpired` with `timeout == 0`
without launching it, creating a result or changing `bash.last`.

If the supervisor stalls, `bash()` waits up to 0.2 seconds for a final reply after noticing the timeout.
Without a reply it still raises `subprocess.TimeoutExpired`, but warns that cleanup is unconfirmed.
In that case `bash.last.status_confirmed` is `False` and `-9` marks a timeout, not proof that the command
stopped. Check for running processes and changes to files before retrying.

If the shell can't start, `bash()` raises the launch error. If the supervisor disappears without reporting
a status, `bash()` raises `RuntimeError` and the command may still be running. Neither error replaces
`bash.last`.

`bash.last` holds the last result even if it wasn't assigned. In stateful mode, `bash.get("35.1")` retrieves the
last shell result from Python call `[tool 35.1]`, or `bash.get("35.1", 0)` the first. Outputs are kept in a private
temporary file for the interpreter's lifetime, independent of transcript trimming and display truncation. This uses
disk space proportional to captured output. A reset clears the history along with the variables.

`read_file(path, start=1, end=None, *, numbered=False)` reads a regular UTF-8 file. Relative paths use the
interpreter's current directory. Line numbers are one-based and inclusive. Negative numbers count from the end
(`-1` is the last line). Zero is invalid. Ranges are clipped to the file; an empty range returns empty text.

```python
head = read_file("app.py", end=40)
tail = read_file("app.py", -20)
read_file("app.py", 40, 80, numbered=True)
read_file("app.py", [(1, 20), (40, 80), (-10, None)], numbered=True)
```

A list of `(start, end)` pairs reads several ranges in the order given, each following the same rules, and repeats
any lines they share. `.text` joins them; the display separates them with a `--` line.

As the final expression, the result displays the selected text. `numbered=True` prefixes each displayed line
with its original line number, without changing `.text` or `.lines()`. `.text` omits the UTF-8 BOM and converts
CRLF to LF. `.lines()` returns a list without line endings. Use the **whole file's** `.text` for `expected=`:

```python
source = read_file("app.py")
edit_file("app.py", "old_name", "new_name", expected=source.text)
edit_file("app.py", [("x = 1", "x = 2"), ("y = 2", "y = 3")])
write_file("notes.txt", "done\n", mode="append")
```

`edit_file` and `write_file` accept `expected=previous_text` to reject stale input. `edit_file` accepts
`replace_all=True` for all occurrences. These and `apply_patch(patch)` return an object with `.files` and `.diff`;
as a final expression it displays the diff. Failures raise exceptions. Each call is independent: an exception
won't undo earlier calls in the cell. See [File tools](#file-tools) for matching and patch syntax.

#### Background tasks

In `stateful-only`, or `stateful` with [File tools](#file-tools) enabled, use `background()` to run a
command while working in other cells. It starts the same kind of login shell as `bash()`, in the current
directory or `cwd=`, with no interactive input. Run the foreground command itself, not `command &`.

```python
tests = background("make test", cwd="backend")
background.list()
```

Each handle has an integer `.id`, the `.command`, `.elapsed` in seconds, and `.returncode` (`None` until
completion). `background.get(1)` recovers task 1 even if its variable is gone. The registry, processes and
private combined output belong to this live interpreter, not the transcript. A task can outlast a cell's
time budget, but losing the interpreter (including a timeout **in** a cell) ends the tasks and clears the
registry. There is no background helper in stateless cells. After a raw `os.fork()`, the child has an
empty registry. Calling methods on a task inherited from the parent raises `RuntimeError` in the child.

Freehand adds a note like `[harness] [background 1] exit 0, 12.3s` once per completion, alongside any other notes
before the next model request. No command or output is copied into the note. This does not interrupt the
model or start a new turn: a task finishing while idle is reported at the next turn in the live session.
Resetting the interpreter drops any pending notifications.

```python
finished = background.wait_any(timeout=60)
if finished is not None:
    print(finished.id, finished.returncode)
```

`task.wait(timeout=30)` returns that task's exit code, even on repeat calls. `background.wait_any(timeout=30)`
returns the next completed handle in completion order, skipping tasks already collected by either kind of
wait. It returns immediately with `None` when there are no tasks left to collect. Reading `.returncode` and
automatic completion notes do not collect tasks.

Both waits take a non-negative timeout in seconds (`0` checks immediately) and return `None` on timeout,
leaving the job running. To avoid losing the interpreter, waits also stop about half a second before the
cell deadline. Allow time for any other code and output in the cell: the usual tool timeout still applies.

`task.read()` returns new combined stdout and stderr as a string, up to 16 KiB per call. Call again to
drain more; `""` means no new text is available. `task.tail(lines=20)` previews the last lines (also
limited to 16 KiB, possibly starting mid-line) without moving the read position. Both decode as UTF-8,
replacing invalid data. To avoid unlimited growth, Freehand retains the last 1 MiB per task in memory
and `read()` marks skipped bytes if unread output fell out of that window. Redirect to your own file if
you need the full log. Use unbuffered output if progress seems delayed.

`task.stop()` force-stops just this task's process group and calls `task.wait()` to collect the result
(normally `-9` for SIGKILL). Calling it again, or after normal exit, preserves the original exit code.
Each task uses a small supervisor in a private session. It kills remaining members of the group when
the shell exits or the interpreter is lost, even when idle. Do not daemonize or move processes to other
groups: they can escape this cleanup. For graceful shutdown, use the program's own shutdown mechanism.

```python
server = background("make serve")
if server.wait_for("Listening on port", timeout=60):
    print("ready")
else:
    print(server.tail())
```

`task.wait_for(text, timeout=30)` looks for a non-empty literal UTF-8 string (up to 16 KiB) in retained
and new output, including across writes. It returns `True` on a match (even after a previous read),
`False` on end of output or timeout. The same cell deadline applies. This does not consume output,
collect the task, or stop it. Use `timeout=0` to check only what is already available. A match means
the program printed that text, not that it's still running.

#### What persists

In stateful mode, an exception does **not** roll back earlier statements. The interpreter remembers imports, its
working directory and its environment. Editing a module, including through the Git panel, does not reload it.
If a directory was removed and recreated or imports are stale, `reset: true` starts clean **before** executing the
cell. Use an empty `code` string to just reset. Resetting does not undo file changes.

- A **cell** timeout, interrupt during a cell, or crash discards the worker. A `bash()` timeout alone does not.
  The hard cell deadline still applies to Python code, including `subprocess.run()`, processing large outputs
  and cleanup. A restart, rewind, Undo, Revert or Put back also starts the next cell fresh.
  Python objects are never serialized. If tracked files change while Python
  closes during Undo or a file rewind, Freehand stops before restoring anything. Review those changes and retry.
  Files written after the turn are not automatically treated as part of that turn's edits.
- A browser branch gets a new interpreter; the original live conversation keeps its own. Switching terminal
  sessions (`/fork`, `/new`, `/resume`) closes the old interpreter. Using the same session from another Freehand
  process does not transfer its variables; resyncing the history also discards the old interpreter.
- Stateless cells use the remaining call timeout to flush writes and run exit handlers. Their output includes
  exit handler output, and you can still interrupt the call during shutdown. A stateful interpreter gets one
  second to close; a failed shutdown is recorded in `log/harness.log`. A timeout or cancellation can prevent
  cleanup. Close files explicitly before reading them elsewhere. Processes left behind by a normally exiting
  `bash()` shell can outlive the cell. Closing the worker kills its process group and the groups of its
  `bash()` commands, including those from earlier cells. Processes that change groups can escape cleanup,
  as can commands whose supervisor was stopped or killed.
- Outside `background()`, finish work within the cell: thread output can appear during a later call. A child
  can append to the raw log after completion, but replay stops at the recorded byte count. With `spawn` or
  `forkserver`, use functions from importable modules, not ones defined inside a cell. An `os.fork()` child reaching
  the end of a cell exits without running the parent's cleanup. Flush or close files in the child explicitly.
  Avoid repurposing stdout/stderr file descriptors or replacing standard-library internals. A logging handler
  attached to a stream you explicitly closed stays broken.

#### Permissions and hooks

The worker is a separate process, **not a sandbox**. It has the same user permissions as Bash and inherits
`shell_environment_policy` at startup. In sessions with command hooks, `pre_bash` and `post_bash` see a
shell-quoted `python3 -c …` representation of each cell. Code runs directly in Python. A rejected call does not
run or reset the interpreter. A hook sees the source, not each action within the cell: shell patterns cannot
enforce restrictions on Python operations or subprocesses. See [comparing Python modes](benchmarks.md#python-tool).

### File tools

For new sessions, enable **Settings → General → Commands and network → File tools** or set
`"file_tools": {"enabled": true}` in `~/.freehand/config.json`. This is off by default. It adds three native
file tools alongside Bash, with the same implementation as the Python helpers:

- `write_file` takes `path`, `content` and optional `mode` (`overwrite` by default or `append`). It creates
  missing parent directories.
- `edit_file` takes `path` and an ordered, nonempty `edits` list. Each entry has `old_text`, `new_text` and
  optional `replace_all`. Nonempty old text must match exactly once unless replacing all. All replacements are
  checked in memory before saving once.
- `apply_patch` takes a `patch` string. Use one section per path. An update requires at least one edit hunk.
  Separate hunks with `@@`; the first `@@` in each update is optional. Each hunk must match exactly and uniquely
  in order. Prefix unchanged lines with a space, removed lines with `-` and added lines with `+`.
  `*** Delete File: path` takes no body. For example:

```text
*** Begin Patch
*** Update File: app.py
@@
-timeout = 10
+timeout = 20
*** Add File: notes.txt
+Changed the timeout.
*** End Patch
```

To move a file while editing it, put `*** Move to: new_path` directly after `*** Update File: old_path`.
The destination must not exist. Neither path may appear in another section. The Python helper takes the same
patch string as the native tool:

```python
apply_patch("""*** Begin Patch
*** Update File: app.py
*** Move to: src/app.py
-timeout = 10
+timeout = 20
*** End Patch""")
```

Creating a new file (including a move destination) requires hard link support in the destination directory.
This prevents overwriting a file created by another process after validation. A move publishes the edited file
before removing the source. If removing the source fails, both files remain.
See [Codex tool comparisons](codex-tools.md) for differences from the Codex CLI.

The tools handle regular UTF-8 text files, not symlinks or binary data. They preserve existing permissions,
BOM and LF/CRLF style. New files get the default permissions your umask allows.
All changes are validated before publishing any file.
Replacement is atomic **per file**; a cancellation, conflict or filesystem error can leave earlier files changed.
Existing files are rechecked before replacement or deletion, but these checks cannot lock out concurrent writers.
Avoid editing the same files in another process during a patch. Native calls use the session working directory, run with
your permissions and pass the tool name and shell-quoted JSON arguments to command hooks. Full native
diffs are saved in the session's `log/outputs/`. In Python, hooks see the cell, not individual helper calls.

### Commands, trust and hooks

Freehand has no sandbox: commands run with your account's permissions. See the
[security model](security.md).

| Key | Values | Default | Meaning |
|---|---|---|---|
| `shell_environment_policy` | object | inherit all | subprocess env policy: `inherit` (`all`/`core`/`none`), `ignore_default_excludes` (`false` scrubs `*KEY*`/`*SECRET*`/`*TOKEN*`), `exclude`, `include_only`, `set` |
| `hooks` | `{"<event>": [...]}` | none | user-only lifecycle hooks (`on_session_start`, `on_session_end`, `pre_bash`, `post_bash`, `post_turn`); non-zero `pre_bash` blocks the command |
| `model_catalog_url` | URL or `null` | `https://models.dev/api.json` | catalog read daily in the background and by `freehand models --sync` for context windows and pricing; `null` disables both |
| `projects` | `{"<path>": "trusted" \| "untrusted"}` | none | your answers to "Do you trust the files in this folder?": whether its `AGENTS.md` and project skills are loaded |

The interactive terminal sends `on_session_end` with the `session` ID and `cwd` it is leaving, before the next
`on_session_start` on a switch and once on normal exit. The saved session can still be resumed. Finishing a turn
does not send this event, and a forced process kill cannot guarantee delivery.

Freehand waits for a hook's own command; processes the hook starts in the background keep running after it exits.
Redirect such a process's output (`cmd > /dev/null 2>&1 &`, or to a log file): otherwise what it prints is kept in a
hidden temporary file until it exits.

See [Trust and permissions](usage.md#trust-and-permissions).

### Interface

| Key | Values | Default | Meaning |
|---|---|---|---|
| `theme` | `dark`, `light`, `auto` | asked of the terminal | written by `/theme`; `auto` asks the terminal at every start |
| `editor_mode` | `emacs`, `vim` | `emacs` | the input's keys; written by `/vim` |
| `mouse` | `true`, `false` | `true` | `false` leaves selection and scrolling to the terminal; written by `/mouse` |
| `show_thinking` | `titles`, `full`, `off` | `titles` | terminal only (`/thinking`); ignored by web/desktop |
| `web_theme` | `dark`, `light`, `system` | `dark` | the colours of `freehand web` and the desktop app |
| `web_projects` | object | none | added and hidden folders and custom [project names](#sidebar-lists) |
| `web_sidebar_limits` | object | 8 per list | recent [sidebar lists](#sidebar-lists) on web and desktop |
| `context_bar` | `line`, `wide`, `block` | `wide` | the shape of the context bar in the footer |
| `notify` | `bell`, `system`, `off` | varies by interface | see below |
| `session_titles` | `auto`, `off` | `auto` | `auto` names a session after its first exchange, with one small call to its model (low effort, not counted in its cost); `off` keeps the first line of your first message. A name you give is never replaced |
| `update_check` | `true`, `false` | `true` | terminal checks, notices and [updates](usage.md#updates) |
| `auto_update` | `true`, `false` | `true` | eligible pip, uv tool, pipx, `install.sh`; `false` for notices only |
| `status_line` | `{"command": "...", "timeout_s": 5, "refresh_s": 30}` | none | user-only shell command whose first stdout line is shown above the footer (ANSI colors kept, clipped to terminal width); runs in the background at session start, after each turn, on `/model` and `/effort`, and every `refresh_s` seconds while idle. `footer_command` is accepted as an alias |

With `notify` unset, the desktop app shows reply cards, the browser does not request notifications, and the
terminal rings a bell for turns longer than 30 seconds. Setting `bell` keeps only the terminal bell; `off` silences
all three. `system` enables reply notifications and uses a macOS notification instead of the terminal bell on Mac.
The Dock and taskbar count is independent of `notify`.

Set `refresh_s` to a positive number to refresh periodically while idle (minimum 1 second). Omit it or set it to
zero to refresh only on events.

The command receives a JSON object on stdin: `session`, `cwd`, `model`, `provider`, `effort`,
`last_context_tokens`, `context_window`, `input_tokens`, `output_tokens`, `cost_usd`, `elapsed_s` and
`status` (the session's turn status). It is close to the status-line input of Claude Code and Copilot CLI,
so their status-line commands work with a small adapter. A non-zero exit, a timeout or empty output shows
nothing and never fails a turn. Like `hooks`, it is read from your own `config.json` only, never from a
repository, and the model never sees its output.

The `status_line` in a **session's** `config.json` is a different setting. It controls a note to the model
between calls with the turn number, context size, token counts, cost, elapsed time and feedback after a trim.
With `null` or no setting, the note is off for `gpt-6.3-astra` on the Responses API outside Persistent mode
and on otherwise. Set it to `true` or `false` in that session to override the default. This does not affect
your display, usage accounting, logs or Claude's rewind reminders.

### Sidebar lists

In the web and desktop sidebar, choose **Rename…** from a project's menu or focus the project and press F2.
Press Enter to save, Escape to cancel, or clear the name to restore the folder label. Search accepts both the
custom name and the folder name. `web_projects.names` maps absolute folder paths to display names; renaming
never moves a folder or changes where a conversation runs. `added` and `hidden` remain lists of folder paths.

`web_sidebar_limits` controls how many recent items the sidebar shows before **View all**:

| Key | Default | List |
|---|---|---|
| `conversations` | 8 | Conversations without a project |
| `sessions` | 8 | Sessions in each expanded project |
| `projects` | 8 | Projects |

Each key accepts an integer from 1 to 60. A missing or invalid value falls back to 8 for that list only.
For example, `"web_sidebar_limits": {"sessions": 12}` leaves both other lists at 8. Reload the page or reopen
the desktop app after editing. The separate **Pinned** section, **View all** and search are not limited by
these settings. An active item outside the recent list replaces the last row rather than adding one.

## A session's own `config.json`

Each session directory has a `config.json` with the settings it runs with, copied from the above when it is
created. Its keys, with one line each, are under `_doc` in `DEFAULT_CONFIG`
([`runtime/agent.py`](../src/freehand/runtime/agent.py)): among them `max_turns`, `max_cost_usd`,
`pricing_per_token`, `context_window`, `tool_output_max_chars` and `writable_roots`. Edit it between runs to change
one session only.

`max_turns` limits agent loop iterations per run or user message, not across the whole session. Headless sessions
(default `1000`) get a fresh budget on each resume; interactive sessions default to `null` (no cap). Session turn
numbers and usage totals remain cumulative. `max_cost_usd` still limits the total cost of the session.

## Environment variables

| Variable | Meaning |
|---|---|
| `FREEHAND_HOME` | where all of the above lives, instead of `~/.freehand` |
| `FREEHAND_NO_UPDATE_CHECK` | set to `1`: no check, notice or automatic install |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | API keys; any other name can be set with `api_key_env` |
| `VISUAL`, `EDITOR` | the editor `/context` and Ctrl-G open |
| `FREEHAND_INSTALL_SPEC` | for `install.sh`: what to install instead of the GitHub source, such as a local checkout |

An entry of `mcp_servers` is `{"command": "...", "args": [...], "env": {...}}` for a server started as a process,
or `{"url": "...", "headers": {...}}` for one over HTTP. `${NAME}` in `env` and `headers` values is read from the
environment at each call.

## There is no project configuration

A repository cannot change Freehand's settings: a file in it could point requests (and your key) at another
server, add a hook, or add an MCP server. What a repository can give the model is instructions
(`AGENTS.md`) and skills, and only in a folder you trust.
