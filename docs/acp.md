# ACP: Freehand in an editor or another client

`freehand acp` exposes Freehand over the stable [Agent Client Protocol v1](https://agentclientprotocol.com/).
The client starts a local process and exchanges newline-delimited JSON-RPC on stdin/stdout. This is not a network
server. stdout is reserved for the protocol; diagnostics go to stderr.

## Start here

Install Freehand and sign in from a terminal first:

```bash
freehand login                     # or any provider login described in usage.md
command -v freehand                # use this absolute path in your client's configuration
```

The agent uses the same credentials, provider settings and sessions as the terminal and browser interfaces. It does
not require a particular model provider. There is no interactive login over ACP; if credentials are missing, the
prompt fails with instructions to run `freehand login`.

Set defaults through Freehand's normal configuration, or put per-process overrides **before** `acp`:

```bash
freehand --provider openai-chat --api-base http://localhost:8000/v1 --model local-model acp
```

Overrides apply to new sessions, not to global defaults or the configuration of a loaded session. ACP modes are not
exposed in this version. Clients launched outside a terminal may have a different `PATH` and
environment; use an absolute executable path and arrange for any required API-key environment variable to be
inherited. Do not put keys in command-line arguments.

### Zed

In **Agent Settings → External Agents → Add Agent → Add Custom Agent**, add this to your Zed settings, replacing
`/absolute/path/to/freehand` with the result of `command -v freehand`:

```json
{
  "agent_servers": {
    "Freehand": {
      "type": "custom",
      "command": "/absolute/path/to/freehand",
      "args": ["acp"],
      "env": {}
    }
  }
}
```

Start a Freehand thread from the Agent Panel. See Zed's
[external-agent documentation](https://zed.dev/docs/ai/external-agents#custom-agents) for its current configuration UI.

### JetBrains AI Assistant

Open AI Chat's agent configuration (`acp.json`) and add a custom agent:

```json
{
  "agent_servers": {
    "Freehand": {
      "command": "/absolute/path/to/freehand",
      "args": ["acp"],
      "env": {}
    }
  }
}
```

Select Freehand in AI Chat. JetBrains can expose its IDE MCP server and user-configured MCP servers to agents; enable
only the ones you intend to use. See the
[JetBrains ACP documentation](https://www.jetbrains.com/help/ai-assistant/acp.html) for the relevant settings.
These snippets follow the clients' documented format; see **Verification** below for what
has actually been tested.

### Browser and other hosts

A host such as Chrome ACP or OpenBot can launch the same command and supply its tools through `mcpServers` in
`session/new` or `session/load`. A browser extension generally needs its own local bridge to start a stdio process;
`freehand acp` is not a WebSocket endpoint and does not itself provide browser-control tools. This is distinct from
`freehand web`, which displays Freehand's own browser interface.

## Supported protocol surface

- `initialize`: negotiates protocol version 1 and declares only implemented capabilities.
- `session/new`: creates a normal Freehand session in an existing absolute `cwd`.
- `session/set_config_option`: when the model supports reasoning effort, `session/new` and `session/load` return
  an `effort` select in `configOptions`. Send `sessionId`, `configId: "effort"` and an advertised `value`. The response
  contains the updated `configOptions`. Changes persist in this session only. During a prompt the selected
  level applies after the turn ends, even if the client cancels it.
  Both also return a `model` select: the models of the session's connection and those of the other saved connections,
  whose name is the option's `description`. Picking one of those moves the session to that connection (see
  [config.md](config.md)); one that cannot sign its requests is refused. When a move picked during a prompt fails after
  it, a `config_option_update` gives the model the session is still on.
- `session/prompt`: streams assistant text, reasoning when provided by the model, tool starts, running command output
  and final tool status. The result reports the turn's stop reason. Invalid or unsupported content is rejected.
  Already-streamed partial text cannot be retracted over ACP, so a notice separates it from the answer of a retry.
  Other retries are silent, because ACP has no transient status for them; a request that finally fails ends the prompt
  with an error.
  The final update of a command that called `context.view()` contains the snapshots as image content, up to 16 MiB per
  message. They are not repeated by `session/load`.
- `available_commands_update`: on `session/new` and `session/load`, Freehand lists `/compact`,
  [skills and Markdown commands](usage.md#skills), `/init` and `/review`. In `session/prompt` or
  `_session/steering`, start the first text block with `/name` and optional arguments, e.g. `/release check tags`.
  Attachments can come before or after that block. Freehand expands the command in place. Only arguments in
  that same text block fill `$ARGUMENTS`; attachments and later text blocks are kept once, outside the template.
  Unknown names and commands preceded by a space are sent literally.
  Freehand reads skills and commands from regular files only. Skill names and command filenames (without `.md`)
  must match `[a-z0-9][a-z0-9_-]{0,39}` after lowercasing. Skills marked `disable-model-invocation: true` are
  still available by name under the same rules: `/verify-fix` is valid, but a skill named `verify.fix` or one
  with more than 40 characters won't appear in the command menu.
- `/compact` is reserved. `initialize` advertises `_meta.compaction.supported: true`. Send a text-only
  `session/prompt` with `/compact` or `/compact keep the test results` between turns. The reply reports the size
  change, not the summary. `session/load` still replays the original messages.
  See [manual compaction](config.md#optional-context-compaction).
- `_session/steering` (extension): when `initialize` returns `_meta.steering.supported: true`, send `sessionId`
  and the same `prompt` blocks to add input without interrupting a running tool. With `acknowledgesDelivery: true`,
  the request stays open until the input joins the conversation (`outcome: "injected"`) or the prompt ends without
  taking it (`outcome: "promptRequired"`). An idle session also returns `"promptRequired"`. Only retry the latter
  as a normal prompt once idle, unless the person cancelled. Keep reading updates while waiting for the receipt.
- `session/cancel`: stops the model request and running command, including an active session MCP request. The original
  prompt resolves as `cancelled` after turn cleanup. A later prompt can continue the session.
- `session/load`: uses an exact Freehand session ID, replays saved messages and tools, and binds the client's current
  MCP servers. The supplied `cwd` must match the saved working directory. History is replayed, not re-executed.

Text, resource links, embedded UTF-8 resources and supported images are accepted. Resource links are passed to the
model as references; the adapter does not fetch arbitrary URLs. Binary resources other than supported images and
audio are not supported. Image handling reuses Freehand's existing PNG/JPEG/GIF/WebP support, with up to eight images
per prompt; the selected model must also support images.

Different sessions can run concurrently in one process. A second prompt in an already-busy session is rejected, not
silently turned into a steering message. One ACP process owns each session's client MCP binding at a time. Closing
the connection cancels active turns and releases its MCP resources; saved history remains on disk.

A busy session returns Freehand error `1001`. Retry after the running turn finishes or the other ACP connection
closes. For Orca, Freehand uses its temporary-error convention (`-32603` with “when the session is idle”) so a
busy session can be reopened rather than replaced. Missing or unopened sessions return `-32002` with `data.sessionId`;
`-32000` means authentication is required.

There is no session-list/fork API, remote transport, v2 preview, client filesystem/terminal delegation, or ACP
permission-request mechanism. Bash and the optional [Python tool](config.md#experimental-python-tool) run locally
and both produce `execute` events. A client must retain the returned ID to load a session; `freehand sessions --all`
also lists the locally saved IDs.

### Live context usage

`session/update` sends a `usage_update` after each ordinary model response, including each step of a tool loop,
before `session/prompt` returns. For example, `params.update` can be:

```json
{
  "sessionUpdate": "usage_update", "used": 213000, "size": 272000,
  "_meta": {"freehand/usage": {
    "kind": "model_call", "turn": 5, "model": "gpt-6.3-astra",
    "capturedAt": 1790000080000, "requestedAt": 1790000060000,
    "cachedTokens": 196000, "cacheWriteTokens": 16000
  }}
}
```

`size` is the context window in tokens. `used` is that request's total input, **including** cache reads and writes,
not a session total. Missing input usage or a missing/nonpositive window suppresses the update. In the optional
`_meta["freehand/usage"]` extension, `turn` is the journal turn and `model` the configured request model, not the
provider's returned alias. `capturedAt` is the observation time and `requestedAt` the successful request's start,
both in Unix milliseconds. For a WebSocket continuation, `requestedAt` is when the accepted steering message was
sent. It is omitted if the continuation cannot be matched to a single accepted message. No expiry is inferred.

Unreported cache counts are omitted; a reported zero stays zero. If Anthropic reports cache counts but omits its
separate uncached input count, those tokens still count toward accounting, but there is no complete context
measurement to send over ACP.

After a successful `/compact` or rolling compaction, `kind` is `compaction`; a transcript edit that reduces the
context is `transcript_edit`. For both, `used` is the post-edit estimate. `tokensBefore` replaces the request and
cache fields. Summary calls, failed compactions and `session/load` replay do not generate usage updates.

### Files changed by Python cells (Freehand extension)

The final `tool_call_update` of a [Python tool](config.md#experimental-python-tool) call can include standard `diff`
blocks alongside the tool output. Each block reports a net change made by `write_file`, `edit_file` or `apply_patch`.
Confirmed writes can be reported even after an error, timeout or Stop. A file restored to its original contents
is left out. Writes through `open()` or a subprocess are not tracked. `session/load` replays the same blocks.

`oldText` and `newText` are excerpts: the changed lines with two lines of context. The block's `_meta["freehand/patch"]`
has the `path` and the same excerpts as a unified `patch` with line numbers. Follow the line counts in each `@@` header
when parsing; changed lines can themselves look like file headers. If `truncated` is true, the patch has only file
headers and the excerpts show identical placeholders:

- `[Diff hidden]`: `hidden` is true. The path is a known credential file or folder, such as `.env`, `auth.json`, `*.pem`
  or `.ssh`, or the file was moved from or to one. `added` and `removed` give line counts when known.
- `[Diff truncated]`: the preview exceeded the size or snapshot budget.

Only the path is checked, never the content: a credential in any other file is shown like the rest of the diff. Hiding
applies to the edit report, not to the Python source or any output the cell explicitly displays.

The update's own `_meta` can include:

- `"freehand/interrupted": true`: the person stopped the cell, with or without edits. The status is `failed`.
- `"freehand/editsTruncated": true`: other files changed too, or may have. At most 128 are listed per cell.

### Command sources (Freehand extension)

Each `AvailableCommand` in `available_commands_update` includes `_meta["freehand/command"]`. Clients can ignore
`_meta`: the standard `name`, `description` and `input` are unchanged. Older Freehand versions omit this extension.
Use `kind`, not the name or description, to identify the command. For example, this `/review` is a skill, even
though its description matches the built-in command:

```json
{
  "name": "review",
  "description": "review the uncommitted changes",
  "input": {"hint": "Optional arguments"},
  "_meta": {
    "freehand/command": {"kind": "skill", "scope": "project", "path": "/work/app/.agents/skills/review/SKILL.md"}
  }
}
```

- `{"kind":"builtin"}` identifies Freehand's own commands, including the reserved `/compact`.
- `{"kind":"file"}` identifies a Markdown command, even when its description is empty.
- Only `kind: "skill"` includes `scope` and `path`. The absolute `path` names the winning `SKILL.md` on the
  **agent host**, preserving any symlinks in the discovered path. It is omitted if the filename cannot be represented
  in UTF-8. `scope` describes where Freehand found it, not the link target: `personal` for `$FREEHAND_HOME/skills`
  (by default `~/.freehand/skills`), `project` for `.agents/skills` or `.freehand/skills` in a trusted repository
  or working directory.

Only the winner is reported. Skills can replace built-ins other than `/compact`, a trusted project's skill can
replace a personal skill, and Markdown commands take precedence over skills. The extension adds no command bodies,
Markdown file paths or hidden alternatives. Each new or loaded session reports a snapshot using the session's trust
choice. Sending a command still looks it up again, so edits after the report can change what runs.

## Session MCP

Clients may supply **stdio** servers (`name`, `command`, `args`, `env`) and **Streamable HTTP** servers (`type: "http"`,
`name`, `url`, `headers`). `env` and `headers` are arrays of `{ "name": "...", "value": "..." }` pairs, including when
empty. HTTP responses can be JSON or SSE; the deprecated standalone SSE transport is not supported. Loopback HTTP
URLs are allowed, so a host can expose local tools without publishing a server on the network.

- Client servers belong only to that session, alongside configured global servers. Duplicate names and collisions
  with global server names are rejected. Names use letters, digits, underscore, dot or hyphen, begin with a letter or
  digit and are at most 128 characters.
- The model sees the server names and uses the existing `freehand mcp tools/call` commands through bash. No MCP schemas
  become model tools. On load, the next prompt refreshes the model-visible list without altering the system prompt.
- Client-provided environment values and HTTP headers are literal, not expanded from `${VARIABLE}` on the agent host.
- Live MCP connections and stdio processes are reused within the session, never shared across sessions. Calls to the
  same server are serialized by rejecting overlapping calls as busy, rather than queueing work after cancellation.
- Credentials and connection specifications stay in memory and private pipes. Only names, removed-name markers and
  a private local socket address are persisted. Transport failures are sanitized, not echoed with their headers or
  URLs. Tool results are still ordinary model input and history: a server that returns a secret exposes that secret.
- Reconnecting requires fresh `mcpServers`; old URLs, environment values and headers are not restored from history.
  Removed, missing and disconnected bindings fail closed rather than falling back to a same-named global server.
  `freehand mcp add/remove` still explicitly edits global configuration.

Limits: 16 MiB per incoming ACP frame, 64 open sessions per process, 64 client MCP servers per session, and a maximum
120-second wait per session MCP call. Output buffering is bounded; a client that stops reading is disconnected
rather than allowed to hold the agent indefinitely. Command output uses the existing controller's display limit.

## Trust and permissions

**ACP is an integration, not a sandbox or approval layer.** Freehand still executes commands with the user's file,
network and credential access, without asking for ACP permission. Do not assume an editor's approval UI protects
these commands. Client-supplied stdio MCP servers execute code as the same user; use only trusted clients and servers.
Session isolation prevents accidental configuration crossover, not access by another process running as you.

Opening an ACP session does not automatically trust its project. Freehand includes project instructions, skills
and Markdown commands only if the project was trusted when the session was created. Loading a session keeps that
choice. Without an explicit trust decision in the loaded configuration, ACP only lists and expands built-in and
personal commands and skills. Run Freehand interactively in the project to make that trust decision.
See [security.md](security.md).

Freehand supports macOS and Linux, and Windows through WSL. In WSL the agent, `cwd`, command paths and loopback MCP
endpoint must be reachable from the same environment; a Windows host's `127.0.0.1` is not necessarily the agent's.
Native Windows execution is not added by this adapter.

## Verification

Offline subprocess tests run the actual `freehand acp` entry point against fake model and MCP servers: streaming,
file writes, cancellation during model wait/stream/commands, restart/load, session MCP isolation, HTTP authentication
and SSE responses, endpoint replacement, malformed input, slow clients and resource cleanup. No real model API or
personal Freehand home is used.

To try usage updates from a checkout with the development environment set up, use this as the client's stdio
command from the repository root. It runs a loopback fake provider and a temporary Freehand home. Start a new
session, send an ordinary prompt, then `/compact`, then another prompt:

```bash
PYTHONPATH=src:tests uv run --offline --no-sync python -c '
import json, os, tempfile
from fakes import FakeResponses, say
with tempfile.TemporaryDirectory() as home:
    os.environ["FREEHAND_HOME"] = home
    from freehand import acp, session
    session.write_settings({"session_titles": "off"})
    plan = json.dumps({"keep": [], "summary": "Checkpoint."})
    srv = FakeResponses([[say("Hello")], [say(plan)], [say("Continued")]])
    try:
        acp.run({"provider": "openai-responses", "api_base": srv.url, "auth": "none",
                 "model": "gpt-6.3-astra", "context_window": 272000})
    finally:
        srv.close()
'
```

For an independent check with the official Python SDK (optional, pinned, not a production dependency):

```bash
uv run --no-sync --with agent-client-protocol==0.8.1 python tests/acp_sdk_smoke.py
```

This exercises initialization, a prompt, tool updates, actual long-command cancellation, process restart, history
load and another prompt. It does not skip cancellation and is not ACP certification.

The initial implementation was verified locally on macOS with these tests and the SDK check. **Interactive Zed,
JetBrains, Chrome ACP/OpenBot and WSL acceptance remain unverified.** Before claiming a particular client works, use
a clean temporary `FREEHAND_HOME` and demo project to check new → edit → running output → stop → load → continue,
plus an actual host-injected tool call where supported. Never capture screenshots from a personal Freehand home.
