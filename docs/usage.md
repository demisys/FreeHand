# Usage

## Commands

```bash
freehand login            # Continue with ChatGPT: requests count toward your ChatGPT plan (Plus or Pro)
freehand login anthropic  # or save an API key instead (also: login openai); it is asked for, never an argument
freehand status           # which credentials are there
cd your/project
freehand                  # interactive session in this directory
freehand -c               # continue the last session here (--resume to pick one)
freehand -p "fix the failing test"   # headless: activity on stderr, the final summary on stdout
freehand -p "..." --json  # headless with one JSON event per line on stdout
freehand -c -p "and now the tests"   # headless: the next message of the last session here (--resume ID for another)
git diff | freehand -p -  # headless: the task is read from standard input
freehand check            # a few small live requests that confirm the sign-in works end to end
freehand --provider anthropic        # Claude through the Anthropic API (ANTHROPIC_API_KEY)
freehand --provider openai-chat --api-base https://openrouter.ai/api/v1 --model <id> --api-key-env OPENROUTER_API_KEY
freehand models           # the models you can use, of every saved connection (--provider: all of one provider's)
freehand skills           # the skills a session here is told about
freehand acp              # ACP v1 over stdio for editors and other clients (see acp.md)
freehand web              # the same sessions in a browser window (see below)
freehand mcp              # MCP servers: list, add (--persistent for long-lived stdio), remove (see below)
freehand sessions         # list (--all), `sessions export <id> [-o page.html]`, `sessions rm <id>`
freehand trace <id>       # model calls, failed attempts and context edits (default: latest session here)
freehand stats            # token use over the last 7 days, next to Codex and Claude Code from their local logs
freehand doctor           # offline environment and security self-check (no API calls)
freehand gc               # reclaim disk space under ~/.freehand (--days 30, --dry-run)
freehand update           # upgrade with whichever tool installed Freehand
```

Without a ChatGPT sign-in, the OpenAI API key is used: `OPENAI_API_KEY`, or the one saved with
`freehand login openai`. With nothing to sign in with, an interactive session opens on the choices (continue with
ChatGPT, paste an OpenAI or an Anthropic API key, or how to set up a gateway or a local server) and sends nothing
until one is there; a pasted key is typed unseen and kept in `~/.freehand/auth.json` only. `/login` brings the same
list back at any time.

To compare estimated API costs by tool and model, run `freehand stats --by-model --days 7`. The report counts
whole sessions and log files updated in that period. It uses recorded Freehand costs when available and otherwise
estimates costs from token totals at standard rates. `+ unpriced` means some usage has no known price.

## Providers

| Provider | Flag | Credentials |
|---|---|---|
| OpenAI Responses (default) | none | `freehand login` (ChatGPT plan), `freehand login openai` or `OPENAI_API_KEY` |
| Anthropic Messages | `--provider anthropic` | `freehand login anthropic` or `ANTHROPIC_API_KEY` |
| Claude subscription (experimental) | `--provider claude` | Claude Code's sign-in; `freehand login claude` checks it |
| OpenAI-compatible Chat Completions | `--provider openai-chat --api-base <url> --model <id> --api-key-env <VAR>` | the variable you name, or `freehand login --key-env <VAR>` |

A Claude subscription is used through the Claude Code installed on your computer: [claude.md](claude.md).

Choose a frontier model, such as GPT-6-astra, Claude Opus 5.5 or Gemini 4 Carbon. Freehand leaves the decisions to the
model; with lower-tier models (GPT-6 Sol, Claude Sonnet 5.5, DeepSeek V4.1 Flash) the paper found each model's
first-party harness scoring higher.

`"provider": "anthropic"` in `~/.freehand/config.json` makes a provider the default, and so does
`freehand login anthropic --default`. The first credential you add decides it by itself. A saved key is kept in
`~/.freehand/auth.json`, which only your account can read; a key in the environment is passed on to commands.
Every setting is in [config.md](config.md).

## In a session

The conversation scrolls up: your messages, the model's replies as rendered Markdown, a run of commands as one line
("Read 2 files, ran 3 shell commands"), and a line whenever the model edits its own context. A command that failed
stays under that line with how it ended and the end of its output; Ctrl-O shows every command with all of its output.
While the model works, a line above the input names the command that is running and for how long. Below sit the
input and a footer with the model, context use and cost.

| Key | What it does |
|---|---|
| Enter | send; while the model works, the message is delivered at its next step |
| ↑, ↓ | go through what you sent; past the newest, back to what you were typing |
| ↑ on an empty input, while the model works | take back the last queued message before the model reads it; an answer goes back to its question |
| F2 | answer a pending question without losing your draft; ↑/↓ choose or type, ←/→ or Tab change question, Enter next or send, F3 skips, Esc returns |
| Ctrl-R | search what you sent (also while the model works); the pick goes in the input |
| Ctrl-F | find words in the conversation: Enter or `n` older, `N` newer, Esc closes |
| Alt-↑, Alt-↓ (Ctrl-↑, Ctrl-↓) | go to your previous or next message in the conversation |
| End | back to the newest, after scrolling |
| Alt-P | switch model |
| Ctrl-L | draw the screen again |
| Alt+Enter, Ctrl-J | new line (Shift+Enter too, in terminals that tell it apart) |
| Ctrl-G, Ctrl-X Ctrl-E | write the message in `$VISUAL` or `$EDITOR`; what is saved comes back to send |
| Ctrl-Z | suspend to the shell; `fg` brings it back |
| Esc, Ctrl-C | stop the turn (the model call and the running command); the model keeps what it had written |
| Esc Esc | clear the input (↑ brings it back), or rewind to before one of your messages |
| Ctrl-V | paste an image (or drag an image file in) |
| Ctrl-O | show the commands' output in full (a running one as it comes), and fold it again |
| PgUp, PgDn | scroll the conversation |
| Ctrl-D | quit; the conversation stays in the terminal's scrollback (while the model works, a second Ctrl-D) |
| `?` | list the shortcuts |

Type `/` for commands and `@` for files (the model reads a file itself if it wants to). A long paste is shown
collapsed. Start a line with `!` to run a command yourself and share its output with the model; `!!` runs it without
sharing.

| Command | What it does |
|---|---|
| `/model`, `/effort`, `/thinking`, `/theme`, `/resume` | arrow-key pickers; `/model` also takes a name it does not list |
| `/theme auto` | follow terminal appearance where supported; run again to recheck the background |
| `/resume` keys | Ctrl-A every folder's sessions, Ctrl-R rename, Ctrl-D delete (to `~/.freehand/trash`) |
| `/init`, `/review` | ask the model to write an AGENTS.md for this repository, or to review the uncommitted changes |
| `/compact [focus]` | ask the model to shorten its context for the next turn, optionally saying what to keep |
| `/context` | open the model's editable transcript in `$EDITOR` |
| `/skills` | the skills this folder's sessions are told about |
| `/add-dir` | add a folder to this project's `@` file completion (optional path argument) |
| `/remove-dir` | remove an additional folder from this project's `@` file completion (optional path argument) |
| `/diff` | what the files changed since your last message (`/diff all`: the whole session; `/diff PATH` for one) |
| `/undo` | restore the files to before one of your messages, one turn at a time |
| `/copy` | copy the model's last reply as Markdown; `/copy N` the Nth from the end, `/copy code` a code block |
| `/fork` (or `/branch`) | go on in a copy of this session; it stays as it was (`--resume ID --fork` from the shell) |
| `/vim` | vim keys in the input, or the usual ones again (`editor_mode` in config) |
| `/mouse` | leave selection and scrolling to the terminal, or take them back (`mouse` in config) |
| `/export` | save the session as a self-contained web page |
| `/status`, `/usage` | model, credentials, context, token use, MCP servers and skills |
| `/new` (or `/clear`), `/rename` | start a fresh session (in the same folder, as trusted as this one), name this one |
| `/mcp` | your MCP servers; pick one to list its tools (`/mcp NAME`) |
| `/login` | continue with ChatGPT or paste an API key (typed unseen) |
| `/logout` | remove the ChatGPT sign-in or a saved key; asks which when there are several |
| `/help`, `/quit` (or `/exit`) | commands by group and the keys; leave |

Additional folders are saved in your local Freehand settings for the selected project. The `@` picker inserts
absolute paths for their files. Other projects have their own lists; the working directory and file preview and
undo boundaries stay the same. In web and desktop, the project picker's **Additional folders…** menu also manages
these folders.

With `auto`, supported terminals notify Freehand when their appearance changes. Other terminals are detected at
startup; run `/theme auto` again to request a fresh background reading. Explicit `light` and `dark` selections stay
fixed. If the terminal does not answer a fresh query, the current palette stays in use.

A word after `/` that is no command is not sent to the model: Freehand says so and offers the closest one.

A turn longer than 30 seconds rings the terminal bell when it ends; set `"notify": "system"` (macOS notification) or
`"off"` in `~/.freehand/config.json`.

## What the model is given

The first message of a session carries the environment (cwd, OS, shell, date, git root), your own
`~/.freehand/AGENTS.md` if you keep one, every `AGENTS.md` from the repository root down to the current directory
(`CLAUDE.md` where a directory has no `AGENTS.md`), and one line per skill. The system prompt is
[`src/freehand/prompt.md`](../src/freehand/prompt.md): seven lines.

## Skills

A skill is a directory with a `SKILL.md` that opens with its name and description (the
[Agent Skills](https://agentskills.io) format):

```markdown
---
name: release
description: Cut a release: bump the version, tag, build, publish.
---
1. ...
```

The default profile looks in `~/.agents/skills/` (shared, read-only in Settings), then `~/.freehand/skills/`.
If you set `FREEHAND_HOME` to a different directory, only `$FREEHAND_HOME/skills/` supplies personal skills.
In a trusted folder Freehand also checks `.agents/skills/` and `.freehand/skills/` in the repository root and
then the current directory. A later skill with the same name wins. Your home directory is not a project override.

`freehand skills` (or `/skills`) lists available skills. `/NAME` asks the model to use one. Normally the model
sees the name, description and path and reads the file when a task matches. Set `disable-model-invocation: true`
in the header to keep a skill manual-only. If a header starts with `---` but does not close within 64 KiB,
Freehand also keeps the skill manual-only.

### Your own commands

A Markdown file in `~/.freehand/commands/` (and, in a folder you trust, in `.freehand/commands/` of the repository)
defines a command in the terminal, browser and [ACP](acp.md): `/fix-issue 42` sends the text of `fix-issue.md`,
with `42` put in at `$ARGUMENTS` (or after the text). A `description:` between `---` lines at the top is shown in
the `/` menu. A command file or skill cannot replace a reserved command such as `/compact`.

## MCP servers

MCP servers are reached through Bash, not added as model tools. This also applies when Python is enabled.

```bash
freehand mcp add files -- npx -y @modelcontextprotocol/server-filesystem ~/notes   # a server started as a process
freehand mcp add docs --url https://example.com/mcp --header 'Authorization=Bearer ${DOCS_TOKEN}'   # one over HTTP
freehand mcp                      # list them; `freehand mcp remove NAME` removes one
freehand mcp tools files          # a server's tools, one line each
freehand mcp tools files read_file   # one tool with its description and input schema
freehand mcp call files read_file '{"path": "todo.md"}'
```

Servers are kept under `mcp_servers` in `~/.freehand/config.json`. `${NAME}` in `--env` and `--header` values is
read from the environment at each call, so a token does not have to be in the file.

A server that asks for OAuth (it answers `401` with a `WWW-Authenticate: Bearer resource_metadata=...` header) needs no
header and no setup. Add it by its URL; the first call that gets the `401` opens your browser to sign in, and from then
on Freehand keeps the sign-in going by itself:

```bash
freehand mcp add docs --url https://example.com/mcp
freehand mcp tools docs           # first call: the browser opens (the link is printed too), then the tools are listed
freehand mcp login docs           # the same sign-in on request, e.g. to switch accounts; `logout` forgets it
```

Freehand finds the server's authorization server (RFC 9728 and RFC 8414), registers a client there (RFC 7591), and
signs in with the authorization code flow and PKCE through a loopback address. The tokens are kept in
`~/.freehand/mcp-oauth.json` (readable by your account only) and the access token is sent as `Authorization: Bearer`.
It is renewed from the refresh token before it expires, or once after a `401`, and calls that run at the same time
share one renewal. If the server refuses the refresh token, the next call signs in again. The sign-in link is printed
on standard error, so a command run by the model, or over SSH, shows it. `FREEHAND_MCP_AUTOLOGIN=0` turns the
automatic sign-in off, leaving it to `freehand mcp login`. A server that does not allow registering a client takes
`"oauth": {"client_id": "...", "client_secret": "${NAME}", "scope": "..."}` in its `mcp_servers` entry. An
`Authorization` header of your own, as above, is used instead of a sign-in.

A session whose first message is sent while servers are set up is told their names and the `tools` and `call`
commands, nothing more. The model lists a server's tools when it wants them, so no tool description is in the
context before that, and a session without servers starts as it always did.

A server is started (or connected to) for each call, with your permissions, like any other command. Tools are all
this client asks a server for; a server's own requests (sampling, roots, elicitation) are declined. A repository cannot add servers.

## In a browser, and the desktop app

```bash
freehand web              # opens http://127.0.0.1:<port>/ in your browser; Ctrl-C stops it
freehand web --no-open --port 8123
```

These are the same sessions as in the terminal: one started here continues there with `freehand --resume`, and the
other way round. The page is its own interface, not the terminal's redrawn.
See also the [interface controls guide](web-ui.md) for previews, code wrapping and panel shortcuts:

- **Conversations.** Use `+` beside **Conversations** to start without a project, or choose **No project** from
  **Work in** on the welcome page. The desktop app starts here when it has no saved selection; `freehand web` still
  starts in the folder you launched it from. No directory is created until you start a session. Each new session gets
  `~/.freehand/workspaces/<session-id>/` as its working directory (`$FREEHAND_HOME/workspaces/` with a custom home).
  Its files persist across restarts. These sessions appear directly in **Conversations**, separate from
  **Projects**. The session menu's **Copy working directory** gives you the path. Forks share that directory, just as
  project sessions share a folder; deleting a conversation or running `freehand gc` does not delete these files.
  Remove a workspace yourself when you no longer need it. Commands still run with your permissions, not in a sandbox.
- **Files in replies.** Click a local Markdown link (`[review](output/review.pdf)`) to open a document in its
  default application. Use the `⋯` next to it, or right-click it, for **Show in Finder** (macOS), **Open in Preview**
  (PDFs and images on macOS), **Preview in sidebar**, **Download**, and **Copy path**. Images in replies also
  have the right-click menu. Sidebar previews are read-only, with file tabs and Markdown source/rendered modes.
  Relative paths use that session's working directory, including **No project**; saved conversations work too.
  Paths with spaces can use angle brackets (`[review](<output/review draft.pdf>)`) or URL encoding (`%20`).
  For files outside the working directory, its registered Git worktrees, the session directory and temporary
  directories, a direct absolute path (such as `~/Downloads/report.zip`) offers only **Show in Finder** /
  **Show in folder** and **Copy path**. Preview, download and opening in an app stay within those directories.
  Scripts, executables and unknown file types cannot be launched from a reply. Downloads are limited to 100 MB.
  Native actions run on the machine hosting Freehand, even in a browser.
- **The conversation.** Your messages, the model's replies as Markdown, and between them the model's work: what
  it thought, as quieter text (`show_thinking` makes that one line each to open, or hides it), and each run of
  commands as one line ("Ran 6 commands · 1 failed") that opens to the commands and their output as it comes.
  Where the model edited its own context, a rule crosses the conversation and says by how much; while a command
  that names the transcript runs, the rule says "The model is editing its context".
  While the model works, the line above the input says so ("Thinking", "Working", "Writing") and the input's
  edge breathes. When the turn is over, all of that folds into one line above the answer ("Worked for 2m 10s ·
  14 commands"), which opens again on a click.
- **What changed.** A chip in the header says how many files changed since your last message (since the one before
  it after an undo), even while the model works; it opens the diff, with "Undo these" (the terminal's `/undo`).
  **Split** compares old/new side by side; **Wrap** wraps long lines. Files can fold independently, and live
  refresh keeps the reading position. Panels can be resized by dragging their separators (arrow keys also work).
  Beside a narrow window's conversation the diff takes the sidebar's place; a click beside it closes it.
- **Going back.** Hover one of your messages: "back to here" rewinds the conversation, the files, or both, and
  puts the message back in the input with its images (the terminal's Esc Esc), to change and send again.
- **The model's context.** "Look inside the model's context" in the session's menu (`…`, which also says how full
  the context is and what the session has cost) opens the transcript the model reads and edits, item by item with
  its share of the tokens. It is for looking; nothing there changes it.
- **The input.** `/` lists the commands, `@` finds a file, `!command` runs in your own shell and shares the output
  with your next message (`!!command` does not share), images are pasted, dropped or attached; a text file attached
  or dropped goes with the message as a fenced block. In the desktop app, other files appear as removable cards
  with their name, type, size and an optional native preview; the model receives the local path. Hold Shift while
  dropping to insert an editable path instead. Your own commands (below) are listed after `/`. Enter while the
  model works sends the message to its next step, or, with a GPT-6 model at OpenAI, steers the response it is
  writing (below). Cmd/Ctrl-Enter queues a separate follow-up until the turn finishes; Shift-Enter adds a new line,
  and Esc stops the model. A queued message can be taken back ("take back") until the model reads it;
  an answer to the model's questions goes back to its question, open again as you answered it;
  ones a stop left unsent come back into the input. ↑ and ↓ go through what you sent, as in the terminal. What you
  type stays in the input when you pick a model, switch sessions or reload, and anything that comes back to the
  input (a rewound message, a suggestion) goes before it, never in its place, and Cmd+Z takes it back. A failed
  turn has "Try again", which continues from the last saved step without adding a message. To start the turn
  over instead, use the rewind button under your message. A word after `/` that is no command stays in the input
  to correct; a path such as `/usr/local/bin …` is sent. `!command` says it is running, and Esc stops it. Esc keeps
  what the model had written of its reply, for it to go on from. Math in replies ($…$, $$…$$, \(…\), \[…\]) is
  set as math.
- **Model and effort.** The chip by the send button opens one panel: type to narrow the models (a name the
  service does not list can still be used), ↑ ↓ and Enter pick one, and the reasoning effort is under them. The list
  is fetched when the page opens and kept, so the panel does not wait for a gateway. A model's star (⌘D for the
  highlighted one) keeps it among the favorites; favorites and recent choices are kept in this browser, separately
  from model configuration.
- **Finding things.** ⌘K opens a switcher for sessions (including their contents), projects and existing interface
  actions; the shortcut button beside Settings opens it too. In the desktop app ⌘F finds
  your messages and final replies (⌘G for the next match). Choose **Include agent work** in the search scope
  menu to also find intermediate updates, commands and output. If only the work matches, **Search agent work →**
  switches scopes without retyping. ⇧⌘O starts a new session in a browser, which keeps ⌘N for itself.
- **Settings.** General (how the model's thinking shows, the editor files open in, a notification when a reply is
  ready while you are elsewhere), Appearance (light or dark, type, density, language), Shortcuts, Models (sign in
  with ChatGPT or save an API key), Context, MCP servers (add, check, remove), Skills, Usage, Workspaces, Trash,
  Advanced (the defaults new conversations start with) and About.
- **Projects.** The sidebar lists the folders you have worked in, each with its sessions. `+` beside "Projects"
  adds a folder; `+` beside a project starts a session in it; its menu takes it off the list (the sessions stay,
  and working there again brings it back). "New conversation" starts one in the project you are in.
- **Sessions.** Search (the magnifier, across Conversations and Projects; it finds projects by name too), rename
  (F2, or Enter on the title), pin to the top, archive (off the list; the Conversations or project menu lists them,
  and search still finds them),
  export as a web page or Markdown, delete (the session moves to `~/.freehand/trash/`; nothing is erased). A
  session the terminal or another window is working on shows the work as it happens; what you send meanwhile waits
  in the input. With notifications on, a session that finishes in the background says so, and the tab's title
  starts with ● while one works.

Keys: `⌘N` / `Ctrl+N` new session, `⌘K` search sessions, `⌘B` the sidebar, `⌘/` every key, `⌘,` settings, `F2`
rename.

Not there: editing the transcript by hand (`/context` in the terminal opens it in your editor).

The server listens on 127.0.0.1 only and answers only requests that carry the token in the address it printed (the
page keeps it in this origin's storage, not a cookie). Anyone who has that address while the server runs can run
commands as you, so do not share it, and do not put the port behind a proxy.

The desktop app in [`desktop/`](../desktop/README.md) is a window around this page, with the system's folder dialog,
an application menu, and a mark in the Dock when a turn ends in the background. Its server keeps running when the
app quits, so turns that are running carry on, and the app shows them when it opens again; the server ends by itself
after ten minutes with nothing running and no window open.

## Headless runs

`freehand -p TASK` works on one task and prints the model's summary on stdout; what it does on the way goes to
stderr. The exit status is 0 when the run ended normally, 1 on an error or a reached usage limit, 2 when it could
not start (no credentials, no task) and 130 when interrupted.

- `-p -` reads the task from standard input. Standard input is read only when asked for like this.
- `-c -p TASK` sends TASK as the next message of the most recent session in this directory, and
  `--resume ID -p TASK` of a given one. The session keeps its provider; `--model` and `--effort` apply to this run.
- Nobody is asked whether to trust the folder, so a folder you have not trusted runs without its `AGENTS.md` and
  project skills, and stderr says so when it has them.
- A task or message that is a slash command of the kind that is a message (your own, a trusted project's, a
  skill, `/init`, `/review`) is sent as the text it stands for, as in the terminal. Freehand's own commands
  (`/model`, `/undo`, ...) are interactive only.

With `--json`, stdout carries one JSON object per line instead:

| `type` | Fields | When |
|---|---|---|
| `session` | `schema`, `id`, `path`, `version`, `resumed` | first |
| `model_call` | `turn` | before each request to the model |
| `text`, `reasoning` | `delta` | as the reply or a reasoning summary streams |
| `tool_start` | `name`, `args` | before a tool runs |
| `tool_end` | `name`, `result` | after it |
| `context_edit` | counts before and after, `when` | the model (or you) edited the transcript |
| `compaction_start`, `compaction`, `compaction_failed` | token estimates, archive path or error | optional auto-compaction |
| `retry` | `reason`, `status`, `wait_s`, `attempt` | a failed model call is tried again (its streamed text is sent again) |
| `result` | `status`, `summary`, `session`, `model`, `usage` | last |

An interrupted run ends with `status: interrupted` and exit code 130. For a startup failure after argument
parsing, `result` has `status: error`, `summary` and `error_code` instead of model and usage fields. It includes
`session` only if the stream started with a `session` event. Otherwise `result` is the only event. For example,
`session_not_found` means no session matched, `session_not_unique` means several did, and `session_busy` means
another process is using the session.

`schema` is 1. It goes up when an event changes its meaning or loses a field; new events and new fields do not
change it, so ignore what you do not know.

## Trust and permissions

Freehand has no sandbox and does not ask before a command runs. Every command the model runs, and every MCP server it
calls, does whatever your account can do: read and write any of your files, use the network, push with your git
credentials. That is by design: you draw the boundary around Freehand, not inside it. For a repository or a task
you do not trust, run Freehand in a container or a VM ([container.md](container.md) has a ready setup).

The first interactive start in a folder asks whether you trust it; the answer is kept per repository under `projects`
in `~/.freehand/config.json`. Trust decides one thing: whether the folder's `AGENTS.md` (or `CLAUDE.md`) and its
project skills (`.agents/skills/`, `.freehand/skills/`) go into the first message of a session. A folder you have
not trusted cannot add instructions to the model that way. It does not limit what commands can do.

What still keeps a mistake small:

- **Undo.** `/undo` and rewinding restore the working directory's files from per-turn snapshots (below). They do not
  undo anything outside it, anything a command sent over the network, or a `git push`.
- **Environment.** `shell_environment_policy` in `config.json` keeps variables out of commands, for example
  `{"ignore_default_excludes": false}` to leave out every `*KEY*`, `*SECRET*` and `*TOKEN*` variable
  ([config.md](config.md)).
- **Hooks.** A `pre_bash` hook can refuse a command or a whole [Python cell](config.md#experimental-python-tool).
  It cannot inspect each operation inside the command or cell.

See the [security model](security.md).

## Undo

Before each of your messages the files are snapshotted into a private repository for the folder, shared by its
sessions, in `~/.freehand/snapshots/` (in a git repository it reads the project's own objects instead of copying
them, and never writes to your repository, index or branches); `/undo` restores them, one turn at a time. Files your `.gitignore` excludes are not
snapshotted, nor are files over 1 MB (data, media, archives) or folders that can be made again (`node_modules`,
`.venv`, `venv`, `__pycache__`, tool caches); a file left out once stays out for the session. The snapshot is taken
while the model is first called, so it does not hold the model up; the model's first command waits for it. Undo
is off when the working directory is your home directory.

## Files

| Path | Contents |
|---|---|
| `~/.freehand/auth.json` | credentials (mode 0600): the ChatGPT sign-in and saved API keys |
| `~/.freehand/config.json` | your settings: every key is in [config.md](config.md) |
| `~/.freehand/AGENTS.md` | your own instructions for every session |
| `~/.agents/skills/`, `~/.freehand/skills/` | your skills |
| `~/.freehand/sessions/` | one directory per session: transcript, journal, its list of snapshots |
| `~/.freehand/trace/` | model requests and outcomes, one directory per session |
| `~/.freehand/snapshots/` | one repository per folder worked in, holding the snapshots of all its sessions |
| `~/.freehand/models.json` | cached model list and context windows |

### Diagnosing retries

`freehand trace <id>` lists each attempt, so a failure followed by a successful retry counts as one failed
attempt, not a failed turn. Failed rows show the request size, elapsed time and UTC timestamp. For network
errors, look for a socket error or TLS alert alongside `URLError` or `SSLError`. New traces also show where
an HTTP request failed (connecting, handshake, sending, waiting for headers or reading the response), the TLS
version if negotiated, and WebSocket fallbacks even when the HTTP retry succeeded. Older traces can show the
error code but not the phase. A reset or TLS alert alone does not say which machine caused the failure.

`StreamFailure` means the service returned an error Freehand could read. For example,
`invalid_request_error · Request blocked. · error sequence 3` identifies a rejection, not a broken
connection. The sequence number identifies the event within the response, not the input that caused it.
If the service gives no other reason, Freehand cannot tell what triggered the block.

For a rejection, match `trace #N` in the stop message to row `N` for the UTC time and request size.
The message can also name a rejected parameter (`param`) and include a `request_id` or `response_id`
to give the provider's support team. Trace summary rows omit those fields and arbitrary error text.
The raw trace and `freehand trace <id> --request N` can contain private prompts, files and tool output.
Share the relevant summary rows instead.

## Updates

At the start of an interactive terminal session, at most once a day, Freehand asks PyPI in the background for the
latest release. **New default `install.sh` installations on macOS and Linux update automatically.** Freehand installs
that release's matching GitHub tag in a separate directory, checks `freehand --version`, then switches the launcher
for future sessions. Running sessions keep their version. An installation failure leaves the current launcher in
place. An explicit `freehand update` still installs from GitHub `main`.

**Direct `pip install freehand-ai` installs in writable virtual environments or the Python user site also update
by default.** Freehand downloads the exact release wheel from public PyPI and waits up to a day for CLI sessions
using that installation to exit. pip checks the installation plan offline. If new dependencies are needed or the
installed pip cannot preview the plan, the update is left for `freehand update`. Automatic installs do not upgrade
other packages. pip updates in place; `--rollback` is only for managed script installs. If interrupted, reinstall
with `python -m pip install --force-reinstall freehand-ai` in the same environment.

**Plain `uv tool install freehand-ai` and `pipx install freehand-ai` installations update by default.** After
sessions exit, Freehand confirms the manager still targets this installation and asks it to upgrade that tool to
the exact release. The manager may update dependencies in the tool environment. These are in-place updates without
`--rollback`. If a tool is pinned, its receipt is unrecognized, or the manager cannot confirm the target directory,
use the original manager to update manually.

Set `"auto_update": false` in `~/.freehand/config.json` for notices only, especially if using a private package
index or pinned environment. pip does not record the index or the original version constraint. Older releases need
one manual upgrade to gain this behavior. Shared system packages, Git and local
source installs stay manual. If an update is still available at the next start, the terminal shows:

```
Freehand 0.2.1 is available: freehand update
```

`"update_check": false` or `FREEHAND_NO_UPDATE_CHECK=1` disables checking, notices and automatic installation.
Headless runs (`freehand -p`) and source checkouts never check. A repository cannot change these settings.

For managed installs, `freehand update --rollback` restores the previous launcher offline without changing settings
or conversations. Turn off automatic updates first to stay on that version. Old builds remain in `.freehand-versions`
beside the launcher (normally `~/.local/bin/freehand`); they take disk space but may still be serving running sessions.
`previous` in that directory also launches the previous build directly. These private environments are not managed
by `uv tool upgrade` or `uv tool uninstall`.

## Long commands and the prompt cache

While a command runs, Freehand can refresh the Anthropic prompt cache rather than pay to rewrite the conversation
when its five-minute lifetime ends. By default it repeats the last cached request every 240 seconds from request
start, with `max_tokens: 0`. It never generates a reply or sends refreshes while waiting for you.

Each refresh is a paid request. Reported usage counts toward the session total and is logged as `cache_keepalive`
in `log/journal.jsonl`. Freehand skips refreshes when prices are unknown or the cache has already expired, and
stops refreshing that request on a miss or error. It also stops if the next read would use up the savings or exceed
`max_cost_usd`. Set `cache_keepalive_s` to `0` or `null` to turn it off, or `cache_keepalive_max` to limit refreshes
per command.

## Prices

The cost shown to you and to the model comes from a built-in table of list prices
(`PRICING` in [`runtime/agent.py`](../src/freehand/runtime/agent.py), with the date each block was read). Providers
change prices; when the table is out of date, set `pricing_per_token` in a session's `config.json`. A model the table
does not know shows no cost rather than a wrong one. With a ChatGPT sign-in the figure is what the tokens would cost
at API prices, not what you are charged.

## Steering a running response

A message you send while the model works normally waits for its next step: after the command it is running, before
it is called again. With the GPT-6 family at OpenAI (a ChatGPT sign-in or an OpenAI API key), the interactive
session and the browser instead use the Responses API's WebSocket mode and send the message into the response the
model is writing (`response.steer`). The service lets the model finish the item it is on (a paragraph of its reply,
a thought, a tool call) and continues in a new response that has your message, so the model changes course without
first finishing what it was doing. A response that ends in a command is not continued by the service; your message
then goes with the command's output, as before. `"mid_turn_steering": false` in `config.json` turns this off,
`true` turns it on for a gateway that supports it; headless runs never use it.

### WebSocket continuation

To try it in new sessions, set `"websocket_continuation": true` in `~/.freehand/config.json`. This only applies
where [mid-turn steering](#steering-a-running-response) already uses WebSockets, not in Persistent mode. It does
not switch HTTP requests to WebSockets. The connection closes when Freehand hands control back to you.

This works best with `gpt-6.3-astra`, which omits the temporary status note by default outside Persistent
mode. For other Responses models, set `"status_line": false` in the **session's** `config.json` to let
successive calls extend each other. This is separate from the terminal footer command in your user settings.

After a tool runs, Freehand checks the connection and compares the new request with the last request and reply.
If only new items were added, it sends those items and the previous response ID, not the entire history of
messages, images and tool results. This saves upload bandwidth, **not context space or billed input tokens**.
A changed prefix (including an expired status message), different settings, a steer or a stale connection
requires a fresh full request. If the service explicitly rejects a continuation before generation, Freehand
can send the full request once. An interrupted stream still uses the usual retry limits.

After a temporary connection or upload failure, Freehand falls back to HTTPS. If WebSockets worked before
on this service, the next eligible model call at least five minutes later tries a fresh full WebSocket request.
There are no background probes. HTTPS retries and context summaries never switch transport mid-call.
A failed first connection, an unsupported endpoint or a certificate or protocol error keeps Freehand on HTTPS
until you restart or change services. The usual fallback after exhausting stream retries also stays on HTTPS,
except during a recovery attempt, when Freehand can try again after another five minutes.

If the server advertises a WebSocket message size limit, Freehand compares it with the JSON it would send
(full or delta). A message over that limit goes straight to HTTPS. A server rejection for size (close code
1009) before the response starts has the same effect. With continuation enabled, the five-minute cooldown
applies even if this was the first request: after a trim the history may fit again.

`freehand trace <id>` shows the logical request size and the JSON bytes before compression for each `WS full`
or `WS delta` request, excluding framing and connection overhead. A rejected delta and its full retry share a row.
For a skipped or failed upload, the size marked `planned` is **not** a count of bytes sent. The trace also
shows advertised limits, close codes, cooldowns and recovery attempts. `--request N` and `--verify` always
use the full logical request, not the smaller WebSocket message.

### Upload experiments

These settings in `~/.freehand/config.json` are independent and off by default. They apply to new Responses
sessions. They don't change the transport, what the model sees, or which requests Freehand retries.

- `websocket_fragmentation`: send a large request as **one** WebSocket message in frames of at most 1 MiB each.
  This doesn't reduce upload size or bypass the message limit. Freehand checks the full JSON size before
  compression and splits the resulting payload into frames.
- `websocket_compression`: offer `permessage-deflate` on the WebSocket handshake. If Python lacks `zlib`
  or the server declines, Freehand sends ordinary JSON. With either WebSocket experiment on,
  `freehand trace <id>` shows `WS full` or `WS delta` even without continuation, and a frame count for
  multi-frame uploads. Look for `permessage-deflate` and the compressed payload size, `deflate unavailable`
  (no `zlib`) or `deflate declined`.
- `http_zstd`: compress HTTP request bodies with `Content-Encoding: zstd` only for Responses calls to
  `https://api.openai.com/v1` with a ChatGPT sign-in, including HTTP fallback. This needs Python 3.14+
  with the standard library's `compression.zstd`; otherwise the request stays uncompressed. The trace
  shows the encoding and planned body size on eligible calls. Zstd never applies to WebSocket messages.

### Questions from the model

In the terminal, browser and desktop app the model can call `request_user_input` with up to three questions.
To disable this tool, set [`"request_user_input": false`](config.md#questions-from-the-model).
By default the tool returns immediately so independent work can continue. Answer above the message input, or
press F2 in the terminal. Choose an option or type your own answer; with several questions you can move between
them and change an answer until you send. The reply goes to the model like a steering
message, or starts a new turn if it has already finished. With `wait: true` the tool instead waits for your answer
or an explicit skip. A regular message never counts as an answer. No option is selected on your behalf.

If work later depends on an unanswered request, the model can wait for it by passing its `request_id` and
`wait: true` instead of asking again. While a request is pending, a new call returns the outstanding IDs and
question titles unless the model explicitly adds independent questions with `append: true`. The browser and
desktop app show one question at a time. Use the arrows to move between groups. Sending or skipping applies
only to the current group.

When a turn finishes normally, its unanswered groups expire unless you have selected an option or typed an
answer in that group. Even a partial draft keeps every question in the group. Other groups expire independently.
Expiry sends no reply and never means you agreed or skipped. A blocking request still waits for you.

The browser reports only which groups have drafts, not what you typed. At the end of a turn, Freehand gives
connected windows up to one second to report. A sleeping or disconnected window may miss that check.
Pending questions survive switching conversations or reloading the browser while the same service is running,
but unsubmitted answers do not. Stopping the turn dismisses pending questions.
Questions are not permission checks: commands still run without approval.
Headless runs and ACP clients do not receive this tool.

### Local images in an edited transcript

An explicit image attachment in a user message can point to a local image, for example a `file:///tmp/shot.png`
URL or a path relative to the session's working directory. Freehand reads only regular PNG, JPEG, GIF or WebP
files under the working directory, the session's `images` folder or the system temporary directories. The limit
is 20 MB or a smaller configured `image_max_bytes`. Plain text paths and tool arguments do not attach files.

When Freehand takes up a local attachment, the image is copied to `image-blobs/` in that session. The transcript
keeps a short content reference. Each request sends the saved image, even if the original file later changes or
is deleted. Add the path again to show a newer screenshot. If a local file cannot be used, a text note replaces
only that attachment. Keep `image-blobs/` with the transcript when moving a session; forks copy it automatically.

### Model-directed transcript edits

In the model's transcript, `[tool 35.1]` identifies the first tool call and result from turn 35. The reference
stays the same when earlier items are deleted. It isn't an array index or a provider's call ID. The model can
edit `transcript.json` directly. For tool pairs, the prompt shows how to use the Python tool's predefined
`context` when available. Otherwise it shows the same trim wrapped in a Bash here-document:

```bash
python3 "$FREEHAND_CONTEXT" <<'PY'
context.beginTrim()
context.remove("12.1", "12.2")
context.replace("13-24", "The server rejects a missing filename with HTTP 400.", keep=["18.2", ("21.1", 40, 60)])
context.save()
PY
```

`remove` drops tool pairs. `replace` puts an assistant summary at the last changed pair in selector order.
List selectors chronologically to keep the summary after all the work it describes. Both methods accept
inclusive turn ranges: `"13-24"` selects all saved pairs on those turns, including parallel calls and skipping
gaps from earlier edits. `"25-"` runs through the last saved turn **when staged**, not through subsequent calls
before `save()`. Combine selectors as `context.remove("1-5", "8-9", "10.1")` or
`context.replace(["1-5", "8-9", "10.1"], summary)`. For one turn, use `"10.1"` for the first call or `"10-10"`
for all its calls. A bare `"10"` is rejected before staging. User messages and assistant text stay in place.

Both methods take `keep` exceptions within the selection. Here `18.2` stays intact, including its images.
For `21.1` only lines 40 through 60 remain as a labelled copy in an assistant summary. Count from 1 in
`context.output("21.1")`, the result as shown, not the full log or source file. Copies aren't tool results
and can't be referenced again. Use `keep_images` on `replace` to retain individual images from a changed pair.

Each range must match a saved pair. Do not repeat references or overlap selections, even across staged edits.
`save` checks references and line bounds against the latest transcript before writing. Errors leave the file
unchanged. In stateful Python, a failed save leaves edits pending. Use `context.cancel()` to start over;
`context.beginTrim()` does not clear earlier edits. After a successful save, the next request includes the
usual edit notice, not the successful calls that staged or saved edits. The journal, tool logs and request
trace are not pruned.

`context.inventory()` reads the saved transcript once and returns `(ref, output_chars)` tuples in result order.
The length is `len(context.output(ref))`, not a token count. `context.inventory(preview=40)` adds the first
40 characters of each result as a third element. Staged changes are not reflected until `save()`.

On the OpenAI Responses API, encrypted reasoning depends on the conversation that preceded it. After an edit,
Freehand keeps reasoning only in the unchanged prefix. The prompt asks the model to preserve any important
findings and unfinished work in the remaining conversation or tool summaries before saving. Trimming does not
reset a stateful Python interpreter.

Start each trim with `context.beginTrim()` before any scratch work. In
[stateful Python](config.md#experimental-python-tool), this marks every successful Python cell through `save()`
for removal. It does not mark intervening Bash calls, user messages or failed cells. `context.cancel()` clears
pending edits and stops marking cells without changing the transcript. Resetting the interpreter also discards
unsaved edits. In Bash or stateless Python, stage and save in the same invocation.

A single-cell trim avoids sending scratch output back to the model before the save. When an inventory is useful,
the model can filter it locally to show just the results it needs. Editing recent history leaves more of the
request available for prefix caching, but a matching prefix does not guarantee a cache hit. For older history,
one larger edit can avoid reprocessing the same retained material after several small edits.

### Rewinding with Claude Code

Sessions on a Claude subscription (`"provider": "claude"`) rewind instead of trimming, because Claude Code can only
continue a conversation natively from one of its earlier points. `context.rewind(12, notes, keep=[...])` cuts the
conversation back to the end of turn 12 and goes on from there with the model's notes, verbatim copies of the results
in `keep`, and the current request. It works like an automatic compaction, except that the model decides when to do it
and writes the notes itself, so it is not interrupted in the middle of its work. What stays is still read from the
cache.

For every 100,000 tokens that are added, Freehand asks the model once after a call and once with a new request whether
rewinding would cost less than keeping the history. In long series of independent tasks this made sessions 25 to 30%
cheaper, and 13 to 32% slower on average; where each step builds on the last one, it saved nothing.

The whole conversation stays visible to you, and you can still go back to your earlier messages: the transcript from
before each rewind is kept in `<session>/log/outputs/rewind-*.json`. (Not after a move to an API with another
transcript format, nor to the messages of headless runs.) Set `"context_rewind": false` in
`~/.freehand/config.json` to have new sessions trim like those of the other providers.

### Viewing and trimming images

In a separate tool call, use `context.view("before.png", "after.png")` in Python or inside the same Bash
here-document wrapper shown above. No `beginTrim()` or `save()` is needed. The next request shows labelled
snapshots of the PNG, JPEG, GIF or WebP files, even if the files have since changed. `context.images()` lists
these snapshots by reference and filename, with dimensions when available, without printing their encoded data.

For example, `[image 35.1.2] after.png` is the second image viewed by `[tool 35.1]`. Removing or replacing
`35.1` also removes its images. To drop one image but keep the pair, use `context.remove("35.1.1")` during a
trim. To summarize the pair and retain just the second image:

```python
context.beginTrim()
context.replace("35.1", "The new filter removed the jagged edges.", keep_images=["35.1.2"])
context.save()
```

The retained image still has reference `35.1.2` and can be removed independently later. These operations affect
only images introduced through `context.view()`, not the person's attachments or unmarked images added directly
to `transcript.json`. They do not delete files on disk.

### Optional fixed-threshold context compaction

By default, the model decides what to keep by editing its own transcript. To enable automatic rolling summaries,
open **Settings → Context** in the browser or desktop app: turn on **Summarize automatically**, set where it
starts (a token threshold), and choose how much recent context to keep. Save for new conversations, or for the current conversation and
new defaults. A running turn finishes before the setting changes. Turning it off restores model-managed behavior
for future requests; existing summaries remain. While it is off, a last-resort fallback still summarizes once
if the context would no longer fit the model's window. See [configuration](config.md#optional-context-compaction) for
JSON settings, per-model overrides, archives, token estimates and the information that summaries may lose.
