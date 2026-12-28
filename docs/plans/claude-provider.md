# Plan: use a Claude subscription in Freehand

Status: **approved** on 2026-12-23, for personal use. All steps are done. Written against
Claude Code 2.1.354.

## Goal

Freehand can run a session on the Claude subscription of the person using it. It does so by running the Claude Code
they installed and signed in to, unmodified. Freehand keeps what makes it Freehand: its own loop, tools, prompt,
editable transcript, terminal, browser and ACP interfaces.

Not part of this plan:

- signing in to Claude from Freehand, or reading, copying or storing Claude credentials;
- calling Anthropic's API with a subscription token;
- Claude Code's own tools, skills, hooks, memory, sub-agents or automatic compaction;
- changing how Freehand trims context with other providers.

## What Anthropic allows

From [Legal and compliance](https://code.claude.com/docs/en/legal-and-compliance), read on 2026-12-23:

- An end user may sign in to the unmodified Claude Code program with their own subscription. A product may run Claude
  Code under the Commercial Terms if the program is unmodified, none of its sign-in methods is removed or restricted,
  and each user pays for their own usage.
- Third-party developers may not offer Claude.ai sign-in in their application, route requests through subscription
  credentials on behalf of their users, or collect, store or pass on those credentials. Sign-in has to go through
  Anthropic's own flow.
- Plan limits assume "ordinary, individual usage of Claude Code and the Agent SDK". Anthropic may enforce this without
  notice.
- "Claude Code" and "Anthropic" may not be part of a product or feature name. Saying that Freehand runs Claude Code is
  fine.

This design is meant to fit the first point, but the page does not describe this case: another program supplying the
prompt, the tools and the interface. Only Anthropic can confirm it. Until it does, this stays an experimental feature
of this fork. Everybody runs it with their own Claude Code and sign-in; nobody may offer their subscription to others
through it.

## How it works

Freehand's loop makes one model call at a time and runs the requested tools itself. Claude Code has its own loop and
calls tools over MCP. The two fit together by **holding the tool calls**:

1. Freehand starts one `claude -p` process per session, with JSON messages on standard input and output. All built-in
   tools are off. Its only MCP server is Freehand's, offering the tools the session has (bash, python, file tools).
2. A model call sends the new user message to that process and streams the reply to the interface.
3. When the reply asks for tools, Claude Code calls Freehand's MCP server. Freehand does not answer yet. It returns the
   reply to its own loop, which runs the tools as with any other provider.
4. The next model call answers the held MCP calls with the results from the transcript, followed by the status line and
   any notes. Claude Code sends them to the model, and the next reply arrives.
5. A reply without tool calls ends the turn. The process stays ready for the next message.

So hooks, snapshots, the journal, steering between calls, `/rewind` and all interfaces see an ordinary provider. The
transcript stays in the Anthropic Messages format, with plain tool names.

The MCP server Claude Code starts is a small relay that connects back to the Freehand process over a Unix socket. The
socket is in a folder that only the user can open, and Freehand accepts one connection.

### Starting and checking

Before the first message, Freehand sends Claude Code's `initialize` request, which makes no model call. It continues
only if the version is supported, the sign-in is the expected kind, and the relay has connected and listed its tools.
Without that check, a relay that fails to start leads to a paid request with no tools.

`ANTHROPIC_API_KEY` and similar variables would make Claude Code bill the API instead of the plan. They are kept from
the process by default, and a setting passes them on for people who want that.

### Edited transcripts

The model, a person, `/rewind` or a trim can change the transcript at any point. Claude Code cannot replace history, but
it can continue from an earlier message. Before each call Freehand compares the transcript with what it has delivered:

| Transcript | What happens |
|---|---|
| Only new items at the end | They are sent. This is the normal case. |
| Changed from some point on | Continue a copy of the session from the last unchanged message; send the rest as text. |
| Changed at the start, or no usable Claude session | Start a new Claude session with the whole history as text. |

The second row processes about as much text again as the same edit does on the direct API, where everything after an
edit is also resent. Two things are lost after the edit point: reasoning, and the native form of the tool calls that
were kept.

A new Claude session is also needed after a change of system prompt or tools, because a continued session keeps its old
prompt. That includes `/fork`: the prompt names the transcript file, and the copy has another path. A change of model or
effort only needs a restart of the process.

`/compact` asks its question in a copy of the session, so that the conversation comes from the prompt cache. The copy
has the same tools, because they are part of what is cached, but no call is run. The conversation's own session never
sees the question. Without a usable session, a new one without tools gets the history as text.

Freehand stores the Claude session ID and the message positions in the session's `.state/` folder. It never reads or
writes Claude Code's own session files.

### When something goes wrong

- **Interrupted by the user:** the process is ended, and the next message continues from the last complete point.
- **Freehand crashes:** the relay notices and ends Claude Code. Otherwise Claude Code reports a failed tool to the model
  and carries on alone, using up the plan.
- **Plan limit reached:** the turn ends with the time the limit resets. Freehand does not retry.
- **Overloaded or network trouble:** Claude Code retries first; Freehand shows that and does not multiply the retries.
- **Context full, signed out, Claude Code missing or too old:** a message that says what to do.

## What the model sees

AGENTS.md asks for approval of anything the model sees. For this provider only:

1. `prompt.md` with the slots filled as for the Anthropic API, plus the existing paragraph saying that an edit
   discards reasoning (now used only for the Responses API), because that is also true here. Changed on 2026-12-23,
   after a review with the user: the first paragraph is left out, tools have the names Claude Code gives them, and the
   text says that everything from an edit onward is sent again as text. The first message leaves out the folder, system
   and date, which Claude Code tells the model itself. The transcript keeps them for other providers.
2. Added by Claude Code, not removable: a line saying it is a Claude agent built on the Agent SDK, a short environment
   description (folder, system, date, model, a few safety notes) and a placeholder tool. Tools are called
   `mcp__freehand__bash` and so on. When signed in, it also gives the model the account's email address, with the
   request to keep it private. A tool result without output says so, an image comes with the path of a copy, and
   an image over 2,000 pixels wide or high is scaled down, with a note of the scale. After an output limit or a dropped
   connection, Claude Code tells the model what happened and lets it go on. It would also do so after a safety stop, but
   Freehand ends the turn there, as with every provider.
3. New text before history that is sent again as text, whether after an edit, a stop or in a new Claude session:
   > [harness] Earlier part of this conversation, oldest first, shown as text. The tool calls in it have already run;
   > make new ones with the tool, not in this format. If its latest user request is unfinished, continue with it.

   The last sentence is left out if a new message follows. `/compact` and other side requests get only the part up to
   "already run".
4. New text before a user message that arrives between tool calls, because it has to travel with a tool result:
   > [harness] The user sent this message while you were working:

5. Since step 6 (decided by the user on 2026-12-25), `context.rewind()` instead of the trim functions: `REWIND_GUIDE`
   in `context_edit.py` replaces what `prompt.md` says about editing the transcript, and Freehand asks about rewinding
   once for every further 100,000 tokens, after a call and with a new request (`REWIND_QUESTIONS`). The costs in the
   guide follow the prices of the model. With `"context_rewind": false`, the text of point 1 about trimming applies.
   One sentence was added on 2026-12-25: to keep earlier notes, name a turn after them and write only what is new.

## Steps

Each step ends with passing tests, its review, and a commit on the feature branch.

### 1. Run Claude Code and hold its tool calls

New `runtime/claude.py` (process, messages, checks before the first call) and `runtime/claude_relay.py`. Standard
library only, Python 3.9. Not connected to the agent yet.

- Finds `claude` on PATH and in its usual install folders. The oldest supported version is the tested one.
- Returns a reply when it ends in tool calls or ends the turn, including replies that Claude Code continues by itself
  after the output limit. Parallel calls are answered in the order Claude Code asks for them.
- Holds calls without a time limit. Results arrive complete up to 500,000 characters, the most Claude Code allows
  before it puts them in a file (Freehand cuts at 40,000 by default). Images are passed on; Claude Code scales large
  ones.
- Leaves no process behind after closing, cancelling, or a crash of Freehand or the relay. No further request is made
  after a crash of Freehand. If only the relay is killed, Freehand stops Claude Code before its next request in practice
  (12 of 12 tries), but cannot guarantee it.
- Never logs or stores the account details Claude Code reports.
- Tests: a scripted stand-in for `claude` in the normal suite. The same scenarios run with the real program against a
  local fake API, with a fake key and an empty home folder, when `FREEHAND_TEST_CLAUDE` is its path.

Review: `deep-review`.

### 2. Add the provider

`Claude` in `runtime/providers.py`, based on `Anthropic`, plus the comparison and continuation described above.

- Every row of the table under "Edited transcripts" works in the middle of a turn and between turns, and after Freehand
  restarts. An edit that splits a group of parallel calls goes back to before the group. Removing only reasoning is not
  an edit.
- `/rewind`, `/fork`, `/model` to and from other providers, manual `/compact` (a separate process) and two
  windows on one session behave as they do with the Anthropic API.
- A message starting with `/` reaches the model instead of running a Claude Code command.
- Unsupported settings (`api_base`, gateway, `request_extra`) give a clear error, as with Copilot.
- Places that check for the provider name `anthropic` to mean the transcript format use one shared property instead.
- Tests: the provider conformance tests; edits at every kind of position; the contract test extended with continuation.

Review: `deep-review`.

### 3. Try it for real, then decide whether to go on

Runs the 28-report task of `scripts/benchmark-rewind.py` twice through Freehand, on the subscription, with Freehand's
prompt and trimming. The prototype ran the same task with Claude Code on its own and the same Python tool. Its averages
of two runs, at list prices: $5.86 with rewinding, $6.65 without, $8.13 with Claude Code's automatic compaction.

Go on if the hidden tests pass as often as before, the cache is reused between calls, no requests are made beyond
Freehand's model calls (except after an output limit), and a run costs no more than with compaction. Otherwise stop
and report.

Result (2026-12-23, Claude Code 2.1.357, `--run freehand`): the conditions are met.

| | Run 1 | Run 2 |
|---|---|---|
| Hidden tests and recall questions passed | 31 of 31 | 31 of 31 |
| Cost at list prices | $6.41 | $6.68 |
| Input read from the cache | 98.2% | 97.7% |
| Model calls / requests | 95 / 95 | 100 / 101 |
| Trims | 0 | 1 (66,000 to 17,000 tokens) |
| Context at the end | 284,169 | 287,414 |

The one extra request was a retry by Claude Code after a lost connection; Freehand counted it. The runs cost less than
with compaction and about as much as without any context management, because Claude hardly trimmed. Rewinding was
cheaper on average, which is the question of step 6.

Review: `code-review-sonnet high` for changes to the benchmark script. **Needs the user:** the decision.

### 4. Connection, command line and accounting

- `--provider claude`, shown as "Claude subscription", described as "runs the Claude Code installed on this computer".
- `freehand login claude` only checks the sign-in and otherwise says to run `claude`. There is no logout command; the
  sign-in belongs to Claude Code. `models` lists what Claude Code offers, without a model call. `check` works.
- Prices for Opus 5.6 and Sonnet 5.6, and the higher price of the one-hour cache Claude Code uses. Costs are labelled as
  estimates at API prices, not a bill.
- Plan usage comes from what Claude Code reports with each reply; Freehand makes no request just to ask. The message for
  a reached limit no longer assumes ChatGPT.
- `freehand stats` does not count these sessions twice (once from Freehand, once from Claude Code's files).

Done on 2026-12-24. Freehand chooses the ID of each Claude Code session and keeps it in `.state/claude-sessions.txt`,
which is how `freehand stats` knows them. Side requests (`/compact`, suggestions, titles) save no session. The last
report of the plan's limits is in `~/.freehand/claude-usage.json`, without account details; `freehand status` shows it.

Review: `deep-review`, because accounting and credentials are shared by all providers.

### 5. Terminal, browser, desktop and ACP

- Selecting the connection, model and effort, sign-in status and plan usage in the terminal and browser interfaces, with
  the Chinese texts the browser interface needs.
- The relay starts from the packaged desktop application (`desktop/bundle_entry.py`).
- Tests: browser tests for the connection page, ACP with the stand-in, the packaged entry point.

Built on 2026-12-24. The effort levels stay Freehand's own table, which matches what Claude Code reports. The browser
starts Claude Code to check its sign-in when Models is opened with the subscription in use, without a model call. A real
PyInstaller build listed the models through the relay; a turn was tested with the packaged entry point and the stand-in.
The user looked at the interfaces and approved them. From that look: `/model`, ACP and `freehand models` also offer the
models of the other saved connections, and `/model` and ACP can move an open session to one of them.

Review: `code-review-sonnet high`. **Needs the user:** how it looks.

### 6. Compare trimming with rewinding (optional, done)

Runs the task from step 3 twice more, with `context.rewind(to, notes, keep)` and its guidance instead of the existing
trim functions, and compares the two. The guidance would also ask for the names of files and functions that are still
needed, because the prototype's notes sometimes lost them. Rewinding is kept, for this provider only, if it is clearly
cheaper without fixing fewer bugs. The result also shows whether Freehand's own trimming should change, which would be
its own plan.

Result (2026-12-24, Claude Code 2.1.358, `--run freehand-rewind`, text approved by the user): not clearly cheaper.

| | Trimming, runs 1 and 2 | Rewinding, runs 1 and 2 |
|---|---|---|
| Hidden tests and recall questions passed | 31 and 31 of 31 | 31 and 30 of 31 |
| Cost at list prices | $6.41, $6.68 | $6.94, $6.00 |
| of it reading from the cache | $3.13, $2.89 | $1.32, $0.95 |
| of it new input | $2.27, $2.71 | $3.97, $3.54 |
| of it output | $1.00, $1.09 | $1.65, $1.51 |
| Trims or rewinds | 0, 1 | 7, 8 |
| Model calls | 95, 100 | 140, 136 |
| Largest context | 284,169, 287,414 | 153,469, 109,356 |
| Time | 590 s, 649 s | 823 s, 688 s |

Every rewind continued from the cache. For the same work, the cuts saved an estimated $3.40 to $3.60 per run, but the
runs with rewinding did more work. Reading code again explains 40 to 45% of the extra cost ($0.82 and $0.69) and writing
more, in about 40% more calls, about as much. About 30% of the output that was cut was read again, 97% of it for a later
report that Claude could not know yet. `keep` was never used. It would have saved little: a copied token costs as much
as one that is read again. The notes lost no names: all recall answers were right.
The missed fix may come from the experiment itself: Claude changed the status line to show
"about N" as Freehand's own had just done after a rewind, and the bugs are planted in Freehand. The two runs also shared
/tmp, where one overwrote or removed a check script of the other, as the runs of step 3 could have.

The user then asked for the same with both offered (2026-12-24, `--run freehand-both`, text approved by the user after
two reviews): Claude used neither, in either run.

| | Both offered, runs 1 and 2 |
|---|---|
| Hidden tests and recall questions passed | 31 and 31 of 31 |
| Cost at list prices | $7.14, $6.51 |
| of it reading from the cache | $3.61, $3.19 |
| of it new input | $2.45, $2.21 |
| of it output | $1.08, $1.12 |
| Trims or rewinds | 0, 0 |
| Model calls | 102, 99 |
| Largest context | 305,837, 277,243 |
| Time | 518 s, 522 s |

So these are runs without context management, and they cost about as much as the others. The requests held the approved
text, and Claude saw the size of its context after every call; its reasoning is not readable, so why it left the
conversation alone is unknown. The text differs from that of the rewind runs in more than the second option: it explains
the costs with an example that pays off only after 80 turns, warns that later requests can need what is discarded, and
ends with "If neither pays off, leave the conversation as it is". The runs cannot tell the effect of these from that of
the choice. Leaving it alone was not the cheapest: one rewind to the start after about half of the reports would have
saved an estimated $1.10 to $1.50 per run, if as much had been read again (21 to 30%) as in the rewind runs.

In run 2, `test_fork_during_control_setup_does_not_keep_the_job_alive` failed in the check of all tests at the end, as
in two earlier runs. The test is unreliable: under load it failed 42 of 150 times with the original code and 46 of 150
with that of the run. Repeated afterwards, all 732 tests pass for both runs.

The user then asked to look for a text that leads Claude to the right choice, with longer tasks (24 and 25 December
2026, about 150 trials, texts reviewed by Astra 6.3 and Fable 5.2). `scripts/benchmark-rewind.py` runs the first two
tasks:

- **Separate requests** (`--bugs FILE --follow-ups`): 84 bug reports, 12 questions about earlier ones, and recall.
  Without edits the context grows to about 800,000 tokens.
- **One request** (`--bugs FILE --queue`): the same reports, which Claude fetches one at a time.
- **Steps that build on each other:** an interpreter for a small language that grows over 46 requests.
- **Made for trimming:** large outputs of which little is needed later.

What decides whether Claude rewinds is being asked at the right time, not the wording of the text. With the text alone
it seldom did, except when the text gave a fixed rule, which it followed in the separate requests (3 of 3 trials) but
only in 2 of 5 with one request. One line from Freehand after every so many added tokens, which says how many were added
and asks whether keeping the history or rewinding costs less, was followed in nearly all trials. In the status line it
covers long requests, and after a new request it comes when the next task is known. Asking every 100,000 tokens cost as
much as every 50,000. The text needs an example of the savings: without it, one trial answered every question with no.

The table compares the current text without a question with the final text (rewinding only) and the question every
100,000 tokens in both places. In the nine trials of its first version, 19 rewinds were refused, because `to` named a
reply without a call or an earlier rewind. The corrected text says what can be named: 2 refused in seven trials.

| | No question | First version | Corrected text |
|---|---|---|---|
| Separate requests: cost | $36.88 | $25.57, $24.56, $24.93 | $25.34, $26.38 |
| after 65 of 101 steps | $18.84, $19.67, $22.63 | $14.26, $14.37, $14.26 | $14.46, $14.49 |
| rewinds, largest context | 0, 773,000 | 15 to 20, 143,000 to 209,000 | 14, 172,000 and 230,000 |
| One request: cost | $21.73, $20.47, $19.16 | $16.06, $13.82, $12.39 | $14.97, $14.14, $16.96 |
| rewinds, largest context | 0 or 1, 496,000 to 644,000 | 6 to 9, 167,000 to 213,000 | 8, 140,000 to 223,000 |
| Steps that build on each other: cost | $8.81, $8.22, $7.84 | $9.16, $8.82, $8.64 | $8.19, $8.94 |
| rewinds, largest context | 0, 230,000 to 256,000 | 2 or 3, 110,000 to 118,000 | 2 or 3, 113,000 and 130,000 |

Rewinding makes the series of independent tasks 25 to 30% cheaper and the interpreter 3 to 7% dearer. Claude makes 20 to
35% more calls. Trials ran in parallel, so their times are rough: 10 to 50% longer with separate requests, about 15%
with one request, about 20% for the interpreter. Three trials with the corrected text were stopped at 56 to 59 steps
when the computer ran low on memory; until then they cost 20% less than those without a question.

The task made for trimming cost $2.31 to $2.54 whether Claude trimmed, rewound or did neither. Trimming has no advantage
in price, and offering both makes the text longer.

Quality: over all long trials, 1.4% of the separate reports failed with three or more rewinds (35 of 2,522) against 0.3%
with fewer (3 of 858); with one request it was 0.3% (5 of 1,764) against 0.1% (1 of 672). In the trials with complete
records, the failed steps were then read: no failed fix traces back to something that a rewind had cut. `withdraw` (8
failures, 3 of them read) and `undolock` are right fixes that the hidden test does not accept. `overtake` (8, 4 of them
read) is the same mistake with and without rewinds. The rest is nearly all `handedback`: the report describes a
duplicate that the planted bug does not cause as described. Some sessions said so and changed nothing, others changed
the behaviour anyway, which the test counts as right. Sessions with more than 480,000 tokens of context did that in 7 of
8 cases, others in 3 of 17; why is unknown. With exact words it was fixed 8 of 8 times in a new session.

The notes were good: no lost instruction, no report done twice or skipped in 138 rewinds of the final trials. Three
weaknesses: one session (with an earlier text) went back behind its last rewind and lost those notes, so it could not
answer for two reports; check scripts that were described but deleted were written again 12 and 17 times in two
sessions; one wrong function name was carried along. `keep` was never used in the final trials with one request or the
interpreter, and nothing was found for which it would have been better.

In hindsight (a model of what each step read, fitted to 17 trials, within 6% of their costs) the best rewinds of the 101
steps cost about $22.60, against $24.40 for the ones Claude made and $24.10 to $24.70 for a fixed rule of 50,000 to
100,000 tokens. They would come twice as often, after about 3 steps, and mostly go back to a recent turn instead of the
start. So better timing can save 7% at most, and about half of that needs to know what comes next. Trims cannot do
better than rewinds: what follows the cut is sent again at the price of reading it again.

Long outputs: 10% of the outputs had more than 20,000 characters and made up 40% of the text; nearly all were source
code that was read on purpose, and Freehand shortens at 40,000. With rewinds they cost $1.40 per session after their
use, of which at most $0.70 could be saved by taking them out one by one, so a reminder in the output is hardly worth
it.

Place of the instructions: 931 tokens in the prompt cost $0.085 in a session with 416 calls, and as part of each
question $0.06 to $0.13. That is 0.3% of the session either way, since reading them 40 times costs as much as writing
them once and the question comes about every 30 calls. A separate reply that only declines costs $0.03 to $0.11, because
it reads the whole context, and taking the question out again saves less than $0.001.

The trials' own checks could read the person's `~/.freehand`. Against the rule of no network, a few ran Freehand's agent
with the saved sign-in: 36 requests in one trial ($12.50 by Freehand's estimate), up to 7 small ones in three others.
More trials reached the service without a sign-in and were refused. The benchmark now gives the cells a Freehand home of
their own.

Where the time goes (measured from the records of the same trials; one call takes 0.4 s, 7.65 s per 1,000 tokens of
output and 0.06 s per 1,000 of new input, which explains 98% of the differences between calls):

| | Without rewinding | With | Difference | of it notes | reading | fixes | tools |
|---|---|---|---|---|---|---|---|
| Separate requests | 2,722 s (one trial) | 3,589 s | +32% | 296 s | 240 s | 97 s | 199 s |
| the 78 steps that four trials without rewinding share | 2,569 s | 3,168 s | +23% | | | | |
| One request | 1,576 s | 1,785 s | +13% | 153 s | 142 s | -164 s | 51 s |
| Steps that build on each other | 1,573 s | 1,890 s | +20% | 83 s | 90 s | 156 s | 36 s |

Thinking hardly differs. The trials that took 50% longer are single ones with long stress tests of their own (one call
of 406 s), mostly for `killed` and `handedback`, which trials without rewinding ran as well. Of the notes, 9 to 36% of
the time went into typing earlier notes again (with one request up to 57%); the session that named a turn after its
earlier notes hardly did so. Per session, 34 calls (141 s) only read what the search before them had found, against 11
(26 s) without rewinding.

Check scripts: about 90 per session with and without rewinding, one for each report, most run in a new process; 11 to
14% of their text repeats earlier ones. None imported the package into the interpreter of the session, which would keep
the old code after a fix. With one request, Claude defined helpers in its first calls (`check(code)`, `show(file, a,
b)`, `g(pattern)`), which lasted through all rewinds and were used up to 237 times each; the same 84 reports then took
65,000 characters of scripts instead of 164,000. With separate requests it hardly defined any. `bash()` was used 2,642
times in 15 trials, 66% with `grep` and 35% with `sed -n`; 16 calls had a problem with quoting.

Two sentences were tried after that, about keeping earlier notes and about keeping helpers (for each kind of task 3
trials with and 3 without them, at the same time, otherwise the same code; means):

| | Separate requests: old text | new | One request: old text | new |
|---|---|---|---|---|
| Time | 3,335 s | 3,368 s | 1,854 s | 1,869 s |
| Cost | $24.06 | $24.94 | $15.25 | $15.27 |
| Writing notes | 226 s | 207 s | 141 s | 91 s |
| of it earlier notes again | 57 s | 32 s | 75 s | 22 s |
| Rewinds that keep the notes of the one before | 7 of 14 | 11 of 16 | 1 of 8 | 6 of 9 |

With one request the notes halve (17,000 to 26,000 characters, against 32,000 to 60,000 in six trials with the old text)
and nothing is lost: the final answers name the right file for 83 or 84 of 84 reports either way. The sentence about
helpers changed nothing: Claude keeps them, or does not, as before. So the user kept the first and had the second taken
out. The whole session does not get faster; what is saved is less than trials differ by themselves. All failures but
three single ones were the report `handedback`, with both texts.

A search that also prints the functions around its matches would hardly help either. Of the calls right after a search,
most also search for something else or read more than those functions: with it, 0.5 to 1 call per session would have
been saved, or 3 to 4 (17 to 20 s) if the searches in them are ignored. There are about 16 to 20 such functions per
search, 33,000 to 45,000 characters. The user dropped the idea.

Shortening the outputs of commands (tokrim, replayed on all past sessions) would hardly help: removing noise saves 1.0%
of the cost of the Freehand sessions and 0.3% of those of Claude Code, since most output is source text read on purpose.

Both reviewers would keep rewinding: Fable on by default for this provider, with a setting to turn it off, Astra as a
setting to turn on. The user decided on 2026-12-25: on by default, without any mention of trimming, so that it acts like
an automatic compaction that the model starts itself. `"context_rewind": false` turns it off. Sessions that only have
bash rewind through `python3 "$FREEHAND_CONTEXT"`; this was not tried with a real model. Each rewind archives the
transcript, so the person can go back to every message.

Review: `deep-review` if it is kept. **Needs the user:** the exact prompt text before the runs, and the decision after.

#### Shorter rewind guides (2026-12-28)

Exploratory, not a change to the default. The previous study's sessions and extra tasks were no longer
available. We used [new trials](../benchmarks.md#rewind-experiments-with-the-claude-provider) with Opus 5.6
at medium effort, the original 28-report queue and a new 46-step interpreter. Prices are USD at one-hour
cache rates. The current and shorter guides used the same 100k reminder. The off control had neither
rewind nor trim guidance. None of the completed controls trimmed or rewound.

**Decision replay.** At four queue reminders and one interpreter reminder, sample one fresh response per
guide, without executing tool calls. All three guides rewound on the four queue examples and continued
on the interpreter example. The four queue replies totalled 5,685 output tokens with the current guide,
4,675 with the short guide and 4,076 with the optional-target guide. The last used the shortcut all four
times, so we chose it for full trials. The expanded benchmark prompt went from 693 to 265 words.
Replaying the histories as text was not free: the 15 samples cost about $12.93 at API rates.

**Incomplete comparison.** A generated queue check exhausted host memory during parallel trials.
We stopped all remaining trials, including the affected one. Of 30 planned, 14 finished, 15 were
interrupted and one never started. Only completed trials are shown. The harness now limits worker and
grader address space and prevents simultaneous runs from the same checkout on Linux. Neither timing
under parallel load nor this small, non-random subset should be used to choose a new default.

| Workload and guide | Runs | Mean USD | Calls | Written tokens | Rewind output | Rewind seconds | Model seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Queue, off | 2 | 4.173 | 62 | 237,855 | 0 | 0 | 274 |
| Queue, current | 2 | 3.805 | 78.5 | 294,366 | 2,109 | 18.4 | 305 |
| Queue, incremental | 2 | 4.142 | 85.5 | 322,851 | 1,527 | 16.1 | 353 |
| Interpreter, off | 4 | 5.044 | 99.25 | 151,244 | 0 | 0 | 954 |
| Interpreter, current | 4 | 4.569 | 103.25 | 151,155 | 1,328 | 11.2 | 859 |

Means exclude the queue debrief. Model time sums journal request latencies; rewind time and output
include failed attempts and are part of task totals. The queue responses finished before the incident.
All six solutions passed the 28 checks and the module tests. One current run's answer-path warning
came from a traceback in the context helper. Incremental cut rewind output by 28% versus current but
did not reduce total output (31,383 vs 31,044 tokens) or writes. Its two runs cost $3.69 and $4.59.
Only one had more than one cut, so the previous-notes shortcut itself was barely exercised.

Some interpreter trials overlapped the incident. No incremental interpreter finished. All eight completed
final implementations passed all 46 groups on regrading. Use the final regrade, not early per-step scores:
the grader now uses the cells' Python, tests invalid arity with `(-)` rather than the later-valid `(+ 1)`,
and no longer assumes `len` is first-class when testing `sort-by`. No feedback was given during the trials.

**Estimator check.** Excluding the debrief, `--rewinds` estimated average savings of $1.10 (current)
and $1.98 (incremental) on the queue. The observed differences from off were $0.37 and $0.03. On the
interpreter the current guide's estimate was $0.43 vs a $0.48 difference. This is not enough to calibrate
a correction. In particular, calls caused by a cut still count as opportunities to save reads. Use the
report to locate costs, not to predict the effect of disabling rewind.

### 7. Documentation and final review

- `docs/claude.md`: setup, what runs where, usage, limits, how to run the contract test.
- Correct "Claude subscriptions cannot be used" in `docs/usage.md` and `session.py`.

Review: `deep-review high` on the whole branch.

Done on 2026-12-25. The review found nothing critical and four problems of medium weight, all fixed: a rewind dropped
the output of a `!command` and stopped requests, a test failed on Python 3.14, and the benchmarks kept the account's
address and left the answers within reach. Claude Code's own copies of the conversations stay when a session is
deleted; `docs/claude.md` says so.

## Risks

- **Terms.** Anthropic could decide that this is not ordinary use. Nothing else in Freehand depends on the provider, so
  it can be removed.
- **Updates to Claude Code.** Continuing from a chosen message is documented for the Agent SDK
  (`resume_session_at`), but the command-line flag behind it is not. The contract test shows when an update breaks
  something. If the flag disappears, the fallback is a new session with the history as text.
- **History as text.** The model may work less well with it than with native tool calls. Steps 3 and 6 measure this.
- **Plan limits.** There are public reports that automated use drains the five-hour limit faster than interactive use.
  Freehand leaves Claude Code's own label for such use in place and does not present itself as another application.
- **Less insight.** Freehand can record what it gave to Claude Code, not the exact request sent to Anthropic.

## Alternatives not chosen

- **The Agent SDK in a separate process**, as with Copilot. It runs the same program and documents the continuation
  option, but adds a dependency and needs a newer Python. It is the way back if the direct route proves fragile.
- **Subscription tokens with Anthropic's API.** Not allowed.
- **A new process with the full history for each model call**, as with Copilot. It would lose the cache, the reasoning
  and the native tool calls every time.
- **Writing edited history into Claude Code's session files.** Their format is private. The SDK can load sessions from
  external storage, but documents that for copying sessions between computers, not for changing them.

## Checked behaviour

Observed with Claude Code 2.1.354 against a local fake API, without an account. The contract test should cover these.

- A held call can arrive before the reply has finished. Parallel calls arrive one at a time, each after the last answer.
- Continuing from a tool result with `--resume ID --resume-session-at MESSAGE --fork-session` sends an identical prefix.
- A continued or copied session ignores a new `--system-prompt-file`.
- If the relay dies, the model is told "Connection closed" and Claude Code makes another request. If only standard input
  closes, it waits for the held call indefinitely.
- If the relay cannot start, `init` reports the server as `failed` and the request goes out without tools.
- MCP calls time out after 30 minutes without progress by default (documented; `CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT=0`
  turns this off). Text results over 50,000 characters go to a file unless the tool declares a larger limit.
- A message whose first or last text starts with `/` can be taken as a command. A leading newline prevents it.
- After an output limit, a safety stop or a dropped connection Claude Code continues by itself, so one Freehand call can
  be several requests. A tool call that arrived whole before any of these still runs.
- It refuses only calls of unknown tools by itself, for example `bash` without its prefix, and calls whose arguments are
  not valid JSON. It reports that only when it gets to them. It does not check arguments against the schema.
- An organization's managed settings still apply. A tool they deny is missing at the first message, which Freehand
  reports. A hook can also refuse a single call. If another call was held before it, that shows only after Freehand has
  run both, and the session ends with an error.
- Where streaming fails, it asks again without it. The reply then comes without stream events.
- Killed right after a tool call starts, its session lacks that message, and continuing from it fails.
- It writes its session file up to 50 ms after it reports a message. Freehand falls back to an earlier position, at most
  three times, and then to a new session.
- `--session-id` also names a copied session, and `--no-session-persistence` works with `--resume` (2.1.358).
- At a plan limit, a `rate_limit_event` with status `rejected` and the limit's type comes before the 429, and the words
  include the reset time. A server that is only busy is reported as `rejected` without a type. The event comes with the
  first reply and when the numbers have changed.
- A copied session keeps the message IDs, and continuing from the last result of a parallel group keeps all of them. A
  session or message that is gone is reported at the start, before any request.
- It adds the content of a file named like `@file` in a message. `CLAUDE_CODE_DISABLE_ATTACHMENTS=1` turns that off;
  images in messages still arrive.
- `CLAUDE_CODE_DISABLE_THINKING=1` turns thinking off; `--thinking disabled` and `MAX_THINKING_TOKENS=0` do not.
- API errors arrive as `api_retry` events and a final `result` with `api_error_status`. Plan usage arrives in
  `rate_limit_event`.

## Decisions

Made on 2026-12-23:

1. **Scope.** The `personal` branch of a public fork. "Personal use" is about the subscription, not the code: see
   [What Anthropic allows](#what-anthropic-allows).
2. **What the model sees.** Fine for the first version; to be reviewed after some use.
3. **Real runs.** The benchmarks in steps 3 and 6 may use the subscription.
4. **Trimming first.** Freehand's existing trimming first; step 6 compares it with rewinding, then we decide.
