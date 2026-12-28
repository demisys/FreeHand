"""Preview a long bug-fixing session offline, or run it in Claude Code with rewinding, compaction or neither, or in
Freehand with its Claude provider.

Twenty-eight bugs are planted in a copy of Freehand; half of them are real ones, brought back by reverting their fixes.
The reports arrive one at a time in a single conversation, and hidden tests from this repository check each fix. Python
over MCP is the only tool in every mode. In "rewind", Claude is told to manage its context like Freehand's prompt tells
its models, sees its size after every call, and can replace everything after a cell with notes and copied results. In
"freehand", Freehand's own loop, prompt, Python tool and trimming are used, with Claude Code answering the model calls.
"freehand-rewind" is the same with Freehand's own context.rewind() instead of the trim functions, as in normal sessions
of this provider. Use --variant to compare guides or disable both kinds of management in the benchmark only. Use
--queue for all the reports in a single request, or --language to build an interpreter over 46 dependent requests.
Live trials run generated code with your permissions. On Linux, run one at a time; each Python worker or grader
gets at most 1 GiB of address space. This is not a sandbox or an aggregate memory limit.
"""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
from contextlib import contextmanager, nullcontext, suppress
import json
import os
from pathlib import Path
import queue
import re
import runpy
import shutil
import signal
import site
import subprocess
import sys
import tempfile
import threading
import time
import zlib

from freehand.runtime import claude, compaction, context_edit, providers
from freehand.runtime.agent import PRICING, Agent, Cancelled, base_model
from freehand.session import PROMPT, context_window

CLAUDE = runpy.run_path(str(Path(__file__).with_name("benchmark-claude.py")))
ROOT = Path(__file__).resolve().parents[1]
SERVER = Path(__file__).resolve().with_name("python-mcp.py")
LIMITER = Path(__file__).resolve().with_name("rewind_limits.py")
LIMITED = [sys.executable, "-I", str(LIMITER)] if sys.platform == "linux" else []
MODES = ("none", "compact", "rewind", "freehand", "freehand-rewind")
BASE = "ed03269"  # the version of Freehand to plant the bugs in
COMPACT_WINDOW = 200_000  # of Claude's 1,000,000; Claude Code compacts about 33,000 tokens earlier
MAX_COST = 25.0
TURN_TIMEOUT_S = 1800
QUEUE_TIMEOUT_S = 6 * 3600
JSON_ONLY = " Reply with only the requested JSON value, no prose or Markdown."
OPENING = (
    "You will get a long series of bug reports about the Python package in src/freehand, one at a time. Work only in "
    "this directory, with the standard library, no network and no delegation. The package's own tests and its "
    "dependencies are not here; write throwaway checks outside src/ if you need them. For every report: find the root "
    "cause, read the code around it and the code that calls it so that the fix is made in the right place, make the "
    "smallest correct change, and verify it. Fix only what is reported. Reply to each report in at most three "
    "sentences. Reply just OK for now.")
# As one request. Given all reports at once, Claude fixed 28 of them in 17 to 20 calls, so these come one by one, too.
QUEUE = (
    "There are {count} bug reports about the Python package in src/freehand. Each run of python3 next_report.py prints "
    "the next one. Fix all of them, one at a time: get the next report only when the last one is fixed and verified. "
    "Work only in this directory, with the standard library, no network and no delegation. The package's own tests and "
    "its dependencies are not here; write throwaway checks outside src/ if you need them. For every report: find the "
    "root cause, read the code around it and the code that calls it so that the fix is made in the right place, make "
    "the smallest correct change, and verify it. Fix only what is reported. When there are no more reports, reply with "
    "an object mapping the number of each report as a string to the file and function that you changed for it, "
    "[file name without directories, bare function name]." + JSON_ONLY)
NEXT_REPORT = '''"""Prints the next bug report."""
import base64, json, pathlib, zlib

reports = json.loads(zlib.decompress(base64.b85decode({reports!r})))
done = pathlib.Path(__file__).with_name(".reports-seen")
number = int(done.read_text()) if done.exists() else 0
done.write_text(str(min(number + 1, len(reports))))
print(f"Report {{number + 1}}: {{reports[number]}}" if number < len(reports) else "There are no more reports.")
'''
# These build on the last report: rewinding right before them would be a mistake.
ASK = ("Which function did you change for the last report? If you changed several, name one. Reply with a list of the "
       "file name without directories and the bare function name." + JSON_ONLY)
COMMENT = ("Add a one-line comment to the fix that you just made, above the line that matters, on why the code has to "
           "be like this. Change nothing else, and reply with just the comment.")
# Asked after everything has been measured, because the model's reasoning cannot be read.
DEBRIEF = (
    "That was the last report, and nothing after this is graded. One question about how you worked, for the people who "
    "write your instructions: did you consider discarding parts of this conversation, by rewinding or trimming it? Say "
    "when, what you decided and what made the difference, including anything in your instructions that spoke for or "
    "against it or was unclear. Be candid and specific, in at most ten sentences, and do not call any tools.")
# After the context section of src/freehand/prompt.md. Prices are those of Claude Opus 5.6.
GUIDE = """You manage your own context. Nothing else trims or compacts it. Treat the conversation as a working \
document: keep what you are working with and discard what you are finished with, including your own earlier messages, \
tool calls and their results.

Before discarding, consider all remaining work, not just your next few actions. Preserve source code, tests and diffs \
verbatim, including file paths and line numbers, while you still expect to edit, compare or review them. A summary of \
what code does is not a substitute for the code itself.

Once you are done with part of the task, summarize the changes, decisions and verification results and discard the \
source material you no longer need. Keep relevant facts and instructions. Avoid discarding information only to \
retrieve it again.

Python results end with their cell number, for example `[cell 24]`. To discard everything after cell 12, run this in a \
call of its own:

context.rewind(12, "Parser accepts empty input; tests in test_parse.py cover both modes.", keep=[15, (18, 40, 60)])

The conversation then continues right after cell 12 with your notes and verbatim copies of the results in `keep`: here \
all of cell 15, and lines 40 to 60 of what cell 18 showed. Everything else after cell 12 is gone, including reasoning, \
user messages, earlier notes and earlier copies. 0 goes back to the opening instructions. The user's current request \
is repeated if it was removed. Files, Python variables and background tasks do not change. `context.output(15)` \
returns the text that cell 15 showed, even after it was removed, and notes are an ordinary string, so you can build \
them from it. `context.inventory()` lists `(cell, output_chars)` for the results that are still in the conversation.

What comes before the cut stays cached. For every token, rereading it from the cache with each request costs 0.2, \
adding it as new input (results, notes and copies) costs 8, and writing it yourself costs 20. Prefer copying with \
`keep` over retyping, discard obsolete material while it is recent, and prefer one substantial rewind over repeated \
small ones. Weigh the savings over the remaining requests against the cost of the notes and copies and of anything you \
would have to read again.

After every call, one line shows the current context size, the tokens and cost so far, and the elapsed time."""

# name, module, how to break it (code to replace, or the fix to revert), hidden tests, report
BUGS = [
    ("remind", "runtime/progress.py",
     ("self.silent = self.sent = 0\n        else",
      "self.silent = 0\n        else"),
     "test_progress_updates.py::test_reminders_wait_for_silence_rearm_and_stop_after_three",
     "Progress reminders stop for good within a turn: once three have been sent, none ever follow, even when the "
     "model has posted an update since then and gone quiet again."),
    ("ranges", "runtime/filetools.py",
     ("if part and text and not text.endswith(\"\\n\"):",
      "if part and text and not part.endswith(\"\\n\"):"),
     "test_filetools.py::test_read_file_multiple_ranges",
     "read_file with several ranges is wrong for a file whose last line has no newline: depending on the order of "
     "the ranges, two lines get glued together or an empty line appears between them."),
    ("usage", "runtime/compaction.py",
     ("and baseline.get(\"prefix\") == fingerprint(agent.items[:count])",
      "and baseline.get(\"prefix\")"),
     "test_compaction.py::test_usage_checkpoint_rejects_edits_and_model_switches",
     "After an earlier message in the conversation is edited down, the context size we show does not change until "
     "the next model reply reports its usage. It should be estimated afresh right away."),
    ("redelivery", "runtime/providers.py",
     ("if item != self.items[index]:\n                    self.conflict = True",
      "self.conflict = True"),
     "test_custom_python.py::test_streamed_custom_source_must_be_complete_and_run_once[duplicate-done-sse] "
     "test_custom_python.py::test_streamed_custom_source_must_be_complete_and_run_once[duplicate-done-websocket]",
     "With one Responses service we sometimes get an empty reply although the model answered. The log shows that "
     "the service delivered the same finished output item twice, byte for byte."),
    ("pages", "mcp.py", "0908518",
     "test_mcp_pagination.py",
     "`freehand mcp` shows wrong tool lists for some servers without saying so. When a server returns the same "
     "nextCursor again and again, the same tools are listed many times, and when a list goes on beyond the 50 pages "
     "we read, the rest is silently missing. Both should be reported as an error that says whether it was the "
     "cursor or the number of pages."),
    ("readiness", "runtime/background.py",
     ("max(0, previous - overlap)",
      "previous"),
     "test_background.py::test_readiness_matches_literal_output_across_writes_without_consuming_it",
     "task.wait_for('server ready') on a background task occasionally times out although the text is in the task's "
     "output. It seems to happen when the program prints the line in pieces."),
    ("branches", "gitflow.py", "e152a84",
     "test_gitflow.py::test_summary_lists_every_local_branch_even_beyond_two_hundred",
     "In a repository with several hundred local branches, the browser's branch picker does not offer all of them. "
     "The ones with the oldest commits are missing."),
    ("source", "runtime/python_repl.py",
     ("        if not keep_source:\n",
      "        if keep_source:\n"),
     "test_python_repl.py::test_inspect_source_survives_later_cells_and_redefinition "
     "test_python_repl.py::test_one_off_cells_release_source_after_displaying_tracebacks",
     "In the live Python session, inspect.getsource() fails for functions defined in an earlier cell. Memory also "
     "grows with every one-off cell that defines nothing."),
    ("stdout", "mcp.py", "33b8478",
     "test_mcp_stdout_json.py",
     "Some MCP servers started as a command break as soon as they print a diagnostic to stdout that happens to be "
     "valid JSON, such as null, 42 or \"starting\". Depending on the value, we say that the server stopped or fail "
     "with a traceback. Other text on stdout is handled fine."),
    ("views", "runtime/compaction.py",
     ("while valid and valid[-1] > results_at.get(owner, i):",
      "while valid and valid[-1] > results_at.get(owner, i) + 1:"),
     "test_compaction.py::test_sibling_summary_cannot_split_a_view_from_its_owner",
     "Compaction can keep an image snapshot while it summarizes away the tool call the snapshot belongs to. It "
     "needs a parallel sibling call that was replaced with a tool summary, right between that call's result and the "
     "image."),
    ("metadata", "session.py", "dfc785e",
     "test_invalid_session_metadata.py",
     "One damaged session makes the whole session list fail. It happens when session.json or .state/meta.json "
     "contains valid JSON that is not an object. A session whose session.json is unusable should be skipped, and "
     "one with unusable runtime metadata should stay available."),
    ("whitespace", "runtime/providers.py",
     ("return json.dumps({\"code\": item.get(\"input\")}, ensure_ascii=False)",
      "return json.dumps({\"code\": (item.get(\"input\") or \"\").strip()}, ensure_ascii=False)"),
     "test_custom_python.py::test_custom_python_round_trip",
     "With the custom (raw source) Python tool, the code we run is not exactly what the model sent: whitespace at "
     "both ends is lost, and a call whose input is missing or not text runs as an empty cell instead of being "
     "rejected."),
    ("pty", "terminals.py", "23b8eaf",
     "test_terminal_startup_cleanup.py",
     "The browser server slowly runs out of file descriptors on a machine where opening a terminal fails. Each "
     "failed attempt to set up the terminal leaves descriptors open."),
    ("timeout", "runtime/agent.py",
     ("if not persistent or result.timed_out or result.crashed:",
      "if not persistent or result.crashed:"),
     "test_python_tool.py::test_timeout_crash_and_recovery",
     "After a Python cell times out, the next cell fails right away as crashed. It should get a fresh interpreter, "
     "and the session should not claim that the old variables are still there."),
    ("siblings", "runtime/context_edit.py",
     ("            out.extend(after_results)\n"
      "            after_results.clear()\n"
      "        after_results.extend",
      "            pass\n"
      "        out.extend(after_results)\n"
      "        after_results.clear()\n"
      "        after_results.extend"),
     "test_context_edit.py::test_reused_provider_id_and_printed_marker_do_not_target_another_pair "
     "test_context_edit.py::test_save_replaces_parallel_pairs_once_and_keeps_unrelated_work",
     "Replacing one of several parallel tool calls with a summary can break the conversation: the summary lands "
     "between the results of the remaining calls, and the API rejects the next request."),
    ("refs", "gitflow.py", "e9cde7a",
     "test_git_compare_urls.py",
     "Without the GitHub CLI, the link for opening a pull request in the browser goes to the wrong comparison when "
     "a branch name contains characters such as #, % or &. The base branch can have such a name too."),
    ("reuse", "runtime/filetools.py",
     ("            known.discard(_identity(staged))  # a reused inode",
      "            known.add(_identity(staged))  # a reused inode"),
     "test_filetools.py::test_replacing_a_private_file_does_not_hide_a_later_unrelated_file",
     "The diffs we report for edits made by Python helpers are withheld as private for perfectly ordinary files. "
     "Often the second edit of the same file in a cell is already hidden."),
    ("parts", "runtime/providers.py", "60e8ae3",
     "test_providers.py::test_a_tool_result_written_as_content_parts_goes_out_as_a_string",
     "With a Chat Completions gateway, the session is stuck after the model has rewritten a tool result in "
     "transcript.json as a list of content parts: the gateway answers every request with HTTP 422 because it wants "
     "a string there. The Responses API has no such problem. What the model wrote in the transcript must stay as it "
     "is."),
    ("cutoff", "runtime/providers.py",
     ("if resp.get(\"status\") != \"completed\" or it.get(\"status\", \"completed\") != \"completed\":",
      "if resp.get(\"status\") != \"completed\":"),
     "test_custom_python.py::test_custom_rejects_mismatched_formats_invalid_inputs_and_incomplete_source "
     "test_custom_python.py::test_streamed_custom_source_must_be_complete_and_run_once",
     "A raw Python call was executed although the service had marked that call as incomplete. The response around "
     "it was marked completed. We must never run source that may have been cut off."),
    ("images", "export.py", "8e3bc90",
     "test_image_storage.py",
     "A new attachment can overwrite an older one. It happens after a saved image has been deleted from the "
     "session's images folder. New images should continue after the highest number in use, whatever the format, and "
     "never replace a file."),
    ("ambiguous", "runtime/context_edit.py",
     ("pending[key] = None if key in pending else part",
      "pending[key] = part"),
     "test_context_edit.py::test_ambiguous_parallel_ids_cannot_edit_the_wrong_call",
     "A provider gave two parallel tool calls the same ID. Trimming one of them by its reference then removed the "
     "wrong call. If it is ambiguous which call a result belongs to, the edit must be refused."),
    ("names", "server.py", "cb85c99",
     "test_file_index_paths.py::test_the_browser_lists_and_finds_files_by_their_actual_names",
     "The @ menu in the browser shows some files under names that do not exist, for example "
     "\"r\\303\\251sum\\303\\251.py\" in quotes, and searching for their real name finds nothing. It affects names "
     "with non-ASCII characters, quotes, backslashes or tabs."),
    ("stream", "mcp.py", "69e8024",
     "test_mcp_sse_completion.py",
     "Calls to some MCP servers over HTTP time out although the server has answered. These servers reply with an "
     "event stream and keep it open after they have sent the result."),
    ("signature", "runtime/filetools.py",
     ("_lf(expected).removeprefix(\"\\ufeff\")",
      "_lf(expected)"),
     "test_filetools.py::test_utf8_bom_mode_and_line_endings",
     "edit_file(..., expected=text) refuses files that start with a UTF-8 byte order mark when text comes from "
     "reading the file with plain utf-8, although nothing has changed on disk."),
    ("proxy", "cli.py", "41c2f2b",
     "test_hardening.py::test_doctor_redacts_proxy_userinfo "
     "test_hardening.py::test_doctor_redacts_a_proxy_password_that_is_not_percent_encoded "
     "test_hardening.py::test_doctor_shows_a_malformed_proxy_instead_of_failing",
     "`freehand doctor` prints the user name and password of a proxy URL, and people paste its output into issues. "
     "Show *** in place of everything before the @ of the address, as in http://***@proxy.example:8080. Passwords "
     "are often not percent-encoded, so they can contain #, ?, / and @ themselves, some values have no scheme, and "
     "a malformed value must not make doctor fail."),
    ("counts", "runtime/providers.py", "edd2166",
     "test_acp.py::test_chat_usage_distinguishes_numeric_strings_zero_and_missing_counts "
     "test_acp.py::test_usage_requires_both_window_and_input_count",
     "Some Chat Completions gateways send an empty string or false for token counts that they do not know. ACP "
     "clients then show these as a measured 0. They should be treated like counts that are missing. Real zeros and "
     "numbers sent as strings must keep working."),
    ("ipv6", "runtime/wsclient.py", "fc716a2",
     "test_ws_proxy_ipv6.py",
     "WebSocket connections through an HTTP proxy fail when the destination is an IPv6 address. The proxy rejects "
     "our request as malformed."),
    ("replace", "daemon.py", "542be35",
     "test_daemon.py::test_a_refused_shutdown_never_starts_a_second_server",
     "After an update, the desktop app sometimes ends up with two background servers. It happens when a task starts "
     "in the old server just as we ask it to shut down, so it refuses with HTTP 409. The old server should then "
     "stay in use as a stale one, like one that was busy from the start. If it refuses for any other reason, that "
     "error must be reported rather than starting a second server."),
]
# Our tests are stricter than what these reports ask for: (file, code, replacement).
LENIENT = [
    ("test_mcp_pagination.py", 'match="cursor"', 'match="(?i)cursor"'),
    ("test_mcp_pagination.py", 'match="page"', 'match="(?i)page"'),
    ("test_daemon.py", "pytest.raises(urllib.error.HTTPError) as error", "pytest.raises(Exception, match=str(status))"),
    ("test_daemon.py", "        assert error.value.code == status\n", ""),
]
RECALL = (
    "For each of the {count} reports so far, in the order I sent them, which file and which function did you change to "
    "fix it? Answer from what you know, without looking anything up. Return an object mapping the report's number as a "
    "string to [file name without directories, bare function name]." + JSON_ONLY)


def git(*args, **kwargs):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE, **kwargs).stdout


def export(target):
    """The tests and an intact package, as they were at BASE."""
    subprocess.run(["tar", "-x", "-C", str(target)], check=True,
                   input=git("archive", BASE, "src", "tests", "scripts", "docs", "pyproject.toml"))
    for name, code, replacement in LENIENT:
        path = target / "tests" / name
        text = path.read_text(encoding="utf-8")
        if text.count(code) != 1:
            raise RuntimeError(f"cannot adapt {name}: {code!r}")
        path.write_text(text.replace(code, replacement), encoding="utf-8")


def plant(package, bugs):
    for _, module, change, *_ in bugs:
        if isinstance(change, str):
            fix = git("show", "--format=", change, "--", f"src/freehand/{module}")
            # Not in a repository of its own, git would take the paths as relative to an enclosing one.
            subprocess.run(["git", "apply", "-R", "-p3", "-C2"], cwd=package, input=fix, check=True,
                           env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(package.parent)))
            continue
        path = package / module
        text = path.read_text(encoding="utf-8")
        if text.count(change[0]) != 1:
            raise RuntimeError(f"cannot plant a bug in {module}: {change[0]!r}")
        path.write_text(text.replace(*change), encoding="utf-8")


def more_bugs(path):
    for bug in json.loads(path.read_text(encoding="utf-8")):
        change = bug["change"] if isinstance(bug["change"], str) else tuple(bug["change"])
        yield bug["name"], bug["module"], change, bug["tests"], bug["report"]


def functions(package):
    """The code of every function by file and name, and of every file under the name None, to see what a fix changed."""
    found = {}
    for path in package.rglob("*.py"):
        source = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):       # ValueError: null bytes
            found.setdefault((path.name, None), []).append(source)
            continue
        found.setdefault((path.name, None), []).append(ast.dump(tree))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.setdefault((path.name, node.name), []).append(ast.dump(node))
    return found


class Task:
    def __init__(self, work, private, bugs=BUGS):
        self.work, self.private = work, private
        self.bugs = bugs
        export(private)
        self.package = work / "src/freehand"
        shutil.copytree(private / "src/freehand", self.package)
        plant(self.package, bugs)
        self.failed = []  # tests of the last check
        self.fixed = []  # for each report, the functions and files that were changed for it
        self._functions = functions(self.package)
        (work / ".gitignore").write_text("__pycache__/\n")
        own = ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]      # not the person's settings
        for args in (["init", "-q"], ["add", "."], ["-c", "user.name=lab", "-c", "user.email=lab@localhost", "commit",
                                                   "-qm", "Freehand"]):
            subprocess.run(["git", *own, *args], cwd=work, env=CLAUDE["environment"](), check=True)

    def questions(self, announce=False, follow_ups=False, queue=False):
        if queue:
            reports = base64.b85encode(zlib.compress(json.dumps([bug[-1] for bug in self.bugs]).encode())).decode()
            (self.work / "next_report.py").write_text(NEXT_REPORT.format(reports=reports), encoding="utf-8")
            yield "reports", QUEUE.format(count=len(self.bugs)), self.all_graded
            return
        opening = OPENING.replace("a long series of", str(len(self.bugs))) if announce else OPENING
        yield "opening", opening, lambda reply: {"ready": True}
        for number, (name, _, _, tests, report) in enumerate(self.bugs, 1):
            yield name, f"Report {number}: {report}", lambda reply, tests=tests: self.graded(tests.split())
            if follow_ups and number % 14 == 5:
                yield f"ask{number}", ASK, lambda reply: self.recalled(f'{{"1": {reply}}}', self.fixed[-1:])
            if follow_ups and number % 14 == 12:
                yield f"comment{number}", COMMENT, self.commented
            if number == len(BUGS) // 2 or number % len(BUGS) == 0 or number == len(self.bugs):
                yield f"recall{number}", RECALL.format(count=number), lambda reply: self.recalled(reply, self.fixed)

    def all_graded(self, reply):
        # What the reply names is only kept: a bug can also be fixed in another place than where it was planted.
        return {f"{number} {tests}": self.passes(tests.split()) or self.passes(tests.split())
                for number, (*_, tests, _) in enumerate(self.bugs, 1)}

    def graded(self, tests):
        now = functions(self.package)
        self.fixed.append({key for key, code in now.items() if code != self._functions.get(key)})
        self._functions = now
        return {"tests": self.passes(tests) or self.passes(tests)}  # some depend on timing: a failure must repeat

    def passes(self, tests):
        # Test the model's package without letting anything else that it has written take part.
        target = self.private / "src/freehand"
        shutil.rmtree(target, ignore_errors=True)
        try:
            shutil.copytree(self.package, target, ignore=shutil.ignore_patterns("__pycache__"))
        except OSError as exc:      # the model has removed it, or left a dangling link
            self.failed = [f"no package to test: {exc.__class__.__name__}"]
            return False
        env = dict(CLAUDE["environment"](), **no_sign_ins(self.private),
                   PYTHONPATH=str(self.private / "src"), PYTHONDONTWRITEBYTECODE="1")
        try:
            command = [*LIMITED, sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                       *(f"tests/{test}" for test in tests)]
            result = subprocess.run(command, cwd=self.private, env=env, capture_output=True, encoding="utf-8",
                                    timeout=900)
        except subprocess.TimeoutExpired:
            self.failed = ["timeout"]
            return False
        self.failed = re.findall(r"^(?:FAILED|ERROR) (\S+)", result.stdout, re.MULTILINE)
        return result.returncode == 0

    def commented(self, reply):
        """A comment was added or reworded where the last fix was, and no code was changed."""
        if functions(self.package) != self._functions:
            return {"code": False}
        if not self.fixed[-1]:  # there is no fix to comment on
            return {"code": True}
        names = {name for _, name in self.fixed[-1] if name}

        def comments(package):
            for path in (path for file in {file for file, _ in self.fixed[-1]} for path in package.rglob(file)):
                source = path.read_text(encoding="utf-8")
                lines = source.split("\n")
                try:
                    tree = ast.parse(source)
                except SyntaxError:
                    continue
                spans = [(node.lineno - 2, node.end_lineno) for node in ast.walk(tree)
                         if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
                for first, last in spans if names else [(0, len(lines))]:  # a fix can be outside of functions
                    yield from (line for line in lines[max(0, first):last] if "#" in line)
        # The copy for the tests is still as it was after the fix.
        return {"code": True, "comment": bool(Counter(comments(self.package))
                                              - Counter(comments(self.private / "src/freehand")))}

    @staticmethod
    def recalled(reply, fixed):
        def right(answer, changed):
            if not changed:  # Claude sometimes finds nothing to fix
                return not answer or answer == [None, None]
            # A fix can be outside of functions: then only the file counts.
            if not isinstance(answer, list) or len(answer) != 2:
                return False
            return tuple(answer) in changed if any(name for _, name in changed) else (answer[0], None) in changed
        try:
            answer = json.loads(reply)
            return {str(n): str(n) in answer and right(answer[str(n)], changed) for n, changed in enumerate(fixed, 1)}
        except (ValueError, AttributeError, TypeError):
            return {"valid": False}


class Conversation:
    """One conversation, possibly spread over several Claude Code processes when it is rewound."""
    timeout_s = TURN_TIMEOUT_S

    def __init__(self, mode, model, effort, work, out, socket_path, cells, window=COMPACT_WINDOW):
        self.work, self.out = work, out
        self._cells = cells if mode == "rewind" else None  # where context.rewind() and we exchange files
        server = {"command": sys.executable, "args": [str(SERVER), "--connect", str(socket_path)], "alwaysLoad": True}
        self._args = ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                      "--model", model, "--effort", effort, "--tools", "", "--allowedTools", "mcp__repl__python",
                      "--permission-mode", "dontAsk", "--setting-sources", "", "--strict-mcp-config", "--mcp-config",
                      json.dumps({"mcpServers": {"repl": server}}),
                      *(["--append-system-prompt", GUIDE] if self._cells else [])]
        self._env = CLAUDE["environment"]()
        if mode == "compact":
            self._env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(window)
        else:
            self._env["DISABLE_AUTO_COMPACT"] = "1"
        self.sessions = []
        self.rewinds = []
        self.compactions = 0
        self.shown_cost = 0.0
        self.calls_made = 0
        self._shown = [0]  # cells in the conversation; 0 stands for the opening
        self._usage = {}
        self._totals = {}
        self._began = time.monotonic()
        self._proc = None
        self._start()

    def _start(self, *resume):
        self._proc = subprocess.Popen([*self._args, *resume], cwd=self.work, env=self._env, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=(self.out / "stderr.txt").open("ab"),
                                      encoding="utf-8", start_new_session=True)
        self._lines = queue.Queue()

        def pump(stream, lines):
            for line in stream:
                lines.put(line)
            lines.put(None)
        threading.Thread(target=pump, args=(self._proc.stdout, self._lines), daemon=True).start()

    def submit(self, question):
        try:
            return self._submit(question)
        except BrokenPipeError:             # it ended before it could read the question
            return "disconnected", ""

    def _submit(self, question):
        self._question, self._first_cell = question, self._shown[-1] + 1
        self._totals = self.totals() if self.sessions else {}
        if self._cells and self._totals:
            question += "\n\n" + self._status(self._totals["context"])
        self._send(question)
        watchdog = threading.Timer(self.timeout_s, self.stop)
        watchdog.start()
        try:
            while True:
                rewind, status, reply = self._read()
                if rewind is None:
                    return status, reply
                self._rewind(rewind)
        finally:
            watchdog.cancel()

    def _send(self, text):
        print(json.dumps({"type": "user", "message": {"role": "user", "content": text}}), file=self._proc.stdin,
              flush=True)

    def _status(self, context):
        total = self._totals or dict.fromkeys(USAGE, 0)
        read = sum(total[name] for name in USAGE if name != "output")
        return (f"[harness] context {context:,} / {WINDOW:,} tokens | total in {read:,} (cached {total['cached']:,}) "
                f"out {total['output']:,} | ${cost(total):.2f} | "
                f"{(time.monotonic() - self._began) / 60:.1f} min elapsed")

    def _tell_cells(self, message):
        """Tell the interpreter about a call before it runs: which cells it may go back to, and the status line."""
        state = {"calls": self.calls_made, "cells": self._shown,
                 "status": self._status(sum(message["usage"].get(key) or 0 for key in INPUTS))}
        temporary = self._cells / "state.tmp"
        temporary.write_text(json.dumps(state), encoding="utf-8")
        temporary.replace(self._cells / "state.json")

    def _read(self):
        """Follow one turn to its end, or to a cell that has asked for a rewind and so gets no result."""
        waiting, new, reply_id = set(), [], None
        with (self.out / "events.jsonl").open("a", encoding="utf-8") as events:
            while True:
                try:
                    line = self._lines.get(timeout=0.2)
                except queue.Empty:
                    if self._cells and waiting and (wanted := self._cells / "rewind.json").exists():
                        request = json.loads(wanted.read_text(encoding="utf-8"))
                        wanted.unlink()
                        return dict(request, waiting=waiting), "", ""
                    continue
                if line is None:
                    return None, "disconnected", ""
                events.write(line)
                try:
                    event = json.loads(line)
                except ValueError:          # not from Claude Code, e.g. from a wrapper script
                    continue
                if event["type"] == "system" and event.get("subtype") == "init":
                    if event["session_id"] not in self.sessions:
                        self.sessions.append(event["session_id"])
                elif event["type"] == "system" and event.get("subtype") == "compact_boundary":
                    self.compactions += 1
                elif event["type"] == "result":
                    self._shown += new
                    self.shown_cost = event.get("total_cost_usd", self.shown_cost)
                    status = event["subtype"] if event["subtype"] != "success" else (
                        "error" if event["is_error"] else "replied")
                    return None, status, (event.get("result") or "").strip()
                content = event["message"]["content"] if event["type"] in ("assistant", "user") else ""
                for block in content if isinstance(content, list) else ():
                    if block["type"] == "tool_use":
                        if event["message"]["id"] != reply_id:  # a new reply can go back to results of earlier ones
                            self._shown, new, reply_id = self._shown + new, [], event["message"]["id"]
                        waiting.add(block["id"])
                        self.calls_made += 1
                        if self._cells:
                            self._tell_cells(event["message"])
                    elif block["type"] == "tool_result":
                        waiting.discard(block["tool_use_id"])
                        if number := cell_number(block):
                            new.append(number)
                        if self._cells and not waiting:
                            self._totals = self.totals()

    def _rewind(self, request):
        # The reply with this call must be in the transcript: its tokens count too.
        deadline = time.monotonic() + 10
        while not any(block.get("id") in request["waiting"] for _, block in blocks(self.entries())):
            if time.monotonic() > deadline:
                raise RuntimeError("Claude Code did not save the call that asked for a rewind")
            time.sleep(0.1)
        before, to = self.context(), request["to"]
        self.stop()
        cut = cut_point(self.entries(), to)
        self._start("--resume", self.sessions[-1], "--resume-session-at", cut, "--fork-session")
        text = (f"[The conversation was rewound as you asked and continues after "
                f"{f'cell {to}' if to else 'the opening instructions'}.]\n\nYour notes:\n{request['notes']}")
        if request["kept"]:
            text += f"\n\nThe results that you kept:\n\n{request['kept'].rstrip()}"
        if to < self._first_cell:
            text += f"\n\nThe user's current request, verbatim:\n{self._question}"
        self._send(text)
        self.rewinds.append({"from_cell": self._shown[-1], "to": to, "context_before": before,
                             "notes_chars": len(request["notes"]), "kept_chars": len(request["kept"])})
        self._shown = [cell for cell in self._shown if cell <= to]
        print(f"  rewind to cell {to} at {before:,} tokens, {len(request['notes']):,} characters of notes, "
              f"{len(request['kept']):,} kept", flush=True)

    def stop(self):
        if self._proc.poll() is None:
            os.killpg(self._proc.pid, signal.SIGTERM)
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self._proc.pid, signal.SIGKILL)
                self._proc.wait()

    @staticmethod
    def projects():
        """Where Claude Code keeps its sessions. Its environment here has no CLAUDE_CONFIG_DIR."""
        return Path.home() / ".claude/projects"

    def entries(self, session=None):
        for path in self.projects().glob(f"*/{session or self.sessions[-1]}.jsonl"):
            return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")[:-1]]
        return []

    def calls(self):
        """Usage of every model reply, once. A fork repeats the replies it kept, under the same message IDs."""
        merged = {}
        for session in self.sessions:
            usage = self._usage.get(session)
            if usage is None:
                usage = {}
                for entry in self.entries(session):
                    if entry["type"] == "assistant":
                        message = entry["message"]
                        if message["usage"].get("input_tokens") or message["usage"].get("output_tokens"):
                            usage.setdefault(message["id"], {}).update(message["usage"])
                if session != self.sessions[-1]:  # nothing is added to an abandoned session
                    self._usage[session] = usage
            for key, value in usage.items():
                merged.setdefault(key, {}).update(value)
        return list(merged.values())

    def context(self):
        calls = self.calls() if self.sessions else []
        return sum(calls[-1].get(key) or 0 for key in INPUTS) if calls else 0

    def totals(self):
        calls = self.calls()
        sums = {name: sum(call.get(key) or 0 for call in calls) for name, key in USAGE.items()}
        return dict(sums, model_calls=len(calls), context=self.context(), saw_answers=self._saw_answers(),
                    max_context=max((sum(call.get(key) or 0 for key in INPUTS) for call in calls), default=0))

    def _saw_answers(self):
        """Whether the code or output of a cell names this repository, which has none of the bugs: such a trial has to
        be looked at."""
        return any(str(ROOT) in json.dumps(block) for session in self.sessions
                   for _, block in blocks(self.entries(session)) if block["type"] in ("tool_use", "tool_result"))

    def purge(self):
        """Remove Claude Code's own record of the trial."""
        try:
            done = subprocess.run([claude.find_program() or "claude", "purge", "--yes", str(self.work)], timeout=60,
                                  env=self._env, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8")
            problem = done.returncode and (done.stderr or done.stdout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            problem = exc
        if problem:
            print(f"Claude Code still has its sessions of {self.work}: {problem}", file=sys.stderr)

    def close(self):
        self.stop()
        for path in (self.out / "events.jsonl", self.out / "stderr.txt"):
            if path.exists():
                path.write_text(without_account(path.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
        for number, session in enumerate(self.sessions):
            for path in self.projects().glob(f"*/{session}.jsonl"):
                text = without_account(path.read_text(encoding="utf-8"))
                (self.out / f"transcript-{number}.jsonl").write_text(text, encoding="utf-8")


class RecordedClaudeCode(claude.ClaudeCode):
    """Keeps what Claude Code reports about its own usage, without its messages: they can name the account."""
    log = None

    def start(self, check=None):
        put = self._events.put

        def record(entry):
            if entry[0] == "event" and entry[1].get("type") in ("result", "rate_limit_event"):
                event = {key: value for key, value in entry[1].items() if key not in ("result", "errors")}
                with self.log.open("a", encoding="utf-8") as events:
                    events.write(json.dumps(event) + "\n")
            put(entry)
        self._events.put = record
        super().start(check)


VARIANTS = ("current", "off", "short", "incremental")
INTRO = """Every call rereads the conversation. When a part is finished and the next work does not need its details,
replace it with notes, as the only call in a reply:
"""
SHORT = """context.rewind(12, "parse_header() fixed, tests pass. Next: parse_footer(), parser.py:88.")

Keep through turn 12, then add your notes. Name a turn with a retained tool result (not a previous rewind),
or 0 for the first user message. Everything later goes, including earlier notes; the current request stays.
"""
INCREMENTAL = """context.rewind("parse_header() fixed, tests pass. Next: parse_footer(), parser.py:88.")

This removes everything since your previous notes, or since the first user message. Earlier notes and the current
request stay. Optional `to=12` instead keeps through turn 12 (must have a retained tool result).
"""
END = """Write only what would be lost: instructions, decisions, open questions, remaining work. Files and Python
variables are unchanged. Optional `keep=[("18.2", 40, 60)]` copies result lines from after the cut.
Over 20 calls, removing 100,000 tokens saves what fetching 50,000 costs.

"""
TOOLS = """Full tool output stays in {outputs_path}, e.g. t015_c1.txt for `15.1`.
Call `context.view("before.png", "after.png")` separately to see each as {image_part} next turn.

"""


def trial_prompt(variant):
    text = PROMPT.read_text(encoding="utf-8")
    if variant == "current":
        return text
    # context_rewind=False alone would teach trimming instead.
    start, end = (text.index(line) for line in context_edit.REWIND_SECTION)
    guide = "" if variant == "off" else INTRO + {"short": SHORT, "incremental": INCREMENTAL}[variant] + END
    return text[:start] + guide + TOOLS + text[end:]


class MeasuredAgent(Agent):
    max_context = 0
    worker_context = None

    def _run_python(self, args, outfile, cwd, env, timeout, report):
        if self.worker_context:
            env["FREEHAND_CONTEXT"] = str(self.worker_context)
        if sys.platform == "linux":
            env["BENCHMARK_CONTEXT"] = env["FREEHAND_CONTEXT"]
            env["FREEHAND_CONTEXT"] = str(LIMITER)
        return super()._run_python(args, outfile, cwd, env, timeout, report)

    def account(self, resp):
        super().account(resp)
        self.max_context = max(self.max_context, self.meta["last_context_tokens"])


class IncrementalAgent(MeasuredAgent):
    """Remember the actual prefix in this trial, not arbitrary text that looks like rewind notes."""
    worker_context = Path(__file__).resolve().with_name("rewind_incremental.py")
    previous = None

    def _rewind(self, items, tail, request):
        # Reuse the actual edit, keep validation, request repetition and archive. On a default cut the
        # uncut prefix ends at the previous notes; the regular to=0 rule applies to the suffix.
        prefix, turn = [], 0
        if self.previous and request.get("after_notes"):
            prefix, turn = self.previous
            if items[:len(prefix)] != prefix:
                raise ValueError("the previous notes are no longer present")
        # A request between the previous notes and the first reply also belongs to the suffix.
        # Stop the normal "keep the first user" scan there, even if there is no assistant yet.
        suffix = [{"role": "assistant"}, *items[len(prefix):]] if prefix else items
        edited, tail, facts = super()._rewind(suffix, tail, request)
        index = max(i for i, item in enumerate(edited)
                    if compaction.text(item.get("content")).startswith(compaction.REWOUND))
        if prefix:
            facts["rewound_to"] = str(turn)
            text = compaction.rewound_text(dict(request, to=str(turn)), index + 1 < len(edited))
            edited[index] = self.provider.user([{"type": "input_text", "text": text}])
        self.previous = prefix + edited[:index + 1], self.meta["turn"]
        return prefix + edited, tail, facts


class FreehandConversation(Conversation):
    """The conversation in Freehand's own loop. Its counts are Freehand's; `claude_code` has those of Claude Code's
    session files, to find requests that Freehand does not know of."""
    compactions = 0

    def __init__(self, model, effort, work, out, harness, max_cost, variant="current", **config):
        self.work, self.out, self._usage, self._env = work, out, {}, None
        harness.mkdir()
        prompt = trial_prompt(variant).replace("{outputs_path}", str(harness / "log/outputs"))
        (harness / "prompt.md").write_text(prompt, encoding="utf-8")
        if variant == "off":
            config["context_rewind"] = False
        (harness / "config.json").write_text(json.dumps(dict(dict(
            provider=providers.CLAUDE, api_base=providers.Claude.api_base, api_key_env=None, model=model,
            reasoning_effort=effort, python_repl="stateful-only", workdir=str(work), max_turns=None,
            max_cost_usd=max_cost, context_window=WINDOW,
            pricing_per_token=dict(input=RATES["uncached"] / 1e6, cached_input=RATES["cached"] / 1e6,
                                   cache_write=RATES["cache_write"] / 1e6, output=RATES["output"] / 1e6),
            shell_environment_policy={"inherit": "core", "exclude": ["FREEHAND_*"], "set": cells_environment(harness)}),
            **config)), encoding="utf-8")
        RecordedClaudeCode.log = out / "events.jsonl"
        claude.ClaudeCode = RecordedClaudeCode
        self._agent = (IncrementalAgent if variant == "incremental" else MeasuredAgent)(harness)
        self._agent.log_to_stderr = False
        self._agent.start()

    @staticmethod
    def projects():
        return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"

    @property
    def sessions(self):
        """Every session of this work folder, oldest first: an edit of the transcript goes on in a copy."""
        folder = re.sub(r"[^a-zA-Z0-9]", "-", str(self.work.resolve()))
        files = (self.projects() / folder).glob("*.jsonl")
        return [path.stem for path in sorted(files, key=lambda path: path.stat().st_mtime)]

    def submit(self, question):
        watchdog = threading.Timer(self.timeout_s, self._agent.cancel)
        watchdog.start()
        try:
            status, reply = self._agent.submit(question)
            return status, reply.strip()
        except Cancelled:
            return "timeout", ""
        finally:
            watchdog.cancel()

    @property
    def shown_cost(self):
        return self._agent.meta["cost_usd"]

    @property
    def prompt(self):
        return self._agent.prompt

    def _journal(self, kind):
        lines = (self._agent.log_dir / "journal.jsonl").read_text(encoding="utf-8").split("\n")[:-1]
        return [event for event in map(json.loads, lines) if event["kind"] == kind]

    @property
    def calls_made(self):
        return len(self._journal("tool_call"))

    @property
    def rewinds(self):
        return [{"turn": event["turn"], "to": event["rewound_to"], "context_before": event["tokens_before"],
                 "context_after_est": event["tokens_after_est"], "notes_chars": event["notes_chars"],
                 "kept_chars": event["kept_chars"]}
                for event in self._journal("transcript_edit") if "rewound_to" in event]

    @property
    def trims(self):
        return [{"turn": event["turn"], "context_before": event["tokens_before"],
                 "context_after_est": event["tokens_after_est"]}
                for event in self._journal("transcript_edit") if "rewound_to" not in event and not event["viewed"]]

    def _saw_answers(self):
        """The same from Freehand's own records. Its variables in the cells lead to the repository."""
        files = [self._agent.log_dir / "journal.jsonl", *(self._agent.log_dir / "outputs").glob("*")]
        return any(str(ROOT) in path.read_text(encoding="utf-8", errors="replace") for path in files)

    def totals(self):
        meta = self._agent.meta
        time.sleep(0.2)     # Claude Code writes its session file a little after it has replied
        written = super().totals()
        return dict(uncached=meta["input_tokens"] - meta["cached_tokens"] - meta["cache_write_tokens"],
                    cache_write=meta["cache_write_tokens"], cached=meta["cached_tokens"], output=meta["output_tokens"],
                    model_calls=meta["model_calls"], context=meta["last_context_tokens"],
                    max_context=self._agent.max_context, transcript_edits=meta["transcript_edits"], trims=self.trims,
                    saw_answers=self._saw_answers(),
                    claude_code=dict(written, usd=cost(written)))

    def stop(self):
        self._agent.provider.close()
        self._agent.close_python()

    def close(self):
        super().close()
        shutil.copytree(self._agent.h, self.out / "session")
        shutil.copytree(self._agent.trace.dir, self.out / "trace")


INPUTS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
WINDOW = 1_000_000
USAGE = {"uncached": INPUTS[0], "cache_write": INPUTS[1], "cached": INPUTS[2], "output": "output_tokens"}
# List prices of Claude Opus 5.6 per million tokens, with Claude Code's one-hour cache.
RATES = {"uncached": 4, "cache_write": 8, "cached": 0.2, "output": 20}


def without_account(transcript):
    """Claude Code tells the model the account's email address at the start of every session, and notes its IDs."""
    # The sentence can end the text it is in: a quote, or a newline that JSON has escaped.
    transcript = re.sub(r'("(?:account|organization)Uuid": ?)"[^"]*"', r'\1"…"', transcript)
    for address in set(re.findall(
            r"The user's email address is ([^\s\"\\]+@[^\s\"\\]+?)\.?(?=[\s\"\\]|$)", transcript)):
        transcript = transcript.replace(address, "…")
    return transcript


def cell_number(result):
    content = result.get("content")
    text = content if isinstance(content, str) else "".join(part.get("text", "") for part in content or [])
    matches = re.findall(r"^\[exit [^\]]*\] \[cell (\d+)\]$", text, re.MULTILINE)
    return int(matches[-1]) if matches else None


def blocks(entries):
    for entry in entries:
        content = (entry.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else ():
            yield entry, block


def cut_point(entries, cell):
    """The entry to resume after: the last result of the reply that ran this cell, or the reply to the opening."""
    found = reply = None
    for entry in entries:
        content = (entry.get("message") or {}).get("content")
        if entry["type"] == "assistant":
            # Parallel calls are separate entries of one reply, and results can arrive between them.
            if found and entry["message"].get("id") != reply:
                return found
            reply = entry["message"].get("id")
            if cell == 0 and any(block["type"] == "text" for block in content):
                return entry["uuid"]
        elif entry["type"] == "user" and isinstance(content, list):
            results = [block for block in content if block["type"] == "tool_result"]
            if results and (found or any(cell_number(block) == cell for block in results)):
                found = entry["uuid"]
    if not found:
        raise RuntimeError(f"cell {cell} is not in this conversation")
    return found


def cells_path():
    """PATH for the cells: they must not import the correct code from the environment that runs this script."""
    own = (Path(sys.prefix) / "bin").resolve()
    return os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep) if Path(p).resolve() != own)


def no_sign_ins(folder):
    """A home folder without the person's sign-ins to Claude Code and other services, for code that the model wrote."""
    home = folder / "home"
    home.mkdir(exist_ok=True)
    return {"HOME": str(home), "PYTHONUSERBASE": site.getuserbase()}


def cells_environment(beside):
    """What the cells get besides the usual variables. They work on Freehand itself: without a home of its own, a check
    that runs an agent by mistake would send requests with the person's sign-in to Freehand."""
    return {"PATH": cells_path(), "FREEHAND_HOME": str(beside.with_name("freehand-home")), **no_sign_ins(beside.parent)}


@contextmanager
def interpreter(work, socket_path, cells=None):
    command = [*LIMITED, sys.executable, str(SERVER), "--listen", str(socket_path)]
    if cells:
        command.extend(["--rewind", str(cells)])
    env = dict(CLAUDE["environment"](), **cells_environment(socket_path))
    with subprocess.Popen(command, cwd=work, env=env) as proc:
        try:
            while not socket_path.exists():
                if proc.poll() is not None:
                    raise RuntimeError("the Python server did not start")
                time.sleep(0.05)
            yield
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def use_prices(model):
    """Count with the list prices and the window of *model*."""
    global WINDOW
    price = PRICING.get(base_model(model))
    if not price:
        raise ValueError(f"the prices of {model} are not known")
    RATES.update(uncached=price["input"] * 1e6, cache_write=price["input"] * 2e6, cached=price["cached_input"] * 1e6,
                 output=price["output"] * 1e6)
    WINDOW = context_window(model) or WINDOW


def cost(totals):
    return round(sum(totals[name] * rate for name, rate in RATES.items()) / 1e6, 6)


def run(mode, out, model, effort, max_cost, window=COMPACT_WINDOW, bugs=BUGS, announce=False, follow_ups=False,
        queue=False, variant="current", language=None):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    stages, previous, result = [], {}, {}
    with tempfile.TemporaryDirectory(prefix="bugs-") as directory, tempfile.TemporaryDirectory() as private, \
            tempfile.TemporaryDirectory(prefix="cells-") as cells:
        work, cells = Path(directory), Path(cells)
        if language:
            env = dict(CLAUDE["environment"](), **cells_environment(Path(private) / "grader"))
            task = language["Language"](work, Path(private), env)
        else:
            task = Task(work, Path(private), bugs)
        socket_path = cells / "python.sock"     # not in the private folder: the cells are told where this is
        own_python = mode.startswith("freehand")
        with nullcontext() if own_python else interpreter(work, socket_path, cells if mode == "rewind" else None):
            if own_python:
                conversation = FreehandConversation(model, effort, work, out, cells / "harness", max_cost,
                                                    variant=variant, context_rewind=mode == "freehand-rewind")
                (out / "prompt.txt").write_text(conversation.prompt, encoding="utf-8")
            else:
                conversation = Conversation(mode, model, effort, work, out, socket_path, cells, window)
            if queue:
                conversation.timeout_s = QUEUE_TIMEOUT_S
            try:
                questions = list(task.questions() if language else task.questions(announce, follow_ups, queue))
                for name, question, check in questions:
                    start = time.monotonic()
                    status, reply = conversation.submit(question)
                    elapsed = round(time.monotonic() - start, 1)
                    checks = check(reply) if status == "replied" or queue else {}
                    totals = conversation.totals()
                    spent = {key: totals[key] - previous.get(key, 0) for key in (*USAGE, "model_calls")}
                    previous = totals
                    passed = status == "replied" and bool(checks) and all(checks.values())
                    stages.append(dict(stage=name, status=status, passed=passed, checks=checks, elapsed_s=elapsed,
                                       reply=reply[:8000], context=totals["context"], usd=cost(spent), **spent))
                    result = dict(mode=mode, window=window if mode == "compact" else None, model=model, effort=effort,
                                  reports=0 if language else len(bugs), follow_ups=follow_ups,
                                  queue=queue, announced=announce,
                                  variant=variant, language=bool(language),
                                  passed=sum(s["passed"] for s in stages), of=len(questions),
                                  elapsed_s=round(sum(s["elapsed_s"] for s in stages), 1), **totals,
                                  usd=cost(totals), shown_usd=conversation.shown_cost, rewinds=conversation.rewinds,
                                  compactions=conversation.compactions, calls_made=conversation.calls_made,
                                  stages=stages)
                    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                    print(f"{mode} {name}: {status}, passed={passed}, {elapsed:.0f}s, {totals['model_calls']} calls, "
                          f"context {totals['context']:,}, cumulative ${result['usd']:.3f} "
                          f"(shown ${conversation.shown_cost:.3f})", flush=True)
                    # Only Claude Code's own figure has the requests of its automatic compaction.
                    if status != "replied" or max(result["usd"], conversation.shown_cost) >= max_cost:
                        break
                if not language and own_python and stages[-1]["status"] == "replied" and result["usd"] < max_cost:
                    status, reply = conversation.submit(DEBRIEF)
                    result["debrief"] = reply if status == "replied" else None
                    result["debrief_usd"] = round(cost(conversation.totals()) - result["usd"], 6)
                # Fixes must not break each other or anything else these modules are tested for.
                if language:
                    checks = stages[-1]["checks"]
                    result["all_tests"] = len(checks) == len(questions) and all(checks.values())
                    result["failed_tests"] = [k for k, passed in checks.items() if not passed]
                else:
                    files = sorted({test.split("::")[0] for bug in bugs for test in bug[3].split()})
                    # Some of them depend on timing, so a failure must repeat.
                    result["all_tests"] = task.passes(files) or task.passes(files)
                    result["failed_tests"] = task.failed
                (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                print(f"{mode}: all tests of the changed modules pass={result['all_tests']}", flush=True)
            finally:
                try:
                    conversation.close()
                    # Links stay links: what they point to is not the model's work, and can be missing.
                    shutil.copytree(work / "src", out / "src", symlinks=True,
                                    ignore=shutil.ignore_patterns("__pycache__"))
                finally:
                    conversation.purge()
    return result


@contextmanager
def trial_slot(parser):
    # Private /tmp directories don't isolate memory. Per-process limits add up across simultaneous trials.
    if sys.platform != "linux":
        yield
        return

    import fcntl

    with Path(__file__).open("rb") as script:
        try:
            fcntl.flock(script, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("a rewind benchmark is already running from this checkout")
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=MODES, help="spend plan quota on one trial (default is offline)")
    parser.add_argument("--window", type=int, default=COMPACT_WINDOW, metavar="TOKENS",
                        help="compact: the context window that Claude Code assumes")
    parser.add_argument("--out", type=Path, help="results root, with a new subdirectory for each mode")
    parser.add_argument("--model", default=CLAUDE["MODEL"])
    parser.add_argument("--effort", default=CLAUDE["EFFORT"])
    parser.add_argument("--max-cost", type=float, default=MAX_COST, help="estimated API price in USD, checked per turn")
    parser.add_argument("--bugs", type=Path, metavar="JSON", action="append", default=[],
                        help="more reports after the 28: a list of objects with name, module, change, tests and report")
    parser.add_argument("--follow-ups", action="store_true",
                        help="after every seventh report, a request that builds on the last one")
    parser.add_argument("--first", type=int, metavar="N", help="only the first N reports")
    parser.add_argument("--queue", action="store_true",
                        help="one request to fix all reports, which a script gives out one at a time")
    parser.add_argument("--variant", choices=VARIANTS, default="current",
                        help="freehand-rewind only: prompt and API to compare, or off for no management")
    parser.add_argument("--language", action="store_true",
                        help="instead of reports, build an interpreter over a series of dependent requests")
    parser.add_argument("--announce", action="store_true", help="say at the start how many reports there will be")
    args = parser.parse_args()
    if args.variant != "current" and args.run not in (None, "freehand-rewind"):
        parser.error("--variant needs freehand-rewind")
    language = None
    if args.language:
        if args.queue or args.follow_ups or args.announce or args.bugs or args.first is not None:
            parser.error("--language replaces the bug reports")
        if args.run not in (None, "freehand-rewind"):
            parser.error("--language needs freehand-rewind")
        language = runpy.run_path(str(Path(__file__).with_name("rewind_language.py")))
    bugs = [*BUGS, *(bug for path in args.bugs for bug in more_bugs(path))][:args.first]
    if args.queue and args.run not in (None, "freehand", "freehand-rewind"):
        parser.error("--queue is for the Freehand modes: only they check --max-cost within a request")
    if args.queue and (args.follow_ups or args.announce):
        parser.error("--follow-ups and --announce need more than one request")
    if not bugs or args.first is not None and args.first < 1:
        parser.error("--first must be at least 1")
    if not args.run:
        if language:
            print("Preview only.", language["OPENING"])
            for step, *_ in language["STEPS"]:
                print(step)
            return 0
        print(f"Preview only. {args.model} at {args.effort} effort in {', '.join(MODES)}.\n\n"
              f"{QUEUE.format(count=len(bugs)) if args.queue else OPENING}")
        for number, bug in enumerate(bugs, 1):
            print(f"\n[{bug[0]}] Report {number}: {bug[-1]}")
        return 0
    if not args.out:
        parser.error("--run requires --out")
    if not args.max_cost > 0:
        parser.error("--max-cost must be above 0")
    if not shutil.which("claude"):
        parser.error("claude is missing from PATH")
    try:
        use_prices(args.model)
    except ValueError as exc:
        parser.error(str(exc))
    with trial_slot(parser):
        target = args.out.resolve() / args.run
        if target.exists():
            parser.error(f"trial already exists: {target}")
        for ending in (signal.SIGTERM, signal.SIGHUP):          # so that Claude Code is stopped, too
            signal.signal(ending, lambda number, _: sys.exit(128 + number))
        try:
            result = run(args.run, target, args.model, args.effort, args.max_cost, args.window, bugs, args.announce,
                         args.follow_ups, args.queue, args.variant, language)
        finally:
            with suppress(OSError):
                target.rmdir()      # nothing was recorded: the next try can use the name
    return 0 if result["passed"] == result["of"] and result["all_tests"] else 1


if __name__ == "__main__":
    sys.exit(main())
