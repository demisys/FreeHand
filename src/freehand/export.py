"""A session's history from its journal, for the resume replay and the HTML export.

The journal records everything that happened, including what the model later cut from its own context. Attached
images are stored in the session's images/ directory in the order they were sent; each user entry says how many it
carried.
"""
from __future__ import annotations

import base64
import html
import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from freehand import __version__, session
from freehand.runtime import osutil
from freehand.runtime.agent import DISABLED_PYTHON, command_tail, image_mime
from freehand.runtime.filetools import NAMES as FILE_TOOLS

MAX_OUTPUT_LINES = 400


def _journal_lines(d: Path) -> Iterator[bytes]:
    # Only LF separates JSONL records. Unicode line separators can be part of the message being rewound.
    try:
        stream = (d / "log" / "journal.jsonl").open("rb")
    except FileNotFoundError:
        return
    with stream:
        yield from stream


def journal(d: Path) -> Iterator[dict[str, Any]]:
    for raw in _journal_lines(d):
        try:
            event = json.loads(raw.decode("utf-8"))
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def _args(raw: str, known: dict[str, Any] | None = None) -> dict[str, Any]:
    """A tool call's arguments from the journal. Before 0.1 the journal kept only the first 3000 characters of their
    JSON (with non-ASCII escaped, so a few hundred characters of Chinese); such a call is found whole in transcript.json
    when it is still there (`known`), otherwise its first string value is read as far as it goes ("_partial")."""
    try:
        args = json.loads(raw or "{}")
        return args if isinstance(args, dict) else {}
    except ValueError:
        pass
    if known and raw in known:
        return known[raw]
    m = re.match(r'\{"(\w+)": "', raw)
    if m:
        body = raw[m.end():]
        for cut in range(0, 8):                       # back off past a half-written escape at the cut
            try:
                return {m.group(1): json.loads('"' + body[:len(body) - cut] + '"'), "_partial": True}
            except ValueError:
                continue
    return {"_truncated": raw}


def user_text(text: str) -> str:
    """A message as the person wrote it: without the project context Freehand put before the first one (only there;
    a "</context>" inside a pasted text stays)."""
    if text.startswith("<context>"):
        text = text.split("</context>", 1)[1] if "</context>" in text else ""
    return text.strip()


OLD_TEXT_CUT = 4000                                    # before 0.1 the journal kept this many characters of a reply


def _known_calls(d: Path) -> dict[str, Any]:
    """Tool calls and replies still in transcript.json, keyed the way the old journal cut them, to restore them."""
    try:
        data = json.loads(osutil.read_text((d / "transcript.json")))
    except (OSError, ValueError):
        return {}
    out: dict[str, Any] = {}
    for it in (data.get("items") if isinstance(data, dict) else data) or []:
        if isinstance(it, dict) and it.get("role") == "assistant" and isinstance(it.get("content"), list):
            text = "".join(str(c.get("text") or "") for c in it["content"] if isinstance(c, dict))
            if len(text) > OLD_TEXT_CUT:
                out["text:" + text[:OLD_TEXT_CUT]] = text
        if isinstance(it, dict) and isinstance(it.get("arguments"), str):
            try:
                args = json.loads(it["arguments"])
            except ValueError:
                continue
            if isinstance(args, dict):
                out[json.dumps(args)[:3000]] = args
    return out


_KIND_FIRST = re.compile(rb'\A\s*\{\s*"kind"\s*:\s*"([^"\\]*)"')
_KIND_JOURNAL = re.compile(
    rb'\A\s*\{\s*"ts"\s*:\s*[^,}\s]+\s*,\s*(?:"turn"\s*:\s*[^,}\s]+\s*,\s*)?"kind"\s*:\s*"([^"\\]*)"')


def journal_kind(raw: bytes) -> bytes | None:
    """Skip huge records without decoding them when their kind is written up front."""
    m = _KIND_JOURNAL.match(raw) or _KIND_FIRST.match(raw)
    return m.group(1) if m else None


def asked_count(d: Path) -> int:
    """How many messages the person sent as turns, without rebuilding the timeline."""
    count = 0
    for raw in _journal_lines(d):
        if journal_kind(raw) not in (None, b"user", b"rewind"):
            continue
        try:
            ev = json.loads(raw.decode("utf-8"))
        except ValueError:
            continue
        kind = ev.get("kind")
        if kind == "user":
            if not ev.get("context_only") and not ev.get("queued"):
                count += 1
        elif kind == "rewind":
            n = max(0, int(ev.get("users") or 0))
            if n < count:
                count = n
    return count


def timeline(d: Path, events: Iterable[dict[str, Any]] | None = None, first: int = 0, *,
             image_offset: int | None = None, include_edits: bool = False) -> Iterator[dict[str, Any]]:
    """Entries: user, shared, assistant, reasoning, bash, python, not_run, file tools, view_image, finish, edit,
    interrupt, refusal, changes, step, turn_end. A rewind (Esc Esc) takes back everything from the message it went back
    before.
    Pass the number of images preceding this page as image_offset to include attachment paths."""
    entries = _timeline(d, journal(d) if events is None else events)
    if image_offset is not None:
        entries = _with_pictures(d, entries, image_offset)
    if not include_edits:
        entries = _without_edits(entries)
    for e in after_rewinds(_shift_checkpoints(entries), first):
        if e["kind"] == "apply_patch" and not e.get("native") and not (e.get("result") or {}).get("output"):
            # Older sessions stored the patch only in the call. A native call can lack a result if interrupted.
            e["legacy_patch"] = str(e["args"].get("patch") or e["args"].get("_truncated") or "")
        if e["kind"] == "python":
            result = e.get("result") or {}
            if not result.get("reset"):
                # Requests blocked by a hook, validation or interruption did not confirm a reset.
                e["args"].pop("reset", None)
            if result.get("interrupted"):
                e["stopped"] = True
        yield e


def _without_edits(entries: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Rewinds need the whole timeline in memory, not every patch in the journal."""
    for e in entries:
        if e["kind"] == "python":
            (e.get("result") or {}).pop("edits", None)
        yield e


def _shift_checkpoints(entries: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Mark the messages whose transcript position moved when a rejected compaction was reverted."""
    follow_ups: list[dict[str, Any]] = []
    for e in entries:
        if e["kind"] == "transcript_revert":
            # The restored prefix moved every follow-up since compaction. Their file checkpoints were
            # taken against the short prefix, and a repeated message can also match at the old offset.
            for message in follow_ups:
                message["checkpoint_shift"] = e["checkpoint_shift"]
            continue
        if e["kind"] == "compaction":
            follow_ups.clear()
        elif e["kind"] == "user" and not e.get("queued"):
            follow_ups.append(e)
        yield e


def after_rewinds(entries: Iterable[dict[str, Any]], first: int = 0) -> Iterator[dict[str, Any]]:
    """Apply the same turn boundaries to raw journal events and rendered timeline entries."""
    out: list[dict[str, Any]] = []
    starts: list[int] = []
    for e in entries:
        kind = e.get("kind")
        if kind == "rewind":
            n = max(0, int(e.get("users") or 0) - first)
            if n < len(starts):
                del out[starts[n]:]
                del starts[n:]
            continue
        if kind == "user" and not e.get("queued") and not e.get("context_only"):
            starts.append(len(out))
        out.append(e)
    yield from out


def turn_messages(d: Path) -> list[dict[str, Any]]:
    """The person's turn starts, with the first archive that predates a rewrite of each message."""
    turns = []
    archived = 0
    for event in timeline(d):
        if event["kind"] == "user" and not event.get("queued"):
            turns.append(event)
        elif (event["kind"] == "compaction" and event.get("reason") == "manual"
              or event["kind"] == "edit" and event.get("archive")):
            # A manual summary at the front can include turns *after* a retained message, and the model's rewind has
            # removed some of them.
            for turn in turns[archived:]:
                turn["archive"] = event.get("archive")
            archived = len(turns)
    return turns


def _timeline(d: Path, events: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    pending: dict[str, Any] | None = None
    # Only old, clipped entries need a (potentially large) transcript to recover the missing text.
    known = None
    for ev in events:
        kind = ev.get("kind")
        if kind in ("user", "interrupt", "assistant", "rewind") and pending:   # a tool call that never got a result
            pending["stopped"] = kind == "interrupt"
            yield pending
            pending = None
        if kind == "user":
            text = str(ev.get("text", ""))
            images = int(ev.get("images") or 0)
            if ev.get("context_only"):
                yield {"kind": "shared", "text": text, "images": images}
            else:
                yield {"kind": "user", "text": user_text(text), "queued": bool(ev.get("queued")),
                       "images": images, "ts": ev.get("ts")}
        elif kind == "assistant":
            text = str(ev.get("text", ""))
            if len(text) == OLD_TEXT_CUT and known is None:
                known = _known_calls(d)
            whole = known.get("text:" + text) if known and len(text) == OLD_TEXT_CUT else None
            yield {"kind": "assistant", "text": whole or text, "partial": len(text) == OLD_TEXT_CUT and not whole,
                   "ts": ev.get("ts"), "turn": ev.get("turn")}
        elif kind == "tool_call":
            if pending:
                yield pending
                pending = None
            raw = str(ev.get("args") or "")
            if len(raw) == 3000 and known is None:
                known = _known_calls(d)
            args = _args(raw, known)
            if ev.get("not_run") or ev.get("tool") == DISABLED_PYTHON:
                # No command result follows a disabled call. Older journals kept the label but not the diagnostic.
                yield {"kind": "not_run", "name": ev["tool"], "args": args, "ts": ev.get("ts"),
                       "output": str(ev.get("not_run") or "The Python tool was disabled.")}
            elif ev.get("tool") == "finish":          # sessions recorded while the model ended a task with finish
                yield {"kind": "finish", "summary": str(args.get("summary", "")), "partial": bool(args.get("_partial")),
                       "ts": ev.get("ts")}
            elif ev.get("tool") in ("bash", "python", "view_image", "request_user_input", *FILE_TOOLS):
                # Arbitrary tool names must not become timeline kinds such as not_run or rewind.
                pending = {"kind": ev["tool"], "args": args, "result": None, "called": ev.get("ts")}
                if ev.get("native"):
                    pending["native"] = True
        elif kind == "tool_result":
            if pending and pending["kind"] == ev.get("tool"):
                pending["result"] = ev
                yield pending
                pending = None
        elif kind == "transcript_revert" and ev.get("checkpoint_shift"):
            yield {"kind": kind, "checkpoint_shift": ev["checkpoint_shift"]}
        elif kind == "transcript_edit":
            yield {"kind": "edit", "you": ev.get("when") == "between turns", "before": ev.get("items_before"),
                   "after": ev.get("items_after"), "tokens_before": ev.get("tokens_before"),
                   "tokens_after_est": ev.get("tokens_after_est"), "images_before": ev.get("images_before"),
                   "images_after": ev.get("images_after"), "viewed": ev.get("viewed"),
                   "rewound_to": ev.get("rewound_to"), "archive": ev.get("archive")}
        elif kind in ("compaction", "compaction_failed"):
            yield {"kind": kind, **{k: ev.get(k) for k in ("tokens_before", "estimated_tokens_after", "error",
                                                           "archive", "reason")}}
        elif kind == "interrupt":
            yield {"kind": "interrupt", "ts": ev.get("ts")}
        elif kind == "reasoning":
            yield {"kind": "reasoning", "text": str(ev.get("text", "")), "ts": ev.get("ts")}
        elif kind == "changes":                      # the files a turn changed, as the web interface recorded them
            yield {"kind": "changes", "files": ev.get("files") or [], "commit": ev.get("commit"), "to": ev.get("to")}
        elif kind == "rewind":
            yield {"kind": "rewind", "users": ev.get("users")}
        elif kind == "refusal":
            yield {"kind": "refusal", "details": ev.get("details")}
        elif kind == "turn_resume":
            yield {"kind": kind, "ts": ev.get("ts")}
        elif kind == "turn_end":
            yield {"kind": kind, "turn": ev.get("turn"), "status": ev.get("status"), "summary": ev.get("summary", ""),
                   "ts": ev.get("ts")}
        elif kind == "model_call":
            yield {"kind": "step", **{k: ev.get(k) for k in ("model", "input_tokens", "cached_tokens", "output_tokens")}}
    if pending:
        yield pending


def command_source(name: str, args: dict[str, Any]) -> str:
    if name in FILE_TOOLS:
        if name == "apply_patch":
            patch = str(args.get("patch")).replace("\r\n", "\n")
            headers = r"^\*\*\* (?:Add|Update|Delete) File: (.+)(?:\n\*\*\* Move to: (.+))?"
            return ", ".join(f"{src} → {dst}" if dst else src for src, dst in re.findall(headers, patch, re.M))
        return str(args.get("path") or "")
    return str(args.get("code" if name == "python" else "command") or args.get("_truncated") or "")


def command_status(result: dict[str, Any]) -> str:
    if result.get("interrupted"):
        return "interrupted"
    if result.get("crashed") or (result.get("killed") and result.get("tool") == "python"):
        return command_tail(result)[1:-1]
    return "killed (timeout)" if result.get("killed") else f"exit {result.get('exit_code')}"


def command_output(entry: dict[str, Any]) -> str:
    """The full output, without the command or Python marker the file starts with."""
    result = entry.get("result") or {}
    if not result.get("output"):
        return ""
    try:
        path = Path(result["output"])
        size = result.get("output_bytes")
        if isinstance(size, int) and size >= 0:
            with path.open("rb") as log:
                text = log.read(min(size, path.stat().st_size)).decode("utf-8", errors="replace")
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return ""
    if result.get("tool") in FILE_TOOLS:
        return text
    command = entry["args"].get("command")
    prefix = f"$ {command}\n" if isinstance(command, str) else None
    return text[len(prefix):] if prefix and text.startswith(prefix) else text.split("\n", 1)[-1]


def _with_pictures(d: Path, entries: Iterable[dict[str, Any]], image_offset: int) -> Iterator[dict[str, Any]]:
    # A rewind keeps the original files. Bind by number before filtering: timestamps can coincide, and
    # a missing file must not shift another message's attachment into its place.
    images = {int(p.stem): p for p in stored_images(d) if p.stem.isdecimal()}
    number = image_offset + 1
    for e in entries:
        if e["kind"] in ("user", "shared"):
            end = number + e["images"]
            if e["kind"] == "user":
                e["pictures"] = [images[i] for i in range(number, end) if i in images]
            number = end
        yield e


def stored_images(d: Path) -> list[Path]:
    folder = d / "images"
    return sorted(folder.iterdir()) if folder.is_dir() else []


def store_image(d: Path, data: bytes) -> Path:
    folder = d / "images"
    folder.mkdir(parents=True, exist_ok=True)
    ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}.get(image_mime(data), ".bin")
    number = max((int(p.stem) for p in folder.iterdir() if p.stem.isdecimal()), default=0) + 1
    while True:
        path = folder / f"{number:04d}{ext}"
        try:
            with path.open("xb") as stream:
                stream.write(data)
            return path
        except FileExistsError:                         # another writer may have chosen this number meanwhile
            number += 1


# ---- HTML -------------------------------------------------------------------------------------------------------- #
# The page reads as the conversation does in the app: its colours (web/app.css, which a test holds these to), its
# column and its folded work.
LIGHT = {"bg": "#ffffff", "side": "#f7f7f8", "ink": "#18181b", "soft": "#3f3f46", "muted": "#5c5c65",
         "faint": "#6e6e77", "hair": "#e4e4e7", "codebg": "#f6f6f7", "red": "#dc2626", "ok": "#16803c",
         "link": "#007387", "syntax-keyword": "#a33b75", "syntax-string": "#26734d", "syntax-number": "#956218",
         "syntax-function": "#6550ad", "syntax-type": "#28618b"}
DARK = {"bg": "#0f0f11", "side": "#141417", "ink": "#ededef", "soft": "#c9c9cf", "muted": "#a4a4ad", "faint": "#84848f",
        "hair": "#27272d", "codebg": "#151518", "red": "#f87171", "ok": "#4ade80", "link": "#0096af",
        "syntax-keyword": "#e5a0cb", "syntax-string": "#8bc7a3", "syntax-number": "#d7b87a",
        "syntax-function": "#baa7ed", "syntax-type": "#89bddd"}


def _vars(palette: dict[str, str]) -> str:
    return " ".join(f"--{name}:{value};" for name, value in palette.items())


CSS = (":root { color-scheme:light dark; " + _vars(LIGHT) + " }\n"
       "@media (prefers-color-scheme: dark) { :root { " + _vars(DARK) + " } }\n" + """
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); overflow-wrap:break-word; font:14px/1.65 -apple-system,
  BlinkMacSystemFont,"Segoe UI","Helvetica Neue","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif; }
main { max-width:808px; margin:0 auto; padding:48px 24px 64px; }
a { color:var(--link); text-decoration:none; } a:hover { text-decoration:underline; text-underline-offset:2px; }
header { padding-bottom:20px; margin-bottom:32px; border-bottom:1px solid var(--hair); }
header h1 { font-size:20px; font-weight:600; line-height:1.35; letter-spacing:-.01em; margin:0 0 8px; }
.meta { color:var(--muted); font-size:13px; line-height:1.6; font-variant-numeric:tabular-nums; }
.meta + .meta { color:var(--faint); }
.entry { margin:16px 0; }
.mine { display:flex; flex-direction:column; align-items:flex-end; }
.entry:not(.mine) + .mine { margin-top:40px; }
.you { max-width:80%; background:color-mix(in srgb, var(--ink) 7%, var(--bg)); border-radius:16px; padding:8px 14px;
  white-space:pre-wrap; overflow-wrap:anywhere; }
.you:empty { display:none; }
.mine img.att { max-width:80%; }
@media (max-width:600px) { .you, .mine img.att { max-width:92%; } }
.label { font-size:12px; color:var(--faint); margin-bottom:4px; }
code, pre { font-family:ui-monospace,"SF Mono",Menlo,Consolas,"Liberation Mono",monospace; }
.reply > :first-child { margin-top:0; } .reply > :last-child { margin-bottom:0; }
.reply :is(h1,h2,h3,h4) { font-weight:600; line-height:1.35; margin:20px 0 8px; }
.reply h1 { font-size:1.4em; } .reply h2 { font-size:1.2em; } .reply h3 { font-size:1.08em; }
.reply h4 { font-size:1em; }
.reply p { margin:10px 0; } .reply :is(ul,ol) { margin:10px 0; padding-left:24px; } .reply li { margin:4px 0; }
.reply blockquote { margin:10px 0; padding-left:14px; border-left:2px solid var(--hair); color:var(--muted); }
.reply hr { border:0; border-top:1px solid var(--hair); margin:18px 0; }
.reply :not(pre) > code { font-size:.88em; border-radius:6px; padding:1.5px 5px;
  background:color-mix(in srgb, var(--ink) 6.5%, transparent); }
.reply table { display:block; overflow-x:auto; border-collapse:collapse; font-size:13px; margin:12px 0; }
.reply :is(th,td) { border-bottom:1px solid var(--hair); padding:6px 16px 6px 0; text-align:left; vertical-align:top; }
.reply th { font-weight:600; color:var(--muted); font-size:12px; white-space:nowrap; }
.code { margin:12px 0; border:1px solid var(--hair); border-radius:12px; background:var(--codebg); overflow:hidden; }
.code .lang { padding:7px 14px 0; font-size:12px; color:var(--muted); }
.code pre { margin:0; padding:10px 14px 12px; overflow-x:auto; font-size:13px; line-height:1.6; }
.code .lang + pre { padding-top:4px; }
summary { cursor:pointer; list-style:none; } summary::-webkit-details-marker { display:none; }
summary::after { content:"›"; color:var(--faint); transition:transform .12s; }
details[open] > summary::after { transform:rotate(90deg); }
summary:focus-visible { outline:2px solid var(--link); outline-offset:2px; border-radius:6px; }
.work > summary { display:inline-flex; gap:8px; font-size:13px; color:var(--muted); padding:2px 0; }
.work > summary span + span::before { content:"·"; margin-right:8px; color:var(--faint); }
.work > summary:hover, .tool > summary:hover { color:var(--ink); }
.work > .steps { margin:8px 0 24px; padding-left:16px; border-left:1px solid var(--hair); }
.work > .steps > .entry { margin:12px 0; } .work > .steps > .entry:has(> .tool) { margin:2px 0; }
.tool > summary { display:flex; gap:8px; align-items:baseline; padding:3px 0; font-size:13px; color:var(--soft); }
.tool .name { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0; }
.tool .name code { font-size:12px; }
.tool .side { color:var(--faint); font-size:12px; white-space:nowrap; font-variant-numeric:tabular-nums; }
.tool .side.bad { color:var(--red); }
.tool .body { padding:4px 0 10px; }
.tool .body pre.out:first-child { background:none; border-color:transparent; padding:0; color:var(--soft); }
pre.out { margin:8px 0 0; padding:9px 12px; background:var(--codebg); border:1px solid var(--hair); border-radius:8px;
  font-size:12px; line-height:1.55; white-space:pre-wrap; overflow-wrap:anywhere; color:var(--muted); }
.diff { font:12px/1.6 ui-monospace,"SF Mono",Menlo,Consolas,monospace; overflow-x:auto; margin-top:8px; padding:6px 0;
  border:1px solid var(--hair); border-radius:8px; }
.diff div { white-space:pre; padding:0 12px; min-width:max-content; }
.diff .a { background:color-mix(in srgb, var(--ok) 14%, transparent); }
.diff .d { background:color-mix(in srgb, var(--red) 14%, transparent); }
.diff .f { color:var(--faint); }
.t-k { color:var(--syntax-keyword); } .t-s { color:var(--syntax-string); } .t-n { color:var(--syntax-number); }
.t-f { color:var(--syntax-function); } .t-t { color:var(--syntax-type); }
.t-c { color:var(--muted); font-style:italic; }
.note { color:var(--faint); font-size:12px; margin:16px 0; }
.done { border-left:2px solid var(--ok); padding-left:14px; }
img.att { max-width:100%; border-radius:8px; border:1px solid var(--hair); margin-top:8px; display:block; }
footer { color:var(--faint); font-size:12px; margin-top:56px; padding-top:16px; border-top:1px solid var(--hair); }
""")

HIGHLIGHT_LIMIT = 60_000                                # characters: a pasted log is not worth a lexer's time


def _code(text: str, language: str) -> str:
    """Code as HTML, coloured by the same few roles the app colours."""
    from pygments.lexers import get_lexer_by_name
    from pygments.token import Token
    from pygments.util import ClassNotFound
    try:
        if not language or len(text) > HIGHLIGHT_LIMIT:
            return html.escape(text)
        lexer = get_lexer_by_name(language, stripnl=False, ensurenl=False)
    except ClassNotFound:
        return html.escape(text)
    # the first that holds a token's type: the narrower ones come before those they are part of
    roles = ((Token.Comment, "c"), (Token.Operator.Word, "k"), (Token.Keyword.Type, "t"), (Token.Keyword, "k"),
             (Token.Literal.Number, "n"), (Token.Literal.String, "s"), (Token.Name.Function, "f"),
             (Token.Name.Decorator, "f"), (Token.Name.Class, "t"), (Token.Name.Exception, "t"), (Token.Name.Tag, "k"),
             (Token.Name.Attribute, "t"))
    out = []
    for kind, piece in lexer.get_tokens(text):
        role = next((name for held, name in roles if kind in held), "")
        out.append(f'<span class="t-{role}">{html.escape(piece)}</span>' if role else html.escape(piece))
    return "".join(out)


def _fence(self: Any, tokens: Any, idx: int, options: Any, env: Any) -> str:
    language = (tokens[idx].info or "").split(maxsplit=1)
    name = language[0] if language else ""
    label = f'<div class="lang">{html.escape(name)}</div>' if name else ""
    code = _code(tokens[idx].content.rstrip("\n"), name)
    return f'<div class="code">{label}<pre><code>{code}</code></pre></div>\n'


def _link(self: Any, tokens: Any, idx: int, options: Any, env: Any) -> str:
    """A link to a file of the project leads nowhere from a page that was sent to someone: only its words are kept."""
    if tokens[idx].type == "link_open":
        env["file"] = not re.match(r"(?:https?:|mailto:|#)", str(tokens[idx].attrs.get("href", "")), re.I)
    if env["file"]:
        return ""
    return self.renderToken(tokens, idx, options, env)


def _md(text: str) -> str:
    from markdown_it import MarkdownIt
    md = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table").enable("strikethrough")
    for rule, draw in (("fence", _fence), ("code_block", _fence), ("link_open", _link), ("link_close", _link)):
        md.add_render_rule(rule, draw)
    return md.render(text)


def _img(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    mime = image_mime(data)
    if not mime or len(data) > 8_000_000:
        return ""
    return f'<img class="att" alt="{html.escape(path.name)}" src="data:{mime};base64,{base64.b64encode(data).decode()}">'


def _tool(name: str, side: str, body: str, bad: bool = False, code: bool = False) -> str:
    """One step: what it was for, or the command itself (`code`) when the model did not say."""
    words = f"<code>{html.escape(name)}</code>" if code else html.escape(name)
    return (f'<details class="tool"><summary><span class="name">{words}</span>'
            f'<span class="side{" bad" if bad else ""}">{html.escape(side)}</span></summary>'
            f'<div class="body">{body}</div></details>')


def _folded(turn: list[tuple[str, str]], took: float) -> list[str]:
    """A turn as the app shows it: everything up to its last step in one line, then the reply. With no reply after
    the work, the work is all there is to read, and stays open."""
    last = max((i for i, (kind, _) in enumerate(turn) if kind in ("step", "failed")), default=-1)
    if last < 0:
        return [text for _, text in turn]
    from freehand.tui import duration
    steps = sum(kind in ("step", "failed") for kind, _ in turn)
    failed = sum(kind == "failed" for kind, _ in turn)
    open_ = "" if any(kind == "reply" for kind, _ in turn[last + 1:]) else " open"
    label = (f"<span>{'Worked for ' + duration(took) if took >= 1 else 'Worked'}</span>"
             f"<span>{steps} step{'' if steps == 1 else 's'}</span>"
             + (f"<span>{failed} failed</span>" if failed else ""))
    inside = "\n".join(text for _, text in turn[:last + 1])
    return [f'<details class="entry work"{open_}><summary>{label}</summary><div class="steps">{inside}</div></details>',
            *(text for _, text in turn[last + 1:])]


def _diff(patch: str) -> str:
    rows = []
    for line in patch.splitlines():
        if line in ("*** Begin Patch", "*** End Patch"):
            continue
        cls = "f" if line.startswith("***") or line.startswith("@@") else "a" if line.startswith("+") else \
            "d" if line.startswith("-") else ""
        rows.append(f'<div class="{cls}">{html.escape(line) or " "}</div>')
    return f'<div class="diff">{"".join(rows)}</div>'


def export_html(d: Path) -> str:
    s = session.info(d)
    meta = s.get("meta") or {}
    try:
        cfg = json.loads(osutil.read_text((d / "config.json")))
    except (OSError, ValueError):
        cfg = {}
    session_title = html.escape(s.get("title") or d.name)
    cwd = Path(str(s.get("cwd") or "/"))

    def rel(path: str) -> str:
        p = Path(path)
        return str(p.relative_to(cwd)) if p.is_absolute() and p.is_relative_to(cwd) else path

    out: list[str] = []
    turn: list[tuple[str, str]] = []                      # (kind, html) since the person's latest message
    began = ended = 0.0

    def step(ok: bool, text: str) -> None:
        turn.append(("step" if ok else "failed", f'<div class="entry">{text}</div>'))

    for e in timeline(d, image_offset=0):
        k = e["kind"]
        if k == "user":
            out += _folded(turn, ended - began if began else 0)
            turn = []
            began = ended = float(e.get("ts") or 0)
            pics = "".join(_img(p) for p in e["pictures"])
            # as in the app: what the person sent is a bubble on the right, which says whose it is without a label
            label = '<div class="label">Sent while the model worked</div>' if e.get("queued") else ""
            out.append(f'<div class="entry mine">{label}<div class="you">{html.escape(e["text"])}</div>{pics}</div>')
            continue
        ended = max(ended, float(e.get("ts") or 0))
        if k == "shared":
            turn.append(("shared", f'<div class="entry"><div class="label">You · shared output</div><pre class="out">'
                       f'{html.escape(e["text"])}</pre></div>'))
        elif k == "assistant":
            turn.append(("reply", f'<div class="entry reply">{_md(e["text"])}</div>'))
        elif k == "not_run":
            args = html.escape(json.dumps(e["args"], ensure_ascii=False, indent=2))
            body = f'<pre class="out">{args}</pre><pre class="out">{html.escape(e["output"])}</pre>'
            title = " ".join(str(e["args"].get("description") or "").split())
            step(False, _tool(e["name"] + (f": {title}" if title else ""), "not run", body, True))
        elif k in ("bash", "python"):
            r = e.get("result") or {}
            command = command_source(k, e["args"])
            ok = r.get("exit_code") == 0 and not r.get("killed")
            side = command_status(r) + (
                f" · {r.get('duration_s')}s" if r.get("duration_s") is not None else "") if r else "interrupted"
            lines = command_output(e).rstrip("\n").splitlines()
            if len(lines) > MAX_OUTPUT_LINES:
                half = MAX_OUTPUT_LINES // 2
                lines = lines[:half] + [f"… {len(lines) - MAX_OUTPUT_LINES} lines …"] + lines[-half:]
            prompt = "$ " if k == "bash" else ""
            body = (f'<pre class="out"><code>{prompt}{_code(command, k)}</code></pre>'
                    + (f'<pre class="out">{html.escape(chr(10).join(lines))}</pre>' if lines else ""))
            said = " ".join(str(e["args"].get("description") or "").split())
            title = said or next((line.strip() for line in command.splitlines() if line.strip()), "")
            if k == "python":
                title = ("Python · reset: " if r.get("reset") is True else "Python: ") + title
            took = f"{r['duration_s']}s" if r.get("duration_s") is not None else ""
            failed = bool(r) and not ok                      # one that was interrupted did not fail
            step(not failed, _tool(title, took if ok else side, body, failed, code=not said and k == "bash"))
        elif k in FILE_TOOLS and "legacy_patch" not in e:
            r = e.get("result") or {}
            ok = r.get("exit_code") == 0
            title = command_source(k, e["args"])
            lines = command_output(e).splitlines()
            if len(lines) > MAX_OUTPUT_LINES:
                lines = lines[:MAX_OUTPUT_LINES] + [f"… {len(lines) - MAX_OUTPUT_LINES} more lines"]
            side = "" if ok else command_status(r) if r else "interrupted"
            failed = bool(r) and not ok
            step(not failed, _tool(f"{k}: {title}", side, _diff("\n".join(lines)), failed))
        elif "legacy_patch" in e:
            r = e.get("result") or {}
            patch = e["legacy_patch"]
            files = r.get("files") or [ln.split(":", 1)[1].strip() for ln in patch.splitlines()
                                        if ln.startswith(("*** Update File:", "*** Add File:", "*** Delete File:"))]
            adds = sum(1 for ln in patch.splitlines() if ln.startswith("+"))
            dels = sum(1 for ln in patch.splitlines() if ln.startswith("-"))
            failed = bool(r) and r.get("ok") is False
            body = _diff(patch)
            if r.get("error"):
                body += f'<pre class="out">{html.escape(str(r["error"]))}</pre>'
            side = f"+{adds} −{dels}" if r and not failed else "failed" if failed else "interrupted"
            step(not failed, _tool("Edit " + ", ".join(rel(f) for f in files), side, body, failed))
        elif k == "view_image":
            r = e.get("result") or {}
            path = Path(str(r.get("path") or e["args"].get("path") or ""))
            ok = r.get("ok", True) is not False
            step(ok, _tool("View " + rel(str(path)), "", _img(path) if ok else "", not ok))
        elif k == "finish":
            cut = '<p class="note">… the rest of this reply was not kept in the log</p>' if e.get("partial") else ""
            turn.append(("reply", f'<div class="entry done reply">{_md(e["summary"])}{cut}</div>'))
        elif k == "edit" and e.get("viewed"):
            from freehand.ui import viewed_note
            step(True, _tool("View " + viewed_note(e["viewed"]), "", ""))
        elif k == "edit":
            who = "You edited the context" if e["you"] else "The model edited its context"
            from freehand.ui import edit_note
            turn.append(("note", f'<div class="note">✂ {who}: {html.escape(edit_note(e))}</div>'))
        elif k in ("compaction", "compaction_failed"):
            from freehand.ui import compaction_note
            turn.append(("note", f'<div class="note">{html.escape(compaction_note(e))}</div>'))
        elif k == "interrupt":
            turn.append(("note", '<div class="note">Interrupted</div>'))
        elif k == "refusal":
            turn.append(("note", '<div class="note">The model declined to continue</div>'))
    out += _folded(turn, ended - began if began else 0)
    stats = []
    if meta:
        def count(n: Any, word: str) -> str:
            return f"{int(n or 0):,} {word}{'' if int(n or 0) == 1 else 's'}"

        inp = int(meta.get("input_tokens") or 0)
        cached = f" ({100 * int(meta.get('cached_tokens') or 0) / inp:.0f}% cached)" if inp else ""
        plan = meta.get("auth") in session.PLAN_SIGN_INS
        stats = [count(meta.get("model_calls"), "model call"), count(meta.get("tool_calls"), "tool call"),
                 f"{inp:,} tokens in{cached}", f"{int(meta.get('output_tokens') or 0):,} out"]
        if meta.get("cost_known", True):
            cost = f"${float(meta.get('cost_usd') or 0):.2f}"
            stats.append(f"≈{cost} at API prices" if plan else cost)
        else:
            stats.append("cost unknown")
        if meta.get("transcript_edits"):
            stats.append(count(meta["transcript_edits"], "context edit"))
    started = str(s.get("created") or "").replace("T", " ")[:16]
    about = [str(cfg.get("model") or ""), str(cfg.get("reasoning_effort") or ""), str(s.get("cwd") or ""), started]
    facts = [" · ".join(filter(None, line)) for line in (about, stats)]
    head = (f"<header><h1>{session_title}</h1>"
            + "".join(f'<div class="meta">{html.escape(line)}</div>' for line in facts if line) + "</header>")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{session_title} · Freehand</title><style>{CSS}</style></head><body><main>{head}"
            + "\n".join(out)
            + f"<footer>Exported from Freehand {__version__} on {time.strftime('%Y-%m-%d %H:%M')} · session "
              f"{html.escape(d.name)}</footer></main></body></html>\n")
