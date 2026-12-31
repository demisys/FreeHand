"""Tool-pair and image edits for transcript.json. Also runs standalone under the workspace's python3."""
from __future__ import annotations

import json
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Union


Item = dict[str, Any]
Keep = Union[str, tuple[str, int, int]]
RESPONSE_CALLS = ("function_call", "custom_tool_call")
RESPONSE_RESULTS = tuple(kind + "_output" for kind in RESPONSE_CALLS)
# Only the final line of a native tool result identifies a pair, never a marker printed by the command.
_LABEL = re.compile(r"\n\[tool (\d+\.\d+)\]\Z")
_IMAGE_REF = re.compile(r"(\d+\.\d+)\.\d+")
_TURN_RANGE = re.compile(r"([1-9][0-9]*)-([1-9][0-9]*)?")

REASONING_EDITS = (
    "\nWhen you edit the conversation, the framework automatically discards all reasoning blocks from the earliest\n"
    "point you change onward. Before saving, preserve important conclusions, decisions, findings and outstanding\n"
    "work in the remaining conversation or tool summaries. Do not duplicate information that is already available.\n"
)

# With `context_rewind`, instead of what prompt.md says about editing the transcript, from the first of these lines up
# to the second.
REWIND_SECTION = ("Your editable context is stored in ", "After each turn the framework appends ")
REWIND_QUESTION_TOKENS = 100_000    # the guide names this number, too
REWIND_QUESTIONS = {
    "after_call": "{tokens:,} tokens added over {turns} turns since the start or your last rewind. Given what is left "
                  "to do, would keeping the history or rewinding cost less over the work ahead?",
    "with_request": "New request. {tokens:,} tokens added over {turns} turns since the start or your last rewind. "
                    "Given what this request needs, would keeping the history or rewinding cost less over the work "
                    "ahead?"}
# The guide's costs follow the model. They are no reason to retell a conversation that its provider keeps.
REWIND_COSTS = re.compile(r"Copying a token costs \d+ reads, writing one\s\d+, and fetching it again \d+ plus")
IN_BASH = ("```bash\npython3 \"$FREEHAND_CONTEXT\" <<'PY'", "PY\n```")
REWIND_GUIDE = """\
You manage your own context through Freehand, the framework that runs your tool calls. Nothing leaves the conversation
unless you remove it, and every turn rereads all of it, mostly from a cache, however much room remains.

A rewind cuts the conversation back to the end of an earlier turn and goes on from there with your notes. The time to
weigh one is when a request arrives or, within a long task, when a part of it is settled. For every further 100,000
tokens, Freehand asks about it in a line beginning `[harness]`, once after a call and once with a new request. Finished
work that the rest does not build on can go. If the next step builds on the last one, or only a short answer remains,
there is little to gain.

Cutting 100,000 tokens saves two million cached reads over 20 turns. Copying a token costs {copy} reads, writing one
{write}, and fetching it again {copy} plus a new call. In long series of independent tasks, sessions that were asked
every 50,000 or 100,000 tokens were about 30% cheaper as a whole, although a third of what was cut was read again.
Where each step kept building on the same few files, rewinding saved nothing.

Results end with references: `[tool 35.1]` is the first call of turn 35. A turn is one reply with its calls and
results, and turn numbers go on counting after a rewind. Name the last turn to keep, or 0 to cut after the first user
message. The turn must have a result that is still in the conversation, so a reply without calls or an earlier rewind
cannot be named:

{rewind_start}
context.rewind(12, "Report 3: parse_header() in parser.py now accepts empty input; test_empty_header passes. "
               "To do: the same in parse_footer(). Map: parser.py read_block() 88-140. Copy: 18.2 is its tests.",
               keep=[("18.2", 40, 60)])
{rewind_end}

All of turn 12 stays. After it come your notes, then copies of the results in `keep`: here lines 40 to 60 of `18.2`,
counted from 1 in the result as shown; `"18.2"` alone copies all of it. `keep` takes only results from after the cut.
If the current request was cut, it is repeated after them; earlier requests are not. Everything else after turn 12 is
gone, including reasoning, images, and earlier notes and copies.

Your notes are all that remains of that work, and of earlier notes that you cut. To keep earlier notes, name a turn
with a result after them and write only what is new. For each request, record what was asked, the files and functions
you changed, why, and how you verified it; then what is still to do. Carry over instructions from earlier requests that
still apply, and what you have learned about the task that no file records. Add a map of the code that you may return
to: file, function, line numbers.

Make a rewind the only tool call of your reply. If the call succeeds, it is discarded with the rest of that reply. If
it fails, nothing is rewound. Files, Python variables and background tasks are unchanged.

Copies cannot be referenced, but the full output of every call stays in {outputs_path}, for example t015_c1.txt for
`15.1`.

To view images, call `context.view("before.png", "after.png")` separately from rewinding. You will see each as
{image_part} on the next turn.

"""


def rewind_prompt(prompt: str, copy_reads: int, write_reads: int, bash: bool) -> str:
    """prompt.md with the guide to rewinding, which says what a copied and a written token cost in cached reads, and
    shows the call for sessions that only have *bash*. A prompt that the person has rewritten stays as it is."""
    start, end = (prompt.find(line) for line in REWIND_SECTION)
    if not 0 <= start < end:
        return prompt
    frame = IN_BASH if bash else ("```python", "```")
    guide = (REWIND_GUIDE.replace("{copy}", str(copy_reads)).replace("{write}", str(write_reads))
             .replace("{rewind_start}", frame[0]).replace("{rewind_end}", frame[1]))
    return prompt[:start] + guide + prompt[end:]


def without_costs(prompt: str) -> str:
    return REWIND_COSTS.sub("", prompt)


def example_frame(python_repl: str) -> tuple[str, str]:
    """Wrap the shared trim example in the syntax for the session's editing tool."""
    if python_repl == "stateful":
        return ("Use the Python tool's predefined `context`. Prefer a single cell when you know what to keep.\n"
                "You can work across cells, but scratch output still costs input tokens until you save.\n"
                "`context.save()` removes every successful Python cell and its output from the start of the trim\n"
                "through the save.\n\n```python", "```")
    if python_repl == "stateless":
        return ("Use the Python tool's predefined `context` and complete the trim in one Python call.\n"
                "`context.save()` removes the successful editing call and its output.\n\n```python", "```")
    return ("Complete the trim in one bash call. `context.save()` removes the successful editing call and its output."
            f"\n\n{IN_BASH[0]}", IN_BASH[1])


def valid_call_id(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parts(item: Item) -> list[Item]:
    if item.get("tool_calls"):
        return item["tool_calls"]
    if isinstance(item.get("content"), list) and not item.get("type"):
        return item["content"]
    return [item]


def _result(part: Item) -> tuple[str | None, re.Match[str] | None]:
    if part.get("type") in RESPONSE_RESULTS:
        key, text = part.get("call_id"), part.get("output")
    elif part.get("type") == "tool_result":
        key, text = part.get("tool_use_id"), part.get("content")
    elif part.get("role") == "tool":
        key, text = part.get("tool_call_id"), part.get("content")
    else:
        return None, None
    return key, _LABEL.search(text) if isinstance(text, str) else None


def result_refs(item: Item) -> Iterator[str]:
    for part in _parts(item):
        if isinstance(part, dict):
            _, match = _result(part)
            if match:
                yield match[1]


def _pairs(items: list[Item]) -> Iterator[tuple[str, Item, Item, str]]:
    # Calls can precede a whole run of results, and another turn can reuse a provider's ID.
    pending: dict[str, Item | None] = {}
    for item in items:
        for part in _parts(item):
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind in RESPONSE_CALLS or kind == "tool_use" or item.get("tool_calls"):
                key = part.get("call_id" if kind in RESPONSE_CALLS else "id")
                # A reused ID is only unambiguous after the previous call has been answered.
                if valid_call_id(key):
                    pending[key] = None if key in pending else part
                continue
            key, match = _result(part)
            call = pending.pop(key, None) if valid_call_id(key) else None
            if call and match:
                yield match[1], call, part, match.string[:match.start()]


SUMMARY = "[Tool summary] "


def _summary(result: Item, text: str) -> Item:
    text = SUMMARY + text
    if result.get("type") in RESPONSE_RESULTS:
        return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    if result.get("type") == "tool_result":
        return {"role": "assistant", "content": [{"type": "text", "text": text}]}
    return {"role": "assistant", "content": text}


def image_label(info: Item) -> str:
    return f"[image {info['ref']}] {info['name']}"


def map_content(item: Item, edit: Callable[[list[Item]], list[Item]]) -> Item:
    """Visit native message and result parts, never arbitrary tool inputs or argument dictionaries."""
    key = "output" if item.get("type") in RESPONSE_RESULTS else "content"
    parts = item.get(key)
    if not isinstance(parts, list):
        return item
    kept = edit(parts)
    for i, part in enumerate(kept):
        if isinstance(part, dict) and part.get("type") == "tool_result":
            result = map_content(part, edit)
            if result is not part:
                if kept is parts:
                    kept = parts.copy()
                kept[i] = result
    if kept is parts:
        return item
    # Removing the last image must not leave its enclosing call unanswered.
    if not kept and (key == "output" or item.get("type") == "tool_result" or item.get("role") == "tool"):
        return {**item, key: ""}
    return {**item, key: kept}


def _view_spans(parts: list[Item]) -> Iterator[tuple[int, int, Item]]:
    # A person's attachment can have exactly the same caption and bytes. Only view() marks its own parts.
    for i, part in enumerate(parts):
        if not isinstance(part, dict) or part.get("type") not in ("input_image", "image_url", "image"):
            continue
        info = part.get("_context_image")
        if not isinstance(info, dict) or not _IMAGE_REF.fullmatch(str(info.get("ref"))):
            continue
        caption = parts[i - 1] if i else None
        labelled = (isinstance(caption, dict) and caption.get("type") in ("input_text", "text")
                    and "name" in info and caption.get("text") == image_label(info))
        yield i - int(labelled), i + 1, info


def view_owners(item: Item) -> set[str]:
    """Only standalone views follow their tools. Mixed messages can still start a user request."""
    parts = item.get("content")
    if item.get("role") != "user" or not isinstance(parts, list):
        return set()
    spans = list(_view_spans(parts))
    if sum(end - start for start, end, _ in spans) != len(parts):
        return set()
    return {info["ref"].rsplit(".", 1)[0] for _, _, info in spans}


def _trim_images(items: list[Item], owners: set[str], remove: set[str], keep: set[str]) -> list[Item]:
    missing = remove | keep
    seen: set[str] = set()

    def trim(parts: list[Item]) -> list[Item]:
        drop = set()
        for start, end, info in _view_spans(parts):
            ref = info["ref"]
            if ref.rsplit(".", 1)[0] not in owners and ref not in remove:
                continue
            if ref in seen:
                raise ValueError(f"Duplicate image reference {ref}")
            seen.add(ref)
            missing.discard(ref)
            if ref not in keep:
                drop.update(range(start, end))
        return [p for i, p in enumerate(parts) if i not in drop] if drop else parts

    out = []
    for item in items:
        edited = map_content(item, trim)
        if edited is item or edited.get("content") != []:
            out.append(edited)
    if missing:
        raise ValueError("Unknown image reference(s): " + ", ".join(sorted(missing)))
    return out


def _expand_ranges(refs: list[str], items: list[Item]) -> list[str]:
    """Resolve ranges now, not at save: an open end must not swallow later turns."""
    if not refs or not all(isinstance(r, str) and not r.isdecimal() for r in refs):
        for ref in refs:
            if isinstance(ref, (str, int)) and re.fullmatch(r"[1-9][0-9]*", str(ref)):
                raise ValueError(f'Invalid reference "{ref}". Use "{ref}.1" for the first tool call '
                                 f'or "{ref}-{ref}" for all tool calls on turn {ref}.')
        raise ValueError('Use tool references like "35.1", turn ranges like "12-34" or images like "35.1.2"')
    if not any("-" in r for r in refs):
        return refs
    saved = [(ref, int(ref.split(".")[0])) for ref, _, _, _ in _pairs(items)]
    expanded = []
    for ref in refs:
        if "-" not in ref:
            expanded.append(ref)
            continue
        match = _TURN_RANGE.fullmatch(ref)
        if not match:
            raise ValueError(f'Invalid turn range {ref!r}; use "12-34" or "12-"')
        start, end = int(match[1]), int(match[2]) if match[2] else None
        pairs = [label for label, turn in saved if start <= turn and (end is None or turn <= end)]
        if not pairs:
            raise ValueError(f"No saved tool pairs in turn range {ref}")
        expanded.extend(pairs)
    return expanded


def _keeps(keep: Keep | Iterable[Keep]) -> Iterator[tuple[str, tuple[int, int] | None]]:
    if not isinstance(keep, Iterable):
        raise ValueError("keep must be a tool reference, a line range or an iterable of either")
    single = isinstance(keep, str) or (isinstance(keep, (list, tuple)) and any(isinstance(x, int) for x in keep))
    for wanted in [keep] if single else keep:
        if isinstance(wanted, str):
            yield wanted, None
            continue
        if not isinstance(wanted, (tuple, list)) or not wanted or not isinstance(wanted[0], str):
            raise ValueError('Use keep=["35.1", ("36.1", first, last)]')
        ref, *lines = wanted
        if len(lines) != 2 or not all(type(n) is int for n in lines) or not 1 <= lines[0] <= lines[1]:
            raise ValueError(f'Lines in keep are ("{ref}", first, last), counted from 1')
        yield ref, (lines[0], lines[1])


def rewrite(items: list[Item], changes: dict[str, str | None], editors: set[str],
            keep_images: set[str] | None = None, keep: dict[str, tuple[int, int] | None] | None = None) -> list[Item]:
    """Remove exact pairs, not entire messages containing them or other calls with the same ID."""
    keep = keep or {}
    images = {ref for ref in changes if _IMAGE_REF.fullmatch(ref)}
    missing = (set(changes) - images) | keep.keys()
    owners: set[str] = set()
    drop: set[int] = set()
    summaries: dict[int, Item] = {}
    for ref, call, result, output in _pairs(items):
        if ref in changes or ref in keep:
            if ref not in missing:
                raise ValueError(f"Duplicate tool reference {ref}")
            missing.remove(ref)
            if ref not in changes:
                continue
            text = changes[ref]
            if lines := keep.get(ref):
                first, last = lines
                shown = output.split("\n")
                if last > len(shown):
                    raise ValueError(f"{ref} has no lines {first}-{last}")
                copy = f"Copy of {ref}, lines {first}-{last}:\n" + "\n".join(shown[first - 1:last])
                text = text + "\n\n" + copy if text else copy
            if text:
                summaries[id(result)] = _summary(result, text)
        elif ref not in editors or not output.rsplit("\n", 1)[-1].startswith("[exit 0,"):
            # A failed cell, including one that raised after save(), still needs its diagnostic.
            continue
        owners.add(ref)
        drop.update((id(call), id(result)))
    if missing:
        raise ValueError("Unknown or unpaired tool reference(s): " + ", ".join(sorted(missing)))

    out: list[Item] = []
    after_results: list[Item] = []
    for i, item in enumerate(items):
        parts = _parts(item)
        # Never interleave a summary with outstanding parallel results.
        if not (item.get("role") == "tool" or item.get("type") in RESPONSE_RESULTS or
                any(isinstance(p, dict) and p.get("type") == "tool_result" for p in parts)):
            out.extend(after_results)
            after_results.clear()
        after_results.extend(summaries[id(p)] for p in parts if id(p) in summaries)
        kept = [p for p in parts if id(p) not in drop]
        if len(kept) == len(parts):
            out.append(item)
        elif item.get("tool_calls"):
            if kept:
                out.append({**item, "tool_calls": kept})
            elif item.get("content"):
                out.append({k: v for k, v in item.items() if k != "tool_calls"})
        elif kept:
            if any(not isinstance(p, dict) or p.get("type") not in ("thinking", "redacted_thinking") for p in kept):
                out.append({**item, "content": kept})
        elif item.get("type") in RESPONSE_CALLS:
            # Responses stores reasoning separately. Keep it if any of its parallel calls survive.
            if i + 1 == len(items) or items[i + 1].get("type") not in RESPONSE_CALLS:
                while out and out[-1].get("type") == "reasoning":
                    out.pop()
    return _trim_images(out + after_results, owners, images, keep_images or set())


class Context:
    """Stage references, not an old copy of the transcript: other turns can arrive before save()."""

    def __init__(self) -> None:
        self._path = Path(os.environ["FREEHAND_SESSION"]) / "transcript.json"
        self.cancel()

    def _start_cell(self, ref: str) -> None:
        self._ref = ref
        if self._recording:
            self._editors.add(ref)

    def beginTrim(self) -> None:
        """Also discard scratch cells in this interpreter through the next save."""
        self._recording = True
        self._editors.add(self._ref)

    def cancel(self) -> None:
        self._changes: dict[str, str | None] = {}
        self._keep: dict[str, tuple[int, int] | None] = {}
        self._keep_images: set[str] = set()
        self._editors: set[str] = set()
        self._recording = False

    def _read(self) -> Item:
        data = json.loads(self._path.read_bytes())
        return {"items": data} if isinstance(data, list) else data

    def _write(self, data: Item) -> None:
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self._path)

    def view(self, *paths: str | Path) -> None:
        """Send snapshots with the next request, separately from trimming."""
        if not paths:
            raise ValueError("Supply at least one image path")
        data = self._read()
        if self._recording or self._changes or self._ref in data.get("_context_editors", []):
            raise ValueError("View images in a separate call from trimming")
        if data.get("_context_rewind", {}).get("ref") == self._ref:
            raise ValueError("View images in a separate call from rewinding")
        # The workspace Python tool loads this script by path, with no runtime modules on sys.path.
        snapshot = runpy.run_path(str(Path(__file__).with_name("images.py")))["snapshot"]
        pending = data.setdefault("_context_views", [])
        first = 1 + sum(p["_context_image"]["ref"].startswith(self._ref + ".") for p in pending)
        pending.extend(snapshot(Path(path).expanduser(), f"{self._ref}.{i}") for i, path in enumerate(paths, first))
        self._write(data)

    def images(self) -> list[Item]:
        """List retained view() snapshots, without their image data."""
        data = self._read()
        saved = []

        def collect(parts: list[Item]) -> list[Item]:
            saved.extend(info for _, _, info in _view_spans(parts))
            return parts

        for item in data["items"]:
            map_content(item, collect)
        return saved + [p["_context_image"] for p in data.get("_context_views", [])]

    def inventory(self, preview: int = 0) -> list[tuple[str, int] | tuple[str, int, str]]:
        """List saved pairs by reference and output length, optionally with the first preview characters."""
        if type(preview) is not int or preview < 0:
            raise ValueError("preview must be a nonnegative number of characters")
        return [(ref, len(text), text[:preview]) if preview else (ref, len(text))
                for ref, _, _, text in _pairs(self._read()["items"])]

    def output(self, ref: str) -> str:
        for label, _, _, text in _pairs(self._read()["items"]):
            if ref == label:
                return text
        raise ValueError(f"Unknown or unpaired tool reference {ref}")

    def _stage(self, refs: list[str], summary: str | None, keep: Keep | Iterable[Keep],
               keep_images: Iterable[str] = ()) -> None:
        data = self._read()
        if data.get("_context_rewind", {}).get("ref") == self._ref:
            raise ValueError("Trim in a separate call from rewinding")
        refs = _expand_ranges(refs, data["items"])
        images = [keep_images] if isinstance(keep_images, str) else list(keep_images)
        kept = {}
        for ref, lines in _keeps(keep):
            if ref not in refs or _IMAGE_REF.fullmatch(ref):
                raise ValueError(f"Keep only tool pairs in this selection, not {ref!r}")
            if ref in kept:
                raise ValueError(f"Reference {ref} used twice in keep")
            kept[ref] = lines
        changed = [r for r in refs if r not in kept or kept[r] is not None]
        if not changed:
            raise ValueError("Nothing to trim after keep")
        for ref in images:
            match = _IMAGE_REF.fullmatch(ref) if isinstance(ref, str) else None
            if not match or match[1] not in changed:
                raise ValueError(f"Image {ref} must belong to a tool being replaced")
        selected = set(refs + images)
        reserved = self._changes.keys() | self._keep.keys() | self._keep_images
        if len(selected) != len(refs) + len(images) or not selected.isdisjoint(reserved):
            raise ValueError("Reference used twice; context.cancel() discards pending edits")
        self._keep_images.update(images)
        self._keep.update(kept)
        self._changes.update(dict.fromkeys(changed))
        self._changes[changed[-1]] = summary
        self._editors.add(self._ref)

    def remove(self, *refs: str, keep: Keep | Iterable[Keep] = ()) -> None:
        self._stage(list(refs), None, keep)

    def replace(self, refs: str | Iterable[str], summary: str, *, keep: Keep | Iterable[Keep] = (),
                keep_images: Iterable[str] = ()) -> None:
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Supply summary text or use context.remove()")
        tools = [refs] if isinstance(refs, (str, int)) else list(refs)
        if any(isinstance(r, str) and _IMAGE_REF.fullmatch(r) for r in tools):
            raise ValueError("Replace tool pairs or use context.remove() for individual images")
        self._stage(tools, summary, keep, keep_images)

    def _apply_trim(self, data: Item) -> None:
        pending = data.get("_context_views", [])
        if any(p["_context_image"]["ref"].startswith(self._ref + ".") for p in pending):
            raise ValueError("View images in a separate call from trimming")
        # Earlier calls this turn can already be listed by images(), before their tool pairs are saved.
        changes = self._changes.copy()
        if pending:
            data["_context_views"] = [p for p in pending if p["_context_image"]["ref"] not in changes]
            for part in pending:
                changes.pop(part["_context_image"]["ref"], None)
        data["items"] = rewrite(data["items"], changes, self._editors, self._keep_images, self._keep)
        # The current turn, including this call, is still in the agent's memory. Multiple saves can share a turn.
        turn = self._ref.split(".")[0]
        editors = self._editors | {self._ref} | set(data.get("_context_editors", []))
        data["_context_editors"] = sorted(r for r in editors if r.startswith(turn + "."))

    def save(self) -> None:
        data = self._read()
        try:
            self._apply_trim(data)
        except ValueError as exc:
            if not self._changes:
                raise
            raise ValueError(f"{exc}. Edits are still pending in this interpreter. "
                             "Use context.cancel() before starting over.") from None
        self._write(data)
        self.cancel()

    @staticmethod
    def _call_of_turn(turn: int, shown: Iterable[str]) -> str | int:
        """A turn is found by its results, so one without any left is not."""
        calls = {int(ref.split(".")[0]): ref for ref in shown}
        if turn and turn not in calls:
            before = max((number for number in calls if number < turn), default=0)
            raise ValueError(f"turn {turn} has no result in the conversation to cut after; the last one before it that "
                             f"has is {before}" if before else f"no turn up to {turn} has a result in the conversation "
                             "to cut after, only 0 goes back that far")
        return calls[turn] if turn else 0

    def rewind(self, to: str | int, notes: str, keep: Keep | Iterable[Keep] = ()) -> None:
        """Ask the agent to go on after turn *to*, a number or one of its calls (0: after the first user message), with
        *notes* and copies of results. It does so once this call has succeeded, in sessions with `context_rewind`."""
        data = self._read()
        shown = {ref: text for ref, _, _, text in _pairs(data["items"])}
        if re.fullmatch(r"\d+", str(to)):
            to = self._call_of_turn(int(to), shown)
        elif to not in shown:
            raise ValueError("to must be 0, or an earlier turn or call that is still in the conversation, like 12 or "
                             f"\"12.1\", not {to!r}")
        if not isinstance(notes, str) or not notes.strip():
            raise ValueError("notes must not be empty")
        if self._changes or self._recording:
            raise ValueError("Call context.save() or context.cancel() before rewinding")
        if "_context_rewind" in data:
            raise ValueError("This turn has already asked for a rewind")
        if any(p["_context_image"]["ref"].startswith(self._ref + ".") for p in data.get("_context_views", [])):
            raise ValueError("View images in a separate call from rewinding")
        last_turn = int(str(to).split(".")[0])
        copies = []
        for ref, lines in _keeps(keep):
            if ref not in shown:
                raise ValueError(f"There is no result {ref!r} in the conversation to keep. A copy from an earlier "
                                 "rewind cannot be kept, but notes can include text from the call's file in "
                                 f"{self._path.parent / 'log/outputs'}")
            text, label = shown[ref], f"Copy of {ref}"
            if int(ref.split(".")[0]) <= last_turn:
                raise ValueError(f"{ref} is not after turn {last_turn}, so it stays without a copy")
            if lines:
                first, last = lines
                text = "\n".join(text.split("\n")[first - 1:last])     # splitlines() also counts form feeds and others
                label += f", lines {first}-{last}"
                if not text:
                    raise ValueError(f"{ref} has no lines {first}-{last}")
            copies.append(f"{label}:\n{text.rstrip()}")
        data["_context_rewind"] = {"ref": self._ref, "to": to, "notes": notes.strip(), "kept": "\n\n".join(copies)}
        self._write(data)


if __name__ == "__main__":
    context = Context()
    context._start_cell(os.environ["FREEHAND_TOOL_REF"])
    exec(compile(sys.stdin.read(), "<context>", "exec"), {"__name__": "__main__", "context": context})
