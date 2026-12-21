"""Tool-pair and image edits for transcript.json. Also runs standalone under the workspace's python3."""
from __future__ import annotations

import json
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


Item = dict[str, Any]
RESPONSE_CALLS = ("function_call", "custom_tool_call")
RESPONSE_RESULTS = tuple(kind + "_output" for kind in RESPONSE_CALLS)
# Only the final line of a native tool result identifies a pair, never a marker printed by the command.
_LABEL = re.compile(r"\n\[tool (\d+\.\d+)\]\Z")
_IMAGE_REF = re.compile(r"(\d+\.\d+)\.\d+")

REASONING_EDITS = (
    "\nWhen you edit the conversation, the framework automatically discards all reasoning blocks from the earliest\n"
    "point you change onward. Before saving, preserve important conclusions, decisions, findings and outstanding\n"
    "work in the remaining conversation or tool summaries. Do not duplicate information that is already available.\n"
)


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
            "\n\n```bash\npython3 \"$FREEHAND_CONTEXT\" <<'PY'", "PY\n```")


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


def _summary(result: Item, text: str) -> Item:
    text = "[Tool summary] " + text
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


def rewrite(items: list[Item], changes: dict[str, str | None], editors: set[str],
            keep_images: set[str] | None = None) -> list[Item]:
    """Remove exact pairs, not entire messages containing them or other calls with the same ID."""
    images = {ref for ref in changes if _IMAGE_REF.fullmatch(ref)}
    missing = set(changes) - images
    owners: set[str] = set()
    drop: set[int] = set()
    summaries: dict[int, Item] = {}
    for ref, call, result, output in _pairs(items):
        if ref in changes:
            if ref not in missing:
                raise ValueError(f"Duplicate tool reference {ref}")
            missing.remove(ref)
            if changes[ref]:
                summaries[id(result)] = _summary(result, changes[ref])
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

    def _stage(self, refs: list[str], summary: str | None, keep: list[str]) -> None:
        if not refs or not all(isinstance(r, str) for r in refs):
            raise ValueError('Use tool references like "35.1" or image references like "35.1.2"')
        unique = set(refs + keep)
        if len(unique) != len(refs) + len(keep) or not unique.isdisjoint(self._changes.keys() | self._keep_images):
            raise ValueError("Reference used twice; context.cancel() discards pending edits")
        self._keep_images.update(keep)
        self._changes.update(dict.fromkeys(refs))
        self._changes[refs[-1]] = summary
        self._editors.add(self._ref)

    def remove(self, *refs: str) -> None:
        self._stage(list(refs), None, [])

    def replace(self, refs: str | Iterable[str], summary: str, *, keep_images: Iterable[str] = ()) -> None:
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Supply summary text or use context.remove()")
        tools = [refs] if isinstance(refs, str) else list(refs)
        if any(isinstance(r, str) and _IMAGE_REF.fullmatch(r) for r in tools):
            raise ValueError("Replace tool pairs or use context.remove() for individual images")
        keep = [keep_images] if isinstance(keep_images, str) else list(keep_images)
        for ref in keep:
            match = _IMAGE_REF.fullmatch(ref) if isinstance(ref, str) else None
            if not match or match[1] not in tools:
                raise ValueError(f"Image {ref} must belong to a tool being replaced")
        self._stage(tools, summary, keep)

    def save(self) -> None:
        data = self._read()
        pending = data.get("_context_views", [])
        if any(p["_context_image"]["ref"].startswith(self._ref + ".") for p in pending):
            raise ValueError("View images in a separate call from trimming")
        # Earlier calls this turn can already be listed by images(), before their tool pairs are saved.
        changes = self._changes.copy()
        if pending:
            data["_context_views"] = [p for p in pending if p["_context_image"]["ref"] not in changes]
            for part in pending:
                changes.pop(part["_context_image"]["ref"], None)
        data["items"] = rewrite(data["items"], changes, self._editors, self._keep_images)
        # The current turn, including this call, is still in the agent's memory. Multiple saves can share a turn.
        turn = self._ref.split(".")[0]
        editors = self._editors | {self._ref} | set(data.get("_context_editors", []))
        data["_context_editors"] = sorted(r for r in editors if r.startswith(turn + "."))
        self._write(data)
        self.cancel()


if __name__ == "__main__":
    context = Context()
    context._start_cell(os.environ["FREEHAND_TOOL_REF"])
    exec(compile(sys.stdin.read(), "<context>", "exec"), {"__name__": "__main__", "context": context})
