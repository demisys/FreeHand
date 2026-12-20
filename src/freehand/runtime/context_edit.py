"""Tool-pair edits for transcript.json. Also runs standalone under the workspace's python3."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator


Item = dict[str, Any]
# Only the final line of a native tool result identifies a pair, never a marker printed by the command.
_LABEL = re.compile(r"\n\[tool (\d+\.\d+)\]\Z")


def example_frame(python_repl: str) -> tuple[str, str]:
    """Wrap the shared trim example in the syntax for the session's editing tool."""
    if python_repl == "stateful":
        return ("Use the Python tool's predefined `context`. You can work across cells. `context.save()` removes\n"
                "every successful Python cell and its output from the start of the trim through the save.\n\n"
                "```python", "```")
    if python_repl == "stateless":
        return ("Use the Python tool's predefined `context` and complete the trim in one Python call.\n"
                "`context.save()` removes the successful editing call and its output.\n\n```python", "```")
    return ("Complete the trim in one bash call. `context.save()` removes the successful editing call and its output."
            "\n\n```bash\npython3 \"$FREEHAND_CONTEXT\" <<'PY'", "PY\n```")


def _parts(item: Item) -> list[Item]:
    if item.get("tool_calls"):
        return item["tool_calls"]
    if isinstance(item.get("content"), list) and not item.get("type"):
        return item["content"]
    return [item]


def _pairs(items: list[Item]) -> Iterator[tuple[str, Item, Item, str]]:
    # Calls can precede a whole run of results, and another turn can reuse a provider's ID.
    pending: dict[str, Item | None] = {}
    for item in items:
        for part in _parts(item):
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind in ("function_call", "tool_use") or item.get("tool_calls"):
                key = part.get("call_id" if kind == "function_call" else "id")
                # A reused ID is only unambiguous after the previous call has been answered.
                if key:
                    pending[key] = None if key in pending else part
                continue
            if kind == "function_call_output":
                key, text = part.get("call_id"), part.get("output")
            elif kind == "tool_result":
                key, text = part.get("tool_use_id"), part.get("content")
            elif part.get("role") == "tool":
                key, text = part.get("tool_call_id"), part.get("content")
            else:
                continue
            call = pending.pop(key, None)
            match = _LABEL.search(text) if isinstance(text, str) else None
            if call and match:
                yield match[1], call, part, text[:match.start()]


def _summary(result: Item, text: str) -> Item:
    text = "[Tool summary] " + text
    if result.get("type") == "function_call_output":
        return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    if result.get("type") == "tool_result":
        return {"role": "assistant", "content": [{"type": "text", "text": text}]}
    return {"role": "assistant", "content": text}


def rewrite(items: list[Item], changes: dict[str, str | None], editors: set[str]) -> list[Item]:
    """Remove exact pairs, not entire messages containing them or other calls with the same ID."""
    missing = set(changes)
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
        drop.update((id(call), id(result)))
    if missing:
        raise ValueError("Unknown or unpaired tool reference(s): " + ", ".join(sorted(missing)))

    out: list[Item] = []
    after_results: list[Item] = []
    for i, item in enumerate(items):
        parts = _parts(item)
        # Never interleave a summary with outstanding parallel results.
        if not (item.get("role") == "tool" or item.get("type") == "function_call_output" or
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
        elif item.get("type") == "function_call":
            # Responses stores reasoning separately. Keep it if any of its parallel calls survive.
            if i + 1 == len(items) or items[i + 1].get("type") != "function_call":
                while out and out[-1].get("type") == "reasoning":
                    out.pop()
    return out + after_results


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
        self._editors: set[str] = set()
        self._recording = False

    def _read(self) -> Item:
        data = json.loads(self._path.read_bytes())
        return {"items": data} if isinstance(data, list) else data

    def output(self, ref: str) -> str:
        for label, _, _, text in _pairs(self._read()["items"]):
            if ref == label:
                return text
        raise ValueError(f"Unknown or unpaired tool reference {ref}")

    def _stage(self, refs: list[str], summary: str | None) -> None:
        if not refs or not all(isinstance(r, str) for r in refs):
            raise ValueError('Use tool references like "35.1"')
        unique = set(refs)
        if len(unique) != len(refs) or not unique.isdisjoint(self._changes):
            raise ValueError("Tool reference used twice; context.cancel() discards pending edits")
        self._changes.update(dict.fromkeys(refs))
        self._changes[refs[-1]] = summary
        self._editors.add(self._ref)

    def remove(self, *refs: str) -> None:
        self._stage(list(refs), None)

    def replace(self, refs: str | Iterable[str], summary: str) -> None:
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Supply summary text or use context.remove()")
        self._stage([refs] if isinstance(refs, str) else list(refs), summary)

    def save(self) -> None:
        data = self._read()
        data["items"] = rewrite(data["items"], self._changes, self._editors)
        # The current turn, including this call, is still in the agent's memory. Multiple saves can share a turn.
        turn = self._ref.split(".")[0]
        editors = self._editors | {self._ref} | set(data.get("_context_editors", []))
        data["_context_editors"] = sorted(r for r in editors if r.startswith(turn + "."))
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self._path)
        self.cancel()


if __name__ == "__main__":
    context = Context()
    context._start_cell(os.environ["FREEHAND_TOOL_REF"])
    exec(compile(sys.stdin.read(), "<context>", "exec"), {"__name__": "__main__", "context": context})
