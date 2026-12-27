"""The `context` object in the Python cells of benchmark-rewind.py. Copied next to the cell results and loaded by path
under the workspace's python3, so it cannot import anything from here."""
from __future__ import annotations

import json
from pathlib import Path


class Context:
    def __init__(self) -> None:
        self._folder = Path(__file__).parent

    def _start_cell(self, ref: str) -> None:
        pass

    def _shown(self) -> list[int]:
        return json.loads((self._folder / "state.json").read_text(encoding="utf-8"))["cells"]

    def output(self, cell: int) -> str:
        """A result as it was shown, also after a rewind has removed it from the conversation."""
        path = self._folder / f"{cell}.result"
        if type(cell) is not int or not path.exists():
            raise ValueError(f"There is no result of cell {cell!r}")
        return path.read_text(encoding="utf-8")

    def inventory(self) -> list[tuple[int, int]]:
        """List (cell, output_chars) of the results that are still in the conversation."""
        return [(cell, len(self.output(cell))) for cell in self._shown() if cell]

    def rewind(self, to: int, notes: str, keep: object = ()) -> None:
        """Ask to continue the conversation after cell *to*. It happens when this cell has ended without an error."""
        shown = self._shown()
        if type(to) is not int or to not in shown:
            raise ValueError(f"to must be 0 or a cell of an earlier reply that is still in the conversation: {shown}")
        if not isinstance(notes, str) or not notes.strip():
            raise ValueError("notes must not be empty")
        copies = []
        for item in [keep] if isinstance(keep, int) else keep:
            cell, *lines = [item] if isinstance(item, int) else item
            text, label = self.output(cell), f"cell {cell}"
            if cell <= to and cell in shown:
                raise ValueError(f"Cell {cell} is not after cell {to}, so it stays in the conversation without a copy")
            if lines:
                if len(lines) != 2 or not 1 <= lines[0] <= lines[1]:
                    raise ValueError("Lines in keep are (cell, first, last), counted from 1")
                first, last = lines
                text = "\n".join(text.split("\n")[first - 1:last])
                label += f", lines {first}-{last}"
                if not text:
                    raise ValueError(f"There is nothing in {label}")
            copies.append(f"[{label}]\n{text.rstrip()}\n")
        request = {"to": to, "notes": notes.strip(), "kept": "\n".join(copies)}
        if (self._folder / "rewind.request").exists():
            raise ValueError("This cell has already asked for a rewind")
        (self._folder / "rewind.request").write_text(json.dumps(request), encoding="utf-8")
