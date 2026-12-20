"""Exact UTF-8 file operations shared by native tools and the workspace Python interpreter."""
from __future__ import annotations

import codecs
import difflib
import io
import os
import re
import stat
import tempfile
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, BinaryIO, Callable


NAMES = ("write_file", "edit_file", "apply_patch")
PYTHON_HELPERS = ("read_file", *NAMES)


@dataclass(frozen=True)
class Changes:
    files: tuple[str, ...]
    diff: str

    def __repr__(self) -> str:
        return self.diff


def _lines(text: str) -> list[str]:
    # str.splitlines() treats form feeds and Unicode separators as line endings too.
    return io.StringIO(text, newline="\n").readlines()


def _lf(text: str) -> str:
    if not isinstance(text, str) or "\0" in text:
        raise ValueError("expected UTF-8 text without NUL bytes")
    return text.replace("\r\n", "\n")


def _file_path(path: str | Path, root: str | Path = ".") -> Path:
    # Path strips trailing separators and '/.', which could turn an invalid deletion into a valid one.
    if os.path.basename(path) in ("", ".", ".."):
        raise ValueError(f"{path}: expected a file path")
    return Path(root) / path


def _regular_stat(path: Path, name: str) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{name}: not a regular file (symlinks are not supported)")
    return info


@dataclass(frozen=True)
class ReadResult:
    text: str
    _number_from: int | None

    def lines(self) -> list[str]:
        """Return the selected lines without numbers or terminators."""
        return [line.removesuffix("\n") for line in _lines(self.text)]

    def __repr__(self) -> str:
        if self._number_from is None:
            return self.text.removesuffix("\n")
        return "\n".join(f"{n}: {line}" for n, line in enumerate(self.lines(), self._number_from))


def _read_range(stream: BinaryIO, start: int, end: int | None) -> tuple[int, bytes]:
    if start == 1 and end in (None, -1):
        return 1, stream.read()
    if start < 0:
        # Keep only the requested tail, including original line numbers for display.
        tail = deque(enumerate(stream, 1), maxlen=-start)
        start = tail[0][0] if tail else 1
        lines = (line for _, line in tail)
    else:
        lines = islice(stream, start - 1, None)
    if end is not None and end > 0:
        lines = islice(lines, max(0, end - start + 1))
    elif end is not None and end < -1:
        # An inclusive end of -1 already includes the last line.
        lines = list(lines)[:end + 1]
    return start, b"".join(lines)


def read_file(path: str | Path, start: int = 1, end: int | None = None, *, numbered: bool = False) -> ReadResult:
    """Read UTF-8 lines, one-based and inclusive (-1 is last). Numbering affects display only, not .text or .lines()."""
    if type(start) is not int or start == 0:
        raise ValueError("start must be a nonzero integer")
    if end is not None and (type(end) is not int or end == 0):
        raise ValueError("end must be a nonzero integer or None")
    if type(numbered) is not bool:
        raise ValueError("numbered must be true or false")
    path = _file_path(path)
    _regular_stat(path, str(path))
    with path.open("rb") as stream:
        first, data = _read_range(stream, start, end)
    text = _lf(data.decode("utf-8-sig" if first == 1 else "utf-8"))
    return ReadResult(text, first if numbered else None)


@dataclass
class _File:
    path: Path
    name: str
    info: os.stat_result | None
    before: str | None
    after: str | None
    bom: bool
    newline: str
    move_to: _File | None = None

    @classmethod
    def read(cls, path: Path, name: str, expected: str | None = None) -> _File:
        try:
            info = _regular_stat(path, name)
        except FileNotFoundError:
            if expected is not None:
                raise ValueError(f"{name}: expected an existing file") from None
            return cls(path, name, None, None, None, False, "\n")
        data = path.read_bytes()
        text = data.decode("utf-8-sig")
        normalized = _lf(text)
        if expected is not None and normalized != _lf(expected).removeprefix("\ufeff"):
            raise ValueError(f"{name}: contents differ from expected text; read the file again")
        first, lf, _ = text.partition("\n")
        newline = "\r\n" if lf and first.endswith("\r") else "\n"
        return cls(path, name, info, text, text, data.startswith(codecs.BOM_UTF8), newline)

    def check_unchanged(self) -> None:
        current = _File.read(self.path, self.name)
        if self.info is None and current.info is None:
            return
        if (self.info is None or current.info is None or not os.path.samestat(self.info, current.info)
                or self.info.st_mode != current.info.st_mode or current.before != self.before
                or current.bom != self.bom):
            raise ValueError(f"{self.name}: file changed while preparing the edit")

    def encode(self) -> bytes:
        assert self.after is not None
        return (codecs.BOM_UTF8 if self.bom else b"") + self.after.encode("utf-8")

    def diff(self) -> str:
        before = self.name if self.before is not None else "/dev/null"
        after = self.name if self.after is not None else "/dev/null"
        if self.move_to:
            after = self.move_to.name
        old = _lines(self.before or "")
        new = _lines(self.after or "")
        lines = difflib.unified_diff(old, new, before, after, n=2)
        text = "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)
        if text:
            return text.replace("\r\n", "\n").rstrip("\n")
        if self.move_to:
            return f"Moved {before} to {after}"
        return f"{self.name}: {'created' if self.before is None else 'deleted'} empty file"


def _noop() -> None:
    pass


def _commit(files: list[_File], check_cancel: Callable[[], None]) -> Changes:
    changed = [f for f in files if f.move_to or f.before != f.after]
    touched = []
    for f in changed:
        touched.append(f)
        if f.move_to:
            touched.append(f.move_to)
    result = Changes(tuple(f.name for f in touched), "\n".join(f.diff() for f in changed) or "No changes")
    # Publication is atomic per path. Cancellation or a conflict can leave earlier changes in place.
    with ExitStack() as cleanup:
        staged = {}
        for f in changed:
            check_cancel()
            if f.after is None:
                continue
            data = f.encode()
            parent = (f.move_to or f).path.parent
            parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=parent, prefix=".freehand-")
            staged[f.path] = Path(tmp)
            cleanup.callback(staged[f.path].unlink, missing_ok=True)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            if f.info is not None:
                os.chmod(tmp, stat.S_IMODE(f.info.st_mode))
        for f in touched:
            check_cancel()
            f.check_unchanged()
        for f in changed:
            if f.move_to or f.before is None:
                # The destination must still be absent at the instant the file becomes visible.
                check_cancel()
                os.link(staged[f.path], (f.move_to or f).path)
                if not f.move_to:
                    continue
                if not os.path.samestat(staged[f.path].stat(), f.move_to.path.lstat()):
                    raise ValueError(f"{f.move_to.name}: destination changed during move")
            # Other paths may have been published since preflight, including this move's destination.
            f.check_unchanged()
            check_cancel()
            if f.move_to or f.after is None:
                f.path.unlink()
            else:
                os.replace(staged[f.path], f.path)
    return result


def write_file(path: str | Path, content: str, *, mode: str = "overwrite", expected: str | None = None,
               root: str | Path = ".", _check_cancel: Callable[[], None] = _noop) -> Changes:
    """Atomically overwrite or append UTF-8 text. Pass expected=previous_text to reject stale writes."""
    if mode not in ("overwrite", "append"):
        raise ValueError("mode must be overwrite or append")
    f = _File.read(_file_path(path, root), str(path), expected)
    if f.before is not None:
        content = _lf(content).removeprefix("\ufeff").replace("\n", f.newline)
    else:
        _lf(content)
    f.after = ((f.before or "") if mode == "append" else "") + content
    return _commit([f], _check_cancel)


def _replace(text: str, old: str, new: str, replace_all: bool, newline: str) -> str:
    if type(replace_all) is not bool:
        raise ValueError("replace_all must be true or false")
    if not old:
        raise ValueError("old_text must be non-empty")
    # Match either ending without rewriting untouched lines in a mixed-ending file. The replacement is
    # literal too, even when it contains backreferences or shell metacharacters.
    pattern = re.compile(r"(?:\r\n|(?<!\r)\n)".join(re.escape(line) for line in _lf(old).split("\n")))
    replacement = _lf(new).replace("\n", newline)
    match = pattern.search(text)
    if match is None:
        raise ValueError("old_text not found")
    if replace_all:
        return pattern.sub(lambda _: replacement, text)
    if pattern.search(text, match.start() + 1):
        raise ValueError("old_text is not unique; add context or use replace_all=True")
    return text[:match.start()] + replacement + text[match.end():]


def edit_file(path: str | Path, old: str | list, new: str | None = None, *, replace_all: bool = False,
              expected: str | None = None, root: str | Path = ".",
              _check_cancel: Callable[[], None] = _noop) -> Changes:
    """Apply one exact old/new replacement or ordered [(old, new), ...]. Each must be unique unless replace_all.

    A list can also contain dicts with old_text, new_text and optional replace_all. Save once, only on success.
    """
    f = _File.read(_file_path(path, root), str(path), expected)
    if f.before is None:
        raise FileNotFoundError(f.name)
    if isinstance(old, str):
        edits = [(old, new)]
    elif isinstance(old, (tuple, list)) and old and new is None:
        edits = old
    else:
        raise ValueError("supply old and new text or a non-empty list of replacements")
    text = f.before
    for i, edit in enumerate(edits, 1):
        try:
            if isinstance(edit, dict) and edit.keys() <= {"old_text", "new_text", "replace_all"}:
                text = _replace(text, edit.get("old_text"), edit.get("new_text"),
                                edit.get("replace_all", replace_all), f.newline)
            elif isinstance(edit, (list, tuple)) and len(edit) == 2:
                text = _replace(text, edit[0], edit[1], replace_all, f.newline)
            else:
                raise ValueError("expected an old_text/new_text pair")
        except ValueError as exc:
            raise ValueError(f"{f.name}: edit {i}: {exc}") from None
    f.after = text
    return _commit([f], _check_cancel)


def _without_ending(line: str) -> str:
    return line[:-2] if line.endswith("\r\n") else line.removesuffix("\n")


def _update(f: _File, lines: list[str]) -> str:
    assert f.before is not None
    # Locate hunks in the original, in order. Inserted text must never become a later hunk's target.
    original = _lines(f.before)
    source = [_without_ending(line) for line in original]
    out = []
    cursor = 0
    i = 0
    if not lines:
        raise ValueError(f"{f.name}: missing update hunks")
    if lines[0].startswith((" ", "+", "-")):
        lines.insert(0, "@@")
    while i < len(lines):
        header = lines[i]
        if header != "@@" and not header.startswith("@@ "):
            raise ValueError(f"{f.name}: expected @@ before a hunk")
        start = cursor
        if header != "@@":
            try:
                start = source.index(header[3:], cursor) + 1
            except ValueError:
                raise ValueError(f"{f.name}: hunk anchor not found: {header[3:]}") from None
        i += 1
        first = i
        while i < len(lines) and lines[i].startswith((" ", "+", "-")):
            i += 1
        hunk = lines[first:i]
        if not any(line[0] in "+-" for line in hunk):
            raise ValueError(f"{f.name}: hunk has no changes")
        old = [line[1:] for line in hunk if line[0] != "+"]
        end = i < len(lines) and lines[i] == "*** End of File"
        if end:
            i += 1
            start = max(start, len(source) - len(old))
        match = None
        for pos in range(start, len(source) - len(old) + 1):
            if source[pos:pos + len(old)] == old:
                if match is not None:
                    raise ValueError(f"{f.name}: hunk at {first} is not unique; add context")
                match = pos
        if match is None:
            raise ValueError(f"{f.name}: hunk at {first} not found")
        out.extend(original[cursor:match])
        cursor = match
        for line in hunk:
            if line[0] == "+":
                out.append(line[1:] + f.newline)
            else:
                if line[0] == " ":
                    out.append(original[cursor])
                cursor += 1
    out.extend(original[cursor:])
    if not out:
        return ""
    if f.before and not f.before.endswith("\n"):
        out[-1] = _without_ending(out[-1])
    return "".join(line if line.endswith("\n") else line + f.newline for line in out[:-1]) + out[-1]


def apply_patch(patch: str, *, root: str | Path = ".", _check_cancel: Callable[[], None] = _noop) -> Changes:
    """Preflight a *** Begin Patch / *** End Patch block, then publish atomically per file.

    *** Add File: path uses +lines; *** Delete File: path has no body. *** Update File: path uses
    optional *** Move to: new_path then exact, unique hunks prefixed by space (context), - (remove),
    + (insert). Separate hunks with @@; the first @@ is optional.
    """
    lines = _lf(patch).strip("\n").split("\n")
    if lines[0] != "*** Begin Patch" or lines[-1] != "*** End Patch" or len(lines) < 3:
        raise ValueError("expected a non-empty *** Begin Patch ... *** End Patch block")
    seen = set()

    def read_path(name: str) -> _File:
        path = _file_path(name, root)
        key = path.resolve()
        if key in seen:
            raise ValueError(f"{name}: duplicate path; combine hunks in one update")
        seen.add(key)
        return _File.read(path, name)

    files = []
    i = 1
    while i < len(lines) - 1:
        header = re.fullmatch(r"\*\*\* (Add|Delete|Update) File: (.+)", lines[i])
        if not header:
            raise ValueError(f"expected Add, Delete or Update File at patch line {i + 1}")
        action, name = header.groups()
        f = read_path(name)
        files.append(f)
        i += 1
        if action == "Update" and lines[i].startswith("*** Move to: "):
            destination = lines[i].removeprefix("*** Move to: ")
            if not destination.strip():
                raise ValueError(f"{name}: missing move destination")
            f.move_to = read_path(destination)
            if f.move_to.before is not None:
                raise FileExistsError(destination)
            i += 1
        first = i
        while i < len(lines) - 1 and (not lines[i].startswith("*** ") or lines[i] == "*** End of File"):
            i += 1
        body = lines[first:i]
        if action == "Add":
            if f.before is not None:
                raise FileExistsError(name)
            if not all(line.startswith("+") for line in body):
                raise ValueError(f"{name}: added lines must start with +")
            f.after = "".join(line[1:] + "\n" for line in body)
        elif f.before is None:
            raise FileNotFoundError(name)
        elif action == "Delete":
            if body:
                raise ValueError(f"{name}: unexpected content after Delete File")
            f.after = None
        else:
            f.after = _update(f, body)
    return _commit(files, _check_cancel)


PATCH_FORMAT = ("Use *** Begin Patch / *** End Patch with *** Add File: path (+lines), *** Delete File: path, "
                "or *** Update File: path. To move while editing, put *** Move to: new_path immediately after the "
                "Update header (destination must not exist). Separate hunks with @@ (first @@ optional). Prefix "
                "exact context with a space, removals with -, additions with +. Each hunk must match uniquely in "
                "order. One section per path.")


def valid_config(value: Any) -> bool:
    return isinstance(value, dict) and value.keys() == {"enabled"} and type(value["enabled"]) is bool


def specs() -> list[dict[str, Any]]:
    def spec(name: str, description: str, properties: dict, required: list[str]) -> dict:
        properties["description"] = {"type": "string", "description": (
            "Required: briefly describe this change in active voice and in the person's language.")}
        return {"type": "function", "name": name, "description": description, "parameters": {
            "type": "object", "properties": properties, "required": [*required, "description"],
            "additionalProperties": False}}

    return [
        spec("write_file", "Atomically write UTF-8, creating parent directories. Overwrites unless mode is append.",
             {"path": {"type": "string"}, "content": {"type": "string"},
              "mode": {"type": "string", "enum": ["overwrite", "append"]}}, ["path", "content"]),
        spec("edit_file", "Apply ordered exact replacements to a UTF-8 file. Each old_text must be nonempty and "
             "unique unless replace_all is true. Save atomically only if all edits succeed.",
             {"path": {"type": "string"}, "edits": {"type": "array", "minItems": 1, "items": {
                 "type": "object", "properties": {"old_text": {"type": "string", "minLength": 1},
                                                  "new_text": {"type": "string"}, "replace_all": {"type": "boolean"}},
                 "required": ["old_text", "new_text"], "additionalProperties": False}}}, ["path", "edits"]),
        spec("apply_patch", "Validate all changes before writing, atomic per file. " + PATCH_FORMAT,
             {"patch": {"type": "string"}}, ["patch"]),
    ]


def run(name: str, args: dict[str, Any], cwd: Path, check_cancel: Callable[[], None] = _noop) -> Changes:
    """The native tools use the session workdir, never the host process's current directory."""
    if name == "apply_patch" and args.keys() <= {"patch", "description"}:
        return apply_patch(args["patch"], root=cwd, _check_cancel=check_cancel)
    if name == "write_file" and args.keys() <= {"path", "content", "mode", "description"}:
        return write_file(args["path"], args["content"], mode=args.get("mode", "overwrite"), root=cwd,
                          _check_cancel=check_cancel)
    if name == "edit_file" and args.keys() <= {"path", "edits", "description"}:
        edits = args.get("edits")
        if not isinstance(edits, list) or not edits or not all(isinstance(edit, dict) for edit in edits):
            raise ValueError("edits must be a non-empty list of replacements")
        return edit_file(args["path"], edits, root=cwd, _check_cancel=check_cancel)
    raise ValueError(f"unexpected arguments for {name}")
