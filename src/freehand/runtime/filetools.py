"""Exact UTF-8 file operations shared by native tools and the workspace Python interpreter."""
from __future__ import annotations

import codecs
import difflib
import hashlib
import io
import json
import os
import re
import stat
import sys
import threading
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator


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
    _ranges: tuple[tuple[int, str], ...]  # the original number of each range's first line, and its text
    _numbered: bool

    def lines(self) -> list[str]:
        """Return the selected lines without numbers or terminators."""
        return [line.removesuffix("\n") for line in _lines(self.text)]

    def __repr__(self) -> str:
        shown = []
        for first, text in self._ranges:
            lines = [line.removesuffix("\n") for line in _lines(text)]
            if lines:
                shown.append("\n".join(f"{n}: {line}" for n, line in enumerate(lines, first)) if self._numbered
                             else text.removesuffix("\n"))
        return "\n--\n".join(shown)  # as grep separates groups of lines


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


def _check_range(start: Any, end: Any) -> None:
    if type(start) is not int or start == 0:
        raise ValueError("start must be a nonzero integer")
    if end is not None and (type(end) is not int or end == 0):
        raise ValueError("end must be a nonzero integer or None")


def read_file(path: str | Path, start: int | list = 1, end: int | None = None, *, numbered: bool = False) -> ReadResult:
    """Read UTF-8 lines, one-based and inclusive (-1 is last), or several ranges as [(start, end), ...] in that order.

    Numbering and the -- between ranges affect display only, not .text or .lines().
    """
    if isinstance(start, (list, tuple)):
        if not start or end is not None:
            raise ValueError("supply start and end or a non-empty list of (start, end) ranges")
        ranges = list(start)
        for i, pair in enumerate(ranges, 1):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"range {i}: expected a (start, end) pair")
            try:
                _check_range(*pair)
            except ValueError as exc:
                raise ValueError(f"range {i}: {exc}") from None
    else:
        _check_range(start, end)
        ranges = [(start, end)]
    if type(numbered) is not bool:
        raise ValueError("numbered must be true or false")
    path = _file_path(path)
    _regular_stat(path, str(path))
    selected = []
    with path.open("rb") as stream:
        for range_start, range_end in ranges:
            stream.seek(0)
            first, data = _read_range(stream, range_start, range_end)
            selected.append((first, _lf(data.decode("utf-8-sig" if first == 1 else "utf-8"))))
    text = ""
    for _, part in selected:
        if part and text and not text.endswith("\n"):
            text += "\n"  # the file's unterminated last line must not run into the next range
        text += part
    return ReadResult(text, tuple(selected), numbered)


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

    def diff(self, hunks: str) -> str:
        before = self.name if self.before is not None else "/dev/null"
        after = self.name if self.after is not None else "/dev/null"
        if self.move_to:
            after = self.move_to.name
        if hunks:
            return f"--- {before}\n+++ {after}\n{hunks}"
        if self.move_to:
            return f"Moved {before} to {after}"
        return f"{self.name}: {'created' if self.before is None else 'deleted'} empty file"


def _hunks(before: str | None, after: str | None) -> str:
    lines = difflib.unified_diff(_lines(before or ""), _lines(after or ""), n=2)
    body = islice(lines, 2, None)
    text = "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in body)
    return text.replace("\r\n", "\n").rstrip("\n")


_PRIVATE_NAMES = {
    "auth.json", "credentials", "credentials.json", "application_default_credentials.json", "secrets.json",
    ".git-credentials", ".netrc", ".npmrc", ".pypirc", ".envrc", "id_rsa", "id_dsa", "id_ed25519", "id_ecdsa",
    "kubeconfig", ".kubeconfig", ".dockercfg", ".pgpass", ".htpasswd", "secrets.yaml", "secrets.yml",
    "secrets.toml", "credentials.toml", "credentials.tfrc.json", "_netrc", ".vault-token", ".my.cnf",
}
_MAX_HUNK_CHARS = 96_000
_MAX_PATHS = 128
_MAX_BASELINES = 1024


def _private_path(path: Path) -> bool:
    name = path.name.casefold()
    return (name in _PRIVATE_NAMES or name == ".env" or name.startswith(".env.")
            or name.endswith((".env", ".pem", ".key", ".p12", ".pfx"))
            or name == "hosts.yml" and path.parent.name.casefold() in ("gh", "github cli")  # GitHub's CLI
            or any(part.casefold() in (".ssh", ".aws", ".gnupg", ".docker", ".kube") for part in path.parts))


def _fingerprint(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def _identity(info: os.stat_result) -> tuple[int, int, int]:
    return info.st_dev, info.st_ino, info.st_mtime_ns


@dataclass
class _Edit:
    source: str
    # Once out of snapshot space, keep only fingerprints to detect reverts.
    before: str | bytes | None
    moved_text: str | bytes | None
    private: bool
    entry: dict[str, Any] | None
    header_bytes: int
    body_bytes: int


class _CellEdits:
    def __init__(self, notify: Callable[[dict[str, Any]], None] | None):
        self.notify = notify
        self.owner = os.getpid()
        self.lock = threading.RLock()
        self.pending: list[_Publication] = []
        self.visible: dict[str, dict[str, Any]] = {}
        self.truncated = self.omitted = False
        self.files: dict[str, _Edit] = {}
        self.snapshot_bytes = 1_000_000
        self.header_bytes = self.body_bytes = 512_000
        # Files with private content, by identity: a path can change hands before its writer reports it.
        self.private_files: set[tuple[int, int, int]] | None = set()

    def _register(self, publication: _Publication) -> None:
        f, staged = publication.file, publication.staged
        paths = (f.path, (f.move_to or f).path, publication.source, publication.target)
        prior = self.files.get(str(publication.source))
        known = self.private_files
        publication.private = (known is None or any(map(_private_path, paths)) or bool(prior and prior.private)
                               or bool(f.info and _identity(f.info) in known))
        self.pending.append(publication)
        if known is None:
            return
        for info in (f.info, staged) if publication.private else ():
            if info:
                known.add(_identity(info))
        if staged and not publication.private:
            known.discard(_identity(staged))  # a reused inode
        if len(known) > 2 * _MAX_BASELINES:
            self.private_files = None  # can no longer tell; withhold everything from here on

    def _snapshot(self, text: str | bytes | None, private: bool) -> str | bytes | None:
        if not isinstance(text, str):
            return text
        size = sys.getsizeof(text, len(text) * 4)
        if private or size > self.snapshot_bytes:
            return _fingerprint(text)
        self.snapshot_bytes -= size
        return text

    def _pop(self, path: str) -> _Edit | None:
        edit = self.files.pop(path, None)
        if edit:
            self.header_bytes += edit.header_bytes
            self.body_bytes += edit.body_bytes
            for text in (edit.before, edit.moved_text):
                if isinstance(text, str):
                    self.snapshot_bytes += sys.getsizeof(text, len(text) * 4)
        return edit

    def _notify(self) -> None:
        # Only the first 128 net edits are visible. A revert can promote an edit that didn't fit earlier.
        entries = ((key, edit.entry) for key, edit in self.files.items() if edit.entry is not None)
        previous, truncated = self.visible, self.truncated
        self.visible = dict(islice(entries, _MAX_PATHS))
        self.truncated = self.omitted or len(self.files) > len(self.visible)
        if self.notify:
            removed = [key for key in previous if key not in self.visible]
            edits = [entry for key, entry in self.visible.items() if previous.get(key) is not entry]
            if removed or edits or self.truncated != truncated:
                self.notify({"removed": removed, "edits": edits, "edits_truncated": self.truncated})

    def publish(self, source: str, path: str, before: str | None, after: str | None, body: str | None,
                private: bool) -> None:
        move = source != path
        creating = move or before is None
        # A rename has two known paths, even after we stop taking new baselines.
        dest = None
        if creating:
            dest = next((key for key, edit in self.files.items() if edit.source == path and key != path), None)
        if self.omitted and ((path not in self.files and not dest) or (move and source not in self.files)):
            # An untracked file might have been created in this cell. Don't invent a deletion for it.
            if move:
                self._pop(path)
                self._pop(source)
                if dest:
                    self._pop(dest)
            return
        if creating and path in self.files and self.files[path].source != path:
            # E.g. A -> B, raw unlink(B), C -> B: A is gone, but the new B came from C.
            self._record(path, path, None, None, None, False)
        moved = None
        if dest and dest != source:
            # Recreating a move's source makes its former destination a separate addition.
            moved = self._pop(dest)
            if moved:
                self._store(dest, dest, None, moved.moved_text, None, moved.private)
        if moved or (move and path in self.files):
            # A move onto a previously deleted path replaces that file.
            if move:
                self._record(source, source, before, None, None, private)
            self._record(path, path, moved.before if moved else None, after, None,
                         private or bool(moved and moved.private))
        else:
            self._record(source, path, before, after, body, private)

    def _record(self, path: str, destination: str, before: str | bytes | None, after: str | None,
                body: str | None, private: bool) -> None:
        previous = self._pop(path)
        original = previous.before if previous else before
        source = previous.source if previous else path
        if original is None:
            source = destination
        if after is None:
            destination = source
        latest = _fingerprint(after) if after is not None and isinstance(original, bytes) else after
        reverted = source == destination and original == latest
        if not reverted:
            if previous:
                private |= previous.private
                body = None
            self._store(source, destination, original, after, body, private)

    def _store(self, source: str, path: str, before: str | bytes | None, after: str | bytes | None,
               body: str | None, private: bool) -> None:
        # A non-UTF-8 source is safe to describe in a header; never send a lossy destination as a real path.
        old = json.dumps("a/" + source.encode("utf-8", "backslashreplace").decode("utf-8"), ensure_ascii=False)
        new = json.dumps("b/" + path, ensure_ascii=False)
        rename = f"diff --git {old} {new}\n" if source != path else ""
        headers = (f"{rename}--- {old if before is not None else '/dev/null'}\n"
                   f"+++ {new if after is not None else '/dev/null'}\n")
        entry: dict[str, Any] = {"path": path, "patch": headers}
        header_bytes = len(json.dumps(entry))
        if header_bytes > self.header_bytes or len(self.files) >= _MAX_BASELINES:
            self.omitted = True
            return
        self.header_bytes -= header_bytes
        if isinstance(before, bytes) or isinstance(after, bytes):
            body = None
        elif body is None and self.body_bytes and abs(len(before or "") - len(after or "")) <= _MAX_HUNK_CHARS:
            body = _hunks(before, after)
        # Never persist partial hunks or anything from a credential file, including removed lines.
        size = 0
        if private:
            entry.update(hidden=True, truncated=True)
            if body is not None:
                entry.update(added=body.count("\n+"), removed=body.count("\n-"))
            elif before is None or after is None:
                # A net creation/deletion can be counted even when a hunk would exceed the budget.
                content = before if after is None else after
                if isinstance(content, str):
                    count = content.count("\n") + int(bool(content) and not content.endswith("\n"))
                    entry.update(added=count if after else 0, removed=count if before else 0)
        elif body != "":
            if body and len(body) <= _MAX_HUNK_CHARS:
                size = len(json.dumps(body)) - 2
            if body and 0 < size <= self.body_bytes:
                entry["patch"] += body
                self.body_bytes -= size
            else:
                size = 0
                entry["truncated"] = True
        original = self._snapshot(before, private)
        moved_text = self._snapshot(after, private) if rename else None
        try:
            path.encode("utf-8")
        except UnicodeEncodeError:
            # Keep the baseline in case a later helper reverts or moves it to an encodable path.
            entry = None
        self.files[path] = _Edit(source, original, moved_text, private, entry, header_bytes, size)


# The workspace interpreter runs one cell at a time, including calls on reused threads and asyncio contexts.
_cell: _CellEdits | None = None


@dataclass(eq=False)
class _Publication:
    file: _File
    source: Path
    target: Path
    staged: os.stat_result | None
    body: str
    private: bool = False
    unlinking: bool = False
    copied: bool = False
    finishing: bool = False
    # What other helpers have since reported at our source: the file, and its text if there is one.
    replacement: os.stat_result | None = None
    latest: tuple[str | None] | None = None

    def produced(self, f: _File) -> bool:
        return bool(self.staged and f.info and _identity(f.info) == _identity(self.staged))

    def observed_by(self, f: _File) -> bool:
        return not self.copied and self.produced(f)

    def follows(self, other: _Publication, pending: list[_Publication]) -> bool:
        """Whether this started from the other's result, possibly through more unreported changes."""
        f = self.file
        for _ in range(len(pending) + 1):
            if other.produced(f):
                return True
            producer = next((p for p in pending if p.produced(f)), None)
            if producer is None:
                break
            f = producer.file
        return False

    def finish(self, cell: _CellEdits, *, copy_only: bool = False, delete_only: bool = False,
               inferred: bool = False) -> None:
        if copy_only or inferred:
            # Seeing the destination proves only the link. The source unlink can still succeed or fail.
            # Finding the source gone doesn't prove who removed it: ours can still remove its successor.
            self.copied = True
        self.finishing = True
        f = self.file
        source = self.target if copy_only else self.source
        target = self.source if delete_only else self.target
        before = None if copy_only else f.before
        after = None if delete_only else f.after
        body = None if copy_only or delete_only or f.bom else self.body
        if f.bom:
            # Reads strip the signature; writes to an absent path include it in the supplied text.
            before = "\ufeff" + before if before is not None else None
            after = "\ufeff" + after if after is not None else None
        # A later writer can read our inode (or recreate an unlinked path) before the syscall returns.
        # Fold those predecessors first, but never infer an unlink from a move still waiting to link,
        # or from one that is about to remove what we published.
        behind = self.latest is None
        for earlier in cell.pending.copy():
            if earlier.finishing or earlier not in cell.pending:
                continue
            if behind and earlier.observed_by(f):
                earlier.finish(cell, copy_only=bool(earlier.file.move_to))
            elif (earlier.unlinking and earlier.source == target
                  and (copy_only or f.before is None or source != target)
                  and not earlier.follows(self, cell.pending)):
                earlier.finish(cell, delete_only=earlier.copied, inferred=True)
        if self.latest and not copy_only:
            # We passed the check before another change landed, e.g. a replace after a deletion.
            before, body = self.latest[0], None
        self.finishing = False
        if not (copy_only or inferred):
            cell.pending.remove(self)
        prior = cell.files.get(str(self.source))
        if before is not None or after is not None:
            private = self.private or bool(prior and prior.private)
            cell.publish(str(source), str(target), before, after, body, private)
        for other in cell.pending:
            if other is self:
                continue
            if other.source == target:
                other.replacement, other.latest = self.staged if after is not None else None, (after,)
            elif other.source == source:
                other.replacement, other.latest = None, (None,)

    def complete(self, cell: _CellEdits, success: bool) -> None:
        while True:
            # Never hold the reporting lock across a filesystem hook. If another publication won
            # while we checked the staged inode, sample again rather than reverse the two writes.
            version = cell.visible
            linked = self.staged and not self.copied and self.still_linked(success)
            removed = self.unlinking and (success or not self.source.exists()) and not self.replaced()
            with cell.lock:
                if self not in cell.pending:
                    return
                if cell is not _cell:
                    cell.pending.remove(self)
                    return
                if version is not cell.visible:
                    continue
                # Two replaces can pass preflight against the same original. A superseded inode only
                # matters if a pending successor read it, and doesn't know a newer state of the path.
                linked = linked or any(p.latest is None and self.observed_by(p.file) for p in cell.pending)
                if linked or removed:
                    self.finish(cell, copy_only=bool(self.file.move_to and not removed),
                                delete_only=bool(self.file.move_to and not linked))
                if self in cell.pending:
                    cell.pending.remove(self)
                cell._notify()
                return

    def replaced(self) -> bool:
        # A replace that checked the path before our unlink can still land after it.
        try:
            return bool(self.replacement and os.path.samestat(self.source.lstat(), self.replacement))
        except (FileNotFoundError, NotADirectoryError):
            return False

    def still_linked(self, success: bool) -> bool:
        try:
            return (os.path.samestat(self.target.lstat(), self.staged)
                    and (success or self.target.read_bytes() == self.file.encode()))
        except (FileNotFoundError, NotADirectoryError):
            return False


@contextmanager
def _publishing(f: _File, staged: Path | None, body: str) -> Iterator[_Publication | None]:
    cell = _cell
    if cell is None or cell.owner != os.getpid():
        yield None
        return
    source = f.path.resolve()
    target = f.move_to.path.resolve() if f.move_to else source
    publication = _Publication(f, source, target, staged.stat() if staged else None, body)
    with cell.lock:
        cell._register(publication)
    success = False
    try:
        yield publication
        success = True
    finally:
        if cell.owner == os.getpid():
            publication.complete(cell, success)


@contextmanager
def collect_edits(notify: Callable[[dict[str, Any]], None] | None = None) -> Iterator[list[dict[str, Any]]]:
    global _cell
    cell = _CellEdits(notify)
    result: list[dict[str, Any]] = []
    _cell = cell
    try:
        yield result
    finally:
        if os.getpid() == cell.owner:
            with cell.lock:
                _cell = None
                result.extend(cell.visible.values())


def _noop() -> None:
    pass


def _commit(files: list[_File], check_cancel: Callable[[], None]) -> Changes:
    changed = [f for f in files if f.move_to or f.before != f.after]
    touched = []
    for f in changed:
        touched.append(f)
        if f.move_to:
            touched.append(f.move_to)
    hunks = [_hunks(f.before, f.after) for f in changed]
    text = "\n".join(f.diff(body) for f, body in zip(changed, hunks))
    result = Changes(tuple(f.name for f in touched), text or "No changes")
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
            # Not the secrets module: loaded in the worker, it would hide a project's own secrets.py from cells.
            tmp = parent.absolute() / f".freehand-{os.urandom(8).hex()}"
            # The kernel applies the umask and default ACLs to new files; reading the umask here would change it for
            # other threads. A copy of an existing file stays private until it gets that file's mode.
            mode = 0o666 if f.info is None else 0o600
            with open(tmp, "xb", opener=lambda path, flags, mode=mode: os.open(path, flags, mode)) as stream:
                staged[f.path] = tmp
                cleanup.callback(tmp.unlink, missing_ok=True)
                stream.write(data)
            if f.info is not None:
                os.chmod(tmp, stat.S_IMODE(f.info.st_mode))
        for f in touched:
            check_cancel()
            f.check_unchanged()
        for f, body in zip(changed, hunks):
            with _publishing(f, staged.get(f.path), body) as publication:
                if f.move_to or f.before is None:
                    # The destination must still be absent at the instant the file becomes visible.
                    check_cancel()
                    os.link(staged[f.path], (f.move_to or f).path)
                    if not f.move_to:
                        continue
                # Other paths may have been published since preflight, including this move's destination.
                f.check_unchanged()
                check_cancel()
                if f.move_to and (not os.path.samestat(staged[f.path].stat(), f.move_to.path.lstat())
                                  or staged[f.path].read_bytes() != f.encode()):
                    raise ValueError(f"{f.move_to.name}: destination changed during move")
                if f.move_to or f.after is None:
                    if publication:
                        publication.unlinking = True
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
