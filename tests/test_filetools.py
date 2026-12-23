"""Offline tests for the file helpers used in the host and the workspace interpreter."""
import codecs
import json
import os
import signal
import stat
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from freehand.runtime.filetools import apply_patch, collect_edits, edit_file, read_file, write_file


def test_read_file_ranges_and_display(tmp_path):
    path = tmp_path / "a file"
    path.write_bytes("first\r\nα\u2028β\f\n\nlast".encode())
    head = read_file(path, end=2)
    assert head.text == "first\nα\u2028β\f\n"
    assert repr(head) == "first\nα\u2028β\f"
    middle = read_file(path, 2, 3, numbered=True)
    assert repr(middle) == "2: α\u2028β\f\n3: "
    assert middle.text == "α\u2028β\f\n\n"
    assert middle.lines() == ["α\u2028β\f", ""]
    assert repr(read_file(path, -2, numbered=True)) == "3: \n4: last"
    assert read_file(path, -3, -2).text == middle.text
    assert read_file(path, 2, -1).text == "α\u2028β\f\n\nlast"
    assert read_file(path, -2, 3).text == "\n"
    assert read_file(path, -100, 100).text == read_file(path).text
    assert read_file(path, 5).text == read_file(path, 3, 2).text == read_file(path, end=-5).text == ""


def test_read_file_multiple_ranges(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(codecs.BOM_UTF8 + b"one\r\ntwo\r\nthree\r\nfour\r\nfive")
    result = read_file(path, [(1, 2), (4, None)], numbered=True)
    assert repr(result) == "1: one\n2: two\n--\n4: four\n5: five"
    assert result.text == "one\ntwo\nfour\nfive" and result.lines() == ["one", "two", "four", "five"]
    assert repr(read_file(path, [(1, 2), (4, None)])) == "one\ntwo\n--\nfour\nfive"
    # Order and overlaps are kept, and the unterminated last line stays a line of its own.
    assert read_file(path, [(-1, None), [1, 2], (2, -4)]).lines() == ["five", "one", "two", "two"]
    # Ranges outside the file select nothing, so they add neither lines nor separators.
    assert repr(read_file(path, [(9, 12), (2, 2), (4, 3)], numbered=True)) == "2: two"
    assert repr(read_file(path, [(9, 12), (20, None)])) == ""
    whole = read_file(path)
    assert read_file(path, [(1, None)]).text == whole.text and repr(read_file(path, [(1, None)])) == repr(whole)


@pytest.mark.parametrize("ranges, end, message", [
    ([], None, "non-empty list"), ([(1, 2)], 3, "non-empty list"), ((1, 2), None, "range 1: expected"),
    ([(1, 2), (3,)], None, "range 2: expected"), ([(1, 2), (0, 2)], None, "range 2: start"),
    ([(1, 0)], None, "range 1: end"), ([(True, 2)], None, "range 1: start"), (["12"], None, "range 1: expected"),
])
def test_read_file_rejects_invalid_ranges(tmp_path, ranges, end, message):
    path = tmp_path / "file"
    path.write_text("one\ntwo\n")
    with pytest.raises(ValueError, match=message):
        read_file(path, ranges, end)


def test_read_file_empty_and_missing(tmp_path):
    path = tmp_path / "empty"
    with pytest.raises(FileNotFoundError):
        read_file(path)
    path.touch()
    result = read_file(path, -1, numbered=True)
    assert result.text == repr(result) == "" and result.lines() == []


@pytest.mark.parametrize("kwargs", [{"start": 0}, {"end": 0}, {"start": True}, {"end": 2.5}, {"numbered": "no"}])
def test_read_file_rejects_invalid_arguments(tmp_path, kwargs):
    path = tmp_path / "file"
    path.touch()
    with pytest.raises(ValueError):
        read_file(path, **kwargs)


@pytest.mark.parametrize("newline", ["\r\n", "\n"])
@pytest.mark.parametrize("bom", [codecs.BOM_UTF8, b""])
def test_utf8_bom_mode_and_line_endings(tmp_path, newline, bom):
    path = tmp_path / "file"
    path.write_bytes(bom + f"a{newline}b{newline}".encode())
    path.chmod(0o751)
    source = read_file(path, numbered=True)
    assert source.text == "a\nb\n" and source.lines() == ["a", "b"]
    change = edit_file(path, "a\nb", "α\nβ", expected=source.text)
    assert change.files == (str(path),) and "-a\n-b\n+α\n+β" in change.diff
    assert path.read_bytes() == bom + f"α{newline}β{newline}".encode()
    write_file(path, "c\nd\n", mode="append")
    assert path.read_bytes() == bom + f"α{newline}β{newline}c{newline}d{newline}".encode()
    write_file(path, "z\n", expected=path.read_text(encoding="utf-8"))
    assert path.read_bytes() == bom + f"z{newline}".encode()
    assert stat.S_IMODE(path.stat().st_mode) == 0o751
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("umask", [0o002, 0o022, 0o077])
def test_new_files_get_the_permissions_open_would_give_them(tmp_path, umask):
    previous = os.umask(umask)
    try:
        (tmp_path / "expected").touch()
        write_file(tmp_path / "written", "a\n")
        write_file(tmp_path / "appended", "a\n", mode="append")
        apply_patch("*** Begin Patch\n*** Add File: added\n+a\n*** End Patch", root=tmp_path)
    finally:
        os.umask(previous)
    modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in tmp_path.iterdir()}
    assert modes == dict.fromkeys(("expected", "written", "appended", "added"), 0o666 & ~umask)


def test_changing_directory_while_publishing_leaves_no_staged_file(tmp_path, monkeypatch):
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path)
    link = os.link

    def move_away(staged, target):
        os.chdir(tmp_path / "other")
        link(staged, tmp_path / target)

    monkeypatch.setattr(os, "link", move_away)
    write_file("new", "a\n")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new", "other"]


def test_the_staged_copy_of_a_private_file_is_never_readable_by_others(tmp_path, monkeypatch):
    path = tmp_path / "private"
    path.write_text("old")
    path.chmod(0o600)
    chmod, staged = os.chmod, []

    def record(target, mode, **kwargs):
        staged.append(stat.S_IMODE(os.stat(target).st_mode))
        chmod(target, mode, **kwargs)

    monkeypatch.setattr(os, "chmod", record)
    write_file(path, "new")
    assert staged == [0o600] and stat.S_IMODE(path.stat().st_mode) == 0o600


def test_create_literal_edits_and_order(tmp_path):
    path = tmp_path / "sub" / "nested" / "file"
    write_file(path, "a\r\nb\nc")
    edit_file(path, [("a", "b"), {"old_text": "b", "new_text": r"\1$&", "replace_all": True}])
    assert path.read_bytes() == b"\\1$&\r\n\\1$&\nc"
    edit_file(path, r"\1$&", "<>", replace_all=True)
    assert path.read_bytes() == b"<>\r\n<>\nc"
    edit_file(path, "\n<>\n", "\n!\n")
    assert path.read_bytes() == b"<>\r\n!\r\nc"
    assert not edit_file(path, "c", "c").files


@pytest.mark.parametrize("bad", [("", "x"), ("missing", "x"), ("aa", "x"), ("a", None), ("a", "\0"), [],
                                {"old_text": "abc", "new_text": "", "replace_all": "false"}])
def test_failed_later_edit_preserves_original(tmp_path, bad):
    path = tmp_path / "target"
    path.write_text("abc")
    before = path.stat().st_ino
    with pytest.raises(ValueError, match="edit 2"):
        edit_file(path, [("bc", "aa"), bad])
    assert path.read_text() == "abc" and path.stat().st_ino == before


def test_stale_writes_are_rejected(tmp_path):
    path = tmp_path / "file"
    with pytest.raises(ValueError, match="existing"):
        write_file(path, "a", expected="")
    write_file(path, "one")
    old = path.read_text()
    write_file(path, "two")
    with pytest.raises(ValueError, match="expected"):
        write_file(path, "later", expected=old)
    with pytest.raises(ValueError, match="expected"):
        edit_file(path, "two", "later", expected=old)
    assert path.read_text() == "two"


def test_reject_non_text_and_symlinks(tmp_path):
    target = tmp_path / "file"
    for data in (b"\xff", b"data\x00"):
        target.write_bytes(data)
        with pytest.raises(ValueError):
            read_file(target)
        with pytest.raises(ValueError):
            write_file(target, "b")
        assert target.read_bytes() == data
    target.write_text("a")
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        read_file(link)
    with pytest.raises(ValueError, match="symlink"):
        edit_file(link, "a", "b")
    assert link.is_symlink() and target.read_text() == "a"


def test_failed_replace_cleans_staging_file(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_text("old")

    def fail(src, dst):
        assert dst == path
        raise OSError("read only")

    monkeypatch.setattr(os, "replace", fail)
    with collect_edits() as edits, pytest.raises(OSError, match="read only"):
        write_file(path, "new")
    assert not edits
    assert list(tmp_path.iterdir()) == [path] and path.read_text() == "old"


PATCH = """*** Begin Patch
*** Add File: sub/new
+α
*** Delete File: old
*** Update File: file
@@ start
 old
-a
+b
@@
-old
+new
*** End of File
*** End Patch"""


def test_multi_file_patch(tmp_path):
    file = tmp_path / "file"
    file.write_bytes(codecs.BOM_UTF8 + b"start\r\nold\r\na\r\nold\r\nold")
    file.chmod(0o750)
    (tmp_path / "old").touch()
    result = apply_patch(PATCH, root=tmp_path)
    assert result.files == ("sub/new", "old", "file") and "+α" in repr(result)
    assert file.read_bytes() == codecs.BOM_UTF8 + b"start\r\nold\r\nb\r\nold\r\nnew"
    assert file.stat().st_mode & 0o777 == 0o750
    assert (tmp_path / "sub/new").read_text() == "α\n"
    assert not (tmp_path / "old").exists()


@pytest.mark.parametrize("patch", [PATCH[:-3], PATCH.replace("@@ start", "no header"), PATCH.replace("-a", "-z"),
                                   PATCH.replace("*** End of File\n", ""), PATCH.replace("sub/new", "file"),
                                   PATCH.replace("file\n@@", "./old\n@@"), PATCH.replace("+α", "α")])
def test_patch_preflight_is_all_files_or_none(tmp_path, patch):
    file = tmp_path / "file"
    before = "start\nold\na\nold\nold\n"
    file.write_text(before)
    (tmp_path / "old").touch()
    with pytest.raises((OSError, ValueError)):
        apply_patch(patch, root=tmp_path)
    assert file.read_text() == before and (tmp_path / "old").exists() and not (tmp_path / "sub").exists()


def test_first_hunk_header_optional_per_update(tmp_path):
    (tmp_path / "a").write_text("first\nold\nlast\n")
    (tmp_path / "b").write_text("old\n")
    patch = """*** Begin Patch
*** Update File: a
 first
-old
+new
@@
-last
+end
*** Update File: b
-old
+updated
*** End Patch"""
    apply_patch(patch, root=tmp_path)
    assert (tmp_path / "a").read_text() == "first\nnew\nend\n"
    assert (tmp_path / "b").read_text() == "updated\n"


@pytest.mark.parametrize("body, error", [("-old\n+new", "not unique"), ("-old \n+new", "not found"),
                                        ("-old\n+new\n*** End of File\n+later", "expected @@")])
def test_implicit_first_hunk_still_requires_exact_unique_match_and_later_headers(tmp_path, body, error):
    path = tmp_path / "file"
    path.write_text("old\nold\n")
    with pytest.raises(ValueError, match=error):
        apply_patch(f"*** Begin Patch\n*** Update File: file\n{body}\n*** End Patch", root=tmp_path)
    assert path.read_text() == "old\nold\n"


MOVE = """*** Begin Patch
*** Update File: old name
*** Move to: sub/new name
-old
+new
*** End Patch"""


def test_edit_reports_have_two_lines_of_context(tmp_path):
    path = tmp_path / "example"
    path.write_text("".join(f"line {i}\n" for i in range(1, 13)) + "end")
    with collect_edits() as edits:
        write_file(path, path.read_text().replace("line 4\n", "added\n").replace("end", "finish"))
    assert edits[0]["patch"].split("\n", 2)[2] == (
        "@@ -2,5 +2,5 @@\n line 2\n line 3\n-line 4\n+added\n line 5\n line 6\n"
        "@@ -11,3 +11,3 @@\n line 11\n line 12\n-end\n\\ No newline at end of file\n"
        "+finish\n\\ No newline at end of file")


@pytest.mark.parametrize("line", ['key = "output"', 'if (event.key === "Enter") {', 'password = "example"'])
def test_ordinary_files_are_shown_whatever_their_lines_mention(tmp_path, line):
    # Only the path decides. Guessing from content hid ordinary code and still missed credentials.
    path = tmp_path / "module.py"
    path.write_text(f"{line}\nx = 1\n")
    with collect_edits() as edits:
        write_file(path, f"{line}\nx = 2\n{line}\n")
    edit, = edits
    assert edit["patch"].endswith(f"@@ -1,2 +1,3 @@\n {line}\n-x = 1\n+x = 2\n+{line}")
    assert not edit.get("hidden") and not edit.get("truncated")


@pytest.mark.parametrize("size", [1, 100_000])
def test_private_net_change_has_only_headers_and_known_counts(tmp_path, size):
    path = tmp_path / ".env"
    with collect_edits() as edits:
        write_file(path, "first\n")
        write_file(path, "PRIVATE_MARKER\n" + "x" * size, mode="append")
    edit, = edits
    assert edit["patch"] == f'--- /dev/null\n+++ {json.dumps("b/" + str(path))}\n'
    assert edit["truncated"] and edit["hidden"] and edit["added"] == 3 and edit["removed"] == 0


@pytest.mark.parametrize("name", [
    ".docker/config", ".kube/config", ".env.local", "server.PEM", ".pgpass", ".htpasswd", "secrets.yml",
    ".cargo/credentials.toml", "gh/hosts.yml", "GitHub CLI/hosts.yml",
])
def test_known_credential_files_do_not_publish_content(tmp_path, name):
    with collect_edits() as edits:
        write_file(tmp_path / name, "PRIVATE_MARKER")
        write_file(tmp_path / "hosts.yml", "shown\n")
    assert "PRIVATE_MARKER" not in json.dumps(edits)
    hidden, shown = edits
    assert hidden["hidden"] and hidden["truncated"] and shown["patch"].endswith("+shown")


@pytest.mark.parametrize("location", ["source", "destination"])
@pytest.mark.parametrize("private_alias", [True, False])
def test_moves_check_both_supplied_and_resolved_directory_names(tmp_path, location, private_alias):
    alias, real = (".ssh", "dotfiles") if private_alias else ("dotfiles", ".ssh")
    (tmp_path / real).mkdir()
    (tmp_path / alias).symlink_to(real, target_is_directory=True)
    src = f"{alias}/file" if location == "source" else "public"
    dst = "public" if location == "source" else f"{alias}/file"
    (tmp_path / src).write_text("old\nPRIVATE_MARKER\n")
    patch = MOVE.replace("old name", src).replace("sub/new name", dst)
    with collect_edits() as edits:
        apply_patch(patch, root=tmp_path)
        edit_file(tmp_path / dst, "new", "newer")
    assert "PRIVATE_MARKER" not in json.dumps(edits)
    assert edits[0]["truncated"]


def test_partial_copy_inherits_a_pending_writers_private_alias(tmp_path, monkeypatch):
    (tmp_path / "public").mkdir()
    alias = tmp_path / ".ssh"
    alias.symlink_to("public", target_is_directory=True)
    dest = tmp_path / "dest"
    link = os.link

    def publish(staged, target):
        link(staged, target)
        if target == alias / "source":
            with pytest.raises(ValueError, match="destination changed"):
                _move(tmp_path, "public/source", "dest", "old", "new")
        elif target == dest:
            edit_file(dest, "new", "final")

    events = []
    monkeypatch.setattr(os, "link", publish)
    with collect_edits(events.append) as edits:
        write_file(alias / "source", "old\nPRIVATE_MARKER\n")
    assert dest.read_text() == "final\nPRIVATE_MARKER\n" and (alias / "source").exists()
    assert "PRIVATE_MARKER" not in json.dumps(events)
    assert len(edits) == 2 and all(e["hidden"] for e in edits)


@pytest.mark.parametrize("existing", [False, True])
def test_full_report_tracks_baselines_and_promotes_later_edits_under_churn(tmp_path, existing):
    scratch = [tmp_path / str(i) for i in range(142)]
    if existing:
        for path in scratch:
            path.write_text("start")
    with collect_edits() as edits:
        for path in scratch[:128]:
            write_file(path, "temporary")
        write_file(tmp_path / "permanent", "kept")
        for path in scratch[128:]:
            write_file(path, "temporary")
        for path in scratch:
            if existing:
                write_file(path, "start")
            else:
                apply_patch(f"*** Begin Patch\n*** Delete File: {path.name}\n*** End Patch", root=tmp_path)
    assert [e["path"] for e in edits] == [str(tmp_path / "permanent")]
    assert "+kept" in edits[0]["patch"]


@pytest.mark.parametrize("keep_bom", [True, False])
def test_delete_and_recreate_compares_bom_as_part_of_file(tmp_path, keep_bom):
    path = tmp_path / "file"
    path.write_bytes(codecs.BOM_UTF8 + b"text")
    with collect_edits() as edits:
        apply_patch("*** Begin Patch\n*** Delete File: file\n*** End Patch", root=tmp_path)
        write_file(path, "\ufefftext" if keep_bom else "text")
    if keep_bom:
        assert edits == []
    else:
        assert "-\ufefftext\n" in edits[0]["patch"] and "+text\n" in edits[0]["patch"]


@pytest.mark.parametrize("create", [True, False])
def test_late_publication_cannot_reverse_a_threaded_overwrite(tmp_path, monkeypatch, create):
    linked = threading.Event()
    resume = threading.Event()
    ready = threading.Event()
    both_checked = threading.Event()
    publish = os.link if create else os.replace

    def pause(staged, target):
        if not create:
            # Both replaces can pass the optimistic check against the same original inode.
            if ready.is_set():
                both_checked.set()
                assert linked.wait(5)
                publish(staged, target)
                return
            ready.set()
            assert both_checked.wait(5)
        publish(staged, target)
        linked.set()
        assert resume.wait(5)

    path = tmp_path / "file"
    if not create:
        path.write_text("start")
    monkeypatch.setattr(os, "link" if create else "replace", pause)
    with collect_edits() as edits, ThreadPoolExecutor(2) as pool:
        first = pool.submit(write_file, path, "one")
        try:
            assert (linked if create else ready).wait(5)
            second = pool.submit(write_file, path, "two")
            second.result(timeout=3)
        finally:
            resume.set()
        first.result(timeout=3)
    assert path.read_text() == "two"
    changed, = edits
    assert changed["patch"].startswith("--- /dev/null\n") if create else "-start\n" in changed["patch"]
    assert "+two\n" in changed["patch"] and "one" not in changed["patch"]


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="POSIX signal")
def test_edit_callback_does_not_suppress_application_alarm(tmp_path):
    def alarm(*args):
        raise TimeoutError("application alarm")

    old = signal.signal(signal.SIGALRM, alarm)
    try:
        with pytest.raises(TimeoutError, match="application alarm"):
            with collect_edits(lambda e: signal.raise_signal(signal.SIGALRM)):
                write_file(tmp_path / "published", "ok")
    finally:
        signal.signal(signal.SIGALRM, old)
    assert (tmp_path / "published").read_text() == "ok"


@pytest.mark.parametrize("before_link", [True, False])
def test_a_concurrent_helper_can_only_observe_the_published_part_of_a_move(tmp_path, monkeypatch, before_link):
    source = tmp_path / "old name"
    dest = tmp_path / "sub/new name"
    source.write_text("old\n")
    paused, resume = threading.Event(), threading.Event()
    link, unlink = os.link, os.unlink

    def pause():
        paused.set()
        assert resume.wait(5)

    def delayed_link(staged, target):
        if target == dest:
            pause()
        link(staged, target)

    def delayed_unlink(path, **kwargs):
        if path == source:
            pause()
        unlink(path, **kwargs)

    if before_link:
        monkeypatch.setattr(os, "link", delayed_link)
    else:
        monkeypatch.setattr(os, "unlink", delayed_unlink)

    def intervene():
        path = source if before_link else dest
        apply_patch(f"*** Begin Patch\n*** Delete File: {path}\n*** End Patch")
        if before_link:
            write_file(source, "old\n")
            dest.mkdir()

    events = []
    with collect_edits(events.append) as edits, ThreadPoolExecutor(2) as pool:
        moving = pool.submit(apply_patch, MOVE, root=tmp_path)
        try:
            assert paused.wait(5)
            pool.submit(intervene).result(timeout=3)
        finally:
            resume.set()
        if before_link:
            with pytest.raises(FileExistsError):
                moving.result(timeout=3)
        else:
            moving.result(timeout=3)
    if before_link:
        assert dest.is_dir() and source.read_text() == "old\n"
        assert not edits and all(e["path"] != str(dest) for event in events for e in event["edits"])
    else:
        assert not dest.exists() and not source.exists()
        deleted, = edits
        assert deleted["path"] == str(source) and "+++ /dev/null\n" in deleted["patch"]


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="POSIX signal")
@pytest.mark.parametrize("operation", ["link", "replace", "unlink", "move"])
def test_alarm_after_the_filesystem_change_preserves_the_publication(tmp_path, monkeypatch, operation):
    path = tmp_path / "old name"
    function = "unlink" if operation == "move" else operation
    publish = getattr(os, function)

    def alarm(*args):
        raise TimeoutError("application alarm")

    def interrupted(*args, **kwargs):
        publish(*args, **kwargs)
        if path in args:
            signal.raise_signal(signal.SIGALRM)

    if operation in ("move", "unlink"):
        path.write_text("old\n")
    old = signal.signal(signal.SIGALRM, alarm)
    try:
        with collect_edits() as edits:
            if operation == "replace":
                write_file(path, "first\n")
            monkeypatch.setattr(os, function, interrupted)
            with pytest.raises(TimeoutError, match="application alarm"):
                if operation == "move":
                    apply_patch(MOVE, root=tmp_path)
                elif operation == "unlink":
                    apply_patch("*** Begin Patch\n*** Delete File: old name\n*** End Patch", root=tmp_path)
                else:
                    write_file(path, "second\n")
    finally:
        signal.signal(signal.SIGALRM, old)
    edit, = edits
    if operation == "move":
        assert not path.exists() and edit["patch"].startswith("diff --git ")
    elif operation == "unlink":
        assert not path.exists() and "+++ /dev/null\n" in edit["patch"]
    else:
        assert path.read_text() == "second\n" and "+second" in edit["patch"] and "first" not in edit["patch"]


def _delete(root, path):
    apply_patch(f"*** Begin Patch\n*** Delete File: {path}\n*** End Patch", root=root)


@pytest.mark.parametrize("name", [".env", "ordinary"])
def test_a_move_that_consumes_an_unreported_move_keeps_its_history(tmp_path, monkeypatch, name):
    (tmp_path / name).write_text("MODE=old\nx=1\ny=2\nz=3\nOTHER=UNCHANGED\n")
    first, second, resume = threading.Event(), threading.Event(), threading.Event()
    unlink = os.unlink

    def pause(path, **kwargs):
        if path == tmp_path / "temp":
            second.set()
            assert resume.wait(5)
        unlink(path, **kwargs)
        if path == tmp_path / name:
            first.set()
            assert second.wait(5)

    monkeypatch.setattr(os, "unlink", pause)
    events = []
    with collect_edits(events.append) as edits, ThreadPoolExecutor(2) as pool:
        a = pool.submit(_move, tmp_path, name, "temp", "MODE=old", "MODE=middle")
        assert first.wait(5)
        b = pool.submit(_move, tmp_path, "temp", "out", "MODE=middle", "MODE=final")
        try:
            a.result(timeout=5)
        finally:
            resume.set()
        b.result(timeout=5)
    assert [p.name for p in tmp_path.iterdir()] == ["out"]
    assert "UNCHANGED" not in json.dumps([events, edits])
    edit, = edits
    source, dest = (json.dumps(f"{side}/{tmp_path / path}") for side, path in (("a", name), ("b", "out")))
    headers = f"diff --git {source} {dest}\n--- {source}\n+++ {dest}\n"
    if name == ".env":
        assert edit["patch"] == headers and edit["hidden"]
    else:
        assert edit["patch"] == headers + "@@ -1,3 +1,3 @@\n-MODE=old\n+MODE=final\n x=1\n y=2"


@pytest.mark.parametrize("when", ["linked", "checked"])
def test_a_copy_left_by_a_failed_move_keeps_a_deleted_sources_private_alias(tmp_path, monkeypatch, when):
    (tmp_path / "public").mkdir()
    (tmp_path / ".ssh").symlink_to("public", target_is_directory=True)
    link = os.link

    def publish(staged, target):
        if target == tmp_path / "dest" and when == "checked":
            _delete(tmp_path, "public/source")
        link(staged, target)
        if target == tmp_path / "dest" and when == "linked":
            _delete(tmp_path, "public/source")

    monkeypatch.setattr(os, "link", publish)
    events = []
    with collect_edits(events.append) as edits:
        write_file(tmp_path / ".ssh/source", "old\nPRIVATE_MARKER\n")
        with pytest.raises(ValueError):
            _move(tmp_path, "public/source", "dest", "old", "new")
    assert (tmp_path / "dest").read_text() == "new\nPRIVATE_MARKER\n"
    assert "PRIVATE_MARKER" not in json.dumps([events, edits])
    edit, = edits
    assert edit["path"] == str(tmp_path / "dest") and edit["hidden"] and edit["added"] == 2


def test_private_content_stays_private_after_a_raw_rename(tmp_path):
    with collect_edits() as edits:
        write_file(tmp_path / ".env", "one\nPRIVATE_MARKER\n")
        (tmp_path / ".env").rename(tmp_path / "public")
        edit_file(tmp_path / "public", "one\nPRIVATE", "two\nPRIVATE")
        write_file(tmp_path / "other", "visible\n")
    assert "PRIVATE_MARKER" not in json.dumps(edits)
    assert [e["path"] for e in edits if "+visible" in e["patch"]] == [str(tmp_path / "other")]


def test_replacing_a_private_file_does_not_hide_a_later_unrelated_file(tmp_path):
    # The new file can reuse the inode number that the private one just released.
    with collect_edits() as edits:
        for i in range(20):
            write_file(tmp_path / ".env", f"value {i}\n")
            write_file(tmp_path / f"public{i}", "one\n")
            edit_file(tmp_path / f"public{i}", "one", "two")
    assert len(edits) == 21 and [e["path"] for e in edits if e.get("hidden")] == [str(tmp_path / ".env")]


@pytest.mark.parametrize("last", ["deletion", "replacement"])
@pytest.mark.parametrize("operation", ["delete", "move"])
def test_a_replacement_overlapping_an_unlink_reports_what_is_on_disk(tmp_path, monkeypatch, last, operation):
    path = tmp_path / "file"
    path.write_text("old\n")
    ready, unlinked, replaced, resume = (threading.Event() for _ in range(4))
    replace, unlink = os.replace, os.unlink

    def delayed_replace(staged, target):
        ready.set()
        assert unlinked.wait(5)
        if last == "deletion":
            # The replacement lands first, so the pending unlink removes the new file.
            replace(staged, target)
            replaced.set()
        else:
            replace(staged, target)

    def delayed_unlink(name, **kwargs):
        if name != path:
            return unlink(name, **kwargs)
        if last == "deletion":
            unlinked.set()
            assert replaced.wait(5)
        unlink(name, **kwargs)
        unlinked.set()
        assert resume.wait(5)

    monkeypatch.setattr(os, "replace", delayed_replace)
    monkeypatch.setattr(os, "unlink", delayed_unlink)
    with collect_edits() as edits, ThreadPoolExecutor(2) as pool:
        writing = pool.submit(write_file, path, "new\n")
        assert ready.wait(5)
        if operation == "delete":
            removing = pool.submit(_delete, tmp_path, "file")
        else:
            removing = pool.submit(_move, tmp_path, "file", "dest", "old", "moved")
        try:
            writing.result(timeout=5)
        finally:
            resume.set()
        removing.result(timeout=5)
    patches = {e["path"]: e["patch"] for e in edits}
    if last == "replacement":
        assert path.read_text() == "new\n" and patches.pop(str(path)).endswith("@@ -1 +1 @@\n-old\n+new")
        if operation == "move":
            assert patches.pop(str(tmp_path / "dest")).endswith("@@ -0,0 +1 @@\n+moved")
    elif operation == "move":
        assert not path.exists() and patches.pop(str(tmp_path / "dest")).endswith("-old\n+moved")
    else:
        assert not path.exists() and "+++ /dev/null\n" in patches.pop(str(path))
    assert not patches


@pytest.mark.parametrize("move", [False, True])
def test_recreating_a_path_before_unlink_returns_uses_the_previous_baseline(tmp_path, monkeypatch, move):
    path = tmp_path / "target"
    path.write_text("old\n")
    source = tmp_path / "source"
    source.write_text("first\n")
    unlinked, resume = threading.Event(), threading.Event()
    unlink = os.unlink

    def delayed_unlink(name, **kwargs):
        unlink(name, **kwargs)
        if name == path:
            unlinked.set()
            assert resume.wait(5)

    monkeypatch.setattr(os, "unlink", delayed_unlink)
    with collect_edits() as edits, ThreadPoolExecutor(2) as pool:
        deleting = pool.submit(apply_patch, "*** Begin Patch\n*** Delete File: target\n*** End Patch", root=tmp_path)
        try:
            assert unlinked.wait(5)
            if move:
                replacing = pool.submit(_move, tmp_path, "source", "target", "first", "new")
            else:
                replacing = pool.submit(write_file, path, "new\n")
            replacing.result(timeout=3)
        finally:
            resume.set()
        deleting.result(timeout=3)
    patches = {e["path"]: e["patch"] for e in edits}
    assert path.read_text() == "new\n" and patches[str(path)].endswith("-old\n+new")
    assert (str(source) in patches) == move


@pytest.mark.parametrize("removes_successor", [True, False])
def test_a_second_deletion_can_remove_the_recreated_file(tmp_path, monkeypatch, removes_successor):
    path = tmp_path / "file"
    path.write_text("old\n")
    ready, resume = threading.Event(), threading.Event()
    unlink = os.unlink

    def delayed(name, **kwargs):
        if name == path and threading.current_thread() is not threading.main_thread():
            ready.set()
            assert resume.wait(5)
            if not removes_successor:
                raise PermissionError("denied")
        unlink(name, **kwargs)

    monkeypatch.setattr(os, "unlink", delayed)
    with collect_edits() as edits, ThreadPoolExecutor(1) as pool:
        second = pool.submit(_delete, tmp_path, "file")
        try:
            assert ready.wait(5)
            _delete(tmp_path, "file")
            write_file(path, "new\n")
        finally:
            resume.set()
        if removes_successor:
            second.result(timeout=5)
        else:
            with pytest.raises(PermissionError):
                second.result(timeout=5)
    edit, = edits
    if removes_successor:
        assert not path.exists() and edit["patch"].endswith("+++ /dev/null\n@@ -1 +0,0 @@\n-old")
    else:
        assert path.read_text() == "new\n" and edit["patch"].endswith("@@ -1 +1 @@\n-old\n+new")


@pytest.mark.parametrize("setup", ["created", "existing", "moved"])
def test_a_replacement_after_a_reported_removal_starts_from_the_removed_state(tmp_path, monkeypatch, setup):
    path = tmp_path / "file"
    if setup != "created":
        path.write_text("old\n")
    ready, resume = threading.Event(), threading.Event()
    replace = os.replace

    def delayed(staged, target):
        ready.set()
        assert resume.wait(5)
        replace(staged, target)

    with collect_edits() as edits, ThreadPoolExecutor(1) as pool:
        if setup == "created":
            write_file(path, "first\n")
        monkeypatch.setattr(os, "replace", delayed)
        writing = pool.submit(write_file, path, "new\n")
        try:
            assert ready.wait(5)
            if setup == "moved":
                _move(tmp_path, "file", "dest", "old", "moved")
            else:
                _delete(tmp_path, "file")
        finally:
            resume.set()
        writing.result(timeout=5)
        if setup == "moved":
            _delete(tmp_path, "dest")
    edit, = edits
    assert [p.name for p in tmp_path.iterdir()] == ["file"] and path.read_text() == "new\n"
    if setup == "created":
        assert edit["patch"].startswith("--- /dev/null\n") and edit["patch"].endswith("@@ -0,0 +1 @@\n+new")
    else:
        assert edit["path"] == str(path) and edit["patch"].endswith("@@ -1 +1 @@\n-old\n+new")


def test_collected_move_tracks_later_edits_at_the_destination(tmp_path):
    (tmp_path / "old name").write_text("old\n")
    with collect_edits() as edits:
        apply_patch(MOVE, root=tmp_path)
        edit_file(tmp_path / "sub/new name", "new", "final")
    moved, = edits
    assert moved["path"] == str(tmp_path / "sub/new name")
    assert moved["patch"].startswith("diff --git ") and "old name" in moved["patch"]
    assert moved["patch"].endswith("@@ -1 +1 @@\n-old\n+final")


def test_restoring_a_move_source_and_deleting_destination_has_no_net_edit(tmp_path):
    (tmp_path / "old name").write_text("old\n")
    with collect_edits() as edits:
        apply_patch(MOVE, root=tmp_path)
        write_file(tmp_path / "old name", "old\n")
        apply_patch("*** Begin Patch\n*** Delete File: sub/new name\n*** End Patch", root=tmp_path)
    assert not edits


def test_restoring_a_rename_after_baseline_exhaustion_does_not_invent_a_deletion(tmp_path):
    (tmp_path / "old name").write_text("old\n")
    events = []
    with collect_edits(events.append) as edits:
        apply_patch(MOVE, root=tmp_path)
        for i in range(1024):
            write_file(tmp_path / str(i), "scratch")
        for i in reversed(range(1024)):
            apply_patch(f"*** Begin Patch\n*** Delete File: {i}\n*** End Patch", root=tmp_path)
        write_file(tmp_path / "old name", "old\n")
        apply_patch("*** Begin Patch\n*** Delete File: sub/new name\n*** End Patch", root=tmp_path)
    assert events[-1]["edits_truncated"] and not edits


def _move(root, old, new, before, after):
    patch = f"*** Begin Patch\n*** Update File: {old}\n*** Move to: {new}\n-{before}\n+{after}\n*** End Patch"
    apply_patch(patch, root=root)


@pytest.mark.parametrize("raw", [False, True])
def test_reusing_a_removed_move_destination_reports_both_sources_and_the_final_content(tmp_path, raw):
    (tmp_path / "A").write_text("alpha\n")
    (tmp_path / "C").write_text("charlie\n")
    with collect_edits() as edits:
        _move(tmp_path, "A", "B", "alpha", "temporary")
        if raw:
            (tmp_path / "B").unlink()
        else:
            apply_patch("*** Begin Patch\n*** Delete File: B\n*** End Patch", root=tmp_path)
        _move(tmp_path, "C", "B", "charlie", "final")
        (tmp_path / "unrelated").touch()
    assert (tmp_path / "B").read_text() == "final\n"
    patches = {e["path"]: e["patch"] for e in edits}
    assert set(patches) == {str(tmp_path / "A"), str(tmp_path / "B")}
    assert "+++ /dev/null\n" in patches[str(tmp_path / "A")] and patches[str(tmp_path / "A")].endswith("-alpha")
    assert patches[str(tmp_path / "B")].endswith("-charlie\n+final")


def test_swap_by_moving_through_a_temporary_name(tmp_path):
    (tmp_path / "A").write_text("alpha\n")
    (tmp_path / "B").write_text("beta\n")
    with collect_edits() as edits:
        _move(tmp_path, "A", "temp", "alpha", "alpha")
        _move(tmp_path, "B", "A", "beta", "beta")
        _move(tmp_path, "temp", "B", "alpha", "alpha")
    patches = {e["path"]: e["patch"] for e in edits}
    assert len(edits) == 2 and patches[str(tmp_path / "A")].endswith("-alpha\n+beta")
    assert patches[str(tmp_path / "B")].endswith("-beta\n+alpha")


def test_reverted_paths_do_not_displace_permanent_edits(tmp_path):
    with collect_edits() as edits:
        for i in range(128):
            write_file(tmp_path / str(i), "temp")
            apply_patch(f"*** Begin Patch\n*** Delete File: {i}\n*** End Patch", root=tmp_path)
        write_file(tmp_path / "kept", "done")
    kept, = edits
    assert kept["path"] == str(tmp_path / "kept") and "+done" in kept["patch"]


def test_one_large_unicode_edit_leaves_room_for_later_baselines(tmp_path):
    large = tmp_path / "large"
    large.write_text("🍏" * 1_000_000, encoding="utf-8")
    later = tmp_path / "later"
    later.write_text("original\n")
    with collect_edits() as edits:
        write_file(large, "small")
        write_file(later, "temporary\n")
        write_file(later, "final\n")
    assert edits[0]["truncated"] and not edits[0].get("hidden")
    assert edits[1]["patch"].endswith("-original\n+final")


def test_large_unicode_patch_leaves_room_for_later_file_names(tmp_path):
    with collect_edits() as edits:
        write_file(tmp_path / "large", "🍎" * 200_000)
        write_file(tmp_path / "next", "done")
    assert edits[0]["truncated"] and "hidden" not in edits[0] and "@@" not in edits[0]["patch"]
    assert edits[1]["path"] == str(tmp_path / "next")
    assert len(json.dumps(edits)) < 2_000_000


def test_patch_move_keeps_format_permissions_and_reports_both_paths(tmp_path):
    source = tmp_path / "old name"
    source.write_bytes(codecs.BOM_UTF8 + b"keep\r\nold\r\nlast")
    source.chmod(0o751)
    change = apply_patch(MOVE, root=tmp_path)
    dest = tmp_path / "sub/new name"
    assert not source.exists() and dest.read_bytes() == codecs.BOM_UTF8 + b"keep\r\nnew\r\nlast"
    assert stat.S_IMODE(dest.stat().st_mode) == 0o751
    assert change.files == ("old name", "sub/new name")
    assert change.diff.startswith("--- old name\n+++ sub/new name\n") and "-old\n+new" in change.diff
    assert list(dest.parent.iterdir()) == [dest]


def test_patch_move_with_unchanged_text_is_still_a_move(tmp_path):
    source = tmp_path / "old name"
    source.write_text("old")
    change = apply_patch(MOVE.replace("-old\n+new", "@@\n-old\n+old"), root=tmp_path)
    assert not source.exists() and (tmp_path / "sub/new name").read_text() == "old"
    assert change.files == ("old name", "sub/new name")
    assert "old name" in change.diff and "sub/new name" in change.diff


@pytest.mark.parametrize("bad", [MOVE.replace("sub/new name", dest) for dest in ("", "./old name", "taken", "link")]
                         + [MOVE.replace("-old\n+new\n", ""), MOVE.replace("Update", "Delete"),
                            MOVE.replace("*** End Patch", "*** Add File: sub/./new name\n+extra\n*** End Patch"),
                            MOVE.replace("*** End Patch", "*** Delete File: missing\n*** End Patch")])
def test_move_preflight_protects_all_paths(tmp_path, bad):
    (tmp_path / "old name").write_text("old")
    (tmp_path / "taken").write_text("keep")
    (tmp_path / "link").symlink_to("missing")
    bad = bad.replace("*** Begin Patch", "*** Begin Patch\n*** Add File: first\n+first")
    with pytest.raises((OSError, ValueError)):
        apply_patch(bad, root=tmp_path)
    assert (tmp_path / "old name").read_text() == "old" and (tmp_path / "taken").read_text() == "keep"
    assert (tmp_path / "link").is_symlink() and not (tmp_path / "missing").exists()
    assert not (tmp_path / "first").exists() and not (tmp_path / "sub").exists()


def test_move_never_clobbers_a_late_destination_or_loses_source(tmp_path, monkeypatch):
    (tmp_path / "old name").write_text("old")
    dest = tmp_path / "sub/new name"
    link = os.link

    def race(staged, target):
        dest.write_text("concurrent")
        link(staged, target)

    monkeypatch.setattr(os, "link", race)
    with collect_edits() as edits, pytest.raises(FileExistsError):
        apply_patch(MOVE, root=tmp_path)
    assert not edits and (tmp_path / "old name").read_text() == "old" and dest.read_text() == "concurrent"
    assert list(dest.parent.iterdir()) == [dest]


def test_patch_preserves_unicode_separators_in_untouched_text(tmp_path):
    path = tmp_path / "data"
    prefix = "header\u2028value\fend\r\n"
    path.write_bytes((prefix + "before\r\n").encode())
    apply_patch("*** Begin Patch\n*** Update File: data\n@@\n-before\n+after\n*** End Patch", root=tmp_path)
    assert path.read_bytes() == (prefix + "after\r\n").encode()


@pytest.mark.parametrize("suffix", ["/", "/."])
@pytest.mark.parametrize("operation", ["read", "write", "edit", "delete", "move"])
def test_directory_syntax_never_refers_to_a_regular_file(tmp_path, suffix, operation):
    target = tmp_path / "file"
    target.write_text("old")
    name = "file" + suffix
    with pytest.raises(ValueError):
        if operation == "read":
            read_file(str(target) + suffix)
        elif operation == "write":
            write_file(name, "new", root=tmp_path)
        elif operation == "edit":
            edit_file(name, "old", "new", root=tmp_path)
        elif operation == "delete":
            apply_patch(f"*** Begin Patch\n*** Delete File: {name}\n*** End Patch", root=tmp_path)
        else:
            apply_patch(f"*** Begin Patch\n*** Update File: file\n*** Move to: new{suffix}\n-old\n+new\n*** End Patch",
                        root=tmp_path)
    assert target.read_text() == "old" and not (tmp_path / "new").exists()


@pytest.mark.parametrize("operation", ["add", "write"])
def test_create_never_overwrites_a_late_arrival(tmp_path, monkeypatch, operation):
    dest = tmp_path / "new"

    def race(publish):
        def create_first(staged, target):
            assert target == dest
            dest.write_text("concurrent")
            publish(staged, target)
        return create_first

    monkeypatch.setattr(os, "replace", race(os.replace))
    monkeypatch.setattr(os, "link", race(os.link))
    with pytest.raises(FileExistsError):
        if operation == "add":
            apply_patch("*** Begin Patch\n*** Add File: new\n+added\n*** End Patch", root=tmp_path)
        else:
            write_file(dest, "created")
    assert dest.read_text() == "concurrent" and list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("replacement", ["concurrent", "old"])
def test_move_keeps_source_replaced_after_publishing_destination(tmp_path, monkeypatch, replacement):
    source = tmp_path / "old name"
    source.write_text("old")
    other = tmp_path / "other"
    other.write_text(replacement)
    link = os.link

    def race(staged, target):
        link(staged, target)
        other.replace(source)

    monkeypatch.setattr(os, "link", race)
    with collect_edits() as edits, pytest.raises(ValueError, match="changed"):
        apply_patch(MOVE, root=tmp_path)
    added, = edits
    assert added["path"] == str(tmp_path / "sub/new name") and added["patch"].startswith("--- /dev/null\n")
    assert source.read_text() == replacement and (tmp_path / "sub/new name").read_text() == "new"


@pytest.mark.parametrize("section", ["*** Delete File: next", "*** Update File: next\n-old\n+edited"])
def test_recheck_later_paths_during_publication(tmp_path, monkeypatch, section):
    first = tmp_path / "first"
    later = tmp_path / "next"
    first.write_text("old")
    later.write_text("old")
    replace = os.replace

    def race(staged, target):
        replace(staged, target)
        if target == first:
            later.write_text("concurrent")

    monkeypatch.setattr(os, "replace", race)
    with pytest.raises(ValueError, match="changed"):
        apply_patch(f"*** Begin Patch\n*** Update File: first\n-old\n+new\n{section}\n*** End Patch", root=tmp_path)
    assert first.read_text() == "new" and later.read_text() == "concurrent"
    assert set(tmp_path.iterdir()) == {first, later}


def test_patch_preserves_bare_carriage_return_in_untouched_line(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"before\nlast\r")
    apply_patch("*** Begin Patch\n*** Update File: data\n-before\n+after\n*** End Patch", root=tmp_path)
    assert path.read_bytes() == b"after\nlast\r"


def test_patch_bare_carriage_return_is_content_not_a_line_ending(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"first\nlast\r")
    with pytest.raises(ValueError, match="not found"):
        apply_patch("*** Begin Patch\n*** Update File: data\n-last\n+changed\n*** End Patch", root=tmp_path)
    assert path.read_bytes() == b"first\nlast\r"


@pytest.mark.parametrize("interference", ["removed", "replaced", "modified"])
def test_move_keeps_source_if_destination_is_lost(tmp_path, monkeypatch, interference):
    source = tmp_path / "old name"
    source.write_text("old")
    other = tmp_path / "other"
    other.write_text("concurrent")
    link = os.link

    def race(staged, target):
        link(staged, target)
        if interference == "removed":
            target.unlink()
        elif interference == "modified":
            target.write_text("concurrent")
        else:
            other.replace(target)

    monkeypatch.setattr(os, "link", race)
    removed = interference == "removed"
    with collect_edits() as edits, pytest.raises(FileNotFoundError if removed else ValueError):
        apply_patch(MOVE, root=tmp_path)
    assert source.read_text() == "old" and not edits
    dest = tmp_path / "sub/new name"
    assert not dest.exists() if removed else dest.read_text() == "concurrent"
