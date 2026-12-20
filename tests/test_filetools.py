"""Offline tests for the file helpers used in the host and the workspace interpreter."""
import codecs
import os
import stat

import pytest

from freehand.runtime.filetools import apply_patch, edit_file, read_file, write_file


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
    with pytest.raises(OSError, match="read only"):
        write_file(path, "new")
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
    with pytest.raises(FileExistsError):
        apply_patch(MOVE, root=tmp_path)
    assert (tmp_path / "old name").read_text() == "old" and dest.read_text() == "concurrent"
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
    with pytest.raises(ValueError, match="changed"):
        apply_patch(MOVE, root=tmp_path)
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


def test_move_keeps_source_if_published_destination_is_replaced(tmp_path, monkeypatch):
    source = tmp_path / "old name"
    source.write_text("old")
    other = tmp_path / "other"
    other.write_text("concurrent")
    link = os.link

    def race(staged, target):
        link(staged, target)
        other.replace(target)

    monkeypatch.setattr(os, "link", race)
    with pytest.raises(ValueError, match="changed"):
        apply_patch(MOVE, root=tmp_path)
    assert source.read_text() == "old" and (tmp_path / "sub/new name").read_text() == "concurrent"
