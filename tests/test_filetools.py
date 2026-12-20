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


def test_patch_preserves_unicode_separators_in_untouched_text(tmp_path):
    path = tmp_path / "data"
    prefix = "header\u2028value\fend\r\n"
    path.write_bytes((prefix + "before\r\n").encode())
    apply_patch("*** Begin Patch\n*** Update File: data\n@@\n-before\n+after\n*** End Patch", root=tmp_path)
    assert path.read_bytes() == (prefix + "after\r\n").encode()
