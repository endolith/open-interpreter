import os
from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter.core.utils.filesystem_path import (
    canonical_filesystem_path,
    filesystem_absolute_path,
    require_traversable_directory,
    tempfile_directory,
)


def test_filesystem_absolute_path_resolves_drive_relative_path_at_capture():
    """A Windows drive-relative path is anchored to that drive's current directory."""
    resolved = []

    def abspath(path):
        resolved.append(path)
        return r"D:\work"

    def join(base, tail):
        return base + "\\" + tail

    fake_path = SimpleNamespace(
        isabs=lambda path: False,
        splitdrive=lambda path: ("D:", path[2:]),
        abspath=abspath,
        join=join,
    )
    with mock.patch(
        "interpreter.core.utils.filesystem_path.os.path", fake_path
    ):
        result = filesystem_absolute_path("D:history")

    assert resolved == ["D:."]
    assert result == r"D:\work\history"


def test_filesystem_absolute_path_keeps_fully_qualified_path_unchanged():
    """An absolute Windows path is returned without resolving a drive directory."""
    fake_path = SimpleNamespace(
        isabs=lambda path: True,
        splitdrive=mock.Mock(side_effect=AssertionError("not needed")),
        abspath=mock.Mock(side_effect=AssertionError("not needed")),
        join=mock.Mock(side_effect=AssertionError("not needed")),
    )
    with mock.patch(
        "interpreter.core.utils.filesystem_path.os.path", fake_path
    ), mock.patch(
        "interpreter.core.utils.filesystem_path.os.name", "nt"
    ):
        result = filesystem_absolute_path(r"C:\work\history")

    assert result == r"C:\work\history"


def test_filesystem_absolute_path_keeps_windows_unc_path_unchanged():
    """A UNC path is already absolute and must not be anchored to the current drive."""
    fake_path = SimpleNamespace(
        isabs=lambda path: True,
        splitdrive=mock.Mock(side_effect=AssertionError("UNC needs no split")),
        abspath=mock.Mock(side_effect=AssertionError("UNC needs no abspath")),
        join=mock.Mock(side_effect=AssertionError("UNC needs no join")),
    )
    with mock.patch(
        "interpreter.core.utils.filesystem_path.os.path", fake_path
    ), mock.patch(
        "interpreter.core.utils.filesystem_path.os.name", "nt"
    ):
        result = filesystem_absolute_path(r"\\server\share\history.json")

    assert result == r"\\server\share\history.json"


def test_canonical_filesystem_path_resolves_directory_without_leaf(tmp_path):
    """A directory path resolves its symlinked spelling when no final name follows."""
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable on this platform")

    result = canonical_filesystem_path(str(link) + os.sep)

    assert result == os.path.realpath(str(link) + os.sep)
    assert result == str(target.resolve())


def test_filesystem_absolute_path_anchors_windows_root_relative_to_current_drive():
    """A root-relative Windows path keeps the current drive instead of switching drives."""
    fake_path = SimpleNamespace(
        isabs=lambda path: path.startswith(("\\", "/", "C:", "D:")),
        splitdrive=lambda path: (
            ("C:", path[2:]) if path.startswith("C:") else
            ("D:", path[2:]) if path.startswith("D:") else
            ("", path)
        ),
        abspath=lambda path: r"C:\work" if path == os.curdir else path,
        join=lambda base, tail: base.rstrip("\\") + "\\" + tail.lstrip("\\"),
    )
    with mock.patch(
        "interpreter.core.utils.filesystem_path.os.path", fake_path
    ), mock.patch(
        "interpreter.core.utils.filesystem_path.os.name", "nt"
    ):
        result = filesystem_absolute_path(r"\history")

    assert result == r"C:\history"


def test_require_traversable_directory_rejects_files_and_unsearchable_dirs(tmp_path):
    """Path checks reject non-directories and directories without search permission."""
    directory = tmp_path / "dir"
    directory.mkdir()
    assert require_traversable_directory(directory).st_mode

    file_path = tmp_path / "file"
    file_path.write_text("content")
    with pytest.raises(NotADirectoryError):
        require_traversable_directory(file_path)

    with mock.patch(
        "interpreter.core.utils.filesystem_path.os.name", "posix"
    ), mock.patch(
        "interpreter.core.utils.filesystem_path.os.access", return_value=False
    ):
        with pytest.raises(PermissionError):
            require_traversable_directory(directory)


def test_tempfile_directory_resolves_only_paths_containing_parent_reference(tmp_path):
    """Paths with a parent segment are resolved while ordinary spellings stay unchanged."""
    ordinary = str(tmp_path / "plain")
    assert tempfile_directory(ordinary) == ordinary
    with_dotdot = str(tmp_path / "sub" / ".." / "data")
    assert tempfile_directory(with_dotdot) == os.path.realpath(with_dotdot)
    backslash_spelling = r"folder\..\data"
    if "\\" in (os.sep, os.altsep or ""):
        assert tempfile_directory(backslash_spelling) == os.path.realpath(
            backslash_spelling
        )
    else:
        assert tempfile_directory(backslash_spelling) == backslash_spelling


def test_tempfile_directory_normalizes_alternate_separators(monkeypatch):
    """Alternate separators are canonicalized before looking for parent traversal."""
    import interpreter.core.utils.filesystem_path as filesystem_path

    monkeypatch.setattr(filesystem_path.os, "altsep", "/")
    monkeypatch.setattr(filesystem_path.os, "sep", "\\")
    resolved = []
    monkeypatch.setattr(
        filesystem_path.os.path,
        "realpath",
        lambda path: resolved.append(path) or "resolved-parent",
    )
    assert filesystem_path.tempfile_directory("plain/child") == "plain/child"
    assert filesystem_path.tempfile_directory("plain/..") == "resolved-parent"
    assert resolved == ["plain/.."]
