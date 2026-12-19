import os
from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter.core.utils.filesystem_path import (
    canonical_filesystem_path,
    filesystem_absolute_path,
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
    ):
        result = filesystem_absolute_path(r"C:\work\history")

    assert result == r"C:\work\history"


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
