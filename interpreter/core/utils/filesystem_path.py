"""Filesystem path helpers that preserve the OS's symlink resolution order."""

import os


def filesystem_absolute_path(path):
    """Make ``path`` absolute without lexically collapsing symlinks and ``..``.

    ``os.path.abspath()`` calls ``normpath()`` before the filesystem sees the
    path: ``link/../history`` becomes ``history`` even when ``link`` points to
    ``real/child`` and the OS would resolve the original spelling to
    ``real/history``. Prefixing the current working directory keeps the path
    stable across later chdir calls while leaving every component intact for
    the OS to resolve. The final component is kept unresolved so callers can
    still reject a leaf symlink with ``os.path.islink``.
    """
    path = os.fspath(path)
    if os.path.isabs(path):
        return path
    drive, tail = os.path.splitdrive(path)
    if drive:
        # A drive-relative path such as ``D:history`` is resolved against the
        # current directory of drive D, not against the process working
        # directory. Capture that base now so a later cwd change cannot move
        # the conversation; keep ``tail`` unresolved for the OS to interpret.
        drive_cwd = os.path.abspath(drive + os.curdir)
        return os.path.join(drive_cwd, tail)
    return os.path.join(os.getcwd(), path)


def canonical_filesystem_path(path):
    """Resolve parent symlinks and ``..`` while keeping the final name intact."""
    absolute = filesystem_absolute_path(path)
    parent, leaf = os.path.split(absolute)
    if not leaf:
        return os.path.realpath(absolute)
    return os.path.join(os.path.realpath(parent or os.curdir), leaf)


def same_filesystem_path(first, second):
    """Return whether two paths resolve to the same parent and final name.

    Unlike ``os.path.samefile`` this keeps hardlinks in different directories
    distinct, so a relative selector that now points at another hardlink is not
    mistaken for the file captured before a cwd change.
    """
    return os.path.normcase(canonical_filesystem_path(first)) == os.path.normcase(
        canonical_filesystem_path(second)
    )


def tempfile_directory(path):
    """Return an existing-directory spelling safe for ``tempfile.mkstemp``.

    ``tempfile`` calls ``os.path.abspath()`` internally, which collapses
    ``link/../history`` to the wrong lexical directory. Resolve the directory
    only when its spelling contains ``..`` so ordinary paths keep their exact
    prefix (tests and users see the configured spelling) while filesystem
    resolution is preserved where it matters.
    """
    raw = os.fspath(path)
    normalized_separators = raw.replace("\\", "/")
    if ".." in normalized_separators.split("/"):
        return os.path.realpath(raw)
    return raw
