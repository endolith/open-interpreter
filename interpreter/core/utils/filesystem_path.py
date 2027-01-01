"""Filesystem path helpers that preserve the OS's symlink resolution order."""

import os
import stat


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
        if (
            os.name == "nt"
            and path[:1] in ("\\", "/")
            and not path.startswith(("\\\\", "//"))
        ):
            drive, tail = os.path.splitdrive(path)
            if not drive and tail.startswith(("\\", "/")):
                # Windows root-relative paths (``\history``) have no drive
                # component: joining one later to another drive moves it.
                # Capture the current drive while leaving the tail unresolved.
                current_drive, _ = os.path.splitdrive(os.path.abspath(os.curdir))
                return os.path.join(current_drive, tail)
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


def require_traversable_directory(path):
    """Require an existing, searchable directory before resolving path normalization.

    ``os.path.realpath`` and ``tempfile.mkstemp`` normalize away missing
    components such as ``missing/..``. Resolve the original parent through the
    filesystem first so a destination cannot be written after traversal failed.
    """
    info = os.stat(path)
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(path)
    if os.name != "nt" and not os.access(path, os.X_OK):
        raise PermissionError(path)
    return info


def same_filesystem_path(first, second):
    """Return whether two paths resolve to the same parent and final name.

    Unlike ``os.path.samefile`` this keeps hardlinks in different directories
    distinct, so a relative selector that now points at another hardlink is not
    mistaken for the file captured before a cwd change.
    """
    return os.path.normcase(canonical_filesystem_path(first)) == os.path.normcase(
        canonical_filesystem_path(second)
    )


def replacement_file_mode(existing_stat, replacement_stat):
    """Preserve an existing transcript's permissions without widening ownership.

    A replacement temp file can belong to a different user or group (for
    example across filesystems or directory setgid settings). In that case,
    apply only the owner bits so the new inode cannot inherit group/other
    access the old file had.
    """
    mode = existing_stat.st_mode & 0o7777
    if (
        getattr(existing_stat, "st_uid", None)
        != getattr(replacement_stat, "st_uid", None)
        or getattr(existing_stat, "st_gid", None)
        != getattr(replacement_stat, "st_gid", None)
    ):
        mode &= 0o700
    return mode


def tempfile_directory(path):
    """Return an existing-directory spelling safe for ``tempfile.mkstemp``.

    ``tempfile`` calls ``os.path.abspath()`` internally, which collapses
    ``link/../history`` to the wrong lexical directory. Resolve the directory
    only when its spelling contains ``..`` so ordinary paths keep their exact
    prefix (tests and users see the configured spelling) while filesystem
    resolution is preserved where it matters.
    """
    raw = os.fspath(path)
    normalized = raw
    if os.altsep:
        normalized = normalized.replace(os.altsep, os.sep)
    if ".." in normalized.split(os.sep):
        return os.path.realpath(raw)
    return raw
