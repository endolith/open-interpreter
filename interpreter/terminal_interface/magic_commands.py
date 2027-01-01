import contextlib
import contextvars
import copy
import errno
import json
import os
import secrets
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime

from ..core.utils.filesystem_path import (
    filesystem_absolute_path,
    replacement_file_mode,
    require_traversable_directory,
    tempfile_directory,
)
from ..core.utils.system_debug_info import system_info
from .utils.count_tokens import count_messages_tokens
from .utils.export_to_markdown import export_to_markdown

# Per-invocation rename outcome for KeyboardInterrupt handling without a shared
# interpreter-wide flag that a concurrent rename could overwrite.
_conversation_rename_state = contextvars.ContextVar(
    "conversation_rename_state", default=None
)


def _export_acl_names(path):
    """Return extended ACL attribute names present on a filesystem entry."""
    listxattr = getattr(os, "listxattr", None)
    if listxattr is None:
        return []
    try:
        try:
            names = listxattr(path, follow_symlinks=False)
        except TypeError:
            names = listxattr(path)
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.ENODATA, errno.ENOTSUP):
            return []
        raise
    return [name for name in names if "acl" in name.lower()]


def _require_safe_publication_directory(directory):
    """Refuse publication in a POSIX directory other users can modify.

    A non-sticky group/world-writable directory lets another local user swap
    our staged file for a symlink between serialization and publication. That
    turns path-based permission calls into arbitrary chmod/chown and lets
    recovery publish the symlink instead of the transcript. The refusal is
    intentionally based only on the directory mode: membership and ACLs can
    change after a save starts, so having no other writer in the caller's
    current group is not proof that no other account can write.
    """
    if os.name == "nt":
        return
    info = os.stat(directory)
    if not stat.S_ISDIR(info.st_mode):
        raise OSError(
            errno.ENOTDIR,
            "Publication directory is not a directory",
            directory,
        )
    if (
        info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        and not info.st_mode & stat.S_ISVTX
    ):
        raise OSError(
            errno.EPERM,
            "Refusing to publish in a directory writable by other users; "
            "choose a private directory or enable sticky-bit protection",
            directory,
        )


def _verify_staged_file(temp_path, staged_identity, temp_fd=None):
    """Require the staged pathname and open descriptor to match the saved inode."""
    expected = tuple(staged_identity)
    try:
        path_stat = os.lstat(temp_path)
    except OSError as exc:
        raise OSError(
            exc.errno or errno.ENOENT,
            "Staged file disappeared before publication",
            temp_path,
        ) from exc
    if (
        not stat.S_ISREG(path_stat.st_mode)
        or (path_stat.st_dev, path_stat.st_ino) != expected
    ):
        raise OSError(
            errno.ELOOP,
            "Staged file was replaced before publication",
            temp_path,
        )
    if temp_fd is not None:
        fd_stat = os.fstat(temp_fd)
        if (
            not stat.S_ISREG(fd_stat.st_mode)
            or (fd_stat.st_dev, fd_stat.st_ino) != expected
        ):
            raise OSError(
                errno.ESTALE,
                "Staged file descriptor changed before publication",
                temp_path,
            )


def _apply_staged_mode(temp_path, mode, temp_fd=None):
    """Apply mode bits to the open staged inode rather than a replaceable path."""
    if temp_fd is not None and os.name != "nt" and hasattr(os, "fchmod"):
        os.fchmod(temp_fd, mode)
    else:
        os.chmod(temp_path, mode)


def _remove_export_acl(path):
    """Remove inherited ACL attributes from a newly staged export inode."""
    removexattr = getattr(os, "removexattr", None)
    if removexattr is None:
        return
    for name in _export_acl_names(path):
        try:
            try:
                removexattr(path, name, follow_symlinks=False)
            except TypeError:
                removexattr(path, name)
        except OSError as exc:
            if exc.errno in (errno.ENODATA, errno.EINVAL):
                continue
            raise


def _preserve_staged_ownership(
    existing_stat, temp_path, existing_path=None, temp_fd=None
):
    """Keep an existing destination owner on its replacement inode.

    A replacement of another owner's file creates an inode owned by the
    writer. Masking mode bits narrows access but still transfers ownership,
    so try to keep both POSIX ids and refuse publication when that fails.
    When the staged descriptor is retained, change ownership through it so a
    replaced pathname cannot redirect chown to an unrelated file.
    """
    temp_stat = os.fstat(temp_fd) if temp_fd is not None else os.stat(temp_path)
    if os.name == "nt":
        if existing_path is None:
            raise OSError(
                errno.EPERM,
                "Export target ownership cannot be checked without its path",
                temp_path,
            )
        _preserve_windows_staged_owner(existing_path, temp_path)
        return os.fstat(temp_fd) if temp_fd is not None else os.stat(temp_path)
    existing_uid = getattr(existing_stat, "st_uid", None)
    existing_gid = getattr(existing_stat, "st_gid", None)
    if existing_uid is None or existing_gid is None:
        return temp_stat
    if (
        getattr(temp_stat, "st_uid", None) == existing_uid
        and getattr(temp_stat, "st_gid", None) == existing_gid
    ):
        return temp_stat
    fchown = getattr(os, "fchown", None) if temp_fd is not None else None
    chown = getattr(os, "chown", None)
    if fchown is None and chown is None:
        raise OSError(
            errno.EPERM,
            "Export target belongs to different file ownership; cannot "
            "preserve its ownership on the staged replacement",
            temp_path,
        )
    try:
        if fchown is not None:
            fchown(temp_fd, existing_uid, existing_gid)
        else:
            chown(temp_path, existing_uid, existing_gid)
    except OSError as exc:
        raise OSError(
            exc.errno or errno.EPERM,
            "Export target belongs to different file ownership; cannot "
            "preserve its ownership on the staged replacement",
            temp_path,
        ) from exc
    preserved_stat = (
        os.fstat(temp_fd) if temp_fd is not None else os.stat(temp_path)
    )
    if (
        getattr(preserved_stat, "st_uid", None) != existing_uid
        or getattr(preserved_stat, "st_gid", None) != existing_gid
    ):
        raise OSError(
            errno.EPERM,
            "Export target belongs to different file ownership; replacement "
            "did not preserve its ownership",
            temp_path,
        )
    return preserved_stat


def _copy_export_acl(existing_path, temp_path):
    """Preserve named ACL grants when an export replaces an existing file.

    ``os.replace`` publishes a fresh inode, so copying only mode bits drops
    POSIX ACL entries. An ACL names users and groups against the inode's
    owners, so refuse to transfer it when the staged inode has different
    ownership. Copy ACL attributes before publication; if an existing ACL
    cannot be transferred, fail before replacing the target.
    """
    names = _export_acl_names(existing_path)
    getxattr = getattr(os, "getxattr", None)
    setxattr = getattr(os, "setxattr", None)
    if not names or getxattr is None or setxattr is None:
        return
    existing_stat = os.stat(existing_path)
    temp_stat = os.stat(temp_path)
    if (
        getattr(existing_stat, "st_uid", None)
        != getattr(temp_stat, "st_uid", None)
        or getattr(existing_stat, "st_gid", None)
        != getattr(temp_stat, "st_gid", None)
    ):
        raise OSError(
            "Export target ACL belongs to different file ownership; cannot "
            "transfer it to the staged file"
        )
    for name in names:
        try:
            try:
                value = getxattr(existing_path, name, follow_symlinks=False)
            except TypeError:
                value = getxattr(existing_path, name)
            try:
                setxattr(temp_path, name, value, follow_symlinks=False)
            except TypeError:
                setxattr(temp_path, name, value)
        except OSError as exc:
            if exc.errno == errno.ENODATA:
                continue
            raise


_SELINUX_XATTR_NAME = "security.selinux"


def _selinux_export_label(path):
    """Return the SELinux label bytes on *path*, or None when none applies."""
    if os.name != "posix" or not sys.platform.startswith("linux"):
        return None
    getxattr = getattr(os, "getxattr", None)
    if getxattr is None:
        return None
    try:
        try:
            value = getxattr(path, _SELINUX_XATTR_NAME, follow_symlinks=False)
        except TypeError:
            value = getxattr(path, _SELINUX_XATTR_NAME)
    except OSError as exc:
        if exc.errno in (
            errno.ENODATA,
            errno.ENOTSUP,
            getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
            errno.EINVAL,
        ):
            return None
        raise
    return value or None


def _apply_selinux_export_label(label, temp_path):
    """Apply and verify a captured SELinux label on a staged inode."""
    if label is None:
        return
    setxattr = getattr(os, "setxattr", None)
    if setxattr is None:
        raise OSError(
            errno.ENOTSUP,
            "Export target has an SELinux label that cannot be preserved",
            temp_path,
        )
    try:
        try:
            setxattr(
                temp_path,
                _SELINUX_XATTR_NAME,
                label,
                follow_symlinks=False,
            )
        except TypeError:
            setxattr(temp_path, _SELINUX_XATTR_NAME, label)
    except OSError as exc:
        raise OSError(
            exc.errno or errno.EPERM,
            "Export target SELinux label could not be preserved",
            temp_path,
        ) from exc
    if _selinux_export_label(temp_path) != label:
        raise OSError(
            errno.EPERM,
            "Export target SELinux label was not preserved on the staged replacement",
            temp_path,
        )


def _copy_selinux_export_label(existing_path, temp_path):
    """Preserve an existing export target's SELinux label on the staged inode.

    A staged file starts with the directory default context. Replacing the
    destination would publish a different security context if the target's
    label is not copied, so an unapplied or unverified label refuses publication.
    """
    _apply_selinux_export_label(_selinux_export_label(existing_path), temp_path)


def _macos_acl_api():
    """Load the native macOS ACL entry points used by export staging."""
    if sys.platform != "darwin":
        return None
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    acl_get_file = libc.acl_get_file
    acl_get_file.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    acl_get_file.restype = ctypes.c_void_p
    acl_set_file = libc.acl_set_file
    acl_set_file.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_void_p]
    acl_set_file.restype = ctypes.c_int
    acl_init = getattr(libc, "acl_init", None)
    if acl_init is not None:
        acl_init.argtypes = [ctypes.c_int]
        acl_init.restype = ctypes.c_void_p
    acl_free = libc.acl_free
    acl_free.argtypes = [ctypes.c_void_p]
    acl_free.restype = ctypes.c_int
    acl_get_entry = getattr(libc, "acl_get_entry", None)
    if acl_get_entry is not None:
        acl_get_entry.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        acl_get_entry.restype = ctypes.c_int
    return ctypes, libc, acl_get_file, acl_set_file, acl_free, 0x00000100


def _macos_acl_has_entries(ctypes, libc, acl, temp_path):
    """Return whether a non-null macOS ACL handle carries any entries."""
    acl_get_entry = getattr(libc, "acl_get_entry", None)
    if acl_get_entry is None:
        # Without an entry iterator, a non-null ACL must still be treated as a
        # possible grant rather than silently accepting an unknown handle.
        return True
    entry = ctypes.c_void_p()
    ctypes.set_errno(0)
    result = acl_get_entry(acl, 0, ctypes.byref(entry))  # ACL_FIRST_ENTRY
    if result == 0:
        # Darwin returns 0 and fills entry when the first entry exists.
        return True
    if not isinstance(result, int):
        # A mocked/legacy iterator result is not evidence that grants vanished.
        return True
    if result == -1:
        error = ctypes.get_errno()
        if error == errno.EINVAL:
            # Darwin reports an empty ACL as -1/EINVAL, including a non-null
            # handle returned after clearing a file's extended ACL.
            return False
        raise OSError(
            error or errno.EIO,
            "Cannot inspect inherited macOS export ACL",
            temp_path,
        )
    raise OSError(
        errno.EIO,
        "Unexpected macOS ACL entry iterator result",
        temp_path,
    )


def _macos_acl_read_fd(ctypes, libc, temp_fd, temp_path):
    """Read the staged inode's ACL through its open descriptor."""
    acl_get_fd = getattr(libc, "acl_get_fd", None)
    if acl_get_fd is None:
        raise OSError(
            errno.EPERM,
            "macOS descriptor ACL reading is unavailable for staged export",
            temp_path,
        )
    acl_get_fd.argtypes = [ctypes.c_int]
    acl_get_fd.restype = ctypes.c_void_p
    ctypes.set_errno(0)
    return acl_get_fd(temp_fd)


def _macos_acl_write_fd(ctypes, libc, temp_fd, acl, temp_path):
    """Write the staged inode's ACL through its open descriptor."""
    acl_set_fd = getattr(libc, "acl_set_fd", None)
    if acl_set_fd is None:
        raise OSError(
            errno.EPERM,
            "macOS descriptor ACL writing is unavailable for staged export",
            temp_path,
        )
    acl_set_fd.argtypes = [ctypes.c_int, ctypes.c_void_p]
    acl_set_fd.restype = ctypes.c_int
    ctypes.set_errno(0)
    if acl_set_fd(temp_fd, acl) != 0:
        raise OSError(
            ctypes.get_errno() or errno.EIO,
            "Cannot transfer macOS export ACL",
            temp_path,
        )


def _macos_acl_delete_fd(ctypes, libc, temp_fd, acl_type):
    """Return the descriptor-based ACL delete primitive when available."""
    delete_acl = getattr(libc, "acl_delete_fd_np", None)
    if delete_acl is not None:
        delete_acl.argtypes = [ctypes.c_int, ctypes.c_uint]
        delete_acl.restype = ctypes.c_int
        return lambda: delete_acl(temp_fd, acl_type)
    delete_acl = getattr(libc, "acl_delete_fd", None)
    if delete_acl is not None:
        delete_acl.argtypes = [ctypes.c_int]
        delete_acl.restype = ctypes.c_int
        return lambda: delete_acl(temp_fd)
    return None


def _clear_macos_staged_acl_loaded(
    ctypes,
    libc,
    acl_get_file,
    acl_free,
    acl_type,
    temp_path,
    temp_fd=None,
):
    """Remove and verify an inherited macOS extended ACL on a staged inode."""
    encoded_path = os.fsencode(temp_path)

    def read_staged_acl():
        ctypes.set_errno(0)
        if temp_fd is not None:
            acl = _macos_acl_read_fd(ctypes, libc, temp_fd, temp_path)
        else:
            acl = acl_get_file(encoded_path, acl_type)
        error = ctypes.get_errno()
        return acl, error

    if temp_fd is not None:
        delete_acl_call = _macos_acl_delete_fd(
            ctypes, libc, temp_fd, acl_type
        )
    else:
        delete_acl = getattr(
            libc,
            "acl_delete_file_np",
            getattr(libc, "acl_delete_file", None),
        )
        delete_acl_call = None
        if delete_acl is not None:
            delete_acl.argtypes = [ctypes.c_char_p, ctypes.c_uint]
            delete_acl.restype = ctypes.c_int

            def delete_acl_call():
                return delete_acl(encoded_path, acl_type)

    if delete_acl_call is not None:
        ctypes.set_errno(0)
        if delete_acl_call() != 0:
            remove_error = ctypes.get_errno()
            if remove_error not in (
                0,
                errno.ENOENT,
                errno.ENODATA,
                errno.ENOTSUP,
                errno.EINVAL,
            ):
                # Ignored codes mean there is no removable native ACL. Any real
                # failure aborts before publication, so the staged inode cannot
                # expose an inherited grant.
                raise OSError(
                    remove_error,
                    "Cannot clear inherited macOS export ACL",
                    temp_path,
                )
    # Ignored delete errors (or a missing delete primitive) are not proof that
    # staging is ACL-free: confirm by reading it back.
    staged_acl, staged_error = read_staged_acl()
    if staged_acl:
        try:
            has_entries = _macos_acl_has_entries(
                ctypes, libc, staged_acl, temp_path
            )
        finally:
            acl_free(staged_acl)
        if has_entries:
            # Some filesystems reject ACL deletion even though setting an empty
            # extended ACL clears inherited grants. Use that supported native
            # path before concluding the inherited ACL cannot be removed.
            acl_init = getattr(libc, "acl_init", None)
            acl_set_file = getattr(libc, "acl_set_file", None)
            if acl_init is None or (
                temp_fd is None and acl_set_file is None
            ):
                raise OSError(
                    errno.EPERM,
                    "Inherited macOS export ACL remains on staged file",
                    temp_path,
                )
            ctypes.set_errno(0)
            empty_acl = acl_init(0)
            if not empty_acl:
                clear_error = ctypes.get_errno()
                raise OSError(
                    clear_error or errno.EPERM,
                    "Cannot clear inherited macOS export ACL",
                    temp_path,
                )
            try:
                if temp_fd is not None:
                    _macos_acl_write_fd(
                        ctypes, libc, temp_fd, empty_acl, temp_path
                    )
                else:
                    ctypes.set_errno(0)
                    if acl_set_file(encoded_path, acl_type, empty_acl) != 0:
                        clear_error = ctypes.get_errno()
                        raise OSError(
                            clear_error or errno.EPERM,
                            "Cannot clear inherited macOS export ACL",
                            temp_path,
                        )
            finally:
                acl_free(empty_acl)
        staged_acl, staged_error = read_staged_acl()
        if staged_acl:
            try:
                has_entries = _macos_acl_has_entries(
                    ctypes, libc, staged_acl, temp_path
                )
            finally:
                acl_free(staged_acl)
            if has_entries:
                raise OSError(
                    errno.EPERM,
                    "Inherited macOS export ACL remains on staged file",
                    temp_path,
                )
    if staged_error not in (
        0,
        errno.ENOENT,
        errno.ENODATA,
        errno.ENOTSUP,
        errno.EINVAL,
    ):
        raise OSError(
            staged_error,
            "Cannot verify inherited macOS export ACL removal",
            temp_path,
        )


def _clear_macos_staged_acl(temp_path, temp_fd=None):
    """Clear inherited native ACLs before serializing private staged bytes."""
    api = _macos_acl_api()
    if api is None:
        return
    ctypes, libc, acl_get_file, _acl_set_file, acl_free, acl_type = api
    _clear_macos_staged_acl_loaded(
        ctypes,
        libc,
        acl_get_file,
        acl_free,
        acl_type,
        temp_path,
        temp_fd=temp_fd,
    )


def _copy_macos_export_acl(existing_path, temp_path, temp_fd=None):
    """Transfer a macOS native extended ACL onto the staged export file."""
    api = _macos_acl_api()
    if api is None:
        return
    ctypes, libc, acl_get_file, acl_set_file, acl_free, ACL_TYPE_EXTENDED = api
    ctypes.set_errno(0)
    acl = acl_get_file(os.fsencode(existing_path), ACL_TYPE_EXTENDED)
    if not acl:
        error = ctypes.get_errno()
        if error in (0, errno.ENOENT, errno.ENODATA, errno.ENOTSUP, errno.EINVAL):
            _clear_macos_staged_acl_loaded(
                ctypes,
                libc,
                acl_get_file,
                acl_free,
                ACL_TYPE_EXTENDED,
                temp_path,
                temp_fd=temp_fd,
            )
            return
        raise OSError(error, "Cannot read macOS export ACL", existing_path)
    try:
        existing_stat = os.stat(existing_path)
        temp_stat = (
            os.fstat(temp_fd) if temp_fd is not None else os.stat(temp_path)
        )
        if (
            getattr(existing_stat, "st_uid", None)
            != getattr(temp_stat, "st_uid", None)
            or getattr(existing_stat, "st_gid", None)
            != getattr(temp_stat, "st_gid", None)
        ):
            raise OSError(
                "Export target ACL belongs to different file ownership; cannot "
                "transfer it to the staged file"
            )
        if temp_fd is not None:
            _macos_acl_write_fd(
                ctypes, libc, temp_fd, acl, temp_path
            )
        else:
            ctypes.set_errno(0)
            if acl_set_file(
                os.fsencode(temp_path), ACL_TYPE_EXTENDED, acl
            ) != 0:
                raise OSError(
                    ctypes.get_errno() or errno.EIO,
                    "Cannot transfer macOS export ACL",
                    temp_path,
                )
    finally:
        acl_free(acl)


def _macos_export_acl_snapshot(path):
    """Return a comparable native macOS ACL representation."""
    if sys.platform != "darwin":
        return b""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    acl_get_file = libc.acl_get_file
    acl_get_file.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    acl_get_file.restype = ctypes.c_void_p
    acl_to_text = libc.acl_to_text
    acl_to_text.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ssize_t)]
    acl_to_text.restype = ctypes.c_void_p
    acl_free = libc.acl_free
    acl_free.argtypes = [ctypes.c_void_p]
    acl_free.restype = ctypes.c_int
    ACL_TYPE_EXTENDED = 0x00000100
    ctypes.set_errno(0)
    acl = acl_get_file(os.fsencode(path), ACL_TYPE_EXTENDED)
    if not acl:
        error = ctypes.get_errno()
        if error in (0, errno.ENOENT, errno.ENODATA, errno.ENOTSUP, errno.EINVAL):
            return b""
        raise OSError(error, "Cannot read macOS export ACL", path)
    try:
        length = ctypes.c_ssize_t()
        ctypes.set_errno(0)
        text = acl_to_text(acl, ctypes.byref(length))
        if not text:
            raise OSError(
                ctypes.get_errno() or errno.EIO,
                "Cannot serialize macOS export ACL",
                path,
            )
        try:
            return ctypes.string_at(
                text, length.value if length.value >= 0 else None
            )
        finally:
            acl_free(text)
    finally:
        acl_free(acl)


def _windows_export_dacl_snapshot(path):
    """Return a comparable SDDL string for a Windows owner and DACL."""
    if os.name != "nt":
        return ""
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_void_p)
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    convert = advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW
    convert.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.POINTER(wintypes.ULONG),
    ]
    convert.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    owner = ctypes.c_void_p()
    group = ctypes.c_void_p()
    dacl = ctypes.c_void_p()
    sacl = ctypes.c_void_p()
    descriptor = ctypes.c_void_p()
    owner_security_information = 0x00000001
    dacl_security_information = 0x00000004
    security_information = owner_security_information | dacl_security_information
    error = advapi32.GetNamedSecurityInfoW(
        str(path),
        1,  # SE_FILE_OBJECT
        security_information,
        ctypes.byref(owner),
        ctypes.byref(group),
        ctypes.byref(dacl),
        ctypes.byref(sacl),
        ctypes.byref(descriptor),
    )
    if error:
        raise ctypes.WinError(error)
    try:
        sddl = wintypes.LPWSTR()
        length = wintypes.ULONG()
        if not convert(
            descriptor,
            1,  # SDDL_REVISION_1
            security_information,
            ctypes.byref(sddl),
            ctypes.byref(length),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return sddl.value or ""
        finally:
            kernel32.LocalFree(sddl)
    finally:
        kernel32.LocalFree(descriptor)


_WINDOWS_LABEL_SECURITY_INFORMATION = 0x00000010


def _windows_export_integrity_label_snapshot(path):
    """Return a Windows mandatory integrity label SDDL string, or empty if none."""
    if os.name != "nt":
        return ""
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_void_p)
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    convert = advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW
    convert.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.POINTER(wintypes.ULONG),
    ]
    convert.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    owner = ctypes.c_void_p()
    group = ctypes.c_void_p()
    dacl = ctypes.c_void_p()
    sacl = ctypes.c_void_p()
    descriptor = ctypes.c_void_p()
    error = advapi32.GetNamedSecurityInfoW(
        str(path),
        1,  # SE_FILE_OBJECT
        _WINDOWS_LABEL_SECURITY_INFORMATION,
        ctypes.byref(owner),
        ctypes.byref(group),
        ctypes.byref(dacl),
        ctypes.byref(sacl),
        ctypes.byref(descriptor),
    )
    if error:
        raise ctypes.WinError(error)
    try:
        sddl = wintypes.LPWSTR()
        length = wintypes.ULONG()
        if not convert(
            descriptor,
            1,  # SDDL_REVISION_1
            _WINDOWS_LABEL_SECURITY_INFORMATION,
            ctypes.byref(sddl),
            ctypes.byref(length),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return sddl.value or ""
        finally:
            kernel32.LocalFree(sddl)
    finally:
        kernel32.LocalFree(descriptor)


def _apply_windows_integrity_label_snapshot(label_snapshot, path):
    """Apply a previously captured Windows mandatory integrity label SDDL."""
    if os.name != "nt" or not label_snapshot:
        return
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_void_p)
    convert = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        pointer,
        ctypes.POINTER(wintypes.ULONG),
    ]
    convert.restype = wintypes.BOOL
    advapi32.GetSecurityDescriptorSacl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.BOOL),
        pointer,
        ctypes.POINTER(wintypes.BOOL),
    ]
    advapi32.GetSecurityDescriptorSacl.restype = wintypes.BOOL
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    descriptor = ctypes.c_void_p()
    if not convert(
        str(label_snapshot),
        1,  # SDDL_REVISION_1
        ctypes.byref(descriptor),
        None,
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        present = wintypes.BOOL()
        defaulted = wintypes.BOOL()
        sacl = ctypes.c_void_p()
        if not advapi32.GetSecurityDescriptorSacl(
            descriptor,
            ctypes.byref(present),
            ctypes.byref(sacl),
            ctypes.byref(defaulted),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if not present.value or not sacl.value:
            raise OSError("Captured Windows export integrity label has no SACL")
        error = advapi32.SetNamedSecurityInfoW(
            str(path),
            1,  # SE_FILE_OBJECT
            _WINDOWS_LABEL_SECURITY_INFORMATION,
            None,
            None,
            None,
            sacl,
        )
        if error:
            raise ctypes.WinError(error)
    finally:
        kernel32.LocalFree(descriptor)


def _copy_windows_export_integrity_label(existing_path, temp_path):
    """Preserve a replaced Windows export's mandatory integrity label on staging.

    An explicit ``NO_READ_UP`` label is a security boundary separate from the
    DACL. The staged inode starts with the directory's default label, so it
    must receive the existing target's label before publication. A failed
    lookup or application raises so the caller refuses the replacement.
    """
    if os.name != "nt":
        return
    label = _windows_export_integrity_label_snapshot(existing_path)
    if label:
        _apply_windows_integrity_label_snapshot(label, temp_path)


_WINDOWS_FILE_ATTRIBUTE_ENCRYPTED = 0x4000


def _windows_file_attributes(path):
    """Return Windows file attributes, or None when the path is absent/not Windows."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return None
    kernel32 = win_dll("kernel32", use_last_error=True)
    kernel32.GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetFileAttributesW.restype = wintypes.DWORD
    attributes = kernel32.GetFileAttributesW(str(path))
    if attributes == 0xFFFFFFFF:
        error = ctypes.get_last_error()
        if error in (2, 3):  # ERROR_FILE_NOT_FOUND / ERROR_PATH_NOT_FOUND
            return None
        raise ctypes.WinError(error)
    return int(attributes)


def _windows_efs_replacement_error(path):
    """Return the error raised when a staged plaintext file cannot replace EFS."""
    return OSError(
        errno.EPERM,
        "Refusing to replace an EFS-encrypted file; the staged replacement "
        "would not remain encrypted",
        str(path),
    )


def _reject_windows_encrypted_replacement(path):
    """Refuse replacing an EFS-encrypted file with an unencrypted staged inode.

    A replacement is written to a fresh temporary file. When the destination is
    individually EFS-encrypted but its directory is not, that staged file is
    plaintext and replacing the destination would silently remove encryption.
    """
    attributes = _windows_file_attributes(path)
    if attributes is not None and attributes & _WINDOWS_FILE_ATTRIBUTE_ENCRYPTED:
        raise _windows_efs_replacement_error(path)


def _reject_windows_encrypted_snapshot(snapshot, path):
    """Reject a captured baseline that already includes Windows EFS encryption.

    An attributes check can run before an operator enables EFS on the same
    file; the snapshot read afterwards would then record encryption as the
    accepted baseline. Rejecting that snapshot keeps a plaintext staged inode
    from replacing the encrypted file under the earlier check.
    """
    for entry in snapshot:
        if (
            isinstance(entry, tuple)
            and len(entry) == 2
            and entry[0] == "windows_efs"
            and entry[1]
        ):
            raise _windows_efs_replacement_error(path)


def _export_security_snapshot(path):
    """Capture the ACL policy that must still match before publication.

    A replacement publishes a fresh inode, so a policy copied to the staged
    file would restore grants an administrator revoked after the copy. Compare
    this snapshot immediately before ``os.replace`` as well as mode/identity
    checks to reject that overwrite instead of reviving the old policy.
    """
    snapshot = []
    getxattr = getattr(os, "getxattr", None)
    if getxattr is not None:
        values = []
        for name in sorted(_export_acl_names(path)):
            try:
                try:
                    value = getxattr(path, name, follow_symlinks=False)
                except TypeError:
                    value = getxattr(path, name)
            except OSError as exc:
                if exc.errno == errno.ENODATA:
                    continue
                raise
            values.append((name, value))
        snapshot.append(("posix", tuple(values)))
    selinux_label = _selinux_export_label(path)
    if selinux_label is not None:
        snapshot.append(("selinux", selinux_label))
    if sys.platform == "darwin":
        snapshot.append(("macos", _macos_export_acl_snapshot(path)))
    if os.name == "nt":
        snapshot.append(("windows", _windows_export_dacl_snapshot(path)))
        snapshot.append(
            (
                "windows_label",
                _windows_export_integrity_label_snapshot(path),
            )
        )
        attributes = _windows_file_attributes(path)
        snapshot.append(
            (
                "windows_efs",
                bool(
                    attributes is not None
                    and attributes & _WINDOWS_FILE_ATTRIBUTE_ENCRYPTED
                ),
            )
        )
    return tuple(snapshot)


def _new_export_creation_probe(directory):
    """Create a probe and return its path and umask-derived mode.

    The probe also carries the directory's effective creation ACL, which the
    caller copies to the staged file after serialization and before removing
    the probe. A short-lived empty probe observes the kernel's umask and ACL
    inheritance rules without changing the process-global umask.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    for _attempt in range(100):
        probe = os.path.join(directory, f".oi-mode-{secrets.token_hex(8)}")
        try:
            fd = os.open(probe, flags, 0o666)
        except FileExistsError:
            continue
        try:
            try:
                return probe, stat.S_IMODE(os.fstat(fd).st_mode)
            finally:
                os.close(fd)
        except BaseException:
            try:
                os.unlink(probe)
            except OSError:
                pass
            raise
    raise OSError(errno.EEXIST, "Could not create a permission probe", directory)


def _new_export_creation_mode(directory):
    """Return the mode open(..., "w") would use for a new file in directory."""
    probe, mode = _new_export_creation_probe(directory)
    try:
        return mode
    finally:
        try:
            os.unlink(probe)
        except OSError:
            pass


def _resolve_export_path(path):
    """Follow leaf symlinks after validating each target parent spelling."""
    target = filesystem_absolute_path(path)
    seen = set()
    while os.path.islink(target):
        # Keep the exact spelling in the loop key: normcase collapses paths on
        # case-sensitive Windows directories too. Bound the walk as the OS does
        # so a case-insensitive cycle that alternates spelling still ends.
        if target in seen or len(seen) >= 64:
            raise OSError(errno.ELOOP, "Too many levels of symbolic links", target)
        seen.add(target)
        link_target = os.readlink(target)
        if not os.path.isabs(link_target):
            link_target = os.path.join(os.path.dirname(target), link_target)
        target_parent = os.path.dirname(link_target) or os.curdir
        require_traversable_directory(target_parent)
        target = os.path.join(
            os.path.realpath(target_parent), os.path.basename(link_target)
        )
    return target


def _preserve_windows_staged_owner(existing_path, temp_path):
    """Keep a Windows destination owner on the staged replacement file.

    A fresh staged inode belongs to the writer, so copying only the DACL would
    let that writer own the replacement and retain the owner's right to change
    its protections. Preserve and verify the original owner SID before any
    transcript bytes or DACL are copied, and refuse publication if Windows
    rejects the transfer.
    """
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_void_p)
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.EqualSid.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    advapi32.EqualSid.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    owner_security_information = 0x00000001

    def read_owner(path):
        owner = ctypes.c_void_p()
        descriptor = ctypes.c_void_p()
        error = advapi32.GetNamedSecurityInfoW(
            str(path),
            1,  # SE_FILE_OBJECT
            owner_security_information,
            ctypes.byref(owner),
            None,
            None,
            None,
            ctypes.byref(descriptor),
        )
        if error:
            raise ctypes.WinError(error)
        return owner, descriptor

    existing_owner, existing_descriptor = read_owner(existing_path)
    try:
        temp_owner, temp_descriptor = read_owner(temp_path)
        try:
            if not advapi32.EqualSid(existing_owner, temp_owner):
                error = advapi32.SetNamedSecurityInfoW(
                    str(temp_path),
                    1,
                    owner_security_information,
                    existing_owner,
                    None,
                    None,
                    None,
                )
                if error:
                    raise ctypes.WinError(error)
                verified_owner, verified_descriptor = read_owner(temp_path)
                try:
                    if not advapi32.EqualSid(existing_owner, verified_owner):
                        raise OSError(
                            errno.EPERM,
                            "Export target belongs to different file ownership; "
                            "replacement did not preserve its ownership",
                            temp_path,
                        )
                finally:
                    kernel32.LocalFree(verified_descriptor)
        finally:
            kernel32.LocalFree(temp_descriptor)
    finally:
        kernel32.LocalFree(existing_descriptor)


def _copy_windows_export_dacl(existing_path, temp_path):
    """Copy a Windows DACL to staging and return its saved protection state."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_void_p)
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.GetSecurityDescriptorControl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetSecurityDescriptorControl.restype = wintypes.BOOL
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    owner = ctypes.c_void_p()
    group = ctypes.c_void_p()
    dacl = ctypes.c_void_p()
    sacl = ctypes.c_void_p()
    descriptor = ctypes.c_void_p()
    dacl_security_information = 0x00000004
    protected_dacl = 0x80000000
    error = advapi32.GetNamedSecurityInfoW(
        str(existing_path),
        1,  # SE_FILE_OBJECT
        dacl_security_information,
        ctypes.byref(owner),
        ctypes.byref(group),
        ctypes.byref(dacl),
        ctypes.byref(sacl),
        ctypes.byref(descriptor),
    )
    if error:
        raise ctypes.WinError(error)
    try:
        control = wintypes.DWORD()
        revision = wintypes.DWORD()
        if not advapi32.GetSecurityDescriptorControl(
            descriptor, ctypes.byref(control), ctypes.byref(revision)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        protected = bool(control.value & 0x1000)
        # Apply the destination's DACL with SE_DACL_PROTECTED even when the
        # destination itself inherited entries. The stage sits in the same
        # directory, and leaving it unprotected would let the parent recompute
        # inherited ACEs and grant readers the target itself did not have.
        security_information = dacl_security_information | protected_dacl
        error = advapi32.SetNamedSecurityInfoW(
            str(temp_path),
            1,
            security_information,
            None,
            None,
            dacl,
            None,
        )
        if error:
            raise ctypes.WinError(error)
        return protected
    finally:
        kernel32.LocalFree(descriptor)


def _apply_windows_export_dacl_snapshot(snapshot, temp_path):
    """Apply a captured Windows DACL and return its saved protection state."""
    if os.name != "nt":
        return None
    if not snapshot:
        raise OSError(errno.EINVAL, "Captured Windows export DACL is empty", temp_path)
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_void_p)
    convert = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        pointer,
        ctypes.POINTER(wintypes.ULONG),
    ]
    convert.restype = wintypes.BOOL
    advapi32.GetSecurityDescriptorControl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetSecurityDescriptorControl.restype = wintypes.BOOL
    advapi32.GetSecurityDescriptorDacl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.BOOL),
        pointer,
        ctypes.POINTER(wintypes.BOOL),
    ]
    advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    descriptor = ctypes.c_void_p()
    if not convert(str(snapshot), 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        control = wintypes.DWORD()
        revision = wintypes.DWORD()
        if not advapi32.GetSecurityDescriptorControl(
            descriptor, ctypes.byref(control), ctypes.byref(revision)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        present = wintypes.BOOL()
        defaulted = wintypes.BOOL()
        dacl = ctypes.c_void_p()
        if not advapi32.GetSecurityDescriptorDacl(
            descriptor,
            ctypes.byref(present),
            ctypes.byref(dacl),
            ctypes.byref(defaulted),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if not present.value or not dacl.value:
            raise OSError("Captured Windows export DACL has no DACL")
        dacl_security_information = 0x00000004
        protected_dacl = 0x80000000
        protected = bool(control.value & 0x1000)
        # Restore the captured DACL without allowing the staged parent to
        # recompute inheritance and add readers beyond the snapshot.
        security_information = dacl_security_information | protected_dacl
        error = advapi32.SetNamedSecurityInfoW(
            str(temp_path),
            1,  # SE_FILE_OBJECT
            security_information,
            None,
            None,
            dacl,
            None,
        )
        if error:
            raise ctypes.WinError(error)
        return protected
    finally:
        kernel32.LocalFree(descriptor)


def _open_windows_export_dacl_retainer(path):
    """Keep READ_CONTROL and WRITE_DAC access across DACL restriction and replace.

    Opening the published path after replace can be denied by the restrictive
    DACL copied onto the staged file. Retaining a handle opened while the file
    still grants its owner access lets publication restore inheritability
    without depending on the destination path's final permissions.
    """
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    if not hasattr(ctypes, "WinDLL"):
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    read_control = 0x00020000
    write_dac = 0x00040000
    desired_access = read_control | write_dac
    share_all = 0x00000001 | 0x00000002 | 0x00000004
    open_existing = 3
    handle = create_file(
        str(path),
        desired_access,
        share_all,
        None,
        open_existing,
        0x00000080,
        None,
    )
    invalid_handle = ctypes.c_void_p(-1).value
    if handle in (None, 0, -1, invalid_handle):
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def _close_windows_export_dacl_retainer(handle):
    """Close a retainer opened by _open_windows_export_dacl_retainer."""
    if handle is None or os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    if not hasattr(ctypes, "WinDLL"):
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    close_handle(handle)


def _restore_windows_export_dacl_inheritance(
    path, protected, baseline_snapshot=None, handle=None
):
    """Restore an unprotected destination's DACL inheritance after publish.

    Staged files stay protected so the parent cannot add reader grants before
    validation. Once the file is published, an originally unprotected target
    must become inheritable again so later parent ACE changes propagate. The
    baseline DACL captured before staging is required: the protected DACL has
    its formerly inherited entries converted to explicit ones, and passing
    that copy back would leave duplicate grants behind after parent changes.
    ``handle`` is the WRITE_DAC handle opened before the restrictive DACL was
    copied; using it avoids reopening the published path with final permissions.
    """
    if os.name != "nt" or protected is None or protected:
        return
    if not baseline_snapshot:
        return
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_void_p)
    convert = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        pointer,
        ctypes.POINTER(wintypes.ULONG),
    ]
    convert.restype = wintypes.BOOL
    advapi32.GetSecurityDescriptorDacl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.BOOL),
        pointer,
        ctypes.POINTER(wintypes.BOOL),
    ]
    advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    if handle is not None:
        advapi32.SetSecurityInfo.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        advapi32.SetSecurityInfo.restype = wintypes.DWORD
    else:
        advapi32.SetNamedSecurityInfoW.argtypes = [
            wintypes.LPWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    descriptor = ctypes.c_void_p()
    if not convert(str(baseline_snapshot), 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        present = wintypes.BOOL()
        defaulted = wintypes.BOOL()
        dacl = ctypes.c_void_p()
        if not advapi32.GetSecurityDescriptorDacl(
            descriptor,
            ctypes.byref(present),
            ctypes.byref(dacl),
            ctypes.byref(defaulted),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if not present.value or not dacl.value:
            return
        dacl_security_information = 0x00000004
        unprotected_dacl = 0x20000000
        security_information = dacl_security_information | unprotected_dacl
        if handle is not None:
            error = advapi32.SetSecurityInfo(
                handle,
                1,  # SE_FILE_OBJECT
                security_information,
                None,
                None,
                dacl,
                None,
            )
        else:
            error = advapi32.SetNamedSecurityInfoW(
                str(path),
                1,  # SE_FILE_OBJECT
                security_information,
                None,
                None,
                dacl,
                None,
            )
        if error:
            raise ctypes.WinError(error)
    finally:
        kernel32.LocalFree(descriptor)

def _restrict_windows_export_dacl(temp_path):
    """Lock a new staged Windows export to its owner until publication."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_void_p)
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        pointer,
        ctypes.POINTER(wintypes.ULONG),
    ]
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = (
        wintypes.BOOL
    )
    advapi32.GetSecurityDescriptorDacl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.BOOL),
        pointer,
        ctypes.POINTER(wintypes.BOOL),
    ]
    advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    descriptor = ctypes.c_void_p()
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        "D:P(A;;FA;;;OW)(A;;FA;;;SY)(A;;FA;;;BA)",
        1,  # SDDL_REVISION_1
        ctypes.byref(descriptor),
        None,
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        present = wintypes.BOOL()
        defaulted = wintypes.BOOL()
        dacl = ctypes.c_void_p()
        if not advapi32.GetSecurityDescriptorDacl(
            descriptor,
            ctypes.byref(present),
            ctypes.byref(dacl),
            ctypes.byref(defaulted),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if not present.value or not dacl.value:
            raise OSError("Windows staged export has no DACL")
        dacl_security_information = 0x00000004
        protected_dacl = 0x80000000
        error = advapi32.SetNamedSecurityInfoW(
            str(temp_path),
            1,  # SE_FILE_OBJECT
            dacl_security_information | protected_dacl,
            None,
            None,
            dacl,
            None,
        )
        if error:
            raise ctypes.WinError(error)
    finally:
        kernel32.LocalFree(descriptor)


def handle_undo(self, arguments):
    # Removes all messages after the most recent user entry (and the entry itself).
    # Therefore user can jump back to the latest point of conversation.
    # Also gives a visual representation of the messages removed.

    if len(self.messages) == 0:
        return
    # Find the index of the last 'role': 'user' entry
    last_user_index = None
    for i, message in enumerate(self.messages):
        if message.get("role") == "user":
            last_user_index = i

    removed_messages = []

    # Remove all messages after the last 'role': 'user'
    if last_user_index is not None:
        removed_messages = self.messages[last_user_index:]
        self.messages = self.messages[:last_user_index]

    print("")  # Aesthetics.

    # Print out a preview of what messages were removed.
    for message in removed_messages:
        if "content" in message and message["content"] != None:
            self.display_message(
                f"**Removed message:** `\"{message['content'][:30]}...\"`"
            )
        elif "function_call" in message:
            self.display_message(
                f"**Removed codeblock**"
            )  # TODO: Could add preview of code removed here.

    print("")  # Aesthetics.


def handle_help(self, arguments):
    commands_description = {
        "%% [commands]": "Run commands in system shell",
        "%verbose [true/false]": "Toggle verbose mode. Without arguments or with 'true', it enters verbose mode. With 'false', it exits verbose mode.",
        "%auto_run [true/false]": "Toggle whether code runs without confirmation. Without arguments or with 'true', it enters auto_run mode. With 'false', it exits auto_run mode.",
        "%reset": "Resets the current session.",
        "%undo": "Remove previous messages and its response from the message history.",
        "%save_message [path]": "Saves messages to a specified JSON path. If no path is provided, it defaults to 'messages.json'. On POSIX systems, refuses to save into a directory writable by group or others unless the sticky bit is set; choose a private directory or enable sticky-bit protection.",
        "%load_message [path]": "Loads messages from a specified JSON path. If no path is provided, it defaults to 'messages.json'.",
        "%tokens [prompt]": "EXPERIMENTAL: Calculate the tokens used by the next request based on the current conversation's messages and estimate the cost of that request; optionally provide a prompt to also calculate the tokens used by that prompt and the total amount of tokens that will be sent with the next request",
        "%help": "Show this help message.",
        "%info": "Show system and interpreter information",
        "%jupyter": "Export the conversation to a Jupyter notebook file",
        "%markdown [path]": "Export the conversation to a specified Markdown path. If no path is provided, it will be saved to the Downloads folder with a generated conversation name.",
        "%rename [title]": "Rename the saved conversation JSON on disk. With no title, the model generates one from the available transcript (up to 250,000 characters). With text, that title is sanitized into a filename, truncated to 80 characters, and may be shortened further to fit the filesystem limit.",
    }

    base_message = ["> **Available Commands:**\n\n"]

    # Add each command and its description to the message
    for cmd, desc in commands_description.items():
        base_message.append(f"- `{cmd}`: {desc}\n")

    additional_info = [
        "\n\nFor further assistance, please join our community Discord or consider contributing to the project's development."
    ]

    # Combine the base message with the additional info
    full_message = base_message + additional_info

    self.display_message("".join(full_message))


def handle_verbose(self, arguments=None):
    if arguments == "" or arguments == "true":
        self.display_message("> Entered verbose mode")
        print("\n\nCurrent messages:\n")
        for message in self.messages:
            message = message.copy()
            if message["type"] == "image" and message.get("format") not in [
                "path",
                "description",
            ]:
                message["content"] = (
                    message["content"][:30] + "..." + message["content"][-30:]
                )
            print(message, "\n")
        print("\n")
        self.verbose = True
    elif arguments == "false":
        self.display_message("> Exited verbose mode")
        self.verbose = False
    else:
        self.display_message("> Unknown argument to verbose command.")


def handle_debug(self, arguments=None):
    if arguments == "" or arguments == "true":
        self.display_message("> Entered debug mode")
        print("\n\nCurrent messages:\n")
        for message in self.messages:
            message = message.copy()
            if message["type"] == "image" and message.get("format") not in [
                "path",
                "description",
            ]:
                message["content"] = (
                    message["content"][:30] + "..." + message["content"][-30:]
                )
            print(message, "\n")
        print("\n")
        self.debug = True
    elif arguments == "false":
        self.display_message("> Exited verbose mode")
        self.debug = False
    else:
        self.display_message("> Unknown argument to debug command.")


def handle_auto_run(self, arguments=None):
    if arguments == "" or arguments == "true":
        self.display_message("> Entered auto_run mode")
        self.auto_run = True
    elif arguments == "false":
        self.display_message("> Exited auto_run mode")
        self.auto_run = False
    else:
        self.display_message("> Unknown argument to auto_run command.")


def handle_info(self, arguments):
    system_info(self)


def handle_reset(self, arguments):
    self.reset()
    self.display_message("> Reset Done")


def default_handle(self, arguments):
    self.display_message("> Unknown command")
    handle_help(self, arguments)


def handle_save_message(self, json_path):
    if json_path == "":
        json_path = "messages.json"
    if not json_path.endswith(".json"):
        json_path += ".json"

    reserve = getattr(self, "_reserve_conversation_path", None)
    if not callable(reserve):
        # Lightweight interpreter stubs used by embedders/tests predate the
        # history publication protocol; keep the plain export working.
        with open(json_path, "w") as f:
            json.dump(self.messages, f, indent=2)
        self.display_message(
            f"> messages json export to {os.path.abspath(json_path)}"
        )
        return

    export_path = filesystem_absolute_path(json_path)
    # The former in-place open("w") followed an existing leaf symlink and
    # updated its target. Keep that contract instead of replacing the alias,
    # validating every target parent before normalization can collapse an
    # untraversable component, then pin the target's parent so a repointed
    # directory cannot move the temp file and publication to another folder.
    try:
        export_path = _resolve_export_path(export_path)
    except OSError as exc:
        self.display_message(
            f"> Could not export messages to {export_path}: {exc}"
        )
        return
    export_directory = os.path.dirname(export_path)
    try:
        require_traversable_directory(export_directory)
    except OSError as exc:
        self.display_message(
            f"> Could not export messages to {export_path}: {exc}"
        )
        return
    export_directory = os.path.realpath(export_directory)
    try:
        _require_safe_publication_directory(export_directory)
    except OSError as exc:
        self.display_message(
            f"> Could not export messages to {export_path}: {exc}"
        )
        return
    export_path = os.path.join(export_directory, os.path.basename(export_path))
    reserve_export = getattr(self, "_reserve_export_path", reserve)
    reservation_path = None
    reservation_content = None
    fd_owned = None
    export_directory_fd = None
    reserved_directory_identity = None
    release_via_pinned_directory = False
    temp_path = None
    temp_directory_fd = None
    creation_probe = None
    creation_mode = None
    creation_acl_names = []
    staged_identity = None
    existing_identity = None
    existing_security_snapshot = None
    release_unresolved = False
    unresolved_reservation_path = None
    export_committed = False
    if os.name != "nt" and hasattr(os, "O_DIRECTORY"):
        try:
            # Pin the directory before reserving so publication and cleanup
            # cannot follow a symlink swapped in at this pathname.
            export_directory_fd = os.open(
                export_directory, os.O_RDONLY | os.O_DIRECTORY
            )
        except OSError:
            export_directory_fd = None
    if os.name != "nt":
        try:
            directory_stat = (
                os.fstat(export_directory_fd)
                if export_directory_fd is not None
                else os.stat(export_directory)
            )
        except OSError:
            reserved_directory_identity = None
        else:
            if stat.S_ISDIR(directory_stat.st_mode):
                reserved_directory_identity = (
                    directory_stat.st_dev,
                    directory_stat.st_ino,
                )

    def export_directory_is_unchanged():
        if reserved_directory_identity is None:
            return True
        try:
            directory_stat = os.stat(export_directory)
        except OSError:
            return False
        if (
            not stat.S_ISDIR(directory_stat.st_mode)
            or (directory_stat.st_dev, directory_stat.st_ino)
            != reserved_directory_identity
        ):
            return False
        if export_directory_fd is not None:
            try:
                directory_stat = os.fstat(export_directory_fd)
            except OSError:
                return False
            if (directory_stat.st_dev, directory_stat.st_ino) != (
                reserved_directory_identity
            ):
                return False
        return True

    def release_pinned_reservation():
        if (
            reservation_path is None
            or export_directory_fd is None
            or reservation_content is None
            or os.name == "nt"
        ):
            return False
        reservation_name = os.path.basename(os.fspath(reservation_path))
        open_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            reservation_fd = os.open(
                reservation_name, open_flags, dir_fd=export_directory_fd
            )
        except OSError:
            return False
        try:
            try:
                if not stat.S_ISREG(os.fstat(reservation_fd).st_mode):
                    return False
                current_content = os.read(reservation_fd, 1024)
            except OSError:
                return False
            if current_content != reservation_content:
                return False
            try:
                os.unlink(reservation_name, dir_fd=export_directory_fd)
            except FileNotFoundError:
                return True
            except OSError:
                return False
            return True
        finally:
            try:
                os.close(reservation_fd)
            except OSError:
                pass

    try:
        try:
            reservation_path = reserve_export(export_path)
        except OSError as exc:
            self.display_message(
                f"> Could not export messages to {export_path}: {exc}"
            )
            return
        if reservation_path is None:
            self.display_message(
                "> Export target is being written by another process; choose a "
                "different path."
            )
            return
        reservation_content = getattr(reservation_path, "content", None)
        if reservation_content is None:
            reservation_content = getattr(
                self, "_reservation_file_content", lambda _path: None
            )(reservation_path)
        if not export_directory_is_unchanged():
            release_via_pinned_directory = True
            self.display_message(
                "> Export directory changed during export; not overwriting it."
            )
            return
        windows_dacl_handle = None
        try:
            fd, temp_path = tempfile.mkstemp(
                prefix=".tmp-",
                suffix=".tmp",
                dir=tempfile_directory(export_directory),
            )
            fd_owned = fd
            if os.name == "nt":
                try:
                    # Retain WRITE_DAC before copying a restrictive target DACL
                    # so publication can restore inheritance by handle.
                    windows_dacl_handle = _open_windows_export_dacl_retainer(
                        temp_path
                    )
                except OSError as exc:
                    self.display_message(
                        "> Export target permissions or ACL could not be "
                        f"preserved; not overwriting it: {exc}"
                    )
                    return
            if os.name != "nt" and hasattr(os, "O_DIRECTORY"):
                try:
                    # Track the directory where mkstemp actually placed the
                    # staged file rather than assuming the pinned path still
                    # names it after a directory substitution.
                    temp_directory_fd = os.open(
                        os.path.dirname(temp_path),
                        os.O_RDONLY | os.O_DIRECTORY,
                    )
                except OSError:
                    temp_directory_fd = None
            temp_stat = os.fstat(fd_owned)
            existing_stat = None
            if os.path.lexists(export_path):
                existing_stat = os.stat(export_path)
                if not stat.S_ISREG(existing_stat.st_mode):
                    self.display_message(
                        "> Export target is not a regular file; not overwriting it."
                    )
                    return
                try:
                    _reject_windows_encrypted_replacement(export_path)
                except OSError as exc:
                    self.display_message(
                        f"> Export target cannot be safely replaced: {exc}"
                    )
                    return
                existing_identity = (existing_stat.st_dev, existing_stat.st_ino)
                read_only = (
                    not (existing_stat.st_mode & stat.S_IWRITE)
                    if os.name == "nt"
                    else not os.access(export_path, os.W_OK)
                )
                if read_only:
                    self.display_message(
                        "> Export target is read-only; not overwriting it."
                    )
                    return
            if existing_stat is not None:
                try:
                    existing_security_snapshot = _export_security_snapshot(
                        export_path
                    )
                    _reject_windows_encrypted_snapshot(
                        existing_security_snapshot, export_path
                    )
                except OSError as exc:
                    self.display_message(
                        f"> Export target cannot be safely replaced: {exc}"
                    )
                    return
            # Keep the staged file private while writing transcript bytes.
            # Reader grants are copied only after publication policy
            # passes, so a refused replacement cannot expose them.
            try:
                _remove_export_acl(temp_path)
                _clear_macos_staged_acl(temp_path, temp_fd=fd_owned)
                if existing_stat is not None:
                    # Windows inherits the directory DACL when mkstemp
                    # creates the file. Keep staged bytes owner-only and apply
                    # any mandatory integrity label before json.dump writes
                    # transcript bytes; the target DACL is restored only after
                    # publication policy passes.
                    _restrict_windows_export_dacl(temp_path)
                    _copy_windows_export_integrity_label(export_path, temp_path)
                    _copy_selinux_export_label(export_path, temp_path)
                else:
                    # A new destination has no target DACL to copy yet.
                    # Keep staged bytes owner-only until the creation probe
                    # policy is applied after serialization and validation.
                    _restrict_windows_export_dacl(temp_path)
            except OSError as exc:
                self.display_message(
                    "> Export target permissions or ACL could not be "
                    f"preserved; not overwriting it: {exc}"
                )
                return
            conversation_lock = getattr(self, "_conversation_lock", None)
            with conversation_lock or contextlib.nullcontext():
                export_lifecycle = getattr(
                    self, "_conversation_lifecycle", None
                )
                export_messages = copy.deepcopy(self.messages)
            with os.fdopen(
                fd_owned, "w", encoding="utf-8", closefd=False
            ) as f:
                json.dump(export_messages, f, indent=2)
                f.flush()
                temp_stat = os.fstat(f.fileno())
            file_identity = (temp_stat.st_dev, temp_stat.st_ino)
            staged_identity = file_identity
            adopt = getattr(self, "_adopt_exported_conversation_identity", None)
            conversation_lock = getattr(self, "_conversation_lock", None)
            with conversation_lock or contextlib.nullcontext():
                # Revalidate at publication time, under the same lock held
                # across replace and adoption, so a concurrent save cannot
                # change the mode after this check and before publication.
                if not export_directory_is_unchanged():
                    release_via_pinned_directory = True
                    self.display_message(
                        "> Export directory changed during export; not overwriting it."
                    )
                    return
                if os.path.islink(export_path):
                    self.display_message(
                        "> Export target became a symbolic link during export; not overwriting it."
                    )
                    return
                try:
                    current_stat = os.stat(export_path)
                except FileNotFoundError:
                    current_identity = None
                except OSError:
                    current_identity = object()
                else:
                    current_identity = (
                        (current_stat.st_dev, current_stat.st_ino)
                        if stat.S_ISREG(current_stat.st_mode)
                        else object()
                    )
                if current_identity != existing_identity:
                    self.display_message(
                        "> Export target changed during export; not overwriting it."
                    )
                    return
                if existing_stat is not None and current_identity is not None:
                    try:
                        current_security_snapshot = _export_security_snapshot(
                            export_path
                        )
                    except OSError:
                        current_security_snapshot = object()
                    if (
                        current_stat is None
                        or not stat.S_ISREG(current_stat.st_mode)
                        or stat.S_IMODE(current_stat.st_mode)
                        != stat.S_IMODE(existing_stat.st_mode)
                        or (
                            getattr(current_stat, "st_uid", None),
                            getattr(current_stat, "st_gid", None),
                        )
                        != (
                            getattr(existing_stat, "st_uid", None),
                            getattr(existing_stat, "st_gid", None),
                        )
                        or current_security_snapshot != existing_security_snapshot
                    ):
                        self.display_message(
                            "> Export target permissions changed during export; not overwriting it."
                        )
                        return
                windows_dacl_protected = None
                windows_dacl_baseline = None
                if existing_stat is not None:
                    try:
                        _verify_staged_file(
                            temp_path, staged_identity, fd_owned
                        )
                        # Copy grants only after the destination policy has
                        # passed; the staged bytes stayed private beforehand.
                        temp_stat = _preserve_staged_ownership(
                            existing_stat,
                            temp_path,
                            export_path,
                            temp_fd=fd_owned,
                        )
                        existing_acl_names = _export_acl_names(export_path)
                        if existing_acl_names:
                            _copy_export_acl(export_path, temp_path)
                        # The temp inode was cleared before serialization;
                        # there is no ACL to remove again when the target has
                        # none either.
                        _copy_macos_export_acl(
                            export_path, temp_path, temp_fd=fd_owned
                        )
                        _apply_staged_mode(
                            temp_path,
                            replacement_file_mode(existing_stat, temp_stat),
                            temp_fd=fd_owned,
                        )
                        windows_dacl_protected = _copy_windows_export_dacl(
                            export_path, temp_path
                        )
                        windows_dacl_baseline = next(
                            (
                                value
                                for kind, value in existing_security_snapshot or ()
                                if kind == "windows"
                            ),
                            None,
                        )
                        _copy_windows_export_integrity_label(
                            export_path, temp_path
                        )
                        _copy_selinux_export_label(export_path, temp_path)
                    except OSError as exc:
                        self.display_message(
                            "> Export target permissions or ACL could not be "
                            f"preserved; not overwriting it: {exc}"
                        )
                        return
                else:
                    try:
                        _verify_staged_file(
                            temp_path, staged_identity, fd_owned
                        )
                        creation_probe, creation_mode = (
                            _new_export_creation_probe(export_directory)
                        )
                        creation_acl_names = _export_acl_names(creation_probe)
                        if creation_acl_names:
                            _copy_export_acl(creation_probe, temp_path)
                        _copy_macos_export_acl(
                            creation_probe, temp_path, temp_fd=fd_owned
                        )
                        _apply_staged_mode(
                            temp_path, creation_mode, temp_fd=fd_owned
                        )
                        windows_dacl_protected = _copy_windows_export_dacl(
                            creation_probe, temp_path
                        )
                        windows_dacl_baseline = _windows_export_dacl_snapshot(
                            creation_probe
                        )
                    except OSError as exc:
                        self.display_message(
                            "> Export target permissions or ACL could not be "
                            f"set; not overwriting it: {exc}"
                        )
                        return

                version_at = getattr(self, "_conversation_file_version_at", None)
                adopt_with_version = callable(adopt) and callable(version_at)
                staged_version = (
                    version_at(temp_path) if adopt_with_version else None
                )

                def adopt_exported(identity):
                    if not callable(adopt):
                        return
                    if adopt_with_version:
                        adopt(
                            export_path,
                            existing_identity,
                            identity,
                            staged_version,
                            expected_lifecycle=export_lifecycle,
                        )
                    else:
                        adopt(
                            export_path,
                            existing_identity,
                            identity,
                            expected_lifecycle=export_lifecycle,
                        )

                def restore_windows_inheritance():
                    restore_kwargs = (
                        {"handle": windows_dacl_handle}
                        if windows_dacl_handle is not None
                        else {}
                    )
                    _restore_windows_export_dacl_inheritance(
                        export_path,
                        windows_dacl_protected,
                        windows_dacl_baseline,
                        **restore_kwargs,
                    )

                restore_error = None
                recovered = False
                try:
                    if not export_directory_is_unchanged():
                        release_via_pinned_directory = True
                        self.display_message(
                            "> Export directory changed during export; not overwriting it."
                        )
                        return
                    _require_safe_publication_directory(export_directory)
                    _verify_staged_file(temp_path, staged_identity, fd_owned)
                    if os.name == "nt":
                        os.close(fd_owned)
                        fd_owned = None
                    os.replace(temp_path, export_path)
                    temp_path = None
                    export_committed = True
                    try:
                        restore_windows_inheritance()
                    except OSError as exc:
                        restore_error = exc
                        raise
                    adopt_exported(file_identity)
                except BaseException as exc:
                    # Ctrl-C can land after replace committed but before adoption.
                    # Reconcile while the destination reservation is still held,
                    # only if the staged inode is actually the destination.
                    if staged_identity is not None:
                        try:
                            destination_stat = os.stat(export_path)
                        except OSError:
                            pass
                        else:
                            if (
                                destination_stat.st_dev,
                                destination_stat.st_ino,
                            ) == staged_identity:
                                export_committed = True
                                retry_error = None
                                try:
                                    restore_windows_inheritance()
                                except BaseException as retry_exc:
                                    retry_error = retry_exc
                                if retry_error is not None:
                                    diagnostic = (
                                        "Windows DACL inheritance could not be "
                                        "restored after publication: "
                                        f"{retry_error}"
                                    )
                                    self.display_message(
                                        f"> Exported messages to {export_path}, "
                                        f"but {diagnostic}"
                                    )
                                    try:
                                        exc.add_note(diagnostic)
                                    except AttributeError:
                                        pass
                                adopt_exported(staged_identity)
                                if (
                                    isinstance(exc, OSError)
                                    and exc is restore_error
                                    and retry_error is None
                                ):
                                    recovered = True
                    if not recovered:
                        raise
        finally:
            if fd_owned is not None:
                try:
                    os.close(fd_owned)
                except OSError:
                    pass
                fd_owned = None
            if windows_dacl_handle is not None:
                try:
                    _close_windows_export_dacl_retainer(windows_dacl_handle)
                except OSError:
                    pass
                windows_dacl_handle = None
            temp_name = (
                os.path.basename(temp_path) if temp_path is not None else None
            )

            def unlink_temp_file():
                if temp_directory_fd is not None and os.name != "nt":
                    try:
                        os.unlink(temp_name, dir_fd=temp_directory_fd)
                        return
                    except FileNotFoundError:
                        if export_directory_fd is None or export_directory_fd == temp_directory_fd:
                            raise
                        try:
                            temp_dir_stat = os.fstat(temp_directory_fd)
                            export_dir_stat = os.fstat(export_directory_fd)
                        except OSError:
                            raise
                        if (
                            temp_dir_stat.st_dev,
                            temp_dir_stat.st_ino,
                        ) == (
                            export_dir_stat.st_dev,
                            export_dir_stat.st_ino,
                        ):
                            raise
                    os.unlink(temp_name, dir_fd=export_directory_fd)
                elif export_directory_fd is not None and os.name != "nt":
                    os.unlink(temp_name, dir_fd=export_directory_fd)
                else:
                    os.unlink(temp_path)

            if temp_path is not None and (
                temp_directory_fd is not None
                or export_directory_fd is not None
                or os.path.exists(temp_path)
            ):
                cleanup_error = None
                if os.name == "nt":
                    try:
                        temp_mode = os.stat(temp_path).st_mode
                        if not temp_mode & stat.S_IWRITE:
                            os.chmod(
                                temp_path,
                                stat.S_IMODE(temp_mode) | stat.S_IWRITE,
                            )
                    except OSError as exc:
                        cleanup_error = exc
                try:
                    unlink_temp_file()
                except FileNotFoundError:
                    pass
                except KeyboardInterrupt:
                    # Ctrl-C can arrive after unlink or just before it. Retry
                    # once so a refused publication does not leave its staged
                    # file behind, then propagate the original interrupt.
                    try:
                        unlink_temp_file()
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        cleanup_error = exc
                    if cleanup_error is not None:
                        self.display_message(
                            f"> Could not remove temporary export file "
                            f"{temp_path}: {cleanup_error}"
                        )
                    raise
                except OSError as exc:
                    cleanup_error = cleanup_error or exc
                if cleanup_error is not None:
                    self.display_message(
                        f"> Could not remove temporary export file {temp_path}: "
                        f"{cleanup_error}"
                    )
    finally:
        try:
            if creation_probe is not None:
                try:
                    os.unlink(creation_probe)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    self.display_message(
                        f"> Could not remove temporary permission probe "
                        f"{creation_probe}: {exc}"
                    )
        finally:
            try:
                if reservation_path is not None and release_via_pinned_directory:
                    released = release_pinned_reservation()
                    if not released and reservation_content is not None:
                        # The reservation was acquired in a replacement
                        # directory, not the pinned original. Release only a
                        # sentinel whose content matches our ownership token.
                        owned_release = getattr(
                            self, "_release_owned_conversation_reservation", None
                        )
                        if callable(owned_release):
                            try:
                                released = owned_release(
                                    reservation_path, reservation_content
                                )
                            except OSError:
                                released = False
                    if not released:
                        release_unresolved = True
                        unresolved_reservation_path = reservation_path
                    reservation_path = None
                    reservation_content = None
                if reservation_path is not None:
                    if reservation_content is not None:
                        owned_release = getattr(
                            self, "_release_owned_conversation_reservation", None
                        )
                        if callable(owned_release):
                            try:
                                released = owned_release(
                                    reservation_path, reservation_content
                                )
                            except KeyboardInterrupt:
                                # A Ctrl-C can land after the ownership check and
                                # before unlink. Retry once with the same ownership
                                # token, then propagate the interrupt after cleanup.
                                try:
                                    released = owned_release(
                                        reservation_path, reservation_content
                                    )
                                except OSError:
                                    released = False
                                release_unresolved = released is False
                                raise
                            except OSError:
                                released = False
                            if released is False:
                                try:
                                    released = owned_release(
                                        reservation_path, reservation_content
                                    )
                                except OSError:
                                    released = False
                            release_unresolved = released is False
                        else:
                            release = getattr(
                                self, "_release_conversation_reservation", None
                            )
                            if callable(release):
                                release_unresolved = (
                                    release(reservation_path) is not None
                                )
                    else:
                        release = getattr(
                            self, "_release_conversation_reservation", None
                        )
                        if callable(release):
                            release_unresolved = (
                                release(reservation_path) is not None
                            )
            finally:
                try:
                    flush_deferred = getattr(
                        self, "_flush_deferred_conversation_saves", None
                    )
                    if callable(flush_deferred):
                        try:
                            flush_deferred()
                        except Exception as exc:
                            self.display_message(
                                f"> Could not save a deferred conversation turn: {exc}"
                            )
                finally:
                    try:
                        unresolved_path = (
                            unresolved_reservation_path or reservation_path
                        )
                        if release_unresolved:
                            if export_committed:
                                self.display_message(
                                    f"> Exported messages to {export_path}, but reservation "
                                    f"cleanup is unresolved: {unresolved_path}"
                                )
                            else:
                                self.display_message(
                                    "> Export did not overwrite the target, but reservation "
                                    f"cleanup is unresolved: {unresolved_path}"
                                )
                        elif export_committed:
                            self.display_message(
                                f"> messages json export to {export_path}"
                            )
                    finally:
                        if temp_directory_fd is not None:
                            try:
                                os.close(temp_directory_fd)
                            except OSError:
                                pass
                            temp_directory_fd = None
                        if export_directory_fd is not None:
                            try:
                                os.close(export_directory_fd)
                            except OSError:
                                pass
                            export_directory_fd = None


def handle_load_message(self, json_path):
    if json_path == "":
        json_path = "messages.json"
    if not json_path.endswith(".json"):
        json_path += ".json"
    with open(json_path, "r") as f:
        messages = json.load(f)
    # A `%rename` may be checking `conversation_filename` in another thread.
    # Replace the conversation's state under the same lock so a rename cannot
    # hand the old file's new name to this conversation.
    terminal_lock = getattr(
        getattr(getattr(self, "computer", None), "terminal", None),
        "_run_lock",
        None,
    )
    if not hasattr(type(terminal_lock), "__enter__"):
        terminal_lock = None
    with terminal_lock or contextlib.nullcontext():
        terminal = getattr(getattr(self, "computer", None), "terminal", None)
        invalidate = getattr(
            terminal,
            "invalidate_conversation_runs",
            None,
        )
        if not callable(invalidate):
            invalidate = getattr(terminal, "invalidate_pending_runs", None)
        if callable(invalidate):
            invalidate()
        detached_queue = None
        with self._conversation_lock:
            previous_lifecycle = getattr(self, "_conversation_lifecycle", None)
            self.messages = messages
            # The loaded messages are a different conversation from the one that was
            # open, and the autosave name belongs to that one. Drop it with the
            # messages it named, as `reset()` does, or the next turn writes the loaded
            # conversation over the one we left.
            self.conversation_filename = None
            self._conversation_owner = None
            self._conversation_lifecycle = object()
            self.responding = False
            reset_lifecycle = getattr(self, "_conversation_reset_locked", None)
            detached_queue = (
                reset_lifecycle(previous_lifecycle)
                if callable(reset_lifecycle)
                else None
            )
            detached_queue = detached_queue or None
        if detached_queue is not None:
            close_queue = getattr(self, "_close_detached_output_queue", None)
            if callable(close_queue):
                close_queue(detached_queue)

    self.display_message(f"> messages json loaded from {os.path.abspath(json_path)}")


def handle_count_tokens(self, prompt):
    messages = [{"role": "system", "message": self.system_message}] + self.messages

    outputs = []

    if len(self.messages) == 0:
        (conversation_tokens, conversation_cost) = count_messages_tokens(
            messages=messages, model=self.llm.model
        )
    else:
        (conversation_tokens, conversation_cost) = count_messages_tokens(
            messages=messages, model=self.llm.model
        )

    outputs.append(
        (
            f"> Tokens sent with next request as context: {conversation_tokens} (Estimated Cost: ${conversation_cost})"
        )
    )

    if prompt:
        (prompt_tokens, prompt_cost) = count_messages_tokens(
            messages=[prompt], model=self.llm.model
        )
        outputs.append(
            f"> Tokens used by this prompt: {prompt_tokens} (Estimated Cost: ${prompt_cost})"
        )

        total_tokens = conversation_tokens + prompt_tokens
        total_cost = conversation_cost + prompt_cost

        outputs.append(
            f"> Total tokens for next request with this prompt: {total_tokens} (Estimated Cost: ${total_cost})"
        )

    outputs.append(
        f"**Note**: This functionality is currently experimental and may not be accurate. Please report any issues you find to the [Open Interpreter GitHub repository](https://github.com/endolith/open-interpreter)."
    )

    self.display_message("\n".join(outputs))


def get_downloads_path():
    if os.name == "nt":
        # For Windows
        downloads = os.path.join(os.environ["USERPROFILE"], "Downloads")
    else:
        # For MacOS and Linux
        downloads = os.path.join(os.path.expanduser("~"), "Downloads")
        # For some GNU/Linux distros, there's no '~/Downloads' dir by default
        if not os.path.exists(downloads):
            os.makedirs(downloads)
    return downloads


def install_and_import(package):
    module = None
    try:
        module = __import__(package)
    except ImportError:
        try:
            # Install the package silently with pip
            print("")
            print(f"Installing {package}...")
            print("")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", package],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            module = __import__(package)
        except subprocess.CalledProcessError:
            # If pip fails, try pip3
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip3", "install", package],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                module = __import__(package)
            except subprocess.CalledProcessError:
                print(f"Failed to install package {package}.")
                # module stays None: the finally below skips the export and
                # the trailing return hands back None.
    finally:
        if module is not None:
            globals()[package] = module
    return module


def jupyter(self, arguments):
    # Dynamically install nbformat if not already installed
    nbformat = install_and_import("nbformat")
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

    downloads = get_downloads_path()
    current_time = datetime.now()
    formatted_time = current_time.strftime("%m-%d-%y-%I%M%p")
    filename = f"open-interpreter-{formatted_time}.ipynb"
    notebook_path = os.path.join(downloads, filename)
    nb = new_notebook()
    cells = []

    for msg in self.messages:
        if msg["role"] == "user" and msg["type"] == "message":
            # Prefix user messages with '>' to render them as block quotes, so they stand out
            content = f"> {msg['content']}"
            cells.append(new_markdown_cell(content))
        elif msg["role"] == "assistant" and msg["type"] == "message":
            cells.append(new_markdown_cell(msg["content"]))
        elif msg["type"] == "code":
            # Handle the language of the code cell
            if "format" in msg and msg["format"]:
                language = msg["format"]
            else:
                language = "python"  # Default to Python if no format specified
            code_cell = new_code_cell(msg["content"])
            code_cell.metadata.update({"language": language})
            cells.append(code_cell)

    nb["cells"] = cells

    with open(notebook_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print("")
    self.display_message(
        f"Jupyter notebook file exported to {os.path.abspath(notebook_path)}"
    )


def handle_rename_conversation(self, arguments):
    title = arguments.strip()
    rename_state = {"committed": False}
    token = _conversation_rename_state.set(rename_state)
    try:
        if title:
            self.rename_conversation_file_from_llm_title(manual_title=title)
        else:
            self.rename_conversation_file_from_llm_title(use_full_transcript=True)
    except KeyboardInterrupt as exc:
        # A cancel while waiting for title generation returns to the prompt
        # instead of tearing down the session. Once this invocation reports that
        # the move committed, an interrupt during the final message is not a
        # cancel.
        committed = rename_state["committed"] or getattr(
            exc, "rename_committed", False
        )
        if not committed:
            self.display_message("> Rename cancelled.")
    finally:
        _conversation_rename_state.reset(token)
    try:
        print("")
    except KeyboardInterrupt:
        # The rename has already been reported; do not let an interrupt in the
        # trailing cosmetic write escape the command boundary.
        pass


def markdown(self, export_path: str):
    # If it's an empty conversations
    if len(self.messages) == 0:
        print("No messages to export.")
        return

    # If user doesn't specify the export path, then save the exported PDF in '~/Downloads'
    if not export_path:
        # There is no conversation file to name the export after until the
        # autosave has run: conversation_history may be off, or the messages
        # were just loaded or reset.
        if not self.conversation_filename:
            print(
                "No conversation file to name the export after. "
                "Pass a path: %markdown path/to/export.md"
            )
            return
        export_path = get_downloads_path() + f"/{self.conversation_filename[:-4]}md"

    export_to_markdown(self.messages, export_path)


def handle_magic_command(self, user_input):
    # Handle shell
    if user_input.startswith("%%"):
        code = user_input[2:].strip()
        self.computer.run("shell", code, stream=False, display=True)
        print("")
        return

    # split the command into the command and the arguments, by the first whitespace
    switch = {
        "help": handle_help,
        "verbose": handle_verbose,
        "debug": handle_debug,
        "auto_run": handle_auto_run,
        "reset": handle_reset,
        "save_message": handle_save_message,
        "load_message": handle_load_message,
        "undo": handle_undo,
        "tokens": handle_count_tokens,
        "info": handle_info,
        "jupyter": jupyter,
        "markdown": markdown,
        "rename": handle_rename_conversation,
    }

    user_input = user_input[1:].strip()  # Capture the part after the `%`
    parts = user_input.split(None, 1)
    command = parts[0] if parts else ""
    arguments = parts[1].strip() if len(parts) > 1 else ""

    if command == "debug":
        print(
            "\n`%debug` / `--debug_mode` has been renamed to `%verbose` / `--verbose`.\n"
        )
        time.sleep(1.5)
        command = "verbose"

    action = switch.get(
        command, default_handle
    )  # Get the function from the dictionary, or default_handle if not found
    action(self, arguments)  # Execute the function
