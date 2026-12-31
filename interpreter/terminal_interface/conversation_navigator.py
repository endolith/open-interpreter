"""
This file handles conversations.
"""

import contextlib
import errno
import json
import os
import platform
import stat
import subprocess

import inquirer

from ..core.utils.filesystem_path import (
    filesystem_absolute_path,
    require_traversable_directory,
)
from .render_past_conversation import render_past_conversation
from .utils.local_storage_path import get_storage_path


def _unpack_policy(policy):
    """Normalize legacy four-field and current five-field policy tuples."""
    if len(policy) == 4:
        encrypted, dacl, label, unknown = policy
        return encrypted, dacl, label, None, unknown
    if len(policy) == 5:
        return tuple(policy)
    raise ValueError("Conversation security policy must have 4 or 5 fields")

def _conversation_is_reserved(interpreter, path):
    """Return whether a live writer reservation covers ``path``."""
    reservation_path_at = getattr(
        interpreter, "_conversation_reservation_path", None
    )
    if not callable(reservation_path_at):
        return False
    try:
        sentinel = os.fspath(reservation_path_at(path))
    except (OSError, TypeError, ValueError):
        return False
    if not sentinel or not os.path.lexists(sentinel):
        return False
    clear_stale = getattr(interpreter, "_clear_stale_reservation", None)
    if callable(clear_stale):
        try:
            clear_stale(sentinel)
        except OSError:
            pass
    # Another writer can reclaim the sentinel while stale cleanup returns, so
    # decide from the final existence check rather than cleanup's result.
    return os.path.lexists(sentinel)


def conversation_navigator(interpreter):
    import time

    # Resolve the history directory itself before listing. The selected
    # directory is then adopted by the interpreter, so retargeting the original
    # symlink during the read cannot make the next save point at another log.
    configured_dir = filesystem_absolute_path(
        getattr(interpreter, "conversation_history_path", None)
        or get_storage_path("conversations")
    )
    try:
        require_traversable_directory(configured_dir)
    except FileNotFoundError:
        print(f"No conversations found in {configured_dir}")
        return None
    conversations_dir = os.path.realpath(configured_dir)

    interpreter.display_message(
        f"""> Conversations are stored in "`{conversations_dir}`".
    
    Select a conversation to resume.
    """
    )

    listing_retry = False
    while True:
        # Get list of all JSON files in the directory and sort them by modification time, newest first.
        # A rename can remove an entry between listdir() and getmtime(); skip it so the
        # navigator refreshes instead of exiting.
        json_file_mtimes = []
        json_file_identities = {}
        listing_changed = False
        for filename in os.listdir(conversations_dir):
            if not filename.endswith(".json"):
                continue
            path = os.path.join(conversations_dir, filename)
            try:
                stat_result = os.lstat(path)
            except FileNotFoundError:
                # A concurrent rename can remove the old name before the new
                # name is visible in this snapshot. Rebuild instead of showing
                # an empty or stale menu.
                listing_changed = True
                continue
            mtime = stat_result.st_mtime
            if not stat.S_ISREG(stat_result.st_mode):
                # FIFOs block on read without a writer, and symlinks/directories
                # are not resumable conversation files.
                continue
            json_file_mtimes.append((mtime, filename))
            json_file_identities[filename] = (
                stat_result.st_dev,
                stat_result.st_ino,
            )
        if listing_changed and not listing_retry:
            # Rebuild once so a rename that is visible under its new name can
            # be selected; if entries keep disappearing, fall through with the
            # remaining snapshot instead of looping forever.
            listing_retry = True
            continue
        listing_retry = False
        json_file_mtimes.sort(key=lambda item: item[0], reverse=True)
        json_files = [filename for _, filename in json_file_mtimes]

        # Make a dict that maps reformatted "First few words... (September 23rd)" -> "First_few_words__September_23rd.json" (original file name)
        readable_names_and_filenames = {}
        for filename in json_files:
            name = (
                filename.replace(".json", "")
                .replace(".JSON", "")
                .replace("__", "... (")
                .replace("_", " ")
                + ")"
            )
            readable_names_and_filenames[name] = filename

        # Add the option to open the folder. This doesn't map to a filename, we'll catch it
        readable_names_and_filenames_list = list(readable_names_and_filenames.keys())
        readable_names_and_filenames_list = [
            "Open Folder →"
        ] + readable_names_and_filenames_list

        # Use inquirer to let the user select a file
        questions = [
            inquirer.List(
                "name",
                message="",
                choices=readable_names_and_filenames_list,
            ),
        ]
        answers = inquirer.prompt(questions)

        # User chose to exit
        if not answers:
            return

        # If the user selected to open the folder, do so and return
        if answers["name"] == "Open Folder →":
            open_folder(conversations_dir)
            return

        selected_filename = readable_names_and_filenames.get(answers["name"])
        if selected_filename is None:
            interpreter.display_message(
                "> The conversation list changed. Refreshing it..."
            )
            continue

        # Open the selected file and load the JSON data. Stat while the handle is
        # open: another process can replace the path during the read, and the
        # identity of the file actually read is what the next save must compare
        # against.
        selected_path = os.path.join(conversations_dir, selected_filename)

        def reject_symlink():
            interpreter.display_message(
                "> That conversation is a symbolic link (symlink) and cannot "
                "be resumed. Resume its target path instead. Refreshing the "
                "list..."
            )

        if os.path.islink(selected_path):
            reject_symlink()
            continue
        listed_identity = json_file_identities.get(selected_filename)
        # Opening with O_NOFOLLOW prevents a swap to a symlink after the check
        # above from following the link into another file. Where the platform
        # cannot supply it, the lstat checks below still reject a symlink or a
        # directory entry that no longer matches the opened handle.
        open_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            fd = os.open(selected_path, open_flags)
        except OSError as exc:
            if os.path.islink(selected_path) or exc.errno == errno.ELOOP:
                reject_symlink()
                continue
            if isinstance(exc, FileNotFoundError):
                interpreter.display_message(
                    "> That conversation was moved or renamed. Refreshing the list..."
                )
                continue
            raise
        try:
            file_load_complete = False
            try:
                selected_stat = os.fstat(fd)
            except BaseException:
                os.close(fd)
                raise
            if not stat.S_ISREG(selected_stat.st_mode):
                os.close(fd)
                interpreter.display_message(
                    "> That conversation is not a regular file. Refreshing the list..."
                )
                continue
            try:
                f = os.fdopen(fd, "r")
            except BaseException:
                os.close(fd)
                raise
            with f:
                opened_identity = (
                    selected_stat.st_dev,
                    selected_stat.st_ino,
                )
                if listed_identity != opened_identity:
                    interpreter.display_message(
                        "> That conversation changed after it was listed. "
                        "Refreshing the list..."
                    )
                    continue
                entry_stat = os.lstat(selected_path)
                if stat.S_ISLNK(entry_stat.st_mode):
                    reject_symlink()
                    continue
                if (entry_stat.st_dev, entry_stat.st_ino) != opened_identity:
                    interpreter.display_message(
                        "> That conversation changed after it was listed. "
                        "Refreshing the list..."
                    )
                    continue
                messages = json.load(f)
                # Re-stat the recorded pathname after the read. A swap to a
                # symlink is still rejected, and a rename that unlinked the
                # entry during the read must refresh instead of adopting the
                # stale filename. A regular replacement during the read is
                # caught by the next save through the handle's identity.
                post_read_stat = os.lstat(selected_path)
                if stat.S_ISLNK(post_read_stat.st_mode):
                    reject_symlink()
                    continue
                if (
                    post_read_stat.st_dev,
                    post_read_stat.st_ino,
                ) != opened_identity:
                    interpreter.display_message(
                        "> That conversation changed after it was listed. "
                        "Refreshing the list..."
                    )
                    continue
            file_load_complete = True
            # Pass the data into render_past_conversation
            render_past_conversation(messages)

            # Set the interpreter's settings to the loaded messages. A `%rename`
            # may be checking `conversation_filename` in another thread while this
            # runs, so replace the conversation's state under the same lock it
            # takes; otherwise the rename could move the file this conversation
            # just adopted, or adopt a name for the conversation being replaced.
            terminal_lock = getattr(
                getattr(getattr(interpreter, "computer", None), "terminal", None),
                "_run_lock",
                None,
            )
            if not hasattr(type(terminal_lock), "__enter__"):
                terminal_lock = None
            stale_reason = None
            detached_queue = None
            adoption_interruption = None
            with terminal_lock or contextlib.nullcontext():
                terminal = getattr(getattr(interpreter, "computer", None), "terminal", None)
                invalidate = getattr(terminal, "invalidate_conversation_runs", None)
                if not callable(invalidate):
                    invalidate = getattr(terminal, "invalidate_pending_runs", None)
                with interpreter._conversation_lock:
                    # Rendering happens outside the lock, so another session could
                    # have renamed or replaced the file since the post-read check.
                    # Revalidate the selected pathname immediately before adopting it.
                    def selected_entry_stale_reason():
                        try:
                            adoption_stat = os.lstat(selected_path)
                        except FileNotFoundError:
                            return "moved"
                        if stat.S_ISLNK(adoption_stat.st_mode):
                            return "symlink"
                        if (
                            not stat.S_ISREG(adoption_stat.st_mode)
                            or (adoption_stat.st_dev, adoption_stat.st_ino)
                            != opened_identity
                        ):
                            return "changed"
                        return None

                    stale_reason = selected_entry_stale_reason()
                    if (
                        stale_reason is None
                        and _conversation_is_reserved(interpreter, selected_path)
                    ):
                        stale_reason = "reserved"
                    if stale_reason is None:
                        # Stale-reservation cleanup can unlink a sentinel while a
                        # writer publishes a replacement. Recheck after it returns
                        # so the resumed session cannot adopt the older read.
                        stale_reason = selected_entry_stale_reason()
                    adoption_security_policy = None
                    if stale_reason is None:
                        # Capture the policy while the source still matches the
                        # opened file. A missing source must refresh instead of
                        # being adopted as an unprotected policy.
                        from ..core import core as core_module

                        try:
                            adoption_security_policy = (
                                core_module._capture_conversation_security_policy(
                                    selected_path
                                )
                            )
                        except FileNotFoundError:
                            stale_reason = "moved"
                        else:
                            stale_reason = selected_entry_stale_reason()
                    if stale_reason is None:
                        previous_messages = interpreter.messages
                        previous_history_path = getattr(
                            interpreter, "conversation_history_path", None
                        )
                        previous_lifecycle = getattr(
                            interpreter, "_conversation_lifecycle", None
                        )
                        previous_state = (
                            getattr(interpreter, "_conversation_filename", None),
                            getattr(
                                interpreter, "_conversation_file_identity", None
                            ),
                            getattr(
                                interpreter,
                                "_conversation_source_efs_encrypted",
                                None,
                            ),
                            getattr(
                                interpreter,
                                "_conversation_source_windows_dacl",
                                None,
                            ),
                            getattr(
                                interpreter,
                                "_conversation_source_windows_label",
                                None,
                            ),
                            getattr(
                                interpreter,
                                "_conversation_source_selinux_label",
                                None,
                            ),
                            getattr(
                                interpreter,
                                "_conversation_source_windows_policy_unknown",
                                False,
                            ),
                            getattr(interpreter, "_conversation_owner", None),
                            previous_lifecycle,
                            getattr(interpreter, "responding", False),
                        )
                        adoption_committed = False
                        pending_exception = None
                        try:
                            try:
                                interpreter.messages = messages
                                interpreter.conversation_history_path = (
                                    conversations_dir
                                )
                                set_filename = getattr(
                                    interpreter, "_set_conversation_filename", None
                                )
                                if callable(set_filename):
                                    set_filename(
                                        selected_filename,
                                        opened_identity,
                                        directory=conversations_dir,
                                        security_policy=adoption_security_policy,
                                    )
                                else:
                                    interpreter.conversation_filename = selected_filename
                                    interpreter._conversation_file_identity = (
                                        opened_identity
                                    )
                                    (
                                        source_efs,
                                        source_dacl,
                                        source_label,
                                        source_selinux,
                                        source_unknown,
                                    ) = _unpack_policy(adoption_security_policy)
                                    interpreter._conversation_source_efs_encrypted = source_efs
                                    interpreter._conversation_source_windows_dacl = source_dacl
                                    interpreter._conversation_source_windows_label = source_label
                                    interpreter._conversation_source_selinux_label = source_selinux
                                    interpreter._conversation_source_windows_policy_unknown = source_unknown
                                interpreter._conversation_owner = None
                                interpreter._conversation_lifecycle = object()
                                interpreter.responding = False
                                adoption_committed = True
                            except BaseException as exc:
                                if not adoption_committed:
                                    # Pre-commit adoption is all-or-nothing: a
                                    # failed setter cannot leave the new
                                    # transcript under the old owner/lifecycle.
                                    interpreter.messages = previous_messages
                                    interpreter.conversation_history_path = (
                                        previous_history_path
                                    )
                                    (
                                        interpreter._conversation_filename,
                                        interpreter._conversation_file_identity,
                                        interpreter._conversation_source_efs_encrypted,
                                        interpreter._conversation_source_windows_dacl,
                                        interpreter._conversation_source_windows_label,
                                        interpreter._conversation_source_selinux_label,
                                        interpreter._conversation_source_windows_policy_unknown,
                                        interpreter._conversation_owner,
                                        interpreter._conversation_lifecycle,
                                        interpreter.responding,
                                    ) = previous_state
                                    raise
                                pending_exception = exc
                        finally:
                            if adoption_committed:
                                # Once state is committed, finish revocation and
                                # lifecycle notification even if an interrupt
                                # arrives mid-cleanup. Rolling back would revive
                                # stale tokens or leave them partially revoked.
                                steps = []
                                if callable(invalidate):
                                    steps.append(lambda: invalidate())
                                reset_lifecycle = getattr(
                                    interpreter, "_conversation_reset_locked", None
                                )
                                if callable(reset_lifecycle):
                                    def reset_lifecycle_step():
                                        nonlocal detached_queue
                                        detached_queue = reset_lifecycle(
                                            previous_lifecycle
                                        )

                                    steps.append(reset_lifecycle_step)
                                interruption = pending_exception
                                step_index = 0
                                while step_index < len(steps):
                                    # Retry once so an interrupt mid-step can still
                                    # finish cleanup, but bound a persistently failing
                                    # override. Cleanup continues with the remaining
                                    # steps afterward.
                                    attempts_left = 2
                                    while attempts_left:
                                        try:
                                            steps[step_index]()
                                            break
                                        except BaseException as exc:
                                            if interruption is None:
                                                interruption = exc
                                            attempts_left -= 1
                                    step_index += 1
                                if interruption is not None:
                                    adoption_interruption = interruption
                if detached_queue is not None:
                    close_queue = getattr(
                        interpreter, "_close_detached_output_queue", None
                    )
                    if callable(close_queue):
                        close_queue(detached_queue)

            if adoption_interruption is not None:
                raise adoption_interruption

            if stale_reason is not None:
                if stale_reason == "symlink":
                    reject_symlink()
                elif stale_reason == "reserved":
                    interpreter.display_message(
                        "> That conversation is being written by another process. "
                        "Refreshing the list..."
                    )
                else:
                    action = "moved or renamed" if stale_reason == "moved" else "changed"
                    interpreter.display_message(
                        f"> That conversation was {action} while it was being loaded. "
                        "Refreshing the list..."
                    )
                continue

            break
        except FileNotFoundError:
            if file_load_complete:
                raise
            interpreter.display_message(
                "> That conversation was moved or renamed. Refreshing the list..."
            )

    # Start the chat
    interpreter.chat()


def open_folder(path):
    if platform.system() == "Windows":
        os.startfile(path)
    elif platform.system() == "Darwin":
        subprocess.run(["open", path])
    else:
        # Assuming it's Linux
        subprocess.run(["xdg-open", path])
