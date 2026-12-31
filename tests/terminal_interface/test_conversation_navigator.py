import errno
import json
import os
import stat
import sys
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter import OpenInterpreter
from interpreter.terminal_interface.conversation_navigator import (
    conversation_navigator,
    open_folder,
)
from tests.helpers import ObservingRLock


def test_conversation_navigator_missing_dir(tmp_path, capsys):
    """conversation_navigator prints a notice when the conversations directory is missing."""
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
    )
    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(tmp_path / "missing"),
    ):
        conversation_navigator(interpreter)
    assert "No conversations found" in capsys.readouterr().out


def test_conversation_navigator_loads_selected_conversation(tmp_path):
    """Selecting a saved conversation loads its messages and resumes chat."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    messages = [{"role": "user", "type": "message", "content": "hi"}]
    (conv_dir / "test_chat__2024.json").write_text(json.dumps(messages))

    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ):
        with mock.patch(
            "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
            return_value={"name": "test chat... (2024)"},
        ):
            with mock.patch(
                "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
            ):
                conversation_navigator(interpreter)

    assert interpreter.messages == messages
    interpreter.chat.assert_called_once()


def test_conversation_navigator_loads_renamed_selection_after_refresh(tmp_path):
    """A selection renamed before open explains the change and refreshes the menu."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    old_path = conv_dir / "old_chat__2024.json"
    new_path = conv_dir / "new_chat__2024.json"
    messages = [{"role": "user", "type": "message", "content": "renamed"}]
    old_path.write_text(json.dumps(messages))

    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    calls = {"n": 0}

    def prompt(_questions):
        calls["n"] += 1
        if calls["n"] == 1:
            old_path.rename(new_path)
            return {"name": "old chat... (2024)"}
        return {"name": "new chat... (2024)"}

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=prompt,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert calls["n"] == 2
    assert any(
        "moved or renamed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    assert interpreter.messages == messages
    assert interpreter.conversation_filename == new_path.name
    interpreter.chat.assert_called_once()


def test_conversation_navigator_waits_for_the_conversation_lock(tmp_path):
    """Selecting a conversation must not interleave with a rename.

    A rename checks `conversation_filename` and moves the file under
    `_conversation_lock`. A load that replaced the conversation between those
    steps would hand the old file's new name to the conversation just loaded,
    so the next save would overwrite the one the user left.
    """
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    messages = [{"role": "user", "type": "message", "content": "hi"}]
    (conv_dir / "test_chat__2024.json").write_text(json.dumps(messages))
    lock = ObservingRLock()

    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=lock,
    )

    holding = threading.Event()
    release = threading.Event()

    def hold_the_lock():
        with lock:
            holding.set()
            assert release.wait(5)

    def run_worker(result, target, *args):
        try:
            result.set_result(target(*args))
        except BaseException as exc:
            result.set_exception(exc)

    holder_result = Future()
    navigator_result = Future()
    holder = threading.Thread(
        target=run_worker, args=(holder_result, hold_the_lock)
    )
    navigator = threading.Thread(
        target=run_worker,
        args=(navigator_result, conversation_navigator, interpreter),
    )

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "test chat... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        try:
            holder.start()
            assert holding.wait(5)
            navigator.start()
            # Observe the navigator's attempt to acquire the held lock instead
            # of relying on a timing-based join timeout.
            assert lock.attempted.wait(5)
            assert holding.is_set()
            # The load takes the same lock, so it cannot land before the rename.
            assert navigator.is_alive()
            assert interpreter.messages == []
            assert interpreter.conversation_filename is None
            interpreter.chat.assert_not_called()
        finally:
            release.set()
        holder.join(5)
        navigator.join(5)

    assert not holder.is_alive()
    assert not navigator.is_alive()
    holder_result.result(timeout=5)
    navigator_result.result(timeout=5)
    assert interpreter.messages == messages
    interpreter.chat.assert_called_once()


def test_open_folder_linux():
    """open_folder on Linux invokes xdg-open with the folder path."""
    with mock.patch("platform.system", return_value="Linux"):
        with mock.patch("subprocess.run") as run:
            open_folder("/tmp/test")
    run.assert_called_once_with(["xdg-open", "/tmp/test"])


def test_open_folder_darwin():
    """open_folder on macOS invokes open with the folder path."""
    with mock.patch("platform.system", return_value="Darwin"):
        with mock.patch("subprocess.run") as run:
            open_folder("/tmp/test")
    run.assert_called_once_with(["open", "/tmp/test"])


def test_open_folder_windows():
    """open_folder on Windows uses os.startfile to open the folder."""
    with mock.patch("platform.system", return_value="Windows"):
        with mock.patch(
            "interpreter.terminal_interface.conversation_navigator.os.startfile",
            create=True,
        ) as startfile:
            open_folder("C:\\conversations")
    startfile.assert_called_once_with("C:\\conversations")


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows denies replacing a file that is open, so this race cannot be simulated",
)
def test_conversation_navigator_records_the_identity_of_the_file_it_read(tmp_path):
    """A regular file that replaces the selection during the read causes a refresh."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "test_chat__2024.json"
    messages = [{"role": "user", "type": "message", "content": "hi"}]
    path.write_text(json.dumps(messages))

    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    prompts = iter([{"name": "test chat... (2024)"}, None])
    real_load = json.load

    def load_then_replace(handle):
        loaded = real_load(handle)
        decoy = conv_dir / "decoy.tmp"
        decoy.write_text(json.dumps([{"role": "user", "content": "theirs"}]))
        os.replace(decoy, path)
        return loaded

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.json.load",
        side_effect=load_then_replace,
    ):
        conversation_navigator(interpreter)

    interpreter.chat.assert_not_called()
    assert interpreter.messages == []
    assert any(
        "changed after it was listed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_conversation_navigator_handles_exit_folder_and_unknown_choice(tmp_path):
    """The menu loop handles exit, opening the folder, and a stale unknown choice."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    (conv_dir / "test_chat__2024.json").write_text("[]")
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value=None,
    ):
        conversation_navigator(interpreter)
    interpreter.chat.assert_not_called()

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "Open Folder →"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.open_folder"
    ) as open_folder:
        conversation_navigator(interpreter)
    open_folder.assert_called_once_with(str(conv_dir))

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=[{"name": "ghost choice"}, None],
    ):
        conversation_navigator(interpreter)
    assert any(
        "conversation list changed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_conversation_navigator_skips_entries_renamed_during_sort(tmp_path):
    """A file disappearing between listdir and getmtime is skipped instead of exiting."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    gone = conv_dir / "gone__2024.json"
    kept = conv_dir / "kept__2024.json"
    gone.write_text("[]", encoding="utf-8")
    messages = [{"role": "user", "type": "message", "content": "kept"}]
    kept.write_text(json.dumps(messages), encoding="utf-8")
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    real_lstat = os.lstat
    disappeared = {"raised": False}

    def lstat_with_race(path):
        if path == str(gone) and not disappeared["raised"]:
            disappeared["raised"] = True
            gone.unlink()
            raise FileNotFoundError(path)
        return real_lstat(path)

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "kept... (2024)"},
    ) as prompt, mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.lstat",
        side_effect=lstat_with_race,
    ):
        conversation_navigator(interpreter)

    assert disappeared["raised"]
    choices = prompt.call_args.args[0][0].choices
    assert "kept... (2024)" in choices
    assert "gone... (2024)" not in choices
    assert interpreter.messages == messages
    interpreter.chat.assert_called_once()


def test_conversation_navigator_uses_configured_history_path(tmp_path):
    """--conversations lists and loads from the interpreter's configured directory."""
    configured = tmp_path / "configured"
    default = tmp_path / "default"
    configured.mkdir()
    default.mkdir()
    messages = [{"role": "user", "type": "message", "content": "custom"}]
    (configured / "custom__2024.json").write_text(json.dumps(messages))
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_history_path=str(configured),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(default),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "custom... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert interpreter.messages == messages
    assert interpreter.conversation_filename == "custom__2024.json"
    interpreter.chat.assert_called_once()


def test_conversation_navigator_refreshes_when_opened_file_changed(tmp_path):
    """A same-named replacement opened after the menu listing is rejected."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "test_chat__2024.json"
    path.write_text(json.dumps([{"role": "user", "content": "mine"}]))
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    calls = {"n": 0}

    def prompt(_questions):
        calls["n"] += 1
        if calls["n"] == 1:
            decoy = conv_dir / "decoy.tmp"
            decoy.write_text(json.dumps([{"role": "user", "content": "theirs"}]))
            os.replace(decoy, path)
            return {"name": "test chat... (2024)"}
        return None

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=prompt,
    ):
        conversation_navigator(interpreter)

    assert calls["n"] == 2
    assert interpreter.messages == []
    interpreter.chat.assert_not_called()
    assert any(
        "changed after it was listed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_conversation_navigator_waits_out_reserved_selection(tmp_path):
    """A selection reserved by an in-progress export is not adopted mid-publication."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    messages = [{"role": "user", "type": "message", "content": "hi"}]
    path.write_text(json.dumps(messages))
    sentinel = str(path) + ".reserve"
    interpreter = _navigator_interpreter()
    interpreter._conversation_reservation_path = lambda candidate: candidate + ".reserve"
    prompts = iter([{"name": "chat... (2024)"}, {"name": "chat... (2024)"}])
    calls = {"n": 0}

    def prompt(_questions):
        calls["n"] += 1
        if calls["n"] == 1:
            open(sentinel, "w", encoding="utf-8").close()
        else:
            os.unlink(sentinel)
        return next(prompts)

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=prompt,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert calls["n"] == 2
    assert interpreter.messages == messages
    assert any(
        "being written" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_called_once()


def test_conversation_navigator_rechecks_sentinel_after_stale_cleanup(tmp_path):
    """Stale cleanup that returns True cannot hide a successor's new sentinel."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "hi"}])
    )
    sentinel = str(path) + ".reserve"
    open(sentinel, "w", encoding="utf-8").close()
    interpreter = _navigator_interpreter()
    interpreter._conversation_reservation_path = (
        lambda candidate: candidate + ".reserve"
    )

    def replace_stale_with_live_reservation(candidate):
        os.unlink(candidate)
        open(candidate, "w", encoding="utf-8").close()
        return True

    interpreter._clear_stale_reservation = mock.Mock(
        side_effect=replace_stale_with_live_reservation
    )
    prompts = iter([{"name": "chat... (2024)"}, None])

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    interpreter._clear_stale_reservation.assert_called_once_with(sentinel)
    assert interpreter.messages == []
    assert any(
        "being written" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_not_called()


def test_conversation_navigator_rechecks_entry_after_stale_reservation_cleanup(
    tmp_path,
):
    """A replacement published during stale cleanup is not adopted as old history."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}])
    )
    sentinel = str(path) + ".reserve"
    open(sentinel, "w", encoding="utf-8").close()
    interpreter = _navigator_interpreter()
    interpreter._conversation_reservation_path = (
        lambda candidate: candidate + ".reserve"
    )

    def publish_during_cleanup(candidate):
        decoy = conv_dir / "decoy.tmp"
        decoy.write_text(
            json.dumps([{"role": "user", "type": "message", "content": "new"}])
        )
        os.replace(decoy, path)
        os.unlink(candidate)
        return True

    interpreter._clear_stale_reservation = mock.Mock(
        side_effect=publish_during_cleanup
    )
    prompts = iter([{"name": "chat... (2024)"}, None])

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    interpreter._clear_stale_reservation.assert_called_once_with(sentinel)
    assert interpreter.messages == []
    assert any(
        "changed while it was being loaded" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_not_called()


def test_conversation_navigator_omits_symlink_entry(tmp_path):
    """A symlinked conversation is not offered as a selectable menu entry."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    target = conv_dir / "real__2024.json"
    target.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "hi"}])
    )
    link = conv_dir / "link__2024.json"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    shown = []

    def prompt(questions):
        shown.extend(questions[0].choices)
        return None

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=prompt,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert "link... (2024)" not in shown
    assert "real... (2024)" in shown
    assert interpreter.messages == []
    interpreter.chat.assert_not_called()


def test_conversation_navigator_keeps_selected_directory_after_cwd_change(
    tmp_path, monkeypatch
):
    """Resuming a relative history path records the absolute directory it opened."""
    history = tmp_path / "history"
    other = tmp_path / "other"
    history.mkdir()
    other.mkdir()
    path = history / "chat__2024.json"
    messages = [{"role": "user", "type": "message", "content": "saved"}]
    path.write_text(json.dumps(messages))
    monkeypatch.chdir(tmp_path)
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_history_path="history",
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    real_load = json.load

    def load_then_change_cwd(handle):
        loaded = real_load(handle)
        monkeypatch.chdir(other)
        return loaded

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "chat... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.json.load",
        side_effect=load_then_change_cwd,
    ):
        conversation_navigator(interpreter)

    assert interpreter.messages == messages
    assert interpreter.conversation_history_path == str(history.resolve())
    assert interpreter.conversation_filename == path.name
    stat = os.stat(path)
    assert interpreter._conversation_file_identity == (stat.st_dev, stat.st_ino)
    interpreter.chat.assert_called_once()


def test_conversation_navigator_rejects_a_symlink_swapped_after_listing(tmp_path):
    """O_NOFOLLOW rejects a symlink swapped in after the menu listed the file."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    target = conv_dir / "real__2024.json"
    target.write_text(json.dumps([{"role": "user", "type": "message", "content": "hi"}]))
    path = conv_dir / "test_chat__2024.json"
    path.write_text(json.dumps([{"role": "user", "type": "message", "content": "old"}]))
    try:
        path.unlink()
        path.symlink_to(target)
        path.unlink()
        path.write_text(
            json.dumps([{"role": "user", "type": "message", "content": "old"}])
        )
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    prompts = {"n": 0}
    shown = []

    def prompt(questions):
        prompts["n"] += 1
        if prompts["n"] == 1:
            shown.extend(questions[0].choices)
            path.unlink()
            path.symlink_to(target)
            return {"name": "test chat... (2024)"}
        return None

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=prompt,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert prompts["n"] == 2
    assert "real... (2024)" in shown
    assert interpreter.messages == []
    interpreter.chat.assert_not_called()
    assert any(
        "symbolic link" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_conversation_navigator_nofollow_after_initial_symlink_check(tmp_path):
    """Opening after the explicit symlink check still passes O_NOFOLLOW."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "test_chat__2024.json"
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}])
    )
    try:
        probe = conv_dir / "symlink_probe"
        probe.symlink_to(path)
        probe.unlink()
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")

    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    prompts = {"n": 0}
    real_islink = os.path.islink
    real_open = os.open
    swapped = {"done": False}
    opened_flags = []

    target = conv_dir / "moved__2024.json"

    def swap_after_islink(path_arg):
        result = real_islink(path_arg)
        if not swapped["done"] and os.path.abspath(str(path_arg)) == os.path.abspath(
            str(path)
        ):
            swapped["done"] = True
            # Preserve the listed inode so a matching opened identity cannot
            # make this race pass without rejecting the symlink entry itself.
            path.rename(target)
            path.symlink_to(target)
            return False
        return result

    def track_open(path_arg, flags, *args, **kwargs):
        opened_flags.append(flags)
        return real_open(path_arg, flags, *args, **kwargs)

    def prompt(_questions):
        prompts["n"] += 1
        if prompts["n"] == 1:
            return {"name": "test chat... (2024)"}
        return None

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=prompt,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.open",
        side_effect=track_open,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.path.islink",
        side_effect=swap_after_islink,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert swapped["done"] is True
    assert opened_flags
    if hasattr(os, "O_NONBLOCK"):
        assert all(flags & os.O_NONBLOCK for flags in opened_flags)
    if hasattr(os, "O_NOFOLLOW"):
        assert all(flags & os.O_NOFOLLOW for flags in opened_flags)
    assert prompts["n"] == 2
    assert interpreter.messages == []
    interpreter.chat.assert_not_called()
    assert any(
        "symbolic link" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


@pytest.mark.linux_ci
def test_conversation_navigator_refreshes_nonregular_selection(tmp_path):
    """A selected non-regular entry closes its descriptor and refreshes the menu."""
    import stat

    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "folder__2024.json"
    path.write_text("[]", encoding="utf-8")
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    prompts = {"n": 0}
    opened = []
    closed = []
    real_open = os.open
    real_close = os.close

    def tracked_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd

    def tracked_close(fd):
        closed.append(fd)
        return real_close(fd)

    def prompt(_questions):
        prompts["n"] += 1
        if prompts["n"] == 1:
            return {"name": "folder... (2024)"}
        return None

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=prompt,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.fstat",
        return_value=SimpleNamespace(st_mode=stat.S_IFDIR),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.open",
        side_effect=tracked_open,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.close",
        side_effect=tracked_close,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.fdopen"
    ) as fdopen, mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert prompts["n"] == 2
    fdopen.assert_not_called()
    assert opened and all(fd in closed for fd in opened)
    interpreter.chat.assert_not_called()
    assert any(
        "not a regular file" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_conversation_navigator_closes_fd_when_fstat_rejected(tmp_path):
    """A descriptor is closed when fstat fails before the file is wrapped."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "broken__2024.json"
    path.write_text("[]", encoding="utf-8")
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    opened = []
    closed = []
    real_open = os.open
    real_close = os.close

    def tracked_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd

    def tracked_close(fd):
        closed.append(fd)
        return real_close(fd)

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "broken... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.open",
        side_effect=tracked_open,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.close",
        side_effect=tracked_close,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.fstat",
        side_effect=OSError("cannot stat descriptor"),
    ):
        with pytest.raises(OSError, match="cannot stat descriptor"):
            conversation_navigator(interpreter)

    assert opened and all(fd in closed for fd in opened)
    interpreter.chat.assert_not_called()


def test_conversation_navigator_closes_fd_when_fdopen_rejected(tmp_path):
    """A descriptor is closed when os.fdopen rejects the selected regular file."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "broken__2024.json"
    path.write_text("[]", encoding="utf-8")
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    opened = []
    closed = []
    real_open = os.open
    real_close = os.close

    def tracked_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd

    def tracked_close(fd):
        closed.append(fd)
        return real_close(fd)

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "broken... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.open",
        side_effect=tracked_open,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.close",
        side_effect=tracked_close,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.fdopen",
        side_effect=OSError("cannot wrap descriptor"),
    ):
        with pytest.raises(OSError, match="cannot wrap descriptor"):
            conversation_navigator(interpreter)

    assert opened and all(fd in closed for fd in opened)
    interpreter.chat.assert_not_called()


@pytest.mark.linux_ci
def test_conversation_navigator_skips_fifo_entries(tmp_path):
    """A FIFO is omitted from the menu instead of blocking the conversation list."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    fifo = conv_dir / "pipe__2024.json"
    try:
        os.mkfifo(fifo)
    except (AttributeError, NotImplementedError) as exc:
        pytest.skip(f"FIFO creation unavailable on this platform: {exc}")
    except OSError as exc:
        if exc.errno not in {
            errno.EPERM,
            errno.ENOSYS,
            getattr(errno, "EOPNOTSUPP", errno.ENOSYS),
        }:
            raise
        pytest.skip(f"FIFO creation unsupported by this filesystem: {exc}")
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    shown = []

    def prompt(questions):
        shown.extend(questions[0].choices)
        return None

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=prompt,
    ):
        conversation_navigator(interpreter)

    assert "pipe... (2024)" not in shown
    interpreter.chat.assert_not_called()


@pytest.mark.linux_ci
def test_conversation_navigator_opens_selected_history_nonblocking(tmp_path):
    """Selected history files are opened with O_NONBLOCK so a swapped FIFO cannot hang."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    path.write_text(json.dumps([{"role": "user", "type": "message", "content": "hi"}]))
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    prompts = {"n": 0}
    flags_seen = []
    real_open = os.open

    def tracked_open(selected_path, flags, *args, **kwargs):
        flags_seen.append(flags)
        return real_open(selected_path, flags, *args, **kwargs)

    def prompt(_questions):
        prompts["n"] += 1
        if prompts["n"] == 1:
            return {"name": "chat... (2024)"}
        return None

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=prompt,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.open",
        side_effect=tracked_open,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert flags_seen
    assert all(flags & os.O_NONBLOCK for flags in flags_seen)


def test_conversation_navigator_keeps_resolved_directory_across_symlink_repoint(tmp_path):
    """Retargeting the history symlink during the read must not move the adopted directory."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    messages = [{"role": "user", "type": "message", "content": "from first"}]
    path = first / "chat__2024.json"
    path.write_text(json.dumps(messages))
    link = tmp_path / "history"
    try:
        link.symlink_to(first, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable on this platform: {exc}")
    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_history_path=str(link),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )
    real_load = json.load

    def load_then_repoint(handle):
        loaded = real_load(handle)
        link.unlink()
        link.symlink_to(second, target_is_directory=True)
        return loaded

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "chat... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.json.load",
        side_effect=load_then_repoint,
    ):
        conversation_navigator(interpreter)

    assert interpreter.messages == messages
    assert interpreter.conversation_history_path == str(first.resolve())
    stat_result = path.stat()
    assert interpreter._conversation_file_identity == (
        stat_result.st_dev,
        stat_result.st_ino,
    )
    interpreter.chat.assert_called_once()



def _navigator_interpreter():
    """Build the minimal interpreter double used by navigator loading tests."""
    return SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_lock=threading.RLock(),
    )


def test_conversation_navigator_propagates_unexpected_open_error(tmp_path):
    """An unexpected open failure is re-raised instead of being treated as a missing file."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    (conv_dir / "chat__2024.json").write_text(
        json.dumps([{"role": "user", "type": "message", "content": "hi"}])
    )
    interpreter = _navigator_interpreter()

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "chat... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.open",
        side_effect=PermissionError(errno.EACCES, "denied"),
    ):
        with pytest.raises(PermissionError):
            conversation_navigator(interpreter)


def test_conversation_navigator_rejects_symlink_swap_at_open(tmp_path):
    """An ELOOP from O_NOFOLLOW rejects the symlink and refreshes the list."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    (conv_dir / "chat__2024.json").write_text(
        json.dumps([{"role": "user", "type": "message", "content": "hi"}])
    )
    interpreter = _navigator_interpreter()
    prompts = iter([{"name": "chat... (2024)"}, None])

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.open",
        side_effect=OSError(errno.ELOOP, "too many links"),
    ):
        conversation_navigator(interpreter)

    assert any(
        "symbolic link" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_not_called()


@pytest.mark.parametrize("replacement", ["symlink", "different-file"])
def test_conversation_navigator_rechecks_listed_entry_after_open(tmp_path, replacement):
    """Replacing the opened path before post-open lstat is rejected before parsing."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    path.write_text(json.dumps([{"role": "user", "type": "message", "content": "hi"}]))
    interpreter = _navigator_interpreter()
    prompts = iter([{"name": "chat... (2024)"}, None])
    real_lstat = os.lstat
    real_open = os.open
    armed = {"value": False}

    def arm_after_open(candidate, *args, **kwargs):
        fd = real_open(candidate, *args, **kwargs)
        if candidate == str(path):
            armed["value"] = True
        return fd

    def fake_lstat(candidate):
        if candidate == str(path) and armed["value"]:
            actual = real_lstat(candidate)
            if replacement == "symlink":
                return SimpleNamespace(
                    st_mode=stat.S_IFLNK,
                    st_dev=0,
                    st_ino=0,
                    st_mtime=actual.st_mtime,
                )
            return SimpleNamespace(
                st_mode=actual.st_mode,
                st_dev=actual.st_dev + 1,
                st_ino=actual.st_ino,
                st_mtime=actual.st_mtime,
            )
        return real_lstat(candidate)

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.open",
        side_effect=arm_after_open,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.os.lstat",
        side_effect=fake_lstat,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.json.load"
    ) as load_json, mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    load_json.assert_not_called()
    assert any(
        "Refreshing the list..." in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_not_called()


def test_conversation_navigator_rejects_symlink_inserted_during_read(tmp_path):
    """A symlink substituted while the JSON is read is rejected before adoption."""
    if os.name == "nt":
        pytest.skip("POSIX allows replacing an open file; Windows denies it")
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    other = tmp_path / "other.json"
    path.write_text(json.dumps([{"role": "user", "type": "message", "content": "hi"}]))
    other.write_text("[]")
    interpreter = _navigator_interpreter()
    prompts = iter([{"name": "chat... (2024)"}, None])
    real_load = json.load
    probe = conv_dir / "symlink-probe"
    try:
        probe.symlink_to(other)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")
    probe.unlink()

    def load_then_symlink(handle):
        loaded = real_load(handle)
        path.unlink()
        path.symlink_to(other)
        return loaded

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.json.load",
        side_effect=load_then_symlink,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert any(
        "symbolic link" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_not_called()


def test_conversation_navigator_refreshes_when_file_vanishes_during_read(tmp_path):
    """A FileNotFoundError during reading refreshes the menu instead of adopting stale data."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    (conv_dir / "chat__2024.json").write_text(
        json.dumps([{"role": "user", "type": "message", "content": "hi"}])
    )
    interpreter = _navigator_interpreter()
    prompts = iter([{"name": "chat... (2024)"}, None])

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.json.load",
        side_effect=FileNotFoundError("vanished"),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert any(
        "moved or renamed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_not_called()

def test_conversation_navigator_refreshes_when_file_removed_after_read(tmp_path):
    """A rename after the open handle was read must refresh, not adopt the old name."""
    if os.name == "nt":
        pytest.skip("Windows refuses to unlink a file while the read handle is open")
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "hi"}])
    )
    interpreter = _navigator_interpreter()
    prompts = iter([{"name": "chat... (2024)"}, None])
    real_load = json.load

    def load_then_unlink(handle):
        loaded = real_load(handle)
        path.unlink()
        return loaded

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.json.load",
        side_effect=load_then_unlink,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert any(
        "moved or renamed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_not_called()


@pytest.mark.skipif(
    os.name == "nt",
    reason=r"Win32 resolves missing\.. lexically instead of rejecting traversal",
)
def test_conversation_navigator_rejects_non_traversable_history_path(tmp_path, capsys):
    """A history spelling traversable only after lexical normalization is rejected."""
    conv_dir = tmp_path / "history"
    conv_dir.mkdir()
    (conv_dir / "chat__2024.json").write_text("[]")
    configured = f"{conv_dir}{os.sep}missing{os.sep}.."
    interpreter = _navigator_interpreter()

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=configured,
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt"
    ) as prompt:
        conversation_navigator(interpreter)

    prompt.assert_not_called()
    interpreter.chat.assert_not_called()
    assert "No conversations found" in capsys.readouterr().out


def test_conversation_navigator_refreshes_when_file_changes_during_render(tmp_path):
    """A rename during message rendering refreshes the menu and loads the new name."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    renamed = conv_dir / "renamed__2024.json"
    messages = [{"role": "user", "type": "message", "content": "hi"}]
    path.write_text(json.dumps(messages))
    interpreter = _navigator_interpreter()
    prompts = iter([{"name": "chat... (2024)"}, {"name": "renamed... (2024)"}])
    rename_attempted = False

    def rename_during_render(_messages):
        nonlocal rename_attempted
        if not rename_attempted:
            rename_attempted = True
            os.replace(path, renamed)

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation",
        side_effect=rename_during_render,
    ):
        conversation_navigator(interpreter)

    assert any(
        "moved or renamed while it was being loaded" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    assert interpreter.messages == messages
    assert interpreter.conversation_filename == renamed.name
    interpreter.chat.assert_called_once()


def test_conversation_navigator_invalidates_pending_runs_on_adoption(tmp_path):
    """Adopting a conversation invalidates prepared runs under its locks."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    messages = [{"role": "user", "type": "message", "content": "hi"}]
    (conv_dir / "chat__2024.json").write_text(json.dumps(messages))
    interpreter = _navigator_interpreter()
    conversation_lock = ObservingRLock()
    interpreter._conversation_lock = conversation_lock
    terminal_lock = ObservingRLock()
    lock_checks = []

    def invalidate():
        lock_checks.append(
            (
                conversation_lock._owner == threading.get_ident(),
                terminal_lock._owner == threading.get_ident(),
            )
        )

    terminal = SimpleNamespace(
        _run_lock=terminal_lock,
        invalidate_conversation_runs=mock.Mock(side_effect=invalidate),
    )
    interpreter.computer = SimpleNamespace(terminal=terminal)

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "chat... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert lock_checks == [(True, True)]
    assert interpreter.messages == messages


def test_conversation_navigator_rejects_symlink_swapped_during_render(tmp_path):
    """A path replaced by a symlink before adoption is rejected as such."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    path.write_text(json.dumps([{"role": "user", "type": "message", "content": "hi"}]))
    other = tmp_path / "target.json"
    other.write_text(json.dumps([{"role": "user", "type": "message", "content": "bad"}]))
    probe = tmp_path / "probe-link.json"
    try:
        probe.symlink_to(other)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")
    else:
        probe.unlink()
    interpreter = _navigator_interpreter()
    prompts = iter([{"name": "chat... (2024)"}, None])
    swapped = False

    def swap_during_render(_messages):
        nonlocal swapped
        if not swapped:
            swapped = True
            path.unlink()
            path.symlink_to(other)

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation",
        side_effect=swap_during_render,
    ):
        conversation_navigator(interpreter)

    assert any(
        "symbolic link" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_not_called()


def test_conversation_navigator_rejects_replaced_file_during_render(tmp_path):
    """A selected regular file replaced by another inode is not adopted."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "chat__2024.json"
    path.write_text(json.dumps([{"role": "user", "type": "message", "content": "hi"}]))
    replacement = conv_dir / "replacement.json"
    replacement.write_text(json.dumps([{"role": "user", "type": "message", "content": "new"}]))
    interpreter = _navigator_interpreter()
    prompts = iter([{"name": "chat... (2024)"}, None])
    swapped = False

    def swap_during_render(_messages):
        nonlocal swapped
        if not swapped:
            swapped = True
            os.replace(replacement, path)

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation",
        side_effect=swap_during_render,
    ):
        conversation_navigator(interpreter)

    assert any(
        "changed while it was being loaded" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    interpreter.chat.assert_not_called()


def test_conversation_navigator_restores_state_when_windows_dacl_read_fails(
    tmp_path, monkeypatch
):
    """Failed adoption restores state and preserves prepared runs before propagating."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    (conv_dir / "new__2024.json").write_text(
        json.dumps([{"role": "user", "type": "message", "content": "new"}]),
        encoding="utf-8",
    )
    old_dir = conv_dir
    old_path = old_dir / "old.json"
    old_path.write_text("[]", encoding="utf-8")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    previous_messages = [
        {"role": "user", "type": "message", "content": "old"}
    ]
    interpreter.messages = previous_messages
    interpreter.conversation_history_path = str(old_dir)
    interpreter._conversation_filename = old_path.name
    old_identity = interpreter._conversation_file_identity_at(str(old_path))
    interpreter._conversation_file_identity = old_identity
    interpreter._conversation_source_efs_encrypted = False
    interpreter._conversation_source_windows_dacl = "old-dacl"
    owner = object()
    lifecycle = object()
    interpreter._conversation_owner = owner
    interpreter._conversation_lifecycle = lifecycle
    interpreter.responding = True

    def reject_snapshot(_path):
        raise OSError("dacl denied")

    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot", reject_snapshot
    )
    invalidate = mock.Mock()
    monkeypatch.setattr(
        interpreter.computer.terminal,
        "invalidate_conversation_runs",
        invalidate,
        raising=False,
    )
    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "new... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        with pytest.raises(OSError, match="dacl denied"):
            conversation_navigator(interpreter)

    assert interpreter.messages is previous_messages
    assert interpreter.conversation_history_path == str(old_dir)
    assert interpreter.conversation_filename == old_path.name
    assert interpreter._conversation_file_identity == old_identity
    assert interpreter._conversation_source_windows_dacl == "old-dacl"
    assert interpreter._conversation_source_efs_encrypted is False
    assert interpreter._conversation_owner is owner
    assert interpreter._conversation_lifecycle is lifecycle
    assert interpreter.responding is True
    invalidate.assert_not_called()


def test_conversation_navigator_rolls_back_when_interrupted_after_setting_state(
    tmp_path, monkeypatch
):
    """An interrupt after the filename setter updates state restores the prior conversation."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    (conv_dir / "new__2024.json").write_text(
        json.dumps([{"role": "user", "type": "message", "content": "new"}]),
        encoding="utf-8",
    )
    old_dir = conv_dir
    old_path = old_dir / "old.json"
    old_path.write_text("[]", encoding="utf-8")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    previous_messages = [{"role": "user", "type": "message", "content": "old"}]
    interpreter.messages = previous_messages
    interpreter.conversation_history_path = str(old_dir)
    interpreter._conversation_filename = old_path.name
    old_identity = interpreter._conversation_file_identity_at(str(old_path))
    interpreter._conversation_file_identity = old_identity
    interpreter._conversation_source_efs_encrypted = False
    interpreter._conversation_source_windows_dacl = "old-dacl"
    interpreter._conversation_source_windows_label = "old-label"
    interpreter._conversation_source_selinux_label = "old-selinux"
    interpreter._conversation_source_windows_policy_unknown = False
    owner = object()
    lifecycle = object()
    interpreter._conversation_owner = owner
    interpreter._conversation_lifecycle = lifecycle
    interpreter.responding = True
    real_setter = interpreter._set_conversation_filename

    def interrupt_after_set(*args, **kwargs):
        real_setter(*args, **kwargs)
        raise KeyboardInterrupt("interrupted during adoption")

    monkeypatch.setattr(
        interpreter, "_set_conversation_filename", interrupt_after_set
    )
    invalidate = mock.Mock()
    monkeypatch.setattr(
        interpreter.computer.terminal,
        "invalidate_conversation_runs",
        invalidate,
        raising=False,
    )
    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "new... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        with pytest.raises(KeyboardInterrupt, match="interrupted during adoption"):
            conversation_navigator(interpreter)

    assert interpreter.messages is previous_messages
    assert interpreter.conversation_history_path == str(old_dir)
    assert interpreter.conversation_filename == old_path.name
    assert interpreter._conversation_file_identity == old_identity
    assert interpreter._conversation_source_efs_encrypted is False
    assert interpreter._conversation_source_windows_dacl == "old-dacl"
    assert interpreter._conversation_source_windows_label == "old-label"
    assert interpreter._conversation_source_selinux_label == "old-selinux"
    assert interpreter._conversation_source_windows_policy_unknown is False
    assert interpreter._conversation_owner is owner
    assert interpreter._conversation_lifecycle is lifecycle
    assert interpreter.responding is True
    invalidate.assert_not_called()


@pytest.mark.parametrize("interrupted_step", ["invalidate", "reset"])
def test_conversation_navigator_completes_cleanup_when_interrupted_after_commit(
    tmp_path, monkeypatch, interrupted_step
):
    """Post-commit invalidation and lifecycle reset survive a KeyboardInterrupt."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    messages = [{"role": "user", "type": "message", "content": "new"}]
    (conv_dir / "new__2024.json").write_text(json.dumps(messages), encoding="utf-8")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    old_dir = conv_dir
    old_path = old_dir / "old.json"
    old_path.write_text("[]", encoding="utf-8")
    interpreter.messages = [{"role": "user", "type": "message", "content": "old"}]
    interpreter.conversation_history_path = str(old_dir)
    interpreter._conversation_filename = old_path.name
    interpreter._conversation_file_identity = interpreter._conversation_file_identity_at(
        str(old_path)
    )
    owner = object()
    previous_lifecycle = object()
    interpreter._conversation_owner = owner
    interpreter._conversation_lifecycle = previous_lifecycle
    interpreter.responding = True
    conversation_lock = ObservingRLock()
    terminal_lock = ObservingRLock()
    interpreter._conversation_lock = conversation_lock
    interpreter.computer.terminal._run_lock = terminal_lock
    lock_observations = []
    invalidate_calls = []
    reset_calls = []
    detached_queue = object()
    closed_queues = []

    def invalidate():
        lock_observations.append(
            (
                conversation_lock._owner == threading.get_ident(),
                terminal_lock._owner == threading.get_ident(),
            )
        )
        invalidate_calls.append(True)
        if interrupted_step == "invalidate" and len(invalidate_calls) == 1:
            raise KeyboardInterrupt("invalidate interrupted")

    def reset_lifecycle(previous):
        lock_observations.append(
            (
                conversation_lock._owner == threading.get_ident(),
                terminal_lock._owner == threading.get_ident(),
            )
        )
        reset_calls.append(previous)
        if interrupted_step == "reset" and len(reset_calls) == 1:
            raise KeyboardInterrupt("reset interrupted")
        return detached_queue

    monkeypatch.setattr(
        interpreter.computer.terminal,
        "invalidate_conversation_runs",
        invalidate,
        raising=False,
    )
    monkeypatch.setattr(interpreter, "_conversation_reset_locked", reset_lifecycle)
    monkeypatch.setattr(
        interpreter,
        "_close_detached_output_queue",
        lambda queue: closed_queues.append(queue),
        raising=False,
    )

    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "new... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        with pytest.raises(KeyboardInterrupt, match=f"{interrupted_step} interrupted"):
            conversation_navigator(interpreter)

    assert interpreter.messages == messages
    assert interpreter.conversation_history_path == str(conv_dir)
    assert interpreter.conversation_filename == "new__2024.json"
    assert interpreter._conversation_owner is None
    assert interpreter._conversation_lifecycle is not previous_lifecycle
    assert interpreter.responding is False
    assert lock_observations == [(True, True)] * 3
    assert len(invalidate_calls) == (2 if interrupted_step == "invalidate" else 1)
    assert reset_calls == [previous_lifecycle, previous_lifecycle][
        : 2 if interrupted_step == "reset" else 1
    ]
    assert closed_queues == [detached_queue]


@pytest.mark.parametrize(
    "failing_steps,error_type",
    [
        ("invalidate", OSError),
        ("reset", OSError),
        ("both", OSError),
        ("invalidate", FileNotFoundError),
        ("reset", FileNotFoundError),
    ],
)
def test_conversation_navigator_bounds_persistent_cleanup_failure(
    tmp_path, monkeypatch, failing_steps, error_type
):
    """Persistent cleanup failures retry once, finish remaining steps, and raise the first error."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    messages = [{"role": "user", "type": "message", "content": "new"}]
    (conv_dir / "new__2024.json").write_text(json.dumps(messages), encoding="utf-8")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    old_dir = conv_dir
    old_path = old_dir / "old.json"
    old_path.write_text("[]", encoding="utf-8")
    interpreter.messages = [{"role": "user", "type": "message", "content": "old"}]
    interpreter.conversation_history_path = str(old_dir)
    interpreter._conversation_filename = old_path.name
    interpreter._conversation_file_identity = interpreter._conversation_file_identity_at(
        str(old_path)
    )
    previous_lifecycle = object()
    interpreter._conversation_owner = object()
    interpreter._conversation_lifecycle = previous_lifecycle
    interpreter.responding = True
    interpreter._conversation_lock = ObservingRLock()
    interpreter.computer.terminal._run_lock = ObservingRLock()
    invalidate_calls = []
    reset_calls = []
    detached_queue = object()
    closed_queues = []
    fail_invalidate = failing_steps in ("invalidate", "both")
    fail_reset = failing_steps in ("reset", "both")

    def invalidate():
        invalidate_calls.append(True)
        if fail_invalidate:
            raise error_type("invalidate failed")

    def reset_lifecycle(previous):
        reset_calls.append(previous)
        if fail_reset:
            raise error_type("reset failed")
        return detached_queue

    monkeypatch.setattr(
        interpreter.computer.terminal,
        "invalidate_conversation_runs",
        invalidate,
        raising=False,
    )
    monkeypatch.setattr(interpreter, "_conversation_reset_locked", reset_lifecycle)
    monkeypatch.setattr(
        interpreter,
        "_close_detached_output_queue",
        lambda queue: closed_queues.append(queue),
        raising=False,
    )

    expected_error = "invalidate failed" if fail_invalidate else "reset failed"
    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "new... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        with pytest.raises(error_type, match=expected_error):
            conversation_navigator(interpreter)

    assert interpreter.messages == messages
    assert interpreter.conversation_history_path == str(conv_dir)
    assert interpreter.conversation_filename == "new__2024.json"
    assert interpreter._conversation_owner is None
    assert interpreter._conversation_lifecycle is not previous_lifecycle
    assert interpreter.responding is False
    assert len(invalidate_calls) == (2 if fail_invalidate else 1)
    assert len(reset_calls) == (2 if fail_reset else 1)
    assert closed_queues == ([] if fail_reset else [detached_queue])


def test_conversation_navigator_records_captured_policy_on_adoption(
    tmp_path, monkeypatch
):
    """Adoption stores the policy captured while the selected source still exists."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    (conv_dir / "chat__2024.json").write_text(
        json.dumps([{"role": "user", "type": "message", "content": "hi"}])
    )
    interpreter = _navigator_interpreter()
    monkeypatch.setattr(
        "interpreter.core.core._capture_conversation_security_policy",
        lambda _path: (False, "navigator-dacl", "navigator-label", False),
    )
    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "chat... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert interpreter.conversation_filename == "chat__2024.json"
    assert interpreter._conversation_source_windows_dacl == "navigator-dacl"
    assert interpreter._conversation_source_windows_label == "navigator-label"
    assert interpreter._conversation_source_windows_policy_unknown is False


def test_conversation_navigator_refreshes_when_source_vanishes_before_capture(
    tmp_path, monkeypatch
):
    """A source missing at policy capture time refreshes instead of being adopted."""
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    selected = conv_dir / "chat__2024.json"
    selected.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "hi"}])
    )
    moved = tmp_path / "moved.json"
    interpreter = _navigator_interpreter()
    prompts = iter([{"name": "chat... (2024)"}, None])

    def move_before_capture(path):
        os.replace(path, moved)
        raise FileNotFoundError(path)

    monkeypatch.setattr(
        "interpreter.core.core._capture_conversation_security_policy",
        move_before_capture,
    )
    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        side_effect=lambda _questions: next(prompts),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(interpreter)

    assert interpreter.conversation_filename is None
    assert any(
        "moved or renamed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
