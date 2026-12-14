import json
import os
import sys
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter.terminal_interface.conversation_navigator import (
    conversation_navigator,
    open_folder,
)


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
        _conversation_title_upgraded=False,
        _conversation_lock=threading.RLock(),
    )
    seen = {}

    def capture_chat():
        seen["upgraded"] = interpreter._conversation_title_upgraded

    interpreter.chat = mock.Mock(side_effect=capture_chat)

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
    # A resumed conversation already has a name; auto-titling must not rename it.
    assert seen["upgraded"] is True


def test_conversation_navigator_waits_for_the_conversation_lock(tmp_path):
    """Selecting a conversation must not interleave with an auto-title rename.

    The title upgrade checks `conversation_filename` and moves the file under
    `_conversation_lock`. A load that replaced the conversation between those
    steps would hand the old file's new name to the conversation just loaded,
    so the next save would overwrite the one the user left.
    """
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    messages = [{"role": "user", "type": "message", "content": "hi"}]
    (conv_dir / "test_chat__2024.json").write_text(json.dumps(messages))
    lock = threading.RLock()

    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_title_upgraded=False,
        _conversation_lock=lock,
    )

    holding = threading.Event()
    release = threading.Event()

    def hold_the_lock():
        with lock:
            holding.set()
            assert release.wait(5)

    holder = threading.Thread(target=hold_the_lock)
    navigator = threading.Thread(target=conversation_navigator, args=(interpreter,))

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
            navigator.join(timeout=0.3)
            # The load takes the same lock, so it cannot land before the rename.
            assert navigator.is_alive()
        finally:
            release.set()
        holder.join(5)
        navigator.join(5)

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
    """Identity must come from the opened handle, not the path after loading.

    Another process can replace the JSON while it is being read. Taking the
    identity from the path afterwards would record the replacement file, and
    the next save would then write over the conversation that just landed
    there.

    Windows refuses to replace a file that is still open, so the swap in the
    middle of the read cannot happen there and the test is skipped; the
    handle-derived identity is exercised by the normal load test instead.
    """
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = conv_dir / "test_chat__2024.json"
    messages = [{"role": "user", "type": "message", "content": "hi"}]
    path.write_text(json.dumps(messages))
    read_stat = os.stat(path)

    interpreter = SimpleNamespace(
        display_message=mock.Mock(),
        messages=[],
        chat=mock.Mock(),
        conversation_filename=None,
        _conversation_title_upgraded=False,
        _conversation_lock=threading.RLock(),
    )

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
    ):
        with mock.patch(
            "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
            return_value={"name": "test chat... (2024)"},
        ):
            with mock.patch(
                "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
            ):
                with mock.patch(
                    "interpreter.terminal_interface.conversation_navigator.json.load",
                    side_effect=load_then_replace,
                ):
                    conversation_navigator(interpreter)

    current = os.stat(path)
    assert interpreter._conversation_file_identity == (
        read_stat.st_dev,
        read_stat.st_ino,
    )
    assert interpreter._conversation_file_identity != (
        current.st_dev,
        current.st_ino,
    )
