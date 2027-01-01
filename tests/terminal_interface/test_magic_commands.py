import errno
import json
import os
import stat
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import sys
from concurrent.futures import Future

from interpreter import OpenInterpreter
from interpreter.terminal_interface import magic_commands
from tests.helpers import ObservingRLock, TEST_LLM_MODEL


def _interpreter(**kwargs):
    """Build a SimpleNamespace interpreter stub, overriding defaults with kwargs."""
    base = {
        "messages": [],
        "system_message": "sys",
        "verbose": False,
        "debug": False,
        "auto_run": True,
        "llm": SimpleNamespace(model=TEST_LLM_MODEL),
        "display_message": mock.Mock(),
        "reset": mock.Mock(),
        # Conversation loads, saves, and `%rename` share this lock.
        "_conversation_lock": threading.RLock(),
    }
    base.update(kwargs)
    return SimpleNamespace(**base)


def _export_stub(**overrides):
    """Build a save-message stub with the reservation and adoption hooks it probes."""
    base = {
        "messages": [{"role": "user", "type": "message", "content": "saved"}],
        "display_message": mock.Mock(),
        "_conversation_lock": threading.RLock(),
        "_reservation_file_content": lambda _path: None,
        "_reserve_conversation_path": lambda path: f"{path}.reserve",
        "_adopt_exported_conversation_identity": mock.Mock(),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_handle_undo_removes_messages_after_last_user():
    """%undo drops the last user turn and every message after it."""
    interpreter = _interpreter(
        messages=[
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "reply2"},
        ]
    )
    magic_commands.handle_undo(interpreter, "")
    assert interpreter.messages == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply1"},
    ]


def test_handle_undo_noop_on_empty_messages():
    """%undo leaves an empty message list unchanged."""
    interpreter = _interpreter(messages=[])
    magic_commands.handle_undo(interpreter, "")
    assert interpreter.messages == []


def test_handle_reset_calls_reset():
    """%reset delegates to interpreter.reset()."""
    interpreter = _interpreter()
    magic_commands.handle_reset(interpreter, "")
    interpreter.reset.assert_called_once()


def _chat_one_turn(interpreter, message):
    """Run one non-display turn with the LLM stubbed out, so the autosave runs."""
    with mock.patch.object(interpreter, "_respond_and_store", return_value=iter([])):
        interpreter.chat(message=message, display=False)


def test_handle_reset_starts_a_new_conversation_file(tmp_path):
    """%reset must drop conversation_filename along with the messages.

    The autosave only picks a new name when the filename is falsy, so a stale
    one makes the next turn reopen the previous conversation's file in "w"
    mode and destroy it.
    """
    interpreter = OpenInterpreter(
        conversation_history_path=str(tmp_path), offline=True
    )
    interpreter.conversation_history = True

    _chat_one_turn(interpreter, "first conversation about apples")
    first_filename = interpreter.conversation_filename

    magic_commands.handle_reset(interpreter, "")
    assert interpreter.conversation_filename is None

    _chat_one_turn(interpreter, "second conversation about pears")

    assert interpreter.conversation_filename != first_filename
    with open(tmp_path / first_filename) as f:
        assert json.load(f)[0]["content"] == "first conversation about apples"


def test_handle_load_message_starts_a_new_conversation_file(tmp_path):
    """%load_message must drop conversation_filename with the messages it replaces.

    The loaded messages are a different conversation, so keeping the old name
    would autosave them over the conversation that was open.
    """
    interpreter = OpenInterpreter(
        conversation_history_path=str(tmp_path), offline=True
    )
    interpreter.conversation_history = True

    _chat_one_turn(interpreter, "first conversation about apples")
    first_filename = interpreter.conversation_filename

    loaded = tmp_path / "loaded.json"
    with open(loaded, "w") as f:
        json.dump([{"role": "user", "type": "message", "content": "loaded talk"}], f)
    magic_commands.handle_load_message(interpreter, str(loaded))
    assert interpreter.conversation_filename is None

    _chat_one_turn(interpreter, "more about the loaded talk")

    assert interpreter.conversation_filename != first_filename
    with open(tmp_path / first_filename) as f:
        assert json.load(f)[0]["content"] == "first conversation about apples"


def test_handle_load_message_waits_for_a_rename(tmp_path):
    """%load_message must not hand the old file's new name to the loaded conversation.

    A rename checks `conversation_filename` and moves the file while holding
    `_conversation_lock`. If a load could replace the conversation between
    that check and the move, the loaded messages would inherit the renamed
    file and the next save would overwrite the conversation the user just left.
    """
    interpreter = OpenInterpreter(
        conversation_history_path=str(tmp_path), conversation_history=False
    )
    interpreter.conversation_history = True
    interpreter.offline = False
    interpreter.display_message = mock.Mock()
    observing_lock = ObservingRLock()
    interpreter._conversation_lock = observing_lock
    filename = "untitled__January_01_2025_12-00-00.json"
    final_path = tmp_path / filename
    final_path.write_text("[]", encoding="utf-8")
    interpreter.conversation_filename = filename
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "First"},
        {"role": "assistant", "type": "message", "content": "One"},
        {"role": "user", "type": "message", "content": "Second"},
    ]

    loaded_messages = [{"role": "user", "type": "message", "content": "loaded talk"}]
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps(loaded_messages), encoding="utf-8")

    replace_started = threading.Event()
    allow_replace = threading.Event()
    real_replace = os.replace

    def blocking_replace(src, dst, *args, **kwargs):
        # The rename has already confirmed the file belongs to this
        # conversation; hold it here so a load can try to interleave.
        replace_started.set()
        assert allow_replace.wait(5)
        return real_replace(src, dst, *args, **kwargs)

    rename_done = Future()
    load_done = Future()

    def run_rename():
        try:
            rename_done.set_result(
                interpreter.rename_conversation_file_from_llm_title(
                    manual_title="Fresh title"
                )
            )
        except BaseException as exc:
            rename_done.set_exception(exc)

    def run_load():
        try:
            magic_commands.handle_load_message(interpreter, str(loaded))
            load_done.set_result(None)
        except BaseException as exc:
            load_done.set_exception(exc)

    rename = threading.Thread(target=run_rename)
    load = threading.Thread(target=run_load)

    with mock.patch("interpreter.core.core.os.replace", side_effect=blocking_replace):
        try:
            rename.start()
            assert replace_started.wait(5)
            load.start()
            # Observe the load's attempted acquisition instead of a timeout.
            assert observing_lock.attempted.wait(5)
            # The load takes the same lock, so it cannot land before the rename.
            assert load.is_alive()
        finally:
            allow_replace.set()
        rename.join(5)
        load.join(5)

    rename_done.result(timeout=1)
    load_done.result(timeout=1)
    assert not rename.is_alive()
    assert not load.is_alive()
    renamed_path = tmp_path / "Fresh_title__January_01_2025_12-00-00.json"
    assert renamed_path.is_file()
    assert not final_path.exists()
    assert interpreter.messages == loaded_messages
    assert interpreter.conversation_filename is None


def test_handle_load_message_resets_async_lifecycle_and_closes_queue(tmp_path):
    """%load_message revokes async approvals and settles the old output queue."""
    import asyncio

    janus = pytest.importorskip("janus")

    from interpreter.core.async_core import AsyncInterpreter

    async def scenario():
        interpreter = AsyncInterpreter()
        old_lifecycle = interpreter._conversation_lifecycle
        old_queue = janus.Queue()
        interpreter.output_queue = old_queue
        interpreter._approval_lifecycle = old_lifecycle
        interpreter._confirmation_lifecycle = old_lifecycle
        interpreter._approval_owner = object()
        interpreter._confirmation_owner = object()
        interpreter._approval_granted = True
        interpreter._approval_event.clear()
        interpreter.pending_confirmation = "run code"
        interpreter.pending_confirmation_digest = "digest"
        closed = []
        close_queue = interpreter._close_detached_output_queue

        def observe_close(queue):
            closed.append(queue)
            close_queue(queue)

        interpreter._close_detached_output_queue = observe_close
        loaded = tmp_path / "loaded.json"
        loaded.write_text(
            json.dumps([{"role": "user", "type": "message", "content": "loaded"}]),
            encoding="utf-8",
        )

        magic_commands.handle_load_message(interpreter, str(loaded))

        assert interpreter._conversation_lifecycle is not old_lifecycle
        assert interpreter._approval_granted is False
        assert interpreter._approval_owner is None
        assert interpreter._approval_event.is_set()
        assert interpreter.pending_confirmation is None
        assert interpreter.pending_confirmation_digest is None
        assert interpreter.output_queue is not old_queue
        assert closed == [old_queue]
        await asyncio.sleep(0)

    asyncio.run(scenario())


def test_handle_verbose_toggles_flag():
    """%verbose true/false toggles interpreter.verbose."""
    interpreter = _interpreter(verbose=False)
    magic_commands.handle_verbose(interpreter, "true")
    assert interpreter.verbose is True
    magic_commands.handle_verbose(interpreter, "false")
    assert interpreter.verbose is False


def test_handle_auto_run_toggles_flag():
    """%auto_run true enables interpreter.auto_run."""
    interpreter = _interpreter(auto_run=False)
    magic_commands.handle_auto_run(interpreter, "true")
    assert interpreter.auto_run is True


def test_handle_save_and_load_message_round_trip(tmp_path):
    """Saved messages can be reloaded from disk with %save_message and %load_message."""
    interpreter = _interpreter(messages=[{"role": "user", "content": "saved"}])
    path = tmp_path / "msgs.json"
    magic_commands.handle_save_message(interpreter, str(path))
    interpreter.messages = []
    magic_commands.handle_load_message(interpreter, str(path))
    assert interpreter.messages == [{"role": "user", "content": "saved"}]


def test_get_downloads_path_uses_home_on_posix(monkeypatch, tmp_path):
    """Non-Windows path uses expanduser('~')/Downloads and creates the folder."""
    monkeypatch.setattr(magic_commands.os, "name", "posix")
    monkeypatch.setattr(
        magic_commands.os.path,
        "expanduser",
        lambda path: str(tmp_path) if path == "~" else path,
    )
    downloads = magic_commands.get_downloads_path()
    assert downloads == str(tmp_path / "Downloads")
    assert (tmp_path / "Downloads").exists()


@pytest.mark.windows_ci
def test_get_downloads_path_windows(monkeypatch, tmp_path):
    """On Windows, get_downloads_path uses USERPROFILE/Downloads and creates the folder."""
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    downloads = magic_commands.get_downloads_path()
    assert downloads == str(tmp_path / "Downloads")


def test_handle_count_tokens_displays_estimate(capsys):
    """%tokens displays a token estimate for the current conversation."""
    interpreter = _interpreter(messages=[{"role": "user", "type": "message", "content": "hi"}])
    with mock.patch(
        "interpreter.terminal_interface.magic_commands.count_messages_tokens",
        return_value=(10, 0.001),
    ):
        magic_commands.handle_count_tokens(interpreter, "")
    interpreter.display_message.assert_called()
    assert "Tokens sent" in interpreter.display_message.call_args[0][0]


def test_handle_count_tokens_with_prompt():
    """%tokens with an argument includes that prompt in the next-request total."""
    interpreter = _interpreter(messages=[{"role": "user", "type": "message", "content": "hi"}])
    with mock.patch(
        "interpreter.terminal_interface.magic_commands.count_messages_tokens",
        side_effect=[(10, 0.001), (5, 0.0005)],
    ):
        magic_commands.handle_count_tokens(interpreter, "extra prompt")
    text = interpreter.display_message.call_args[0][0]
    assert "Total tokens for next request" in text


def test_handle_help_lists_commands():
    """%help output lists available magic commands such as %undo and %jupyter."""
    interpreter = _interpreter()
    magic_commands.handle_help(interpreter, "")
    text = interpreter.display_message.call_args[0][0]
    assert "%undo" in text
    assert "%jupyter" in text


def test_handle_reset_displays_confirmation():
    """%reset shows a confirmation message after clearing the session."""
    interpreter = _interpreter()
    magic_commands.handle_reset(interpreter, "")
    interpreter.reset.assert_called_once()
    assert "Reset Done" in interpreter.display_message.call_args[0][0]


def test_handle_undo_shows_function_call_preview():
    """%undo after a function call removes the block and reports the removal."""
    interpreter = _interpreter(
        messages=[
            {"role": "user", "content": "run it"},
            {"role": "assistant", "function_call": {"name": "execute"}},
        ]
    )
    magic_commands.handle_undo(interpreter, "")
    assert interpreter.messages == []
    interpreter.display_message.assert_called_with("**Removed codeblock**")


def test_handle_verbose_unknown_argument():
    """%verbose with an invalid argument shows an unknown-argument error."""
    interpreter = _interpreter()
    magic_commands.handle_verbose(interpreter, "maybe")
    assert "Unknown argument" in interpreter.display_message.call_args[0][0]


def test_handle_debug_toggles_flag():
    """%debug true/false toggles interpreter.debug."""
    interpreter = _interpreter(debug=False)
    magic_commands.handle_debug(interpreter, "true")
    assert interpreter.debug is True
    magic_commands.handle_debug(interpreter, "false")
    assert interpreter.debug is False


def test_default_handle_shows_help():
    """Unknown magic commands trigger default_handle, which warns and shows help."""
    interpreter = _interpreter()
    magic_commands.default_handle(interpreter, "")
    calls = [c[0][0] for c in interpreter.display_message.call_args_list]
    assert any("Unknown command" in c for c in calls)
    assert any("Available Commands" in c for c in calls)


def test_handle_info_delegates_to_system_info():
    """%info delegates to system_info with the interpreter instance."""
    interpreter = _interpreter()
    with mock.patch("interpreter.terminal_interface.magic_commands.system_info") as info:
        magic_commands.handle_info(interpreter, "")
    info.assert_called_once_with(interpreter)


def test_handle_save_message_adds_json_extension(tmp_path):
    """%save_message appends .json when the path has no extension."""
    interpreter = _interpreter(messages=[{"role": "user", "content": "x"}])
    path = tmp_path / "out"
    magic_commands.handle_save_message(interpreter, str(path))
    assert path.with_suffix(".json").exists()


def test_handle_magic_command_runs_shell():
    """%% prefix runs the remainder as a shell command via computer.run."""
    interpreter = _interpreter()
    interpreter.computer = SimpleNamespace(run=mock.Mock())
    magic_commands.handle_magic_command(interpreter, "%% ls -la")
    interpreter.computer.run.assert_called_once_with(
        "shell", "ls -la", stream=False, display=True
    )


def test_handle_magic_command_debug_redirects_to_verbose():
    """%debug is deprecated and redirects to handle_verbose after a short delay."""
    interpreter = _interpreter(verbose=False)
    with mock.patch.object(magic_commands.time, "sleep") as sleep:
        with mock.patch.object(magic_commands, "handle_verbose") as handle_verbose:
            magic_commands.handle_magic_command(interpreter, "%debug true")
    sleep.assert_called_once_with(1.5)
    handle_verbose.assert_called_once_with(interpreter, "true")


def test_handle_magic_command_splits_on_tab_whitespace():
    """A tab between %rename and its title is command whitespace, not title text."""
    interpreter = _interpreter()
    with mock.patch.object(
        magic_commands, "handle_rename_conversation"
    ) as handle_rename:
        magic_commands.handle_magic_command(interpreter, "%rename\tMy title")
    handle_rename.assert_called_once_with(interpreter, "My title")


def test_handle_magic_command_unknown_invokes_default():
    """Unrecognized % commands fall through to default_handle."""
    interpreter = _interpreter()
    with mock.patch.object(magic_commands, "default_handle") as default_handle:
        magic_commands.handle_magic_command(interpreter, "%nope")
    default_handle.assert_called_once_with(interpreter, "")


def test_markdown_export_empty_messages(capsys):
    """%markdown with no messages prints a no-messages-to-export notice."""
    interpreter = _interpreter(messages=[])
    magic_commands.markdown(interpreter, "")
    assert "No messages to export" in capsys.readouterr().out


def test_markdown_export_delegates(tmp_path):
    """%markdown with a path delegates to export_to_markdown."""
    interpreter = _interpreter(
        messages=[{"role": "user", "content": "hi"}],
        conversation_filename="chat.json",
    )
    export_path = str(tmp_path / "out.md")
    with mock.patch(
        "interpreter.terminal_interface.magic_commands.export_to_markdown"
    ) as export:
        magic_commands.markdown(interpreter, export_path)
    export.assert_called_once_with(interpreter.messages, export_path)


def test_jupyter_exports_notebook(tmp_path):
    """%jupyter builds a notebook from messages and writes it to Downloads."""
    import types

    interpreter = _interpreter(
        messages=[
            {"role": "user", "type": "message", "content": "question"},
            {"role": "assistant", "type": "code", "format": "python", "content": "print(1)"},
        ]
    )
    captured = {}

    v4_module = types.ModuleType("nbformat.v4")
    v4_module.new_markdown_cell = lambda content: {"cell_type": "markdown", "source": content}
    v4_module.new_code_cell = lambda content: mock.Mock(metadata={}, source=content)
    v4_module.new_notebook = lambda: captured.setdefault("nb", {"cells": []})

    nbformat_module = types.ModuleType("nbformat")
    nbformat_module.write = mock.Mock()
    nbformat_module.v4 = v4_module

    with mock.patch.object(
        magic_commands, "install_and_import", return_value=nbformat_module
    ):
        with mock.patch.object(
            magic_commands, "get_downloads_path", return_value=str(tmp_path)
        ):
            with mock.patch.dict(
                "sys.modules",
                {"nbformat": nbformat_module, "nbformat.v4": v4_module},
            ):
                magic_commands.jupyter(interpreter, "")

    cells = captured["nb"]["cells"]
    assert len(cells) == 2
    assert cells[0]["source"].startswith("> question")
    assert cells[1].metadata == {"language": "python"}
    nbformat_module.write.assert_called_once()
    interpreter.display_message.assert_called()


def test_install_and_import_returns_existing_module():
    """Already-imported packages are returned without calling pip."""
    fake = object()
    with mock.patch.dict("sys.modules", {"already_there": fake}):
        result = magic_commands.install_and_import("already_there")
    assert result is fake


def test_install_and_import_installs_via_pip_then_imports():
    """Missing packages are pip-installed, then re-imported and returned."""
    fake = object()
    with mock.patch(
        "builtins.__import__",
        side_effect=[ImportError("missing"), fake],
    ):
        with mock.patch.object(
            magic_commands.subprocess, "check_call"
        ) as check_call:
            result = magic_commands.install_and_import("somedummy")

    check_call.assert_called_once_with(
        [sys.executable, "-m", "pip", "install", "somedummy"],
        stdout=magic_commands.subprocess.DEVNULL,
        stderr=magic_commands.subprocess.DEVNULL,
    )
    assert result is fake


_real_import = __import__


def _missing_somedummy(name, *args, **kwargs):
    """Pretend only `somedummy` is missing; delegate anything else for real.

    Blanket-mocking `builtins.__import__` also breaks imports made by test
    and measurement machinery running inside the mocked window (notably
    coverage's tracer on 3.14, which under-reported the new `if` in #261),
    so the fake fails just the package under test.
    """
    if name == "somedummy":
        raise ImportError("missing")
    return _real_import(name, *args, **kwargs)


def test_install_and_import_pip_failure_returns_none():
    """When pip fails and pip3 also fails, install_and_import returns None.

    Regression test for #250: the failure paths previously left `module`
    unbound, so the finally block raised UnboundLocalError.
    """
    with mock.patch("builtins.__import__", side_effect=_missing_somedummy):
        with mock.patch.object(
            magic_commands.subprocess,
            "check_call",
            side_effect=[
                magic_commands.subprocess.CalledProcessError(1, "pip"),
                magic_commands.subprocess.CalledProcessError(1, "pip3"),
            ],
        ):
            result = magic_commands.install_and_import("somedummy")

    assert result is None


def test_install_and_import_pip3_success_imports():
    """When pip fails but pip3 succeeds, the package is imported and returned.

    Regression test for #250: the pip3-success path previously never called
    __import__ again, leaving `module` unbound and raising UnboundLocalError
    from the finally block.
    """
    fake = object()
    calls = {"count": 0}

    def _import_once_missing(name, *args, **kwargs):
        """Fail the first `somedummy` import, return the fake after install."""
        if name == "somedummy":
            calls["count"] += 1
            if calls["count"] == 1:
                raise ImportError("missing")
            return fake
        return _real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=_import_once_missing):
        with mock.patch.object(
            magic_commands.subprocess,
            "check_call",
            side_effect=[
                magic_commands.subprocess.CalledProcessError(1, "pip"),
                None,
            ],
        ) as check_call:
            result = magic_commands.install_and_import("somedummy")

    assert check_call.call_count == 2
    check_call.assert_called_with(
        [sys.executable, "-m", "pip3", "install", "somedummy"],
        stdout=magic_commands.subprocess.DEVNULL,
        stderr=magic_commands.subprocess.DEVNULL,
    )
    assert result is fake


def test_handle_undo_previews_removed_message_content():
    """%undo prints a preview of each removed message's content."""
    interpreter = _interpreter(
        messages=[
            {"role": "user", "content": "first"},
            {"role": "user", "content": "run it"},
            {"role": "assistant", "content": "this is the reply"},
        ]
    )
    magic_commands.handle_undo(interpreter, "")
    assert interpreter.messages == [{"role": "user", "content": "first"}]
    # One preview per removed message, in order.
    assert interpreter.display_message.call_count == 2
    previews = [c[0][0] for c in interpreter.display_message.call_args_list]
    assert "run it" in previews[0]
    assert "this is the reply" in previews[1]


def test_handle_verbose_truncates_inline_images(capsys):
    """%verbose truncates non-path inline image content before printing."""
    interpreter = _interpreter(
        messages=[
            {
                "role": "user",
                "type": "image",
                "format": "base64",
                "content": "A" * 100,
            }
        ]
    )
    magic_commands.handle_verbose(interpreter, "true")
    assert interpreter.verbose is True
    printed = capsys.readouterr().out
    assert "..." in printed
    assert "A" * 100 not in printed  # the inline content was truncated


def test_handle_debug_truncates_inline_images(capsys):
    """%debug truncates non-path inline image content before printing."""
    interpreter = _interpreter(
        messages=[
            {
                "role": "user",
                "type": "image",
                "format": "data-url",
                "content": "B" * 100,
            }
        ]
    )
    magic_commands.handle_debug(interpreter, "true")
    assert interpreter.debug is True
    printed = capsys.readouterr().out
    assert "..." in printed
    assert "B" * 100 not in printed  # the inline content was truncated


def test_markdown_default_path_uses_downloads(monkeypatch, tmp_path):
    """%markdown without a path exports to Downloads using conversation name."""
    interpreter = _interpreter(
        messages=[{"role": "user", "content": "hi"}],
        conversation_filename="chat.json",
    )
    monkeypatch.setattr(
        magic_commands, "get_downloads_path", lambda: str(tmp_path)
    )
    with mock.patch(
        "interpreter.terminal_interface.magic_commands.export_to_markdown"
    ) as export:
        magic_commands.markdown(interpreter, "")

    export.assert_called_once_with(
        interpreter.messages, f"{tmp_path}/chat.md"
    )


def test_markdown_without_conversation_filename_asks_for_path(monkeypatch, capsys):
    """%markdown with no path and no conversation file asks for a path.

    conversation_filename is None until the autosave has run (history off, or
    messages just loaded or reset). It must not raise: #333 now catches
    magic-command exceptions at the CLI boundary, but %markdown's explicit
    message is still better UX than a TypeError.
    """
    interpreter = _interpreter(
        messages=[{"role": "user", "content": "hi"}],
        conversation_filename=None,
    )
    monkeypatch.setattr(magic_commands, "get_downloads_path", lambda: "/downloads")
    with mock.patch(
        "interpreter.terminal_interface.magic_commands.export_to_markdown"
    ) as export:
        magic_commands.handle_magic_command(interpreter, "%markdown")

    export.assert_not_called()
    assert "Pass a path: %markdown" in capsys.readouterr().out


def test_jupyter_handles_assistant_markdown_and_default_language(tmp_path):
    """%jupyter renders assistant messages as markdown and defaults code
    cells without a format to python."""
    import types

    interpreter = _interpreter(
        messages=[
            {"role": "assistant", "type": "message", "content": "assistant note"},
            {"role": "assistant", "type": "code", "content": "print(2)"},
        ]
    )
    captured = {}

    v4_module = types.ModuleType("nbformat.v4")
    v4_module.new_markdown_cell = lambda content: {
        "cell_type": "markdown",
        "source": content,
    }
    v4_module.new_code_cell = lambda content: mock.Mock(metadata={}, source=content)
    v4_module.new_notebook = lambda: captured.setdefault("nb", {"cells": []})

    nbformat_module = types.ModuleType("nbformat")
    nbformat_module.write = mock.Mock()
    nbformat_module.v4 = v4_module

    with mock.patch.object(
        magic_commands, "install_and_import", return_value=nbformat_module
    ):
        with mock.patch.object(
            magic_commands, "get_downloads_path", return_value=str(tmp_path)
        ):
            with mock.patch.dict(
                "sys.modules",
                {"nbformat": nbformat_module, "nbformat.v4": v4_module},
            ):
                magic_commands.jupyter(interpreter, "")

    cells = captured["nb"]["cells"]
    assert cells[0] == {"cell_type": "markdown", "source": "assistant note"}
    assert cells[1].metadata == {"language": "python"}


def test_handle_rename_conversation_routes_manual_and_generated_titles():
    """%rename passes a title through, or asks the model for a full-transcript title."""
    interpreter = _interpreter(
        rename_conversation_file_from_llm_title=mock.Mock()
    )

    magic_commands.handle_rename_conversation(interpreter, " My title ")
    interpreter.rename_conversation_file_from_llm_title.assert_called_once_with(
        manual_title="My title"
    )

    interpreter.rename_conversation_file_from_llm_title.reset_mock()
    magic_commands.handle_rename_conversation(interpreter, "   ")
    interpreter.rename_conversation_file_from_llm_title.assert_called_once_with(
        use_full_transcript=True
    )


@pytest.mark.parametrize(
    "arguments, expected_kwargs",
    [
        ("", {"use_full_transcript": True}),
        (" My title ", {"manual_title": "My title"}),
    ],
)
def test_handle_rename_conversation_survives_a_keyboard_interrupt(
    arguments, expected_kwargs
):
    """Ctrl-C during title generation returns to the prompt, not exits.

    %rename may wait on a model request; the magic-command handler catches
    only Exception, so without this boundary KeyboardInterrupt would tear
    down the terminal session and terminate the computer.
    """
    interpreter = _interpreter(
        rename_conversation_file_from_llm_title=mock.Mock(
            side_effect=KeyboardInterrupt
        )
    )

    magic_commands.handle_rename_conversation(interpreter, arguments)

    interpreter.rename_conversation_file_from_llm_title.assert_called_once_with(
        **expected_kwargs
    )
    interpreter.display_message.assert_called_once_with("> Rename cancelled.")


def test_handle_rename_conversation_does_not_cancel_after_commit():
    """An interrupt after this invocation committed the rename is not a cancel."""

    def commit_then_interrupt(**_kwargs):
        state = magic_commands._conversation_rename_state.get()
        state["committed"] = True
        raise KeyboardInterrupt

    interpreter = _interpreter()
    interpreter.rename_conversation_file_from_llm_title = mock.Mock(
        side_effect=commit_then_interrupt
    )

    magic_commands.handle_rename_conversation(interpreter, "My title")

    interpreter.display_message.assert_not_called()


def test_handle_rename_conversation_honors_exception_rename_committed():
    """An interrupt carrying rename_committed=True is not reported as cancelled."""

    def committed_then_interrupt(**_kwargs):
        exc = KeyboardInterrupt()
        exc.rename_committed = True
        raise exc

    interpreter = _interpreter()
    interpreter.rename_conversation_file_from_llm_title = mock.Mock(
        side_effect=committed_then_interrupt
    )

    magic_commands.handle_rename_conversation(interpreter, "My title")

    interpreter.display_message.assert_not_called()


def test_handle_rename_conversation_survives_interrupt_during_trailing_print(
    monkeypatch,
):
    """Ctrl-C during the cosmetic newline after a rename does not escape %rename."""
    interpreter = _interpreter(
        rename_conversation_file_from_llm_title=mock.Mock()
    )

    def interrupt_print(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.print", interrupt_print)
    magic_commands.handle_rename_conversation(interpreter, "My title")

    interpreter.rename_conversation_file_from_llm_title.assert_called_once_with(
        manual_title="My title"
    )


def test_save_message_participates_in_reservation_protocol(tmp_path):
    """A real interpreter export atomically publishes and releases its reservation."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    path = tmp_path / "export.json"

    magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob("*.reserve")) == []
    assert list(tmp_path.glob(".tmp-*")) == []


def test_save_message_refuses_target_reserved_by_another_writer(tmp_path):
    """%save_message must not write through a live history reservation."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "shared.json"
    path.write_text("original", encoding="utf-8")
    reservation = interpreter._reserve_conversation_path(str(path))
    assert reservation is not None
    try:
        magic_commands.handle_save_message(interpreter, str(path))

        assert path.read_text(encoding="utf-8") == "original"
        assert os.path.exists(reservation)
        assert any(
            "another process" in call.args[0]
            for call in interpreter.display_message.call_args_list
        )
    finally:
        interpreter._release_conversation_reservation(reservation)


def test_save_message_preserves_existing_mode_and_refuses_chmod_failure(tmp_path):
    """Exporting over an existing file keeps its mode and refuses to publish if chmod fails."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "first"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o640)

    magic_commands.handle_save_message(interpreter, str(path))

    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o640
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages

    previous = path.read_text(encoding="utf-8")
    interpreter.messages = [{"role": "user", "type": "message", "content": "second"}]
    with mock.patch.object(
        magic_commands,
        "_apply_staged_mode",
        side_effect=OSError("no chmod"),
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert path.read_text(encoding="utf-8") == previous
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "ACL" in call.args[0] and "not overwriting" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_apply_staged_mode_operates_on_retained_descriptor(tmp_path):
    """POSIX mode changes target the open staged inode even after pathname removal."""
    if os.name == "nt" or not hasattr(os, "fchmod"):
        pytest.skip("POSIX descriptor mode changes apply on Unix hosts")
    path = tmp_path / "staged"
    path.write_text("data", encoding="utf-8")
    fd = os.open(path, os.O_RDWR)
    try:
        path.unlink()
        magic_commands._apply_staged_mode(str(path), 0o640, temp_fd=fd)
        assert stat.S_IMODE(os.fstat(fd).st_mode) == 0o640
    finally:
        os.close(fd)


def test_save_message_ignores_temp_unlink_failure_after_replace_error(tmp_path):
    """A failed atomic replace still clears its reservation when temp cleanup also fails."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    path = tmp_path / "export.json"

    real_unlink = os.unlink

    def fail_temp_unlink(target, *args, **kwargs):
        if os.path.basename(str(target)).startswith(".tmp-"):
            raise OSError("unlink failed")
        return real_unlink(target, *args, **kwargs)

    with mock.patch.object(
        magic_commands.os, "replace", side_effect=OSError("replace failed")
    ), mock.patch.object(magic_commands.os, "unlink", side_effect=fail_temp_unlink):
        with pytest.raises(OSError, match="replace failed"):
            magic_commands.handle_save_message(interpreter, str(path))

    assert not path.exists()
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "Could not remove temporary export file" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_releases_reservation_if_content_read_is_interrupted(tmp_path):
    """Cleanup starts before reservation metadata is read, so Ctrl-C cannot leak it."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    real_reserve = interpreter._reserve_conversation_path
    captured = {}

    def reserve_as_plain_path(path):
        reserved = real_reserve(path)
        captured["reservation"] = str(reserved)
        return str(reserved)

    with mock.patch.object(
        interpreter, "_reserve_conversation_path", side_effect=reserve_as_plain_path
    ), mock.patch.object(
        interpreter, "_reservation_file_content", side_effect=KeyboardInterrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(
                interpreter, str(tmp_path / "export.json")
            )

    assert not os.path.exists(captured["reservation"])


def test_save_message_releases_reservation_if_temp_cleanup_is_interrupted(tmp_path):
    """Ctrl-C while removing a failed temp file still releases the reservation."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    path = tmp_path / "export.json"
    real_unlink = os.unlink

    def interrupt_temp_cleanup(target, *args, **kwargs):
        if os.path.basename(str(target)).startswith(".tmp-"):
            raise KeyboardInterrupt
        return real_unlink(target, *args, **kwargs)

    with mock.patch.object(
        magic_commands.os, "replace", side_effect=OSError("replace failed")
    ), mock.patch.object(
        magic_commands.os, "unlink", side_effect=interrupt_temp_cleanup
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(path))

    assert list(tmp_path.glob("*.reserve")) == []


def test_save_message_retries_interrupted_temp_cleanup_and_preserves_reservation(tmp_path):
    """Ctrl-C during staged cleanup retries the unlink, then propagates the interrupt."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    real_unlink = os.unlink
    temp_unlinks = []

    def interrupt_first_temp_unlink(target, *args, **kwargs):
        if os.path.basename(str(target)).startswith(".tmp-"):
            temp_unlinks.append(target)
            if len(temp_unlinks) == 1:
                raise KeyboardInterrupt
        return real_unlink(target, *args, **kwargs)

    with mock.patch.object(
        magic_commands.os, "replace", side_effect=OSError("replace failed")
    ), mock.patch.object(
        magic_commands.os, "unlink", side_effect=interrupt_first_temp_unlink
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(path))

    assert len(temp_unlinks) == 2
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert path.read_text(encoding="utf-8") == "old"


def test_save_message_tolerates_temp_already_unlinked_during_interrupt(tmp_path):
    """A retry after Ctrl-C accepts a staged file already removed by the first unlink."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    real_unlink = os.unlink
    temp_unlinks = []

    def unlink_then_interrupt(target, *args, **kwargs):
        if os.path.basename(str(target)).startswith(".tmp-"):
            temp_unlinks.append(target)
            real_unlink(target, *args, **kwargs)
            raise KeyboardInterrupt
        return real_unlink(target, *args, **kwargs)

    with mock.patch.object(
        magic_commands.os, "replace", side_effect=OSError("replace failed")
    ), mock.patch.object(
        magic_commands.os, "unlink", side_effect=unlink_then_interrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(path))

    assert len(temp_unlinks) == 2
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert path.read_text(encoding="utf-8") == "old"


def test_save_message_refuses_when_selinux_label_cannot_be_preserved(tmp_path):
    """A failed SELinux label transfer refuses export replacement cleanly."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")

    with mock.patch.object(
        magic_commands,
        "_copy_selinux_export_label",
        side_effect=OSError("SELinux label denied"),
    ), mock.patch.object(magic_commands.os, "replace") as replace:
        magic_commands.handle_save_message(interpreter, str(path))

    replace.assert_not_called()
    assert path.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "permissions or ACL could not be preserved" in call.args[0]
        and "SELinux label denied" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_follows_leaf_symlink_without_replacing_alias(tmp_path):
    """Exporting through a leaf symlink updates its target and keeps the alias."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    target = tmp_path / "target.json"
    target.write_text("old", encoding="utf-8")
    alias = tmp_path / "alias.json"
    try:
        alias.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")

    magic_commands.handle_save_message(interpreter, str(alias))

    assert alias.is_symlink()
    assert json.loads(target.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob("*.reserve")) == []


def test_save_message_pins_symlinked_directory_during_dump(tmp_path):
    """Repointing the export directory during dump cannot move publication."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    link = tmp_path / "out"
    try:
        link.symlink_to(dir_a, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable on this platform: {exc}")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    real_dump = json.dump

    def retarget_during_dump(value, handle, *args, **kwargs):
        link.unlink()
        link.symlink_to(dir_b, target_is_directory=True)
        return real_dump(value, handle, *args, **kwargs)

    with mock.patch.object(
        magic_commands.json, "dump", side_effect=retarget_during_dump
    ):
        magic_commands.handle_save_message(interpreter, str(link / "export.json"))

    assert json.loads((dir_a / "export.json").read_text(encoding="utf-8")) == (
        interpreter.messages
    )
    assert not (dir_b / "export.json").exists()
    assert any(
        os.path.realpath(dir_a / "export.json") in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    assert not any(
        os.path.realpath(link / "export.json") in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    assert list(dir_a.glob("*.reserve")) == []
    assert list(dir_b.glob("*.reserve")) == []


@pytest.mark.skipif(os.name == "nt", reason="directory pinning is POSIX-only")
def test_save_message_aborts_if_reserved_directory_is_replaced_by_symlink(tmp_path):
    """A directory substitution after reservation cannot redirect publication."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    moved = tmp_path / "moved"
    foreign = dir_b / "export.json"
    foreign.write_text("foreign", encoding="utf-8")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    real_reserve = interpreter._reserve_conversation_path

    symlink_setup_errors = []

    def reserve_then_substitute(path):
        reserved = real_reserve(path)
        try:
            dir_a.rename(moved)
            dir_a.symlink_to(dir_b, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            symlink_setup_errors.append(exc)
        return reserved

    with mock.patch.object(
        interpreter,
        "_reserve_conversation_path",
        side_effect=reserve_then_substitute,
    ):
        magic_commands.handle_save_message(
            interpreter, str(dir_a / "export.json")
        )
    if symlink_setup_errors:
        pytest.skip(f"directory symlinks unavailable: {symlink_setup_errors[0]}")

    assert foreign.read_text(encoding="utf-8") == "foreign"
    assert not (moved / "export.json").exists()
    assert not (moved / "export.json.reserve").exists()
    assert not (dir_b / "export.json.reserve").exists()
    assert any(
        "Export directory changed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


@pytest.mark.skipif(os.name == "nt", reason="directory-relative cleanup is POSIX-only")
def test_save_message_cleans_temp_after_export_directory_renamed_during_dump(tmp_path):
    """A renamed export directory does not leave the staged transcript behind."""
    export_dir = tmp_path / "out"
    export_dir.mkdir()
    moved_dir = tmp_path / "moved"
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    real_dump = json.dump

    def rename_directory_during_dump(value, handle, *args, **kwargs):
        export_dir.rename(moved_dir)
        export_dir.mkdir()
        return real_dump(value, handle, *args, **kwargs)

    with mock.patch.object(
        magic_commands.json, "dump", side_effect=rename_directory_during_dump
    ):
        magic_commands.handle_save_message(interpreter, str(export_dir / "export.json"))

    assert list(moved_dir.glob(".tmp-*.tmp")) == []
    assert list(export_dir.glob(".tmp-*.tmp")) == []
    assert list(moved_dir.glob("*.reserve")) == []
    assert list(export_dir.glob("*.reserve")) == []
    assert not (moved_dir / "export.json").exists()
    assert not (export_dir / "export.json").exists()


@pytest.mark.skipif(
    os.name == "nt" or not hasattr(os, "mkfifo"),
    reason="directory pinning and FIFOs are POSIX-only",
)
def test_save_message_rejects_fifo_reservation_without_blocking(tmp_path):
    """A FIFO substituted for the pinned reservation is rejected without blocking."""
    export_dir = tmp_path / "out"
    export_dir.mkdir()
    moved_dir = tmp_path / "moved"
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    real_dump = json.dump
    fifo_path = moved_dir / "export.json.reserve"

    def replace_reservation_during_dump(value, handle, *args, **kwargs):
        export_dir.rename(moved_dir)
        try:
            fifo_path.unlink()
            os.mkfifo(fifo_path)
        except OSError as exc:
            pytest.skip(f"FIFO creation unavailable: {exc}")
        return real_dump(value, handle, *args, **kwargs)

    with mock.patch.object(
        magic_commands.json, "dump", side_effect=replace_reservation_during_dump
    ):
        magic_commands.handle_save_message(interpreter, str(export_dir / "export.json"))

    assert fifo_path.exists()
    assert not (moved_dir / "export.json").exists()
    assert not (export_dir / "export.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="directory pinning is POSIX-only")
def test_save_message_closes_directory_fd_when_confirmation_raises(
    tmp_path, monkeypatch
):
    """A failing export confirmation still closes the pinned directory descriptor."""
    export_dir = tmp_path / "out"
    export_dir.mkdir()
    path = export_dir / "export.json"
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]

    def display(message):
        if "messages json export" in message:
            raise RuntimeError("display failed")

    interpreter.display_message = display
    export_fds = []
    closed_fds = []
    target = os.path.abspath(str(export_dir))
    real_open = os.open
    real_close = os.close

    def record_open(path_arg, flags, *args, **kwargs):
        fd = real_open(path_arg, flags, *args, **kwargs)
        try:
            if os.path.abspath(os.fspath(path_arg)) == target:
                export_fds.append(fd)
        except TypeError:
            pass
        return fd

    def record_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    monkeypatch.setattr(magic_commands.os, "open", record_open)
    monkeypatch.setattr(magic_commands.os, "close", record_close)

    with pytest.raises(RuntimeError, match="display failed"):
        magic_commands.handle_save_message(interpreter, str(path))

    assert export_fds
    assert set(export_fds) <= set(closed_fds)
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(export_dir.glob("*.reserve")) == []


def test_save_message_rejects_leaf_symlink_created_during_dump(tmp_path):
    """A target swapped for a symlink to its backup is not replaced or overwritten."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "messages.json"
    backup = tmp_path / "backup.json"
    real_dump = json.dump
    probe = tmp_path / "symlink-probe"
    try:
        probe.symlink_to(backup)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")
    probe.unlink()
    path.write_text("old", encoding="utf-8")

    def replace_with_symlink(value, handle, *args, **kwargs):
        path.rename(backup)
        path.symlink_to(backup)
        return real_dump(value, handle, *args, **kwargs)

    with mock.patch.object(
        magic_commands.json, "dump", side_effect=replace_with_symlink
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert path.is_symlink()
    assert backup.read_text(encoding="utf-8") == "old"
    assert any(
        "symbolic link" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    assert list(tmp_path.glob("*.reserve")) == []


def test_save_message_refuses_read_only_destination(tmp_path):
    """%save_message must not replace a read-only target on POSIX."""
    if os.name == "nt":
        pytest.skip("POSIX mode bits do not describe read-only targets on Windows")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "readonly.json"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o444)
    real_access = os.access
    real_replace = os.replace

    def deny_target(candidate, mode):
        if os.path.abspath(str(candidate)) == os.path.abspath(str(path)):
            return False
        return real_access(candidate, mode)

    try:
        with mock.patch.object(
            magic_commands.os, "access", side_effect=deny_target
        ), mock.patch.object(
            magic_commands.os, "replace", wraps=real_replace
        ) as replace:
            magic_commands.handle_save_message(interpreter, str(path))

        assert path.read_text(encoding="utf-8") == "old"
        replace.assert_not_called()
        assert any(
            "read-only" in call.args[0]
            for call in interpreter.display_message.call_args_list
        )
        assert list(tmp_path.glob("*.reserve")) == []
        assert list(tmp_path.glob(".tmp-*")) == []
    finally:
        path.chmod(0o644)


def test_save_message_refuses_windows_read_only_destination(tmp_path, monkeypatch):
    """Windows read-only targets are refused before any staged write."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "readonly.json"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o444)
    replace = mock.Mock()

    class WindowsOS:
        name = "nt"

        def __getattr__(self, name):
            if name == "replace":
                return replace
            return getattr(os, name)

    try:
        monkeypatch.setattr(magic_commands, "os", WindowsOS())
        magic_commands.handle_save_message(interpreter, str(path))
        replace.assert_not_called()
        assert path.read_text(encoding="utf-8") == "old"
        assert any(
            "read-only" in call.args[0]
            for call in interpreter.display_message.call_args_list
        )
    finally:
        path.chmod(0o644)


def test_save_message_clears_windows_read_only_temp_before_cleanup(tmp_path, monkeypatch):
    """Failed replacement clears the read-only bit before deleting the staged file."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    real_os_name = os.name
    real_unlink = os.unlink

    def fail_after_making_temp_read_only(source, destination):
        os.chmod(source, 0o444)
        os.name = "nt"
        raise OSError("replace failed")

    def windows_unlink(target, *args, **kwargs):
        if stat.S_IMODE(os.stat(target).st_mode) & stat.S_IWRITE == 0:
            raise PermissionError("read-only temp")
        return real_unlink(target, *args, **kwargs)

    monkeypatch.setattr(magic_commands.os, "replace", fail_after_making_temp_read_only)
    monkeypatch.setattr(magic_commands.os, "unlink", windows_unlink)
    try:
        with pytest.raises(OSError, match="replace failed"):
            magic_commands.handle_save_message(interpreter, str(path))
    finally:
        os.name = real_os_name
    assert list(tmp_path.glob(".tmp-*")) == []
    assert path.read_text(encoding="utf-8") == "old"
    assert not any(
        "Could not remove temporary export file" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_aborts_when_acl_changes_after_copy(tmp_path):
    """A revoked ACL during export is not restored by publishing the staged copy."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    snapshots = iter([("grant",), ("revoked",)])

    with mock.patch.object(
        magic_commands,
        "_export_security_snapshot",
        side_effect=lambda _path: next(snapshots),
    ), mock.patch.object(
        magic_commands, "_preserve_staged_ownership"
    ) as preserve, mock.patch.object(magic_commands.os, "replace") as replace:
        magic_commands.handle_save_message(interpreter, str(path))

    preserve.assert_not_called()
    assert path.read_text(encoding="utf-8") == "old"
    replace.assert_not_called()
    assert any(
        "permissions changed during export" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_save_message_partial_dump_failure_preserves_existing_target(tmp_path):
    """A failed JSON dump leaves the previous export intact and removes its temp file."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")

    def write_partial(_value, handle, *_args, **_kwargs):
        handle.write('{"partial":')
        raise RuntimeError("disk full")

    with mock.patch.object(magic_commands.json, "dump", side_effect=write_partial):
        with pytest.raises(RuntimeError, match="disk full"):
            magic_commands.handle_save_message(interpreter, str(path))

    assert path.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_save_message_updates_active_identity_only_for_matching_target(tmp_path):
    """Exporting over the active conversation updates its identity; unrelated exports do not."""
    name = "chat__January_01_2025_12-00-00.json"
    active = tmp_path / name
    active.write_text("[]", encoding="utf-8")
    interpreter = OpenInterpreter(conversation_history=True, offline=True)
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.conversation_filename = name
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    old_stat = active.stat()
    old_identity = (old_stat.st_dev, old_stat.st_ino)
    assert interpreter._conversation_file_identity == old_identity

    magic_commands.handle_save_message(interpreter, str(active))

    new_stat = active.stat()
    new_identity = (new_stat.st_dev, new_stat.st_ino)
    assert new_identity != old_identity
    assert interpreter._conversation_file_identity == new_identity

    other = tmp_path / "other.json"
    magic_commands.handle_save_message(interpreter, str(other))
    assert interpreter._conversation_file_identity == new_identity


def test_save_message_rejects_untraversable_missing_parent(tmp_path):
    """%save_message must not let a missing path component collapse away."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    path = tmp_path / "missing" / ".." / "export.json"
    try:
        os.stat(str(path.parent))
    except FileNotFoundError:
        pass
    except OSError as exc:
        pytest.skip(f"native traversal failure unavailable on this platform: {exc}")
    else:
        pytest.skip("platform resolves .. before traversing the missing component")

    magic_commands.handle_save_message(interpreter, str(path))

    assert not (tmp_path / "export.json").exists()
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "Could not export messages" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_keeps_new_export_interrupted_after_replace(tmp_path):
    """Ctrl-C after a complete staged publication keeps the requested file."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "saved"}
    ]
    path = tmp_path / "new-export.json"
    real_replace = magic_commands.os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    with mock.patch.object(
        magic_commands.os, "replace", side_effect=replace_then_interrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob("*.reserve")) == []
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []


def test_save_message_reconciles_active_identity_if_replace_is_interrupted(tmp_path):
    """Ctrl-C after os.replace commits still updates the active conversation identity."""
    name = "chat__January_01_2025_12-00-00.json"
    active = tmp_path / name
    active.write_text("[]", encoding="utf-8")
    interpreter = OpenInterpreter(conversation_history=True, offline=True)
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.conversation_filename = name
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    old_stat = active.stat()
    old_identity = (old_stat.st_dev, old_stat.st_ino)
    real_replace = magic_commands.os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    with mock.patch.object(
        magic_commands.os, "replace", side_effect=replace_then_interrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(active))

    new_stat = active.stat()
    new_identity = (new_stat.st_dev, new_stat.st_ino)
    assert new_identity != old_identity
    assert interpreter._conversation_file_identity == new_identity
    assert json.loads(active.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob("*.reserve")) == []
    assert list(tmp_path.glob(".tmp-*")) == []


def test_save_message_recovers_when_retried_export_dacl_succeeds(tmp_path):
    """A restore failure followed by a successful retry and adoption saves normally."""
    interpreter = _export_stub()
    adopt = interpreter._adopt_exported_conversation_identity
    path = tmp_path / "new-export.json"
    restored = []

    def restore(target, protected, baseline=None, handle=None):
        restored.append((target, protected, baseline))
        if len(restored) == 1:
            raise OSError("restore failed")

    with mock.patch.object(
        magic_commands,
        "_restore_windows_export_dacl_inheritance",
        side_effect=restore,
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert len(restored) == 2
    assert restored[0] == restored[1]
    assert restored[0][0] == str(path)
    adopt.assert_called_once()
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []


def test_save_message_reports_retry_export_dacl_failure_with_original_error(tmp_path):
    """A failed retry keeps the original restore error and reports the second failure."""
    interpreter = _export_stub()
    path = tmp_path / "new-export.json"
    restored = []

    def restore(target, protected, baseline=None, handle=None):
        restored.append((target, protected, baseline))
        raise OSError(f"restore failed {len(restored)}")

    with mock.patch.object(
        magic_commands,
        "_restore_windows_export_dacl_inheritance",
        side_effect=restore,
    ):
        with pytest.raises(OSError, match="restore failed 1") as exc_info:
            magic_commands.handle_save_message(interpreter, str(path))

    notes = getattr(exc_info.value, "__notes__", [])
    assert any("restore failed 2" in note for note in notes)
    assert any(
        "restore failed 2" in call.args[0]
        for call in interpreter.display_message.call_args_list
        if call.args
    )


def test_save_message_retries_existing_export_dacl_after_interrupted_replace(tmp_path):
    """Replacing an export retries DACL restoration before adopting identity."""
    interpreter = _export_stub()
    adopt = interpreter._adopt_exported_conversation_identity
    path = tmp_path / "existing-export.json"
    path.write_text("old", encoding="utf-8")
    restored = []
    real_replace = magic_commands.os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    def restore(target, protected, baseline=None, handle=None):
        restored.append((target, protected, baseline))

    with mock.patch.object(
        magic_commands.os, "replace", side_effect=replace_then_interrupt
    ), mock.patch.object(
        magic_commands,
        "_restore_windows_export_dacl_inheritance",
        side_effect=restore,
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(path))

    assert len(restored) == 1
    assert restored[0][0] == str(path)
    adopt.assert_called_once()
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []


def test_save_message_preserves_acl_of_replaced_target(tmp_path):
    """An atomic export copies ACL grants from the existing target inode."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    calls = []

    def fake_setxattr(target, name, value, *args, **kwargs):
        calls.append((str(target), name, value))

    with mock.patch.object(
        magic_commands.os,
        "listxattr",
        return_value=["system.posix_acl_access", "user.other"],
        create=True,
    ), mock.patch.object(
        magic_commands.os,
        "getxattr",
        side_effect=lambda target, name, **_kwargs: (
            (_ for _ in ()).throw(OSError(errno.ENODATA, "no selinux"))
            if name == "security.selinux"
            else b"acl-bytes"
            if name == "system.posix_acl_access"
            else b"user"
        ),
        create=True,
    ), mock.patch.object(
        magic_commands.os,
        "setxattr",
        side_effect=fake_setxattr,
        create=True,
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert calls
    assert calls[-1][0] != str(path)
    assert calls[-1][0].startswith(str(path.parent / ".tmp-"))
    assert calls[-1][1:] == ("system.posix_acl_access", b"acl-bytes")
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages


def test_save_message_refuses_target_whose_acl_cannot_be_preserved(tmp_path):
    """If named grants cannot be copied, export leaves the target untouched."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")

    setxattr_calls = []

    def deny_setxattr(target, name, value, *args, **kwargs):
        setxattr_calls.append(name)
        raise PermissionError("cannot set ACL")

    with mock.patch.object(
        magic_commands.os,
        "listxattr",
        return_value=["system.posix_acl_access"],
        create=True,
    ), mock.patch.object(
        magic_commands.os,
        "getxattr",
        side_effect=lambda target, name, **_kwargs: (
            (_ for _ in ()).throw(OSError(errno.ENODATA, "no selinux"))
            if name == "security.selinux"
            else b"acl-bytes"
        ),
        create=True,
    ), mock.patch.object(
        magic_commands.os,
        "setxattr",
        side_effect=deny_setxattr,
        create=True,
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert setxattr_calls == ["system.posix_acl_access"]
    assert path.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob("*.reserve")) == []
    assert list(tmp_path.glob(".tmp-*")) == []
    assert any(
        "ACL" in call.args[0] and "not overwriting" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


@pytest.mark.parametrize("mode", ["owned", "plain", "no-content"])
def test_save_message_uses_available_reservation_release_fallback(tmp_path, mode):
    """Export release falls back between owned-content, plain, and empty reservation protocols."""
    released = []
    reservation = str(tmp_path / "fake.reserve")
    interpreter = SimpleNamespace(
        messages=[{"role": "user", "type": "message", "content": "saved"}],
        display_message=mock.Mock(),
        _reservation_file_content=lambda _path: None if mode == "no-content" else "owner",
        _reserve_conversation_path=lambda _path: reservation,
        _release_conversation_reservation=lambda path: released.append(("plain", path)),
    )
    if mode != "plain":
        interpreter._release_owned_conversation_reservation = (
            lambda path, content: released.append(("owned", path, content))
        )

    magic_commands.handle_save_message(interpreter, str(tmp_path / "export.json"))

    if mode == "owned":
        assert released == [("owned", reservation, "owner")]
    else:
        assert released == [("plain", reservation)]


def test_save_message_closes_temp_fd_when_fdopen_fails(tmp_path):
    """A failure to wrap the temp fd still closes it and removes the file."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.messages = [{"role": "user", "content": "x"}]
    path = tmp_path / "out.json"
    fd_holder = {}

    def fail_fdopen(fd, *args, **kwargs):
        fd_holder["fd"] = fd
        raise RuntimeError("fdopen failed")

    with mock.patch.object(magic_commands.os, "fdopen", side_effect=fail_fdopen):
        with pytest.raises(RuntimeError, match="fdopen failed"):
            magic_commands.handle_save_message(interpreter, str(path))

    assert list(tmp_path.glob(".tmp-*")) == []
    with pytest.raises(OSError):
        os.fstat(fd_holder["fd"])


def test_save_message_removes_inherited_acl_from_staged_export(tmp_path):
    """Replacing a target without ACLs must not publish inherited temp ACLs."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    removed = []

    def list_acl_names(target, **kwargs):
        if os.path.basename(str(target)).startswith(".tmp-"):
            return ["system.posix_acl_access"]
        return []

    def remove_acl(target, name, **kwargs):
        removed.append((str(target), name))
        return None

    with mock.patch.object(
        magic_commands.os, "listxattr", side_effect=list_acl_names, create=True
    ), mock.patch.object(
        magic_commands.os, "removexattr", side_effect=remove_acl, create=True
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert len(removed) == 1
    assert removed[0][1] == "system.posix_acl_access"
    assert os.path.basename(removed[0][0]).startswith(".tmp-")
    assert list(tmp_path.glob("*.reserve")) == []


def test_save_message_refuses_acl_transfer_across_different_ownership(tmp_path):
    """An ACL tied to another owner is not copied onto the staged inode."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    real_stat = os.stat

    def changed_temp_owner(target, *args, **kwargs):
        info = real_stat(target, *args, **kwargs)
        if os.path.basename(str(target)).startswith(".tmp-"):
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_uid=getattr(info, "st_uid", 0) + 1,
                st_gid=getattr(info, "st_gid", 0),
                st_dev=info.st_dev,
                st_ino=info.st_ino,
            )
        return info

    with mock.patch.object(
        magic_commands.os,
        "listxattr",
        return_value=["system.posix_acl_access"],
        create=True,
    ), mock.patch.object(
        magic_commands.os,
        "getxattr",
        side_effect=lambda target, name, **_kwargs: (
            (_ for _ in ()).throw(OSError(errno.ENODATA, "no selinux"))
            if name == "security.selinux"
            else b"acl"
        ),
        create=True,
    ), mock.patch.object(
        magic_commands.os, "stat", side_effect=changed_temp_owner
    ), mock.patch.object(
        magic_commands.os, "setxattr", create=True
    ) as setxattr:
        magic_commands.handle_save_message(interpreter, str(path))

    assert path.read_text(encoding="utf-8") == "old"
    setxattr.assert_not_called()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "ownership" in call.args[0] and "not overwriting" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_refuses_fifo_export_target(tmp_path):
    """A FIFO target is rejected without opening or replacing it."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFOs unavailable on this platform")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "pipe.json"
    try:
        os.mkfifo(path)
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

    magic_commands.handle_save_message(interpreter, str(path))

    assert stat.S_ISFIFO(os.stat(path).st_mode)
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "not a regular file" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_rejects_symlink_target_with_missing_traversal(tmp_path):
    """A symlink whose target walks through a missing component is not followed."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    alias = tmp_path / "alias.json"
    target = tmp_path / "target.json"
    link_target = os.path.join("missing", "..", "target.json")
    try:
        alias.symlink_to(link_target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")
    resolved_parent = os.path.dirname(
        os.path.join(str(tmp_path), link_target)
    )
    try:
        os.stat(resolved_parent)
    except FileNotFoundError:
        pass
    except OSError as exc:
        pytest.skip(f"native symlink-target traversal unavailable: {exc}")
    else:
        pytest.skip(
            "platform resolves .. before traversing the missing symlink target"
        )

    magic_commands.handle_save_message(interpreter, str(alias))

    assert alias.is_symlink()
    assert not target.exists()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "Could not export messages" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_retries_transient_reservation_release_failure(tmp_path):
    """A transient ownership-checked release failure is retried after publishing."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    real_release = interpreter._release_owned_conversation_reservation
    calls = []

    def release_after_retry(reservation, content):
        calls.append((reservation, content))
        if len(calls) == 1:
            return False
        return real_release(reservation, content)

    with mock.patch.object(
        interpreter,
        "_release_owned_conversation_reservation",
        side_effect=release_after_retry,
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert len(calls) == 2
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob("*.reserve")) == []
    assert not any(
        "cleanup is unresolved" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_reports_unresolved_reservation_cleanup(tmp_path):
    """Repeated release failure still publishes but reports the retained sentinel."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    retained = []
    real_release = interpreter._release_owned_conversation_reservation

    def never_confirm(reservation, content):
        retained.append((reservation, content))
        return False

    try:
        with mock.patch.object(
            interpreter,
            "_release_owned_conversation_reservation",
            side_effect=never_confirm,
        ):
            magic_commands.handle_save_message(interpreter, str(path))

        assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
        assert len(retained) == 2
        assert os.path.exists(retained[0][0])
        assert any(
            "cleanup is unresolved" in call.args[0]
            for call in interpreter.display_message.call_args_list
        )
    finally:
        for reservation, content in retained:
            real_release(reservation, content)


def test_save_message_preserves_destination_security_descriptor(tmp_path):
    """Replacing an export transfers its security descriptor after serializing."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")

    with mock.patch.object(
        magic_commands, "_copy_windows_export_dacl"
    ) as copy_descriptor:
        magic_commands.handle_save_message(interpreter, str(path))

    assert copy_descriptor.call_count == 1
    source, temp = copy_descriptor.call_args.args
    assert source == str(path)
    assert os.path.basename(temp).startswith(".tmp-")
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages


@pytest.mark.parametrize("new_destination", [False, True])
def test_save_message_restricts_windows_stage_dacl_before_serializing(
    tmp_path, new_destination
):
    """New and replaced Windows exports protect the stage before writing bytes."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    if not new_destination:
        path.write_text("old", encoding="utf-8")
    events = []
    real_dump = json.dump
    real_replace = magic_commands.os.replace

    def record_dump(value, file, *args, **kwargs):
        events.append("dump")
        return real_dump(value, file, *args, **kwargs)

    def record_replace(source, destination):
        events.append("replace")
        return real_replace(source, destination)

    with mock.patch.object(
        magic_commands,
        "_copy_windows_export_dacl",
        side_effect=lambda existing, temp: events.append("existing_dacl"),
    ), mock.patch.object(
        magic_commands,
        "_restrict_windows_export_dacl",
        side_effect=lambda temp: events.append("restrict_dacl"),
    ), mock.patch.object(
        magic_commands.json, "dump", side_effect=record_dump
    ), mock.patch.object(
        magic_commands.os, "replace", side_effect=record_replace
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert events == [
        "restrict_dacl",
        "dump",
        "existing_dacl",
        "replace",
    ]


def test_restrict_windows_export_dacl_applies_protected_owner_only_acl(monkeypatch):
    """A staged Windows export receives a protected owner-only DACL."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.return_value = 1
    advapi32.SetNamedSecurityInfoW.return_value = 0

    def get_dacl(descriptor, present_ref, dacl_ref, defaulted_ref):
        present_ref._obj.value = True
        dacl_ref._obj.value = 1234
        defaulted_ref._obj.value = False
        return 1

    advapi32.GetSecurityDescriptorDacl.side_effect = get_dacl
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: (
            advapi32 if "advapi" in args[0] else kernel32
        ),
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)
    magic_commands._restrict_windows_export_dacl("staged")

    assert advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.call_args.args[0] == (
        "D:P(A;;FA;;;OW)(A;;FA;;;SY)(A;;FA;;;BA)"
    )
    assert advapi32.SetNamedSecurityInfoW.call_args.args[0] == "staged"
    assert advapi32.SetNamedSecurityInfoW.call_args.args[2] == (4 | 0x80000000)
    dacl = advapi32.SetNamedSecurityInfoW.call_args.args[5]
    assert getattr(dacl, "value", dacl) == 1234
    kernel32.LocalFree.assert_called_once()


@pytest.mark.parametrize("protected", [True, False])
def test_apply_windows_export_dacl_snapshot_restores_dacl(monkeypatch, protected):
    """A captured SDDL snapshot restores its DACL with a protected DACL on staging."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.return_value = 1
    advapi32.SetNamedSecurityInfoW.return_value = 0

    def control(descriptor, control_ref, revision_ref):
        control_ref._obj.value = 0x1000 if protected else 0
        return 1

    def get_dacl(descriptor, present_ref, dacl_ref, defaulted_ref):
        present_ref._obj.value = True
        dacl_ref._obj.value = 4321
        defaulted_ref._obj.value = False
        return 1

    advapi32.GetSecurityDescriptorControl.side_effect = control
    advapi32.GetSecurityDescriptorDacl.side_effect = get_dacl
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)

    magic_commands._apply_windows_export_dacl_snapshot(
        "O:BAG:SYD:PAI(A;;FA;;;OW)", "staged"
    )

    assert (
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.call_args.args[0]
        == "O:BAG:SYD:PAI(A;;FA;;;OW)"
    )
    assert advapi32.SetNamedSecurityInfoW.call_args.args[0] == "staged"
    # The stage is always protected so parent inheritance cannot add readers
    # even when the captured source DACL was itself unprotected.
    assert advapi32.SetNamedSecurityInfoW.call_args.args[2] == (4 | 0x80000000)
    assert advapi32.SetNamedSecurityInfoW.call_args.args[5].value == 4321
    kernel32.LocalFree.assert_called_once()


@pytest.mark.parametrize(
    "failure_stage", ["convert", "control", "dacl", "empty", "publish"]
)
def test_apply_windows_export_dacl_snapshot_reports_failures(
    monkeypatch, failure_stage
):
    """Failed Win32 snapshot calls abort publication and free the descriptor."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.return_value = (
        0 if failure_stage == "convert" else 1
    )
    advapi32.GetSecurityDescriptorControl.return_value = (
        0 if failure_stage == "control" else 1
    )

    def get_dacl(descriptor, present_ref, dacl_ref, defaulted_ref):
        present_ref._obj.value = failure_stage != "empty"
        dacl_ref._obj.value = 0 if failure_stage == "empty" else 4321
        defaulted_ref._obj.value = False
        return 0 if failure_stage == "dacl" else 1

    advapi32.GetSecurityDescriptorDacl.side_effect = get_dacl
    advapi32.SetNamedSecurityInfoW.return_value = (
        5 if failure_stage == "publish" else 0
    )
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 123, raising=False)

    with pytest.raises(OSError):
        magic_commands._apply_windows_export_dacl_snapshot("D:PAI", "staged")
    if failure_stage == "convert":
        kernel32.LocalFree.assert_not_called()
    else:
        kernel32.LocalFree.assert_called_once()


def test_save_message_restricts_stage_before_destination_security_descriptor(
    tmp_path,
):
    """A replaced Windows export keeps the stage private until publication."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    events = []
    real_dump = json.dump

    def record_dump(value, file, *args, **kwargs):
        events.append(("dump",))
        return real_dump(value, file, *args, **kwargs)

    def copy_dacl(existing, temp):
        events.append(("windows_dacl", existing, temp))
        return False

    def restore_inheritance(target, protected, baseline=None, handle=None):
        events.append(("restore_inheritance", target, protected, target == str(path)))

    with mock.patch.object(
        magic_commands,
        "_restrict_windows_export_dacl",
        side_effect=lambda temp: events.append(("restrict_dacl", temp)),
    ), mock.patch.object(
        magic_commands,
        "_copy_windows_export_dacl",
        side_effect=copy_dacl,
    ), mock.patch.object(
        magic_commands,
        "_restore_windows_export_dacl_inheritance",
        side_effect=restore_inheritance,
    ), mock.patch.object(
        magic_commands.json, "dump", side_effect=record_dump
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert [event[0] for event in events] == [
        "restrict_dacl",
        "dump",
        "windows_dacl",
        "restore_inheritance",
    ]
    assert events[3][1:] == (str(path), False, True)
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages


def test_export_acl_names_handles_platform_xattr_variants(monkeypatch):
    """ACL discovery returns no entries when the platform lacks xattr APIs."""
    monkeypatch.setattr(magic_commands.os, "listxattr", None, raising=False)
    assert magic_commands._export_acl_names("x") == []


def test_export_acl_names_falls_back_when_follow_symlinks_is_unsupported(monkeypatch):
    """Legacy xattr APIs that reject follow_symlinks still report ACL names."""
    calls = []

    def listxattr(path, *args, **kwargs):
        calls.append((path, args, kwargs))
        if kwargs:
            raise TypeError("follow_symlinks unsupported")
        return ["system.posix_acl_access", "user.preview", "trusted.ACL"]

    monkeypatch.setattr(magic_commands.os, "listxattr", listxattr, raising=False)
    assert magic_commands._export_acl_names("x") == [
        "system.posix_acl_access",
        "trusted.ACL",
    ]
    assert calls[0][2] == {"follow_symlinks": False}
    assert calls[1][1:] == ((), {})


@pytest.mark.parametrize("error_number", [magic_commands.errno.EINVAL, magic_commands.errno.ENODATA, magic_commands.errno.ENOTSUP])
def test_export_acl_names_ignores_unsupported_attribute_errors(monkeypatch, error_number):
    """Unsupported-filesystem xattr errors mean there are no ACL names."""
    def listxattr(path, **kwargs):
        raise OSError(error_number, "unsupported")

    monkeypatch.setattr(magic_commands.os, "listxattr", listxattr, raising=False)
    assert magic_commands._export_acl_names("x") == []


def test_export_acl_names_propagates_other_errors(monkeypatch):
    """Unexpected xattr failures are not mistaken for an ACL-free target."""
    def listxattr(path, **kwargs):
        raise OSError(magic_commands.errno.EACCES, "denied")

    monkeypatch.setattr(magic_commands.os, "listxattr", listxattr, raising=False)
    with pytest.raises(OSError):
        magic_commands._export_acl_names("x")


def test_remove_export_acl_supports_legacy_removexattr(monkeypatch):
    """Removing an ACL retries the positional API when kwargs are unsupported."""
    calls = []

    def removexattr(path, name, **kwargs):
        calls.append((path, name, kwargs))
        if kwargs:
            raise TypeError("follow_symlinks unsupported")

    monkeypatch.setattr(
        magic_commands.os,
        "listxattr",
        lambda *a, **k: ["system.posix_acl_access"],
        raising=False,
    )
    monkeypatch.setattr(magic_commands.os, "removexattr", removexattr, raising=False)
    magic_commands._remove_export_acl("staged")
    assert calls == [
        ("staged", "system.posix_acl_access", {"follow_symlinks": False}),
        ("staged", "system.posix_acl_access", {}),
    ]


def test_remove_export_acl_skips_missing_attributes_and_propagates_denials(monkeypatch):
    """Missing ACL attributes are harmless; permission failures stop publication."""
    monkeypatch.setattr(
        magic_commands.os,
        "listxattr",
        lambda *a, **k: ["system.posix_acl_access", "system.posix_acl_default"],
        raising=False,
    )
    errors = iter([OSError(magic_commands.errno.ENODATA, "gone")])

    def removexattr(path, name, **kwargs):
        error = next(errors, OSError(magic_commands.errno.EPERM, "denied"))
        raise error

    monkeypatch.setattr(magic_commands.os, "removexattr", removexattr, raising=False)
    with pytest.raises(OSError) as exc_info:
        magic_commands._remove_export_acl("staged")
    assert exc_info.value.errno == magic_commands.errno.EPERM


def test_copy_export_acl_supports_legacy_get_and_set_xattr(monkeypatch):
    """ACL copying retries positional xattr calls on older Python versions."""
    existing = SimpleNamespace(st_uid=1, st_gid=2)
    staged = SimpleNamespace(st_uid=1, st_gid=2)
    stats = { "existing": existing, "staged": staged }
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if path in stats:
            return stats[path]
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(magic_commands, "_export_acl_names", lambda path: ["system.posix_acl_access"])
    monkeypatch.setattr(magic_commands.os, "stat", stat)
    get_calls, set_calls = [], []

    def getxattr(path, name, **kwargs):
        get_calls.append((path, name, kwargs))
        if kwargs:
            raise TypeError("follow_symlinks unsupported")
        return b"acl"

    def setxattr(path, name, value, **kwargs):
        set_calls.append((path, name, value, kwargs))
        if kwargs:
            raise TypeError("follow_symlinks unsupported")

    monkeypatch.setattr(magic_commands.os, "getxattr", getxattr, raising=False)
    monkeypatch.setattr(magic_commands.os, "setxattr", setxattr, raising=False)
    magic_commands._copy_export_acl("existing", "staged")
    assert get_calls[-1] == ("existing", "system.posix_acl_access", {})
    assert set_calls[-1] == ("staged", "system.posix_acl_access", b"acl", {})


def test_copy_export_acl_ignores_missing_and_propagates_other_xattr_errors(monkeypatch):
    """A vanished ACL is skipped, while access failures abort publication."""
    stats = { "existing": SimpleNamespace(st_uid=1, st_gid=2), "staged": SimpleNamespace(st_uid=1, st_gid=2) }
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if path in stats:
            return stats[path]
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(magic_commands, "_export_acl_names", lambda path: ["system.posix_acl_access", "system.posix_acl_default"])
    monkeypatch.setattr(magic_commands.os, "stat", stat)
    monkeypatch.setattr(magic_commands.os, "getxattr", lambda path, name, **kwargs: b"acl", raising=False)
    seen = []

    def setxattr(path, name, value, **kwargs):
        seen.append(path)
        if len(seen) == 1:
            raise OSError(magic_commands.errno.ENODATA, "gone")
        raise OSError(magic_commands.errno.EACCES, "denied")

    monkeypatch.setattr(magic_commands.os, "setxattr", setxattr, raising=False)
    with pytest.raises(OSError) as exc_info:
        magic_commands._copy_export_acl("existing", "staged")
    assert exc_info.value.errno == magic_commands.errno.EACCES


@pytest.mark.parametrize("protected", [True, False])
def test_copy_windows_export_dacl_transfers_control_state(monkeypatch, protected):
    """Windows export replacement copies the destination DACL with protection forced."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.GetNamedSecurityInfoW.return_value = 0
    advapi32.SetNamedSecurityInfoW.return_value = 0

    def control(descriptor, control_ref, revision_ref):
        control_ref._obj.value = 0x1000 if protected else 0
        return 1

    advapi32.GetSecurityDescriptorControl.side_effect = control
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32, raising=False)
    monkeypatch.setattr(ctypes, "WinError", lambda code: OSError(str(code)), raising=False)
    magic_commands._copy_windows_export_dacl("existing", "staged")
    assert advapi32.GetNamedSecurityInfoW.call_args.args[0] == "existing"
    assert advapi32.SetNamedSecurityInfoW.call_args.args[0] == "staged"
    security_info = advapi32.SetNamedSecurityInfoW.call_args.args[2]
    # Preserve explicit ACEs without letting the stage inherit extra parent ACEs.
    assert security_info == (4 | 0x80000000)
    kernel32.LocalFree.assert_called_once()


@pytest.mark.parametrize("failure_stage", ["lookup", "control", "publish"])
def test_copy_windows_export_dacl_reports_win32_failures(monkeypatch, failure_stage):
    """Failed Win32 DACL calls abort before publishing and always free descriptors."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.GetNamedSecurityInfoW.return_value = 5 if failure_stage == "lookup" else 0
    advapi32.GetSecurityDescriptorControl.return_value = 0 if failure_stage == "control" else 1
    advapi32.SetNamedSecurityInfoW.return_value = 5 if failure_stage == "publish" else 0
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32, raising=False)
    monkeypatch.setattr(ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 123, raising=False)
    with pytest.raises(OSError):
        magic_commands._copy_windows_export_dacl("existing", "staged")
    if failure_stage == "lookup":
        kernel32.LocalFree.assert_not_called()
    else:
        kernel32.LocalFree.assert_called_once()


@pytest.mark.parametrize("protected", [True, False])
def test_restore_windows_export_dacl_inheritance_uses_baseline_dacl(
    monkeypatch, protected
):
    """Published files restore inheritance from the pre-staging baseline DACL."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.return_value = 1
    advapi32.GetSecurityDescriptorDacl.return_value = 1
    advapi32.SetNamedSecurityInfoW.return_value = 0
    baseline = "O:BAG:SYD:AI(A;ID;FA;;;WD)"
    descriptor = 99

    def convert(snapshot, revision, descriptor_arg, size):
        assert snapshot == baseline
        assert revision == 1
        descriptor_arg._obj.value = descriptor
        return 1

    def get_dacl(descriptor_arg, present_ref, dacl_ref, defaulted_ref):
        assert descriptor_arg.value == descriptor
        present_ref._obj.value = True
        dacl_ref._obj.value = 4321
        defaulted_ref._obj.value = False
        return 1

    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.side_effect = convert
    advapi32.GetSecurityDescriptorDacl.side_effect = get_dacl
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)

    magic_commands._restore_windows_export_dacl_inheritance(
        "published", protected, baseline
    )

    if protected:
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.assert_not_called()
        advapi32.SetNamedSecurityInfoW.assert_not_called()
        kernel32.LocalFree.assert_not_called()
    else:
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.assert_called_once()
        advapi32.GetSecurityDescriptorDacl.assert_called_once()
        advapi32.SetNamedSecurityInfoW.assert_called_once()
        args = advapi32.SetNamedSecurityInfoW.call_args.args
        assert args[0] == "published"
        assert args[2] == (0x4 | 0x20000000)
        assert args[5].value == 4321
        kernel32.LocalFree.assert_called_once()


def test_restore_windows_export_dacl_inheritance_reports_win32_failures(monkeypatch):
    """Failed publish-time inheritance restoration reports the Win32 error and frees descriptors."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.return_value = 1
    advapi32.GetSecurityDescriptorDacl.return_value = 1
    advapi32.SetNamedSecurityInfoW.return_value = 5

    def get_dacl(descriptor, present_ref, dacl_ref, defaulted_ref):
        present_ref._obj.value = True
        dacl_ref._obj.value = 4321
        defaulted_ref._obj.value = False
        return 1

    advapi32.GetSecurityDescriptorDacl.side_effect = get_dacl
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)

    with pytest.raises(OSError, match="win32 5"):
        magic_commands._restore_windows_export_dacl_inheritance(
            "published", False, "O:BAG:SYD:AI(A;ID;FA;;;WD)"
        )
    kernel32.LocalFree.assert_called_once()


def test_restore_windows_export_dacl_inheritance_uses_retained_handle(monkeypatch):
    """Publication restores inheritance through the retained handle, not a denied path reopen."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.return_value = 1
    advapi32.SetSecurityInfo.return_value = 0
    advapi32.SetNamedSecurityInfoW.side_effect = AssertionError(
        "published path must not be reopened"
    )

    def get_dacl(descriptor, present_ref, dacl_ref, defaulted_ref):
        present_ref._obj.value = True
        dacl_ref._obj.value = 4321
        defaulted_ref._obj.value = False
        return 1

    advapi32.GetSecurityDescriptorDacl.side_effect = get_dacl
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)

    magic_commands._restore_windows_export_dacl_inheritance(
        "published",
        False,
        "O:BAG:SYD:AI(A;ID;FA;;;WD)",
        handle=901,
    )

    args = advapi32.SetSecurityInfo.call_args.args
    assert args[0] == 901
    assert args[1] == 1
    assert args[2] == (0x4 | 0x20000000)
    assert args[5].value == 4321
    advapi32.SetNamedSecurityInfoW.assert_not_called()
    kernel32.LocalFree.assert_called_once()


def test_open_windows_export_dacl_retainer_keeps_write_dac_and_closes(monkeypatch):
    """The staged file retains WRITE_DAC before restriction and the handle is closed."""
    import ctypes

    kernel32 = mock.MagicMock()
    kernel32.CreateFileW.return_value = 901
    kernel32.CloseHandle.return_value = 1
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)

    handle = magic_commands._open_windows_export_dacl_retainer("staged")
    assert handle == 901
    args = kernel32.CreateFileW.call_args.args
    assert args[0] == "staged"
    assert args[1] == 0x00040000
    assert args[2] == 0x00000001 | 0x00000002 | 0x00000004
    assert args[4] == 3

    magic_commands._close_windows_export_dacl_retainer(handle)
    kernel32.CloseHandle.assert_called_once_with(901)


def test_open_windows_export_dacl_retainer_rejects_invalid_handle(monkeypatch):
    """A failed WRITE_DAC open refuses publication instead of falling back to a path reopen."""
    import ctypes

    kernel32 = mock.MagicMock()
    kernel32.CreateFileW.return_value = -1
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)

    with pytest.raises(OSError, match="win32 5"):
        magic_commands._open_windows_export_dacl_retainer("staged")


def test_copy_selinux_export_label_preserves_context(monkeypatch):
    """An existing SELinux label is copied onto the staged replacement and verified."""
    monkeypatch.setattr(magic_commands.sys, "platform", "linux")
    monkeypatch.setattr(magic_commands.os, "name", "posix")
    xattrs = {"existing": {b"security.selinux": b"system_u:object_r:secret_t"}}
    staged = "staged"
    xattrs[staged] = {}

    def getxattr(path, name, **kwargs):
        return xattrs[path][name.encode()]

    def setxattr(path, name, value, **kwargs):
        xattrs[path][name.encode()] = value

    monkeypatch.setattr(magic_commands.os, "getxattr", getxattr, raising=False)
    monkeypatch.setattr(magic_commands.os, "setxattr", setxattr, raising=False)

    magic_commands._copy_selinux_export_label("existing", staged)

    assert xattrs[staged][b"security.selinux"] == b"system_u:object_r:secret_t"


def test_copy_selinux_export_label_refuses_when_label_cannot_be_set(monkeypatch):
    """Failure to apply an existing SELinux label raises before publication."""
    monkeypatch.setattr(magic_commands.sys, "platform", "linux")
    monkeypatch.setattr(magic_commands.os, "name", "posix")
    monkeypatch.setattr(
        magic_commands.os,
        "getxattr",
        lambda path, name, **kwargs: b"system_u:object_r:secret_t",
        raising=False,
    )

    def denied(path, name, value, **kwargs):
        raise OSError(errno.EPERM, "label denied")

    monkeypatch.setattr(magic_commands.os, "setxattr", denied, raising=False)

    with pytest.raises(OSError, match="SELinux label could not be preserved"):
        magic_commands._copy_selinux_export_label("existing", "staged")


def test_copy_selinux_export_label_refuses_unverified_label(monkeypatch):
    """A staged inode whose actual label differs from the target is refused."""
    monkeypatch.setattr(magic_commands.sys, "platform", "linux")
    monkeypatch.setattr(magic_commands.os, "name", "posix")

    def getxattr(path, name, **kwargs):
        if path == "existing":
            return b"system_u:object_r:secret_t"
        return b"unconfined_u:object_r:default_t"

    monkeypatch.setattr(magic_commands.os, "getxattr", getxattr, raising=False)
    monkeypatch.setattr(
        magic_commands.os,
        "setxattr",
        lambda path, name, value, **kwargs: None,
        raising=False,
    )

    with pytest.raises(OSError, match="was not preserved"):
        magic_commands._copy_selinux_export_label("existing", "staged")


def test_apply_windows_integrity_label_snapshot_restores_label(monkeypatch):
    """Captured mandatory label SDDL is applied to the staged export via its SACL."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.return_value = 1
    advapi32.SetNamedSecurityInfoW.return_value = 0

    def get_sacl(descriptor, present_ref, sacl_ref, defaulted_ref):
        present_ref._obj.value = True
        sacl_ref._obj.value = 4321
        defaulted_ref._obj.value = False
        return 1

    advapi32.GetSecurityDescriptorSacl.side_effect = get_sacl
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)

    magic_commands._apply_windows_integrity_label_snapshot(
        "S:(ML;;NR;;;ME)", "staged"
    )

    assert (
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.call_args.args[0]
        == "S:(ML;;NR;;;ME)"
    )
    assert advapi32.SetNamedSecurityInfoW.call_args.args[0] == "staged"
    assert advapi32.SetNamedSecurityInfoW.call_args.args[2] == 0x10
    assert advapi32.SetNamedSecurityInfoW.call_args.args[6].value == 4321
    kernel32.LocalFree.assert_called_once()


def test_windows_export_integrity_label_snapshot_serializes_label(monkeypatch):
    """The Windows snapshot reads and serializes the mandatory label as SDDL."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.GetNamedSecurityInfoW.return_value = 0

    def convert(_descriptor, revision, info, sddl_ref, _length_ref):
        assert revision == 1
        assert info == 0x10
        sddl_ref._obj.value = "S:(ML;;NR;;;ME)"
        return 1

    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.side_effect = convert
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)

    assert (
        magic_commands._windows_export_integrity_label_snapshot("existing")
        == "S:(ML;;NR;;;ME)"
    )
    assert advapi32.GetNamedSecurityInfoW.call_args.args[2] == 0x10
    assert kernel32.LocalFree.call_count == 2


def test_copy_windows_export_integrity_label_preserves_no_read_up(monkeypatch):
    """A labelled export target transfers its mandatory integrity label to staging."""
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    applied = []
    monkeypatch.setattr(
        magic_commands,
        "_windows_export_integrity_label_snapshot",
        lambda path: "S:(ML;;NR;;;ME)",
    )
    monkeypatch.setattr(
        magic_commands,
        "_apply_windows_integrity_label_snapshot",
        lambda label, path: applied.append((label, path)),
    )

    magic_commands._copy_windows_export_integrity_label("existing", "staged")

    assert applied == [("S:(ML;;NR;;;ME)", "staged")]


def test_copy_windows_export_integrity_label_skips_unlabelled_target(monkeypatch):
    """An unlabelled export target needs no mandatory label transfer."""
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        magic_commands, "_windows_export_integrity_label_snapshot", lambda _path: ""
    )
    monkeypatch.setattr(
        magic_commands,
        "_apply_windows_integrity_label_snapshot",
        mock.Mock(side_effect=AssertionError("must not apply an empty label")),
    )

    magic_commands._copy_windows_export_integrity_label("existing", "staged")


def test_save_message_applies_integrity_label_before_serializing(tmp_path):
    """A labelled export protects staged bytes with that label before json.dump."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    events = []
    real_dump = json.dump

    def record_label(existing, temp):
        events.append(("label", existing, temp))

    def record_dump(value, file, *args, **kwargs):
        events.append(("dump", None, None))
        return real_dump(value, file, *args, **kwargs)

    with mock.patch.object(
        magic_commands,
        "_copy_windows_export_integrity_label",
        side_effect=record_label,
    ), mock.patch.object(
        magic_commands.json, "dump", side_effect=record_dump
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert events[0][0] == "label"
    assert events[0][1] == str(path)
    assert events[1][0] == "dump"
    assert events[2][0] == "label"
    assert events[2][1] == str(path)
    assert events[0][2] == events[2][2]
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages


def test_save_message_refuses_export_when_label_preservation_fails(
    tmp_path, monkeypatch
):
    """A failed mandatory-label copy leaves the existing export untouched."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    monkeypatch.setattr(
        magic_commands,
        "_copy_windows_export_integrity_label",
        mock.Mock(side_effect=OSError("cannot set label")),
    )
    dump = mock.Mock()

    with mock.patch.object(magic_commands.json, "dump", dump):
        magic_commands.handle_save_message(interpreter, str(path))

    dump.assert_not_called()
    assert path.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob(".tmp-*")) == []
    assert any(
        "cannot set label" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


@pytest.mark.windows_ci
def test_save_message_preserves_no_read_up_integrity_label(tmp_path):
    """Publishing over a NO_READ_UP export keeps the mandatory label on Windows."""
    if sys.platform != "win32":
        pytest.skip("requires Windows mandatory integrity labels")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    magic_commands._apply_windows_integrity_label_snapshot(
        "S:(ML;;NR;;;ME)", str(path)
    )
    expected_label = magic_commands._windows_export_integrity_label_snapshot(
        str(path)
    )
    assert "NR" in expected_label

    magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert (
        magic_commands._windows_export_integrity_label_snapshot(str(path))
        == expected_label
    )


@pytest.mark.windows_ci
@pytest.mark.parametrize(
    "existing,interrupted",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["new", "existing", "new-interrupted", "existing-interrupted"],
)
def test_save_message_restores_inherited_windows_dacl(
    tmp_path, existing, interrupted
):
    """A published export still follows parent ACE removals after ordinary or interrupted saves."""
    if sys.platform != "win32":
        pytest.skip("requires Windows DACL inheritance")
    import subprocess

    parent = tmp_path / "share"
    parent.mkdir()
    subprocess.run(
        ["icacls", str(parent), "/grant:r", "*S-1-1-0:(OI)(CI)(RX)"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    path = parent / "export.json"
    if existing:
        path.write_text("old", encoding="utf-8")
        before = magic_commands._windows_export_dacl_snapshot(str(path))
        assert "WD" in before
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    if interrupted:
        real_replace = os.replace

        def replace_then_interrupt(source, destination):
            real_replace(source, destination)
            raise KeyboardInterrupt

        with mock.patch.object(
            magic_commands.os, "replace", side_effect=replace_then_interrupt
        ):
            with pytest.raises(KeyboardInterrupt):
                magic_commands.handle_save_message(interpreter, str(path))
    else:
        magic_commands.handle_save_message(interpreter, str(path))

    assert "WD" in magic_commands._windows_export_dacl_snapshot(str(path))
    subprocess.run(
        ["icacls", str(parent), "/remove:g", "*S-1-1-0"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    after = magic_commands._windows_export_dacl_snapshot(str(path))
    assert "WD" not in after
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages


@pytest.mark.windows_ci
def test_save_message_restores_inheritance_without_published_path_write_dac(tmp_path):
    """A replacement restores inheritance even when its DACL denies WriteDac on the path."""
    if sys.platform != "win32":
        pytest.skip("requires Windows DACL inheritance")
    import subprocess

    parent = tmp_path / "share"
    parent.mkdir()
    subprocess.run(
        ["icacls", str(parent), "/grant:r", "*S-1-1-0:(OI)(CI)(RX)"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    path = parent / "export.json"
    path.write_text("old", encoding="utf-8")
    whoami = subprocess.run(
        ["whoami", "/user", "/fo", "csv", "/nh"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    sid = whoami.stdout.strip().split(",")[-1].strip().strip('"')
    subprocess.run(
        ["icacls", str(path), "/deny", f"*{sid}:(WDAC)"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]

    magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert "WD" in magic_commands._windows_export_dacl_snapshot(str(path))
    assert not any(
        "could not be restored" in str(call.args[0])
        for call in interpreter.display_message.call_args_list
        if call.args
    )


def test_handle_auto_run_unknown_and_disable(capsys):
    """%auto_run reports unknown arguments and disables an already-enabled flag."""
    interpreter = _interpreter(auto_run=True)
    magic_commands.handle_auto_run(interpreter, "false")
    assert interpreter.auto_run is False
    assert any(
        "Exited auto_run" in str(call.args[0])
        for call in interpreter.display_message.call_args_list
    )
    magic_commands.handle_auto_run(interpreter, "maybe")
    assert interpreter.auto_run is False
    assert any(
        "Unknown argument to auto_run" in str(call.args[0])
        for call in interpreter.display_message.call_args_list
    )


def test_handle_debug_unknown_argument_reports_help(capsys):
    """%debug rejects unknown arguments without changing debug state."""
    interpreter = _interpreter(debug=False)
    magic_commands.handle_debug(interpreter, "maybe")
    assert interpreter.debug is False
    assert "Unknown argument to debug command" in str(
        interpreter.display_message.call_args.args[0]
    )


def test_export_acl_helpers_skip_when_platform_primitives_are_missing(monkeypatch):
    """ACL helpers are no-ops where xattr primitives are unavailable."""
    monkeypatch.setattr(magic_commands, "os", SimpleNamespace())
    magic_commands._remove_export_acl("staged")

    monkeypatch.setattr(magic_commands, "_export_acl_names", lambda path: [])
    magic_commands._copy_export_acl("existing", "staged")


def test_copy_macos_export_acl_transfers_native_acl(monkeypatch):
    """macOS native extended ACLs are read and written through libc."""
    import ctypes

    calls = []
    cdll_calls = []
    libc = mock.MagicMock()
    libc.acl_get_file.return_value = 123
    libc.acl_set_file.return_value = 0
    libc.acl_free.return_value = 0

    def set_acl(path, acl_type, acl):
        calls.append(("set", path, acl_type, acl))
        return 0

    def load_libc(*args, **kwargs):
        cdll_calls.append((args, kwargs))
        return libc

    libc.acl_set_file.side_effect = set_acl
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", load_libc)
    monkeypatch.setattr(
        magic_commands.os,
        "stat",
        lambda path: SimpleNamespace(st_uid=1, st_gid=2),
    )
    magic_commands._copy_macos_export_acl("existing", "staged")
    assert calls == [("set", b"staged", 0x100, 123)]
    assert cdll_calls == [((None,), {"use_errno": True})]
    libc.acl_free.assert_called_once_with(123)


def test_copy_macos_export_acl_treats_empty_acl_as_noop(monkeypatch):
    """A missing native ACL is ignored even when libc leaves errno cleared."""
    import ctypes

    libc = mock.MagicMock()
    libc.acl_get_file.return_value = None
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(ctypes, "set_errno", lambda value: None)
    monkeypatch.setattr(ctypes, "get_errno", lambda: 0)
    libc.acl_delete_file_np.return_value = 0

    def reject_stat(_path):
        raise AssertionError("an absent ACL has no ownership to compare")

    monkeypatch.setattr(magic_commands.os, "stat", reject_stat)
    magic_commands._copy_macos_export_acl("existing", "staged")
    libc.acl_delete_file_np.assert_called_once_with(b"staged", 0x100)
    libc.acl_set_file.assert_not_called()
    libc.acl_free.assert_not_called()


def test_macos_export_acl_snapshot_serializes_native_acl(monkeypatch):
    """The macOS security snapshot compares native ACL text across copies."""
    import ctypes

    libc = mock.MagicMock()
    libc.acl_get_file.return_value = 123
    libc.acl_free.return_value = 0

    def serialize(_acl, length_ref):
        length_ref._obj.value = 9
        return 456

    libc.acl_to_text.side_effect = serialize
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(ctypes, "set_errno", lambda value: None)
    monkeypatch.setattr(ctypes, "get_errno", lambda: 0)
    monkeypatch.setattr(
        ctypes, "string_at", lambda ptr, length=None: b"user:alice" if length else b"all"
    )

    assert magic_commands._macos_export_acl_snapshot("existing") == b"user:alice"
    assert libc.acl_get_file.call_args.args == (b"existing", 0x100)
    assert libc.acl_free.call_args_list[0].args == (456,)
    assert libc.acl_free.call_args_list[1].args == (123,)


def test_macos_export_acl_snapshot_ignores_absent_acl(monkeypatch):
    """A platform reporting no native ACL serializes as an empty snapshot."""
    import ctypes

    libc = mock.MagicMock()
    libc.acl_get_file.return_value = None
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(ctypes, "set_errno", lambda value: None)
    monkeypatch.setattr(ctypes, "get_errno", lambda: magic_commands.errno.ENODATA)

    assert magic_commands._macos_export_acl_snapshot("existing") == b""
    libc.acl_free.assert_not_called()


def test_macos_export_acl_snapshot_reports_serialization_errors(monkeypatch):
    """Unexpected native ACL errors fail instead of comparing empty snapshots."""
    import ctypes

    libc = mock.MagicMock()
    libc.acl_get_file.return_value = None
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(ctypes, "set_errno", lambda value: None)
    monkeypatch.setattr(ctypes, "get_errno", lambda: magic_commands.errno.EACCES)
    with pytest.raises(OSError):
        magic_commands._macos_export_acl_snapshot("existing")

    libc.acl_get_file.return_value = 123
    libc.acl_to_text.return_value = None
    monkeypatch.setattr(ctypes, "get_errno", lambda: 0)
    with pytest.raises(OSError):
        magic_commands._macos_export_acl_snapshot("existing")


@pytest.mark.parametrize("same_owner", [False, True])
def test_preserve_windows_staged_owner_sets_and_verifies_owner(
    monkeypatch, same_owner
):
    """Windows replacement preserves the destination owner before publication."""
    import ctypes
    from types import SimpleNamespace

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    state = {"staged_owner": 11 if same_owner else 22}

    def security_info(path, _kind, _info, owner_ref, _group, _dacl, _sacl, sd_ref):
        if path == "existing":
            owner_ref._obj.value = 11
        elif path == "staged":
            owner_ref._obj.value = state["staged_owner"]
        else:
            raise AssertionError(path)
        sd_ref._obj.value = 100
        return 0

    def set_owner(path, _kind, info, owner, _group, _dacl, _sacl):
        assert path == "staged"
        assert info == 1
        state["staged_owner"] = owner.value
        return 0

    advapi32.GetNamedSecurityInfoW.side_effect = security_info
    advapi32.SetNamedSecurityInfoW.side_effect = set_owner
    advapi32.EqualSid.side_effect = lambda left, right: left.value == right.value
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(ctypes, "WinError", lambda code: OSError(str(code)), raising=False)
    monkeypatch.setattr(
        magic_commands.os,
        "stat",
        lambda path: SimpleNamespace(st_uid=11 if state["staged_owner"] == 11 else 22),
    )

    magic_commands._preserve_staged_ownership(
        SimpleNamespace(st_uid=11), "staged", "existing"
    )

    assert state["staged_owner"] == 11
    assert advapi32.SetNamedSecurityInfoW.call_count == (0 if same_owner else 1)
    assert kernel32.LocalFree.call_count == (2 if same_owner else 3)


def test_preserve_windows_staged_owner_refuses_failed_transfer(monkeypatch):
    """A rejected Windows owner transfer aborts before any transcript is written."""
    import ctypes
    from types import SimpleNamespace

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    owners = {"existing": 11, "staged": 22}

    def security_info(path, _kind, _info, owner_ref, _group, _dacl, _sacl, sd_ref):
        owner_ref._obj.value = owners[path]
        sd_ref._obj.value = 100
        return 0

    advapi32.GetNamedSecurityInfoW.side_effect = security_info
    advapi32.SetNamedSecurityInfoW.return_value = 5
    advapi32.EqualSid.side_effect = lambda left, right: left.value == right.value
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(
        magic_commands.os, "stat", lambda path: SimpleNamespace(st_uid=22)
    )
    with pytest.raises(OSError, match="win32 5"):
        magic_commands._preserve_staged_ownership(
            SimpleNamespace(st_uid=11), "staged", "existing"
        )
    assert kernel32.LocalFree.call_count == 2


def test_windows_export_dacl_snapshot_serializes_sddl(monkeypatch):
    """The Windows security snapshot captures the DACL as SDDL."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.GetNamedSecurityInfoW.return_value = 0
    kernel32.LocalFree.return_value = 0

    seen = {}

    def convert(_descriptor, revision, info, sddl_ref, _length_ref):
        seen["info"] = info
        sddl_ref._obj.value = "O:BAG:SYD:(A;;FA;;;SY)"
        return 1

    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.side_effect = convert
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )

    assert (
        magic_commands._windows_export_dacl_snapshot("existing")
        == "O:BAG:SYD:(A;;FA;;;SY)"
    )
    assert advapi32.GetNamedSecurityInfoW.call_args.args[2] == 5
    assert seen["info"] == 5
    assert kernel32.LocalFree.call_count == 2


def test_windows_export_dacl_snapshot_reports_win32_failures(monkeypatch):
    """Win32 failures while reading the DACL raise and still free descriptors."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.GetNamedSecurityInfoW.return_value = 5
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False)
    with pytest.raises(OSError):
        magic_commands._windows_export_dacl_snapshot("existing")
    kernel32.LocalFree.assert_not_called()

    advapi32.GetNamedSecurityInfoW.return_value = 0
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.return_value = 0
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 123, raising=False)
    with pytest.raises(OSError):
        magic_commands._windows_export_dacl_snapshot("existing")
    kernel32.LocalFree.assert_called_once()


def test_save_message_refuses_native_macos_acl_transfer_failure(tmp_path):
    """A native ACL failure stops publication instead of dropping grants."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")

    with mock.patch.object(
        magic_commands,
        "_copy_macos_export_acl",
        side_effect=PermissionError("native ACL denied"),
    ), mock.patch.object(magic_commands.os, "replace") as replace:
        magic_commands.handle_save_message(interpreter, str(path))

    assert path.read_text(encoding="utf-8") == "old"
    replace.assert_not_called()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "ACL" in call.args[0] and "not overwriting" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_follows_chain_of_leaf_symlinks(tmp_path):
    """Export follows a chain of leaf symlinks and keeps every alias intact."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    target = tmp_path / "target.json"
    target.write_text("old", encoding="utf-8")
    middle = tmp_path / "middle.json"
    alias = tmp_path / "alias.json"
    try:
        middle.symlink_to(target)
        alias.symlink_to(middle)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")

    magic_commands.handle_save_message(interpreter, str(alias))

    assert alias.is_symlink()
    assert middle.is_symlink()
    assert json.loads(target.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_save_message_retries_interrupted_reservation_release_once(tmp_path):
    """Ctrl-C during owned cleanup retries with the same token before propagating."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    real_release = interpreter._release_owned_conversation_reservation
    calls = []

    def interrupt_once(reservation, content):
        calls.append((reservation, content))
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real_release(reservation, content)

    with mock.patch.object(
        interpreter,
        "_release_owned_conversation_reservation",
        side_effect=interrupt_once,
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(path))

    assert len(calls) == 2
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob("*.reserve")) == []


def test_save_message_treats_release_interrupt_after_unlink_as_cleanup(tmp_path):
    """Ctrl-C after the owned sentinel was unlinked still reports cleanup complete."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    interpreter._deferred_conversation_saves = {"pending": object()}
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    real_release = interpreter._release_owned_conversation_reservation
    attempts = []

    def unlink_then_interrupt(reservation, content):
        attempts.append((reservation, content))
        result = real_release(reservation, content)
        if len(attempts) == 1:
            raise KeyboardInterrupt
        return result

    with mock.patch.object(
        interpreter,
        "_flush_deferred_conversation_saves",
        return_value=None,
    ) as flush, mock.patch.object(
        interpreter,
        "_release_owned_conversation_reservation",
        side_effect=unlink_then_interrupt,
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(path))

    assert len(attempts) == 2
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob("*.reserve")) == []
    assert flush.call_count >= 1
    assert not any(
        "cleanup is unresolved" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_adopts_export_identity_through_case_insensitive_alias(tmp_path):
    """An export spelled differently adopts when the active name resolves its new inode."""
    name = "Chat__January_01_2025_12-00-00.json"
    active = tmp_path / name
    active.write_text("[]", encoding="utf-8")
    interpreter = OpenInterpreter(conversation_history=True, offline=True)
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.conversation_filename = name
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    old_identity = interpreter._conversation_file_identity

    with mock.patch(
        "interpreter.core.core.same_filesystem_path", return_value=False
    ):
        magic_commands.handle_save_message(interpreter, str(active))

    assert interpreter._conversation_file_identity != old_identity
    assert interpreter._conversation_file_identity == (
        active.stat().st_dev,
        active.stat().st_ino,
    )


def test_save_message_does_not_adopt_alias_hardlink_of_old_inode(tmp_path):
    """Replacing a hard-link alias leaves the active path on its old identity."""
    name = "Chat__January_01_2025_12-00-00.json"
    active = tmp_path / name
    active.write_text("[]", encoding="utf-8")
    alias = tmp_path / "chat-alias.json"
    try:
        os.link(active, alias)
    except OSError as exc:
        pytest.skip(f"hard links unavailable on this filesystem: {exc}")
    interpreter = OpenInterpreter(conversation_history=True, offline=True)
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.conversation_filename = name
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    old_identity = interpreter._conversation_file_identity

    with mock.patch(
        "interpreter.core.core.same_filesystem_path", return_value=False
    ):
        magic_commands.handle_save_message(interpreter, str(alias))

    assert interpreter._conversation_file_identity == old_identity
    assert active.stat().st_ino == old_identity[1]


def test_copy_macos_export_acl_rejects_ownership_mismatch(monkeypatch):
    """Transferring a native ACL between different owners is refused."""
    import ctypes

    libc = mock.MagicMock()
    libc.acl_get_file.return_value = 123
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(
        magic_commands.os,
        "stat",
        lambda path: SimpleNamespace(st_uid=1 if path == "existing" else 2, st_gid=2),
    )
    with pytest.raises(OSError, match="different file ownership"):
        magic_commands._copy_macos_export_acl("existing", "staged")


def test_save_message_refuses_destination_changed_during_export(tmp_path):
    """An indeterminate destination stat prevents overwriting a changed target."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    real_stat = magic_commands.os.stat
    calls = []

    def unstable_stat(target, *args, **kwargs):
        if os.path.abspath(target) == os.path.abspath(str(path)):
            calls.append(target)
            if len(calls) > 1:
                raise OSError("destination became inaccessible")
        return real_stat(target, *args, **kwargs)

    with mock.patch.object(magic_commands.os, "stat", side_effect=unstable_stat):
        magic_commands.handle_save_message(interpreter, str(path))

    assert path.read_text(encoding="utf-8") == "old"
    assert any(
        "changed during export" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_retries_release_errors_and_warns_unresolved(tmp_path):
    """OSError during owned release is retried once, then reported unresolved."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    attempts = []

    def failing_release(reservation, content):
        attempts.append(reservation)
        raise OSError("release blocked")

    with mock.patch.object(
        interpreter,
        "_release_owned_conversation_reservation",
        side_effect=failing_release,
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert len(attempts) == 2
    assert any(
        "cleanup is unresolved" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_reports_retry_failure_after_interrupt(tmp_path):
    """A Ctrl-C cleanup is retried; a retry OSError still propagates the interrupt."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    attempts = []

    def interrupting_release(reservation, content):
        attempts.append(reservation)
        if len(attempts) == 1:
            raise KeyboardInterrupt
        raise OSError("retry blocked")

    with mock.patch.object(
        interpreter,
        "_release_owned_conversation_reservation",
        side_effect=interrupting_release,
    ):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(path))

    assert len(attempts) == 2
    assert any(
        "cleanup is unresolved" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_flush_failure_and_uncommitted_cleanup_warning(tmp_path):
    """Deferred flush errors are reported, as is failed cleanup before publication."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]

    def fail_flush():
        raise RuntimeError("deferred write failed")

    interpreter._flush_deferred_conversation_saves = fail_flush
    first = tmp_path / "first.json"
    magic_commands.handle_save_message(interpreter, str(first))
    assert any(
        "Could not save a deferred conversation turn" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )

    interpreter._flush_deferred_conversation_saves = lambda: None
    interpreter._release_owned_conversation_reservation = lambda reservation, content: False
    second = tmp_path / "second.json"
    second.write_text("old", encoding="utf-8")
    with mock.patch.object(
        magic_commands.os, "replace", side_effect=OSError("replace failed")
    ):
        with pytest.raises(OSError, match="replace failed"):
            magic_commands.handle_save_message(interpreter, str(second))
    assert any(
        "Export did not overwrite the target, but reservation cleanup is unresolved"
        in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_skips_cleanup_when_no_release_hook_exists(tmp_path):
    """A minimal interpreter with only a reservation hook still exports cleanly."""
    reservation = str(tmp_path / "fake.reserve")
    interpreter = SimpleNamespace(
        messages=[{"role": "user", "type": "message", "content": "saved"}],
        display_message=mock.Mock(),
        _reservation_file_content=lambda _path: None,
        _reserve_conversation_path=lambda _path: reservation,
    )
    magic_commands.handle_save_message(interpreter, str(tmp_path / "export.json"))
    assert json.loads((tmp_path / "export.json").read_text(encoding="utf-8")) == (
        interpreter.messages
    )


def test_save_message_reports_reservation_failure(tmp_path):
    """A reservation OSError is reported without leaving the target overwritten."""
    interpreter = SimpleNamespace(
        messages=[{"role": "user", "type": "message", "content": "saved"}],
        display_message=mock.Mock(),
        _reserve_conversation_path=mock.Mock(side_effect=OSError("reserve failed")),
    )
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    magic_commands.handle_save_message(interpreter, str(path))
    assert path.read_text(encoding="utf-8") == "old"
    assert any(
        "Could not export messages" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_macos_acl_copy_clears_inherited_acl_and_preserves_errors(monkeypatch):
    """macOS ACL transfer clears absent source ACLs and reports transfer failures."""
    import ctypes
    from types import SimpleNamespace as NS

    state = {"errno": 0}

    def get_acl(path, kind):
        state["errno"] = magic_commands.errno.ENOENT
        return None

    delete_acl = mock.Mock(return_value=-1)
    delete_acl.side_effect = lambda path, kind: (
        state.__setitem__("errno", magic_commands.errno.ENODATA) or -1
    )
    libc = NS(
        acl_get_file=get_acl,
        acl_set_file=mock.Mock(return_value=0),
        acl_free=mock.Mock(return_value=0),
        acl_delete_file_np=delete_acl,
    )
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: libc)
    monkeypatch.setattr(
        ctypes, "set_errno", lambda value: state.__setitem__("errno", value)
    )
    monkeypatch.setattr(ctypes, "get_errno", lambda: state["errno"])
    magic_commands._copy_macos_export_acl("existing", "staged")
    assert delete_acl.call_count == 1

    def denied_delete(path, kind):
        state["errno"] = magic_commands.errno.EACCES
        return -1

    delete_acl.side_effect = denied_delete
    with pytest.raises(OSError, match="Cannot clear inherited macOS export ACL"):
        magic_commands._copy_macos_export_acl("existing", "staged")


def test_macos_acl_copy_reports_unreadable_acl_and_ownership_mismatch(
    monkeypatch, tmp_path
):
    """ACL copy refuses unreadable source ACLs and cross-ownership transfers."""
    import ctypes
    from types import SimpleNamespace as NS

    existing = tmp_path / "existing"
    staged = tmp_path / "staged"
    existing.write_text("old", encoding="utf-8")
    staged.write_text("new", encoding="utf-8")
    state = {"errno": 0}
    libc = NS(
        acl_get_file=mock.Mock(return_value=None),
        acl_set_file=mock.Mock(return_value=0),
        acl_free=mock.Mock(return_value=0),
    )
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: libc)
    monkeypatch.setattr(
        ctypes, "set_errno", lambda value: state.__setitem__("errno", value)
    )
    monkeypatch.setattr(ctypes, "get_errno", lambda: state["errno"])

    def unreadable(path, kind):
        state["errno"] = magic_commands.errno.EACCES
        return None

    libc.acl_get_file = unreadable
    with pytest.raises(OSError, match="Cannot read macOS export ACL"):
        magic_commands._copy_macos_export_acl(str(existing), str(staged))

    libc.acl_get_file = mock.Mock(return_value=object())
    real_stat = os.stat

    def mismatched_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        return NS(
            st_mode=result.st_mode,
            st_uid=1 if path == str(existing) else 2,
            st_gid=result.st_gid,
        )

    monkeypatch.setattr(magic_commands.os, "stat", mismatched_stat)
    with pytest.raises(OSError, match="different file ownership"):
        magic_commands._copy_macos_export_acl(str(existing), str(staged))

    monkeypatch.setattr(magic_commands.os, "stat", real_stat)

    def failed_set(path, kind, acl):
        state["errno"] = magic_commands.errno.EIO
        return -1

    libc.acl_set_file = failed_set
    with pytest.raises(OSError, match="Cannot transfer macOS export ACL"):
        magic_commands._copy_macos_export_acl(str(existing), str(staged))
    assert libc.acl_free.call_count == 2


def test_resolve_export_path_preserves_case_for_distinct_symlinks(tmp_path):
    """Case-distinct symlinks on a case-sensitive Windows directory are not a loop."""
    first = str(tmp_path / "Alias.json")
    second = str(tmp_path / "alias.json")
    target = str(tmp_path / "target.json")
    links = {first: "alias.json", second: "target.json"}

    def islink(path):
        return path in links

    with mock.patch.object(magic_commands.os.path, "islink", side_effect=islink), \
         mock.patch.object(
             magic_commands.os, "readlink", side_effect=lambda path: links[path]
         ), \
         mock.patch.object(
             magic_commands.os.path, "realpath", side_effect=lambda path: path
         ), \
         mock.patch.object(
             magic_commands.os.path, "normcase", side_effect=str.lower
         ), \
         mock.patch.object(
             magic_commands, "require_traversable_directory", lambda _path: None
         ):
        assert magic_commands._resolve_export_path(first) == target


def test_resolve_export_path_rejects_symlink_loop(tmp_path):
    """A self-referential export symlink is rejected instead of looping forever."""
    if not hasattr(os, "symlink"):
        pytest.skip("symlinks unavailable")
    link = tmp_path / "loop.json"
    try:
        link.symlink_to(link.name)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(OSError, match="Too many levels"):
        magic_commands._resolve_export_path(str(link))


def test_copy_macos_export_acl_removal_failure_aborts_before_exposure(monkeypatch):
    """A real native-ACL removal failure raises instead of publishing the export.

    Unsupported/absent ACL errors are ignored because the platform reports no
    removable extended ACL. Any other error propagates, so staging never reaches
    the rename/publication step with an unexpected inherited grant.
    """
    import sys
    from types import SimpleNamespace

    from interpreter.terminal_interface import magic_commands

    libc = SimpleNamespace()
    libc.acl_get_file = mock.Mock(return_value=None)
    libc.acl_set_file = mock.Mock(return_value=0)
    libc.acl_free = mock.Mock(return_value=0)
    libc.acl_delete_file_np = mock.Mock(return_value=-1)
    fake_ctypes = SimpleNamespace(
        CDLL=mock.Mock(return_value=libc),
        c_char_p=object,
        c_uint=object,
        c_void_p=object,
        c_int=object,
        set_errno=mock.Mock(),
        get_errno=mock.Mock(side_effect=[errno.ENOENT, 5]),
    )
    monkeypatch.setitem(sys.modules, "ctypes", fake_ctypes)
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    with pytest.raises(OSError, match="Cannot clear inherited macOS export ACL"):
        magic_commands._copy_macos_export_acl("existing.json", "staged.json")


def test_save_message_refuses_replacing_another_owners_acl_free_file(tmp_path):
    """Replacing an ACL-free file from another owner cannot transfer ownership."""
    if os.name == "nt":
        pytest.skip("POSIX ownership replacement applies on Unix hosts")
    from types import SimpleNamespace

    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    real_fstat = magic_commands.os.fstat
    seen = {"temp": False}

    def is_temp_fd(fd):
        try:
            info = real_fstat(fd)
        except OSError:
            return False
        for entry in tmp_path.iterdir():
            if not entry.name.startswith(".tmp-"):
                continue
            try:
                entry_stat = entry.stat()
            except OSError:
                continue
            if (entry_stat.st_dev, entry_stat.st_ino) == (
                info.st_dev,
                info.st_ino,
            ):
                return True
        return False

    def changed_temp_owner(fd):
        info = real_fstat(fd)
        if is_temp_fd(fd):
            seen["temp"] = True
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_uid=getattr(info, "st_uid", 0) + 1,
                st_gid=getattr(info, "st_gid", 0),
                st_dev=info.st_dev,
                st_ino=info.st_ino,
            )
        return info

    ordinary_fd = os.open(path, os.O_RDONLY)
    try:
        assert is_temp_fd(ordinary_fd) is False
    finally:
        os.close(ordinary_fd)

    with mock.patch.object(
        magic_commands.os, "fstat", side_effect=changed_temp_owner
    ), mock.patch.object(
        magic_commands.os, "fchown", side_effect=PermissionError("denied"),
        create=True,
    ), mock.patch.object(
        magic_commands.os, "chown", side_effect=PermissionError("denied")
    ):
        magic_commands.handle_save_message(interpreter, str(path))
    assert path.read_text(encoding="utf-8") == "old"
    assert seen["temp"] is True
    assert any(
        "ownership" in call.args[0] and "not overwriting" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    assert list(tmp_path.glob(".tmp-*")) == []


def test_save_message_writes_private_staged_bytes_before_copying_permissions(tmp_path):
    """Reader grants are copied only after transcript bytes are written privately."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    observed = []
    original = magic_commands._preserve_staged_ownership

    def observe(existing_stat, temp_path, *args, **kwargs):
        observed.append(open(temp_path, "rb").read())
        if os.name != "nt":
            assert stat.S_IMODE(os.stat(temp_path).st_mode) & 0o077 == 0
        return original(existing_stat, temp_path, *args, **kwargs)

    with mock.patch.object(
        magic_commands, "_preserve_staged_ownership", side_effect=observe
    ):
        magic_commands.handle_save_message(interpreter, str(path))
    assert len(observed) == 1
    assert json.loads(observed[0]) == interpreter.messages
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages


def test_copy_macos_export_acl_verifies_ignored_delete_left_no_acl(monkeypatch):
    """An empty extended ACL clears a grant when native deletion is unsupported."""
    import ctypes

    state = {"errno": 0, "cleared": False}
    libc = mock.MagicMock()

    def get_acl(path, kind):
        if path == b"existing.json":
            state["errno"] = errno.ENOENT
            return None
        if state["cleared"]:
            state["errno"] = errno.ENOENT
            return None
        state["errno"] = 0
        return 123

    def set_acl(path, kind, acl):
        state["cleared"] = True
        return 0

    libc.acl_get_file.side_effect = get_acl
    libc.acl_delete_file_np.side_effect = lambda path, kind: (
        state.__setitem__("errno", errno.ENOTSUP) or -1
    )
    libc.acl_init.return_value = 456
    libc.acl_set_file.side_effect = set_acl
    libc.acl_free.return_value = 0
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(
        ctypes, "set_errno", lambda value: state.__setitem__("errno", value)
    )
    monkeypatch.setattr(ctypes, "get_errno", lambda: state["errno"])
    magic_commands._copy_macos_export_acl("existing.json", "staged.json")
    libc.acl_init.assert_called_once_with(0)
    libc.acl_set_file.assert_called_once_with(b"staged.json", 0x100, 456)
    libc.acl_free.assert_any_call(123)
    libc.acl_free.assert_any_call(456)


def test_copy_macos_export_acl_accepts_empty_acl_object_after_clearing(monkeypatch):
    """A non-null zero-entry ACL read-back is empty, not a remaining grant."""
    import ctypes

    state = {"errno": 0, "reads": 0}
    libc = mock.MagicMock()

    def get_acl(path, kind):
        if path == b"existing.json":
            state["errno"] = errno.ENOENT
            return None
        state["reads"] += 1
        state["errno"] = 0
        return 123 if state["reads"] == 1 else 789

    entries = {"calls": 0}

    def get_entry(acl, first, entry_ptr):
        entries["calls"] += 1
        if entries["calls"] == 1:
            entry_ptr._obj.value = 1
            state["errno"] = 0
            return 0
        state["errno"] = errno.EINVAL
        return -1

    libc.acl_get_file.side_effect = get_acl
    libc.acl_get_entry.side_effect = get_entry
    libc.acl_delete_file_np.side_effect = lambda path, kind: (
        state.__setitem__("errno", errno.ENOTSUP) or -1
    )
    libc.acl_init.return_value = 456
    libc.acl_set_file.return_value = 0
    libc.acl_free.return_value = 0
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(
        ctypes, "set_errno", lambda value: state.__setitem__("errno", value)
    )
    monkeypatch.setattr(ctypes, "get_errno", lambda: state["errno"])

    magic_commands._copy_macos_export_acl("existing.json", "staged.json")

    libc.acl_set_file.assert_called_once_with(b"staged.json", 0x100, 456)
    libc.acl_free.assert_any_call(123)
    libc.acl_free.assert_any_call(456)
    libc.acl_free.assert_any_call(789)


def test_copy_macos_export_acl_rejects_missing_fallback_api(monkeypatch):
    """Without an empty-ACL API an inherited grant still blocks staging."""
    import ctypes

    state = {"errno": 0}
    libc = mock.MagicMock()

    def get_acl(path, kind):
        state["errno"] = errno.ENOENT if path == b"existing.json" else 0
        return None if path == b"existing.json" else 123

    libc.acl_get_file.side_effect = get_acl
    libc.acl_delete_file_np.side_effect = lambda path, kind: (
        state.__setitem__("errno", errno.ENOTSUP) or -1
    )
    libc.acl_init = None
    libc.acl_free.return_value = 0
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(
        ctypes, "set_errno", lambda value: state.__setitem__("errno", value)
    )
    monkeypatch.setattr(ctypes, "get_errno", lambda: state["errno"])
    with pytest.raises(OSError, match="Inherited macOS export ACL remains"):
        magic_commands._copy_macos_export_acl("existing.json", "staged.json")
    libc.acl_free.assert_called_once_with(123)


def test_copy_macos_export_acl_reports_empty_acl_allocation_failure(monkeypatch):
    """Failure to allocate the empty ACL aborts publication with its errno."""
    import ctypes

    state = {"errno": 0}
    libc = mock.MagicMock()

    def get_acl(path, kind):
        state["errno"] = errno.ENOENT if path == b"existing.json" else 0
        return None if path == b"existing.json" else 123

    def fail_init(count):
        state["errno"] = errno.ENOMEM
        return 0

    libc.acl_get_file.side_effect = get_acl
    libc.acl_delete_file_np.side_effect = lambda path, kind: (
        state.__setitem__("errno", errno.ENOTSUP) or -1
    )
    libc.acl_init.side_effect = fail_init
    libc.acl_free.return_value = 0
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(
        ctypes, "set_errno", lambda value: state.__setitem__("errno", value)
    )
    monkeypatch.setattr(ctypes, "get_errno", lambda: state["errno"])
    with pytest.raises(OSError, match="Cannot clear inherited macOS export ACL"):
        magic_commands._copy_macos_export_acl("existing.json", "staged.json")
    libc.acl_free.assert_called_once_with(123)


def test_copy_macos_export_acl_rejects_grant_remaining_after_empty_set(monkeypatch):
    """A read-back grant after empty-ACL clearing still blocks publication."""
    import ctypes

    state = {"errno": 0}
    libc = mock.MagicMock()

    def get_acl(path, kind):
        state["errno"] = errno.ENOENT if path == b"existing.json" else 0
        return None if path == b"existing.json" else 123

    libc.acl_get_file.side_effect = get_acl
    libc.acl_delete_file_np.side_effect = lambda path, kind: (
        state.__setitem__("errno", errno.ENOTSUP) or -1
    )
    libc.acl_init.return_value = 456
    libc.acl_set_file.return_value = 0
    libc.acl_free.return_value = 0
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(
        ctypes, "set_errno", lambda value: state.__setitem__("errno", value)
    )
    monkeypatch.setattr(ctypes, "get_errno", lambda: state["errno"])
    with pytest.raises(OSError, match="Inherited macOS export ACL remains"):
        magic_commands._copy_macos_export_acl("existing.json", "staged.json")
    assert libc.acl_free.call_count == 3
    libc.acl_free.assert_any_call(456)


def test_copy_macos_export_acl_reports_empty_acl_fallback_failure(monkeypatch):
    """A failed empty-ACL fallback still blocks publication and frees handles."""
    import ctypes

    state = {"errno": 0}
    libc = mock.MagicMock()

    def get_acl(path, kind):
        state["errno"] = errno.ENOENT if path == b"existing.json" else 0
        return None if path == b"existing.json" else 123

    def set_acl(path, kind, acl):
        state["errno"] = errno.EACCES
        return -1

    libc.acl_get_file.side_effect = get_acl
    libc.acl_delete_file_np.side_effect = lambda path, kind: (
        state.__setitem__("errno", errno.ENOTSUP) or -1
    )
    libc.acl_init.return_value = 456
    libc.acl_set_file.side_effect = set_acl
    libc.acl_free.return_value = 0
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(
        ctypes, "set_errno", lambda value: state.__setitem__("errno", value)
    )
    monkeypatch.setattr(ctypes, "get_errno", lambda: state["errno"])
    with pytest.raises(OSError, match="Cannot clear inherited macOS export ACL"):
        magic_commands._copy_macos_export_acl("existing.json", "staged.json")
    libc.acl_free.assert_any_call(123)
    libc.acl_free.assert_any_call(456)


def test_save_message_uses_refreshed_owner_stat_for_replacement_mode(tmp_path):
    """Restoring ownership refreshes the stat before choosing permissions."""
    if os.name == "nt":
        pytest.skip("POSIX ownership applies on Unix hosts")
    from types import SimpleNamespace

    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    os.chmod(path, 0o660)
    existing = os.stat(path)
    real_fstat = magic_commands.os.fstat
    state = {
        "uid": existing.st_uid + 1,
        "gid": existing.st_gid + 1,
        "restored": [],
    }

    def is_temp_fd(fd):
        try:
            info = real_fstat(fd)
        except OSError:
            return False
        for entry in tmp_path.iterdir():
            if not entry.name.startswith(".tmp-"):
                continue
            try:
                entry_stat = entry.stat()
            except OSError:
                continue
            if (entry_stat.st_dev, entry_stat.st_ino) == (
                info.st_dev,
                info.st_ino,
            ):
                return True
        return False

    def fake_fstat(fd):
        info = real_fstat(fd)
        if is_temp_fd(fd):
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_uid=state["uid"],
                st_gid=state["gid"],
                st_dev=info.st_dev,
                st_ino=info.st_ino,
            )
        return info

    def fake_fchown(fd, uid, gid):
        state["uid"] = uid
        state["gid"] = gid
        state["restored"].append((uid, gid))

    with mock.patch.object(
        magic_commands.os, "fstat", side_effect=fake_fstat
    ), mock.patch.object(
        magic_commands.os, "fchown", side_effect=fake_fchown, create=True
    ):
        magic_commands.handle_save_message(interpreter, str(path))
    assert state["restored"] == [(existing.st_uid, existing.st_gid)]
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o660
    assert not any(
        "not overwriting" in call.args[0] or "could not be preserved" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_adopts_staged_version_before_destination_read(tmp_path):
    """Export adoption uses the staged content version, not a later destination edit."""
    interpreter = OpenInterpreter(conversation_history=True, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "exported"}
    ]
    path = tmp_path / "export.json"
    key = interpreter._deferred_conversation_save_key(str(path))
    interpreter._deferred_conversation_saves = {
        key: (
            str(path),
            path.name,
            [],
            True,
            None,
            1,
            None,
            None,
            "queued-version",
        )
    }
    captured = {}
    initial_lifecycle = interpreter._conversation_lifecycle
    real_adopt = interpreter._adopt_exported_conversation_identity

    def spy(
        export_path,
        previous_identity,
        new_identity,
        content_version=None,
        expected_lifecycle=None,
    ):
        captured["version"] = content_version
        captured["lifecycle"] = expected_lifecycle
        if content_version is None:
            result = real_adopt(
                export_path,
                previous_identity,
                new_identity,
                expected_lifecycle=expected_lifecycle,
            )
        else:
            result = real_adopt(
                export_path,
                previous_identity,
                new_identity,
                content_version,
                expected_lifecycle=expected_lifecycle,
            )
        captured["deferred_version"] = interpreter._deferred_conversation_saves[key][8]
        return result

    real_replace = magic_commands.os.replace

    def replace_then_edit(source, destination):
        result = real_replace(source, destination)
        with open(destination, "w", encoding="utf-8") as file:
            json.dump(
                [
                    {
                        "role": "assistant",
                        "type": "message",
                        "content": "foreign edit",
                    }
                ],
                file,
            )
        return result

    with mock.patch.object(
        interpreter, "_adopt_exported_conversation_identity", side_effect=spy
    ), mock.patch.object(
        magic_commands.os, "replace", side_effect=replace_then_edit
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    destination_version = interpreter._conversation_file_version_at(str(path))
    assert captured["lifecycle"] is initial_lifecycle
    assert captured["version"] is not None
    assert captured["version"] != destination_version
    assert captured["deferred_version"] == captured["version"]
    assert json.loads(path.read_text(encoding="utf-8")) == [
        {
            "role": "assistant",
            "type": "message",
            "content": "foreign edit",
        }
    ]


def test_reject_windows_encrypted_replacement_only_rejects_efs_flag(monkeypatch):
    """Only the Windows EFS attribute blocks replacing an existing destination."""
    monkeypatch.setattr(magic_commands, "_windows_file_attributes", lambda _path: 0x80)
    magic_commands._reject_windows_encrypted_replacement("export.json")

    monkeypatch.setattr(
        magic_commands, "_windows_file_attributes", lambda _path: 0x4000
    )
    with pytest.raises(OSError, match="EFS-encrypted"):
        magic_commands._reject_windows_encrypted_replacement("export.json")


def test_export_security_snapshot_records_windows_efs_state(monkeypatch):
    """A destination gaining EFS encryption during export changes its snapshot."""
    monkeypatch.setattr(
        magic_commands,
        "os",
        SimpleNamespace(name="nt", getxattr=None, listxattr=None),
    )
    monkeypatch.setattr(magic_commands, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        magic_commands, "_windows_export_dacl_snapshot", lambda _path: ("dacl",)
    )
    monkeypatch.setattr(
        magic_commands,
        "_windows_export_integrity_label_snapshot",
        lambda _path: "S:(ML;;NR;;;ME)",
    )
    monkeypatch.setattr(
        magic_commands, "_windows_file_attributes", lambda _path: 0x4000
    )
    assert magic_commands._export_security_snapshot("export.json") == (
        ("windows", ("dacl",)),
        ("windows_label", "S:(ML;;NR;;;ME)"),
        ("windows_efs", True),
    )


def test_save_message_refuses_efs_encrypted_export_target(tmp_path, monkeypatch):
    """%save_message leaves an individually encrypted destination unchanged."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    monkeypatch.setattr(
        magic_commands, "_windows_file_attributes", lambda _path: 0x4000
    )

    magic_commands.handle_save_message(interpreter, str(path))

    assert path.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob(".tmp-*")) == []
    assert any(
        "EFS-encrypted" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_transfers_new_export_creation_acl_before_publication(
    tmp_path,
):
    """A new export receives its probe ACL and mode on the private staged inode."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "new-export.json"
    events = []
    real_dump = magic_commands.json.dump
    real_replace = magic_commands.os.replace

    def record_dump(value, file, *args, **kwargs):
        events.append("dump")
        return real_dump(value, file, *args, **kwargs)

    def record_replace(source, destination):
        events.append("replace")
        return real_replace(source, destination)

    def acl_names(source):
        if not os.path.basename(source).startswith(".oi-mode-"):
            return []
        assert os.path.exists(source)
        events.append("acl_names")
        return ["system.posix_acl_access"]

    def check_target(source, temp):
        assert os.path.exists(source)
        assert os.path.basename(temp).startswith(".tmp-")
        assert os.path.exists(temp)
        assert os.path.abspath(temp) != os.path.abspath(str(path))

    def copy_acl(source, temp):
        check_target(source, temp)
        events.append(("copy_acl", source, temp))

    def copy_macos(source, temp, temp_fd=None):
        check_target(source, temp)
        assert temp_fd is not None
        events.append(("copy_macos", source, temp))

    def copy_windows(source, temp):
        check_target(source, temp)
        events.append(("copy_windows", source, temp))

    with mock.patch.object(
        magic_commands.json, "dump", side_effect=record_dump
    ), mock.patch.object(
        magic_commands.os, "replace", side_effect=record_replace
    ), mock.patch.object(
        magic_commands, "_export_acl_names", side_effect=acl_names
    ), mock.patch.object(
        magic_commands, "_copy_export_acl", side_effect=copy_acl
    ), mock.patch.object(
        magic_commands, "_copy_macos_export_acl", side_effect=copy_macos
    ), mock.patch.object(
        magic_commands, "_copy_windows_export_dacl", side_effect=copy_windows
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert events[0] == "dump"
    assert events[1] == "acl_names"
    transferred = [event for event in events[2:] if isinstance(event, tuple)]
    assert [event[0] for event in transferred] == [
        "copy_acl",
        "copy_macos",
        "copy_windows",
    ]
    assert events[-1] == "replace"
    for _kind, source, temp in transferred:
        assert os.path.basename(source).startswith(".oi-mode-")
        assert os.path.basename(temp).startswith(".tmp-")
        assert os.path.abspath(temp) != os.path.abspath(str(path))
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob(".oi-mode-*")) == []
    assert list(tmp_path.glob(".tmp-*")) == []


def test_save_message_cleans_new_export_probe_when_acl_copy_fails(tmp_path):
    """A failed new-destination ACL transfer removes its probe and refuses export."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "new-export.json"
    with mock.patch.object(
        magic_commands,
        "_export_acl_names",
        lambda source: (
            ["system.posix_acl_access"]
            if os.path.basename(source).startswith(".oi-mode-")
            else []
        ),
    ), mock.patch.object(
        magic_commands,
        "_copy_export_acl",
        side_effect=PermissionError("acl denied"),
    ):
        magic_commands.handle_save_message(interpreter, str(path))
    assert not path.exists()
    assert list(tmp_path.glob(".oi-mode-*")) == []
    assert list(tmp_path.glob(".tmp-*")) == []
    assert any(
        "permissions or ACL could not be set" in call.args[0]
        and "not overwriting" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_applies_new_export_policy_before_failed_replace(tmp_path):
    """A failed publication still applied creation policy only to the staged inode."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "new-export.json"
    copied = []

    with mock.patch.object(
        magic_commands,
        "_export_acl_names",
        lambda source: (
            ["system.posix_acl_access"]
            if os.path.basename(source).startswith(".oi-mode-")
            else []
        ),
    ), mock.patch.object(
        magic_commands,
        "_copy_export_acl",
        side_effect=lambda source, target: copied.append(("posix", target)),
    ), mock.patch.object(
        magic_commands,
        "_copy_macos_export_acl",
        side_effect=lambda source, target, *args, **kwargs: copied.append(
            ("macos", target)
        ),
    ), mock.patch.object(
        magic_commands,
        "_copy_windows_export_dacl",
        side_effect=lambda source, target: copied.append(("windows", target)),
    ), mock.patch.object(
        magic_commands.os, "replace", side_effect=OSError("replace denied")
    ):
        with pytest.raises(OSError, match="replace denied"):
            magic_commands.handle_save_message(interpreter, str(path))

    assert [name for name, _target in copied] == ["posix", "macos", "windows"]
    for _name, target in copied:
        assert os.path.basename(target).startswith(".tmp-")
        assert os.path.abspath(target) != os.path.abspath(str(path))
    assert not path.exists()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []


def test_save_message_releases_reservation_when_probe_cleanup_interrupts(tmp_path):
    """Ctrl-C while removing a creation probe still releases and flushes deferred saves."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    interpreter._flush_deferred_conversation_saves = mock.Mock()
    path = tmp_path / "new-export.json"
    real_unlink = os.unlink

    def interrupt_probe_unlink(target):
        if os.path.basename(target).startswith(".oi-mode-"):
            raise KeyboardInterrupt
        return real_unlink(target)

    with mock.patch.object(magic_commands.os, "unlink", side_effect=interrupt_probe_unlink):
        with pytest.raises(KeyboardInterrupt):
            magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob("*.reserve")) == []
    interpreter._flush_deferred_conversation_saves.assert_called_once_with()


def test_save_message_preserves_new_export_creation_permissions(tmp_path):
    """A new export stays private while written then receives the umask-derived mode."""
    if os.name == "nt":
        pytest.skip("POSIX mode bits are not meaningful on Windows")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "new-export.json"
    seen = {}
    real_dump = magic_commands.json.dump

    def inspect_staged_mode(value, handle, *args, **kwargs):
        seen["staged"] = stat.S_IMODE(os.fstat(handle.fileno()).st_mode)
        return real_dump(value, handle, *args, **kwargs)

    previous_umask = os.umask(0o027)
    try:
        with mock.patch.object(
            magic_commands.json, "dump", side_effect=inspect_staged_mode
        ):
            magic_commands.handle_save_message(interpreter, str(path))
    finally:
        os.umask(previous_umask)

    assert seen["staged"] == 0o600
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    assert list(tmp_path.glob(".oi-mode-*")) == []
    assert list(tmp_path.glob(".tmp-*")) == []


def test_reject_windows_encrypted_snapshot_rejects_encrypted_baseline():
    """An encrypted snapshot cannot become the accepted policy baseline."""
    magic_commands._reject_windows_encrypted_snapshot(
        (("windows_efs", False),), "export.json"
    )
    with pytest.raises(OSError, match="EFS-encrypted"):
        magic_commands._reject_windows_encrypted_snapshot(
            (("windows_efs", True),), "export.json"
        )


def test_save_message_refuses_efs_enabled_after_initial_check(tmp_path, monkeypatch):
    """An export whose baseline gains EFS after the first check is refused."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    monkeypatch.setattr(
        magic_commands, "_windows_file_attributes", lambda _path: 0
    )
    monkeypatch.setattr(
        magic_commands,
        "_export_security_snapshot",
        lambda _path: (("windows_efs", True),),
    )

    magic_commands.handle_save_message(interpreter, str(path))

    assert path.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "EFS-encrypted" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_preserve_staged_ownership_windows_requires_existing_path(monkeypatch):
    """Windows ownership transfer needs the destination path to read its owner."""
    temp = SimpleNamespace(st_uid=1, st_gid=1)
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(magic_commands.os, "stat", lambda _path: temp)

    with pytest.raises(OSError, match="cannot be checked without its path") as exc_info:
        magic_commands._preserve_staged_ownership(SimpleNamespace(), "staged")

    assert exc_info.value.errno == errno.EPERM


def test_preserve_staged_ownership_returns_temp_stat_without_owner_ids(monkeypatch):
    """An existing stat without POSIX owner ids leaves the staged inode unchanged."""
    temp = SimpleNamespace(st_uid=1, st_gid=2)
    monkeypatch.setattr(magic_commands.os, "name", "posix")
    monkeypatch.setattr(magic_commands.os, "stat", lambda _path: temp)

    result = magic_commands._preserve_staged_ownership(
        SimpleNamespace(st_mode=0o100644), "staged"
    )

    assert result is temp


def test_preserve_staged_ownership_refuses_missing_chown(monkeypatch):
    """A different owner with no chown primitive aborts before publication."""
    temp = SimpleNamespace(st_uid=2, st_gid=2)
    existing = SimpleNamespace(st_uid=1, st_gid=1)
    monkeypatch.setattr(magic_commands.os, "name", "posix")
    monkeypatch.setattr(magic_commands.os, "stat", lambda _path: temp)
    monkeypatch.setattr(magic_commands.os, "chown", None, raising=False)

    with pytest.raises(OSError, match="different file ownership") as exc_info:
        magic_commands._preserve_staged_ownership(existing, "staged")

    assert exc_info.value.errno == errno.EPERM


def test_clear_macos_staged_acl_loaded_without_delete_primitive():
    """A missing native delete API still verifies that no ACL remains."""
    libc = SimpleNamespace()
    acl_get_file = mock.Mock(return_value=None)
    acl_free = mock.Mock()
    fake_ctypes = SimpleNamespace(
        set_errno=mock.Mock(),
        get_errno=mock.Mock(return_value=errno.ENOENT),
    )

    magic_commands._clear_macos_staged_acl_loaded(
        fake_ctypes, libc, acl_get_file, acl_free, 0x00000100, "staged"
    )

    acl_get_file.assert_called_once_with(b"staged", 0x00000100)
    acl_free.assert_not_called()


def test_clear_macos_staged_acl_loaded_rejects_unexpected_verification_error():
    """An unexpected read-back errno is reported instead of assuming no ACL."""
    libc = SimpleNamespace()
    acl_get_file = mock.Mock(return_value=None)
    fake_ctypes = SimpleNamespace(
        set_errno=mock.Mock(),
        get_errno=mock.Mock(return_value=errno.EACCES),
    )

    with pytest.raises(
        OSError, match="Cannot verify inherited macOS export ACL removal"
    ) as exc_info:
        magic_commands._clear_macos_staged_acl_loaded(
            fake_ctypes,
            libc,
            acl_get_file,
            mock.Mock(),
            0x00000100,
            "staged",
        )

    assert exc_info.value.errno == errno.EACCES


def test_macos_export_acl_snapshot_returns_empty_off_darwin(monkeypatch):
    """Non-macOS hosts contribute no native ACL snapshot entry."""
    monkeypatch.setattr(magic_commands.sys, "platform", "linux")

    assert magic_commands._macos_export_acl_snapshot("export.json") == b""


def test_windows_export_dacl_snapshot_returns_empty_off_windows(monkeypatch):
    """Non-Windows hosts contribute no SDDL snapshot entry."""
    monkeypatch.setattr(magic_commands.os, "name", "posix")

    assert magic_commands._windows_export_dacl_snapshot("export.json") == ""


def test_windows_file_attributes_handles_missing_and_win32_errors(monkeypatch):
    """Missing Windows paths read as None while other attribute failures raise."""
    import ctypes

    kernel32 = mock.MagicMock()
    kernel32.GetFileAttributesW.return_value = 0xFFFFFFFF
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes, "WinDLL", lambda *args, **kwargs: kernel32, raising=False
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 2, raising=False)

    assert magic_commands._windows_file_attributes("missing") is None

    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    with pytest.raises(OSError, match="win32 5"):
        magic_commands._windows_file_attributes("denied")

    kernel32.GetFileAttributesW.return_value = 0x4000
    assert magic_commands._windows_file_attributes("encrypted") == 0x4000

    monkeypatch.setattr(magic_commands.os, "name", "posix")
    assert magic_commands._windows_file_attributes("other") is None


def test_export_security_snapshot_supports_legacy_getxattr_and_skips_missing(
    monkeypatch,
):
    """Legacy positional xattr reads and vanishing ACL entries are handled."""
    calls = []
    monkeypatch.setattr(magic_commands.sys, "platform", "linux")
    monkeypatch.setattr(magic_commands.os, "name", "posix")
    monkeypatch.setattr(
        magic_commands,
        "_export_acl_names",
        lambda _path: ["a.legacy", "b.gone", "c.current"],
    )

    def getxattr(path, name, **kwargs):
        calls.append((name, kwargs))
        if name == "a.legacy":
            if kwargs:
                raise TypeError("follow_symlinks unsupported")
            return b"legacy"
        if name in ("b.gone", "security.selinux"):
            raise OSError(errno.ENODATA, "gone")
        return b"current"

    monkeypatch.setattr(magic_commands.os, "getxattr", getxattr, raising=False)

    assert magic_commands._export_security_snapshot("export.json") == (
        ("posix", (("a.legacy", b"legacy"), ("c.current", b"current"))),
    )
    assert calls[:2] == [
        ("a.legacy", {"follow_symlinks": False}),
        ("a.legacy", {}),
    ]


def test_export_security_snapshot_propagates_unexpected_getxattr_error(monkeypatch):
    """Unexpected ACL read failures abort snapshot capture."""
    monkeypatch.setattr(magic_commands.sys, "platform", "linux")
    monkeypatch.setattr(magic_commands.os, "name", "posix")
    monkeypatch.setattr(
        magic_commands, "_export_acl_names", lambda _path: ["system.posix_acl_access"]
    )

    def getxattr(_path, _name, **_kwargs):
        raise OSError(errno.EACCES, "denied")

    monkeypatch.setattr(magic_commands.os, "getxattr", getxattr, raising=False)

    with pytest.raises(OSError) as exc_info:
        magic_commands._export_security_snapshot("export.json")

    assert exc_info.value.errno == errno.EACCES


def test_new_export_creation_probe_retries_existing_probe_path(
    monkeypatch, tmp_path
):
    """A colliding probe name is retried with a fresh token."""
    real_open = os.open
    tokens = iter(["first", "second"])
    seen = []

    def open_probe(path, flags, mode):
        seen.append(path)
        if len(seen) == 1:
            raise FileExistsError("probe collision")
        return real_open(path, flags, mode)

    monkeypatch.setattr(magic_commands.os, "open", open_probe)
    monkeypatch.setattr(magic_commands.secrets, "token_hex", lambda _size: next(tokens))

    probe, mode = magic_commands._new_export_creation_probe(str(tmp_path))
    try:
        assert seen[0].endswith(".oi-mode-first")
        assert probe.endswith(".oi-mode-second")
        assert os.path.exists(probe)
        assert isinstance(mode, int)
    finally:
        os.unlink(probe)


def test_new_export_creation_probe_removes_failed_probe(monkeypatch):
    """A failure after probe creation unlinks it even when cleanup also fails."""
    close = mock.Mock()
    unlink = mock.Mock(side_effect=OSError("unlink denied"))
    fake_os = SimpleNamespace(
        O_WRONLY=os.O_WRONLY,
        O_CREAT=os.O_CREAT,
        O_EXCL=os.O_EXCL,
        O_BINARY=getattr(os, "O_BINARY", 0),
        open=mock.Mock(return_value=77),
        fstat=mock.Mock(side_effect=RuntimeError("fstat failed")),
        close=close,
        unlink=unlink,
        path=os.path,
    )
    monkeypatch.setattr(magic_commands, "os", fake_os)

    with pytest.raises(RuntimeError, match="fstat failed"):
        magic_commands._new_export_creation_probe("/tmp/fake-export")

    fake_os.open.assert_called_once()
    close.assert_called_once_with(77)
    unlink.assert_called_once()


def test_new_export_creation_probe_exhausts_attempts(monkeypatch):
    """Repeated probe collisions fail with an EEXIST after bounded retries."""
    open_probe = mock.Mock(side_effect=FileExistsError("collision"))
    monkeypatch.setattr(magic_commands.os, "open", open_probe)

    with pytest.raises(OSError, match="Could not create a permission probe") as exc_info:
        magic_commands._new_export_creation_probe("/tmp/fake-export")

    assert exc_info.value.errno == errno.EEXIST
    assert open_probe.call_count == 100


def test_new_export_creation_mode_returns_mode_and_cleans_probe(tmp_path):
    """A successful mode probe removes its temporary file."""
    mode = magic_commands._new_export_creation_mode(str(tmp_path))

    assert isinstance(mode, int)
    assert list(tmp_path.glob(".oi-mode-*")) == []


def test_new_export_creation_mode_ignores_unlink_failure(monkeypatch):
    """A probe cleanup failure does not hide the probed creation mode."""
    monkeypatch.setattr(
        magic_commands,
        "_new_export_creation_probe",
        lambda _dir: ("/tmp/probe-not-real", 0o640),
    )
    unlink = mock.Mock(side_effect=OSError("cannot remove probe"))
    monkeypatch.setattr(magic_commands.os, "unlink", unlink)

    assert magic_commands._new_export_creation_mode("ignored") == 0o640
    unlink.assert_called_once_with("/tmp/probe-not-real")


def test_preserve_windows_staged_owner_returns_immediately_off_windows(monkeypatch):
    """Windows owner transfer is a no-op when the running platform is not Windows."""
    import ctypes

    monkeypatch.setattr(magic_commands.os, "name", "posix")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        mock.Mock(side_effect=AssertionError("must not load Win32 libraries")),
        raising=False,
    )

    assert magic_commands._preserve_windows_staged_owner("existing", "staged") is None


def test_preserve_windows_staged_owner_reports_owner_lookup_failure(monkeypatch):
    """A Win32 owner lookup failure aborts before staging ownership is touched."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.GetNamedSecurityInfoW.return_value = 5
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )

    with pytest.raises(OSError, match="win32 5"):
        magic_commands._preserve_windows_staged_owner("existing", "staged")

    advapi32.SetNamedSecurityInfoW.assert_not_called()
    kernel32.LocalFree.assert_not_called()


def test_preserve_windows_staged_owner_rejects_unverified_transfer(monkeypatch):
    """A successful Win32 owner-set call is still verified by reading it back."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    temp_owners = iter([22, 33])

    def security_info(
        path, _kind, _info, owner_ref, _group, _dacl, _sacl, descriptor_ref
    ):
        owner_ref._obj.value = 11 if path == "existing" else next(temp_owners)
        descriptor_ref._obj.value = 100
        return 0

    advapi32.GetNamedSecurityInfoW.side_effect = security_info
    advapi32.SetNamedSecurityInfoW.return_value = 0
    advapi32.EqualSid.side_effect = lambda left, right: left.value == right.value
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )

    with pytest.raises(OSError, match="did not preserve its ownership") as exc_info:
        magic_commands._preserve_windows_staged_owner("existing", "staged")

    assert exc_info.value.errno == errno.EPERM
    advapi32.SetNamedSecurityInfoW.assert_called_once()
    assert kernel32.LocalFree.call_count == 3


@pytest.mark.parametrize(
    "failure_stage",
    ["convert", "query", "missing_present", "missing_dacl", "set"],
)
def test_restrict_windows_export_dacl_reports_win32_failures(
    monkeypatch, failure_stage
):
    """Each Win32 failure while restricting a staged export aborts and frees handles."""
    import ctypes

    advapi32 = mock.MagicMock()
    kernel32 = mock.MagicMock()
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.return_value = (
        0 if failure_stage == "convert" else 1
    )

    def get_dacl(descriptor, present_ref, dacl_ref, defaulted_ref):
        if failure_stage == "query":
            return 0
        present_ref._obj.value = failure_stage != "missing_present"
        dacl_ref._obj.value = None if failure_stage == "missing_dacl" else 1234
        defaulted_ref._obj.value = False
        return 1

    advapi32.GetSecurityDescriptorDacl.side_effect = get_dacl
    advapi32.SetNamedSecurityInfoW.return_value = (
        5 if failure_stage == "set" else 0
    )
    monkeypatch.setattr(magic_commands.os, "name", "nt")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: advapi32 if "advapi" in args[0] else kernel32,
        raising=False,
    )
    monkeypatch.setattr(
        ctypes, "WinError", lambda code: OSError(f"win32 {code}"), raising=False
    )
    monkeypatch.setattr(
        ctypes,
        "get_last_error",
        lambda: {"convert": 11, "query": 12}.get(failure_stage, 0),
        raising=False,
    )

    with pytest.raises(OSError) as exc_info:
        magic_commands._restrict_windows_export_dacl("staged")

    if failure_stage in ("missing_present", "missing_dacl"):
        assert "no DACL" in str(exc_info.value)
        kernel32.LocalFree.assert_called_once()
    elif failure_stage == "convert":
        assert "win32 11" in str(exc_info.value)
        kernel32.LocalFree.assert_not_called()
    elif failure_stage == "query":
        assert "win32 12" in str(exc_info.value)
        kernel32.LocalFree.assert_called_once()
    else:
        assert "win32 5" in str(exc_info.value)
        kernel32.LocalFree.assert_called_once()


def test_save_message_reports_acl_setup_failure_before_serializing(tmp_path):
    """A staged ACL setup failure is reported before transcript bytes are written."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    dump = mock.Mock()

    with mock.patch.object(
        magic_commands, "_remove_export_acl", side_effect=OSError("acl failure")
    ), mock.patch.object(magic_commands.json, "dump", dump):
        magic_commands.handle_save_message(interpreter, str(path))

    dump.assert_not_called()
    assert not path.exists()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "permissions or ACL could not be preserved" in call.args[0]
        and "acl failure" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_refuses_target_when_security_recheck_errors(tmp_path):
    """An OSError while rechecking the destination policy blocks publication."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    calls = []

    def snapshot(_path):
        calls.append(_path)
        if len(calls) == 1:
            return (("baseline",),)
        raise OSError("snapshot failed")

    with mock.patch.object(
        magic_commands, "_export_security_snapshot", side_effect=snapshot
    ), mock.patch.object(magic_commands.os, "replace") as replace:
        magic_commands.handle_save_message(interpreter, str(path))

    replace.assert_not_called()
    assert len(calls) == 2
    assert path.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "permissions changed during export" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_reports_new_export_probe_failure(tmp_path):
    """Failure to create the new-destination probe refuses the export."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    path = tmp_path / "export.json"

    with mock.patch.object(
        magic_commands,
        "_new_export_creation_probe",
        side_effect=OSError("probe denied"),
    ), mock.patch.object(magic_commands.os, "replace") as replace:
        magic_commands.handle_save_message(interpreter, str(path))

    replace.assert_not_called()
    assert not path.exists()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []
    assert any(
        "permissions or ACL could not be set" in call.args[0]
        and "probe denied" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_adopts_without_content_version_when_hook_missing(tmp_path):
    """Adoption still works when the interpreter lacks a version hook."""
    interpreter = _export_stub()
    adopt = interpreter._adopt_exported_conversation_identity
    path = tmp_path / "export.json"

    magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    adopt.assert_called_once()
    args, kwargs = adopt.call_args
    assert args[0] == str(path)
    assert args[1] is None
    assert isinstance(args[2], tuple) and len(args[2]) == 2
    assert kwargs == {"expected_lifecycle": None}


def test_save_message_refuses_new_export_when_staged_policy_fails(tmp_path):
    """A staged mode failure before publication leaves no target and no adoption."""
    interpreter = _export_stub()
    adopt = interpreter._adopt_exported_conversation_identity
    path = tmp_path / "export.json"

    with mock.patch.object(
        magic_commands,
        "_apply_staged_mode",
        side_effect=OSError("mode failed"),
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert not path.exists()
    adopt.assert_not_called()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []
    assert any(
        "permissions or ACL could not be set" in call.args[0]
        and "mode failed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_preserves_existing_file_when_staged_policy_fails(tmp_path):
    """A staged mode failure preserves the previous destination contents."""
    interpreter = _export_stub()
    adopt = interpreter._adopt_exported_conversation_identity
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")

    with mock.patch.object(
        magic_commands,
        "_apply_staged_mode",
        side_effect=OSError("mode failed"),
    ):
        magic_commands.handle_save_message(interpreter, str(path))

    assert path.read_text(encoding="utf-8") == "old"
    adopt.assert_not_called()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []
    assert any(
        "permissions or ACL could not be preserved" in call.args[0]
        and "mode failed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_save_message_refuses_unprotected_writable_directory(tmp_path):
    """Publication refuses a non-sticky group/world-writable POSIX directory."""
    if os.name == "nt":
        pytest.skip("POSIX directory mode policy applies on Unix hosts")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "new"}]
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    path = shared / "export.json"
    try:
        magic_commands.handle_save_message(interpreter, str(path))
    finally:
        shared.chmod(0o700)

    assert not path.exists()
    assert list(shared.glob(".tmp-*")) == []
    assert list(shared.glob(".oi-mode-*")) == []
    assert list(shared.glob("*.reserve")) == []
    assert any(
        "writable by other users" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


def test_verify_staged_file_rejects_replaced_pathname(tmp_path):
    """Inode verification rejects a staged pathname replaced by another file."""
    path = tmp_path / "staged"
    path.write_text("first", encoding="utf-8")
    original = os.stat(path)
    foreign = tmp_path / "foreign"
    foreign.write_text("foreign", encoding="utf-8")
    os.replace(foreign, path)

    with pytest.raises(OSError, match="Staged file was replaced"):
        magic_commands._verify_staged_file(
            str(path), (original.st_dev, original.st_ino)
        )


def test_save_message_refuses_replaced_staging_inode_before_publish(
    tmp_path,
):
    """A staged pathname swapped before publication is never published."""
    if os.name == "nt":
        pytest.skip("Windows denies replacing a file that is open")
    interpreter = _export_stub()
    adopt = interpreter._adopt_exported_conversation_identity
    path = tmp_path / "export.json"
    path.write_text("old", encoding="utf-8")
    original = magic_commands._preserve_staged_ownership

    def swap_staged(existing_stat, temp_path, existing_path=None, temp_fd=None):
        result = original(
            existing_stat,
            temp_path,
            existing_path,
            temp_fd=temp_fd,
        )
        foreign = tmp_path / "foreign.json"
        foreign.write_text("foreign", encoding="utf-8")
        os.replace(str(foreign), temp_path)
        return result

    with mock.patch.object(
        magic_commands,
        "_preserve_staged_ownership",
        side_effect=swap_staged,
    ):
        with pytest.raises(OSError, match="Staged file was replaced"):
            magic_commands.handle_save_message(interpreter, str(path))

    assert path.read_text(encoding="utf-8") == "old"
    adopt.assert_not_called()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []


def test_save_message_adopts_new_export_interrupted_after_replace(
    tmp_path, monkeypatch
):
    """An interrupt after replace still adopts the completed new export."""
    interpreter = _export_stub()
    adopt = interpreter._adopt_exported_conversation_identity
    path = tmp_path / "export.json"
    real_replace = os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    monkeypatch.setattr(magic_commands.os, "replace", replace_then_interrupt)

    with pytest.raises(KeyboardInterrupt):
        magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    adopt.assert_called_once()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []
    messages = [call.args[0] for call in interpreter.display_message.call_args_list]
    assert not any("Could not remove newly exported file" in msg for msg in messages)


def test_save_message_cleans_new_export_when_staged_policy_interrupted(
    tmp_path, monkeypatch
):
    """Ctrl-C during staged policy setup removes the temp file and probe."""
    interpreter = _export_stub()
    adopt = interpreter._adopt_exported_conversation_identity
    path = tmp_path / "export.json"

    def interrupt_policy(_temp_path, _mode, temp_fd=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        magic_commands, "_apply_staged_mode", interrupt_policy
    )

    with pytest.raises(KeyboardInterrupt):
        magic_commands.handle_save_message(interpreter, str(path))

    assert not path.exists()
    adopt.assert_not_called()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_save_message_refuses_export_when_windows_dacl_retainer_fails(
    tmp_path, monkeypatch
):
    """Failure to retain WRITE_DAC refuses publication before writing the transcript."""
    interpreter = _export_stub()
    path = tmp_path / "export.json"
    real_os = magic_commands.os

    class FakeOS:
        name = "nt"

        def __getattr__(self, name):
            return getattr(real_os, name)

    monkeypatch.setattr(magic_commands, "os", FakeOS())
    monkeypatch.setattr(
        magic_commands,
        "_open_windows_export_dacl_retainer",
        mock.Mock(side_effect=OSError("write dac denied")),
    )

    magic_commands.handle_save_message(interpreter, str(path))

    assert not path.exists()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert any(
        "write dac denied" in call.args[0]
        for call in interpreter.display_message.call_args_list
        if call.args
    )


def test_save_message_reports_windows_temp_stat_failure_during_cleanup(
    tmp_path, monkeypatch
):
    """A Windows temp cleanup stat error is reported before unlinking the temp file."""
    interpreter = _export_stub()
    path = tmp_path / "export.json"
    real_stat = os.stat

    class CleanupStatFailOS:
        name = "nt"

        def __init__(self):
            self.failed = False

        def __getattr__(self, name):
            return getattr(os, name)

        def replace(self, source, destination):
            self.failed = True
            raise OSError("replace failed")

        def stat(self, target, *args, **kwargs):
            if self.failed and os.path.basename(str(target)).startswith(".tmp-"):
                raise OSError("stat failed")
            return real_stat(target, *args, **kwargs)

    fake_os = CleanupStatFailOS()
    monkeypatch.setattr(magic_commands, "os", fake_os)
    monkeypatch.setattr(
        magic_commands, "_restrict_windows_export_dacl", lambda _temp: None
    )
    monkeypatch.setattr(
        magic_commands, "_copy_windows_export_dacl", lambda *_args: None
    )
    monkeypatch.setattr(
        magic_commands,
        "_windows_export_dacl_snapshot",
        lambda _path: "O:BAG:SYD:AI(A;;FA;;;OW)",
    )

    with pytest.raises(OSError, match="replace failed"):
        magic_commands.handle_save_message(interpreter, str(path))

    assert fake_os.failed
    assert not path.exists()
    assert list(tmp_path.glob(".tmp-*")) == []
    assert list(tmp_path.glob(".oi-mode-*")) == []
    assert any(
        "Could not remove temporary export file" in call.args[0]
        and "stat failed" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )


@pytest.mark.parametrize(
    "cleanup_error, expect_report",
    [
        (FileNotFoundError("probe vanished"), False),
        (PermissionError("probe denied"), True),
    ],
)
def test_save_message_ignores_or_reports_probe_cleanup_failures(
    tmp_path, monkeypatch, cleanup_error, expect_report
):
    """A vanished creation probe is ignored while other cleanup failures are shown."""
    interpreter = _export_stub()
    path = tmp_path / "export.json"
    real_unlink = os.unlink

    def fail_probe_unlink(target):
        if os.path.basename(str(target)).startswith(".oi-mode-"):
            raise cleanup_error
        return real_unlink(target)

    monkeypatch.setattr(magic_commands.os, "unlink", fail_probe_unlink)

    magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages
    reported = any(
        "Could not remove temporary permission probe" in call.args[0]
        for call in interpreter.display_message.call_args_list
    )
    assert reported is expect_report


def test_save_message_skips_release_when_content_present_but_no_release_hook(
    tmp_path,
):
    """A reservation with content but no release hooks is left to cleanup no-op."""
    path = tmp_path / "export.json"
    interpreter = SimpleNamespace(
        messages=[{"role": "user", "type": "message", "content": "saved"}],
        display_message=mock.Mock(),
        _reservation_file_content=lambda _path: "owner",
        _reserve_conversation_path=lambda _path: str(tmp_path / "fake.reserve"),
    )

    magic_commands.handle_save_message(interpreter, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == interpreter.messages


def test_handle_load_message_skips_missing_detached_queue_closer(tmp_path):
    """A detached output queue without a closer hook is simply dropped."""
    loaded_messages = [{"role": "user", "type": "message", "content": "loaded"}]
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps(loaded_messages), encoding="utf-8")
    detached = object()
    interpreter = SimpleNamespace(
        messages=[],
        display_message=mock.Mock(),
        _conversation_lock=threading.RLock(),
        _conversation_reset_locked=lambda _previous: detached,
    )

    magic_commands.handle_load_message(interpreter, str(loaded))

    assert interpreter.messages == loaded_messages
    assert interpreter.conversation_filename is None
    assert interpreter.responding is False
    assert not hasattr(interpreter, "_close_detached_output_queue")


def test_copy_macos_export_acl_uses_staged_descriptor(monkeypatch, tmp_path):
    """A retained staged descriptor keeps native ACL transfer on the opened inode."""
    import ctypes

    existing = tmp_path / "existing.json"
    staged = tmp_path / "staged.json"
    existing.write_text("old", encoding="utf-8")
    staged.write_text("new", encoding="utf-8")
    libc = mock.MagicMock()
    libc.acl_get_file.return_value = 123
    libc.acl_set_fd.return_value = 0
    libc.acl_free.return_value = 0
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(ctypes, "set_errno", lambda _value: None)
    monkeypatch.setattr(ctypes, "get_errno", lambda: 0)
    fd = os.open(staged, os.O_RDWR)
    try:
        magic_commands._copy_macos_export_acl(
            str(existing), str(staged), temp_fd=fd
        )
    finally:
        os.close(fd)

    libc.acl_set_fd.assert_called_once_with(fd, 123)
    libc.acl_set_file.assert_not_called()
    libc.acl_free.assert_called_once_with(123)


def test_clear_macos_staged_acl_uses_staged_descriptor(monkeypatch, tmp_path):
    """Clearing an inherited ACL through a descriptor avoids path swaps."""
    import ctypes

    staged = tmp_path / "staged.json"
    staged.write_text("new", encoding="utf-8")
    libc = mock.MagicMock()
    libc.acl_get_fd.return_value = None
    libc.acl_delete_fd_np.return_value = 0
    monkeypatch.setattr(magic_commands.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(ctypes, "set_errno", lambda _value: None)
    monkeypatch.setattr(ctypes, "get_errno", lambda: errno.ENODATA)
    fd = os.open(staged, os.O_RDWR)
    try:
        magic_commands._clear_macos_staged_acl(str(staged), temp_fd=fd)
    finally:
        os.close(fd)

    libc.acl_get_fd.assert_called_with(fd)
    libc.acl_delete_fd_np.assert_called_once_with(fd, 0x100)
    libc.acl_get_file.assert_not_called()
    libc.acl_delete_file_np.assert_not_called()
    libc.acl_delete_file.assert_not_called()
    libc.acl_set_file.assert_not_called()


@pytest.mark.skipif(os.name == "nt", reason="directory pinning is POSIX-only")
def test_save_message_releases_own_reservation_when_directory_moved_before_reserve(
    tmp_path,
):
    """A foreign sentinel in the original directory survives a pre-reserve move."""
    dir_a = tmp_path / "a"
    moved = tmp_path / "moved"
    dir_a.mkdir()
    foreign_in_original = dir_a / "export.json.reserve"
    foreign_in_original.write_text("foreign-owner", encoding="utf-8")
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    real_reserve = interpreter._reserve_conversation_path

    def reserve_in_replacement(path):
        dir_a.rename(moved)
        dir_a.mkdir()
        return real_reserve(path)

    with mock.patch.object(
        interpreter,
        "_reserve_conversation_path",
        side_effect=reserve_in_replacement,
    ):
        magic_commands.handle_save_message(interpreter, str(dir_a / "export.json"))

    assert (moved / "export.json.reserve").read_text(encoding="utf-8") == "foreign-owner"
    assert not (dir_a / "export.json.reserve").exists()
    assert not (moved / "export.json").exists()
    assert not (dir_a / "export.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="directory-relative cleanup is POSIX-only")
def test_save_message_cleans_temp_from_actual_directory_after_substitution(tmp_path):
    """Cleanup removes a staged file created in a substituted export directory."""
    export_dir = tmp_path / "out"
    moved_dir = tmp_path / "moved"
    export_dir.mkdir()
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    interpreter.messages = [{"role": "user", "type": "message", "content": "saved"}]
    real_mkstemp = magic_commands.tempfile.mkstemp

    def substitute_before_mkstemp(*args, **kwargs):
        export_dir.rename(moved_dir)
        export_dir.mkdir()
        return real_mkstemp(*args, **kwargs)

    with mock.patch.object(
        magic_commands.tempfile,
        "mkstemp",
        side_effect=substitute_before_mkstemp,
    ):
        magic_commands.handle_save_message(interpreter, str(export_dir / "export.json"))

    assert list(moved_dir.glob(".tmp-*.tmp")) == []
    assert list(export_dir.glob(".tmp-*.tmp")) == []
    assert list(moved_dir.glob("*.reserve")) == []
    assert list(export_dir.glob("*.reserve")) == []
    assert not (moved_dir / "export.json").exists()
    assert not (export_dir / "export.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX publication directory checks")
def test_require_safe_publication_directory_rejects_regular_file(tmp_path):
    """A non-directory publication path is rejected before staging a replacement."""
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")

    with pytest.raises(OSError) as caught:
        magic_commands._require_safe_publication_directory(str(target))

    assert caught.value.errno == errno.ENOTDIR


@pytest.mark.skipif(os.name == "nt", reason="POSIX staged identity checks")
def test_verify_staged_file_reports_missing_path_and_changed_descriptor(tmp_path):
    """Staged publication rejects a vanished path and a different open inode."""
    staged = tmp_path / "staged.txt"
    staged.write_text("payload", encoding="utf-8")
    identity = magic_commands.os.stat(staged)
    expected = (identity.st_dev, identity.st_ino)

    staged.unlink()
    with pytest.raises(OSError) as missing:
        magic_commands._verify_staged_file(str(staged), expected)
    assert missing.value.errno == errno.ENOENT

    staged.write_text("payload", encoding="utf-8")
    other = tmp_path / "other.txt"
    other.write_text("other", encoding="utf-8")
    expected = (magic_commands.os.stat(staged).st_dev, magic_commands.os.stat(staged).st_ino)
    with open(other, "rb") as other_file:
        with pytest.raises(OSError) as changed:
            magic_commands._verify_staged_file(str(staged), expected, other_file.fileno())
    assert changed.value.errno == errno.ESTALE


@pytest.mark.skipif(os.name == "nt", reason="POSIX ownership preservation")
def test_preserve_staged_ownership_handles_success_and_failures(monkeypatch):
    """Ownership preservation uses chown, verifies resulting ids, and reports refusals."""
    before = SimpleNamespace(st_uid=3, st_gid=4)
    preserved = SimpleNamespace(st_uid=1, st_gid=2)
    existing = SimpleNamespace(st_uid=1, st_gid=2)
    calls = []

    def record_chown(path, uid, gid):
        calls.append((path, uid, gid))

    fake_os = SimpleNamespace(
        name="posix",
        stat=lambda _path: before,
        chown=record_chown,
        fchown=None,
        fstat=lambda _fd: before,
    )
    monkeypatch.setattr(magic_commands, "os", fake_os)

    stats = iter([before, preserved])
    fake_os.stat = lambda _path: next(stats)
    result = magic_commands._preserve_staged_ownership(existing, "staged")
    assert result is preserved
    assert calls == [("staged", 1, 2)]

    fake_os.stat = lambda _path: before
    fake_os.chown = None
    with pytest.raises(OSError) as unavailable:
        magic_commands._preserve_staged_ownership(existing, "staged")
    assert unavailable.value.errno == errno.EPERM

    def fail_chown(*_args):
        raise OSError(errno.EIO, "denied")

    fake_os.chown = fail_chown
    with pytest.raises(OSError) as failed:
        magic_commands._preserve_staged_ownership(existing, "staged")
    assert failed.value.errno == errno.EIO

    fake_os.chown = lambda *_args: None
    stats = iter([before, SimpleNamespace(st_uid=9, st_gid=9)])
    fake_os.stat = lambda _path: next(stats)
    with pytest.raises(OSError) as mismatched:
        magic_commands._preserve_staged_ownership(existing, "staged")
    assert mismatched.value.errno == errno.EPERM

    fchown_calls = []

    def record_fchown(fd, uid, gid):
        fchown_calls.append((fd, uid, gid))

    fake_os.stat = lambda _path: before
    fake_os.fchown = record_fchown
    fstats = iter([before, preserved])
    fake_os.fstat = lambda _fd: next(fstats)
    result = magic_commands._preserve_staged_ownership(existing, "staged", temp_fd=7)
    assert result is preserved
    assert fchown_calls == [(7, 1, 2)]

    def fail_fchown(*_args):
        raise OSError(errno.EIO, "denied")

    fake_os.fchown = fail_fchown
    fake_os.fstat = lambda _fd: before
    with pytest.raises(OSError) as fd_failed:
        magic_commands._preserve_staged_ownership(existing, "staged", temp_fd=7)
    assert fd_failed.value.errno == errno.EIO


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="SELinux helpers are Linux-only"
)
def test_selinux_label_helpers_cover_fallback_and_error_paths(monkeypatch, tmp_path):
    """SELinux helpers tolerate missing xattrs, fallback calls, and verification errors."""
    staged = tmp_path / "staged.txt"
    staged.write_text("x", encoding="utf-8")
    sentinel = object()

    def legacy_getxattr(path, name, follow_symlinks=sentinel):
        if follow_symlinks is not sentinel:
            raise TypeError("keyword unsupported")
        return b"label"

    fake_os = SimpleNamespace(name="posix", getxattr=None, setxattr=None)
    monkeypatch.setattr(magic_commands, "os", fake_os)
    assert magic_commands._selinux_export_label(str(staged)) is None

    fake_os.getxattr = lambda *args, **kwargs: (
        (_ for _ in ()).throw(TypeError("keyword unsupported"))
        if kwargs
        else b"label"
    )
    assert magic_commands._selinux_export_label(str(staged)) == b"label"

    fake_os.getxattr = lambda *_args, **_kwargs: (
        (_ for _ in ()).throw(OSError(errno.ENODATA, "none"))
    )
    assert magic_commands._selinux_export_label(str(staged)) is None

    fake_os.getxattr = lambda *_args, **_kwargs: (
        (_ for _ in ()).throw(OSError(errno.EIO, "failed"))
    )
    with pytest.raises(OSError) as unreadable:
        magic_commands._selinux_export_label(str(staged))
    assert unreadable.value.errno == errno.EIO

    with pytest.raises(OSError) as unavailable:
        magic_commands._apply_selinux_export_label(b"label", str(staged))
    assert unavailable.value.errno == errno.ENOTSUP

    applied = []

    def legacy_setxattr(path, name, label, follow_symlinks=sentinel):
        if follow_symlinks is not sentinel:
            raise TypeError("keyword unsupported")
        applied.append((path, name, label))

    fake_os.setxattr = legacy_setxattr
    monkeypatch.setattr(magic_commands, "_selinux_export_label", lambda _path: b"label")
    magic_commands._apply_selinux_export_label(b"label", str(staged))
    assert applied == [(str(staged), magic_commands._SELINUX_XATTR_NAME, b"label")]


def test_macos_acl_helpers_cover_missing_primitives_and_unexpected_results():
    """Darwin ACL helpers reject missing primitives and unexpected iterator results."""

    class FakeCtypes:
        c_int = int
        c_void_p = staticmethod(lambda: None)

        def __init__(self, error=0):
            self.error = error

        def byref(self, value):
            return value

        def set_errno(self, _value):
            pass

        def get_errno(self):
            return self.error

    fake_ctypes = FakeCtypes()
    assert magic_commands._macos_acl_has_entries(
        fake_ctypes, SimpleNamespace(), None, "staged"
    )

    libc = SimpleNamespace(acl_get_entry=mock.Mock(return_value=-1))
    fake_ctypes.error = errno.EINVAL
    assert magic_commands._macos_acl_has_entries(
        fake_ctypes, libc, None, "staged"
    ) is False

    fake_ctypes.error = errno.EIO
    with pytest.raises(OSError, match="Cannot inspect inherited macOS export ACL"):
        magic_commands._macos_acl_has_entries(fake_ctypes, libc, None, "staged")

    fake_ctypes.error = 0
    libc.acl_get_entry = mock.Mock(return_value=2)
    with pytest.raises(OSError, match="Unexpected macOS ACL entry iterator result"):
        magic_commands._macos_acl_has_entries(fake_ctypes, libc, None, "staged")

    with pytest.raises(OSError, match="descriptor ACL reading is unavailable"):
        magic_commands._macos_acl_read_fd(
            fake_ctypes, SimpleNamespace(), 7, "staged"
        )

    with pytest.raises(OSError, match="descriptor ACL writing is unavailable"):
        magic_commands._macos_acl_write_fd(
            fake_ctypes, SimpleNamespace(), 7, "acl", "staged"
        )

    failing_write = SimpleNamespace(acl_set_fd=mock.Mock(return_value=-1))
    fake_ctypes.error = errno.EIO
    with pytest.raises(OSError, match="Cannot transfer macOS export ACL"):
        magic_commands._macos_acl_write_fd(
            fake_ctypes, failing_write, 7, "acl", "staged"
        )

    legacy_delete = SimpleNamespace(
        acl_delete_fd=mock.Mock(return_value=0),
    )
    delete = magic_commands._macos_acl_delete_fd(
        fake_ctypes, legacy_delete, 7, 0x100
    )
    assert delete is not None
    assert delete() == 0
    legacy_delete.acl_delete_fd.assert_called_once_with(7)

    assert (
        magic_commands._macos_acl_delete_fd(
            fake_ctypes, SimpleNamespace(), 7, 0x100
        )
        is None
    )
