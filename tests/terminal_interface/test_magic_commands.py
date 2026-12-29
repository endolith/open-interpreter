import json
from types import SimpleNamespace
from unittest import mock

import sys
from pathlib import Path

import pytest

from interpreter import OpenInterpreter
from interpreter.terminal_interface import magic_commands
from tests.helpers import TEST_LLM_MODEL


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
    }
    base.update(kwargs)
    return SimpleNamespace(**base)


class _TrackingLlm:
    """Minimal Llm stand-in whose model setter clears the loaded flag."""

    def __init__(self, model):
        self._model = model
        self._is_loaded = True

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, value):
        self._model = value
        self._is_loaded = False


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
    interpreter = OpenInterpreter(conversation_history_path=str(tmp_path))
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
    interpreter = OpenInterpreter(conversation_history_path=str(tmp_path))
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
    assert interpreter.auto_run_mode == "all"


def test_handle_model_switches_model_and_preserves_messages():
    """%model changes the active model without touching conversation history."""
    messages = [
        {"role": "user", "type": "message", "content": "hello"},
        {"role": "assistant", "type": "message", "content": "hi"},
    ]
    interpreter = _interpreter(messages=messages)
    magic_commands.handle_model(interpreter, "deepseek/deepseek-chat")
    assert interpreter.llm.model == "deepseek/deepseek-chat"
    assert interpreter.messages == messages
    assert "deepseek/deepseek-chat" in interpreter.display_message.call_args[0][0]


@pytest.mark.parametrize("arguments", ["", "   "])
def test_handle_model_without_argument_shows_current_model(arguments):
    """%model with no model name reports the current model and usage."""
    interpreter = _interpreter()
    magic_commands.handle_model(interpreter, arguments)
    text = interpreter.display_message.call_args[0][0]
    assert TEST_LLM_MODEL in text
    assert "%model <model-name>" in text
    assert interpreter.llm.model == TEST_LLM_MODEL


@pytest.mark.parametrize(
    "arguments",
    [
        "model with spaces",
        "bad//model",
        "/leading-slash",
        "trailing-slash/",
        "line\nbreak",
    ],
)
def test_handle_model_rejects_invalid_names_without_changing_model(arguments):
    """An invalid model name reports an error and leaves the conversation intact."""
    messages = [{"role": "user", "type": "message", "content": "keep me"}]
    interpreter = _interpreter(messages=messages)
    magic_commands.handle_model(interpreter, arguments)
    text = interpreter.display_message.call_args[0][0]
    assert "Invalid model name" in text
    assert "Current model is still" in text
    assert interpreter.llm.model == TEST_LLM_MODEL
    assert interpreter.messages == messages


def test_handle_model_uses_setter_and_resets_loaded_state():
    """%model assigns through the model setter so the new model gets loaded."""
    llm = _TrackingLlm("old/model")
    interpreter = _interpreter(llm=llm)
    magic_commands.handle_model(interpreter, "new/model")
    assert llm.model == "new/model"
    assert llm._is_loaded is False


def test_handle_model_same_model_is_noop():
    """%model with the active model reports it without resetting loaded state."""
    llm = _TrackingLlm("same/model")
    interpreter = _interpreter(llm=llm)
    magic_commands.handle_model(interpreter, "same/model")
    assert llm._is_loaded is True
    assert "Already using model" in interpreter.display_message.call_args[0][0]


def test_handle_magic_command_routes_model():
    """%model is dispatched through handle_magic_command's command switch."""
    interpreter = _interpreter()
    magic_commands.handle_magic_command(interpreter, "%model new/model")
    assert interpreter.llm.model == "new/model"


def test_handle_model_updates_already_injected_kernel_model():
    """%model mirrors the new model into an already-injected kernel toolbox."""
    interpreter = _interpreter()
    interpreter.terminal = SimpleNamespace(update_injected_kernel_model=mock.Mock())
    magic_commands.handle_model(interpreter, "new/model")
    interpreter.terminal.update_injected_kernel_model.assert_called_once_with()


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
    from interpreter.terminal_interface.utils import downloads_path as dp

    # The implementation branches on sys.platform, which is "win32" on the
    # Windows runner, so pin the non-Windows branch instead of inheriting it.
    monkeypatch.setattr(dp.sys, "platform", "linux")
    monkeypatch.setattr(
        dp.platformdirs, "user_downloads_dir", lambda: str(tmp_path / "Downloads")
    )
    downloads = magic_commands.get_downloads_path()
    assert downloads == str(tmp_path / "Downloads")
    assert (tmp_path / "Downloads").exists()


def test_get_downloads_path_windows(monkeypatch, tmp_path):
    """On Windows, get_downloads_path asks the shell for Downloads and creates the folder."""
    from interpreter.terminal_interface.utils import downloads_path as dp

    monkeypatch.setattr(dp.sys, "platform", "win32")
    monkeypatch.setattr(
        dp, "_windows_downloads_dir", lambda: str(tmp_path / "Downloads")
    )
    downloads = magic_commands.get_downloads_path()
    assert downloads == str(tmp_path / "Downloads")
    assert (tmp_path / "Downloads").exists()


@pytest.mark.skipif(
    sys.platform != "win32", reason="exercises the real SHGetKnownFolderPath call"
)
def test_get_downloads_path_windows_integration():
    """The real Windows lookup returns an existing Downloads folder.

    The test above pins the branch with a stub; this one covers the ctypes
    plumbing that stub deliberately replaces, with nothing monkeypatched.
    """
    from interpreter.terminal_interface.utils import downloads_path as dp

    downloads = dp.get_downloads_path()
    assert downloads
    assert Path(downloads).is_dir()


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
    assert "- `%model [model-name]`" in text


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
    interpreter.display_message.assert_called_with("**Removed code block.**")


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


def test_handle_help_lists_info_sections_one_per_line():
    """%help lists each %info section as its own command line."""
    interpreter = _interpreter()
    magic_commands.handle_help(interpreter, "")
    text = interpreter.display_message.call_args[0][0]
    for line in [
        "- `%info`:",
        "- `%info status`:",
        "- `%info model`:",
        "- `%info system`:",
        "- `%info prompt`:",
        "- `%info messages`:",
        "- `%info full`:",
    ]:
        assert line in text


@pytest.mark.parametrize("arguments", ["", "status", " status "])
def test_handle_info_defaults_to_status_summary(arguments):
    """%info with no section or the status section shows the short summary."""
    interpreter = _interpreter()
    with mock.patch(
        "interpreter.core.utils.system_debug_info.status_info",
        return_value="STATUS_TEXT",
    ) as status:
        magic_commands.handle_info(interpreter, arguments)
    status.assert_called_once_with(interpreter)
    interpreter.display_message.assert_called_once_with("STATUS_TEXT")


@pytest.mark.parametrize(
    "section, method",
    [
        ("model", "model_info"),
        ("system", "system_details_info"),
        ("prompt", "prompt_info"),
        ("messages", "messages_info"),
    ],
)
def test_handle_info_dispatches_detail_sections(section, method):
    """%info <section> calls the matching renderer and displays its output."""
    interpreter = _interpreter()
    with mock.patch(
        f"interpreter.core.utils.system_debug_info.{method}",
        return_value=f"SECTION_{section.upper()}",
    ) as renderer:
        magic_commands.handle_info(interpreter, section)

    if method == "system_details_info":
        renderer.assert_called_once_with()
    else:
        renderer.assert_called_once_with(interpreter)
    interpreter.display_message.assert_called_once_with(f"SECTION_{section.upper()}")


@pytest.mark.parametrize("arguments", ["full", "all"])
def test_handle_info_full_delegates_to_system_info(arguments):
    """%info full/all preserves the old verbose system report."""
    interpreter = _interpreter()
    with mock.patch("interpreter.core.utils.system_debug_info.system_info") as info:
        magic_commands.handle_info(interpreter, arguments)
    info.assert_called_once_with(interpreter)
    interpreter.display_message.assert_not_called()


def test_handle_info_unknown_section_shows_valid_sections():
    """An unknown %info section reports the name and usable options."""
    interpreter = _interpreter()
    magic_commands.handle_info(interpreter, "bogus")
    text = interpreter.display_message.call_args[0][0]
    assert "Unknown `%info` section: `bogus`" in text
    for section in ("status", "model", "system", "prompt", "messages", "full"):
        assert section in text


def test_handle_save_message_adds_json_extension(tmp_path):
    """%save_message appends .json when the path has no extension."""
    interpreter = _interpreter(messages=[{"role": "user", "content": "x"}])
    path = tmp_path / "out"
    magic_commands.handle_save_message(interpreter, str(path))
    assert path.with_suffix(".json").exists()


def test_handle_magic_command_runs_shell():
    """%% prefix runs the remainder as a shell command via computer.run."""
    interpreter = _interpreter()
    interpreter.toolbox = SimpleNamespace(run=mock.Mock())
    magic_commands.handle_magic_command(interpreter, "%% ls -la")
    import platform

    expected = "cmd" if platform.system() == "Windows" else "bash"
    interpreter.toolbox.run.assert_called_once_with(
        expected, "ls -la", stream=False, display=True
    )


def test_handle_magic_command_debug_redirects_to_verbose():
    """%debug is deprecated and redirects to handle_verbose after a short delay."""
    interpreter = _interpreter(verbose=False)
    with mock.patch.object(magic_commands.time, "sleep") as sleep:
        with mock.patch.object(magic_commands, "handle_verbose") as handle_verbose:
            magic_commands.handle_magic_command(interpreter, "%debug true")
    sleep.assert_called_once_with(1.5)
    handle_verbose.assert_called_once_with(interpreter, "true")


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

    export.assert_called_once_with(interpreter.messages, str(tmp_path / "chat.md"))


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


def test_handle_load_message_seeds_readline_history(tmp_path):
    """%load_message prefills readline history with the loaded conversation's prompts."""
    loaded = tmp_path / "loaded.json"
    messages = [
        {"role": "user", "type": "message", "content": "first question"},
        {"role": "assistant", "type": "message", "content": "answer"},
    ]
    loaded.write_text(json.dumps(messages))
    interpreter = _interpreter()

    with mock.patch(
        "interpreter.terminal_interface.terminal_interface._seed_readline_history_from_messages"
    ) as seed_history:
        magic_commands.handle_load_message(interpreter, str(loaded))

    seed_history.assert_called_once_with(messages)
