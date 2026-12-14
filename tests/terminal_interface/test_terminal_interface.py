import os
from unittest import mock

import pytest

from interpreter.terminal_interface.terminal_interface import terminal_interface


def _make_interpreter():
    """Build an interpreter stub that avoids TTY/LLM/network side effects.

    auto_run + offline skip the intro message, and the vision/OS flags are
    disabled so the render loop stays on the plain message/code-block paths.
    """
    interpreter = mock.MagicMock()
    interpreter.auto_run = True
    interpreter.offline = True
    interpreter.messages = []
    interpreter.plain_text_display = False
    interpreter.os = False
    interpreter.safe_mode = "off"
    interpreter.verbose = False
    interpreter.multi_line = False
    interpreter.max_output = 2000
    interpreter.debug = False
    interpreter.llm.supports_vision = False
    interpreter.llm.vision_renderer = None
    return interpreter


def test_terminal_interface_yields_chunks_and_renders_message_block():
    """terminal_interface yields each chat chunk and renders an assistant message block."""
    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a plain assistant message stream."""
        yield {"type": "message", "role": "assistant", "start": True}
        yield {"type": "message", "role": "assistant", "content": "hello"}
        yield {"type": "message", "role": "assistant", "end": True}

    interpreter.chat = chat

    chunks = list(terminal_interface(interpreter, "say hi"))

    assert chunks == [
        {"type": "message", "role": "assistant", "start": True},
        {"type": "message", "role": "assistant", "content": "hello"},
        {"type": "message", "role": "assistant", "end": True},
    ]


def test_terminal_interface_yields_chunks_and_renders_code_block():
    """terminal_interface yields each chat chunk and renders an assistant code block."""
    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a python code block stream."""
        yield {"type": "code", "role": "assistant", "start": True, "format": "python"}
        yield {"type": "code", "role": "assistant", "content": "x = 1\n"}
        yield {"type": "code", "role": "assistant", "end": True}

    interpreter.chat = chat

    chunks = list(terminal_interface(interpreter, "write code"))

    assert len(chunks) == 3
    assert chunks[0]["type"] == "code"
    assert chunks[-1]["type"] == "code"


def _intro_interpreter():
    """An interpreter that shows the interactive intro message (needs approval)."""
    interpreter = _make_interpreter()
    interpreter.auto_run = False
    interpreter.offline = False
    return interpreter


def test_terminal_interface_shows_approval_intro():
    """terminal_interface tells interactive users code needs approval when
    auto_run is off."""
    interpreter = _intro_interpreter()
    interpreter.chat = lambda message, display=False, stream=True: iter([])

    list(terminal_interface(interpreter, "hello"))

    intro = interpreter.display_message.call_args[0][0]
    assert "will require approval before running code" in intro
    assert "Use `interpreter -y` to bypass this." in intro


def test_terminal_interface_skips_intro_when_auto_run():
    """terminal_interface does not show the approval intro when auto_run is on."""
    interpreter = _make_interpreter()
    interpreter.chat = lambda message, display=False, stream=True: iter([])

    list(terminal_interface(interpreter, "hello"))

    interpreter.display_message.assert_not_called()


def test_terminal_interface_safe_mode_ask_mentions_semgrep():
    """terminal_interface notes that ask/auto safe mode needs semgrep."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _intro_interpreter()
    interpreter.safe_mode = "ask"
    interpreter.chat = lambda message, display=False, stream=True: iter([])
    with mock.patch.object(ti, "check_for_package", return_value=False):
        list(terminal_interface(interpreter, "hello"))

    intro = interpreter.display_message.call_args[0][0]
    assert "Safe Mode" in intro
    assert "semgrep" in intro


def test_terminal_interface_ignores_empty_input():
    """terminal_interface skips an empty line instead of sending it to the LLM."""
    interpreter = _intro_interpreter()

    with mock.patch("builtins.input", side_effect=["", KeyboardInterrupt()]):
        with pytest.raises(KeyboardInterrupt):
            list(terminal_interface(interpreter, ""))

    assert "Exiting..." in interpreter.display_message.call_args[0][0]
    interpreter.chat.assert_not_called()


def test_terminal_interface_dispatches_magic_command():
    """A message starting with % is handed to handle_magic_command."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _intro_interpreter()
    with mock.patch.object(ti, "handle_magic_command") as handle:
        with mock.patch("builtins.input", side_effect=["%help", KeyboardInterrupt()]):
            with pytest.raises(KeyboardInterrupt):
                list(terminal_interface(interpreter, ""))

    handle.assert_called_once_with(interpreter, "%help")
    interpreter.chat.assert_not_called()


@pytest.mark.parametrize("verbose", [False, True])
def test_terminal_interface_failing_magic_command_returns_to_prompt(tmp_path, verbose):
    """A magic command that raises reports the error and asks for input again.

    Magic commands are dispatched outside the render loop's try/except, so an
    ordinary mistake -- %load_message on a path that does not exist -- used to
    escape chat() and end the process, taking the session's unsaved history
    with it. The real handler is used here so the whole escape path is covered.
    """
    interpreter = _intro_interpreter()
    # Both settings: the failure path prints a traceback only when verbose.
    interpreter.verbose = verbose
    missing = tmp_path / "nope.json"

    with mock.patch(
        "builtins.input",
        side_effect=[f"%load_message {missing}", KeyboardInterrupt()],
    ) as prompt:
        with pytest.raises(KeyboardInterrupt):
            list(terminal_interface(interpreter, ""))

    assert prompt.call_count == 2
    displayed = [call[0][0] for call in interpreter.display_message.call_args_list]
    assert any("FileNotFoundError" in message for message in displayed)
    interpreter.chat.assert_not_called()


def test_terminal_interface_local_command_hint(capsys):
    """terminal_interface points `interpreter --local` users back to the CLI."""
    interpreter = _intro_interpreter()
    with mock.patch(
        "builtins.input",
        side_effect=["interpreter --local", KeyboardInterrupt()],
    ):
        with pytest.raises(KeyboardInterrupt):
            list(terminal_interface(interpreter, ""))

    assert "Please exit this conversation" in capsys.readouterr().out
    interpreter.chat.assert_not_called()


def test_terminal_interface_convert_image_path_to_image_message():
    """A dragged-in image path is turned into an image message for the LLM."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.llm.supports_vision = True
    with mock.patch.object(ti, "find_image_path", return_value="/tmp/pic.png") as find:
        list(terminal_interface(interpreter, "an image"))

    find.assert_called_once_with("an image")
    assert interpreter.messages == [
        {"role": "user", "type": "message", "content": "an image"}
    ]
    interpreter.chat.assert_called_once_with(
        {"role": "user", "type": "image", "format": "path", "content": "/tmp/pic.png"},
        display=False,
        stream=True,
    )


def test_terminal_interface_plain_text_renders_code_fences(capsys):
    """In plain-text mode, code chunks are printed inside markdown fences."""
    interpreter = _make_interpreter()
    interpreter.plain_text_display = True

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a python code block for plain-text rendering."""
        yield {"type": "code", "role": "assistant", "format": "python", "start": True}
        yield {"type": "code", "role": "assistant", "content": "print(1)"}
        yield {"type": "code", "role": "assistant", "format": "python", "end": True}

    interpreter.chat = chat

    list(terminal_interface(interpreter, "hi"))

    output = capsys.readouterr().out
    assert "```python" in output
    assert "print(1)" in output
    assert "```" in output


def test_terminal_interface_plain_text_strips_control_sequences(capsys):
    """Plain-text mode must not emit stored escape sequences to the terminal.

    `--plain` and `--stdin` bypass the Rich components that sanitize content, so
    a message carrying `ESC[?1000h` would re-enable mouse reporting on the
    user's terminal if the raw chunk were printed.
    """
    interpreter = _make_interpreter()
    interpreter.plain_text_display = True

    def chat(message, display=False, stream=True):
        """Emulate a streamed assistant message containing a mouse-reporting escape."""
        yield {"type": "message", "role": "assistant", "start": True}
        yield {"type": "message", "role": "assistant", "content": "before\x1b[?1000hafter"}
        yield {"type": "message", "role": "assistant", "end": True}

    interpreter.chat = chat

    list(terminal_interface(interpreter, "hi"))

    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "beforeafter" in output


def test_terminal_interface_plain_text_strips_control_sequences_from_fence_label(
    capsys,
):
    """Plain-text mode must sanitize the code-fence label, not just its content.

    The label after the opening backticks is built from the model-supplied
    `language` (the code chunk's `format`), which reaches `print()` unfiltered.
    An escape sequence there would reconfigure the terminal before the
    (sanitized) code underneath was ever shown.
    """
    interpreter = _make_interpreter()
    interpreter.plain_text_display = True

    def chat(message, display=False, stream=True):
        """Emulate a code block whose `language` smuggled in a mouse-reporting escape."""
        yield {
            "type": "code",
            "role": "assistant",
            "start": True,
            "format": "python\x1b[?1000h",
        }
        yield {"type": "code", "role": "assistant", "content": "x = 1\n"}
        yield {"type": "code", "role": "assistant", "end": True}

    interpreter.chat = chat

    list(terminal_interface(interpreter, "hi"))

    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "```python" in output
    assert "x = 1" in output


def test_terminal_interface_plain_text_does_not_leak_pending_escape_into_next_block(
    capsys,
):
    """A truncated escape in one block must not swallow the next block's first byte.

    The strippers live for the whole chat stream, so a message ending in
    `ESC[?10` would otherwise hold that fragment into the following code block
    and consume its leading `p`, rendering `rint(1)` (#169 review).
    """
    interpreter = _make_interpreter()
    interpreter.plain_text_display = True

    def chat(message, display=False, stream=True):
        """Emulate a message truncated mid-sequence followed by a code block."""
        yield {"type": "message", "role": "assistant", "start": True}
        yield {"type": "message", "role": "assistant", "content": "before\x1b[?10"}
        yield {"type": "message", "role": "assistant", "end": True}
        yield {"type": "code", "role": "assistant", "start": True, "format": "python"}
        yield {"type": "code", "role": "assistant", "content": "print(1)"}
        yield {"type": "code", "role": "assistant", "end": True}

    interpreter.chat = chat

    list(terminal_interface(interpreter, "hi"))

    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "print(1)" in output


def test_terminal_interface_flushes_pending_escape_when_the_block_type_changes(
    capsys,
):
    """Switching chunk types starts a new block even if no `end` chunk arrived.

    Stream producers are not required to close every block with an explicit
    `end` chunk, so the stripper must also treat a type change as a boundary.
    """
    interpreter = _make_interpreter()
    interpreter.plain_text_display = True

    def chat(message, display=False, stream=True):
        """Emulate an unterminated message block followed directly by code."""
        yield {"type": "message", "role": "assistant", "start": True}
        yield {"type": "message", "role": "assistant", "content": "before\x1b[?10"}
        yield {"type": "code", "role": "assistant", "start": True, "format": "python"}
        yield {"type": "code", "role": "assistant", "content": "print(1)"}
        yield {"type": "code", "role": "assistant", "end": True}

    interpreter.chat = chat

    list(terminal_interface(interpreter, "hi"))

    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "print(1)" in output


def test_terminal_interface_review_end_chunk_clears_a_pending_escape(capsys):
    """An empty `end` chunk must still clear the review stripper's pending state.

    `_respond_and_store` closes a review block with a content-less `end` chunk,
    so gating `feed()` on content would carry a truncated escape into the next
    review block and swallow its first character (#169 review).
    """
    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        """Emulate a review block ending mid-sequence, then another review block."""
        yield {"type": "review", "role": "assistant", "start": True, "format": "text"}
        yield {"type": "review", "role": "assistant", "content": "a\x1b[?10"}
        yield {"type": "review", "role": "assistant", "format": "text", "end": True}
        yield {"type": "review", "role": "assistant", "content": "b"}

    interpreter.chat = chat

    list(terminal_interface(interpreter, "hi"))

    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "ab" in output


def test_terminal_interface_flushes_a_pending_escape_on_a_same_type_block_start(
    capsys,
):
    """A review block that restarts with a new format is still a new block.

    `_respond_and_store` emits `start` when the format changes but the chunk
    type stays `review`, so a type-only boundary check would let a fragment
    from the previous block consume the new block's first character.
    """
    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        """Emulate two review blocks with different formats and no end chunk."""
        yield {"type": "review", "role": "assistant", "start": True, "format": "text"}
        yield {"type": "review", "role": "assistant", "content": "a\x1b[?10"}
        yield {
            "type": "review",
            "role": "assistant",
            "start": True,
            "format": "markdown",
        }
        yield {"type": "review", "role": "assistant", "content": "b"}

    interpreter.chat = chat

    list(terminal_interface(interpreter, "hi"))

    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "ab" in output


def test_terminal_interface_os_failsafe_stops_loop(capsys):
    """A PyAutoGUI failsafe output in OS mode stops the current run."""
    interpreter = _make_interpreter()
    interpreter.os = True
    interpreter.chat = lambda message, display=False, stream=True: iter(
        [{"type": "console", "format": "output", "content": "FailSafeException"}]
    )

    list(terminal_interface(interpreter, "hi"))

    assert "Fail-safe triggered" in capsys.readouterr().out


def test_terminal_interface_prints_review_chunk(capsys):
    """terminal_interface prints code-review chunks as they stream."""
    interpreter = _make_interpreter()
    interpreter.chat = lambda message, display=False, stream=True: iter(
        [{"type": "review", "role": "assistant", "content": "LGTM"}]
    )

    list(terminal_interface(interpreter, "review"))

    assert "LGTM" in capsys.readouterr().out


def test_terminal_interface_review_chunk_strips_control_sequences(capsys):
    """Streamed code-review chunks are sanitized before they reach the terminal.

    A review is model-generated text, so it can carry the same escape sequences
    as ordinary assistant messages; it is printed in every display mode.
    """
    interpreter = _make_interpreter()
    interpreter.chat = lambda message, display=False, stream=True: iter(
        [{"type": "review", "role": "assistant", "content": "LGTM\x1b[?1000h"}]
    )

    list(terminal_interface(interpreter, "review"))

    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "LGTM" in output


def test_terminal_interface_declined_code_is_recorded():
    """Declining a confirmation records the refusal in the message history."""
    interpreter = _make_interpreter()
    interpreter.auto_run = False

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a single confirmation chunk."""
        yield {
            "type": "confirmation",
            "content": {"format": "python", "content": "print(1)"},
        }

    interpreter.chat = chat
    with mock.patch("builtins.input", return_value="n"):
        list(terminal_interface(interpreter, "run code"))

    assert interpreter.messages[-1]["content"] == "I have declined to run this code."


def test_terminal_interface_os_mode_notifies_on_message_end():
    """In OS mode, the end of an assistant message triggers an OS notification."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.os = True
    interpreter.messages = [{"role": "assistant", "content": "- item one\nline two"}]

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with an assistant message for the OS notification."""
        yield {"type": "message", "role": "assistant", "start": True}
        yield {"type": "message", "role": "assistant", "content": "hello"}
        yield {"type": "message", "role": "assistant", "end": True}

    interpreter.chat = chat
    with mock.patch.object(ti.platform, "system", return_value="Linux"):
        list(terminal_interface(interpreter, "notify"))

    # The markdown list line and the line above it are stripped before notifying.
    interpreter.computer.os.notify.assert_called_once_with("line two")


def test_terminal_interface_pip_upgrade_hint(capsys):
    """terminal_interface points `pip install --upgrade` users back to the CLI."""
    interpreter = _intro_interpreter()
    with mock.patch(
        "builtins.input",
        side_effect=["pip install --upgrade open-interpreter", KeyboardInterrupt()],
    ):
        with pytest.raises(KeyboardInterrupt):
            list(terminal_interface(interpreter, ""))

    assert "Please exit this conversation" in capsys.readouterr().out
    interpreter.chat.assert_not_called()


def test_terminal_interface_confirming_code_builds_code_block():
    """Answering y to a confirmation starts a code block with the right payload."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.auto_run = False

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a code block plus confirmation for CodeBlock rendering."""
        yield {"type": "code", "role": "assistant", "format": "python", "start": True}
        yield {
            "type": "confirmation",
            "role": "assistant",
            "content": {"format": "python", "content": "print(1)"},
        }

    interpreter.chat = chat
    with mock.patch.object(ti, "CodeBlock") as block:
        with mock.patch("builtins.input", return_value="y"):
            list(terminal_interface(interpreter, "run code"))

    # The code-start chunk builds a first block; the confirmation builds the
    # runnable one with the interpreter. Assert the latter.
    block.assert_called_with(interpreter)
    assert block.return_value.language == "python"
    assert block.return_value.code == "print(1)"


def test_terminal_interface_lone_confirmation_does_not_crash():
    """A confirmation with no preceding start chunk still builds its block (issue #248).

    The confirmation y-branch creates a CodeBlock without going through a
    start branch, so render_cursor used to be unbound when the block was
    refreshed below.
    """
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.auto_run = False

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a lone confirmation chunk."""
        yield {
            "type": "confirmation",
            "role": "assistant",
            "content": {"format": "python", "content": "print(1)"},
        }

    interpreter.chat = chat
    with mock.patch.object(ti, "CodeBlock") as block:
        with mock.patch("builtins.input", return_value="y"):
            list(terminal_interface(interpreter, "run code"))

    block.assert_called_once_with(interpreter)
    assert block.return_value.language == "python"
    assert block.return_value.code == "print(1)"


def test_terminal_interface_safe_mode_auto_scans_code_before_run():
    """safe_mode auto automatically requests a semgrep scan of pending code."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.auto_run = False
    interpreter.safe_mode = "auto"

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a code block plus confirmation for a safe-mode scan."""
        yield {"type": "code", "role": "assistant", "format": "python", "start": True}
        yield {
            "type": "confirmation",
            "role": "assistant",
            "content": {"format": "python", "content": "print(1)"},
        }

    interpreter.chat = chat
    with mock.patch.object(ti, "CodeBlock"):
        with mock.patch.object(ti, "check_for_package", return_value=True):
            with mock.patch.object(ti, "scan_code") as scan:
                with mock.patch("builtins.input", return_value="y"):
                    list(terminal_interface(interpreter, "run code"))

    scan.assert_called_once_with("print(1)", "python", interpreter)


def test_terminal_interface_safe_mode_ask_scans_when_user_consents():
    """safe_mode ask scans only if the user opts in, then still asks to run."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.auto_run = False
    interpreter.safe_mode = "ask"

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a code block plus confirmation for a safe-mode ask."""
        yield {"type": "code", "role": "assistant", "format": "python", "start": True}
        yield {
            "type": "confirmation",
            "role": "assistant",
            "content": {"format": "python", "content": "print(1)"},
        }

    interpreter.chat = chat
    with mock.patch.object(ti, "CodeBlock"):
        with mock.patch.object(ti, "scan_code") as scan:
            with mock.patch("builtins.input", side_effect=["y", "y"]):
                list(terminal_interface(interpreter, "run code"))

    scan.assert_called_once_with("print(1)", "python", interpreter)


def test_terminal_interface_edit_code_uses_editor_and_updates_message():
    """Answering e to a confirmation opens $EDITOR and feeds edits back to the LLM."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.auto_run = False
    interpreter.messages = [{"role": "user", "type": "message", "content": "run code"}]

    def fake_editor(command):
        """Simulate the editor rewriting the temp file the shell opens."""
        # The editor rewrites the temp file; simulate that here.
        with open(command[1], "w") as handle:
            handle.write("edited = 2\n")

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a code block plus confirmation for the editor flow."""
        yield {"type": "code", "role": "assistant", "format": "python", "start": True}
        yield {
            "type": "confirmation",
            "role": "assistant",
            "content": {"format": "python", "content": "print(1)"},
        }

    interpreter.chat = chat
    with mock.patch.object(ti, "CodeBlock"):
        with mock.patch.object(ti.subprocess, "call", side_effect=fake_editor) as call:
            with mock.patch.dict(os.environ, {"EDITOR": "vim"}):
                with mock.patch("builtins.input", return_value="e"):
                    list(terminal_interface(interpreter, "run code"))

    call.assert_called_once()
    assert "edited = 2" in interpreter.messages[-1]["content"]


def test_terminal_interface_computer_visual_chunk_appends_console_output():
    """Computer image chunks produce console output that is stored on messages."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "look at this"}
    ]

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a computer image chunk."""
        yield {"role": "computer", "type": "image", "format": "path", "content": "/x.png"}

    interpreter.chat = chat
    with mock.patch.object(ti, "display_output", return_value="alt text") as display:
        list(terminal_interface(interpreter, "look"))

    display.assert_called_once_with(
        {"role": "computer", "type": "image", "format": "path", "content": "/x.png"}
    )
    assert interpreter.messages[-1] == {
        "role": "computer",
        "type": "console",
        "format": "output",
        "content": "alt text",
    }


def test_terminal_interface_computer_visual_skipped_in_quiet_os_mode():
    """In OS control mode the visual chunks are hidden from the user by default."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.os = True
    interpreter.verbose = False

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a computer image chunk in quiet OS mode."""
        yield {"role": "computer", "type": "image", "format": "path", "content": "/x.png"}

    interpreter.chat = chat
    with mock.patch.object(ti, "display_output") as display:
        list(terminal_interface(interpreter, "look"))

    display.assert_not_called()


def test_terminal_interface_active_line_shows_os_action_notification():
    """OS mode announces computer actions described on the active line."""
    interpreter = _make_interpreter()
    interpreter.os = True

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a code block, keyboard write, and active-line chunk."""
        yield {"type": "code", "role": "assistant", "format": "python", "start": True}
        yield {
            "type": "code",
            "role": "assistant",
            "content": 'computer.keyboard.write("hi")\n',
        }
        yield {"type": "console", "role": "computer", "format": "active_line", "content": 0}

    interpreter.chat = chat
    list(terminal_interface(interpreter, "type"))

    interpreter.computer.os.notify.assert_called_once_with('Typing "hi".')


def test_terminal_interface_uses_injected_message_in_interactive_mode():
    """A preloaded single message (i {command}) is used without asking for input."""
    interpreter = _intro_interpreter()
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "injected command"}
    ]
    chat = mock.Mock(return_value=iter([]))
    interpreter.chat = chat

    # After the injected message runs, the loop returns to the prompt; Ctrl-C exits.
    with mock.patch(
        "builtins.input",
        side_effect=[KeyboardInterrupt()],
    ):
        with pytest.raises(KeyboardInterrupt):
            list(terminal_interface(interpreter, ""))

    assert interpreter.messages == []
    chat.assert_called_once_with("injected command", display=False, stream=True)


def test_terminal_interface_empty_reply_does_not_resend_message():
    """An empty reply returns to the prompt instead of re-sending the message.

    chat() stores the user's message before the model answers, so a turn that
    stores no assistant message leaves a history of exactly one user message --
    the same shape as an "i {command}" injection. Detecting that shape inside the
    loop re-sent the message with no input() in between, so a model that kept
    returning nothing was billed in a tight loop with nothing shown to the user.
    """
    interpreter = _intro_interpreter()

    def chat(message, display=False, stream=True):
        """Emulate a turn with an empty completion: the user message is all that is stored."""
        interpreter.messages.append(
            {"role": "user", "type": "message", "content": message}
        )
        if interpreter.chat.call_count > 2:
            # Without the fix this loops forever; fail instead of hanging.
            raise AssertionError("message re-sent without asking for input")
        return iter([])

    interpreter.chat = mock.Mock(side_effect=chat)

    with mock.patch(
        "builtins.input", side_effect=["hello", KeyboardInterrupt()]
    ) as prompt:
        with pytest.raises(KeyboardInterrupt):
            list(terminal_interface(interpreter, ""))

    assert interpreter.chat.call_count == 1
    assert prompt.call_count == 2


def test_terminal_interface_multi_line_uses_cli_input():
    """multi_line mode prompts through cli_input instead of builtins.input."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _intro_interpreter()
    interpreter.multi_line = True

    with mock.patch.object(
        ti, "cli_input", side_effect=["hi", KeyboardInterrupt()]
    ) as prompt:
        with pytest.raises(KeyboardInterrupt):
            list(terminal_interface(interpreter, ""))

    prompt.assert_any_call("> ")
    interpreter.chat.assert_called_once_with("hi", display=False, stream=True)


def test_terminal_interface_skips_rendering_chunks_for_other_recipients():
    """Chunks addressed to a non-user recipient are not rendered."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with an assistant-recipient message."""
        yield {
            "type": "message",
            "role": "assistant",
            "content": "hidden",
            "recipient": "assistant",
        }

    interpreter.chat = chat
    with mock.patch.object(ti, "MessageBlock") as block:
        list(terminal_interface(interpreter, "hi"))

    block.assert_not_called()


def test_terminal_interface_verbose_prints_each_chunk(capsys):
    """verbose mode echoes every chunk flowing through the interface."""
    interpreter = _make_interpreter()
    interpreter.verbose = True

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with an assistant message for verbose echo."""
        yield {"type": "message", "role": "assistant", "start": True}
        yield {"type": "message", "role": "assistant", "content": "hi"}
        yield {"type": "message", "role": "assistant", "end": True}

    interpreter.chat = chat
    list(terminal_interface(interpreter, "hi"))

    assert "Chunk in `terminal_interface`" in capsys.readouterr().out


def test_terminal_interface_message_content_without_start_crashes():
    """A message content chunk with no preceding start chunk raises AttributeError.

    KNOWN BUG: active_block is None until a start chunk arrives, so a content
    chunk alone dereferences None and crashes the interface. Well-behaved LLM
    streams always send start first; documenting current behavior.
    """
    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        """Emulate interpreter.chat with a content-only assistant message (orphan chunk)."""
        yield {"type": "message", "role": "assistant", "content": "orphan"}

    interpreter.chat = chat
    with pytest.raises(AttributeError):
        list(terminal_interface(interpreter, "hi"))
