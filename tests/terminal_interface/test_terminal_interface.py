import io
import os
import sys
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
    assert "Press `CTRL-C` to exit." in intro


def test_terminal_interface_skips_intro_when_auto_run():
    """terminal_interface does not show the approval intro when auto_run is on."""
    interpreter = _make_interpreter()
    interpreter.chat = lambda message, display=False, stream=True: iter([])

    list(terminal_interface(interpreter, "hello"))

    interpreter.display_message.assert_not_called()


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


def test_terminal_interface_convert_image_path_to_image_message(tmp_path):
    """A dragged-in image path is turned into an image message for the LLM."""
    import interpreter.terminal_interface.terminal_interface as ti

    image = tmp_path / "pic.png"
    image.write_bytes(b"x")
    interpreter = _make_interpreter()
    interpreter.llm.supports_vision = True
    with mock.patch.object(
        ti, "find_image_path", return_value=[str(image)]
    ) as find:
        with mock.patch.object(ti, "prompt_choice", return_value="y"):
            list(terminal_interface(interpreter, "an image"))

    find.assert_called_once_with("an image")
    assert any(
        m.get("content") == "an image" for m in interpreter.messages
    ), "the text message should be stored"
    image_message = interpreter.chat.call_args.args[0]
    assert image_message["type"] == "image"
    assert image_message["format"] == "path"
    assert image_message["content"] == str(image)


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


def test_terminal_interface_declined_code_is_recorded_as_a_tool_result():
    """Declining records the call's result, not a user message.

    A user message leaves the assistant code unpaired, and the converter then
    re-renders it to the model as a fenced text block — teaching fences as the
    execution format. The result keeps the call shape and states the outcome.
    """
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

    message = interpreter.messages[-1]
    assert message["role"] == "computer"
    assert message["type"] == "console"
    assert message["format"] == "output"
    assert message["content"] == "User declined to run this code."
    assert message["recipient"] == "assistant"
    assert message["source"] == "terminal"


def test_view_image_approval_is_automatic_in_auto_run(monkeypatch, capsys):
    """YOLO shows a requested image without prompting and notifies the user."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.chat = lambda message, display=False, stream=True: iter(
        [{"role": "computer", "type": "view_image_approval", "paths": ["/tmp/a.png"]}]
    )
    monkeypatch.setattr(ti, "image_path_exceeds_shrink_threshold", lambda path: False)

    with mock.patch.object(ti, "prompt_choice") as choose:
        list(terminal_interface(interpreter, "show it"))

    choose.assert_not_called()
    assert interpreter._view_image_approval == "y"
    output = capsys.readouterr().out
    assert "Viewing Image" in output
    assert "/tmp/a.png" in output
    lines = output.splitlines()
    path_line = next(
        i for i, line in enumerate(lines) if "/tmp/a.png" in line
    )
    assert any(
        box_edge in lines[path_line + 1] for box_edge in ("╰", "└")
    ), "panel should not have a blank row after the path"


def test_view_image_approval_resizes_large_images_in_auto_run(monkeypatch):
    """YOLO resizes a large image instead of uploading it at full resolution."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()
    interpreter.chat = lambda message, display=False, stream=True: iter(
        [{"role": "computer", "type": "view_image_approval", "paths": ["/tmp/big.png"]}]
    )
    monkeypatch.setattr(ti, "image_path_exceeds_shrink_threshold", lambda path: True)

    with mock.patch.object(ti, "prompt_choice") as choose:
        list(terminal_interface(interpreter, "show it"))

    choose.assert_not_called()
    assert interpreter._view_image_approval == "r"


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
    interpreter.toolbox.os.notify.assert_called_once_with("line two")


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
    assert "The user edited your code" in interpreter.messages[-1]["content"]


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
            "content": 'toolbox.keyboard.write("hi")\n',
        }
        yield {"type": "console", "role": "computer", "format": "active_line", "content": 0}

    interpreter.chat = chat
    list(terminal_interface(interpreter, "type"))

    interpreter.toolbox.os.notify.assert_called_once_with('Typing "hi".')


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
        with pytest.raises(SystemExit):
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
    interpreter._stopped_retrying = False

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


def test_terminal_interface_replaces_malformed_utf8_input(monkeypatch):
    """Non-multiline input replaces invalid bytes instead of crashing the session."""
    interpreter = _intro_interpreter()
    interpreter._stopped_retrying = False
    interpreter.chat = mock.Mock(return_value=iter([]))
    stdin = io.TextIOWrapper(
        io.BytesIO(b"hello \xff\n"), encoding="utf-8", errors="strict"
    )
    monkeypatch.setattr(sys, "stdin", stdin)

    with pytest.raises(KeyboardInterrupt):
        list(terminal_interface(interpreter, ""))

    interpreter.chat.assert_called_once_with(
        "hello \ufffd", display=False, stream=True
    )


def test_terminal_interface_multi_line_uses_cli_input():
    """multi_line mode prompts through cli_input instead of builtins.input."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _intro_interpreter()
    interpreter.multi_line = True

    with mock.patch.object(
        ti, "cli_input", side_effect=["hi", KeyboardInterrupt()]
    ) as prompt:
        with pytest.raises(SystemExit):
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
    # Classic tolerates an orphan content chunk instead of dereferencing None.
    list(terminal_interface(interpreter, "hi"))


def test_seed_readline_history_from_messages_queues_real_user_prompts(monkeypatch):
    """Resumed conversations queue their own user prompts after the seeded examples.

    Up-arrow should recall the conversation's real messages (newest last), while
    skipped entries (assistant text, UI-injected terminal alerts, images,
    blank/non-string content, non-message entries) never enter history, and
    terminal escape junk is stripped before recall.
    """
    import interpreter.terminal_interface.terminal_interface as ti

    class FakeReadline:
        def __init__(self):
            self.history = []

        def add_history(self, line):
            self.history.append(line)

    fake = FakeReadline()
    monkeypatch.setattr(ti, "_readline", lambda: fake)
    monkeypatch.setattr(
        ti, "_seed_readline_history", lambda: fake.add_history("<example>")
    )

    ti._seed_readline_history_from_messages(
        [
            {"role": "user", "type": "message", "content": "first question"},
            {"role": "assistant", "type": "message", "content": "answer"},
            {
                "role": "user",
                "type": "message",
                "content": "resume alert",
                "source": "terminal",
            },
            {"role": "user", "type": "image", "content": "image.png"},
            {
                "role": "user",
                "type": "message",
                "content": "second question\x1b[<35;25;57M",
            },
            {"role": "user", "type": "message", "content": "   "},
            {"role": "user", "type": "message", "content": ["not", "text"]},
            "not a dict",
            {"role": "user", "content": "missing type"},
        ]
    )

    assert fake.history == ["<example>", "first question", "second question"]


def test_seed_readline_history_from_messages_skips_without_readline(monkeypatch):
    """Platforms without readline (e.g. Windows) skip history prefill cleanly."""
    import interpreter.terminal_interface.terminal_interface as ti

    seed_examples = mock.Mock()
    monkeypatch.setattr(ti, "_readline", lambda: None)
    monkeypatch.setattr(ti, "_seed_readline_history", seed_examples)

    ti._seed_readline_history_from_messages(
        [{"role": "user", "type": "message", "content": "hello"}]
    )

    seed_examples.assert_not_called()


def test_terminal_interface_caps_output_across_check_ins_and_keeps_status_ephemeral(
    capsys, monkeypatch
):
    """Check-in segmentation shares one max_output budget and updates status in place."""
    import interpreter.terminal_interface.terminal_interface as ti

    monkeypatch.setattr(ti, "_stdout_is_tty", lambda: True)

    class FakeBlock:
        instances = []

        def __init__(self, interpreter=None):
            self.code = ""
            self.output = ""
            self.language = ""
            self.margin_top = True
            self.printed = []
            FakeBlock.instances.append(self)

        def finalize(self):
            if self.output.strip():
                self.printed.append(self.output)
                self.output = ""

        def refresh(self, cursor=True):
            pass

        def end(self):
            self.finalize()

        def sync_stored_code(self, code):
            return False

    interpreter = _make_interpreter()
    interpreter.max_output = 100

    def chat(message, display=False, stream=True):
        """Stream a code block, output split by a check-in, and another check-in."""
        yield {"type": "code", "role": "assistant", "start": True, "format": "bash"}
        yield {"type": "console", "role": "computer", "format": "output", "content": "A" * 80}
        yield {"type": "console", "role": "computer", "format": "check_in", "content": "working 1"}
        yield {"type": "console", "role": "computer", "format": "output", "content": "B" * 80}
        yield {"type": "console", "role": "computer", "format": "check_in", "content": "working 2"}

    interpreter.chat = chat
    with mock.patch.object(ti, "CodeBlock", FakeBlock):
        list(terminal_interface(interpreter, "run"))

    block = FakeBlock.instances[-1]
    assert block.printed[0] == "A" * 80
    assert "Output truncated" in block.printed[1]
    assert "B" * 80 not in block.printed[1]
    assert block.printed[1].endswith("B" * 10 + "\n[...]\n" + "B" * 10)
    captured = capsys.readouterr().out
    assert "\r  working 1" in captured
    assert "\n  working 1" not in captured


def test_check_in_status_is_truncated_to_terminal_width(capsys, monkeypatch):
    """A long ephemeral status must stay on one terminal row."""
    import interpreter.terminal_interface.terminal_interface as ti

    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "x" * 50,
        }

    interpreter.chat = chat
    monkeypatch.setattr(ti, "_stdout_is_tty", lambda: True)
    monkeypatch.setattr(
        ti.shutil,
        "get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((20, 24)),
    )
    list(terminal_interface(interpreter, "run"))

    captured = capsys.readouterr().out
    assert ("  " + "x" * 17) in captured
    assert ("  " + "x" * 18) not in captured


def test_plain_text_check_in_preserves_partial_output_line(capsys, monkeypatch):
    """An unfinished plain-text output line is terminated before status overwrites it."""
    import interpreter.terminal_interface.terminal_interface as ti

    monkeypatch.setattr(ti, "_stdout_is_tty", lambda: True)
    interpreter = _make_interpreter()
    interpreter.plain_text_display = True

    def chat(message, display=False, stream=True):
        yield {
            "type": "console",
            "role": "computer",
            "format": "output",
            "content": "42",
        }
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "working",
        }

    interpreter.chat = chat
    list(terminal_interface(interpreter, "run"))

    captured = capsys.readouterr().out
    assert "42\n\r  working" in captured


def test_check_in_status_clears_on_stream_exception(capsys, monkeypatch):
    """Ctrl+C or another stream error must clear the live status before unwinding."""
    import interpreter.terminal_interface.terminal_interface as ti

    monkeypatch.setattr(ti, "_stdout_is_tty", lambda: True)
    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "working",
        }
        raise RuntimeError("stream failed")

    interpreter.chat = chat
    with pytest.raises(RuntimeError, match="stream failed"):
        list(terminal_interface(interpreter, "run"))

    captured = capsys.readouterr().out
    assert captured.endswith("\r" + " " * len("  working") + "\r")


def test_check_in_status_clears_before_interrupt_block_end(capsys, monkeypatch):
    """Ctrl+C must erase the live check-in status before ending the block."""
    import interpreter.terminal_interface.terminal_interface as ti

    monkeypatch.setattr(ti, "_stdout_is_tty", lambda: True)

    class FakeBlock:
        def __init__(self, interpreter=None):
            self.code = ""
            self.output = ""
            self.language = ""

        def finalize(self):
            pass

        def refresh(self, cursor=True):
            pass

        def end(self):
            print("BLOCK_END", flush=True)

    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        yield {"type": "code", "role": "assistant", "start": True, "format": "bash"}
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "working",
        }
        raise KeyboardInterrupt()

    interpreter.chat = chat
    with mock.patch.object(ti, "CodeBlock", FakeBlock):
        list(terminal_interface(interpreter, "run"))

    captured = capsys.readouterr().out
    clear_marker = "\r" + " " * len("  working") + "\r"
    assert clear_marker in captured
    assert captured.index(clear_marker) < captured.index("BLOCK_END")


def test_check_in_status_replacement_and_cleanup_handle_terminal_shrink(
    capsys, monkeypatch
):
    """Shrinking the terminal must not pad stale widths or leave wrapped rows."""
    import interpreter.terminal_interface.terminal_interface as ti

    monkeypatch.setattr(ti, "_stdout_is_tty", lambda: True)
    interpreter = _make_interpreter()
    columns = {"value": 80}

    def chat(message, display=False, stream=True):
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "x" * 70,
        }
        columns["value"] = 20
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "short",
        }

    interpreter.chat = chat
    monkeypatch.setattr(
        ti.shutil,
        "get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((columns["value"], 24)),
    )
    list(terminal_interface(interpreter, "run"))

    captured = capsys.readouterr().out
    assert ("  " + "x" * 70) in captured
    assert "\r  short" in captured
    assert " " * 50 not in captured
    assert captured.count("\x1b[2K") == 4
    assert captured.endswith("\r" + " " * len("  short") + "\r")


def test_check_in_status_exception_cleanup_clears_previous_rows_after_shrink(
    capsys, monkeypatch
):
    """The exception path must also erase rows occupied before a resize."""
    import interpreter.terminal_interface.terminal_interface as ti

    monkeypatch.setattr(ti, "_stdout_is_tty", lambda: True)
    interpreter = _make_interpreter()
    columns = {"value": 80}

    def chat(message, display=False, stream=True):
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "y" * 70,
        }
        columns["value"] = 20
        raise RuntimeError("stream failed")

    interpreter.chat = chat
    monkeypatch.setattr(
        ti.shutil,
        "get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((columns["value"], 24)),
    )
    with pytest.raises(RuntimeError, match="stream failed"):
        list(terminal_interface(interpreter, "run"))

    captured = capsys.readouterr().out
    assert ("  " + "y" * 70) in captured
    assert captured.count("\x1b[2K") == 4
    assert captured.count("\x1b[1A") == 3


def test_check_in_exhausted_budget_emits_one_truncation_notice(capsys):
    """Chunks arriving after the shared budget is spent are hidden with one notice."""
    import interpreter.terminal_interface.terminal_interface as ti

    class FakeBlock:
        instances = []

        def __init__(self, interpreter=None):
            self.code = ""
            self.output = ""
            self.language = ""
            self.margin_top = True
            self.printed = []
            FakeBlock.instances.append(self)

        def finalize(self):
            if self.output.strip():
                self.printed.append(self.output)
                self.output = ""

        def refresh(self, cursor=True):
            pass

        def end(self):
            self.finalize()

        def sync_stored_code(self, code):
            return False

    interpreter = _make_interpreter()
    interpreter.max_output = 4

    def chat(message, display=False, stream=True):
        """Spend the whole budget, then send two hidden chunks."""
        yield {"type": "code", "role": "assistant", "start": True, "format": "bash"}
        yield {"type": "console", "role": "computer", "format": "output", "content": "aaaa"}
        yield {"type": "console", "role": "computer", "format": "check_in", "content": "one"}
        yield {"type": "console", "role": "computer", "format": "output", "content": "bbbb"}
        yield {"type": "console", "role": "computer", "format": "output", "content": "cccc"}

    interpreter.chat = chat
    with mock.patch.object(ti, "CodeBlock", FakeBlock):
        list(terminal_interface(interpreter, "run"))

    block = FakeBlock.instances[-1]
    shown = "\n".join(block.printed)
    assert shown.count("Output truncated") == 1
    assert "bbbb" not in shown
    assert "cccc" not in shown


def test_check_in_segmented_output_with_remaining_budget_one(capsys):
    """A remaining output budget of one must discard the next payload segment."""
    import interpreter.terminal_interface.terminal_interface as ti

    class FakeBlock:
        instances = []

        def __init__(self, interpreter=None):
            self.code = ""
            self.output = ""
            self.language = ""
            self.margin_top = True
            self.printed = []
            FakeBlock.instances.append(self)

        def finalize(self):
            if self.output.strip():
                self.printed.append(self.output)
                self.output = ""

        def refresh(self, cursor=True):
            pass

        def end(self):
            self.finalize()

        def sync_stored_code(self, code):
            return False

    interpreter = _make_interpreter()
    interpreter.max_output = 5

    def chat(message, display=False, stream=True):
        yield {"type": "code", "role": "assistant", "start": True, "format": "bash"}
        yield {"type": "console", "role": "computer", "format": "output", "content": "aaaa"}
        yield {"type": "console", "role": "computer", "format": "check_in", "content": "one"}
        yield {"type": "console", "role": "computer", "format": "output", "content": "bbbb"}
        yield {"type": "console", "role": "computer", "format": "check_in", "content": "two"}

    interpreter.chat = chat
    with mock.patch.object(ti, "CodeBlock", FakeBlock):
        list(terminal_interface(interpreter, "run"))

    block = FakeBlock.instances[-1]
    assert block.printed[0] == "aaaa"
    assert block.printed[1] == ti.truncate_output(
        "bbbb", max_output_chars=1, add_scrollbars=False
    )


def test_check_in_status_clear_uses_physical_columns_after_shrink(
    capsys, monkeypatch
):
    """A resized status uses real columns for row count and preserves prior output."""
    import interpreter.terminal_interface.terminal_interface as ti

    monkeypatch.setattr(ti, "_stdout_is_tty", lambda: True)
    interpreter = _make_interpreter()
    columns = {"value": 80}

    def chat(message, display=False, stream=True):
        yield {"type": "code", "role": "assistant", "start": True, "format": "bash"}
        yield {
            "type": "console",
            "role": "computer",
            "format": "output",
            "content": "PRECEDING_OUTPUT\n",
        }
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "x" * 77,
        }
        columns["value"] = 20
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "after",
        }

    interpreter.chat = chat
    monkeypatch.setattr(
        ti.shutil,
        "get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((columns["value"], 24)),
    )
    list(terminal_interface(interpreter, "run"))

    captured = capsys.readouterr().out
    assert "PRECEDING_OUTPUT" in captured
    assert "  " + "x" * 77 in captured
    # 79 columns in a 20-column terminal occupy 4 rows, not 5.
    assert captured.count("\x1b[2K") == 4
    assert captured.count("\x1b[1A") == 3


def test_check_in_status_is_not_printed_when_stdout_is_redirected(capsys, monkeypatch):
    """Transient check-in status must not become transcript bytes in redirected output."""
    import interpreter.terminal_interface.terminal_interface as ti

    monkeypatch.setattr(ti, "_stdout_is_tty", lambda: False)
    interpreter = _make_interpreter()

    def chat(message, display=False, stream=True):
        yield {
            "type": "console",
            "role": "computer",
            "format": "check_in",
            "content": "working",
        }

    interpreter.chat = chat
    list(terminal_interface(interpreter, "run"))

    assert capsys.readouterr().out == ""
