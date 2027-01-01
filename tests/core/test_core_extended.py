"""Tests for the synchronous OpenInterpreter class.

These tests cover the core interpreter logic:
the sync chat loop, message handling, conversation history, and the _respond_and_store
chunk assembly logic.
"""

from collections import deque
import json
import os
import threading
import time
from unittest import mock

import pytest

from interpreter import OpenInterpreter
from interpreter.core.computer.computer import Computer
from interpreter.core.core import _PENDING_CHAT_COMPLETED_OUTCOMES


def test_chat_with_stream_true_returns_generator():
    """chat(stream=True) returns a generator that yields streaming chunks."""
    interpreter = OpenInterpreter()
    expected_gen = iter([{"role": "assistant", "type": "message", "content": "reply"}])
    with mock.patch.object(interpreter, "_streaming_chat", return_value=expected_gen) as mock_stream:
        result = interpreter.chat(message="hello", stream=True)
    mock_stream.assert_called_once_with(message="hello", display=True)
    assert result is expected_gen


def test_chat_non_blocking_starts_thread():
    """chat(blocking=False) spawns a thread and returns immediately."""
    interpreter = OpenInterpreter()
    with mock.patch("threading.Thread") as mock_thread:
        result = interpreter.chat(message="hello", blocking=False)
    mock_thread.assert_called_once()
    mock_thread.return_value.start.assert_called_once()
    assert result is None


def test_chat_stream_false_pulls_from_stream():
    """chat(stream=False) pulls all chunks from the stream and returns new messages."""
    interpreter = OpenInterpreter()
    interpreter.messages = [{"role": "user", "content": "existing"}]
    interpreter.last_messages_count = 1

    def fake_streaming_chat(message=None, display=True):
        """Yield one chunk and append it to messages."""
        chunk = {"role": "assistant", "type": "message", "content": "reply"}
        interpreter.messages.append(chunk)
        yield chunk

    with mock.patch.object(interpreter, "_streaming_chat", side_effect=fake_streaming_chat):
        result = interpreter.chat(message="hello", stream=False, display=False)

    assert interpreter.responding is False
    assert isinstance(result, list)
    assert {"role": "assistant", "type": "message", "content": "reply"} in result


def test_streaming_chat_dict_message_gets_role():
    """A dict message without a role field gets role='user' added."""
    interpreter = OpenInterpreter()
    with mock.patch.object(interpreter, "_respond_and_store", return_value=iter([])):
        list(interpreter._streaming_chat(message={"type": "message", "content": "hi"}, display=False))
    assert interpreter.messages == [
        {"role": "user", "type": "message", "content": "hi"}
    ]


def test_streaming_chat_empty_string_message():
    """An empty string message is treated as a valid one-off message."""
    interpreter = OpenInterpreter()
    with mock.patch.object(interpreter, "_respond_and_store", return_value=iter([])):
        list(interpreter._streaming_chat(message="", display=False))
    assert interpreter.messages == [
        {"role": "user", "type": "message", "content": ""}
    ]


def test_streaming_chat_no_message_raises():
    """_streaming_chat with no message and display=False raises an exception."""
    interpreter = OpenInterpreter()
    with pytest.raises(Exception, match="requires a display"):
        list(interpreter._streaming_chat(display=False))


def test_streaming_chat_display_true_redirects_to_terminal_interface():
    """When display=True, _streaming_chat delegates to terminal_interface."""
    interpreter = OpenInterpreter()
    with mock.patch(
        "interpreter.core.core.terminal_interface",
        return_value=iter([{"type": "message", "content": "via terminal"}]),
    ) as mock_ti:
        chunks = list(interpreter._streaming_chat(message="hello", display=True))
    mock_ti.assert_called_once_with(interpreter, "hello")
    assert chunks == [{"type": "message", "content": "via terminal"}]


def test_respond_and_store_yields_start_end_flags():
    """_respond_and_store wraps message chunks in start/end flag pairs."""
    interpreter = OpenInterpreter()

    def fake_respond(interpreter):
        """Yield a single assistant message chunk."""
        yield {"role": "assistant", "type": "message", "content": "hello"}

    with mock.patch("interpreter.core.core.respond", side_effect=fake_respond):
        chunks = list(interpreter._respond_and_store())

    assert chunks[0] == {"role": "assistant", "type": "message", "start": True}
    assert chunks[1] == {"role": "assistant", "type": "message", "content": "hello"}
    assert chunks[2] == {"role": "assistant", "type": "message", "end": True}


def test_respond_and_store_skips_empty_content():
    """Chunks with empty content are skipped and not stored."""
    interpreter = OpenInterpreter()

    def fake_respond(interpreter):
        """Yield an empty chunk followed by a real one."""
        yield {"role": "assistant", "type": "message", "content": ""}
        yield {"role": "assistant", "type": "message", "content": "real"}

    with mock.patch("interpreter.core.core.respond", side_effect=fake_respond):
        chunks = list(interpreter._respond_and_store())

    assert {"role": "assistant", "type": "message", "content": ""} not in chunks
    assert {"role": "assistant", "type": "message", "content": "real"} in chunks
    assert {"role": "assistant", "type": "message", "content": ""} not in interpreter.messages


def test_respond_and_store_active_line_none_ends_code():
    """An active_line chunk with None content ends the current code block."""
    interpreter = OpenInterpreter()
    interpreter.messages = [
        {"role": "assistant", "type": "code", "format": "python", "content": "x = 1"}
    ]

    def fake_respond(interpreter):
        """Yield an active_line=None chunk to end code execution."""
        yield {"role": "computer", "type": "console", "format": "active_line", "content": None}

    with mock.patch("interpreter.core.core.respond", side_effect=fake_respond):
        list(interpreter._respond_and_store())

    assert interpreter.messages[-1] == {
        "role": "computer",
        "type": "console",
        "format": "output",
        "content": "",
    }


def test_respond_and_store_confirmation_yields_end_flag():
    """A confirmation chunk yields an end flag for the previous message type."""
    interpreter = OpenInterpreter()

    def fake_respond(interpreter):
        """Yield a message then a confirmation chunk."""
        yield {"role": "assistant", "type": "message", "content": "msg"}
        yield {"role": "computer", "type": "confirmation", "content": {"format": "python", "content": "x=1"}}

    with mock.patch("interpreter.core.core.respond", side_effect=fake_respond):
        chunks = list(interpreter._respond_and_store())

    end_flags = [c for c in chunks if c.get("end") is True]
    assert len(end_flags) >= 1
    assert end_flags[0]["type"] == "message"


def test_respond_and_store_confirmation_auto_run_skips_yield():
    """When auto_run is True, confirmation chunks are not yielded to the caller."""
    interpreter = OpenInterpreter()
    interpreter.auto_run = True

    def fake_respond(interpreter):
        """Yield a confirmation chunk when auto_run is enabled."""
        yield {"role": "computer", "type": "confirmation", "content": {"format": "python", "content": "x=1"}}

    with mock.patch("interpreter.core.core.respond", side_effect=fake_respond):
        chunks = list(interpreter._respond_and_store())

    confirmation_chunks = [c for c in chunks if c.get("type") == "confirmation"]
    assert len(confirmation_chunks) == 0


def test_respond_and_store_truncates_console_output():
    """Console output chunks are truncated when they exceed max_output."""
    interpreter = OpenInterpreter()
    interpreter.max_output = 10
    interpreter.computer.import_computer_api = False

    def fake_respond(interpreter):
        """Yield a long console output chunk."""
        yield {
            "role": "computer",
            "type": "console",
            "format": "output",
            "content": "a" * 100,
        }

    with mock.patch("interpreter.core.core.respond", side_effect=fake_respond):
        list(interpreter._respond_and_store())

    assert "Output truncated" in interpreter.messages[-1]["content"]
    assert "a" * 100 not in interpreter.messages[-1]["content"]


def test_respond_and_store_ephemeral_chunks_not_stored():
    """Review and active_line chunks are not stored in messages."""
    interpreter = OpenInterpreter()

    def fake_respond(interpreter):
        """Yield ephemeral chunks that should not be stored."""
        yield {"role": "assistant", "type": "review", "content": "looks good"}
        yield {"role": "computer", "type": "console", "format": "active_line", "content": 1}

    with mock.patch("interpreter.core.core.respond", side_effect=fake_respond):
        list(interpreter._respond_and_store())

    stored_types = [m.get("type") for m in interpreter.messages]
    assert "review" not in stored_types
    stored_formats = [m.get("format") for m in interpreter.messages]
    assert "active_line" not in stored_formats


def test_conversation_contribution_setting_is_gone():
    """The interpreter has no conversation-contribution setting any more.

    The hosted `i` model and the conversation-upload service were shut down, so
    the setting and its `will_contribute` property are removed. Keeping them
    would leave an API that silently uploads nothing.
    """
    interpreter = OpenInterpreter()
    assert not hasattr(interpreter, "contribute_conversation")
    assert not hasattr(interpreter, "will_contribute")


def test_display_message_plain_text_mode(capsys):
    """In plain_text_display mode, display_message prints directly."""
    interpreter = OpenInterpreter()
    interpreter.plain_text_display = True
    interpreter.display_message("**bold** text")
    assert "**bold** text" in capsys.readouterr().out


def test_display_message_markdown_mode():
    """When not in plain_text mode, display_message delegates to display_markdown_message."""
    interpreter = OpenInterpreter()
    interpreter.plain_text_display = False
    with mock.patch("interpreter.core.core.display_markdown_message") as mock_display:
        interpreter.display_message("**bold** text")
    mock_display.assert_called_once_with("**bold** text")


def test_get_oi_dir_returns_oi_dir():
    """get_oi_dir returns the oi_dir path for use in profiles."""
    from interpreter.terminal_interface.utils.oi_dir import oi_dir

    interpreter = OpenInterpreter()
    assert interpreter.get_oi_dir() == oi_dir


def test_conversation_history_saved(tmp_path, monkeypatch):
    """When conversation_history is on, chat saves messages to a JSON file."""
    interpreter = OpenInterpreter()
    interpreter.conversation_history = True
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.conversation_filename = "test_conv.json"

    with mock.patch.object(interpreter, "_respond_and_store", return_value=iter([])):
        interpreter.chat(message="hello", display=False)

    saved_path = tmp_path / "test_conv.json"
    assert saved_path.exists()
    with open(saved_path) as f:
        saved = json.load(f)
    assert saved[-1]["content"] == "hello"


def test_conversation_history_generates_filename(tmp_path, monkeypatch):
    """First chat without a conversation_filename generates one from the first message."""
    interpreter = OpenInterpreter()
    interpreter.conversation_history = True
    interpreter.conversation_history_path = str(tmp_path)
    interpreter.conversation_filename = None

    with mock.patch.object(interpreter, "_respond_and_store", return_value=iter([])):
        interpreter.chat(message="hello world", display=False)

    assert interpreter.conversation_filename is not None
    assert interpreter.conversation_filename.endswith(".json")
    assert "hello" in interpreter.conversation_filename


def test_max_output_rejects_boolean():
    """max_output rejects booleans even though bool is a subclass of int."""
    with pytest.raises(ValueError, match="positive integer"):
        OpenInterpreter(max_output=True)


def test_max_output_setter_rejects_invalid():
    """max_output setter rejects invalid values after construction."""
    interpreter = OpenInterpreter()
    with pytest.raises(ValueError, match="positive integer"):
        interpreter.max_output = -5
    with pytest.raises(ValueError, match="positive integer"):
        interpreter.max_output = "large"


def test_reset_resets_last_messages_count():
    """reset() clears last_messages_count along with messages."""
    interpreter = OpenInterpreter()
    interpreter.messages = [{"role": "user", "content": "hi"}]
    interpreter.last_messages_count = 1
    with mock.patch.object(interpreter.computer, "terminate"):
        interpreter.reset()
    assert interpreter.last_messages_count == 0


def test_reset_runs_terminal_teardown_outside_launch_lock():
    """Teardown hooks and cleanup workers can run without deadlocking reset."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    terminal = interpreter.computer.terminal
    worker_done = threading.Event()
    cleaned = []

    class CleanupRuntime:
        name = "Other"

        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": "cleaned"}

        def stop(self):
            pass

        def terminate(self):
            self.stop()

    class Runtime:
        name = "Custom"

        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": "x"}

        def stop(self):
            pass

        def terminate(self):
            def cleanup():
                cleaned.extend(
                    list(terminal.run("other", "cleanup", stream=False))
                )
                worker_done.set()

            worker = threading.Thread(target=cleanup, daemon=True)
            worker.start()
            worker.join(1)
            assert worker_done.is_set(), "reset() held the launch lock"

    terminal.get_language = (
        lambda language: CleanupRuntime if language == "other" else Runtime
    )
    terminal._active_languages["custom"] = Runtime()
    with mock.patch.object(terminal, "terminate") as terminal_terminate:
        interpreter.reset()

    assert worker_done.is_set()
    assert cleaned == [
        {"type": "console", "format": "output", "content": "cleaned"}
    ]
    terminal_terminate.assert_not_called()
    terminal.terminate()


def test_reset_preserves_successor_runtime_installed_during_teardown():
    """A replacement conversation's runtime survives reset's unlocked teardown."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    terminal = interpreter.computer.terminal
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    outcome = {}

    class Runtime:
        name = "Custom"

        def __init__(self):
            self.label = "new"

        def run(self, code):
            yield {"type": "console", "format": "output", "content": self.label}

        def stop(self):
            pass

        def terminate(self):
            if self.label == "old":
                terminate_started.set()
                assert allow_terminate.wait(2)

    terminal.get_language = lambda language: Runtime
    old_runtime = Runtime()
    old_runtime.label = "old"
    terminal._active_languages["custom"] = old_runtime

    def reset():
        try:
            interpreter.reset()
        except BaseException as exc:  # pragma: no cover - asserted below
            outcome["error"] = exc

    resetter = threading.Thread(target=reset, daemon=True)
    resetter.start()
    try:
        assert terminate_started.wait(2)
        successor = terminal._streaming_run("custom", "new", display=False)
        assert next(successor)["content"] == "new"
        successor_runtime = terminal._active_languages["custom"]
        assert successor_runtime is not old_runtime
    finally:
        allow_terminate.set()
        resetter.join(2)
    assert not resetter.is_alive()
    assert "error" not in outcome
    assert terminal._active_languages["custom"] is successor_runtime
    successor.close()
    terminal.terminate()


def test_reset_custom_computer_super_terminate_preserves_successor_runtime():
    """A custom terminate hook calling super cannot rescan successor runtimes."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    computer = interpreter.computer
    terminal = computer.terminal
    terminated = []
    outcome = {}

    class SuccessorRuntime:
        name = "Other"

        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def stop(self):
            pass

        def terminate(self):
            terminated.append("successor")

    class OldRuntime:
        name = "Custom"

        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def stop(self):
            pass

        def terminate(self):
            terminated.append("old")
            successor = terminal._streaming_run("other", "new", display=False)
            assert next(successor)["content"] == "new"
            outcome["successor_stream"] = successor
            outcome["successor_runtime"] = terminal._active_languages["other"]

    terminal.get_language = (
        lambda language: SuccessorRuntime if language == "other" else OldRuntime
    )
    terminal._active_languages["custom"] = OldRuntime()
    computer.terminate = lambda: Computer.terminate(computer)

    interpreter.reset()

    successor = outcome["successor_stream"]
    try:
        assert terminal._active_languages["other"] is outcome["successor_runtime"]
        assert terminated == ["old"]
    finally:
        successor.close()
        terminal.terminate()


def test_reset_preserves_successor_python_flags_after_teardown_hook():
    """Setup imported by a successor runtime during teardown is not cleared again."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    computer = interpreter.computer
    terminal = computer.terminal
    computer.import_skills = True
    imported = []
    computer.skills.import_skills = lambda: imported.append(True)
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    outcome = {}

    class Runtime:
        name = "Python"

        def __init__(self):
            self.label = "new"

        def run(self, code):
            yield {"type": "console", "format": "output", "content": self.label}

        def stop(self):
            pass

        def terminate(self):
            pass

    terminal.get_language = lambda language: Runtime
    old_runtime = Runtime()
    old_runtime.label = "old"
    terminal._active_languages["python"] = old_runtime
    computer._has_imported_computer_api = True
    computer._has_imported_skills = True

    def terminate_hook():
        terminate_started.set()
        assert allow_terminate.wait(2)

    computer.terminate = terminate_hook

    def reset():
        try:
            interpreter.reset()
        except BaseException as exc:  # pragma: no cover - asserted below
            outcome["error"] = exc

    resetter = threading.Thread(target=reset, daemon=True)
    resetter.start()
    try:
        assert terminate_started.wait(2)
        successor = terminal._streaming_run("python", "cleanup", display=False)
        assert next(successor)["content"] == "new"
        successor_runtime = terminal._active_languages["python"]
        assert successor_runtime is not old_runtime
        assert imported == [True]
    finally:
        allow_terminate.set()
        resetter.join(2)
    assert not resetter.is_alive()
    assert "error" not in outcome
    assert terminal._active_languages["python"] is successor_runtime
    assert computer._has_imported_skills is True
    successor.close()
    terminal.terminate()


def test_reset_calls_instance_terminate_when_computer_class_lacks_it():
    """reset() calls a duck-typed computer's instance terminate without class lookup failure."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    terminal = interpreter.computer.terminal
    terminated = []

    class DuckComputer:
        pass

    computer = DuckComputer()
    computer.terminal = terminal
    computer._has_imported_computer_api = False
    computer._has_imported_skills = False
    computer.terminate = lambda: terminated.append(True)
    interpreter.computer = computer
    interpreter.messages = [{"role": "user", "content": "hi"}]

    interpreter.reset()

    assert terminated == [True]
    assert interpreter.messages == []


def test_reset_clears_imported_skills_flag_for_next_kernel():
    """reset() allows the successor Python kernel to import skills again."""
    interpreter = OpenInterpreter()
    interpreter.computer._has_imported_computer_api = True
    interpreter.computer._has_imported_skills = True
    with mock.patch.object(interpreter.computer, "terminate"):
        interpreter.reset()
    assert interpreter.computer._has_imported_computer_api is False
    assert interpreter.computer._has_imported_skills is False


def test_reset_starts_a_new_conversation_file(tmp_path):
    """reset() drops conversation_filename along with the messages.

    The autosave only picks a new name when the filename is falsy, so a stale
    one makes the next turn reopen the previous conversation's file in "w"
    mode and destroy it.
    """
    interpreter = OpenInterpreter(conversation_history_path=str(tmp_path))
    interpreter.conversation_history = True

    with mock.patch.object(interpreter, "_respond_and_store", return_value=iter([])):
        interpreter.chat(message="first conversation about apples", display=False)
    first_filename = interpreter.conversation_filename

    interpreter.reset()
    assert interpreter.conversation_filename is None

    with mock.patch.object(interpreter, "_respond_and_store", return_value=iter([])):
        interpreter.chat(message="second conversation about pears", display=False)

    assert interpreter.conversation_filename != first_filename
    with open(tmp_path / first_filename) as f:
        assert json.load(f)[0]["content"] == "first conversation about apples"


def test_chat_handles_generator_exit():
    """chat() resets responding flag when GeneratorExit is raised."""
    interpreter = OpenInterpreter()

    def raise_generator_exit(*args, **kwargs):
        """Simulate the generator being closed early."""
        raise GeneratorExit()

    with mock.patch.object(interpreter, "_streaming_chat", side_effect=raise_generator_exit):
        try:
            interpreter.chat(message="hello", stream=True)
        except GeneratorExit:
            pass
    assert interpreter.responding is False


def test_chat_sends_telemetry_on_error():
    """When chat errors and telemetry is on, an error telemetry event is sent."""
    interpreter = OpenInterpreter()
    interpreter.disable_telemetry = False
    interpreter.offline = False

    def raise_error(*args, **kwargs):
        """Simulate an error during streaming."""
        raise ValueError("API failed")

    with mock.patch.object(interpreter, "_streaming_chat", side_effect=raise_error):
        with mock.patch("interpreter.core.core.send_telemetry") as mock_telemetry:
            try:
                interpreter.chat(message="hello", stream=True)
            except ValueError:
                pass
    error_calls = [
        c for c in mock_telemetry.call_args_list if c[0][0] == "errored"
    ]
    assert len(error_calls) == 1
    assert error_calls[0][1]["properties"]["error"] == "API failed"


def test_chat_accumulates_reasoning_content_across_chunks():
    """Reasoning deltas on successive message chunks accumulate on the stored message (issue #215)."""
    interpreter = OpenInterpreter()
    interpreter.auto_run = False
    chunks = [
        {"type": "message", "content": "a", "reasoning_content": "r1"},
        {"type": "message", "content": "b", "reasoning_content": "r2"},
    ]
    with mock.patch.object(interpreter.llm, "run", return_value=iter(chunks)):
        list(interpreter.chat(message="hi", display=False))
    assert interpreter.messages[-1] == {
        "role": "assistant",
        "type": "message",
        "content": "ab",
        "reasoning_content": "r1r2",
    }


def test_chat_accumulates_a_reasoning_only_chunk():
    """A reasoning-only chunk is stored, not skipped before accumulation (issue #215)."""
    interpreter = OpenInterpreter()
    interpreter.auto_run = False
    chunks = [
        {"type": "message", "content": "", "reasoning_content": "r1"},
        {"type": "message", "content": "answer", "reasoning_content": "r2"},
    ]
    with mock.patch.object(interpreter.llm, "run", return_value=iter(chunks)):
        list(interpreter.chat(message="hi", display=False))
    assert interpreter.messages[-1] == {
        "role": "assistant",
        "type": "message",
        "content": "answer",
        "reasoning_content": "r1r2",
    }


def test_chat_runs_code_before_a_trailing_reasoning_message():
    """A reasoning-only chunk after code must not stop the code from running."""
    interpreter = OpenInterpreter()
    interpreter.auto_run = True
    chunks = [
        {"type": "code", "format": "python", "content": "1+1"},
        {"type": "message", "content": "", "reasoning_content": "done thinking"},
    ]
    executed = []

    def fake_run(language, code, **kwargs):
        executed.append(code)
        yield {"type": "console", "format": "output", "content": "42"}

    interpreter.computer.run = fake_run
    with mock.patch.object(interpreter.llm, "run", return_value=iter(chunks)):
        list(interpreter.chat(message="hi", display=False))

    assert executed == ["1+1"]


def test_chat_merges_reasoning_into_the_current_code_message():
    """Reasoning streamed during code stays on the code message, not a split one."""
    interpreter = OpenInterpreter()
    interpreter.auto_run = True
    chunks = [
        {"type": "code", "format": "python", "content": "print(1)"},
        {"type": "message", "content": "", "reasoning_content": "thinking"},
    ]

    def fake_run(language, code, **kwargs):
        yield {"type": "console", "format": "output", "content": "1"}

    interpreter.computer.run = fake_run
    with mock.patch.object(interpreter.llm, "run", return_value=iter(chunks)):
        list(interpreter.chat(message="hi", display=False))

    code_messages = [m for m in interpreter.messages if m["type"] == "code"]
    assert len(code_messages) == 1
    assert code_messages[0]["reasoning_content"] == "thinking"


def test_wait_joins_non_blocking_chat_thread_before_returning():
    """wait() must not return before a non-blocking chat thread has claimed and finished."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = lambda _message: None
    interpreter.last_messages_count = 0
    interpreter.messages = []

    def fake_respond():
        interpreter.messages.append(
            {"role": "assistant", "type": "message", "content": "reply"}
        )
        yield {"role": "assistant", "type": "message", "content": "reply"}

    interpreter._respond_and_store = fake_respond
    interpreter.chat(message="hello", display=False, blocking=False)
    messages = interpreter.wait()
    assert messages == [
        {"role": "assistant", "type": "message", "content": "reply"}
    ]


def test_wait_ignores_nonblocking_thread_that_failed_to_start():
    """A launch failure clears pending thread state so wait() never joins it."""
    interpreter = OpenInterpreter()
    with mock.patch(
        "threading.Thread.start", side_effect=RuntimeError("cannot start")
    ):
        with pytest.raises(RuntimeError, match="cannot start"):
            interpreter.chat(message="hello", blocking=False)
    assert interpreter._pending_chat_thread is None
    assert interpreter.wait() == []


def test_interrupted_nonblocking_chat_start_cancels_worker_before_handoff(
    monkeypatch,
):
    """A start interrupt after OS launch cannot leave an untracked chat worker."""
    from types import SimpleNamespace

    from interpreter.core import core as core_module

    oi = OpenInterpreter(conversation_history=False, offline=True)
    calls = []
    created = []
    real_thread = threading.Thread

    class InterruptingThread:
        def __init__(self, target=None, args=(), daemon=None):
            self._thread = real_thread(target=target, args=args, daemon=daemon)
            created.append(self)

        def start(self):
            self._thread.start()
            raise KeyboardInterrupt

        def join(self, *args, **kwargs):
            return self._thread.join(*args, **kwargs)

        def is_alive(self):
            return self._thread.is_alive()

    monkeypatch.setattr(
        core_module,
        "threading",
        SimpleNamespace(
            Thread=InterruptingThread,
            Event=threading.Event,
            Lock=threading.Lock,
            RLock=threading.RLock,
            current_thread=threading.current_thread,
            local=threading.local,
        ),
    )

    def fake_respond(_interpreter, stream_owner=None):
        calls.append("respond")
        yield {"role": "assistant", "type": "message", "content": "reply"}

    with mock.patch.object(core_module, "respond", fake_respond):
        with pytest.raises(KeyboardInterrupt):
            oi.chat(message="hello", display=False, blocking=False)

    assert len(created) == 1
    created[0].join(2)
    assert not created[0].is_alive()
    assert calls == []
    assert oi._pending_chat_workers == []
    assert oi._pending_chat_thread is None
    assert not oi._pending_chat_accepted_outcomes


def test_wait_reraises_rejected_nonblocking_worker_instead_of_polling_successor():
    """A rejected worker error reaches wait() without polling another stream."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    owner = object()
    interpreter._conversation_owner = owner
    interpreter.responding = True

    interpreter.chat(message="hello", display=False, blocking=False)
    with pytest.raises(RuntimeError, match="already streaming"):
        interpreter.wait()

    assert interpreter._conversation_owner is owner
    assert interpreter.responding is True


def test_rejected_nonblocking_worker_keeps_accepted_worker_for_wait():
    """A rejected second worker must not hide the accepted worker wait() must join."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.display_message = lambda _message: None
    started = threading.Event()
    allow = threading.Event()
    wait_done = threading.Event()
    waited = {}

    def fake_respond(_interpreter, stream_owner=None):
        started.set()
        assert allow.wait(5)
        yield {"role": "assistant", "type": "message", "content": "from A"}

    def run_wait():
        try:
            waited["value"] = oi.wait()
        except BaseException as exc:
            waited["error"] = exc
        finally:
            wait_done.set()

    with mock.patch("interpreter.core.core.respond", fake_respond):
        oi.chat(message="A", display=False, blocking=False)
        assert started.wait(5)
        oi.chat(message="B", display=False, blocking=False)
        deadline = time.time() + 5
        while True:
            with oi._pending_chat_lock:
                rejected = next(
                    iter(oi._pending_chat_rejected_outcomes),
                    None,
                )
            if rejected is not None:
                break
            assert time.time() < deadline, "rejected worker never retired"
            time.sleep(0.01)
        rejected["thread"].join(5)
        assert rejected["accepted"] is False
        assert rejected["record"].get("error") is not None
        with oi._pending_chat_lock:
            assert oi._pending_chat_thread is not rejected["thread"]

        waiter = threading.Thread(target=run_wait)
        waiter.start()
        try:
            assert not wait_done.wait(0.2)
            allow.set()
            waiter.join(5)
        finally:
            allow.set()
            waiter.join(5)

    assert "error" not in waited, waited.get("error")
    assert waited["value"] == [
        {"role": "assistant", "type": "message", "content": "from A"}
    ]


def test_nonblocking_workers_retire_and_completed_outcomes_are_bounded():
    """Completed workers leave the in-flight list and retained outcomes stay bounded."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "reply"}

    total = _PENDING_CHAT_COMPLETED_OUTCOMES + 4
    with mock.patch("interpreter.core.core.respond", fake_respond):
        for index in range(total):
            oi.chat(message=f"message {index}", display=False, blocking=False)
            expected = min(index + 1, _PENDING_CHAT_COMPLETED_OUTCOMES)
            deadline = time.time() + 5
            while True:
                with oi._pending_chat_lock:
                    if (
                        not oi._pending_chat_workers
                        and len(oi._pending_chat_accepted_outcomes) == expected
                        and len(oi._pending_chat_rejected_outcomes) == 0
                    ):
                        break
                assert time.time() < deadline, "worker did not retire"
                time.sleep(0.01)

    assert oi._pending_chat_workers == []
    assert (
        len(oi._pending_chat_accepted_outcomes)
        == _PENDING_CHAT_COMPLETED_OUTCOMES
    )
    assert oi._pending_chat_rejected_outcomes == deque(maxlen=_PENDING_CHAT_COMPLETED_OUTCOMES)


def test_wait_returns_retired_accepted_result_over_later_rejected_worker():
    """A completed accepted result survives a later rejected launch for wait()."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "from A"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        oi.chat(message="A", display=False, blocking=False)
        deadline = time.time() + 5
        while True:
            with oi._pending_chat_lock:
                if (
                    not oi._pending_chat_workers
                    and len(oi._pending_chat_accepted_outcomes) == 1
                ):
                    break
            assert time.time() < deadline, "accepted worker did not retire"
            time.sleep(0.01)

        owner = object()
        oi._conversation_owner = owner
        oi.responding = True
        oi.chat(message="B", display=False, blocking=False)
        deadline = time.time() + 5
        while True:
            with oi._pending_chat_lock:
                if (
                    not oi._pending_chat_workers
                    and len(oi._pending_chat_rejected_outcomes) == 1
                ):
                    break
            assert time.time() < deadline, "rejected worker did not retire"
            time.sleep(0.01)

        result = oi.wait()

    assert result == [
        {"role": "assistant", "type": "message", "content": "from A"}
    ]
    assert oi._conversation_owner is owner
    assert oi.responding is True


def test_wait_keeps_accepted_result_when_rejections_fill_rejected_store():
    """Rejected worker outcomes cannot evict the latest accepted reply."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "from A"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        oi.chat(message="A", display=False, blocking=False)
        deadline = time.time() + 5
        while True:
            with oi._pending_chat_lock:
                if (
                    not oi._pending_chat_workers
                    and len(oi._pending_chat_accepted_outcomes) == 1
                ):
                    break
            assert time.time() < deadline, "accepted worker did not retire"
            time.sleep(0.01)

        owner = object()
        oi._conversation_owner = owner
        oi.responding = True
        for index in range(_PENDING_CHAT_COMPLETED_OUTCOMES + 3):
            oi.chat(message=f"rejected {index}", display=False, blocking=False)
            expected = min(
                index + 1, _PENDING_CHAT_COMPLETED_OUTCOMES
            )
            deadline = time.time() + 5
            while True:
                with oi._pending_chat_lock:
                    if (
                        not oi._pending_chat_workers
                        and len(oi._pending_chat_rejected_outcomes) == expected
                    ):
                        break
                assert time.time() < deadline, "rejected worker did not retire"
                time.sleep(0.01)

        with oi._pending_chat_lock:
            assert len(oi._pending_chat_accepted_outcomes) == 1
            assert (
                len(oi._pending_chat_rejected_outcomes)
                == _PENDING_CHAT_COMPLETED_OUTCOMES
            )
        result = oi.wait()

    assert result == [
        {"role": "assistant", "type": "message", "content": "from A"}
    ]
    assert oi._conversation_owner is owner
    assert oi.responding is True


def test_wait_restores_claimed_outcomes_when_join_is_interrupted():
    """An interrupt during join must not consume a completed accepted result."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.responding = False
    reply = [{"role": "assistant", "type": "message", "content": "saved"}]

    class InterruptJoinOnce:
        def __init__(self):
            self.calls = 0

        def join(self):
            self.calls += 1
            if self.calls == 1:
                raise KeyboardInterrupt

    worker = InterruptJoinOnce()
    done = {
        "sequence": 1,
        "accepted": True,
        "thread": object(),
        "record": {"result": reply},
    }
    pending = {
        "sequence": 2,
        "accepted": False,
        "thread": worker,
        "record": {"result": ["other"]},
    }
    oi._pending_chat_sequence = 2
    oi._pending_chat_accepted_outcomes = deque(
        [done], maxlen=_PENDING_CHAT_COMPLETED_OUTCOMES
    )
    oi._pending_chat_workers = [pending]

    with pytest.raises(KeyboardInterrupt):
        oi.wait()

    assert list(oi._pending_chat_accepted_outcomes) == [done]
    assert oi._pending_chat_thread is done["thread"]
    assert oi.wait() == reply
    assert worker.calls == 2


def test_wait_restores_claimed_outcomes_when_current_thread_lookup_fails():
    """A failure before joining starts must not discard already-claimed outcomes."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.responding = False
    reply = [{"role": "assistant", "type": "message", "content": "kept"}]
    done = {
        "sequence": 1,
        "accepted": True,
        "thread": object(),
        "record": {"result": reply},
    }
    oi._pending_chat_sequence = 1
    oi._pending_chat_accepted_outcomes = deque(
        [done], maxlen=_PENDING_CHAT_COMPLETED_OUTCOMES
    )

    with mock.patch(
        "interpreter.core.core.threading.current_thread",
        side_effect=RuntimeError("thread lookup failed"),
    ):
        with pytest.raises(RuntimeError, match="thread lookup failed"):
            oi.wait()

    assert list(oi._pending_chat_accepted_outcomes) == [done]
    assert oi.wait() == reply


def test_retired_outcomes_keep_highest_sequence_when_older_finishes_last():
    """Out-of-order retirements retain the newest launch rather than newest completion."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    newest = {
        "sequence": _PENDING_CHAT_COMPLETED_OUTCOMES + 1,
        "accepted": True,
        "thread": object(),
        "record": {"result": ["newest"]},
    }
    oi._retire_pending_chat_worker(newest)
    for sequence in range(1, _PENDING_CHAT_COMPLETED_OUTCOMES + 1):
        oi._retire_pending_chat_worker(
            {
                "sequence": sequence,
                "accepted": True,
                "thread": object(),
                "record": {"result": [f"reply {sequence}"]},
            }
        )

    assert [entry["sequence"] for entry in oi._pending_chat_accepted_outcomes] == list(
        range(2, _PENDING_CHAT_COMPLETED_OUTCOMES + 2)
    )


def test_wait_restores_claimed_outcomes_when_final_lock_is_interrupted():
    """An interrupt while taking the final lock must not discard the selected result."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.responding = False
    reply = [{"role": "assistant", "type": "message", "content": "kept"}]
    done = {
        "sequence": 1,
        "accepted": True,
        "thread": object(),
        "record": {"result": reply},
    }

    class InterruptSecondLock:
        def __init__(self, real_lock):
            self.real_lock = real_lock
            self.entries = 0

        def __enter__(self):
            self.entries += 1
            if self.entries == 2:
                raise KeyboardInterrupt
            return self.real_lock.__enter__()

        def __exit__(self, *args):
            return self.real_lock.__exit__(*args)

    oi._pending_chat_sequence = 1
    oi._pending_chat_accepted_outcomes = deque(
        [done], maxlen=_PENDING_CHAT_COMPLETED_OUTCOMES
    )
    oi._pending_chat_lock = InterruptSecondLock(oi._pending_chat_lock)

    with pytest.raises(KeyboardInterrupt):
        oi.wait()

    assert list(oi._pending_chat_accepted_outcomes) == [done]
    assert oi.wait() == reply



def test_wait_keeps_joined_worker_outcome_when_transfer_is_interrupted():
    """A joined worker outcome survives an interrupt while removing its stored stores."""
    from collections import deque

    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.responding = False
    reply = [{"role": "assistant", "type": "message", "content": "joined"}]

    class InterruptingDeque(deque):
        def __iter__(self):
            if getattr(self, "interrupt_next", False):
                self.interrupt_next = False
                raise KeyboardInterrupt
            return super().__iter__()

    class Worker:
        def join(self):
            oi._pending_chat_accepted_outcomes.interrupt_next = True

    pending = {
        "sequence": 1,
        "accepted": True,
        "thread": Worker(),
        "record": {"result": reply},
    }
    oi._pending_chat_sequence = 1
    oi._pending_chat_workers = [pending]
    with mock.patch("interpreter.core.core.deque", InterruptingDeque):
        with pytest.raises(KeyboardInterrupt):
            oi.wait()

        assert oi._pending_chat_workers == []
        assert pending in list(oi._pending_chat_accepted_outcomes)
        assert oi.wait() == reply
