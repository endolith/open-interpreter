from unittest import mock

import pytest

from interpreter import OpenInterpreter


def test_respond_and_store_merges_consecutive_chunks():
    """Consecutive assistant message chunks of the same type are merged into one stored message."""
    interpreter = OpenInterpreter()
    interpreter.messages = []

    def fake_respond(_interpreter):
        yield {"role": "assistant", "type": "message", "content": "Hello "}
        yield {"role": "assistant", "type": "message", "content": "world"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        chunks = list(interpreter._respond_and_store())

    assert interpreter.messages[-1]["content"] == "Hello world"
    assert chunks[0].get("start") is True
    assert chunks[0]["role"] == "assistant"


def test_respond_and_store_skips_ephemeral_review_chunks():
    """Review-type chunks are yielded but not persisted to the conversation history."""
    interpreter = OpenInterpreter()
    interpreter.messages = []

    def fake_respond(_interpreter):
        yield {"role": "assistant", "type": "review", "format": "safe", "content": "ok"}
        yield {"role": "assistant", "type": "message", "content": "done"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(interpreter._respond_and_store())

    assert len(interpreter.messages) == 1


def test_respond_and_store_preserves_verbose():
    """`verbose` stays on through a turn, so per-turn diagnostics can actually print.

    `_respond_and_store` used to unset `verbose` before streaming, which silently
    disabled `--verbose`, `%verbose true` and `OpenInterpreter(verbose=True)` for
    everything that reads the flag during a turn (and left it off afterwards).
    """
    interpreter = OpenInterpreter(verbose=True)
    interpreter.messages = []
    seen = []

    def fake_respond(_interpreter):
        seen.append(_interpreter.verbose)
        yield {"role": "assistant", "type": "message", "content": "hi"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(interpreter._respond_and_store())

    assert seen == [True]
    assert interpreter.verbose is True


def test_respond_and_store_truncates_console_output():
    """Console output stored via _respond_and_store is truncated to interpreter.max_output."""
    interpreter = OpenInterpreter()
    interpreter.max_output = 100
    interpreter.messages = []

    def fake_respond(_interpreter):
        yield {
            "role": "computer",
            "type": "console",
            "format": "output",
            "content": "x" * 500,
        }

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(interpreter._respond_and_store())

    assert "Output truncated" in interpreter.messages[-1]["content"]


def test_respond_and_store_passes_check_in_through_without_storing():
    """Check-in status is yielded ephemerally and never added to conversation history."""
    interpreter = OpenInterpreter()
    interpreter.messages = []
    check_in_chunk = {
        "role": "computer",
        "type": "console",
        "format": "check_in",
        "content": "[check-in after 120s] wait",
    }

    def fake_respond(_interpreter):
        yield check_in_chunk

    with mock.patch("interpreter.core.core.respond", fake_respond):
        chunks = list(interpreter._respond_and_store())

    assert chunks == [check_in_chunk]
    assert interpreter.messages == []


@pytest.mark.parametrize("interval", [0, 30])
def test_respond_and_store_preserves_check_in_interval_when_merging_code(interval):
    """A later code delta merged into an earlier one must not lose its check-in interval."""
    interpreter = OpenInterpreter()
    interpreter.messages = []

    def fake_respond(_interpreter):
        yield {
            "role": "assistant",
            "type": "code",
            "format": "bash",
            "content": "echo ",
        }
        yield {
            "role": "assistant",
            "type": "code",
            "format": "bash",
            "content": "hi",
            "check_in_interval": interval,
        }

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(interpreter._respond_and_store())

    assert interpreter.messages[-1]["content"] == "echo hi"
    assert interpreter.messages[-1]["check_in_interval"] == interval
