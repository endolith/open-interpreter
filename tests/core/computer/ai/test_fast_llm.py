"""Tests for ``interpreter.core.computer.ai.ai.fast_llm``.

``fast_llm`` sends an independent summary transcript through ``llm.run()``
without touching the interpreter's chat state. These tests pin the happy path
and exception propagation.
"""

from types import SimpleNamespace

import pytest

from interpreter.core.computer.ai.ai import fast_llm


def _llm(run):
    interpreter = SimpleNamespace(messages=["old"], system_message="old_sys")
    return SimpleNamespace(interpreter=interpreter, run=run)


def test_fast_llm_returns_joined_message_content_without_restoring_state():
    """fast_llm() joins message chunks and leaves interpreter chat state untouched."""
    llm = _llm(
        lambda messages: iter(
            [
                {"type": "message", "content": "ans"},
                {"type": "message", "content": "wer"},
            ]
        )
    )

    result = fast_llm(llm, "sys", "user")

    assert result == "answer"
    assert llm.interpreter.messages == ["old"]
    assert llm.interpreter.system_message == "old_sys"


def test_fast_llm_propagates_run_exception():
    """If llm.run() raises, fast_llm() propagates the original exception."""
    def run(messages):
        raise RuntimeError("boom")

    llm = _llm(run)

    with pytest.raises(RuntimeError, match="boom"):
        fast_llm(llm, "sys", "user")

    assert llm.interpreter.messages == ["old"]
    assert llm.interpreter.system_message == "old_sys"
