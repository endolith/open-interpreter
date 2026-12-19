"""Tests for ``interpreter.core.computer.ai.ai.fast_llm``.

``fast_llm`` sends an independent summary transcript through ``llm.run()``
without touching the interpreter's chat state. These tests pin the happy path
and exception propagation.
"""

from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter import OpenInterpreter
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
                {"type": "code", "content": "wer"},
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


def test_fast_llm_drains_a_fenced_summary_in_plain_text_mode():
    """Summaries drain past a fenced block without treating prose as code."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.messages = ["old"]
    llm = interpreter.llm
    llm.supports_functions = True
    llm.supports_vision = False
    llm._is_loaded = True
    llm.max_budget = 0
    llm.execution_instructions = "DO NOT EXECUTE IN A SUMMARY"
    captured = {}

    def completions(**params):
        captured.update(params)
        yield {
            "choices": [{"delta": {"content": "Intro\n```text\nbody\n```\n"}, "finish_reason": None}]
        }
        yield {
            "choices": [{"delta": {"content": "Conclusion"}, "finish_reason": "stop"}]
        }

    llm.completions = completions
    with mock.patch(
        "interpreter.core.llm.llm.tt.trim",
        side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
    ):
        summary = fast_llm(llm, "summarize", "user text")

    assert summary == "Intro\n```text\nbody\n```\nConclusion"
    assert "tools" not in captured
    assert all(
        llm.execution_instructions not in str(message.get("content", ""))
        for message in captured["messages"]
    )
    assert interpreter.messages == ["old"]


def test_fast_llm_appends_interpreter_custom_instructions():
    """Independent summary requests keep the user's custom instructions."""
    captured = {}

    def run(messages):
        captured["messages"] = messages
        return iter([{"type": "message", "content": "summary"}])

    llm = _llm(run)
    llm.interpreter.custom_instructions = "Always reply in Spanish."

    assert fast_llm(llm, "Summarize", "text") == "summary"
    assert captured["messages"][0]["content"] == (
        "Summarize\n\nAlways reply in Spanish."
    )
