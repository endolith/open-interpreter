import itertools
import json
from types import SimpleNamespace
from unittest import mock

from interpreter.core.respond import respond


class FakeLanguage:
    name = "Python"
    file_extension = "py"


def _interpreter_with_code(code, language="python"):
    terminal = SimpleNamespace(
        languages=[FakeLanguage()],
        get_language=lambda lang: FakeLanguage() if lang == "python" else None,
    )
    return SimpleNamespace(
        system_message="",
        custom_instructions="",
        messages=[
            {"role": "assistant", "type": "code", "format": language, "content": code}
        ],
        computer=SimpleNamespace(
            terminal=terminal,
            import_computer_api=False,
            system_message="",
            run=lambda *a, **k: iter([]),
            verbose=False,
            debug=False,
            emit_images=False,
            max_output=2800,
            save_skills=True,
            to_dict=lambda: {},
        ),
        llm=SimpleNamespace(run=lambda msgs: iter([]), supports_vision=False),
        verbose=False,
        debug=False,
        auto_run=True,
        loop=False,
        loop_message="continue",
        loop_breakers=[],
        sync_computer=False,
        offline=True,
        os=False,
        display_message=mock.Mock(),
        max_budget=0,
    )


def test_empty_code_block_does_not_spin_forever():
    interpreter = _interpreter_with_code("   ")
    chunks = list(itertools.islice(respond(interpreter), 5))
    assert len(chunks) == 1
    assert "empty" in chunks[0]["content"].lower()


def _interpreter_without_code():
    """An interpreter whose last message is the user's, with an empty call queue."""
    interpreter = _interpreter_with_code("")
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "go"}
    ]
    interpreter._pending_tool_calls = []
    return interpreter


def _drive(interpreter, limit=20):
    """Consume respond(), storing chunks the way `_respond_and_store` does.

    Without the storing, the code message would never land in
    ``interpreter.messages``, so respond() would re-run the same LLM call
    forever instead of executing the yielded code.
    """
    chunks = []
    for chunk in itertools.islice(respond(interpreter), limit):
        if chunk.get("format") == "active_line" and chunk.get("content") is None:
            if interpreter.messages[-1]["role"] != "computer":
                interpreter.messages.append(
                    {
                        "role": "computer",
                        "type": "console",
                        "format": "output",
                        "content": "",
                    }
                )
        elif chunk.get("content") not in (None, ""):
            interpreter.messages.append(dict(chunk))
        chunks.append(chunk)
    return chunks


def _llm_that_queues_a_call_then_serves_it(interpreter):
    """First reply queues a call without code; the next one runs the queue."""
    calls = []

    def run(messages):
        calls.append(list(messages))
        if len(calls) == 1:
            interpreter._pending_tool_calls = [
                {
                    "id": "call_2",
                    "name": "execute",
                    "arguments": json.dumps(
                        {"language": "python", "code": "print(2)"}
                    ),
                }
            ]
            return
        if interpreter._pending_tool_calls:
            interpreter._pending_tool_calls.pop()
            yield {
                "type": "code",
                "format": "python",
                "content": "print(2)",
            }

    interpreter.llm.run = run
    return calls


def test_no_code_turn_serves_the_next_queued_call():
    """A response that queues a call but yields no code continues to serve it.

    The selected primary call can arrive with no arguments, leaving the turn
    with nothing to execute while complete sibling calls wait in the queue.
    Breaking there strands them until the next user turn drops them as stale,
    so respond() must keep going until the queue is drained.
    """
    interpreter = _interpreter_without_code()
    calls = _llm_that_queues_a_call_then_serves_it(interpreter)

    chunks = _drive(interpreter)

    code = "".join(chunk["content"] for chunk in chunks if chunk["type"] == "code")
    assert "print(2)" in code
    assert interpreter._pending_tool_calls == []
    assert len(calls) >= 2
