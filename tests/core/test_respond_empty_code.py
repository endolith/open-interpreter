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
        max_output=2800,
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


def _execute_call(code, language="python", call_id="call_2"):
    return {
        "id": call_id,
        "name": "execute",
        "arguments": json.dumps({"language": language, "code": code}),
    }


def _code_chunk(code, language="python"):
    return {"type": "code", "format": language, "content": code}


def _record_computer_runs(interpreter):
    executed = []

    def computer_run(language, code, **kwargs):
        executed.append((language, code))
        return iter([])

    interpreter.computer.run = computer_run
    return executed


def test_whitespace_only_primary_serves_pending_tool_call():
    """Whitespace-only primary code must not strand queued sibling calls.

    The warning is stored in the transcript, so continuing lets the next
    iteration see no pending code message and serve the queued call.
    """
    interpreter = _interpreter_with_code("   ")
    interpreter._pending_tool_calls = [_execute_call("print(2)")]
    executed = _record_computer_runs(interpreter)

    def run(messages):
        if interpreter._pending_tool_calls:
            interpreter._pending_tool_calls.pop(0)
            yield _code_chunk("print(2)")

    interpreter.llm.run = run

    chunks = _drive(interpreter)

    assert ("python", "print(2)") in executed
    assert interpreter._pending_tool_calls == []
    assert any("empty" in (chunk.get("content") or "").lower() for chunk in chunks)


def test_repeated_unsupported_code_with_queue_serves_pending_tool_call():
    """A repeated unsupported primary call must not strand queued siblings.

    The first occurrence warns and retries. When the same unsupported block
    recurs while a queued call remains, the loop continues to serve it
    instead of breaking.
    """
    interpreter = _interpreter_without_code()
    executed = _record_computer_runs(interpreter)
    calls = []

    def run(messages):
        calls.append(messages)
        if len(calls) == 1:
            interpreter._pending_tool_calls.extend(
                [
                    _execute_call("puts 1", language="ruby", call_id="call_2"),
                    _execute_call("print(2)", language="python", call_id="call_3"),
                ]
            )
            yield _code_chunk("puts 1", language="ruby")
            return
        if interpreter._pending_tool_calls:
            pending = interpreter._pending_tool_calls.pop(0)
            arguments = json.loads(pending["arguments"])
            yield _code_chunk(arguments["code"], language=arguments["language"])

    interpreter.llm.run = run

    _drive(interpreter)

    assert ("python", "print(2)") in executed
    assert interpreter._pending_tool_calls == []


def test_loop_mode_drains_queued_calls_before_rewriting_history():
    """Queued sibling calls run before the loop branch rewrites history.

    With loop_message equal to the user text, the loop rewrite removes the
    user message. The runner would then see a replacement history and clear
    the queue, so the sibling must be served first.
    """
    interpreter = _interpreter_without_code()
    interpreter.loop = True
    interpreter.loop_message = "go"
    interpreter.loop_breakers = ["done"]
    executed = _record_computer_runs(interpreter)
    observed = []

    def run(messages):
        observed.append([m.get("content") for m in interpreter.messages])
        if len(observed) == 1:
            interpreter._pending_tool_calls = [_execute_call("print(2)")]
            yield {"type": "message", "content": "still working"}
            return
        if interpreter._pending_tool_calls:
            interpreter._pending_tool_calls.pop(0)
            yield _code_chunk("print(2)")
            return
        yield {"type": "message", "content": "done"}

    interpreter.llm.run = run
    chunks = _drive(interpreter)

    assert ("python", "print(2)") in executed
    assert "go" in observed[1]
    assert interpreter._pending_tool_calls == []
    assert any(chunk.get("type") == "code" for chunk in chunks)


def test_confirmation_runs_approved_block_not_appended_response_code():
    """An independent response's later code block cannot run under this approval.

    While a confirmation is paused, another response can append its own code
    block to the shared transcript. Resuming must execute the approved block,
    not whichever code message happens to be last.
    """
    interpreter = _interpreter_with_code("print('approved')", "python")
    interpreter.auto_run = False
    executed = _record_computer_runs(interpreter)
    stream = respond(interpreter)

    confirmation = next(stream)
    assert confirmation["type"] == "confirmation"
    assert confirmation["content"]["content"] == "print('approved')"

    interpreter.messages.append(
        {
            "role": "assistant",
            "type": "code",
            "format": "shell",
            "content": "echo other",
        }
    )
    next(stream)

    assert executed == [("python", "print('approved')")]
    interpreter.messages.append(
        {"role": "assistant", "type": "message", "content": "done"}
    )
    list(stream)


def test_confirmation_preserves_edits_to_approved_block():
    """Editing the approved code message still updates code and language."""
    interpreter = _interpreter_with_code("print('old')", "python")
    executed = _record_computer_runs(interpreter)
    stream = respond(interpreter)

    next(stream)
    interpreter.messages[0]["content"] = "echo edited"
    interpreter.messages[0]["format"] = "shell"
    next(stream)

    assert executed == [("shell", "echo edited")]
    interpreter.messages.append(
        {"role": "assistant", "type": "message", "content": "done"}
    )
    list(stream)
