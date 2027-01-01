import itertools
import threading
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter import OpenInterpreter
from interpreter.core.respond import (
    ResponseWriteTracker,
    _pending_code_message,
    respond,
    snapshot_without_uncommitted_writes,
)
from tests.helpers import ObservingRLock


class FakeLanguage:
    name = "Python"
    file_extension = "py"


def _code_interpreter(*, language="python", code="1+1"):
    terminal = SimpleNamespace(
        languages=[FakeLanguage()],
        get_language=lambda lang: FakeLanguage() if lang == "python" else None,
    )

    def run(lang, code_to_run, **run_kwargs):
        yield {"type": "console", "format": "output", "content": "42"}

    computer = SimpleNamespace(
        terminal=terminal,
        import_computer_api=False,
        system_message="",
        run=run,
        verbose=False,
        debug=False,
        emit_images=False,
        max_output=2800,
        save_skills=True,
        to_dict=lambda: {},
    )

    return SimpleNamespace(
        system_message="You are helpful.",
        custom_instructions="",
        messages=[
            {"role": "assistant", "type": "code", "format": language, "content": code}
        ],
        computer=computer,
        llm=SimpleNamespace(run=lambda msgs: iter([]), supports_vision=False, max_budget=0),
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
        max_output=2800,
    )


def _chunks_through_active_line(interpreter):
    """Collect response chunks up to and including the final active-line marker."""
    chunks = []
    for chunk in respond(interpreter):
        chunks.append(chunk)
        if chunk.get("format") == "active_line":
            break
    return chunks


def test_unsupported_language_yields_console_output():
    """Unknown language names produce a console error instead of executing code."""
    interpreter = _code_interpreter(language="brainfuck", code="++")
    chunks = list(itertools.islice(respond(interpreter), 3))
    outputs = [c for c in chunks if c.get("format") == "output"]
    assert outputs
    assert "disabled or not supported" in outputs[0]["content"]


def test_text_language_converted_to_assistant_message():
    """Code blocks with language 'text' are stored as plain assistant messages, not executed."""
    interpreter = _code_interpreter(language="text", code="notes here")
    list(itertools.islice(respond(interpreter), 1))
    assert interpreter.messages[-1]["type"] == "message"
    assert "notes here" in interpreter.messages[-1]["content"]


def test_py_alias_normalizes_to_python():
    """A ```py fence runs as python: canonical format stored, run called with 'python' (issue #323)."""
    interpreter = _code_interpreter(language="py", code="x = 1")
    seen = []
    inner_run = interpreter.computer.run

    def recording_run(lang, code_to_run, **run_kwargs):
        seen.append(lang)
        return inner_run(lang, code_to_run, **run_kwargs)

    interpreter.computer.run = recording_run
    interpreter.computer.terminal = SimpleNamespace(
        languages=[FakeLanguage()],
        get_language=lambda lang: FakeLanguage() if lang in ("python", "py") else None,
    )
    list(itertools.islice(respond(interpreter), 10))
    assert seen and all(lang == "python" for lang in seen)
    assert interpreter.messages[-1]["format"] == "python"


def test_functions_execute_hallucination_parsed():
    """LLM hallucinations like functions.execute({...}) are parsed into real executable code."""
    code = 'functions.execute({"language": "python", "code": "7*6"})'
    interpreter = _code_interpreter(code=code)
    gen = respond(interpreter)
    list(itertools.islice(gen, 3))
    assert interpreter.messages[0]["content"] == "7*6"
    assert interpreter.messages[0]["format"] == "python"


def test_executeexecute_suffix_stripped():
    """A trailing 'executeexecute' artifact from model output is removed before code runs."""
    interpreter = _code_interpreter(code="print(1)executeexecute")
    list(itertools.islice(respond(interpreter), 3))
    assert interpreter.messages[0]["content"] == "print(1)"


def test_json_code_block_parsed():
    """JSON-shaped code content is parsed to extract language and code fields for execution."""
    interpreter = _code_interpreter(code='{"language": "python", "code": "8*8"}')
    list(itertools.islice(respond(interpreter), 3))
    assert interpreter.messages[0]["content"] == "8*8"


def test_json_code_block_alias_normalizes_to_python():
    """A JSON-wrapped block saying "py" is normalized after extraction (issue #323).

    The alias normalization used to run before the wrapped-code branches, which
    replace the language again — so `{"language": "py", ...}` bypassed the
    python-only fix-ups and stored "py" instead of "python".
    """
    interpreter = _code_interpreter(code='{"language": "py", "code": "x = 1"}')
    seen = []
    inner_run = interpreter.computer.run

    def recording_run(lang, code_to_run, **run_kwargs):
        seen.append(lang)
        return inner_run(lang, code_to_run, **run_kwargs)

    interpreter.computer.run = recording_run
    interpreter.computer.terminal = SimpleNamespace(
        languages=[FakeLanguage()],
        get_language=lambda lang: FakeLanguage() if lang in ("python", "py") else None,
    )
    list(itertools.islice(respond(interpreter), 10))

    assert seen and all(lang == "python" for lang in seen)
    assert interpreter.messages[-1]["format"] == "python"


def test_llm_run_when_last_message_not_code():
    """When the last message is not code, respond delegates to llm.run instead of executing."""
    interpreter = _code_interpreter()
    interpreter.messages = [{"role": "user", "type": "message", "content": "hi"}]
    interpreter.llm.run = lambda msgs: iter([{"type": "message", "content": "hello"}])
    chunks = list(respond(interpreter))
    assert {"role": "assistant", "type": "message", "content": "hello"} in chunks


def _message_interpreter():
    """An interpreter whose last message is plain text (no code to execute)."""
    interpreter = _code_interpreter()
    interpreter.messages = [{"role": "user", "type": "message", "content": "hi"}]
    return interpreter


def test_respond_assembles_full_system_message():
    """respond() builds the system message from the base, language-specific
    messages, custom instructions, and the computer API message."""
    interpreter = _message_interpreter()
    interpreter.computer.import_computer_api = True
    interpreter.computer.system_message = "COMPUTER MSG"
    interpreter.custom_instructions = "CUSTOM MSG"

    class LangWithSystemMessage:
        name = "Python"
        file_extension = "py"
        system_message = "LANG MSG"

    interpreter.computer.terminal.languages = [LangWithSystemMessage()]
    captured = {}
    interpreter.llm.run = lambda msgs: (captured.update(msgs=msgs), iter([]))[1]

    list(respond(interpreter))

    content = captured["msgs"][0]["content"]
    assert content.startswith("You are helpful.")
    assert "LANG MSG" in content
    assert "CUSTOM MSG" in content
    assert "COMPUTER MSG" in content


def test_respond_handles_budget_exceeded():
    """respond() reports the session/max budget and stops on BudgetExceededError.

    max_budget lives on interpreter.llm, not on the interpreter itself (the CLI
    flag and the profile loader both write interpreter.llm.max_budget). The
    handler read interpreter.max_budget, so reaching the budget raised
    AttributeError instead of showing the message. The fake interpreter now
    carries max_budget where the real one does, so the message must render.
    """
    import litellm

    interpreter = _message_interpreter()
    interpreter.llm.max_budget = 5

    def run(msgs):
        raise litellm.exceptions.BudgetExceededError(current_cost=0, max_budget=5)

    interpreter.llm.run = run
    list(respond(interpreter))

    shown = interpreter.display_message.call_args[0][0]
    assert "Max budget exceeded" in shown
    assert "5" in shown  # the limit is reported, not swallowed by an AttributeError


def test_respond_auth_error_raises_with_key_instructions():
    """Auth/api-key errors are re-raised with instructions for resetting the key."""
    interpreter = _message_interpreter()
    interpreter.offline = False

    def run(msgs):
        raise Exception("invalid api key")

    interpreter.llm.run = run
    with pytest.raises(Exception, match="To reset your API key"):
        list(respond(interpreter))


def test_respond_rate_limit_quota_shows_billing_message():
    """Rate-limit/quota errors print the OpenAI billing hint instead of raising."""
    import litellm

    interpreter = _message_interpreter()

    def run(msgs):
        raise litellm.exceptions.RateLimitError(
            "You exceeded your current quota", "openai", "gpt-4o"
        )

    interpreter.llm.run = run
    with mock.patch("interpreter.core.respond.display_markdown_message") as dm:
        list(respond(interpreter))

    dm.assert_called_once()
    assert "quota" in dm.call_args[0][0].lower()


def test_respond_model_access_prompt_switches_to_i_model():
    """Accepting the 'no access' prompt switches to hosted `i` and retries immediately."""
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"
    calls = {"n": 0}

    def run(msgs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("You do not have access to this model")
        return iter(())

    interpreter.llm.run = run
    with mock.patch("builtins.input", return_value="y"):
        list(respond(interpreter))

    assert calls["n"] == 2
    assert interpreter.llm.model == "i"
    assert "Model set to `i`" in interpreter.display_message.call_args_list[0][0][0]


def test_respond_model_access_retry_after_partial_loop_reply():
    """An accepted hosted fallback retries after rollback even in loop mode."""
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"
    interpreter.loop = True
    interpreter.loop_breakers = ["recovered"]
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        if calls["n"] == 1:
            yield {"role": "assistant", "type": "message", "content": "partial"}
            raise Exception("You do not have access to this model")
        assert interpreter.llm.model == "i"
        interpreter.messages.append(
            {"role": "assistant", "type": "message", "content": "recovered"}
        )
        yield {"role": "assistant", "type": "message", "content": "recovered"}

    interpreter.llm.run = run
    with mock.patch("builtins.input", return_value="y"):
        chunks = list(respond(interpreter))

    assert calls["n"] == 2
    assert all(
        message.get("content") != "partial" for message in interpreter.messages
    )
    assert any(chunk.get("content") == "recovered" for chunk in chunks)
    assert not getattr(interpreter, "_response_failed", False)
    assert not getattr(interpreter, "_response_incomplete", False)


def test_respond_model_access_prompt_no_raises():
    """Declining the 'no access' prompt re-raises the original error."""
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"

    def run(msgs):
        raise Exception("You do not have access to this model")

    interpreter.llm.run = run
    with mock.patch("builtins.input", return_value="n"):
        with pytest.raises(Exception, match="have access"):
            list(respond(interpreter))


def test_respond_offline_errors_are_re_raised():
    """Offline sessions re-raise model-access errors rather than prompting."""
    interpreter = _message_interpreter()
    interpreter.llm.model = "gpt-4o"

    def run(msgs):
        raise Exception("You do not have access to this model")

    interpreter.llm.run = run
    with mock.patch("builtins.input") as prompt:
        with pytest.raises(Exception, match="have access"):
            list(respond(interpreter))

    prompt.assert_not_called()


def test_respond_rewrites_import_computer():
    """Python code is stripped of `import computer` when the computer API is
    enabled."""
    interpreter = _code_interpreter(code="import computer\nprint('hi')")
    interpreter.computer.import_computer_api = True
    captured = []

    def run(lang, code, stream=False):
        captured.append(code)
        return iter([{"type": "console", "format": "output", "content": "ok"}])

    interpreter.computer.run = run
    list(itertools.islice(respond(interpreter), 3))

    assert captured
    assert "import computer\n" not in captured[0]
    assert "print('hi')" in captured[0]


def test_respond_parses_bare_json_language_dict():
    """Bare {language: ..., code: ...} dicts are parsed like JSON code blocks."""
    interpreter = _code_interpreter(code='{language: "python", code: "9*9"}')
    list(itertools.islice(respond(interpreter), 3))
    assert interpreter.messages[0]["content"] == "9*9"


def test_respond_yields_traceback_when_code_runner_fails():
    """A failing code runner yields the traceback as console output."""
    interpreter = _code_interpreter()

    def run(lang, code, stream=False):
        raise RuntimeError("nope")

    interpreter.computer.run = run
    chunks = list(itertools.islice(respond(interpreter), 4))
    outputs = [c for c in chunks if c.get("format") == "output"]
    assert any("RuntimeError" in c["content"] for c in outputs)


def test_respond_loop_message_is_inserted():
    """respond() appends the loop message and re-runs the LLM until a loop
    breaker appears."""
    interpreter = _code_interpreter()
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "partial answer"}
    ]
    interpreter.loop = True
    interpreter.loop_message = "Proceed."
    interpreter.loop_breakers = ["The task is complete"]
    captured = {}

    def make_run():
        calls = {"n": 0}

        def run(msgs):
            captured["msgs"] = msgs
            calls["n"] += 1
            if calls["n"] == 1:
                # First response has no loop breaker, so respond() inserts the
                # loop message for the next turn.
                interpreter.messages.append(
                    {"role": "assistant", "type": "message", "content": "still working"}
                )
            else:
                # The second response completes the task.
                interpreter.messages.append(
                    {
                        "role": "assistant",
                        "type": "message",
                        "content": "The task is complete",
                    }
                )
            return iter([])

        return run

    interpreter.llm.run = make_run()
    list(respond(interpreter))

    assert captured["msgs"][-1]["content"] == "Proceed."


def test_respond_os_mode_expands_loop_message():
    """In OS mode the loop message asks for a verification screenshot."""
    interpreter = _code_interpreter()
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "partial"}
    ]
    interpreter.loop = True
    interpreter.loop_message = (
        "If the entire task I asked for is done, stop."
    )
    interpreter.loop_breakers = ["stop"]
    interpreter.os = True
    captured = {}

    def make_run():
        calls = {"n": 0}

        def run(msgs):
            captured["msgs"] = msgs
            calls["n"] += 1
            if calls["n"] == 1:
                interpreter.messages.append(
                    {"role": "assistant", "type": "message", "content": "still working"}
                )
            else:
                interpreter.messages.append(
                    {
                        "role": "assistant",
                        "type": "message",
                        "content": "The task is done, stop",
                    }
                )
            return iter([])

        return run

    interpreter.llm.run = make_run()
    list(respond(interpreter))

    assert "take a screenshot to verify" in captured["msgs"][-1]["content"]


def test_respond_requires_messages():
    """respond() raises AssertionError when called with an empty message list."""
    interpreter = _code_interpreter()
    interpreter.messages = []
    with pytest.raises(AssertionError, match="User message was not passed"):
        next(respond(interpreter))


def test_pending_code_message_ignores_trailing_reasoning():
    """A trailing reasoning-only chunk must not hide the code awaiting execution."""
    code = {"role": "assistant", "type": "code", "format": "python", "content": "1+1"}
    reasoning = {
        "role": "assistant",
        "type": "message",
        "content": "",
        "reasoning_content": "done thinking",
    }

    assert _pending_code_message([code, reasoning]) is code
    assert (
        _pending_code_message(
            [
                code,
                reasoning,
                {
                    "role": "computer",
                    "type": "console",
                    "format": "output",
                    "content": "42",
                },
            ]
        )
        is None
    )


def test_respond_loop_stops_when_the_reply_adds_nothing():
    """A reply that leaves the transcript unchanged makes no progress, so loop
    mode must stop instead of re-sending the identical request forever. Without
    this, an empty completion (a content filter stop, an empty provider
    response) livelocks respond() and bills one request per spin."""
    interpreter = _code_interpreter()
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "Working on it."}
    ]
    interpreter.loop = True
    interpreter.loop_message = "Proceed."
    interpreter.loop_breakers = ["The task is complete"]

    calls = {"n": 0}

    def run(msgs):
        calls["n"] += 1
        if calls["n"] > 5:
            raise RuntimeError("respond() kept re-prompting after an empty reply")
        # An empty reply: nothing is yielded, so nothing is ever stored.
        return iter([])

    interpreter.llm.run = run
    list(respond(interpreter))

    assert calls["n"] == 1


def test_respond_loop_progress_uses_tracker_when_tail_is_unchanged():
    """This request's stored writes count as progress despite another response's tail."""
    interpreter = _message_interpreter()
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "start"},
        {"role": "assistant", "type": "message", "content": "working"},
        {"role": "computer", "type": "console", "format": "output", "content": "out"},
        {"role": "assistant", "type": "message", "content": "other"},
    ]
    interpreter.loop = True
    interpreter.loop_message = "Proceed."
    interpreter.loop_breakers = ["DONE"]
    tracker = ResponseWriteTracker()
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        turn = calls["n"]
        earlier = interpreter.messages[1]
        start = len(earlier["content"])
        delta = f" turn{turn}"
        earlier["content"] += delta
        tracker.message_appended(earlier, "content", start, delta)
        if turn == 2:
            trailing = interpreter.messages[-1]
            old = trailing["content"]
            trailing["content"] = "DONE"
            tracker.message_replaced(trailing, "content", old, "DONE")
        return iter([{"type": "message", "content": "ok"}])

    interpreter.llm.run = run
    list(respond(interpreter, write_tracker=tracker))

    assert calls["n"] == 2
    assert interpreter.messages[1]["content"] == "working turn1 turn2"


def test_respond_loop_tracker_empty_reply_makes_no_progress():
    """A tracked request with no stored writes still stops instead of re-prompting."""
    interpreter = _message_interpreter()
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "Working on it."}
    ]
    interpreter.loop = True
    interpreter.loop_message = "Proceed."
    interpreter.loop_breakers = ["The task is complete"]
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        return iter(())

    interpreter.llm.run = run
    list(respond(interpreter, write_tracker=ResponseWriteTracker()))

    assert calls["n"] == 1


def test_loop_mode_terminates_on_empty_completions():
    """End to end, through the real llm.run and _respond_and_store: when the
    provider returns empty completions, chat() in loop mode must return instead
    of re-sending the same paid request at an unchanging transcript."""
    interpreter = OpenInterpreter(
        disable_telemetry=True, conversation_history=False, loop=True
    )
    interpreter.llm.model = "gpt-4o"
    interpreter.llm._is_loaded = True
    interpreter.llm.api_key = "x"
    interpreter.llm.supports_functions = False
    interpreter.llm.supports_vision = False
    interpreter.llm.context_window = 8000
    interpreter.llm.max_tokens = 1000

    calls = {"n": 0}

    def completions(**params):
        calls["n"] += 1
        if calls["n"] > 5:
            raise RuntimeError("loop mode kept re-prompting after an empty reply")
        if calls["n"] == 1:
            yield {
                "choices": [
                    {"delta": {"content": "Working on it."}, "finish_reason": None}
                ]
            }
            yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        else:
            # An empty reply, e.g. a content filter stop.
            yield {
                "choices": [
                    {"delta": {"content": None}, "finish_reason": "content_filter"}
                ]
            }

    interpreter.llm.completions = completions

    interpreter.chat("do the thing", display=False)

    assert calls["n"] == 2
    assert interpreter.messages[-1]["content"].strip() == "Working on it."


def test_alias_normalization_updates_the_code_message_not_trailing_reasoning():
    """A py block followed by a reasoning-only chunk stores python on the code."""
    code = {
        "role": "assistant",
        "type": "code",
        "format": "py",
        "content": "x = 1",
    }
    reasoning = {
        "role": "assistant",
        "type": "message",
        "content": "",
        "reasoning_content": "done thinking",
    }
    interpreter = _code_interpreter(language="py", code="x = 1")
    interpreter.messages = [code, reasoning]
    interpreter.computer.terminal = SimpleNamespace(
        languages=[FakeLanguage()],
        get_language=lambda lang: FakeLanguage() if lang in ("python", "py") else None,
    )

    list(itertools.islice(respond(interpreter), 10))

    assert code["format"] == "python"
    assert "format" not in reasoning


def test_respond_quota_error_exits_even_in_loop_mode():
    """A quota error breaks respond() instead of re-entering the loop mode retry."""
    import litellm

    interpreter = _message_interpreter()
    interpreter.loop = True
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "prior reply"}
    ]
    calls = {"n": 0}

    def run(msgs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise litellm.exceptions.RateLimitError(
                "You exceeded your current quota", "openai", "gpt-4o"
            )
        return iter([{"role": "assistant", "type": "message", "content": "retry"}])

    interpreter.llm.run = run
    owner = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner
    with mock.patch("interpreter.core.respond.display_markdown_message"):
        list(respond(interpreter))

    assert calls["n"] == 1
    assert owner.response_cancelled is True
    assert owner.response_failed is False


def test_respond_budget_error_marks_owner_failed_without_cancelling_it():
    """Budget failure flags only its own response stream as failed."""
    import litellm

    interpreter = _message_interpreter()
    interpreter.llm.max_budget = 5
    owner = SimpleNamespace(response_cancelled=False, response_failed=False)

    def run(msgs):
        raise litellm.exceptions.BudgetExceededError(current_cost=0, max_budget=5)

    interpreter.llm.run = run
    interpreter._conversation_owner = owner
    list(respond(interpreter))

    assert owner.response_failed is True
    assert owner.response_cancelled is False


def test_respond_stale_stream_does_not_execute_code_after_replacement():
    """A stream that loses ownership while awaiting confirmation runs no code."""
    interpreter = _code_interpreter(code="1+1")
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    ran = []

    def run(lang, code_to_run, **run_kwargs):
        ran.append((lang, code_to_run))
        yield {"type": "console", "format": "output", "content": "42"}

    interpreter.computer.run = run
    generator = respond(interpreter)
    confirmation = next(generator)
    assert confirmation["type"] == "confirmation"
    interpreter._conversation_owner = owner_b
    assert list(generator) == []
    assert ran == []


def test_respond_keyboard_interrupt_marks_only_its_own_stream_cancelled():
    """Ctrl-C during execution cancels only the token of the interrupted stream."""
    interpreter = _code_interpreter(code="1+1")
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a

    def run(lang, code_to_run, **run_kwargs):
        interpreter._conversation_owner = owner_b
        raise KeyboardInterrupt

    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    with pytest.raises(StopIteration):
        next(generator)

    assert owner_a.response_cancelled is True
    assert owner_b.response_cancelled is False


def test_respond_returns_when_ownership_changes_before_first_loop_guard():
    """Ownership lost between token capture and the first loop guard exits cleanly."""
    interpreter = _message_interpreter()
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)

    class SwitchingOwnerInterpreter(SimpleNamespace):
        def __getattribute__(self, name):
            if name == "_conversation_owner":
                values = object.__getattribute__(self, "_owner_values")
                return values.pop(0) if values else None
            return super().__getattribute__(name)

    trigger = SwitchingOwnerInterpreter(**interpreter.__dict__)
    object.__setattr__(trigger, "_owner_values", [owner_a, owner_b])
    assert list(respond(trigger)) == []


def test_respond_returns_when_ownership_lost_after_llm_chunk():
    """A stale stream exits after yielding an LLM chunk if its owner was replaced."""
    interpreter = _message_interpreter()
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    interpreter.llm.run = lambda msgs: iter(
        [{"type": "message", "content": "hello"}]
    )
    generator = respond(interpreter)
    assert next(generator)["content"] == "hello"
    interpreter._conversation_owner = owner_b
    assert list(generator) == []


def test_respond_returns_when_ownership_lost_during_empty_llm_run():
    """A stale stream exits after an LLM run that finished during a reset."""
    interpreter = _message_interpreter()
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a

    def run(_msgs):
        interpreter._conversation_owner = owner_b
        return iter(())

    interpreter.llm.run = run
    assert list(respond(interpreter)) == []


def test_respond_returns_when_ownership_lost_after_computer_line():
    """A stale stream stops after a computer output line when its owner changed."""
    interpreter = _code_interpreter(code="1+1")
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    assert next(generator)["type"] == "console"
    interpreter._conversation_owner = owner_b
    assert list(generator) == []


def test_respond_returns_before_loop_retry_when_ownership_lost():
    """Loop mode checks ownership after the loop breakers are read."""
    interpreter = _message_interpreter()
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    interpreter.loop = True

    class TriggerInterpreter(SimpleNamespace):
        def __getattribute__(self, name):
            if name == "loop_breakers":
                object.__setattr__(self, "_conversation_owner", owner_b)
            return super().__getattribute__(name)

    trigger = TriggerInterpreter(**interpreter.__dict__)

    def run(_msgs):
        trigger.messages.append(
            {"role": "assistant", "type": "message", "content": "done"}
        )
        yield {"type": "message", "content": "done"}

    trigger.llm.run = run
    assert len(list(respond(trigger))) == 1
    assert trigger._conversation_owner is owner_b


def test_respond_stops_if_ownership_lost_after_loop_separator_yield():
    """A stale loop retry exits after the separator yield before calling the LLM again."""
    interpreter = _message_interpreter()
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    interpreter.loop = True
    interpreter.loop_message = "continue"
    interpreter.loop_breakers = ["stop"]
    calls = []

    def run(msgs):
        calls.append(list(msgs))
        if len(calls) == 1:
            interpreter.messages.append(
                {"role": "assistant", "type": "message", "content": "partial"}
            )
        return iter([])

    interpreter.llm.run = run
    generator = respond(interpreter)
    assert next(generator)["content"] == "\n\n"
    interpreter._conversation_owner = owner_b
    assert list(generator) == []
    assert len(calls) == 1


def test_respond_stops_if_ownership_lost_before_terminal_run_launch():
    """Ownership is rechecked at terminal launch after earlier confirmation checks pass."""
    interpreter = _code_interpreter(code="1+1")
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    ran = []

    class SwitchingComputer(SimpleNamespace):
        def __setattr__(self, name, value):
            if name == "emit_images":
                interpreter._conversation_owner = owner_b
            super().__setattr__(name, value)

    original_computer = interpreter.computer
    switched = SwitchingComputer(**original_computer.__dict__)
    interpreter.computer = switched

    def run(lang, code_to_run, **run_kwargs):
        ran.append((lang, code_to_run))
        yield {"type": "console", "format": "output", "content": "42"}

    switched.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    assert list(generator) == []
    assert ran == []


def test_respond_reads_llm_progress_under_conversation_lock():
    """The post-LLM progress check reads messages while holding the conversation lock."""
    interpreter = _message_interpreter()
    lock = ObservingRLock()
    interpreter._conversation_lock = lock
    original_messages = interpreter.messages

    class SpyMessages(list):
        def __init__(self, values):
            super().__init__(values)
            self.arm = False
            self.states = []

        def __len__(self):
            if self.arm:
                self.states.append(lock._depth > 0)
                self.arm = False
            return super().__len__()

    messages = SpyMessages(original_messages)
    interpreter.messages = messages
    interpreter.llm.run = lambda msgs: iter(
        [{"type": "message", "content": "hello"}]
    )
    generator = respond(interpreter)
    assert next(generator)["content"] == "hello"
    messages.arm = True
    assert list(generator) == []
    assert messages.states == [True]


def test_respond_does_not_hold_conversation_lock_across_computer_run_call():
    """Launch releases both coordination locks across computer.run."""
    interpreter = _code_interpreter(code="1+1")
    interpreter._conversation_lock = threading.RLock()
    interpreter.computer.terminal._run_lock = threading.RLock()
    owner = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner
    run_entered = threading.Event()
    allow_run = threading.Event()

    def blocking_run(lang, code_to_run, **run_kwargs):
        run_entered.set()
        assert allow_run.wait(5)
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = blocking_run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    chunks = []
    errors = []
    finished = threading.Event()

    def consume():
        try:
            for chunk in generator:
                chunks.append(chunk)
                if chunk.get("format") == "active_line":
                    break
        except BaseException as exc:
            errors.append(exc)
        finally:
            finished.set()

    worker = threading.Thread(target=consume)
    worker.start()
    try:
        assert run_entered.wait(2)
        acquired = interpreter._conversation_lock.acquire(blocking=False)
        if acquired:
            interpreter._conversation_lock.release()
        assert acquired
        acquired_terminal = interpreter.computer.terminal._run_lock.acquire(
            blocking=False
        )
        if acquired_terminal:
            interpreter.computer.terminal._run_lock.release()
        assert acquired_terminal
    finally:
        allow_run.set()
        worker.join(2)

    assert finished.is_set()
    assert errors == []
    assert any(chunk.get("content") == "42" for chunk in chunks)


def test_reset_revokes_respond_while_terminal_runtime_construction_blocks():
    """Reset can run and discard a slow runtime before a response claims it."""
    from interpreter.core.computer.terminal.terminal import Terminal

    interpreter = _code_interpreter(language="slow", code="1+1")
    terminal = Terminal(computer=interpreter.computer)
    constructor_started = threading.Event()
    allow_constructor = threading.Event()
    terminate = mock.Mock()
    stop = mock.Mock()

    class SlowLanguage:
        name = "Slow"

        def __init__(self, computer):
            constructor_started.set()
            assert allow_constructor.wait(5)
            self.stop = stop
            self.terminate = terminate

        def run(self, code):
            yield {"type": "console", "format": "output", "content": "late"}

    terminal.languages = [SlowLanguage]
    interpreter.computer.terminal = terminal
    interpreter.computer.run = lambda language, code, **kwargs: terminal.run(
        language, code, **kwargs
    )
    interpreter.computer.run._oi_supports_submission_callback = True
    interpreter._conversation_lock = threading.RLock()
    lifecycle = object()
    owner = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner
    interpreter._conversation_lifecycle = lifecycle
    generator = respond(interpreter)
    chunks = []
    errors = []
    worker_done = threading.Event()

    def consume():
        try:
            chunks.extend(generator)
        except BaseException as exc:
            errors.append(exc)
        finally:
            worker_done.set()

    worker = threading.Thread(target=consume)
    worker.start()
    assert constructor_started.wait(2)
    reset_done = threading.Event()
    reset_errors = []

    def reset():
        try:
            with interpreter._conversation_lock:
                assert terminal._run_lock.acquire(blocking=False)
                terminal._run_lock.release()
                terminal.terminate()
                interpreter._conversation_owner = None
                interpreter._conversation_lifecycle = object()
        except BaseException as exc:
            reset_errors.append(exc)
        finally:
            reset_done.set()

    reset_thread = threading.Thread(target=reset)
    reset_thread.start()
    try:
        assert reset_done.wait(2), "reset blocked behind runtime construction"
        assert reset_errors == []
        assert not worker_done.is_set()
    finally:
        allow_constructor.set()
        worker.join(5)
        reset_thread.join(2)

    assert worker_done.is_set()
    assert errors == []
    assert not any(chunk.get("content") == "late" for chunk in chunks)
    terminate.assert_called_once_with()
    stop.assert_not_called()
    assert terminal._active_languages == {}
    assert terminal._pending_run_tokens == {}


def test_respond_stops_after_computer_iterator_ends_when_ownership_lost():
    """A stale stream does not sync after an empty computer iterator ends."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter.computer.to_dict = lambda: {}
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    calls = []

    def run(lang, code_to_run, **run_kwargs):
        kind = "sync" if "computer.load_dict" in code_to_run else "user"
        calls.append((kind, bool(run_kwargs.get("stream"))))
        if kind == "user":
            interpreter._conversation_owner = owner_b
        return iter(())

    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    assert list(generator) == []
    assert calls == [("sync", True), ("user", True)]


def test_respond_reports_superseded_unsubmitted_code_as_not_run():
    """A run that never reaches submission reports that its code was not run."""
    interpreter = _code_interpreter(code="1+1")
    seen_callbacks = []

    def run(lang, code_to_run, stream=False, _on_submit=None):
        seen_callbacks.append(_on_submit)
        return iter(())

    interpreter.computer.run = run
    chunks = _chunks_through_active_line(interpreter)
    not_run = [
        chunk
        for chunk in chunks
        if chunk.get("format") == "output"
        and "not run" in chunk.get("content", "").lower()
    ]
    assert len(seen_callbacks) == 1 and callable(seen_callbacks[0])
    assert len(not_run) == 1
    active_line_index = next(
        index
        for index, chunk in enumerate(chunks)
        if chunk.get("format") == "active_line"
    )
    assert chunks.index(not_run[0]) < active_line_index


def test_respond_does_not_treat_var_keyword_run_as_submit_capable():
    """A **kwargs run is not assumed to consume _on_submit and is not warned."""
    interpreter = _code_interpreter(code="1+1")
    received = []

    def run(lang, code_to_run, stream=False, **kwargs):
        received.append((lang, code_to_run, stream, kwargs))
        return iter(())

    interpreter.computer.run = run
    chunks = _chunks_through_active_line(interpreter)

    assert received == [("python", "1+1", True, {})]
    assert not any(
        chunk.get("format") == "output"
        and "not run" in chunk.get("content", "").lower()
        for chunk in chunks
    )


def test_respond_uses_explicit_marker_for_forwarding_submit_wrapper():
    """A wrapper marked as forwarding receives _on_submit despite **kwargs signature."""
    interpreter = _code_interpreter(code="1+1")
    callbacks = []

    def run(lang, code_to_run, stream=False, **kwargs):
        callbacks.append(kwargs.get("_on_submit"))
        return iter(())

    run._oi_supports_submission_callback = True
    interpreter.computer.run = run
    chunks = _chunks_through_active_line(interpreter)

    assert len(callbacks) == 1 and callable(callbacks[0])
    assert any(
        chunk.get("format") == "output"
        and "not run" in chunk.get("content", "").lower()
        for chunk in chunks
    )


def test_respond_keeps_custom_run_without_submit_parameter_compatible():
    """A custom computer run without _on_submit is called without that kwarg."""
    interpreter = _code_interpreter(code="1+1")
    calls = []

    def run(lang, code_to_run, stream=False):
        calls.append((lang, code_to_run, stream))
        return iter(
            [{"type": "console", "format": "output", "content": "done"}]
        )

    interpreter.computer.run = run
    chunks = _chunks_through_active_line(interpreter)
    assert calls and calls[0][0] == "python"
    assert any(chunk.get("content") == "done" for chunk in chunks)


def test_respond_preserves_silent_legacy_run_without_submit_parameter():
    """A legacy run without _on_submit executes silently without a not-run warning."""
    interpreter = _code_interpreter(code="1+1")
    calls = []

    def run(lang, code_to_run, stream=False):
        calls.append((lang, code_to_run, stream))
        return iter(())

    interpreter.computer.run = run
    chunks = _chunks_through_active_line(interpreter)

    assert calls == [("python", "1+1", True)]
    assert not any(
        chunk.get("format") == "output"
        and "not run" in chunk.get("content", "").lower()
        for chunk in chunks
    )
    assert any(chunk.get("format") == "active_line" for chunk in chunks)


def test_respond_preserves_silent_run_when_signature_inspection_fails():
    """Uninspectable runs are not labelled not-run when silent execution succeeds."""
    interpreter = _code_interpreter(code="1+1")
    calls = []

    def run(lang, code_to_run, stream=False):
        calls.append((lang, code_to_run, stream))
        return iter(())

    interpreter.computer.run = run
    with mock.patch(
        "interpreter.core.respond.inspect.signature",
        side_effect=ValueError("no signature"),
    ):
        chunks = _chunks_through_active_line(interpreter)

    assert calls == [("python", "1+1", True)]
    assert not any(
        chunk.get("format") == "output"
        and "not run" in chunk.get("content", "").lower()
        for chunk in chunks
    )
    assert any(chunk.get("format") == "active_line" for chunk in chunks)


def test_respond_keeps_silent_submitted_run_empty():
    """A submitted run that produces no output is not relabelled as not run."""
    interpreter = _code_interpreter(code="1+1")

    def run(lang, code_to_run, stream=False, _on_submit=None):
        assert stream is True and _on_submit is not None
        _on_submit()
        return iter(())

    interpreter.computer.run = run
    chunks = _chunks_through_active_line(interpreter)
    assert not any(
        chunk.get("format") == "output"
        and "not run" in chunk.get("content", "").lower()
        for chunk in chunks
    )
    assert any(chunk.get("format") == "active_line" for chunk in chunks)


def test_respond_does_not_duplicate_unsubmitted_diagnostic():
    """A diagnostic yielded without submission suppresses the not-run message."""
    interpreter = _code_interpreter(code="1+1")

    def run(lang, code_to_run, stream=False, _on_submit=None):
        assert stream is True and _on_submit is not None
        yield {
            "type": "console",
            "format": "output",
            "content": "Could not submit code: runtime detached.",
        }

    interpreter.computer.run = run
    chunks = _chunks_through_active_line(interpreter)
    outputs = [c for c in chunks if c.get("format") == "output"]
    assert [c["content"] for c in outputs] == [
        "Could not submit code: runtime detached."
    ]


def test_pre_execution_sync_rechecks_ownership_after_computer_dict_export():
    """A reset during the pre-execution sync snapshot aborts before starting a sync run."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    owner_a = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    owner_b = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    interpreter._conversation_owner = owner_a
    calls = []

    def to_dict():
        interpreter._conversation_owner = owner_b
        return {}

    def run(lang, code_to_run, **run_kwargs):
        calls.append((lang, code_to_run, run_kwargs))
        return iter(())

    interpreter.computer.to_dict = to_dict
    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    assert list(generator) == []
    assert calls == []


def test_pre_execution_sync_does_not_hold_conversation_lock_during_computer_run():
    """The sync snapshot and its computer.run request execute outside the conversation lock."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter._conversation_lock = threading.RLock()
    owner = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    interpreter._conversation_owner = owner
    lock_states = []

    def check_lock():
        result = {}

        def probe_from_another_thread():
            acquired = interpreter._conversation_lock.acquire(blocking=False)
            result["available"] = acquired
            if acquired:
                interpreter._conversation_lock.release()

        thread = threading.Thread(target=probe_from_another_thread)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
        return result["available"]

    def to_dict():
        lock_states.append(("to_dict", check_lock()))
        return {}

    def run(lang, code_to_run, **run_kwargs):
        if "computer.load_dict" in code_to_run:
            lock_states.append(("sync_run", check_lock()))
            return iter(
                [{"type": "console", "format": "output", "content": "{}"}]
            )
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.to_dict = to_dict
    interpreter.computer.run = run
    generator = respond(interpreter)
    for chunk in generator:
        if chunk.get("format") == "active_line":
            break

    assert lock_states[:2] == [("to_dict", True), ("sync_run", True)]
    assert all(state for _, state in lock_states)


def test_post_execution_sync_rechecks_ownership_before_loading_snapshot():
    """If ownership changes during the post-run sync request, its result is not loaded."""
    import json

    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    owner_a = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    owner_b = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    interpreter._conversation_owner = owner_a
    interpreter.computer.to_dict = lambda: {}
    loaded = []
    interpreter.computer.load_dict = lambda data: loaded.append(data)

    def run(lang, code_to_run, **run_kwargs):
        if "computer.load_dict" in code_to_run:
            return iter(
                [{"type": "console", "format": "output", "content": "{}"}]
            )
        if "computer_dict = computer.to_dict()" in code_to_run:
            interpreter._conversation_owner = owner_b
            return iter(
                [
                    {
                        "type": "console",
                        "format": "output",
                        "content": json.dumps({"loaded": True}),
                    }
                ]
            )
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    chunks = list(generator)

    assert loaded == []
    assert not any(chunk.get("format") == "active_line" for chunk in chunks)


def test_llm_response_stops_when_ownership_is_lost_during_run():
    """A response stream stops before completing its LLM loop after ownership changes."""
    interpreter = _code_interpreter()
    owner_a = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    owner_b = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    interpreter._conversation_owner = owner_a
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "hello"}
    ]

    def run(messages):
        interpreter._conversation_owner = owner_b
        yield {"type": "message", "role": "assistant", "content": "hi"}

    interpreter.llm.run = run
    chunks = list(respond(interpreter))

    assert any(chunk.get("content") == "hi" for chunk in chunks)


def test_pre_execution_sync_stops_when_ownership_lost_before_snapshot():
    """Ownership is checked before the pre-execution sync snapshot is exported."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    owner_a = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    owner_b = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    interpreter._conversation_owner = owner_a
    calls = []

    class TriggerComputer(SimpleNamespace):
        def __setattr__(self, name, value):
            if name == "emit_images" and getattr(self, "_armed", False):
                interpreter._conversation_owner = owner_b
            super().__setattr__(name, value)

    computer = TriggerComputer()
    computer.__dict__.update(interpreter.computer.__dict__)
    computer.to_dict = lambda: calls.append("to_dict") or {}
    interpreter.computer = computer
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    computer._armed = True
    assert list(generator) == []
    assert calls == []


def test_pre_execution_sync_stops_when_ownership_lost_after_request():
    """Ownership is rechecked after sending a pre-execution sync request."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    owner_a = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    owner_b = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    interpreter._conversation_owner = owner_a
    calls = []
    interpreter.computer.to_dict = lambda: {}

    def run(lang, code_to_run, **run_kwargs):
        calls.append(code_to_run)
        if "computer.load_dict" in code_to_run:
            interpreter._conversation_owner = owner_b
            return iter(
                [{"type": "console", "format": "output", "content": "42"}]
            )
        return iter(())

    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    assert list(generator) == []
    assert len(calls) == 1
    assert "computer.load_dict" in calls[0]


def test_post_execution_sync_stops_when_ownership_lost_before_request():
    """Ownership is checked before requesting the post-execution sync snapshot."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    owner_a = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    owner_b = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    interpreter._conversation_owner = owner_a
    reads = {"count": 0}

    class TriggerInterpreter(SimpleNamespace):
        def __getattribute__(self, name):
            if name == "sync_computer":
                reads["count"] += 1
                if reads["count"] == 2:
                    interpreter._conversation_owner = owner_b
            return super().__getattribute__(name)

    original = interpreter
    interpreter = TriggerInterpreter()
    interpreter.__dict__.update(original.__dict__)
    calls = []

    def run(lang, code, **kw):
        if "computer.load_dict" in code or "computer_dict = computer.to_dict()" in code:
            calls.append(code)
            return iter(
                [{"type": "console", "format": "output", "content": "{}"}]
            )
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    list(generator)

    assert len(calls) == 1
    assert "computer.load_dict" in calls[0]


def test_pre_execution_sync_consumption_does_not_block_reset():
    """Reset can revoke a response while its synchronous sync stream is pending."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    terminal_lock = ObservingRLock()
    interpreter.computer.terminal._run_lock = terminal_lock
    interpreter.computer.terminate = lambda: None
    interpreter._conversation_lock = threading.RLock()
    owner = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    interpreter._conversation_owner = owner
    interpreter._conversation_reset_locked = lambda previous_lifecycle: None
    interpreter.reset = lambda: OpenInterpreter.reset(interpreter)
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    errors = []

    def sync_stream():
        try:
            assert terminal_lock.acquire(blocking=False)
            terminal_lock.release()
            entered.set()
            assert release.wait(2)
            yield {"type": "console", "format": "output", "content": "{}"}
        finally:
            closed.set()

    def run(lang, code_to_run, **run_kwargs):
        if "computer.load_dict" in code_to_run:
            assert terminal_lock._owner is None
            return sync_stream()
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"

    def consume():
        try:
            list(generator)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=consume)
    worker.start()
    assert entered.wait(2)
    assert worker.is_alive()
    assert not closed.is_set()
    reset_done = threading.Event()
    reset_errors = []

    def reset():
        try:
            interpreter.reset()
        except BaseException as exc:
            reset_errors.append(exc)
        finally:
            reset_done.set()

    reset_thread = threading.Thread(target=reset)
    reset_thread.start()
    assert reset_done.wait(2)
    assert interpreter._conversation_owner is None
    assert not closed.is_set()
    release.set()
    worker.join(2)
    reset_thread.join(2)

    assert errors == []
    assert reset_errors == []
    assert closed.wait(2)
    assert closed.is_set()
    assert interpreter._conversation_owner is None


def test_post_execution_sync_applies_snapshot_atomically_against_reset():
    """The final ownership check and load_dict hold the reset coordination locks."""
    import json

    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    terminal_lock = ObservingRLock()
    conversation_lock = ObservingRLock()
    interpreter.computer.terminal._run_lock = terminal_lock
    interpreter._conversation_lock = conversation_lock
    interpreter.computer.terminate = lambda: None
    owner = SimpleNamespace(
        response_cancelled=False, response_failed=False, response_incomplete=False
    )
    interpreter._conversation_owner = owner
    interpreter._conversation_reset_locked = lambda previous_lifecycle: None
    interpreter.reset = lambda: OpenInterpreter.reset(interpreter)
    loaded = threading.Event()
    allow_load = threading.Event()
    errors = []

    def load_dict(data):
        assert conversation_lock._owner == threading.get_ident()
        assert terminal_lock._owner == threading.get_ident()
        loaded.set()
        assert allow_load.wait(2)

    interpreter.computer.load_dict = load_dict

    def run(lang, code_to_run, **run_kwargs):
        if "computer.load_dict" in code_to_run:
            return iter(
                [{"type": "console", "format": "output", "content": "{}"}]
            )
        if "computer_dict = computer.to_dict()" in code_to_run:
            return iter(
                [
                    {
                        "type": "console",
                        "format": "output",
                        "content": json.dumps({"loaded": True}),
                    }
                ]
            )
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"

    def consume():
        try:
            list(generator)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=consume)
    worker.start()
    assert loaded.wait(2)
    reset_done = threading.Event()
    reset_errors = []

    def reset():
        try:
            interpreter.reset()
        except BaseException as exc:
            reset_errors.append(exc)
        finally:
            reset_done.set()

    reset_thread = threading.Thread(target=reset)
    reset_thread.start()
    assert terminal_lock.attempted.wait(2)
    assert interpreter._conversation_owner is owner
    allow_load.set()
    worker.join(2)
    reset_thread.join(2)

    assert errors == []
    assert reset_errors == []
    assert reset_done.is_set()
    assert interpreter._conversation_owner is None


def test_respond_stale_model_access_error_skips_prompt_and_model_change():
    """A superseded response must not handle a model-access error in the replacement."""
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a

    def run(_msgs):
        interpreter._conversation_owner = owner_b
        raise Exception("You do not have access to this model")

    interpreter.llm.run = run
    with mock.patch("builtins.input") as prompt:
        assert list(respond(interpreter)) == []

    prompt.assert_not_called()
    assert interpreter.llm.model == "gpt-4o"


def test_respond_model_access_prompt_rechecks_owner_before_applying_answer():
    """Consent given after a reset must not change the replacement conversation's model."""
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a

    def run(_msgs):
        raise Exception("You do not have access to this model")

    def answer():
        interpreter._conversation_owner = owner_b
        return "y"

    interpreter.llm.run = run
    with mock.patch("builtins.input", side_effect=answer):
        assert list(respond(interpreter)) == []

    assert interpreter.llm.model == "gpt-4o"
    assert not any(
        "Model set to `i`" in str(call.args[0])
        for call in interpreter.display_message.call_args_list
    )


def test_stale_budget_error_does_not_display_budget_notice():
    """A budget failure from a superseded response is discarded without notifying."""
    import litellm

    interpreter = _message_interpreter()
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a

    def run(_messages):
        interpreter._conversation_owner = owner_b
        raise litellm.exceptions.BudgetExceededError(current_cost=0, max_budget=5)
        yield

    interpreter.llm.run = run
    assert list(respond(interpreter)) == []

    interpreter.display_message.assert_not_called()
    assert owner_a.response_failed is True


def test_provider_failure_rolls_back_last_message_in_place():
    """Failed turns restore the earlier assistant message without replacing its dict."""
    interpreter = _message_interpreter()
    original = {"role": "assistant", "type": "message", "content": "previous reply"}
    interpreter.messages = [original]

    def run(messages):
        messages[-1]["content"] = "mutated before failure"
        raise RuntimeError("provider failed before output")
        yield

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed before output"):
        list(respond(interpreter))

    assert interpreter.messages == [original]
    assert interpreter.messages[-1] is original
    assert original["content"] == "previous reply"


def test_provider_failure_does_not_roll_back_replaced_transcript():
    """A failure from an old transcript must not rewrite the replacement transcript."""
    interpreter = _message_interpreter()
    interpreter._conversation_lock = threading.RLock()
    replacement = [{"role": "user", "type": "message", "content": "new turn"}]

    def run(_messages):
        interpreter.messages = replacement
        raise RuntimeError("provider failed after reset")
        yield

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed after reset"):
        list(respond(interpreter))

    assert interpreter.messages is replacement
    assert replacement == [
        {"role": "user", "type": "message", "content": "new turn"}
    ]


def test_provider_failure_does_not_restore_replaced_message_at_saved_index():
    """Rollback must not overwrite a replacement message at the saved index."""
    interpreter = _message_interpreter()
    replacement = {"role": "user", "type": "message", "content": "new speaker"}

    def run(_messages):
        interpreter.messages[0] = replacement
        raise RuntimeError("provider failed after replacement")
        yield

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed after replacement"):
        list(respond(interpreter))

    assert interpreter.messages == [replacement]
    assert interpreter.messages[0] is replacement


def test_provider_failure_rolls_back_message_with_uncopyable_metadata():
    """Shallow rollback keeps opaque metadata without demanding it be copyable."""
    interpreter = _message_interpreter()
    metadata = threading.Lock()
    original = {
        "role": "assistant",
        "type": "message",
        "content": "previous reply",
        "metadata": metadata,
    }
    interpreter.messages = [original]

    def run(messages):
        messages[-1]["content"] = "mutated before failure"
        raise RuntimeError("provider failed with metadata")
        yield

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed with metadata"):
        list(respond(interpreter))

    assert interpreter.messages == [original]
    assert interpreter.messages[-1] is original
    assert original["content"] == "previous reply"
    assert original["metadata"] is metadata


def test_provider_failure_does_not_restore_empty_transport_command_snapshot():
    """Rollback must not replace a command completed during a failed request."""
    interpreter = _message_interpreter()
    command = {"role": "user", "type": "command", "content": ""}
    interpreter.messages = [command]

    def run(messages):
        messages[-1]["content"] = "stop"
        raise RuntimeError("provider failed after command input")
        yield

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed after command input"):
        list(respond(interpreter))

    assert interpreter.messages == [command]
    assert interpreter.messages[0] is command
    assert command["content"] == "stop"


def test_provider_failure_keeps_user_submission_appended_during_request():
    """Rollback drops partial output but retains user input received mid-request."""
    interpreter = _message_interpreter()
    previous = {"role": "assistant", "type": "message", "content": "previous reply"}
    interpreter.messages = [previous]
    queued = {"role": "user", "type": "message", "content": "queued submission"}

    def run(messages):
        messages[-1]["content"] = "partial reply"
        interpreter.messages.append(queued)
        raise RuntimeError("provider failed after user input")
        yield

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed after user input"):
        list(respond(interpreter))

    assert interpreter.messages[0] is previous
    assert interpreter.messages[0]["content"] == "previous reply"
    assert interpreter.messages[1] is queued
    assert queued["content"] == "queued submission"


def test_current_stream_normalizes_backtick_fenced_code():
    """A current pending code block strips its leading backtick fence before running."""
    interpreter = _code_interpreter(language="python", code="`\nx = 1")

    list(itertools.islice(respond(interpreter), 10))

    assert interpreter.messages[0]["content"] == "x = 1"
    assert interpreter.messages[0]["format"] == "python"


@pytest.mark.parametrize("change", ["owner", "transcript", "message"])
def test_stale_stream_skips_pending_code_normalization(change):
    """A reset between pending-code selection and normalization stops mutation."""
    interpreter = _code_interpreter(language="python", code="`\nx = 1")
    code = interpreter.messages[0]
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a

    class ResetOnNormalizationLock:
        def __init__(self):
            self.entries = 0
            self.lock = threading.RLock()

        def __enter__(self):
            self.entries += 1
            if self.entries == 3:
                if change == "owner":
                    interpreter._conversation_owner = owner_b
                elif change == "transcript":
                    interpreter.messages = [code]
                else:
                    interpreter.messages[-1] = {
                        **code,
                        "content": "replacement",
                    }
            self.lock.acquire()
            return self

        def __exit__(self, *exc_info):
            self.lock.release()

    interpreter._conversation_lock = ResetOnNormalizationLock()
    result = list(respond(interpreter))

    assert result == []
    assert code["format"] == "python"
    assert code["content"] == "`\nx = 1"
    assert interpreter._conversation_owner is (owner_b if change == "owner" else owner_a)


def test_provider_failure_rollback_preserves_transport_commands_in_place():
    """Rollback drops partial provider output but keeps an in-flight command queued."""
    interpreter = _message_interpreter()
    previous = {
        "role": "assistant",
        "type": "message",
        "content": "previous reply",
    }
    interpreter.messages = [previous]
    command = {"role": "user", "type": "command", "content": "stop"}

    def run(messages):
        messages[-1]["content"] = "partial reply"
        interpreter.messages.append(command)
        raise RuntimeError("provider failed")

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed"):
        list(respond(interpreter))

    assert interpreter.messages[0] is previous
    assert interpreter.messages[0]["content"] == "previous reply"
    assert len(interpreter.messages) == 2
    assert interpreter.messages[1] is command


@pytest.mark.parametrize("changed", ["transcript", "pending_code"])
def test_ownerless_launch_stops_if_transcript_changes_after_confirmation(changed):
    """An ownerless response does not execute after its transcript or pending code is replaced."""
    interpreter = _code_interpreter(code="1+1")
    ran = []

    class SwitchingComputer(SimpleNamespace):
        def __setattr__(self, name, value):
            if name == "emit_images" and getattr(self, "_armed", False):
                if changed == "transcript":
                    interpreter.messages = [dict(interpreter.messages[-1])]
                else:
                    interpreter.messages[-1] = dict(interpreter.messages[-1])
            super().__setattr__(name, value)

    original_computer = interpreter.computer
    switched = SwitchingComputer(**original_computer.__dict__)
    switched._armed = False
    interpreter.computer = switched

    def run(lang, code_to_run, **run_kwargs):
        ran.append((lang, code_to_run))
        yield {"type": "console", "format": "output", "content": "42"}

    switched.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    switched._armed = True
    assert list(generator) == []
    assert ran == []


def test_ownerless_post_execution_sync_does_not_load_snapshot_after_transcript_replaced():
    """An ownerless response skips applying the post-run sync after the transcript is replaced."""
    import json

    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter._conversation_lock = threading.RLock()
    loaded = []

    def run(lang, code_to_run, **run_kwargs):
        if "computer.load_dict" in code_to_run:
            return iter(
                [{"type": "console", "format": "output", "content": "{}"}]
            )
        if "computer_dict = computer.to_dict()" in code_to_run:
            interpreter.messages = [
                {"role": "assistant", "type": "message", "content": "replacement"}
            ]
            return iter(
                [
                    {
                        "type": "console",
                        "format": "output",
                        "content": json.dumps({"loaded": True}),
                    }
                ]
            )
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    interpreter.computer.load_dict = loaded.append
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    chunks = list(generator)

    assert loaded == []
    assert any(chunk.get("content") == "42" for chunk in chunks)


def test_hosted_model_recovery_failure_marks_turn_and_does_not_reprompt():
    """A failed hosted retry records terminal failure without offering the same prompt again."""
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"
    interpreter.loop = True
    interpreter.loop_breakers = ["done"]
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "working"}
    ]
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("You do not have access to this model")
        raise RuntimeError("hosted retry failed")

    interpreter.llm.run = run
    with mock.patch("builtins.input", return_value="y") as prompt:
        with pytest.raises(RuntimeError, match="hosted retry failed"):
            list(respond(interpreter))

    assert calls["n"] == 2
    prompt.assert_called_once()
    assert interpreter.llm.model == "i"
    assert interpreter._response_failed is True
    assert interpreter._response_incomplete is True


def test_respond_rejects_explicit_stale_lifecycle_before_prompt():
    """A lifecycle captured on submission cannot reach a replacement transcript."""
    interpreter = _message_interpreter()
    submitted_lifecycle = object()
    interpreter._conversation_lifecycle = object()
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        return iter(())

    interpreter.llm.run = run
    assert (
        list(respond(interpreter, conversation_lifecycle=submitted_lifecycle)) == []
    )
    assert calls["n"] == 0


def test_ownerless_respond_rejects_chunk_after_conversation_reset():
    """A reset lifecycle token prevents an old ownerless chunk from reaching the new turn."""
    interpreter = _message_interpreter()
    interpreter._conversation_lifecycle = object()
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        yield {"role": "assistant", "type": "message", "content": "first"}
        interpreter._conversation_lifecycle = object()
        interpreter.messages = [
            {"role": "user", "type": "message", "content": "replacement"}
        ]
        yield {"role": "assistant", "type": "message", "content": "stale"}

    interpreter.llm.run = run
    generator = respond(interpreter)
    first = next(generator)
    assert first["content"] == "first"
    assert list(generator) == []
    assert calls["n"] == 1


def test_ownerless_respond_and_store_does_not_append_after_reset():
    """A suspended start marker cannot resume storage into a replacement transcript."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "before"}
    ]

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "stale reply"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        stream = interpreter._respond_and_store(stream_owner=None)
        start = next(stream)
        assert start.get("start") is True
        interpreter._conversation_lifecycle = object()
        replacement = [{"role": "user", "type": "message", "content": "new"}]
        interpreter.messages = replacement

        assert list(stream) == []

    assert interpreter.messages == replacement


def test_hosted_recovery_retry_without_reply_stays_incomplete():
    """A retry that yields no reply must not be treated as a completed recovery."""
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"
    interpreter.loop = True
    interpreter.loop_breakers = ["done"]
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "working"}
    ]
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("You do not have access to this model")
        return iter(())

    interpreter.llm.run = run
    with mock.patch("builtins.input", return_value="y") as prompt:
        list(respond(interpreter))

    assert calls["n"] == 2
    prompt.assert_called_once()
    assert interpreter.llm.model == "i"
    assert interpreter._response_failed is True
    assert interpreter._response_incomplete is True


def test_verbose_backtick_fence_prefix_is_stripped_before_confirmation(capsys):
    """A leading fenced newline on code content is removed even in verbose mode."""
    interpreter = _code_interpreter(code="`\nprint(1)")
    interpreter.verbose = True
    generator = respond(interpreter)
    chunk = next(generator)
    generator.close()

    assert chunk["type"] == "confirmation"
    assert interpreter.messages[0]["content"] == "print(1)"
    assert "Removing `\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    "code",
    [
        "functions.execute({not valid json)",
        '{"language": "python", broken}',
        "{language: python, broken}",
    ],
)
def test_malformed_wrapped_code_still_reaches_confirmation(code):
    """Malformed wrapper payloads leave the original code in place for execution."""
    interpreter = _code_interpreter(code=code)
    generator = respond(interpreter)
    chunk = next(generator)
    generator.close()

    assert chunk["type"] == "confirmation"
    assert interpreter.messages[0]["content"] == code


def test_empty_code_block_yields_notice_and_stops():
    """A whitespace-only code block yields one empty-code notice and breaks the loop."""
    interpreter = _code_interpreter(code="   ")
    chunks = list(respond(interpreter))

    assert len(chunks) == 1
    assert chunks[0]["role"] == "computer"
    assert "Code block was empty" in chunks[0]["content"]


def test_respond_stops_before_confirmation_if_owner_changes_during_normalization():
    """Ownership lost while normalizing a code block prevents confirmation and execution."""
    interpreter = _code_interpreter(code="1+1")
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    ran = []

    class SwitchingLanguage(FakeLanguage):
        @property
        def name(self):
            interpreter._conversation_owner = owner_b
            return "python"

    interpreter.computer.terminal = SimpleNamespace(
        languages=[SwitchingLanguage()],
        get_language=lambda lang: SwitchingLanguage() if lang == "python" else None,
    )
    interpreter.computer.run = lambda *args, **kwargs: ran.append(args) or iter(())

    assert list(respond(interpreter)) == []
    assert ran == []


def test_respond_stops_between_computer_chunks_after_owner_change():
    """A stale stream does not forward a second computer chunk after losing ownership."""
    interpreter = _code_interpreter(code="1+1")
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a

    def run(_language, _code, **_kwargs):
        yield {"type": "console", "format": "output", "content": "first"}
        interpreter._conversation_owner = owner_b
        yield {"type": "console", "format": "output", "content": "stale"}

    interpreter.computer.run = run
    chunks = list(respond(interpreter))

    assert [chunk.get("content") for chunk in chunks if chunk.get("role") == "computer"] == [
        {"type": "code", "format": "python", "content": "1+1"},
        "first",
    ]


def test_respond_drops_traceback_chunk_when_execution_fails_after_owner_change():
    """An execution failure after ownership changed returns without yielding a traceback."""
    interpreter = _code_interpreter(code="1+1")
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a

    def run(_language, _code, **_kwargs):
        interpreter._conversation_owner = owner_b
        raise RuntimeError("boom")
        yield  # pragma: no cover - keeps this a generator

    interpreter.computer.run = run
    chunks = list(respond(interpreter))

    assert len(chunks) == 1
    assert chunks[0]["type"] == "confirmation"


def test_respond_survives_owner_without_incomplete_flag_attribute():
    """An owner object that cannot record response_incomplete does not mask a budget stop."""
    import litellm

    class SlottedOwner:
        __slots__ = ("response_cancelled", "response_failed")

        def __init__(self):
            self.response_cancelled = False
            self.response_failed = False

    interpreter = _message_interpreter()
    owner = SlottedOwner()
    interpreter._conversation_owner = owner
    interpreter.llm.max_budget = 5
    interpreter.llm.run = lambda _messages: (_ for _ in ()).throw(
        litellm.exceptions.BudgetExceededError(current_cost=0, max_budget=5)
    )

    list(respond(interpreter))

    assert owner.response_failed is True


def test_respond_rejects_chunk_when_lifecycle_changes_after_yield():
    """An ownerless stream exits at its post-yield ownership check after a reset."""
    interpreter = _message_interpreter()
    interpreter._conversation_lifecycle = object()
    interpreter.llm.run = lambda _messages: iter(
        [{"type": "message", "content": "first"}]
    )
    generator = respond(interpreter)
    assert next(generator)["content"] == "first"

    interpreter._conversation_lifecycle = object()

    assert list(generator) == []


def test_provider_failure_removes_partial_reply_after_command_pop_shifts_transcript():
    """Rollback identifies failed output by identity even if command consumption shifts it."""
    interpreter = _message_interpreter()
    user = {"role": "user", "type": "message", "content": "hello"}
    command = {"role": "user", "type": "command", "content": "go"}
    interpreter.messages = [user, command]

    def run(_messages):
        interpreter.messages.pop()
        interpreter.messages.append(
            {"role": "assistant", "type": "message", "content": "partial"}
        )
        raise RuntimeError("provider failed after command consumption")
        yield

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed after command consumption"):
        list(respond(interpreter))

    assert interpreter.messages == [user]
    assert interpreter.messages[0] is user

@pytest.mark.parametrize("stop_at", ["output", "active_line"])
def test_closing_respond_at_execution_output_propagates_generator_exit(stop_at):
    """Closing on script output or final active_line propagates GeneratorExit cleanly."""
    interpreter = _code_interpreter()
    generator = respond(interpreter)
    reached = False
    for chunk in generator:
        if stop_at == "output" and chunk.get("content") == "42":
            reached = True
            break
        if stop_at == "active_line" and chunk.get("format") == "active_line":
            reached = True
            break
    assert reached, f"respond() never yielded the requested {stop_at} chunk"
    generator.close()

def test_provider_failure_preserves_overlapping_response_reply():
    """Rollback removes only the failed attempt's stored output."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    user = {"role": "user", "type": "message", "content": "shared prompt"}
    overlapping_reply = {
        "role": "assistant",
        "type": "message",
        "content": "another response's reply",
    }
    interpreter.messages = [user]

    def run(_messages):
        yield {"type": "message", "content": "failed partial"}
        interpreter.messages.append(overlapping_reply)
        raise RuntimeError("provider failed after overlap")
        yield

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed after overlap"):
        list(interpreter._respond_and_store())

    assert interpreter.messages == [user, overlapping_reply]
    assert interpreter.messages[0] is user
    assert interpreter.messages[1] is overlapping_reply


def test_pending_code_message_ignores_trailing_reasoning_and_non_code_messages():
    """Only a code block, possibly followed by reasoning-only text, is pending."""
    assert _pending_code_message([]) is None
    code = {"role": "assistant", "type": "code", "content": "1+1"}
    reasoning = {
        "role": "assistant",
        "type": "message",
        "content": "",
        "reasoning_content": "thinking",
    }
    assert _pending_code_message([code, reasoning]) is code
    assert _pending_code_message([{"role": "user", "type": "message", "content": "hi"}]) is None
    command = {"role": "user", "type": "command", "content": ""}
    assert _pending_code_message([code, command]) is code


def test_respond_runs_approved_code_when_transport_command_is_queued():
    """A queued transport command must not cancel an approved code block."""
    interpreter = _code_interpreter(code="1+1")
    ran = []

    def run(lang, code_to_run, **run_kwargs):
        ran.append((lang, code_to_run))
        yield {"type": "console", "format": "output", "content": "42"}

    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    interpreter.messages.append(
        {"role": "user", "type": "command", "content": "go"}
    )

    chunks = list(itertools.islice(generator, 2))

    assert ran == [("python", "1+1")]
    assert any(chunk.get("content") == "42" for chunk in chunks)


def test_respond_skips_lifecycle_for_fixed_signature_computer_run():
    """A custom computer.run() without lifecycle kwargs still executes approved code."""
    interpreter = _code_interpreter(code="1+1")
    interpreter._conversation_lifecycle = object()
    calls = []

    def legacy(language, code, stream=False, display=False):
        calls.append((language, code, stream, display))
        yield {"type": "console", "format": "output", "content": "legacy ok"}

    interpreter.computer.run = legacy
    chunks = list(itertools.islice(respond(interpreter), 3))

    assert calls == [("python", "1+1", True, False)]
    assert any(chunk.get("content") == "legacy ok" for chunk in chunks)


def test_respond_passes_lifecycle_to_computer_run_accepting_kwargs():
    """A custom computer.run() accepting **kwargs still receives the lifecycle token."""
    interpreter = _code_interpreter(code="1+1")
    lifecycle = object()
    interpreter._conversation_lifecycle = lifecycle
    seen = []

    def modern(language, code, **kwargs):
        seen.append((language, code, kwargs))
        yield {"type": "console", "format": "output", "content": "modern ok"}

    interpreter.computer.run = modern
    chunks = list(itertools.islice(respond(interpreter), 3))

    assert seen and seen[0][0] == "python"
    assert seen[0][2]["conversation_lifecycle"] is lifecycle
    assert any(chunk.get("content") == "modern ok" for chunk in chunks)


def test_response_write_tracker_restores_only_its_own_mutations():
    """Rollback snapshots modified messages and removes only attempt-created ones."""
    tracker = ResponseWriteTracker()
    original = {"role": "assistant", "type": "message", "content": "before"}
    tracker.message_modified(original)
    original["content"] = "partial"
    tracker.message_modified(original)
    assert len(tracker._originals) == 1

    opaque = object()
    tracker.message_modified(opaque)
    created = {"role": "assistant", "type": "message", "content": "new"}
    tracker.message_created(created)
    tracker.message_modified(created)

    transcript = [original, opaque, created]
    tracker.undo(transcript)

    assert original == {
        "role": "assistant",
        "type": "message",
        "content": "before",
    }
    assert transcript == [original, opaque]


def test_response_write_tracker_does_not_restore_opaque_snapshot():
    """Non-dict originals are left untouched by shallow rollback."""
    tracker = ResponseWriteTracker()
    message = "opaque"
    tracker.message_modified(message)
    transcript = [message]
    tracker.undo(transcript)
    assert transcript == [message]


def test_response_write_tracker_preserves_interleaved_overlapping_append():
    """Undo removes only the tracked slice even when another writer extends it."""
    message = {"role": "assistant", "type": "message", "content": "B1"}
    transcript = [message]
    tracker = ResponseWriteTracker()
    tracker.message_appended(message, "content", len(message["content"]), "A2")
    message["content"] += "A2"
    message["content"] += "B2"
    assert message["content"] == "B1A2B2"

    tracker.undo(transcript)

    assert message["content"] == "B1B2"
    assert transcript == [message]


def test_response_write_tracker_commit_protects_completed_request_output():
    """A request committed before the next provider call is not rolled back later."""
    user = {"role": "user", "type": "message", "content": "hi"}
    completed = {"role": "assistant", "type": "message", "content": "code"}
    next_reply = {"role": "assistant", "type": "message", "content": "partial"}
    transcript = [user, completed]
    tracker = ResponseWriteTracker()
    tracker.message_appended(next_reply, "content", 0, "partial")
    transcript.append(next_reply)
    tracker.commit_request()

    tracker.undo(transcript)

    assert transcript == [user, completed, {"role": "assistant", "type": "message", "content": "partial"}]


def test_provider_failure_after_completed_execution_keeps_code_and_output():
    """Per-request journaling preserves completed code/output when the next provider fails."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.auto_run = True
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "run it"},
    ]
    calls = {"n": 0}

    def run(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            yield {"type": "code", "format": "python", "content": "1+1"}
            return
        yield {"type": "message", "content": "partial continuation"}
        raise RuntimeError("provider request failed after completed execution")

    def computer_run(lang, code_to_run, **kwargs):
        yield {"type": "console", "format": "output", "content": "42"}

    interpreter.computer.run = computer_run
    interpreter.llm.run = run
    with pytest.raises(
        RuntimeError, match="provider request failed after completed execution"
    ):
        list(interpreter._respond_and_store())

    assert calls["n"] == 2
    assert interpreter.messages[0]["content"] == "run it"
    assert any(
        message.get("role") == "assistant"
        and message.get("type") == "code"
        and message.get("content") == "1+1"
        for message in interpreter.messages
    )
    assert any(
        message.get("role") == "computer"
        and message.get("content") == "42"
        for message in interpreter.messages
    )
    assert not any(
        message.get("content") == "partial continuation"
        for message in interpreter.messages
    )


def test_response_write_tracker_does_not_delete_shifted_foreign_text():
    """Rollback preserves another writer's text when its recorded offset shifted."""
    message = {"role": "assistant", "type": "message", "content": "Xz"}
    transcript = [message]
    first = ResponseWriteTracker()
    first.message_appended(message, "content", 2, "aa")
    message["content"] += "aa"
    second = ResponseWriteTracker()
    second.message_appended(message, "content", 4, "X")
    message["content"] += "X"
    assert message["content"] == "XzaaX"

    first.undo(transcript)
    assert message["content"] == "XzX"

    second.undo(transcript)
    assert message["content"] == "Xz"
    assert transcript == [message]


def test_response_write_tracker_does_not_rescan_own_operations_on_undo():
    """Undo skips its own journal while shifting other writers' append offsets."""
    class CountingOperations(list):
        def __init__(self, values=()):
            super().__init__(values)
            self.iterations = 0

        def __iter__(self):
            self.iterations += 1
            return super().__iter__()

    message = {"role": "assistant", "type": "message", "content": "base"}
    tracker = ResponseWriteTracker()
    tracker._operations = CountingOperations()
    tracker.message_appended(message, "content", 4, "a")
    message["content"] += "a"
    tracker.message_appended(message, "content", 5, "b")
    message["content"] += "b"
    tracker._operations.iterations = 0

    tracker.undo([message])

    assert message["content"] == "base"
    assert tracker._operations.iterations == 0


def test_provider_failure_rolls_back_replaced_compacted_transcript():
    """Rollback removes failed output from the live transcript after list replacement."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    user = {"role": "user", "type": "message", "content": "hello"}
    interpreter.messages = [user]

    def run(_messages):
        yield {"type": "message", "content": "partial"}
        interpreter.messages = list(interpreter.messages)
        raise RuntimeError("failed after compaction")
        yield

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="failed after compaction"):
        list(interpreter._respond_and_store())

    assert interpreter.messages == [user]
    assert interpreter.messages[0] is user
    assert all(message.get("content") != "partial" for message in interpreter.messages)


def test_response_write_tracker_handles_legacy_and_missing_operations():
    """Undo safely skips non-dict targets and ignores writes created by this request."""
    tracker = ResponseWriteTracker()
    created = {"role": "assistant", "type": "message", "content": "new"}
    tracker.message_created(created)
    tracker.message_appended(created, "content", 3, "ignored")
    tracker.message_replaced(created, "content", "old", "ignored")
    tracker.message_appended("not-a-message", "content", 0, "text")
    tracker.message_replaced("not-a-message", "content", "old", "new")
    transcript = ["not-a-message", created]
    tracker.undo(transcript)
    assert transcript == ["not-a-message"]
    assert created["content"] == "new"


def test_response_write_tracker_undoes_appends_replaces_and_snapshots():
    """Undo restores exact appended spans, replaced prefixes, and snapshot originals."""
    tracker = ResponseWriteTracker()
    appended = {"role": "assistant", "content": "prefix!"}
    tracker.message_appended(appended, "content", 6, "!")
    replaced = {"role": "assistant", "content": "new tail"}
    tracker.message_replaced(replaced, "content", "old", "new")
    modified = {"role": "assistant", "content": "before"}
    tracker.message_modified(modified)
    modified["content"] = "after"

    tracker.undo([appended, replaced, modified])

    assert appended["content"] == "prefix"
    assert replaced["content"] == "old tail"
    assert modified["content"] == "before"


def test_snapshot_projects_uncommitted_tracker_writes_without_mutating_live_entries():
    """Early-close snapshots omit foreign appends, replacements, snapshots, and creations."""
    pending = ResponseWriteTracker()
    keep = ResponseWriteTracker()
    modified = {"role": "assistant", "type": "message", "content": "before"}
    pending.message_modified(modified)
    modified["content"] = "after"
    appended = {"role": "assistant", "type": "message", "content": "baseX"}
    pending.message_appended(appended, "content", 4, "X")
    replaced = {"role": "assistant", "type": "message", "content": "new tail"}
    pending.message_replaced(replaced, "content", "old", "new")
    created = {"role": "assistant", "type": "message", "content": "partial"}
    pending.message_created(created)
    kept = {"role": "assistant", "type": "message", "content": "B1B2"}
    keep.message_appended(kept, "content", 2, "B2")
    opaque = object()
    transcript = [modified, appended, replaced, created, kept, opaque]

    projected = snapshot_without_uncommitted_writes(
        transcript, keep, [pending, keep]
    )

    assert projected == [
        {"role": "assistant", "type": "message", "content": "before"},
        {"role": "assistant", "type": "message", "content": "base"},
        {"role": "assistant", "type": "message", "content": "old tail"},
        kept,
        opaque,
    ]
    assert projected[0] is not modified
    assert projected[1] is not appended
    assert projected[2] is not replaced
    assert projected[3] is not kept
    assert modified["content"] == "after"
    assert appended["content"] == "baseX"
    assert replaced["content"] == "new tail"
    assert transcript == [modified, appended, replaced, created, kept, opaque]


def test_loop_compaction_skips_messages_with_uncommitted_provider_text():
    """A concurrent request's partial reply is not copied into a completed reply."""
    interpreter = _code_interpreter()
    partial = {
        "role": "assistant",
        "type": "message",
        "content": "uncommitted partial",
    }
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "task"},
        partial,
    ]
    tracker = ResponseWriteTracker()
    tracker.message_created(partial)
    interpreter._active_response_write_trackers = weakref.WeakSet([tracker])
    interpreter.loop = True
    interpreter.loop_message = "continue"
    interpreter.loop_breakers = ["done"]
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        if calls["n"] == 1:
            interpreter.messages.append(
                {
                    "role": "assistant",
                    "type": "message",
                    "content": "completed reply",
                }
            )
        else:
            interpreter.messages.append(
                {"role": "assistant", "type": "message", "content": "done"}
            )
        return iter(())

    interpreter.llm.run = run
    list(respond(interpreter))

    assert partial["content"] == "uncommitted partial"
    assert any(
        message.get("content") == "completed reply"
        for message in interpreter.messages
    )


@pytest.mark.parametrize(
    "record",
    [
        lambda tracker, message: tracker.message_appended(
            message, "content", 5, "!"
        ),
        lambda tracker, message: tracker.message_replaced(
            message, "content", "base", "updated"
        ),
        lambda tracker, message: tracker.message_modified(message),
    ],
)
def test_loop_compaction_skips_messages_with_uncommitted_operations(record):
    """Compaction must not combine messages with any uncommitted tracker operation."""
    interpreter = _code_interpreter()
    partial = {
        "role": "assistant",
        "type": "message",
        "content": "base!",
    }
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "task"},
        partial,
    ]
    tracker = ResponseWriteTracker()
    record(tracker, partial)
    interpreter._active_response_write_trackers = weakref.WeakSet([tracker])
    interpreter.loop = True
    interpreter.loop_message = "continue"
    interpreter.loop_breakers = ["done"]
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        if calls["n"] == 1:
            interpreter.messages.append(
                {
                    "role": "assistant",
                    "type": "message",
                    "content": "completed reply",
                }
            )
        else:
            interpreter.messages.append(
                {"role": "assistant", "type": "message", "content": "done"}
            )
        return iter(())

    interpreter.llm.run = run
    list(respond(interpreter))

    assert partial in interpreter.messages
    assert any(
        message.get("content") == "completed reply"
        for message in interpreter.messages
    )


def test_response_tracker_undo_skips_non_dicts_and_preserves_changed_append_span():
    """Undo leaves parsed non-dict payloads and changed append text untouched."""
    tracker = ResponseWriteTracker()
    changed = {"content": "changed"}
    tracker.message_appended(changed, "content", 0, "abc")
    tracker.message_appended(object(), "content", 0, "x")
    tracker.message_replaced({"content": None}, "content", "old", "new")
    tracker.message_replaced({"content": "different"}, "content", "old", "new")
    transcript = [changed]
    tracker.undo(transcript)
    assert changed["content"] == "changed"
    assert transcript == [changed]


def test_loop_compaction_preserves_transcript_identity_for_current_response():
    """Compacting loop history mutates the transcript in place so the response continues."""
    interpreter = _code_interpreter()
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "Proceed."}
    ]
    interpreter.loop = True
    interpreter.loop_message = "Proceed."
    interpreter.loop_breakers = ["The task is complete"]
    original_messages = interpreter.messages
    calls = []

    def run(_messages):
        calls.append(1)
        if len(calls) == 1:
            interpreter.messages.append(
                {"role": "assistant", "type": "message", "content": "working"}
            )
        else:
            interpreter.messages.append(
                {
                    "role": "assistant",
                    "type": "message",
                    "content": "The task is complete",
                }
            )
        return iter([])

    interpreter.llm.run = run
    list(respond(interpreter))

    assert len(calls) == 2
    assert interpreter.messages is original_messages
    assert original_messages[-1]["content"] == "The task is complete"
    assert all(message["content"] != "Proceed." for message in original_messages)


def test_loop_compaction_keeps_owned_reply_in_chat_result():
    """A chat result retains its reply when compaction merges it into another response's message."""
    interpreter = OpenInterpreter(
        disable_telemetry=True, conversation_history=False, offline=True, loop=True
    )
    interpreter.loop_message = "continue"
    interpreter.loop_breakers = ["The task is done."]
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        if calls["n"] == 1:
            interpreter.messages.append(
                {
                    "role": "assistant",
                    "type": "message",
                    "content": "ownerless async",
                }
            )
            yield {"type": "message", "content": "owned reply"}
        else:
            yield {"type": "message", "content": "The task is done."}

    interpreter.llm.run = run
    result = interpreter.chat("task", display=False)

    assert calls["n"] == 2
    assert any("owned reply" in message.get("content", "") for message in result)
    assert any(
        "ownerless async" in message.get("content", "")
        and "owned reply" in message.get("content", "")
        for message in interpreter.messages
    )


def test_response_write_tracker_commit_holds_tracker_lock():
    """commit_request waits for the journal lock so undo cannot see half-cleared state."""
    from interpreter.core import respond as respond_module

    tracker = ResponseWriteTracker()
    message = {"role": "assistant", "type": "message", "content": "partial"}
    tracker.message_appended(message, "content", 0, "partial")
    tracker.message_created(message)
    observing_lock = ObservingRLock()
    entered = threading.Event()
    release = threading.Event()

    def hold_lock():
        with observing_lock:
            entered.set()
            release.wait(5)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert entered.wait(5)
    with mock.patch.object(
        respond_module, "_RESPONSE_WRITE_TRACKERS_LOCK", observing_lock
    ):
        committer = threading.Thread(target=tracker.commit_request)
        committer.start()
        try:
            assert observing_lock.attempted.wait(5)
        finally:
            release.set()
        committer.join(5)
        holder.join(5)
    assert tracker._operations == []
    assert tracker.created == {}


def test_respond_and_store_retires_tracker_when_closed():
    """Closing a response retires its tracker so later snapshots retain its output."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    owner = SimpleNamespace(result_messages=[])
    interpreter._conversation_owner = owner

    def fake_respond(_interpreter, stream_owner=None, **_kwargs):
        yield {"role": "assistant", "type": "message", "content": "partial"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        stream = interpreter._respond_and_store(stream_owner=owner)
        assert next(
            chunk for chunk in stream if chunk.get("content") == "partial"
        )["content"] == "partial"
        tracker = owner.write_tracker
        assert tracker in interpreter._active_response_write_trackers
        stream.close()

    assert owner.write_tracker is None
    assert tracker not in interpreter._active_response_write_trackers
    assert any(
        message.get("content") == "partial"
        for message in interpreter._conversation_save_snapshot(None)
    )


def test_chat_result_survives_other_response_rollback():
    """A reply keeps its result when another response removes an earlier partial."""
    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.display_message = mock.Mock()
    partial = {
        "role": "assistant",
        "type": "message",
        "content": "async partial",
    }
    tracker = ResponseWriteTracker()
    tracker.message_created(partial)
    interpreter._active_response_write_trackers = weakref.WeakSet([tracker])
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "prior"},
        partial,
    ]

    def fake_respond(_interpreter, stream_owner=None, **_kwargs):
        tracker.undo(interpreter.messages)
        yield {"role": "assistant", "type": "message", "content": "chat reply"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        result = interpreter.chat("chat user", display=False)

    assert [message["content"] for message in result] == ["chat reply"]
    assert all(
        message.get("content") != "async partial"
        for message in interpreter.messages
    )


def test_chat_budget_rollback_result_survives_reset_during_notice():
    """A partial reply removed before reset stays out of the chat result."""
    import litellm

    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    interpreter.llm.max_budget = 5
    reset_during_notice = []

    def run(_messages):
        yield {"type": "message", "content": "partial reply"}
        raise litellm.exceptions.BudgetExceededError(current_cost=0, max_budget=5)

    interpreter.llm.run = run

    def display(message):
        if "Max budget exceeded" in message:
            interpreter.reset()
            reset_during_notice.append(True)

    interpreter.display_message = display
    result = interpreter.chat("hello", display=False)

    assert reset_during_notice == [True]
    assert result == []
    assert interpreter.messages == []


def test_response_write_tracker_undo_skips_non_string_and_unknown_operations():
    """Undo ignores non-string append targets and unknown operation records."""
    tracker = ResponseWriteTracker()
    message = {"role": "assistant", "type": "message", "content": "baseX"}
    tracker.message_appended(message, "content", 4, "X")
    message["content"] = None
    tracker._operations.append(("unknown", message, "content", "old", "new"))
    transcript = [message]

    tracker.undo(transcript)

    assert message["content"] is None
    assert transcript == [message]


def test_snapshot_without_uncommitted_writes_copies_when_nothing_excluded():
    """Snapshot returns a fresh list copy when only the kept tracker is supplied."""
    tracker = ResponseWriteTracker()
    message = {"role": "assistant", "type": "message", "content": "hello"}
    transcript = [message]

    projected = snapshot_without_uncommitted_writes(
        transcript, tracker, [tracker]
    )

    assert projected == transcript
    assert projected is not transcript
    assert projected[0] is message


def test_respond_stale_owner_without_cancel_flag_does_not_crash():
    """A stale owner lacking response_cancelled still stops cleanly on interrupt."""
    interpreter = _code_interpreter(code="1+1")
    owner = SimpleNamespace()
    interpreter._conversation_owner = owner

    def run(lang, code_to_run, **run_kwargs):
        raise KeyboardInterrupt

    interpreter.computer.run = run
    generator = respond(interpreter)
    assert next(generator)["type"] == "confirmation"
    assert list(generator) == []
    assert not hasattr(owner, "response_cancelled")


def test_respond_owner_without_failed_flag_does_not_crash():
    """A stream owner lacking response_failed is tolerated during budget failure."""
    import litellm

    interpreter = _message_interpreter()
    interpreter.llm.max_budget = 5
    owner = SimpleNamespace()
    interpreter._conversation_owner = owner

    def run(_messages):
        raise litellm.exceptions.BudgetExceededError(current_cost=0, max_budget=5)

    interpreter.llm.run = run
    assert list(respond(interpreter)) == []
    assert not hasattr(owner, "response_failed")


def test_respond_accepts_uninspectable_computer_run():
    """An inspectable-signature failure treats computer.run as accepting lifecycle."""
    interpreter = _code_interpreter(code="1+1")
    lifecycle = object()
    interpreter._conversation_lifecycle = lifecycle
    calls = []

    def run(lang, code, **kwargs):
        calls.append((lang, code, kwargs))
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    with mock.patch(
        "interpreter.core.respond.inspect.signature",
        side_effect=ValueError("no signature"),
    ):
        chunks = list(itertools.islice(respond(interpreter), 3))

    assert calls and calls[0][2]["conversation_lifecycle"] is lifecycle
    assert any(chunk.get("content") == "42" for chunk in chunks)


def test_post_execution_sync_consumes_active_lines_and_merges_output():
    """Sync consumption skips active_line chunks and merges matching output chunks."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter.computer.to_dict = lambda: {}
    loaded = []
    interpreter.computer.load_dict = loaded.append

    def run(lang, code, **run_kwargs):
        if "computer_dict = computer.to_dict()" in code:
            return iter(
                [
                    {
                        "type": "console",
                        "format": "active_line",
                        "content": 1,
                    },
                    {"type": "console", "format": "output", "content": '{"a":'},
                    {"type": "console", "format": "output", "content": "1}"},
                ]
            )
        if "computer.load_dict" in code:
            return iter(())
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    chunks = list(itertools.islice(respond(interpreter), 3))

    assert loaded == [{"a": 1}]
    assert any(chunk.get("content") == "42" for chunk in chunks)


def test_post_execution_sync_close_failure_is_swallowed(capsys):
    """A failing close on an incomplete sync stream is swallowed before continuing."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter.computer.to_dict = lambda: {}
    loaded = []
    interpreter.computer.load_dict = loaded.append

    class FailingStream:
        def __init__(self):
            self.step = 0
            self.closed = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self.step == 0:
                self.step += 1
                return {
                    "type": "console",
                    "format": "output",
                    "content": "partial",
                }
            raise RuntimeError("sync stream failed")

        def close(self):
            self.closed += 1
            raise OSError("close failed")

    stream = FailingStream()

    def run(lang, code, **run_kwargs):
        if "computer_dict = computer.to_dict()" in code:
            return stream
        if "computer.load_dict" in code:
            return iter(())
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    chunks = list(itertools.islice(respond(interpreter), 3))

    assert stream.closed == 1
    assert loaded == []
    assert "Failed to sync your Computer with iComputer" in capsys.readouterr().out
    assert any(chunk.get("content") == "42" for chunk in chunks)


def test_post_execution_sync_stream_without_close_continues(capsys):
    """An incomplete sync stream without close still surfaces to the sync error handler."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter.computer.to_dict = lambda: {}
    interpreter.computer.load_dict = mock.Mock()

    class FailingStream:
        def __iter__(self):
            return self

        def __next__(self):
            raise RuntimeError("no close sync failed")

    def run(lang, code, **run_kwargs):
        if "computer_dict = computer.to_dict()" in code:
            return FailingStream()
        if "computer.load_dict" in code:
            return iter(())
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    list(itertools.islice(respond(interpreter), 3))

    interpreter.computer.load_dict.assert_not_called()
    assert "no close sync failed" in capsys.readouterr().out


def test_post_execution_sync_exits_when_transcript_replaced_during_consume():
    """A transcript replacement on stream completion aborts sync application."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter.computer.to_dict = lambda: {}
    replacement = [{"role": "user", "type": "message", "content": "replacement"}]

    class ReplaceOnEndStream:
        def __init__(self):
            self.done = False

        def __iter__(self):
            return self

        def __next__(self):
            if not self.done:
                self.done = True
                return {
                    "type": "console",
                    "format": "output",
                    "content": '{"a": 1}',
                }
            interpreter.messages = replacement
            raise StopIteration

    def run(lang, code, **run_kwargs):
        if "computer_dict = computer.to_dict()" in code:
            return ReplaceOnEndStream()
        if "computer.load_dict" in code:
            return iter(())
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    chunks = list(respond(interpreter))

    assert interpreter.messages is replacement
    assert not any(chunk.get("format") == "active_line" for chunk in chunks)


def test_provider_failure_rolls_back_assistant_after_user_message():
    """Rollback scans past a leading user message to restore the assistant reply."""
    interpreter = _message_interpreter()
    user = {"role": "user", "type": "message", "content": "hi"}
    previous = {
        "role": "assistant",
        "type": "message",
        "content": "previous reply",
    }
    interpreter.messages = [user, previous]

    def run(messages):
        messages[-1]["content"] = "mutated"
        raise RuntimeError("provider failed")

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="provider failed"):
        list(respond(interpreter))

    assert interpreter.messages == [user, previous]
    assert previous["content"] == "previous reply"


def test_provider_failure_handles_removed_previous_assistant():
    """Rollback exits its scan cleanly when the previous assistant entry was removed."""
    interpreter = _message_interpreter()
    user = {"role": "user", "type": "message", "content": "hi"}
    previous = {
        "role": "assistant",
        "type": "message",
        "content": "previous reply",
    }
    interpreter.messages = [user, previous]

    def run(_messages):
        interpreter.messages.remove(previous)
        raise RuntimeError("failed after removal")

    interpreter.llm.run = run
    with pytest.raises(RuntimeError, match="failed after removal"):
        list(respond(interpreter))

    assert interpreter.messages == [user]


def test_respond_loop_stops_before_separator_when_owner_changes():
    """Ownership lost before the loop separator exits without yielding whitespace."""
    interpreter = _message_interpreter()
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    interpreter.loop = True
    interpreter.loop_message = "continue"
    interpreter.loop_breakers = ["stop"]
    accesses = {"count": 0}
    calls = {"run": 0}

    class TriggerInterpreter(SimpleNamespace):
        def __getattribute__(self, name):
            if name == "custom_instructions":
                accesses["count"] += 1
                if accesses["count"] == 2:
                    object.__setattr__(
                        self, "_conversation_owner", owner_b
                    )
            return super().__getattribute__(name)

    trigger = TriggerInterpreter(**interpreter.__dict__)

    def run(_messages):
        calls["run"] += 1
        trigger.messages.append(
            {"role": "assistant", "type": "message", "content": "partial"}
        )
        return iter(())

    trigger.llm.run = run
    assert list(respond(trigger)) == []
    assert calls["run"] == 1
    assert trigger._conversation_owner is owner_b


def test_respond_loop_stops_before_llm_capture_when_owner_changes_under_lock():
    """Ownership lost while acquiring the conversation lock stops before messages are captured."""
    interpreter = _message_interpreter()
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    interpreter.loop = True
    interpreter.loop_message = "continue"
    interpreter.loop_breakers = ["stop"]
    calls = {"run": 0}

    class SwitchingLock:
        def __init__(self):
            self._lock = threading.RLock()
            self.armed = False
            self.entries = 0

        def __enter__(self):
            self._lock.acquire()
            if self.armed:
                self.entries += 1
                if self.entries == 2:
                    interpreter._conversation_owner = owner_b
            return self

        def __exit__(self, *exc_info):
            self._lock.release()

    lock = SwitchingLock()
    interpreter._conversation_lock = lock

    def run(_messages):
        calls["run"] += 1
        interpreter.messages.append(
            {"role": "assistant", "type": "message", "content": "partial"}
        )
        return iter(())

    interpreter.llm.run = run
    generator = respond(interpreter)
    assert next(generator)["content"] == "\n\n"
    lock.armed = True
    assert list(generator) == []
    assert calls["run"] == 1
    assert interpreter._conversation_owner is owner_b


def test_hosted_recovery_success_clears_recovery_pending():
    """A successful hosted retry with stored progress clears the pending recovery flag."""
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"
    interpreter.loop = True
    interpreter.loop_breakers = ["done"]
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "working"}
    ]
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("You do not have access to this model")
        interpreter.loop = False
        interpreter.messages.append(
            {"role": "assistant", "type": "message", "content": "recovered"}
        )
        yield {"type": "message", "content": "recovered"}

    interpreter.llm.run = run
    with mock.patch("builtins.input", return_value="y"):
        chunks = list(respond(interpreter))

    assert calls["n"] == 2
    assert chunks[-1]["content"] == "recovered"
    assert not getattr(interpreter, "_response_failed", False)
    assert not getattr(interpreter, "_response_incomplete", False)


def test_respond_exits_when_transcript_replaced_after_llm_request():
    """A transcript replacement after the provider request prevents pending code lookup."""
    interpreter = _message_interpreter()
    replacement = [{"role": "user", "type": "message", "content": "replacement"}]
    interpreter.llm.run = lambda _msgs: iter(())

    class SwitchingTracker:
        def __init__(self):
            self.calls = 0

        def commit_request(self):
            self.calls += 1
            if self.calls == 2:
                interpreter.messages = replacement

    chunks = list(respond(interpreter, write_tracker=SwitchingTracker()))

    assert chunks == []
    assert interpreter.messages is replacement


def test_respond_ignores_unassignable_executeexecute_update():
    """A failure to record the stripped code is swallowed before execution."""
    interpreter = _code_interpreter(code="print(1)executeexecute")
    original = interpreter.messages[0]

    class FrozenContentMessage(dict):
        def __setitem__(self, key, value):
            if key == "content":
                raise TypeError("content is read-only")
            super().__setitem__(key, value)

    frozen = FrozenContentMessage(original)
    interpreter.messages = [frozen]

    chunk = next(respond(interpreter))

    assert chunk["type"] == "confirmation"
    assert chunk["content"]["content"] == "print(1)"
    assert frozen["content"] == "print(1)executeexecute"


@pytest.mark.parametrize(
    "code",
    [
        '{"language": "python", "code": "6*7", "extra": true}',
        '{language: "python", code: "6*7", "extra": true}',
    ],
    ids=["json", "bare"],
)
def test_respond_ignores_wrapped_json_dicts_with_extra_keys(code):
    """Wrapped language/code dicts with extra keys are not treated as parsed code."""
    interpreter = _code_interpreter(code=code)

    chunk = next(respond(interpreter))

    assert chunk["type"] == "confirmation"
    assert "6*7" in chunk["content"]["content"]


@pytest.mark.parametrize(
    ("language", "code"),
    [("brainfuck", "++"), ("python", "")],
    ids=["unsupported", "empty"],
)
def test_respond_early_action_returns_when_owner_lost(language, code):
    """Ownership loss while classifying code suppresses the early console message."""
    interpreter = _code_interpreter(language=language, code=code)
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a

    def get_language(lang):
        interpreter._conversation_owner = owner_b
        return None if language == "brainfuck" else FakeLanguage()

    interpreter.computer.terminal.get_language = get_language
    assert list(respond(interpreter)) == []
    assert interpreter._conversation_owner is owner_b


def test_post_execution_sync_returns_when_owner_lost_after_consuming_sync():
    """Ownership lost while reading the sync result prevents load_dict from running."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    interpreter.computer.to_dict = lambda: {}
    interpreter.computer.load_dict = mock.Mock()

    class SwitchingChunk(dict):
        def __getitem__(self, key):
            if key == "content":
                interpreter._conversation_owner = owner_b
            return super().__getitem__(key)

    def run(lang, code, **run_kwargs):
        if "computer_dict = computer.to_dict()" in code:
            return iter(
                [
                    SwitchingChunk(
                        {
                            "type": "console",
                            "format": "output",
                            "content": '{"x": 1}',
                        }
                    )
                ]
            )
        if "computer.load_dict" in code:
            return iter(())
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    chunks = list(respond(interpreter))

    interpreter.computer.load_dict.assert_not_called()
    assert interpreter._conversation_owner is owner_b
    assert not any(chunk.get("format") == "active_line" for chunk in chunks)


def test_post_execution_sync_debug_reraises_failure():
    """Debug mode re-raises an error while applying the post-execution sync."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter.debug = True
    interpreter.computer.to_dict = lambda: {}
    interpreter.computer.load_dict = mock.Mock()

    def run(lang, code, **run_kwargs):
        if "computer_dict = computer.to_dict()" in code:
            return iter(
                [{"type": "console", "format": "output", "content": "not json"}]
            )
        if "computer.load_dict" in code:
            return iter(())
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    chunks = list(itertools.islice(respond(interpreter), 3))

    assert chunks[0]["type"] == "confirmation"
    assert chunks[1]["content"] == "42"
    assert chunks[2]["format"] == "output"
    assert "JSONDecodeError" in chunks[2]["content"]


def test_post_execution_sync_stops_when_load_changes_owner():
    """Ownership lost inside load_dict suppresses the final active_line marker."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    owner_a = SimpleNamespace(response_cancelled=False, response_failed=False)
    owner_b = SimpleNamespace(response_cancelled=False, response_failed=False)
    interpreter._conversation_owner = owner_a
    interpreter.computer.to_dict = lambda: {}
    loaded = []

    def load_dict(data):
        loaded.append(data)
        interpreter._conversation_owner = owner_b

    interpreter.computer.load_dict = load_dict

    def run(lang, code, **run_kwargs):
        if "computer_dict = computer.to_dict()" in code:
            return iter(
                [{"type": "console", "format": "output", "content": '{"x": 1}'}]
            )
        if "computer.load_dict" in code:
            return iter(())
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    chunks = list(respond(interpreter))

    assert loaded == [{"x": 1}]
    assert interpreter._conversation_owner is owner_b
    assert not any(
        chunk.get("role") == "computer"
        and chunk.get("format") == "active_line"
        and chunk.get("content") is None
        for chunk in chunks
    )


@pytest.mark.parametrize(
    ("error", "expected_message"),
    [
        (
            "You do not have access because the invalid model does not exist",
            "does not exist or is invalid",
        ),
        (
            "You do not have access through groq",
            "Please check with Groq for more details",
        ),
    ],
    ids=["invalid-model", "groq"],
)
def test_respond_access_prompt_special_cases_provider_message(
    error, expected_message, capsys
):
    """Provider-specific access errors print the matching model-access explanation."""
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"

    def run(msgs):
        raise Exception(error)

    interpreter.llm.run = run
    with mock.patch("builtins.input", return_value="n"):
        with pytest.raises(Exception, match="have access"):
            list(respond(interpreter))

    assert expected_message in capsys.readouterr().out


def test_respond_appends_pass_after_screenshot_code():
    """Screenshot-ending python code gets a trailing pass to avoid duplicate output."""
    interpreter = _code_interpreter(code="computer.screenshot()")
    interpreter.computer.import_computer_api = True
    executed = []

    def run(lang, code, **run_kwargs):
        executed.append(code)
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    list(itertools.islice(respond(interpreter), 4))

    assert executed
    assert executed[-1].endswith("computer.screenshot()\npass")


def test_respond_pre_sync_removes_internal_keys():
    """The pre-execution sync drops internal _hashes and system_message fields."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter.computer.to_dict = lambda: {
        "_hashes": {"x": 1},
        "system_message": "internal",
        "answer": 42,
    }
    loaded = []
    interpreter.computer.load_dict = loaded.append

    def run(lang, code, **run_kwargs):
        if "computer.load_dict" in code or "computer_dict = computer.to_dict()" in code:
            return iter(
                [{"type": "console", "format": "output", "content": '{"answer": 42}'}]
            )
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    list(itertools.islice(respond(interpreter), 5))

    assert loaded
    assert all(item == {"answer": 42} for item in loaded)


def test_respond_pre_sync_failure_is_printed_and_execution_continues(capsys):
    """A non-debug pre-sync failure prints diagnostics and still runs the code block."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter.computer.to_dict = mock.Mock(side_effect=RuntimeError("pre-sync exploded"))
    executed = []

    def run(lang, code, **run_kwargs):
        executed.append((lang, code))
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    chunks = list(itertools.islice(respond(interpreter), 4))

    output = capsys.readouterr().out
    assert "pre-sync exploded" in output
    assert "Failed to sync iComputer with your Computer. Continuing..." in output
    assert executed
    assert any(chunk.get("content") == "42" for chunk in chunks)


def test_respond_pre_sync_debug_reraises_failure():
    """Debug mode surfaces a pre-sync failure as a traceback instead of continuing."""
    interpreter = _code_interpreter(code="1+1")
    interpreter.sync_computer = True
    interpreter.debug = True
    interpreter.computer.to_dict = mock.Mock(side_effect=RuntimeError("pre-sync debug failed"))
    executed = []

    def run(lang, code, **run_kwargs):
        executed.append((lang, code))
        return iter([{"type": "console", "format": "output", "content": "42"}])

    interpreter.computer.run = run
    chunks = list(itertools.islice(respond(interpreter), 4))

    assert executed == []
    assert any("pre-sync debug failed" in chunk.get("content", "") for chunk in chunks)
