"""Tests for run_tool_calling_llm edge cases not covered by existing tests."""

from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter.core.llm.run_tool_calling_llm import process_messages, run_tool_calling_llm


def _make_llm():
    llm = mock.MagicMock()
    llm.model = "gpt-4o"
    llm.supports_functions = True
    # Seed an empty queue: without this, MagicMock auto-creates a truthy
    # _pending_tool_calls, the runner takes the replay branch, and these
    # tests never exercise the completion stream.
    llm.interpreter._pending_tool_calls = []
    return llm


def test_tool_calls_function_is_none_skipped():
    """A tool_call delta with function=None yields no chunks.

    Deltas whose function attribute is None carry nothing mergeable, so the
    tool_calls key is dropped and the chunk passes through empty instead of
    crashing merge_deltas. Regression test for #254.
    """
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {"choices": [{"delta": {"tool_calls": [SimpleNamespace(function=None)]}}]}

    llm.completions = chat

    assert list(run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "hi"}]})) == []


def test_tool_calls_function_is_none_no_auth_error(monkeypatch):
    """A function-less delta does not trip the auth judge-layer guard.

    The detection flag is only set when a valid function call is converted,
    so with INTERPRETER_REQUIRE_AUTHENTICATION enabled a malformed delta
    yields no chunks instead of raising "Judge layer required but did not
    run.". Regression test for #254.
    """
    monkeypatch.setenv("INTERPRETER_REQUIRE_AUTHENTICATION", "true")
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {"choices": [{"delta": {"tool_calls": [SimpleNamespace(function=None)]}}]}

    llm.completions = chat

    assert list(run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "hi"}]})) == []


def test_tool_calls_later_valid_entry_converted():
    """A valid entry after a function-less one is still converted.

    Only entry 0 used to be inspected, so a leading malformed entry hid a
    later valid tool call. Every entry is now scanned by index.
    """
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(function=None),
                            SimpleNamespace(
                                id="toolu_1",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "print(1)"}',
                                ),
                            ),
                        ]
                    }
                }
            ]
        }

    llm.completions = chat

    assert list(run_tool_calling_llm(llm, {"messages": []})) == [
        {"type": "code", "format": "python", "content": "print(1)"}
    ]


def test_tool_calls_dict_shaped_entries():
    """Dict-shaped entries (as newer litellm versions emit) are handled.

    Entries may be plain dicts instead of objects; a dict entry with a valid
    function mapping converts the same way.
    """
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"function": None},
                            {
                                "id": "toolu_1",
                                "function": {
                                    "name": "execute",
                                    "arguments": '{"language": "python", "code": "print(1)"}',
                                },
                            },
                        ]
                    }
                }
            ]
        }

    llm.completions = chat

    assert list(run_tool_calling_llm(llm, {"messages": []})) == [
        {"type": "code", "format": "python", "content": "print(1)"}
    ]


def test_tool_calls_nameless_continuation_merges():
    """A continuation chunk without a name still appends its arguments.

    Streaming providers send the tool name once, then arguments-only deltas.
    The nameless chunk merges into the accumulated call so the full code is
    yielded; the missing name must not be treated as a malformed entry.
    """
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(
                                id="toolu_1",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "pri',
                                ),
                            )
                        ]
                    }
                }
            ]
        }
        yield {"choices": [{"delta": {"tool_calls": [SimpleNamespace(function=SimpleNamespace(arguments='nt(1)"}'))]}}]}

    llm.completions = chat

    assert list(run_tool_calling_llm(llm, {"messages": []})) == [
        {"type": "code", "format": "python", "content": "pri"},
        {"type": "code", "format": "python", "content": "nt(1)"},
    ]


def test_tool_calls_empty_list():
    """An empty tool_calls list is handled without error.

    Streaming providers may emit a delta with an empty tool_calls list (e.g. a
    heartbeat chunk); run_tool_calling_llm must tolerate it instead of crashing,
    so a stray empty list never breaks a completion.
    """
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {"choices": [{"delta": {"tool_calls": []}}]}

    llm.completions = chat

    chunks = list(run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "hi"}]}))
    assert chunks == []


def test_process_messages_orphaned_function_response():
    """Orphaned function responses get a synthetic tool call prepended.

    When a conversation starts with a function result (e.g. history was
    truncated), the message must be paired with a synthetic assistant tool
    call so the LLM sees a well-formed tool interaction rather than an
    unanchored result.
    """
    messages = [
        {"role": "function", "name": "execute", "content": "output"},
    ]
    result = process_messages(messages)

    assert len(result) == 2
    assert result[0]["role"] == "assistant"
    assert result[0]["tool_calls"][0]["function"]["name"] == "execute"
    assert result[1]["role"] == "tool"
    assert result[1]["tool_call_id"] == result[0]["tool_calls"][0]["id"]


def test_process_messages_function_call_without_response():
    """Function call without a following function response gets an empty tool response.

    An assistant message that made a tool call must be followed by a tool
    response; supplying an empty one keeps the conversation well-formed for
    providers that reject an unpaired tool call.
    """
    messages = [
        {
            "role": "assistant",
            "function_call": {"name": "execute", "arguments": "{}"},
        },
    ]
    result = process_messages(messages)

    assert len(result) == 2
    assert result[0]["role"] == "assistant"
    assert result[0]["tool_calls"][0]["function"]["name"] == "execute"
    assert result[1]["role"] == "tool"
    assert result[1]["content"] == ""
    assert result[1]["tool_call_id"] == result[0]["tool_calls"][0]["id"]


def test_process_messages_preserves_non_tool_messages():
    """Non-tool messages are passed through unchanged.

    Ordinary user/assistant turns must not be altered by the tool-call
    normalization, otherwise conversation history would be corrupted before it
    reaches the model.
    """
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    result = process_messages(messages)

    assert result == messages

class _DeltaShaped:
    """Mimics litellm's Delta: dict() and [] work, .items() does not.

    Real streaming deltas are Delta objects, verified by probing litellm
    streaming output: dict(delta) and delta.get() work, delta.items() and
    delta.keys() raise AttributeError.
    """

    def __init__(self, mapping):
        self._mapping = dict(mapping)

    def __contains__(self, key):
        return key in self._mapping

    def __getitem__(self, key):
        return self._mapping[key]

    def get(self, key, default=None):
        return self._mapping.get(key, default)

    def keys(self):
        return self._mapping.keys()


def test_tool_calls_fallback_handles_delta_objects():
    """A function-less Delta-object chunk is skipped without AttributeError (issue #267).

    The no-usable-function fallback must not iterate delta.items(), which
    real litellm Delta objects lack; dict(delta) works on both shapes.
    """
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {
            "choices": [
                {
                    "delta": _DeltaShaped(
                        {"tool_calls": [SimpleNamespace(function=None)]}
                    )
                }
            ]
        }

    llm.completions = chat

    assert list(run_tool_calling_llm(llm, {"messages": []})) == []


def test_judge_verdict_single_chunk_is_not_dropped():
    """A <safe>verdict</safe> arriving in one chunk is still yielded (issue #219).

    The review state machine buffered the verdict waiting for a following
    chunk that never comes, then the generator ended and the verdict was
    silently lost.
    """
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "print(1)"}',
                                )
                            )
                        ]
                    }
                }
            ]
        }
        yield {"choices": [{"delta": {"content": "<safe>Looks fine</safe>"}}]}

    llm.completions = chat

    assert list(run_tool_calling_llm(llm, {"messages": []})) == [
        {"type": "code", "format": "python", "content": "print(1)"},
        {"type": "review", "format": "safe", "content": "Looks fine"},
    ]


def test_tool_calls_nameless_argumentless_entry_skipped():
    """An entry with neither a name nor arguments does not hide a later valid entry.

    A present-but-empty function object is truthy, so the selection loop used
    to pick it and never reach a valid `execute` entry later in the same list.
    Arguments-only continuations (name=None, arguments set) must still be
    selected, so only the doubly-empty entry is skipped.
    """
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(
                                function=SimpleNamespace(name=None, arguments=None)
                            ),
                            SimpleNamespace(
                                id="toolu_1",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "print(1)"}',
                                ),
                            ),
                        ]
                    }
                }
            ]
        }

    llm.completions = chat

    assert list(run_tool_calling_llm(llm, {"messages": []})) == [
        {"type": "code", "format": "python", "content": "print(1)"}
    ]


def test_double_escaped_arguments_still_produce_a_code_chunk():
    """A provider that escapes JSON twice must not lose the call.

    OpenInference-served DeepSeek streams arguments with one escape level too
    many (#566), so the parsed keys come back quoted (`'"language"'`), every
    lookup missed, and no code chunk was ever yielded — the turn was wasted
    and the task could fail. The repaired object yields the same chunk a
    cleanly-encoded call would.
    """
    llm = _make_llm()

    def chat(*args, **kwargs):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(
                                id="toolu_1",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"code": "echo hi", "\\"language\\"": "\\"bash\\""}',
                                ),
                            )
                        ]
                    }
                }
            ]
        }

    llm.completions = chat

    assert list(run_tool_calling_llm(llm, {"messages": []})) == [
        {"type": "code", "format": "bash", "content": "echo hi"}
    ]


def test_dict_entries_with_none_index_stay_distinct():
    """Dict entries with "index": None fall back to id, not a shared key.

    Serialized non-streamed responses often carry "index": None. Keying them
    all as ("index", None) merges the second call's arguments into the first
    and both calls are lost; falling back to the id keeps them distinct.
    """
    from interpreter.core.llm.run_tool_calling_llm import _tool_call_entry_key

    first = _tool_call_entry_key({"index": None, "id": "a"}, 0)
    second = _tool_call_entry_key({"index": None, "id": "b"}, 1)
    assert first == "a"
    assert second == "b"
    assert first != second


def test_new_user_turn_clears_stale_queued_calls():
    """A new user message supersedes calls queued by an earlier response.

    Without this, declining a call (or any interruption) leaves entries in
    _pending_tool_calls, and the next chat() replays a stale call — executing
    code without spending an LLM request — instead of answering the user.
    """
    llm = _make_llm()
    llm.interpreter._pending_tool_calls = [
        {"id": "stale", "name": "execute", "arguments": "{}"}
    ]

    def chat(**params):
        yield {"choices": [{"delta": {"content": "fresh answer"}}]}

    llm.completions = chat
    llm.interpreter.messages = [{"role": "user", "content": "hi"}]

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "hi"}]})
    )
    assert llm.interpreter._pending_tool_calls == []
    assert chunks == [{"type": "message", "content": "fresh answer"}]


def test_replayed_call_carries_original_review_verdict(monkeypatch):
    """A real sibling call replays its response's judge verdict under auth mode.

    With INTERPRETER_REQUIRE_AUTHENTICATION=true the runner raises unless a
    function call is accompanied by review content. Stream a reviewed two-call
    response, then replay the actual queued sibling with completions failing
    loudly: the verdict stamped at publication must survive the replay.
    """
    monkeypatch.setenv("INTERPRETER_REQUIRE_AUTHENTICATION", "true")

    llm = _make_llm()
    messages = [{"role": "user", "content": "go"}]
    llm.interpreter.messages = messages

    def chat(*args, **kwargs):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(
                                id="call_1",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "print(1)"}',
                                ),
                            ),
                            SimpleNamespace(
                                id="call_2",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "print(2)"}',
                                ),
                            ),
                        ]
                    }
                }
            ]
        }
        yield {"choices": [{"delta": {"content": "<safe>Looks fine</safe>"}}]}

    llm.completions = chat
    list(run_tool_calling_llm(llm, {"messages": messages}))

    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert queued[0]["review"]

    def unreachable(**kwargs):
        raise AssertionError("queued replay must not call completions")

    llm.completions = unreachable
    chunks = list(run_tool_calling_llm(llm, {"messages": messages}))
    assert llm.interpreter._pending_tool_calls == []
    assert any(c.get("type") == "code" for c in chunks)


def test_replayed_call_without_review_fails_auth_guard(monkeypatch):
    """A queued call without a stamped verdict still trips the auth guard."""
    monkeypatch.setenv("INTERPRETER_REQUIRE_AUTHENTICATION", "true")
    llm = _make_llm()
    llm.interpreter._pending_tool_calls = [
        {
            "id": "q",
            "name": "execute",
            "arguments": '{"language": "python", "code": "print(1)"}',
        }
    ]
    with pytest.raises(Exception, match="Judge layer required"):
        list(
            run_tool_calling_llm(
                llm, {"messages": [{"role": "assistant", "content": ""}]}
            )
        )


def test_reset_clears_pending_tool_calls():
    """reset() drops queued tool calls along with the message history.

    Otherwise a reset conversation replays a stale call from the previous
    one on the next chat() — executing code the user never asked for.
    """
    from interpreter.core.core import OpenInterpreter

    interpreter = OpenInterpreter.__new__(OpenInterpreter)
    interpreter.computer = SimpleNamespace(terminate=lambda: None)
    interpreter.messages = [{"role": "user", "content": "hi"}]
    interpreter.last_messages_count = 5
    interpreter._pending_tool_calls = [{"id": "stale"}]

    interpreter.reset()

    assert interpreter.messages == []
    assert interpreter._pending_tool_calls == []



def test_replaced_history_clears_pending_tool_calls():
    """Replacing the history drops queued calls from the old conversation.

    chat(replacement_history, display=False) swaps interpreter.messages for a
    different conversation. Calls queued against the old one would otherwise
    replay into it, and the runner's new-user-turn check cannot catch that: it
    only fires when the replacement ends in a user message, while a replacement
    may well end in computer output.
    """
    from interpreter.core.core import OpenInterpreter

    interpreter = OpenInterpreter.__new__(OpenInterpreter)
    interpreter.messages = [{"role": "user", "content": "old"}]
    interpreter.last_messages_count = 1
    interpreter.conversation_history = False
    interpreter._pending_tool_calls = [{"id": "stale"}]
    replacement = [
        {"role": "user", "type": "message", "content": "old"},
        {"role": "assistant", "type": "code", "format": "python", "content": "1+1"},
        {"role": "computer", "type": "console", "format": "output", "content": "2"},
    ]

    with mock.patch.object(
        OpenInterpreter, "_respond_and_store", lambda self: iter(())
    ):
        list(interpreter._streaming_chat(message=replacement, display=False))

    assert interpreter.messages is replacement
    assert interpreter._pending_tool_calls == []


def test_continued_history_preserves_pending_tool_calls():
    """Passing the same conversation back keeps queued sibling calls.

    An external executor appends the primary tool output to interpreter.messages
    and calls chat(messages) again; queued siblings must survive that list
    input, unlike a replacement history.
    """
    from interpreter.core.core import OpenInterpreter

    interpreter = OpenInterpreter.__new__(OpenInterpreter)
    snapshot = [{"role": "user", "content": "go"}]
    interpreter.messages = snapshot
    interpreter.last_messages_count = 1
    interpreter.conversation_history = False
    pending = [{"id": "sibling", "messages": snapshot}]
    interpreter._pending_tool_calls = pending
    continued = snapshot + [
        {"role": "assistant", "type": "code", "format": "python", "content": "1"},
        {"role": "computer", "type": "console", "format": "output", "content": "1"},
    ]

    with mock.patch.object(
        OpenInterpreter, "_respond_and_store", lambda self: iter(())
    ):
        list(interpreter._streaming_chat(message=continued, display=False))

    assert interpreter.messages is continued
    assert interpreter._pending_tool_calls is pending


def test_replaced_history_replaces_empty_pending_queue():
    """Replacing history swaps even an empty queue so paused publishers lose ownership.

    A stream paused while holding the old empty list must not publish into a
    replacement conversation just because the old queue happened to be empty.
    """
    from interpreter.core.core import OpenInterpreter

    interpreter = OpenInterpreter.__new__(OpenInterpreter)
    old_queue = []
    interpreter._pending_tool_calls = old_queue
    interpreter.messages = [{"role": "user", "content": "old"}]
    interpreter.last_messages_count = 1
    interpreter.conversation_history = False
    replacement = [{"role": "user", "content": "new"}]

    with mock.patch.object(
        OpenInterpreter, "_respond_and_store", lambda self: iter(())
    ):
        list(interpreter._streaming_chat(message=replacement, display=False))

    assert interpreter.messages is replacement
    assert interpreter._pending_tool_calls == []
    assert interpreter._pending_tool_calls is not old_queue


def test_changed_user_messages_clear_stale_queued_calls():
    """Queued calls are served on an unchanged retry, cleared on new input.

    The queue snapshot records the messages it was queued for. Repeating the
    same request replays the queue without an LLM call; appending a new user
    message means the conversation moved on, so the stale calls are dropped
    and the LLM is consulted.
    """
    llm = _make_llm()

    def chat(**params):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(
                                id="call_1",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "1"}',
                                ),
                            ),
                            SimpleNamespace(
                                id="call_2",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "2"}',
                                ),
                            ),
                        ]
                    }
                }
            ]
        }

    llm.completions = chat
    messages = [{"role": "user", "content": "go"}]
    list(run_tool_calling_llm(llm, {"messages": messages}))
    assert len(llm.interpreter._pending_tool_calls) == 1

    def fresh_chat(**params):
        yield {"choices": [{"delta": {"content": "fresh"}}]}

    llm.completions = fresh_chat
    llm.interpreter.messages = [{"role": "user", "content": "never mind"}]
    chunks = list(
        run_tool_calling_llm(
            llm, {"messages": messages + [{"role": "user", "content": "never mind"}]}
        )
    )
    assert llm.interpreter._pending_tool_calls == []
    assert chunks == [{"type": "message", "content": "fresh"}]


def test_computer_image_does_not_clear_queued_calls():
    """A computer image appended to the same history keeps queued calls.

    convert_to_openai_messages turns the image message into role user, but the
    raw interpreter message is role computer and it extends the snapshot the
    queue was created for, so the queued call still belongs to this turn.
    """
    llm = _make_llm()
    snapshot = [{"role": "user", "content": "go"}]
    llm.interpreter._pending_tool_calls = [
        {
            "id": "q",
            "name": "execute",
            "arguments": '{"language": "python", "code": "print(1)"}',
            "messages": snapshot,
        }
    ]
    llm.interpreter.messages = snapshot + [
        {"role": "computer", "type": "image", "format": "path", "content": "x.png"}
    ]

    chunks = list(
        run_tool_calling_llm(
            llm, {"messages": [{"role": "user", "content": "image"}]}
        )
    )

    assert any(c.get("type") == "code" for c in chunks)
    assert llm.interpreter._pending_tool_calls == []


def test_replacement_history_ending_in_computer_image_clears_queued_calls():
    """A computer image cannot rescue queued calls from a replaced history.

    Skipping the prefix check for image tails let a restored conversation
    reuse a sibling call queued against the previous conversation.
    """
    llm = _make_llm()
    snapshot = [{"role": "user", "content": "go"}]
    llm.interpreter._pending_tool_calls = [
        {
            "id": "q",
            "name": "execute",
            "arguments": '{"language": "python", "code": "print(1)"}',
            "messages": snapshot,
        }
    ]
    llm.interpreter.messages = [
        {"role": "user", "content": "different conversation"},
        {"role": "computer", "type": "image", "format": "path", "content": "x.png"},
    ]

    def fresh_chat(**params):
        yield {"choices": [{"delta": {"content": "fresh"}}]}

    llm.completions = fresh_chat
    chunks = list(
        run_tool_calling_llm(
            llm, {"messages": [{"role": "user", "content": "different conversation"}]}
        )
    )

    assert llm.interpreter._pending_tool_calls == []
    assert chunks == [{"type": "message", "content": "fresh"}]


def test_new_user_message_hidden_behind_computer_tail_clears_queued_calls():
    """A new user turn appended before computer output still clears the queue.

    The tail role alone missed the new turn when the application appended the
    user message and then submitted a computer-output dict.
    """
    llm = _make_llm()
    snapshot = [{"role": "user", "content": "go"}]
    llm.interpreter._pending_tool_calls = [
        {
            "id": "q",
            "name": "execute",
            "arguments": '{"language": "python", "code": "print(2)"}',
            "messages": snapshot,
        }
    ]
    llm.interpreter.messages = snapshot + [
        {"role": "user", "content": "never mind"},
        {"role": "computer", "type": "console", "format": "output", "content": "ok"},
    ]

    def fresh_chat(**params):
        yield {"choices": [{"delta": {"content": "fresh"}}]}

    llm.completions = fresh_chat
    chunks = list(
        run_tool_calling_llm(
            llm, {"messages": [{"role": "user", "content": "never mind"}]}
        )
    )

    assert llm.interpreter._pending_tool_calls == []
    assert chunks == [{"type": "message", "content": "fresh"}]


def test_external_executor_continuation_keeps_queued_calls():
    """Appending tool output to the snapshot keeps siblings for the next turn."""
    llm = _make_llm()
    snapshot = [{"role": "user", "content": "go"}]
    llm.interpreter._pending_tool_calls = [
        {
            "id": "q",
            "name": "execute",
            "arguments": '{"language": "python", "code": "print(2)"}',
            "messages": snapshot,
        }
    ]
    llm.interpreter.messages = snapshot + [
        {"role": "assistant", "type": "code", "format": "python", "content": "1"},
        {"role": "computer", "type": "console", "format": "output", "content": "1"},
    ]

    def unwanted_chat(**params):
        raise AssertionError("queued continuation must not call the LLM")

    llm.completions = unwanted_chat
    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert any(c.get("type") == "code" for c in chunks)
    assert llm.interpreter._pending_tool_calls == []


def test_dynamic_system_rendering_does_not_clear_queued_calls():
    """A changed rendered system prompt is not a new user turn.

    System templates can render differently on every request (for example a
    timestamp), and that rendering is only in the request messages. Queue
    provenance snapshots the raw interpreter messages instead, so an
    unchanged raw user tail still replays the queued sibling rather than
    discarding it and requesting another completion.
    """
    llm = _make_llm()
    raw_messages = [{"role": "user", "content": "go"}]
    llm.interpreter.messages = raw_messages

    def first_chat(**params):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(
                                id="call_1",
                                function=SimpleNamespace(
                                    name="execute", arguments=""
                                ),
                            ),
                            SimpleNamespace(
                                id="call_2",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "print(2)"}',
                                ),
                            ),
                        ]
                    }
                }
            ]
        }

    llm.completions = first_chat
    list(
        run_tool_calling_llm(
            llm,
            {
                "messages": [
                    {"role": "system", "content": "rendered at t=1"},
                    dict(raw_messages[0]),
                ]
            },
        )
    )
    assert len(llm.interpreter._pending_tool_calls) == 1

    def unexpected_chat(**params):
        raise AssertionError("queued sibling should replay without a completion")
        yield  # pragma: no cover

    llm.completions = unexpected_chat
    chunks = list(
        run_tool_calling_llm(
            llm,
            {
                "messages": [
                    {"role": "system", "content": "rendered at t=2"},
                    dict(raw_messages[0]),
                ]
            },
        )
    )
    assert llm.interpreter._pending_tool_calls == []
    assert 'print(2)' in "".join(
        chunk["content"] for chunk in chunks if chunk["type"] == "code"
    )


def test_failed_stream_discards_response_local_queued_fragments():
    """A streaming failure must not publish partially received sibling calls.

    Extra calls are staged for the response and committed only after the
    stream completes. If the provider raises midway through a sibling call,
    the truncated fragment must not survive to replay and execute on the
    next turn.
    """
    llm = _make_llm()
    llm.interpreter.messages = [{"role": "user", "content": "go"}]
    second = '{"language": "shell", "code": "echo second > p2.txt"}'

    def failing_chat(**params):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(
                                id="call_1",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "print(1)"}',
                                ),
                            ),
                            SimpleNamespace(
                                id="call_2",
                                function=SimpleNamespace(
                                    name="execute", arguments=second[:20]
                                ),
                            ),
                        ]
                    }
                }
            ]
        }
        raise RuntimeError("provider dropped the connection")

    llm.completions = failing_chat
    with pytest.raises(RuntimeError, match="provider dropped the connection"):
        list(
            run_tool_calling_llm(
                llm, {"messages": [{"role": "user", "content": "go"}]}
            )
        )
    assert llm.interpreter._pending_tool_calls == []


def test_closed_stream_discards_response_local_queued_fragments():
    """Closing the response generator early must not publish queued fragments.

    A consumer that stops iterating mid-response closes the generator. The
    sibling call discovered in the chunks read so far must be discarded,
    matching the provider-error path.
    """
    llm = _make_llm()
    llm.interpreter.messages = [{"role": "user", "content": "go"}]

    def stream(**params):
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            SimpleNamespace(
                                id="call_1",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "print(1)"}',
                                ),
                            ),
                            SimpleNamespace(
                                id="call_2",
                                function=SimpleNamespace(
                                    name="execute",
                                    arguments='{"language": "python", "code": "print(2)"}',
                                ),
                            ),
                        ]
                    }
                }
            ]
        }
        yield {"choices": [{"delta": {"content": "never reached"}}]}

    llm.completions = stream
    generator = run_tool_calling_llm(
        llm, {"messages": [{"role": "user", "content": "go"}]}
    )
    next(generator)
    generator.close()
    assert llm.interpreter._pending_tool_calls == []


def test_unusable_tool_entry_keeps_text_and_reasoning():
    """Dropping an empty tool_calls payload keeps text and reasoning together.

    Rebuilding the delta as content-only lost reasoning_content when a provider
    sent assistant text, reasoning, and an empty function payload in one delta.
    """
    llm = _make_llm()

    def chat(**params):
        yield {
            "choices": [
                {
                    "delta": {
                        "content": "hello",
                        "reasoning_content": "thinking",
                        "tool_calls": [
                            SimpleNamespace(
                                function=SimpleNamespace(name=None, arguments=None)
                            )
                        ],
                    }
                }
            ]
        }

    llm.completions = chat
    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "hi"}]})
    )

    assert chunks == [
        {"type": "message", "content": "hello", "reasoning_content": "thinking"}
    ]
