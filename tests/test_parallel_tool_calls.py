"""Regression tests for parallel tool calls sharing one response (#415).

The tool-call pipeline executes a single call per turn. When a response
carries several tool_calls entries, the first runs immediately and the
rest wait on the interpreter, served one per later turn without spending
further LLM calls — instead of being silently dropped.
"""

import json
from types import SimpleNamespace

from interpreter.core.llm.run_tool_calling_llm import (
    _entry_has_function_name,
    _queued_call_owns_id,
    _queued_call_owns_index,
    run_tool_calling_llm,
)


def _tool_entry(call_id, code, index=None):
    function = SimpleNamespace(
        name="execute",
        arguments=json.dumps({"language": "python", "code": code}),
    )
    if index is None:
        return SimpleNamespace(id=call_id, function=function)
    return SimpleNamespace(id=call_id, index=index, function=function)


def _fake_llm(chunks):
    interpreter = SimpleNamespace(
        verbose=False,
        computer=SimpleNamespace(terminal=SimpleNamespace(languages=[])),
    )
    return SimpleNamespace(
        interpreter=interpreter,
        completions=lambda **kwargs: iter(chunks),
    )


def _code_contents(chunks):
    return "".join(
        chunk["content"] for chunk in chunks if chunk["type"] == "code"
    )


def test_parallel_tool_calls_first_runs_and_rest_queues():
    """The first entry of a two-call response runs; the second is queued."""
    first = _tool_entry("call_1", "print('one')")
    second = _tool_entry("call_2", "print('two')")
    llm = _fake_llm([{"choices": [{"delta": {"tool_calls": [first, second]}}]}])

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert "print('one')" in _code_contents(chunks)
    assert "print('two')" not in _code_contents(chunks)
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert queued[0]["id"] == "call_2"
    assert "print('two')" in queued[0]["arguments"]


def test_queued_tool_call_runs_without_new_llm_call():
    """A queued call is served next turn even if the LLM is unreachable."""
    llm = _fake_llm([{"choices": [{"delta": {"tool_calls": [
        _tool_entry("call_1", "print('one')"),
        _tool_entry("call_2", "print('two')"),
    ]}}]}])
    list(run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]}))

    def _unreachable(**kwargs):
        raise AssertionError("no LLM call should be made for queued work")

    llm.completions = _unreachable
    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert "print('two')" in _code_contents(chunks)
    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_id_only_primary_and_queued_sibling_claim_first_index():
    """An index-only tail goes to the queued id-only call, not the primary wildcard.

    Both calls open without indexes. The primary has no claimed index yet, so
    the old wildcard fallback sent the queued call's first index-bearing tail
    to the primary, leaving the queued call truncated. The queued id-only call
    must claim that first index before the primary wildcard applies.
    """
    full_one = json.dumps({"language": "python", "code": "print(1)"})
    full_two = json.dumps({"language": "python", "code": "print(2)"})
    first = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="execute", arguments=full_one),
    )
    second_open = SimpleNamespace(
        id="call_2",
        function=SimpleNamespace(name="execute", arguments=full_two[:20]),
    )
    second_tail = SimpleNamespace(
        index=1,
        function=SimpleNamespace(name=None, arguments=full_two[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first, second_open]}}]},
            {"choices": [{"delta": {"tool_calls": [second_tail]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print(1)"
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print(2)"


def test_primary_index_tracks_renumbered_id_fragment():
    """A primary fragment with a new index updates the stored primary index.

    A provider may renumber the primary call between chunks. Keeping the
    original index makes the next index-only continuation look unclaimed and
    routes it to the queue, truncating the primary call.
    """
    full = json.dumps({"language": "python", "code": "print(1)"})
    opening = SimpleNamespace(
        id="call_1",
        index=1,
        function=SimpleNamespace(name="execute", arguments=full[:20]),
    )
    renumbered = SimpleNamespace(
        id="call_1",
        index=0,
        function=SimpleNamespace(name="execute", arguments=full[20:40]),
    )
    tail = SimpleNamespace(
        index=0,
        function=SimpleNamespace(name=None, arguments=full[40:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [opening]}}]},
            {"choices": [{"delta": {"tool_calls": [renumbered]}}]},
            {"choices": [{"delta": {"tool_calls": [tail]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print(1)"
    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_unclaimed_index_only_tail_routes_to_primary():
    """An unclaimed index-only tail continues the primary despite a stale index.

    With no queued call owning the tail's index, a bare continuation belongs
    to the primary even when the provider changed its index.
    """
    full = json.dumps({"language": "python", "code": "print(1)"})
    opening = SimpleNamespace(
        id="call_1",
        index=1,
        function=SimpleNamespace(name="execute", arguments=full[:20]),
    )
    tail = SimpleNamespace(
        index=0,
        function=SimpleNamespace(name=None, arguments=full[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [opening]}}]},
            {"choices": [{"delta": {"tool_calls": [tail]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print(1)"
    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_named_index_only_sibling_stays_queued():
    """An id-less entry that names its function is a sibling, not a continuation.

    Routing an unclaimed index-only fragment to the primary must not absorb a
    named sibling call that happens to carry an index.
    """
    second = SimpleNamespace(
        index=1,
        function=SimpleNamespace(
            name="execute",
            arguments=json.dumps({"language": "python", "code": "print(2)"}),
        ),
    )
    llm = _fake_llm(
        [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [_tool_entry("call_1", "print(1)", index=0)]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {"tool_calls": [second]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print(1)"
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print(2)"


def test_single_tool_call_leaves_no_queue():
    """Ordinary single-call responses behave exactly as before."""
    llm = _fake_llm([{"choices": [{"delta": {"tool_calls": [
        _tool_entry("call_1", "print('one')"),
    ]}}]}])

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert "print('one')" in _code_contents(chunks)
    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_streamed_entries_in_separate_chunks_queue_by_id():
    """One entry per chunk (the streaming shape) still queues extras.

    The first id seen becomes the primary call; later ids wait, even when
    each arrives in its own chunk with no shared delta.
    """
    first = _tool_entry("call_1", "print('one')", index=0)
    second = _tool_entry("call_2", "print('two')", index=1)
    llm = _fake_llm([
        {"choices": [{"delta": {"tool_calls": [first]}}]},
        {"choices": [{"delta": {"tool_calls": [second]}}]},
    ])

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert "print('one')" in _code_contents(chunks)
    assert "print('two')" not in _code_contents(chunks)
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert "print('two')" in queued[0]["arguments"]


def test_streamed_fragments_concatenate_before_queueing():
    """A queued call split across chunks arrives whole.

    Continuation chunks carry no id, only the index: fragments sharing it
    concatenate into one queued call instead of queuing twice.
    """
    full = json.dumps({"language": "python", "code": "print('two')"})
    head = SimpleNamespace(
        id="call_2",
        index=1,
        function=SimpleNamespace(name="execute", arguments=full[:20]),
    )
    tail = SimpleNamespace(
        index=1,
        function=SimpleNamespace(name="execute", arguments=full[20:]),
    )
    llm = _fake_llm([
        {"choices": [{"delta": {"tool_calls": [
            _tool_entry("call_1", "print('one')", index=0)
        ]}}]},
        {"choices": [{"delta": {"tool_calls": [head]}}]},
        {"choices": [{"delta": {"tool_calls": [tail]}}]},
    ])

    list(run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]}))

    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print('two')"


def test_index_only_continuation_merges_into_id_only_opening():
    """An index arriving on a later fragment must not queue a second call.

    Some providers put the id on the opening delta and only add the index with
    the first arguments fragment. A per-chunk key sees "call_1" and then
    ("index", 0), which used to queue the continuation as a nameless call and
    leave the executed call's arguments truncated.
    """
    full = json.dumps({"language": "python", "code": "print('one')"})
    opening = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="execute", arguments=full[:20]),
    )
    continuation = SimpleNamespace(
        index=0,
        function=SimpleNamespace(name=None, arguments=full[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [opening]}}]},
            {"choices": [{"delta": {"tool_calls": [continuation]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []
    assert _code_contents(chunks) == "print('one')"


def test_empty_extra_entry_is_not_queued():
    """A function-less entry before the primary call must not become a queued call."""
    empty = SimpleNamespace(function=SimpleNamespace(name=None, arguments=None))
    valid = _tool_entry("call_1", "print('one')")
    llm = _fake_llm([{"choices": [{"delta": {"tool_calls": [empty, valid]}}]}])

    list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_id_only_queued_call_absorbs_index_only_continuation():
    """A second call that opens with an id and no index still queues whole."""
    full_one = json.dumps({"language": "python", "code": "print('one')"})
    full_two = json.dumps({"language": "python", "code": "print('two')"})
    first = SimpleNamespace(
        id="call_1",
        index=0,
        function=SimpleNamespace(name="execute", arguments=full_one[:20]),
    )
    primary_tail = SimpleNamespace(
        index=0,
        function=SimpleNamespace(name=None, arguments=full_one[20:]),
    )
    second_open = SimpleNamespace(
        id="call_2",
        function=SimpleNamespace(name="execute", arguments=full_two[:20]),
    )
    second_tail = SimpleNamespace(
        index=1,
        function=SimpleNamespace(name=None, arguments=full_two[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first, second_open]}}]},
            {
                "choices": [
                    {"delta": {"tool_calls": [primary_tail, second_tail]}}
                ]
            },
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert "print('one')" in _code_contents(chunks)
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert queued[0]["name"] == "execute"
    assert json.loads(queued[0]["arguments"])["code"] == "print('two')"


def test_queued_calls_with_distinct_ids_do_not_merge_by_index():
    """Two extra calls that share a stamped index but have different ids stay separate."""
    first = _tool_entry("call_1", "print('one')", index=0)
    second = _tool_entry("call_2", "print('two')", index=0)
    third = _tool_entry("call_3", "print('three')", index=0)
    llm = _fake_llm(
        [{"choices": [{"delta": {"tool_calls": [first, second, third]}}]}]
    )

    list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 2
    assert sorted(json.loads(q["arguments"])["code"] for q in queued) == [
        "print('three')",
        "print('two')",
    ]


def test_identityless_fragment_attaches_to_the_latest_queued_call():
    """A fragment with no id or index continues the most recently queued call."""
    full = json.dumps({"language": "python", "code": "print('two')"})
    first = _tool_entry("call_1", "print('one')", index=0)
    second = SimpleNamespace(
        id="call_2",
        index=1,
        function=SimpleNamespace(name="execute", arguments=full[:20]),
    )
    primary_tail = SimpleNamespace(
        id="call_1", function=SimpleNamespace(name=None, arguments="")
    )
    tail = SimpleNamespace(
        function=SimpleNamespace(name=None, arguments=full[20:])
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first, second]}}]},
            {"choices": [{"delta": {"tool_calls": [primary_tail, tail]}}]},
        ]
    )

    list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print('two')"


def test_queued_call_absorbs_a_late_id_and_name():
    """A queued call opened without an id accepts the id and name from a later fragment."""
    full = json.dumps({"language": "python", "code": "print('two')"})
    first = _tool_entry("call_1", "print('one')", index=0)
    partial = SimpleNamespace(
        index=1,
        function=SimpleNamespace(name=None, arguments=full[:20]),
    )
    complete = SimpleNamespace(
        id="call_2",
        index=1,
        function=SimpleNamespace(name="execute", arguments=full[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first, partial]}}]},
            {"choices": [{"delta": {"tool_calls": [complete]}}]},
        ]
    )

    list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert queued[0]["name"] == "execute"
    assert queued[0]["ids"] == ["call_2"]
    assert json.loads(queued[0]["arguments"])["code"] == "print('two')"


def test_empty_function_entry_does_not_reserve_the_primary_call():
    """An entry with no usable function content leaves the primary slot open.

    Providers stream a call's identity before its arguments, so the first
    chunk can carry an entry whose function is present but empty. Selecting
    it would reserve the primary call; a call completed in the next chunk
    then looks parallel, is queued, and — because no code was produced this
    turn — never runs. The open slot must instead be filled by the first
    entry that carries usable function content.
    """
    empty = SimpleNamespace(
        id="call_1",
        index=0,
        function=SimpleNamespace(name=None, arguments=""),
    )
    complete = _tool_entry("call_2", "print('two')", index=1)
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [empty]}}]},
            {"choices": [{"delta": {"tool_calls": [complete]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert "print('two')" in _code_contents(chunks)
    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_index_only_fragment_continues_the_queued_call_not_the_primary():
    """A queued call keeps an index-only fragment even when it shares the index.

    Two calls can carry distinct ids but the same provider-restamped index.
    When the queued call's continuation arrives without an id, its index
    still names the queued call; falling back to the primary call's index
    would corrupt the primary's arguments and leave the queued call
    truncated.
    """
    one = json.dumps({"language": "python", "code": "print('one')"})
    two = json.dumps({"language": "python", "code": "print(2)"})
    first = SimpleNamespace(
        id="call_1",
        index=0,
        function=SimpleNamespace(name="execute", arguments=one),
    )
    second_open = SimpleNamespace(
        id="call_2",
        index=0,
        function=SimpleNamespace(name="execute", arguments=two[:20]),
    )
    second_tail = SimpleNamespace(
        index=0,
        function=SimpleNamespace(name=None, arguments=two[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first, second_open]}}]},
            {"choices": [{"delta": {"tool_calls": [second_tail]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print('one')"
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print(2)"


def test_late_id_owned_by_queued_call_continues_that_call():
    """A late id already owned by a queued call must not be adopted by the primary.

    The primary opened without an id and shares index 0 with a queued call
    that has an explicit id. When that id arrives on a later fragment, it
    continues the queued call; assigning it to the primary would corrupt the
    primary's arguments and leave the queued call truncated.
    """
    two = json.dumps({"language": "python", "code": "print(2)"})
    first = _tool_entry(None, "print(1)", index=0)
    second_open = SimpleNamespace(
        id="call_2",
        index=0,
        function=SimpleNamespace(name="execute", arguments=two[:20]),
    )
    second_tail = SimpleNamespace(
        id="call_2",
        index=0,
        function=SimpleNamespace(name=None, arguments=two[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first, second_open]}}]},
            {"choices": [{"delta": {"tool_calls": [second_tail]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print(1)"
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print(2)"


def test_singleton_identityless_tail_completes_the_queued_call():
    """A lone identity-less tail continues the queued call, not the primary.

    The same fragment completes the queued call when it shares a chunk with
    an empty primary entry; chunk shape must not change ownership once a
    parallel call is waiting.
    """
    two = json.dumps({"language": "python", "code": "print(2)"})
    first = _tool_entry("call_1", "print(1)", index=0)
    second_open = SimpleNamespace(
        id="call_2",
        index=0,
        function=SimpleNamespace(name="execute", arguments=two[:20]),
    )
    singleton_tail = SimpleNamespace(
        function=SimpleNamespace(name=None, arguments=two[20:])
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first, second_open]}}]},
            {"choices": [{"delta": {"tool_calls": [singleton_tail]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print(1)"
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print(2)"


def test_identityless_named_siblings_queue_as_separate_calls():
    """Identity-less entries that name their function are separate calls.

    With neither an id nor an index, positional keys still distinguish
    sibling calls in one chunk. Only a nameless fragment may continue the
    most recently queued call; a named sibling must start its own queued
    call instead of having its arguments appended to the previous one.
    """
    entries = [
        SimpleNamespace(
            function=SimpleNamespace(
                name="execute",
                arguments=json.dumps(
                    {"language": "python", "code": "print('one')"}
                ),
            )
        ),
        SimpleNamespace(
            function=SimpleNamespace(
                name="execute",
                arguments=json.dumps(
                    {"language": "python", "code": "print('two')"}
                ),
            )
        ),
        SimpleNamespace(
            function=SimpleNamespace(
                name="execute",
                arguments=json.dumps(
                    {"language": "python", "code": "print('three')"}
                ),
            )
        ),
    ]
    llm = _fake_llm([{"choices": [{"delta": {"tool_calls": entries}}]}])

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print('one')"
    queued = llm.interpreter._pending_tool_calls
    assert [json.loads(call["arguments"])["code"] for call in queued] == [
        "print('two')",
        "print('three')",
    ]


def test_empty_identity_bearing_sibling_keeps_its_continuation():
    """An empty indexed sibling placeholder captures its later complete fragment."""
    first = _tool_entry("call_1", "print('one')", index=0)
    empty = SimpleNamespace(
        id="call_2",
        index=1,
        function=SimpleNamespace(name=None, arguments=None),
    )
    full = json.dumps({"language": "python", "code": "print('two')"})
    nameless_args = SimpleNamespace(
        index=1,
        function=SimpleNamespace(name=None, arguments=full[:20]),
    )
    named_tail = SimpleNamespace(
        id="call_2",
        index=1,
        function=SimpleNamespace(name="execute", arguments=full[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first, empty]}}]},
            {"choices": [{"delta": {"tool_calls": [nameless_args]}}]},
            {"choices": [{"delta": {"tool_calls": [named_tail]}}]},
        ]
    )
    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print('one')"
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print('two')"


def test_replacement_history_drops_queue_even_ending_in_computer_output():
    """A different history with no user tail is not a continuation."""
    llm = _fake_llm([{"choices": [{"delta": {}, "finish_reason": "stop"}]}])
    llm.interpreter.messages = [{"role": "computer", "content": "other"}]
    llm.interpreter._pending_tool_calls = [
        {
            "id": "call_2",
            "name": "execute",
            "arguments": "{}",
            "messages": [{"role": "user", "content": "old"}],
        }
    ]
    list(
        run_tool_calling_llm(
            llm, {"messages": [{"role": "computer", "content": "other"}]}
        )
    )
    assert llm.interpreter._pending_tool_calls == []


def test_reset_during_stream_does_not_repopulate_pending_calls():
    """A reset owns the new queue; the old response cannot publish into it."""
    llm = _fake_llm([])

    def stream(**kwargs):
        yield {"choices": [{"delta": {"tool_calls": [_tool_entry("call_1", "x"), _tool_entry("call_2", "y")]}}]}
        llm.interpreter.reset()

    llm.interpreter.reset = lambda: setattr(
        llm.interpreter, "_pending_tool_calls", []
    )
    llm.completions = stream
    list(
        run_tool_calling_llm(
            llm, {"messages": [{"role": "user", "content": "go"}]}
        )
    )
    assert llm.interpreter._pending_tool_calls == []


def test_length_truncation_publishes_only_complete_queued_siblings():
    """Incomplete JSON arguments from a truncated stream are not replayed."""
    complete = _tool_entry("call_2", "print('two')")
    incomplete = SimpleNamespace(
        id="call_3",
        function=SimpleNamespace(name="execute", arguments='{"language": "python"'),
    )
    llm = _fake_llm(
        [{"choices": [{"delta": {"tool_calls": [_tool_entry("call_1", "one"), complete, incomplete]}, "finish_reason": "length"}]}]
    )
    list(run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]}))
    queued = llm.interpreter._pending_tool_calls
    assert [json.loads(call["arguments"])["code"] for call in queued] == ["print('two')"]


def test_lone_identityless_named_sibling_queues_separately():
    """A lone identity-less entry that names its function is a sibling call.

    With nothing queued it used to fall back to the primary call, appending
    its name and arguments onto the primary's function call.
    """
    first = _tool_entry("call_1", "print('one')", index=0)
    sibling = SimpleNamespace(
        function=SimpleNamespace(
            name="execute",
            arguments=json.dumps(
                {"language": "python", "code": "print('two')"}
            ),
        )
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first]}}]},
            {"choices": [{"delta": {"tool_calls": [sibling]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print('one')"
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print('two')"


def test_sibling_tail_in_same_delta_stays_with_sibling():
    """A sibling's opening records its index before its tail in the same delta.

    Otherwise the nameless index-only tail looks unclaimed and merges into the
    primary call's arguments.
    """
    full_two = json.dumps({"language": "python", "code": "print(2)"})
    first = _tool_entry("call_1", "print(1)", index=0)
    sibling_open = SimpleNamespace(
        id="call_2",
        index=1,
        function=SimpleNamespace(name="execute", arguments=full_two[:20]),
    )
    sibling_tail = SimpleNamespace(
        index=1,
        function=SimpleNamespace(name=None, arguments=full_two[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first]}}]},
            {
                "choices": [
                    {"delta": {"tool_calls": [sibling_open, sibling_tail]}}
                ]
            },
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print(1)"
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert json.loads(queued[0]["arguments"])["code"] == "print(2)"


def test_unmarked_incomplete_execute_sibling_is_not_queued():
    """Complete JSON is required even when the provider sends no length marker.

    A normal stop after an incomplete execute prefix used to publish the
    sibling, and parse_partial_json then closed it into executable code.
    """
    first = _tool_entry("call_1", "print('one')")
    incomplete = SimpleNamespace(
        id="call_2",
        function=SimpleNamespace(
            name="execute", arguments='{"language": "python", "code": "print(2)'
        ),
    )
    llm = _fake_llm(
        [
            {
                "choices": [
                    {
                        "delta": {"tool_calls": [first, incomplete]},
                        "finish_reason": "stop",
                    }
                ]
            }
        ]
    )

    list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_unmarked_raw_code_sibling_still_queues():
    """A raw-code tool name carries source text, not JSON, and still queues."""
    first = _tool_entry("call_1", "print('one')")
    raw = SimpleNamespace(
        id="call_2",
        function=SimpleNamespace(name="python", arguments="print('two')"),
    )
    llm = _fake_llm(
        [
            {
                "choices": [
                    {
                        "delta": {"tool_calls": [first, raw]},
                        "finish_reason": "stop",
                    }
                ]
            }
        ]
    )

    list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert queued[0]["name"] == "python"
    assert queued[0]["arguments"] == "print('two')"


def test_primary_call_absorbs_a_late_id():
    """A running call opened without an id accepts the id from a later fragment.

    The first fragment can open the call with only a function name; a later
    fragment supplies the provider id without starting a queued sibling.
    """
    full = json.dumps({"language": "python", "code": "print('one')"})
    opening = SimpleNamespace(
        function=SimpleNamespace(name="execute", arguments=full[:20])
    )
    tail = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name=None, arguments=full[20:]),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [opening]}}]},
            {"choices": [{"delta": {"tool_calls": [tail]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks) == "print('one')"
    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_repeated_empty_sibling_placeholder_is_not_queued():
    """Duplicate empty sibling fragments stay placeholders and are not published.

    A provider can repeat an empty id/index entry before sending its content.
    The repeated empty entry attaches to the existing placeholder, and an
    unfinished placeholder must not be queued as an executable call.
    """
    first = _tool_entry("call_1", "print('one')", index=0)
    empty = SimpleNamespace(
        id="call_2",
        index=1,
        function=SimpleNamespace(name=None, arguments=None),
    )
    llm = _fake_llm(
        [
            {"choices": [{"delta": {"tool_calls": [first, empty]}}]},
            {"choices": [{"delta": {"tool_calls": [empty]}}]},
        ]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks) == "print('one')"
    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_queue_routing_helpers_default_to_the_interpreter_queue():
    """Routing helpers read the interpreter queue when no queue is passed.

    The id/index ownership checks and missing-function guard are used while
    routing a later fragment; their default lookup must see a queue stored on
    the interpreter, and an entry without a function must not look named.
    """
    llm = _fake_llm([])
    llm.interpreter._pending_tool_calls = [{"ids": ["call_2"], "index": 1}]

    assert _queued_call_owns_index(llm, 1) is True
    assert _queued_call_owns_index(llm, 0) is False
    assert _queued_call_owns_id(llm, "call_2") is True
    assert _queued_call_owns_id(llm, "call_1") is False
    assert _entry_has_function_name(SimpleNamespace(function=None)) is False


def test_replayed_queue_skips_placeholder_entries_when_stamping():
    """A placeholder left in a queued list keeps its shape during stamping.

    The completion stamps review and message metadata on remaining queued
    calls, but a placeholder is not executable and must be left untouched
    rather than treated as a real call.
    """
    messages = [{"role": "user", "content": "go"}]
    valid = {
        "id": "call_2",
        "name": "execute",
        "arguments": json.dumps({"language": "python", "code": "print('two')"}),
        "messages": messages,
    }
    placeholder = {
        "id": "call_3",
        "ids": ["call_3"],
        "index": 2,
        "name": None,
        "arguments": "",
        "placeholder": True,
    }
    llm = _fake_llm([])
    llm.interpreter.messages = messages
    llm.interpreter._pending_tool_calls = [valid, placeholder]

    chunks = list(
        run_tool_calling_llm(llm, {"messages": messages})
    )

    assert "print('two')" in _code_contents(chunks)
    assert llm.interpreter._pending_tool_calls == [placeholder]


def test_primary_fragments_in_same_opening_delta_are_merged():
    """All fragments of the primary call in its opening delta run together.

    Only the first primary fragment used to be merged; a same-call continuation
    in the same delta was queued as an extra sibling, truncating the run and
    leaving a duplicate call behind.
    """
    full = json.dumps({"language": "python", "code": "print('merged')"})
    opening = SimpleNamespace(
        id="call_1",
        index=0,
        function=SimpleNamespace(name="execute", arguments=full[:20]),
    )
    continuation = SimpleNamespace(
        index=0,
        function=SimpleNamespace(name=None, arguments=full[20:]),
    )
    llm = _fake_llm(
        [{"choices": [{"delta": {"tool_calls": [opening, continuation]}}]}]
    )

    chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(chunks).strip() == "print('merged')"
    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_mixed_stale_and_fresh_queued_batches_filter_individually():
    """An obsolete first entry must not discard a newer valid queued sibling."""
    stale_messages = [{"role": "user", "content": "old"}]
    fresh_messages = [{"role": "user", "content": "new"}]
    llm = _fake_llm([{"choices": [{"delta": {"content": "fresh reply"}}]}])
    llm.interpreter.messages = fresh_messages
    llm.interpreter._pending_tool_calls = [
        {
            "id": "stale",
            "name": "execute",
            "arguments": json.dumps(
                {"language": "python", "code": "print('old')"}
            ),
            "messages": stale_messages,
        },
        {
            "id": "fresh",
            "name": "execute",
            "arguments": json.dumps(
                {"language": "python", "code": "print('fresh')"}
            ),
            "messages": fresh_messages,
        },
    ]

    chunks = list(
        run_tool_calling_llm(llm, {"messages": fresh_messages})
    )

    assert _code_contents(chunks).strip() == "print('fresh')"
    assert llm.interpreter._pending_tool_calls == []


def test_length_truncated_raw_code_json_like_sibling_is_not_queued():
    """A truncated raw-code call is invalid even when its text parses as JSON."""
    first = _tool_entry("call_1", "print('one')")
    raw = SimpleNamespace(
        id="call_2",
        function=SimpleNamespace(name="python", arguments="[]"),
    )
    llm = _fake_llm(
        [
            {
                "choices": [
                    {
                        "delta": {"tool_calls": [first, raw]},
                        "finish_reason": "length",
                    }
                ]
            }
        ]
    )

    list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert getattr(llm.interpreter, "_pending_tool_calls", []) == []


def test_scalar_sibling_is_dropped_and_double_escaped_sibling_replays():
    """Queued execute arguments need the expected shape, not merely valid JSON."""
    first = _tool_entry("call_1", "print('one')")
    scalar = SimpleNamespace(
        id="call_2",
        function=SimpleNamespace(name="execute", arguments="1"),
    )
    doubled = SimpleNamespace(
        id="call_3",
        function=SimpleNamespace(
            name="execute",
            arguments='{"code": "print(\'two\')", "\\"language\\"": "\\"python\\""}',
        ),
    )
    llm = _fake_llm(
        [
            {
                "choices": [
                    {
                        "delta": {"tool_calls": [first, scalar, doubled]},
                        "finish_reason": "stop",
                    }
                ]
            }
        ]
    )

    first_chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(first_chunks).strip() == "print('one')"
    queued = llm.interpreter._pending_tool_calls
    assert len(queued) == 1
    assert queued[0]["id"] == "call_3"

    replay_chunks = list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    assert _code_contents(replay_chunks).strip() == "print('two')"
    assert llm.interpreter._pending_tool_calls == []


def test_in_place_history_mutation_invalidates_queued_call_snapshot():
    """Mutating a message dict after queueing must not make stale calls match."""
    llm = _fake_llm(
        [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                _tool_entry("call_1", "print('one')"),
                                _tool_entry("call_2", "print('two')"),
                            ]
                        }
                    }
                ]
            }
        ]
    )
    snapshot = [{"role": "user", "content": "go"}]
    llm.interpreter.messages = snapshot
    list(
        run_tool_calling_llm(llm, {"messages": [{"role": "user", "content": "go"}]})
    )

    queued = llm.interpreter._pending_tool_calls
    assert queued[0]["messages"] == snapshot

    snapshot[0]["content"] = "different"
    snapshot.extend(
        [
            {
                "role": "assistant",
                "type": "code",
                "format": "python",
                "content": "print('one')",
            },
            {
                "role": "computer",
                "type": "console",
                "format": "output",
                "content": "one",
            },
        ]
    )
    llm.completions = lambda **kwargs: iter(
        [{"choices": [{"delta": {"content": "fresh reply"}}]}]
    )

    chunks = list(run_tool_calling_llm(llm, {"messages": snapshot}))

    assert _code_contents(chunks) == ""
    assert {"type": "message", "content": "fresh reply"} in chunks
    assert llm.interpreter._pending_tool_calls == []
