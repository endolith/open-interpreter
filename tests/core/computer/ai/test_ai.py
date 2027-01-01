"""Characterization tests for ``computer.ai`` chat helpers.

LLM calls are mocked; no real model or API is touched. ``split_into_chunks``
and ``chunk_responses`` are covered by ``test_ai_helpers.py`` (the pre-existing
tests on main).
"""

from types import SimpleNamespace
import pytest
from unittest import mock

from interpreter.core.computer.ai import ai as ai_mod
from interpreter.core.computer.ai.ai import Ai, fast_llm


def _query_computer():
    """Build a minimal computer whose interpreter can render message templates."""
    computer = SimpleNamespace(
        save_skills=True,
        run=mock.Mock(return_value=[{"format": "output", "content": "rendered"}]),
    )
    interpreter = SimpleNamespace(
        llm=SimpleNamespace(model="gpt-4"),
        computer=computer,
        verbose=False,
    )
    computer.interpreter = interpreter
    return computer


def test_fast_llm_uses_an_independent_transcript_without_swapping_state():
    """fast_llm() sends a local transcript to llm.run() and leaves chat state alone."""
    seen = {}

    def run(messages):
        seen["messages"] = messages
        seen["state_during_run"] = (
            interpreter.messages,
            interpreter.system_message,
        )
        yield {"type": "message", "content": "ans"}
        seen["state_while_consumed"] = (
            interpreter.messages,
            interpreter.system_message,
        )
        yield {"type": "message", "content": "wer"}

    interpreter = SimpleNamespace(messages=["old"], system_message="old_sys")
    llm = SimpleNamespace(interpreter=interpreter, run=run)

    result = fast_llm(llm, "sys", "user")

    assert result == "answer"
    assert seen["messages"] == [
        {"role": "system", "type": "message", "content": "sys"},
        {"role": "user", "type": "message", "content": "user"},
    ]
    assert seen["state_during_run"] == (["old"], "old_sys")
    assert seen["state_while_consumed"] == (["old"], "old_sys")
    assert interpreter.messages == ["old"]
    assert interpreter.system_message == "old_sys"


def test_query_map_chunks_queries_each_chunk():
    """query_map_chunks() runs fast_llm over every chunk and returns the
    responses in the order the chunks were given."""
    llm = SimpleNamespace()

    def fake_fast_llm(llm, query, chunk):
        return f"response:{chunk}"

    with mock.patch.object(ai_mod, "fast_llm", side_effect=fake_fast_llm) as fast:
        responses = ai_mod.query_map_chunks(["a", "b"], llm, "q")

    assert responses == ["response:a", "response:b"]
    fast.assert_any_call(llm, "q", "a")
    fast.assert_any_call(llm, "q", "b")


def test_ai_chat_concatenates_llm_output():
    """Ai.chat() sends a system + user message to llm.run and concatenates the
    content chunks."""
    computer = SimpleNamespace(
        interpreter=SimpleNamespace(
            llm=SimpleNamespace(
                run=mock.Mock(return_value=[{"content": "hello"}, {"content": " world"}])
            )
        )
    )
    ai = Ai(computer)

    result = ai.chat("hi")

    assert result == "hello world"
    messages = computer.interpreter.llm.run.call_args[0][0]
    assert messages == [
        {
            "role": "system",
            "type": "message",
            "content": "You are a helpful AI assistant.",
        },
        {"role": "user", "type": "message", "content": "hi"},
    ]


def test_ai_chat_does_not_expose_auxiliary_conversion():
    """Ai.chat() always uses ordinary conversion and does not accept caller policy flags."""
    computer = SimpleNamespace(
        interpreter=SimpleNamespace(
            llm=SimpleNamespace(run=mock.Mock(return_value=[]))
        )
    )
    ai = Ai(computer)

    ai.chat("ping")

    assert computer.interpreter.llm.run.call_args.kwargs == {}
    with pytest.raises(TypeError):
        ai.chat("ping", auxiliary_title_request=True)


@pytest.mark.parametrize("auxiliary_title_request", [False, True])
def test_ai_warm_up_ollama_sends_fixed_ping_with_cap(auxiliary_title_request):
    """The internal warm-up shifts fixed ping text and caps output without public options."""
    computer = SimpleNamespace(
        interpreter=SimpleNamespace(
            llm=SimpleNamespace(run=mock.Mock(return_value=[{"content": "ok"}]))
        )
    )
    ai = Ai(computer)

    assert ai._warm_up_ollama(auxiliary_title_request=auxiliary_title_request) == "ok"

    messages = computer.interpreter.llm.run.call_args[0][0]
    assert messages == [
        {
            "role": "system",
            "type": "message",
            "content": "You are a helpful AI assistant.",
        },
        {"role": "user", "type": "message", "content": "ping"},
    ]
    assert computer.interpreter.llm.run.call_args.kwargs == {"max_tokens": 1}


def test_ai_chat_appends_image_message_for_base64():
    """Ai.chat(base64=...) adds an image message after the user message."""
    computer = SimpleNamespace(
        interpreter=SimpleNamespace(
            llm=SimpleNamespace(run=mock.Mock(return_value=[]))
        )
    )
    ai = Ai(computer)

    ai.chat("hi", base64="abc123")

    messages = computer.interpreter.llm.run.call_args[0][0]
    assert messages == [
        {
            "role": "system",
            "type": "message",
            "content": "You are a helpful AI assistant.",
        },
        {"role": "user", "type": "message", "content": "hi"},
        {"role": "user", "type": "image", "format": "base64", "content": "abc123"},
    ]


def test_query_reduce_chunks_collapses_many_responses_to_one():
    """Many responses collapse to one (fixed in #300; was xfailed for #389)."""
    """The reduce loop folds many responses into one summary.

    Intended behaviour, currently impossible: `responses` is read by
    `while len(responses) > 1` and never written, so the condition cannot change.
    See #389. The stub raises after a few rounds so a broken loop fails instead of
    hanging the suite, which is the whole failure mode.
    """
    from interpreter.core.computer.ai.ai import query_reduce_chunks

    rounds = []

    def fake_chunk_responses(responses, chunk_size, llm):
        rounds.append(list(responses))
        if len(rounds) > 3:
            raise AssertionError("reduce loop did not terminate")
        return ["joined"]

    llm = mock.Mock()
    with mock.patch(
        "interpreter.core.computer.ai.ai.chunk_responses",
        side_effect=fake_chunk_responses,
    ):
        with mock.patch(
            "interpreter.core.computer.ai.ai.fast_llm", return_value="the summary"
        ):
            result = query_reduce_chunks(["a", "b", "c"], llm, 10, "summarise")

    assert result == "the summary"
    assert rounds == [["a", "b", "c"]]


def test_query_reduce_chunks_returns_a_single_response_unchanged():
    """A single response comes back unchanged (fixed in #300; was xfailed for #389)."""
    """One response is already a summary and should come back untouched.

    Currently raises UnboundLocalError, because `return summaries[0]` reads a
    name only assigned inside the loop. See #389.
    """
    from interpreter.core.computer.ai.ai import query_reduce_chunks

    llm = mock.Mock()
    result = query_reduce_chunks(["only"], llm, 10, "summarise")

    assert result == "only"


def _bounded_fast_llm(calls, limit=3, result="s"):
    """A fast_llm stub that records its calls then raises to break the loop.

    `query_reduce_chunks` never shrinks `responses` (#389), so any test that
    exercises one iteration will otherwise loop forever. Raising out of the stub
    is the only way to observe a single iteration without a timeout.
    """

    def _inner(llm, query, chunk):
        calls.append((llm, query, chunk))
        if len(calls) >= limit:
            raise RuntimeError("stop: loop is unbounded")
        return result

    return _inner


def test_query_reduce_chunks_summarises_each_chunk_separately():
    """Every chunk the chunker produces gets its own summary call.

    The reduction is parallel-per-chunk, so dropping one loses content that was
    present in the input.
    """
    from interpreter.core.computer.ai.ai import query_reduce_chunks

    calls = []
    llm = mock.Mock()
    with mock.patch(
        "interpreter.core.computer.ai.ai.chunk_responses", return_value=["one", "two"]
    ):
        with mock.patch(
            "interpreter.core.computer.ai.ai.fast_llm",
            side_effect=_bounded_fast_llm(calls, limit=2),
        ):
            with pytest.raises(RuntimeError):
                query_reduce_chunks(["a", "b"], llm, 10, "summarise")

    # Order-insensitive on purpose. `query_reduce_chunks` submits through
    # ThreadPoolExecutor.map, which orders the *results* but not the workers'
    # execution: the thread handling "two" can append before the one handling
    # "one". What matters is that each chunk got its own call, not when.
    assert sorted(c[2] for c in calls) == ["one", "two"]


def test_query_reduce_chunks_passes_the_query_to_every_summary():
    """The query is forwarded to each fast_llm call unchanged.

    The summary prompt is the caller's only way to steer the reduction, so a
    dropped or reordered argument silently produces unrelated summaries.
    """
    from interpreter.core.computer.ai.ai import query_reduce_chunks

    calls = []
    llm = mock.Mock()
    with mock.patch(
        "interpreter.core.computer.ai.ai.chunk_responses", return_value=["one", "two"]
    ):
        with mock.patch(
            "interpreter.core.computer.ai.ai.fast_llm",
            side_effect=_bounded_fast_llm(calls, limit=2),
        ):
            with pytest.raises(RuntimeError):
                query_reduce_chunks(["a", "b"], llm, 42, "what happened?")

    assert len(calls) == 2
    for llm_arg, query, chunk in calls:
        assert llm_arg is llm
        assert query == "what happened?"
        assert chunk in ("one", "two")


def test_query_splits_then_maps_then_reduces():
    """query() runs the map-then-reduce pipeline in order.

    Each stage is a separate unit that can fail on its own: if the split produces
    no chunks, the map never runs; if reduce is skipped, the raw per-chunk
    answers are returned as if they were a single answer.
    """
    computer = _query_computer()

    ai = Ai(computer)

    with mock.patch(
        "interpreter.core.computer.ai.ai.split_into_chunks", return_value=["c1", "c2"]
    ) as split:
        with mock.patch(
            "interpreter.core.computer.ai.ai.query_map_chunks", return_value=["r1", "r2"]
        ) as mapper:
            with mock.patch(
                "interpreter.core.computer.ai.ai.query_reduce_chunks", return_value="final"
            ) as reducer:
                result = ai.query("body", "my query")

    assert result == "final"
    # split_into_chunks is called positionally: (text, tokens, llm, overlap).
    assert split.call_args.args[1] == 2000
    assert split.call_args.args[3] == 50
    assert mapper.call_args.args[0] == ["c1", "c2"]
    assert reducer.call_args.args[0] == ["r1", "r2"]


def test_query_defaults_the_reduce_prompt_to_the_map_prompt():
    """With no custom reduce prompt, the same question is used for both stages.

    Reducing with a different question than was asked silently changes the
    answer, so the default is a real contract rather than a convenience.
    """
    computer = _query_computer()
    ai = Ai(computer)

    with mock.patch(
        "interpreter.core.computer.ai.ai.split_into_chunks", return_value=["c"]
    ):
        with mock.patch(
            "interpreter.core.computer.ai.ai.query_map_chunks", return_value=["r1", "r2"]
        ):
            with mock.patch(
                "interpreter.core.computer.ai.ai.query_reduce_chunks", return_value="final"
            ) as reducer:
                ai.query("body", "same question")

    # query_reduce_chunks(responses, llm, chunk_size, custom_reduce_query)
    assert reducer.call_args.args[3] == "same question"


def test_query_skips_distinct_reduce_template_for_single_response():
    """A single map result never renders or invokes a separate reduction prompt."""
    computer = _query_computer()
    ai = Ai(computer)

    with mock.patch(
        "interpreter.core.computer.ai.ai.split_into_chunks", return_value=["c"]
    ), mock.patch(
        "interpreter.core.computer.ai.ai.query_map_chunks", return_value=["only"]
    ), mock.patch(
        "interpreter.core.computer.ai.ai.query_reduce_chunks"
    ) as reducer:
        result = ai.query("body", "Map in {{'Spanish'}}", "Reduce in {{'French'}}")

    assert result == "only"
    reducer.assert_not_called()
    assert computer.run.call_count == 1


def test_summarize_uses_a_different_prompt_for_reducing_than_for_mapping():
    """summarize() maps with the summarisation prompt and reduces with a merge prompt.

    The two prompts are deliberately different: the second says to merge
    already-summarised texts. Passing the first to reduce would ask the model to
    re-summarise a summary.
    """
    computer = _query_computer()
    ai = Ai(computer)

    with mock.patch(
        "interpreter.core.computer.ai.ai.split_into_chunks", return_value=["c"]
    ):
        with mock.patch(
            "interpreter.core.computer.ai.ai.query_map_chunks", return_value=["r1", "r2"]
        ) as mapper:
            with mock.patch(
                "interpreter.core.computer.ai.ai.query_reduce_chunks", return_value="final"
            ) as reducer:
                ai.summarize("a long body")

    # query_map_chunks(chunks, llm, query) / query_reduce_chunks(resp, llm, size, reduce_query)
    map_prompt = mapper.call_args.args[2]
    reduce_prompt = reducer.call_args.args[3]
    assert map_prompt != reduce_prompt
    assert "summarize it into a concise abstract" in map_prompt
    assert "merging them into one unified" in reduce_prompt


def test_chat_accumulates_every_content_chunk():
    """chat() concatenates the content of each streamed chunk.

    The provider streams a reply in pieces; dropping any of them returns a
    truncated answer that looks like a complete one.
    """
    llm = mock.Mock()
    llm.run.return_value = [
        {"content": "Hello, "},
        {"type": "active_line"},
        {"content": "world"},
    ]
    computer = SimpleNamespace(interpreter=SimpleNamespace(llm=llm))
    ai = Ai(computer)

    assert ai.chat("hi") == "Hello, world"


def test_chat_sends_the_system_message_before_the_user_text():
    """The first message is the assistant persona, then the user's text."""
    llm = mock.Mock()
    llm.run.return_value = [{"content": "ok"}]
    computer = SimpleNamespace(interpreter=SimpleNamespace(llm=llm))
    ai = Ai(computer)

    ai.chat("remember this")

    messages = llm.run.call_args.args[0]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "You are a helpful AI assistant."
    assert messages[1] == {"role": "user", "type": "message", "content": "remember this"}


def test_chat_appends_a_base64_image_message():
    """A base64 image is added as its own message after the text."""
    llm = mock.Mock()
    llm.run.return_value = [{"content": "an image"}]
    computer = SimpleNamespace(interpreter=SimpleNamespace(llm=llm))
    ai = Ai(computer)

    ai.chat("what is this?", base64="QUJD")

    messages = llm.run.call_args.args[0]
    assert messages[-1] == {
        "role": "user",
        "type": "image",
        "format": "base64",
        "content": "QUJD",
    }


def test_chat_omits_the_image_message_without_base64():
    """No image message is added when base64 is absent or empty.

    An empty string is falsy, so passing "" must not produce an empty image
    message that the provider would reject.
    """
    llm = mock.Mock()
    llm.run.return_value = [{"content": "ok"}]
    computer = SimpleNamespace(interpreter=SimpleNamespace(llm=llm))
    ai = Ai(computer)

    ai.chat("hi", base64="")

    assert len(llm.run.call_args.args[0]) == 2
def test_query_reduce_chunks_returns_single_response_unchanged():
    """A single mapped response is returned as-is, with no reduce call.

    The while loop's body never runs for one response, so the old code fell
    through to a `summaries` that was never assigned and raised
    UnboundLocalError. Any text short enough to produce one chunk took this
    path, which made computer.ai.summarize() fail on short input (#209).
    """
    llm = SimpleNamespace()

    with mock.patch.object(ai_mod, "fast_llm") as fast:
        assert ai_mod.query_reduce_chunks(["only"], llm, 2000, "q") == "only"

    fast.assert_not_called()


def test_query_reduce_chunks_returns_none_for_no_responses():
    """No responses reduces to None rather than raising."""
    llm = SimpleNamespace()

    with mock.patch.object(ai_mod, "fast_llm") as fast:
        assert ai_mod.query_reduce_chunks([], llm, 2000, "q") is None

    fast.assert_not_called()


def test_query_reduce_chunks_reduces_until_one_response_remains():
    """Each pass feeds its summaries into the next, so the list converges to one.

    The old loop never reassigned `responses`, so `len(responses) > 1` stayed
    true forever and it made unbounded LLM calls for any input that mapped to
    two or more responses.
    """
    llm = SimpleNamespace()
    calls = []

    def fake_fast_llm(llm, query, chunk):
        calls.append(chunk)
        return f"summary({chunk})"

    def fake_chunk_responses(responses, tokens, llm):
        # Halve the list each pass by pairing neighbours.
        return [
            "+".join(responses[i : i + 2]) for i in range(0, len(responses), 2)
        ]

    with mock.patch.object(ai_mod, "fast_llm", side_effect=fake_fast_llm), \
         mock.patch.object(ai_mod, "chunk_responses", side_effect=fake_chunk_responses):
        result = ai_mod.query_reduce_chunks(["a", "b", "c", "d"], llm, 2000, "q")

    assert result == "summary(summary(a+b)+summary(c+d))"
    # First-pass summaries run in worker threads, so their order is not fixed.
    # The final reduction call always runs after the first pass completes.
    assert sorted(calls[:-1]) == ["a+b", "c+d"]
    assert calls[-1] == "summary(a+b)+summary(c+d)"


def test_query_reduce_chunks_stops_when_a_pass_makes_no_progress():
    """Responses that each fill a chunk alone are merged in one final call.

    chunk_responses keeps an oversized response as its own chunk, so a pass
    can return as many summaries as it was given. Without a guard that is an
    unbounded loop of paid LLM calls at constant length.
    """
    llm = SimpleNamespace()
    calls = []

    def fake_fast_llm(llm, query, chunk):
        calls.append(chunk)
        return "same-size-summary"

    with mock.patch.object(ai_mod, "fast_llm", side_effect=fake_fast_llm), \
         mock.patch.object(ai_mod, "chunk_responses", side_effect=lambda r, t, l: list(r)):
        result = ai_mod.query_reduce_chunks(["big1", "big2"], llm, 2000, "q")

    assert result == "same-size-summary"
    # One pass over both responses, then a single merge of what was left.
    # First-pass order is not fixed (worker threads); the merge runs last.
    assert sorted(calls[:-1]) == ["big1", "big2"]
    assert calls[-1] == "same-size-summary\n\nsame-size-summary"


def test_query_renders_dynamic_prompts_once_before_parallel_workers():
    """Template expressions render once in query(), not in each parallel worker."""
    computer = _query_computer()
    ai = Ai(computer)

    with mock.patch(
        "interpreter.core.computer.ai.ai.split_into_chunks", return_value=["c1", "c2"]
    ):
        with mock.patch(
            "interpreter.core.computer.ai.ai.query_map_chunks", return_value=["r1", "r2"]
        ) as mapper:
            with mock.patch(
                "interpreter.core.computer.ai.ai.query_reduce_chunks", return_value="final"
            ) as reducer:
                result = ai.query(
                    "body", "Summarize in {{'Spanish'}}", "Merge in {{'French'}}"
                )

    assert result == "final"
    assert computer.run.call_count == 2
    assert mapper.call_args.args[2] == "Summarize in rendered"
    assert reducer.call_args.args[3] == "Merge in rendered"

    computer.run.reset_mock()
    with mock.patch(
        "interpreter.core.computer.ai.ai.split_into_chunks", return_value=["c"]
    ):
        with mock.patch(
            "interpreter.core.computer.ai.ai.query_map_chunks", return_value=["r1", "r2"]
        ) as mapper:
            with mock.patch(
                "interpreter.core.computer.ai.ai.query_reduce_chunks", return_value="same"
            ) as reducer:
                ai.query("body", "{{'shared'}}")

    assert computer.run.call_count == 1
    assert mapper.call_args.args[2] == "rendered"
    assert reducer.call_args.args[3] == "rendered"


def test_query_renders_custom_instructions_once_before_summary_workers():
    """Dynamic custom instructions are combined and rendered before dispatch."""
    computer = _query_computer()
    computer.interpreter.custom_instructions = "Always reply in {{'Spanish'}}."
    ai = Ai(computer)

    with mock.patch(
        "interpreter.core.computer.ai.ai.split_into_chunks", return_value=["c1", "c2"]
    ), mock.patch(
        "interpreter.core.computer.ai.ai.query_map_chunks", return_value=["r1", "r2"]
    ) as mapper, mock.patch(
        "interpreter.core.computer.ai.ai.query_reduce_chunks", return_value="final"
    ) as reducer:
        result = ai.query("body", "Summarize")

    assert result == "final"
    assert computer.run.call_count == 1
    expected = "Summarize\n\nAlways reply in rendered."
    assert mapper.call_args.args[2] == expected
    assert reducer.call_args.args[3] == expected


def test_ai_warm_up_ollama_reports_dispatch_status_without_content():
    """An empty dispatched ping is success, while a skipped generator is not."""
    from interpreter.core.llm.llm import _AUXILIARY_REQUEST

    seen = []

    def skipped_run(messages, **kwargs):
        seen.append(_AUXILIARY_REQUEST.get())
        if False:
            yield
        return False

    computer = SimpleNamespace(
        interpreter=SimpleNamespace(llm=SimpleNamespace(run=skipped_run))
    )
    ai = Ai(computer)
    assert ai._warm_up_ollama(auxiliary_title_request=True) is False
    assert seen == [{"announce": False}]

    def empty_run(messages, **kwargs):
        if False:
            yield
        return True

    computer.interpreter.llm.run = empty_run
    assert ai._warm_up_ollama(auxiliary_title_request=True) is True


@pytest.mark.parametrize("shape", ["direct", "generator"])
def test_fast_llm_fails_when_request_was_not_dispatched(shape):
    """An explicit False dispatch result raises instead of returning empty."""
    if shape == "direct":
        llm = SimpleNamespace(
            interpreter=SimpleNamespace(messages=[], custom_instructions=""),
            run=lambda messages: False,
        )
    else:
        def stopped_run(messages):
            if False:
                yield {"type": "message", "content": "never"}
            return False

        llm = SimpleNamespace(
            interpreter=SimpleNamespace(messages=[], custom_instructions=""),
            run=stopped_run,
        )

    with pytest.raises(RuntimeError, match="not dispatched"):
        fast_llm(llm, "sys", "user")
