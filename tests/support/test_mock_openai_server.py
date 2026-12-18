import json
import urllib.request

import pytest

from tests.support.mock_openai_server import (
    MockOpenAIServer,
    applescript_tool_deltas,
    merge_tool_calls,
    parallel_tool_deltas,
    pick_reply,
    r_tool_deltas,
    ragged_parallel_tool_deltas,
    shell_recovery_text_reply,
    shell_recovery_tool_deltas,
    stream_reply_chunks,
    tool_chain_tool_deltas,
)


@pytest.fixture
def running_server():
    """A live mock server for direct HTTP assertions."""
    server = MockOpenAIServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _post(server, body):
    """POST a chat-completions body and return the decoded JSON payload."""
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        server.api_base + "/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def _post_sse(server, body):
    """POST a streaming body and return the decoded SSE data payloads in order."""
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        server.api_base + "/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    payloads = []
    with urllib.request.urlopen(request, timeout=5) as response:
        for line in response:
            line = line.decode().strip()
            if line.startswith("data:"):
                payloads.append(line[len("data:") :].strip())
    return payloads


def _tool_body(messages):
    """A streaming tool-call request body for the given history."""
    return {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "tools": [{"type": "function", "function": {"name": "execute"}}],
        "stream": True,
    }


def test_pick_reply_hello_world():
    """pick_reply returns a plain greeting for the integration hello-world prompt."""
    body = {
        "messages": [
            {
                "role": "user",
                "content": "Please reply with just the words Hello, World! and nothing else.",
            }
        ]
    }
    assert pick_reply(body) == "Hello, World!"


def test_pick_reply_write_file_returns_python():
    """pick_reply returns a Python code block for the write-to-file integration prompt."""
    body = {
        "messages": [
            {
                "role": "user",
                "content": "Write the word 'Washington' to a .txt file called file.txt.",
            }
        ]
    }
    reply = pick_reply(body)
    assert reply.startswith("```python")
    assert "file.txt" in reply
    assert "Washington" in reply


def test_pick_reply_read_file_returns_content():
    """pick_reply returns file contents for a read-file follow-up prompt."""
    body = {
        "messages": [
            {"role": "user", "content": "Read file.txt in the current directory."}
        ]
    }
    assert pick_reply(body) == "Washington"


def test_stream_reply_chunks_splits_fenced_code():
    """stream_reply_chunks emits multiple deltas for fenced code so run_text_llm parses it."""
    chunks = stream_reply_chunks("```python\nprint(1)\n```")
    assert chunks == ["```", "python\nprint(1)\n", "```"]


def test_stream_reply_chunks_splits_plain_text_into_word_sized_deltas():
    """Plain prose arrives as several deltas, the way a provider streams it.

    A single-delta reply cannot expose a client that drops or duplicates an
    intermediate piece, so the mock has to fragment plain text by default.
    """
    chunks = stream_reply_chunks("The quick brown fox")
    assert chunks == ["The ", "quick ", "brown ", "fox"]
    assert len(chunks) > 1


def test_stream_reply_chunks_reassembles_to_the_exact_input():
    """Splitting is lossless: whitespace, newlines, and long words all survive.

    Each delta keeps its word's trailing whitespace, so the deltas concatenate
    back to the original character for character — the property that lets a
    test assert on final message content while still streaming in pieces.
    """
    for text in (
        "Hello, World!",
        "double  space",
        " leading and trailing ",
        "line\nbreak\n\nparagraph",
        "x" * 40,
        "single",
    ):
        assert "".join(stream_reply_chunks(text)) == text


def test_stream_reply_chunks_splits_long_unbroken_token():
    """A word longer than the delta cap is cut up, since providers split those too."""
    chunks = stream_reply_chunks("x" * 20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 8 for chunk in chunks)


def test_stream_reply_chunks_keeps_whitespace_only_text():
    """A whitespace-only reply still streams its characters instead of vanishing."""
    assert "".join(stream_reply_chunks("   ")) == "   "


def test_stream_reply_chunks_empty_text_yields_no_deltas():
    """Empty content sends no content delta at all, only the terminal chunk."""
    assert stream_reply_chunks("") == []


def test_stream_reply_chunks_splits_prose_before_a_fence():
    """Narration ahead of a code block streams word-wise, then the fence splits structurally."""
    chunks = stream_reply_chunks("Let me check.\n```python\nprint(1)\n```")
    assert chunks[:2] == ["Let ", "me "]
    assert chunks[-3:] == ["```", "python\nprint(1)\n", "```"]
    assert "".join(chunks) == "Let me check.\n```python\nprint(1)\n```"


def _tool_chain_messages(n_assistant_turns=0):
    """History with a tool-chain prompt plus completed assistant turns."""
    messages = [{"role": "user", "content": "Please demonstrate a tool chain."}]
    for _ in range(n_assistant_turns):
        messages.append({"role": "assistant", "content": ""})
    return messages


def test_merge_tool_calls_reassembles_split_arguments():
    """merge_tool_calls groups split deltas by index into one message entry."""
    arguments = '{"language": "python", "code": "print(1)"}'
    cut = len(arguments) // 2
    deltas = [
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "execute", "arguments": arguments[:cut]},
                }
            ]
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": arguments[cut:]}}]},
    ]
    assert merge_tool_calls(deltas) == [
        {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "execute", "arguments": arguments},
        }
    ]


def test_merge_tool_calls_skips_functionless_entries():
    """merge_tool_calls drops entries with no usable function."""
    assert merge_tool_calls([{"tool_calls": [{"index": 0, "function": None}]}]) == []


def test_tool_chain_tool_deltas_talk_after_four_turns():
    """The tool chain ends by talking once four assistant turns exist."""
    messages = _tool_chain_messages(n_assistant_turns=4)
    assert tool_chain_tool_deltas(messages) == [{"content": "Tool chain complete."}]


def test_tool_chain_tool_deltas_complete_after_talk():
    """The tool chain yields nothing once the talk turn is done."""
    messages = _tool_chain_messages(n_assistant_turns=5)
    assert tool_chain_tool_deltas(messages) is None


def test_nonstream_tool_turn_returns_populated_tool_calls(running_server):
    """Non-stream tool requests return message.tool_calls with finish_reason tool_calls."""
    body = {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Please demonstrate a tool chain."}],
        "tools": [{"type": "function", "function": {"name": "execute"}}],
        "stream": False,
    }
    payload = _post(running_server, body)
    assert payload["choices"][0]["finish_reason"] == "tool_calls"
    tool_calls = payload["choices"][0]["message"]["tool_calls"]
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "execute"
    assert '"language": "python"' in tool_calls[0]["function"]["arguments"]


def test_nonstream_unknown_prompt_returns_text_stop(running_server):
    """Non-stream tool requests without a scenario return text, not an empty tool_calls claim."""
    body = {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Say hello."}],
        "tools": [{"type": "function", "function": {"name": "execute"}}],
        "stream": False,
    }
    payload = _post(running_server, body)
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["choices"][0]["message"]["content"] == "Hello, World!"
    assert "tool_calls" not in payload["choices"][0]["message"]


def test_nonstream_talk_turn_returns_text_stop(running_server):
    """Non-stream completion turns after the tool chain return the final text."""
    body = {
        "model": "openai/gpt-4o-mini",
        "messages": _tool_chain_messages(n_assistant_turns=4),
        "tools": [{"type": "function", "function": {"name": "execute"}}],
        "stream": False,
    }
    payload = _post(running_server, body)
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["choices"][0]["message"]["content"] == "Tool chain complete."


def _completed_tool_chain_messages():
    """History where the tool chain already finished and a new topic started."""
    return [
        {"role": "user", "content": "Please demonstrate a tool chain."},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "Tool chain complete."},
        {"role": "user", "content": "Say hello."},
    ]


def test_post_completion_prompt_falls_back_to_normal_reply(running_server):
    """An unrelated prompt after a completed tool chain gets the normal fallback.

    The scenario must not stay latched: once "Tool chain complete." was
    delivered,
    a new topic returns the regular reply instead of repeating the completion.
    """
    body = {
        "model": "openai/gpt-4o-mini",
        "messages": _completed_tool_chain_messages(),
        "tools": [{"type": "function", "function": {"name": "execute"}}],
        "stream": False,
    }
    payload = _post(running_server, body)
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["choices"][0]["message"]["content"] == "Hello, World!"


def test_stream_tool_turn_terminates_with_tool_calls(running_server):
    """A streamed tool turn ends with finish_reason tool_calls, not stop."""
    payloads = _post_sse(running_server, _tool_body(_tool_chain_messages()))
    assert payloads[-1] == "[DONE]"
    terminal = json.loads(payloads[-2])
    assert terminal["choices"][0]["finish_reason"] == "tool_calls"
    assert any(
        "tool_calls" in json.loads(payload)["choices"][0]["delta"]
        for payload in payloads[:-2]
    )


def test_stream_talk_turn_terminates_with_stop(running_server):
    """A streamed text turn ends with finish_reason stop."""
    payloads = _post_sse(
        running_server, _tool_body(_tool_chain_messages(n_assistant_turns=4))
    )
    assert payloads[-1] == "[DONE]"
    terminal = json.loads(payloads[-2])
    assert terminal["choices"][0]["finish_reason"] == "stop"


def test_persist_part_one_starts_with_python_define():
    """Part one opens with the python define call at turn zero."""
    from tests.support.mock_openai_server import persist_tool_deltas

    messages = [{"role": "user", "content": "store values for later: go"}]
    deltas = persist_tool_deltas(messages)
    assert len(deltas) == 1
    function = deltas[0]["tool_calls"][0]["function"]
    assert function["name"] == "execute"
    assert "persist_num" in function["arguments"]


def test_persist_part_two_scoped_to_latest_prompt():
    """Part two counts from its own prompt, ignoring part one's turns."""
    from tests.support.mock_openai_server import persist_tool_deltas

    messages = [
        {"role": "user", "content": "store values for later: go"},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "values defined."},
        {"role": "user", "content": "use the stored values: go"},
    ]
    deltas = persist_tool_deltas(messages)
    assert len(deltas) == 1
    function = deltas[0]["tool_calls"][0]["function"]
    assert function["name"] == "execute"
    assert "persist_num" in function["arguments"]


def test_persist_parts_complete_and_release():
    """Each part talks at turn two and releases past its flow."""
    from tests.support.mock_openai_server import persist_tool_deltas

    part_one_done = [
        {"role": "user", "content": "store values for later: go"},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": ""},
    ]
    assert persist_tool_deltas(part_one_done) == [{"content": "values defined."}]
    part_two_done = part_one_done + [
        {"role": "assistant", "content": "values defined."},
        {"role": "user", "content": "use the stored values: go"},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": ""},
    ]
    assert persist_tool_deltas(part_two_done) == [{"content": "values verified."}]
    part_two_done.append({"role": "assistant", "content": "values verified."})
    part_two_done.append({"role": "user", "content": "Say hello."})
    assert persist_tool_deltas(part_two_done) is None


def test_parallel_tool_deltas_emit_two_indexed_entries():
    """Turn zero of the parallel scenario carries both calls in one turn."""
    messages = [
        {"role": "user", "content": "run two things in parallel: go"},
    ]
    deltas = parallel_tool_deltas(messages)
    assert len(deltas) == 2
    first, second = deltas
    assert first["tool_calls"][0]["index"] == 0
    assert second["tool_calls"][0]["index"] == 1
    assert "p1.txt" in first["tool_calls"][0]["function"]["arguments"]
    assert "p2.txt" in second["tool_calls"][0]["function"]["arguments"]


def test_parallel_tool_deltas_talk_then_release():
    """The parallel scenario talks at turn one and releases afterwards."""
    first_turn = [
        {"role": "user", "content": "run two things in parallel: go"},
        {"role": "assistant", "content": ""},
    ]
    assert parallel_tool_deltas(first_turn) == [{"content": "Parallel calls complete."}]
    first_turn.append({"role": "assistant", "content": "Parallel calls complete."})
    first_turn.append({"role": "user", "content": "Say hello."})
    assert parallel_tool_deltas(first_turn) is None


def test_parallel_tool_deltas_talk_after_two_tool_results():
    """Both tool results in the transcript produce the closing line.

    Executing each queued sibling stores its own assistant turn and tool
    result, so the two-result transcript has two assistant messages and two
    tool results before the next completion request.
    """
    messages = [
        {"role": "user", "content": "run two things in parallel: go"},
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": "No output"},
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": "No output"},
    ]
    assert parallel_tool_deltas(messages) == [{"content": "Parallel calls complete."}]


def test_parallel_tool_deltas_ignore_unrelated_prompts():
    """Prompts without the keyword never enter the parallel scenario."""
    messages = [{"role": "user", "content": "Please demonstrate a tool chain"}]
    assert parallel_tool_deltas(messages) is None


def test_merge_tool_calls_groups_entries_by_index():
    """Two entries keep their own ids, names, and concatenated arguments."""
    deltas = parallel_tool_deltas([{"role": "user", "content": "run two things in parallel: go"}])
    merged = merge_tool_calls(deltas)
    assert [call["index"] for call in merged] == [0, 1]
    assert [call["id"] for call in merged] == [
        "call_parallel_1",
        "call_parallel_2",
    ]
    assert all(call["function"]["name"] == "execute" for call in merged)


def test_parallel_scenario_streams_both_entries_then_tool_calls(
    running_server,
):
    """Over SSE, the parallel turn streams two entries and stops as tool_calls."""
    payloads = _post_sse(
        running_server,
        _tool_body([{"role": "user", "content": "run two things in parallel: go"}]),
    )
    assert payloads[-1] == "[DONE]"
    terminal = json.loads(payloads[-2])
    assert terminal["choices"][0]["finish_reason"] == "tool_calls"
    entries = [json.loads(payload)["choices"][0]["delta"] for payload in payloads[:-2]]
    assert [entry["tool_calls"][0]["index"] for entry in entries] == [0, 1]


def test_polyglot_tool_deltas_emit_javascript_step():
    """Turn zero of the polyglot scenario is one javascript tool call."""
    from tests.support.mock_openai_server import polyglot_tool_deltas

    messages = [{"role": "user", "content": "a polyglot demo: go"}]
    deltas = polyglot_tool_deltas(messages)
    assert len(deltas) == 1
    call = deltas[0]["tool_calls"][0]
    assert call["id"] == "call_polyglot_js"
    arguments = json.loads(call["function"]["arguments"])
    assert arguments["language"] == "javascript"
    assert "pj.txt" in arguments["code"]


def test_polyglot_tool_deltas_talk_then_release():
    """The polyglot scenario talks at turn one and releases afterwards."""
    from tests.support.mock_openai_server import polyglot_tool_deltas

    first_turn = [
        {"role": "user", "content": "a polyglot demo: go"},
        {"role": "assistant", "content": ""},
    ]
    assert polyglot_tool_deltas(first_turn) == [
        {"content": "JavaScript step complete."}
    ]
    first_turn.append({"role": "assistant", "content": "JavaScript step complete."})
    first_turn.append({"role": "user", "content": "Say hello."})
    assert polyglot_tool_deltas(first_turn) is None


def test_polyglot_tool_deltas_ignore_unrelated_prompts():
    """Prompts without the keyword never enter the polyglot scenario."""
    from tests.support.mock_openai_server import polyglot_tool_deltas

    assert (
        polyglot_tool_deltas(
            [{"role": "user", "content": "Please demonstrate a tool chain"}]
        )
        is None
    )
    assert (
        polyglot_tool_deltas(
            [{"role": "user", "content": "run two things in parallel: go"}]
        )
        is None
    )


def test_ragged_parallel_tool_deltas_emit_malformed_plus_valid_entry():
    """Turn zero carries a malformed entry 0 and a valid python entry 1."""
    messages = [{"role": "user", "content": "run a ragged parallel turn: go"}]
    deltas = ragged_parallel_tool_deltas(messages)
    assert len(deltas) == 1
    entries = deltas[0]["tool_calls"]
    assert [entry["index"] for entry in entries] == [0, 1]
    assert entries[0]["function"] is None
    assert entries[1]["function"]["name"] == "execute"
    assert "r1.txt" in entries[1]["function"]["arguments"]


def test_ragged_parallel_tool_deltas_talk_then_release():
    """The ragged scenario talks at turn one and releases afterwards."""
    first_turn = [
        {"role": "user", "content": "run a ragged parallel turn: go"},
        {"role": "assistant", "content": ""},
    ]
    assert ragged_parallel_tool_deltas(first_turn) == [
        {"content": "Ragged parallel complete."}
    ]
    first_turn.append({"role": "assistant", "content": "Ragged parallel complete."})
    first_turn.append({"role": "user", "content": "Say hello."})
    assert ragged_parallel_tool_deltas(first_turn) is None


def test_ragged_parallel_tool_deltas_ignore_unrelated_prompts():
    """Prompts without the keyword never enter the ragged scenario."""
    messages = [{"role": "user", "content": "Please demonstrate a tool chain"}]
    assert ragged_parallel_tool_deltas(messages) is None
    messages = [{"role": "user", "content": "run two things in parallel: go"}]
    assert ragged_parallel_tool_deltas(messages) is None


def test_shell_recovery_tool_deltas_run_write_fail_fix_then_talk():
    """Turns zero to two write with python, fail with shell, fix with shell."""
    messages = [{"role": "user", "content": "demonstrate shell recovery: go"}]
    first = shell_recovery_tool_deltas(messages)
    args = json.loads(first[0]["tool_calls"][0]["function"]["arguments"])
    assert args["language"] == "python"
    assert "sr1.txt" in args["code"]
    messages.append({"role": "assistant", "content": ""})
    second = shell_recovery_tool_deltas(messages)
    args = json.loads(second[0]["tool_calls"][0]["function"]["arguments"])
    assert args["language"] == "shell"
    assert "sr-missing" in args["code"]
    messages.append({"role": "assistant", "content": ""})
    third = shell_recovery_tool_deltas(messages)
    args = json.loads(third[0]["tool_calls"][0]["function"]["arguments"])
    assert args["language"] == "shell"
    assert "sr2.txt" in args["code"]
    messages.append({"role": "assistant", "content": ""})
    assert shell_recovery_tool_deltas(messages) == [
        {"content": "Shell recovery complete."}
    ]
    messages.append({"role": "assistant", "content": "Shell recovery complete."})
    messages.append({"role": "user", "content": "Say hello."})
    assert shell_recovery_tool_deltas(messages) is None


def test_shell_recovery_tool_deltas_ignore_unrelated_prompts():
    """Prompts without the keyword never enter the shell-recovery scenario."""
    messages = [{"role": "user", "content": "Please demonstrate a tool chain"}]
    assert shell_recovery_tool_deltas(messages) is None
    assert shell_recovery_text_reply(messages) is None


def test_shell_recovery_text_reply_mirrors_tool_turns():
    """The text-mode variant serves the same write/fail/fix code as fences."""
    messages = [{"role": "user", "content": "demonstrate shell recovery: go"}]
    assert "sr1.txt" in shell_recovery_text_reply(messages)
    assert shell_recovery_text_reply(messages).startswith("```python")
    messages.append({"role": "assistant", "content": ""})
    assert "sr-missing" in shell_recovery_text_reply(messages)
    assert shell_recovery_text_reply(messages).startswith("```shell")
    messages.append({"role": "assistant", "content": ""})
    assert "sr2.txt" in shell_recovery_text_reply(messages)
    messages.append({"role": "assistant", "content": ""})
    assert shell_recovery_text_reply(messages) == "Shell recovery complete."
    messages.append({"role": "assistant", "content": "Shell recovery complete."})
    messages.append({"role": "user", "content": "Say hello."})
    assert shell_recovery_text_reply(messages) is None


def test_r_tool_deltas_emit_r_step_then_talk_then_release():
    """Turn zero serves one execute(r) call, turn one talks, then releases."""
    messages = [
        {"role": "user", "content": "as an r language demo, write to r.txt: go"}
    ]
    deltas = r_tool_deltas(messages)
    assert len(deltas) == 1
    args = json.loads(deltas[0]["tool_calls"][0]["function"]["arguments"])
    assert args["language"] == "r"
    assert "r.txt" in args["code"]
    messages.append({"role": "assistant", "content": ""})
    assert r_tool_deltas(messages) == [{"content": "R step complete."}]
    messages.append({"role": "assistant", "content": "R step complete."})
    messages.append({"role": "user", "content": "Say hello."})
    assert r_tool_deltas(messages) is None


def test_r_tool_deltas_ignore_unrelated_prompts():
    """Prompts without the keyword never enter the R scenario."""
    messages = [{"role": "user", "content": "Please demonstrate a tool chain"}]
    assert r_tool_deltas(messages) is None
    messages = [
        {"role": "user", "content": "As a polyglot demo, write with javascript."}
    ]
    assert r_tool_deltas(messages) is None


def test_applescript_tool_deltas_emit_step_then_talk_then_release():
    """Turn zero serves one execute(applescript) call, then talks, releases."""
    messages = [{"role": "user", "content": 'as an applescript demo, return "hi": go'}]
    deltas = applescript_tool_deltas(messages)
    assert len(deltas) == 1
    args = json.loads(deltas[0]["tool_calls"][0]["function"]["arguments"])
    assert args["language"] == "applescript"
    assert "hi" in args["code"]
    messages.append({"role": "assistant", "content": ""})
    assert applescript_tool_deltas(messages) == [
        {"content": "AppleScript step complete."}
    ]
    messages.append({"role": "assistant", "content": "AppleScript step complete."})
    messages.append({"role": "user", "content": "Say hello."})
    assert applescript_tool_deltas(messages) is None


def test_applescript_tool_deltas_ignore_unrelated_prompts():
    """Prompts without the keyword never enter the AppleScript scenario."""
    messages = [{"role": "user", "content": "Please demonstrate a tool chain"}]
    assert applescript_tool_deltas(messages) is None
