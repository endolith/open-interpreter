"""Minimal OpenAI-compatible chat API for CI (no real LLM).

Requests are dispatched on their content, first match wins:
- tool mode (the request carries a tools parameter): persist_tool_deltas,
  then tool_chain_tool_deltas, then parallel_tool_deltas, then
  polyglot_tool_deltas, then ragged_parallel_tool_deltas, then
  shell_recovery_tool_deltas, then r_tool_deltas, then
  applescript_tool_deltas, then a "Hello, World!" fallback.
- text mode: persist_text_reply, then tool_chain_text_reply, then
  shell_recovery_text_reply, then pick_reply's keyword branches, then the
  same fallback.

Vocabulary used by this module's docstrings:
- "trigger phrase": user text that starts a scenario (e.g. a prompt asking
  for a tool-chain demo).
- "step state": which canned reply comes next inside a scenario. The server
  is stateless, so step state is derived from the conversation it receives —
  how many assistant messages follow the latest matching prompt — and never
  stored between requests.
- "fallback": the default reply for prompts no scenario claims.

"Level N" in docstrings means the test tier:
- level 1: helper unit tests calling these functions directly
  (tests/support/test_mock_openai_server.py).
- level 2: full chat() loops against this server over real HTTP
  (tests/test_mock_llm.py) — what these scenarios script.
- level 3: integration tests against real providers.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _message_text(messages: list) -> str:
    """Flatten chat message contents into one string for scenario matching."""
    parts = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


def _last_user_text(messages: list) -> str:
    """Return the content of the most recent user message."""
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
    return ""


def pick_reply(body: dict) -> str:
    """Return a canned assistant reply based on prompt keywords (level-2 scenarios).

    One-shot exchanges, so the transcript fits here instead of in the
    branching logic:

    - greeting:
      - User - message: "Say hello."
      - Assistant - message: "Hello, World!"
    - write to file:
      - User - message: "Write the word 'Washington' to a .txt file called
        file.txt. Instantly run the code! Save the file!"
      - Assistant - message: ```python block writing 'Washington' to file.txt
      - Computer - console output (empty; the code ran for real)
      - Assistant - message: "The task is done." — a loop-stopper: any
        computer console entry in the history ends the respond() loop.
    - read the file back:
      - User - message: "Read file.txt in the current directory and tell me
        what's in it."
      - Assistant - message: "Washington"
    - OI itself injects a turn:
      - User - message: "code output: ..." — console output injected as a
        follow-up user turn ends the respond() loop.

    Unmatched prompts fall through to "Hello, World!" — note this doubles as
    the greeting scenario's reply, so an unknown prompt is indistinguishable
    from a greeting on the wire (a future demo mode should give the fallback
    a menu of things to try instead).
    """
    messages = body.get("messages") or []
    text = _last_user_text(messages).lower()
    ran_code = any(
        message.get("role") == "computer" and message.get("type") == "console"
        for message in messages
    )

    if ran_code and "read file.txt" not in text:
        # End the respond() loop after auto_run executes the canned code once.
        return "The task is done."

    if "code output:" in text:
        # OI injects console output as a follow-up user turn; stop looping.
        return "The task is done."

    if "hello, world" in text or "just the words hello, world" in text:
        return "Hello, World!"

    if "washington" in text and "file.txt" in text and (
        "write" in text or "save" in text
    ):
        return (
            "```python\n"
            "with open('file.txt', 'w') as f:\n"
            "    f.write('Washington')\n"
            "```"
        )

    if "read file.txt" in text or (
        "read" in text and "file.txt" in text and "washington" not in text
    ):
        return "Washington"

    if "quick brown fox" in text:
        # Long enough to split into a known number of word-sized deltas, so
        # reassembly tests can assert the delta count and not just the text.
        return "The quick brown fox jumps over the lazy dog."

    if "use python" in text and "print" not in text:
        # Simple math smoke: integration tests ask the model to compute via Python.
        return "```python\nprint(42)\n```"

    return "Hello, World!"


def _user_history_text(messages: list) -> str:
    """All user message text, for multi-turn scenario detection.

    Follow-up turns (e.g. injected console output) do not repeat the original
    prompt, so scenarios spanning several turns must look at the whole history,
    not just the last user message.
    """
    return "\n".join(
        message["content"]
        for message in messages
        if message.get("role") == "user"
        and isinstance(message.get("content"), str)
    )


def _messages_since_keyword(messages: list, keyword: str) -> list:
    """Messages from the most recent prompt containing keyword, or [].

    An interpreter may have chatted about other things — or run a previous
    scenario — before starting this one; only turns after the latest matching
    prompt belong to the current scenario. Searched newest-first so a repeated
    scenario restarts at turn zero.
    """
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if (
            message.get("role") == "user"
            and isinstance(message.get("content"), str)
            and keyword in message["content"].lower()
        ):
            return messages[i:]
    return []


def _messages_since_tool_chain(messages: list) -> list:
    """Messages from the most recent tool-chain prompt onward, or [] when none."""
    return _messages_since_keyword(messages, "tool chain")


def _assistant_count_since(messages: list, keyword: str) -> int:
    """Count assistant messages since the latest prompt containing keyword."""
    return sum(
        1 for message in _messages_since_keyword(messages, keyword) if message.get("role") == "assistant"
    )


_CHAIN_WRITE_FILE_CODE = 'with open("step1.txt", "w") as f:\n    f.write("one")'
# Deliberately reads step1.txt: the shell step must observe the filesystem
# state left by the python step, proving execution state persists across
# tool calls (and across languages) rather than each step running isolated.
_CHAIN_EDIT_FILE_CODE = "echo $(cat step1.txt)-two > step2.txt"
_CHAIN_FAILING_CODE = "print(undefined_name)"
_CHAIN_RECOVERY_CODE = 'print("recovered")'

_STORE_STATE_KEYWORD = "store values for later"
_USE_STATE_KEYWORD = "use the stored values"
_PERSIST_DEFINE_CODE = "persist_num = 40 + 2"
_PERSIST_EXPORT_CODE = "export PERSIST_WORD=hello"
_PERSIST_USE_PYTHON_CODE = "print(persist_num)"
_PERSIST_USE_SHELL_CODE = "echo $PERSIST_WORD"


def _tool_call_delta(call_id, name, arguments, index=0):
    """One streaming tool-call delta entry in OpenAI wire shape."""
    return {
        "tool_calls": [
            {
                "index": index,
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ]
    }


def merge_tool_calls(deltas: list) -> list:
    """Merge streaming tool_calls deltas into one OpenAI message list.

    Entries are grouped by index with arguments concatenated, mirroring how
    clients reassemble a streamed call. Entries without a usable function are
    skipped.
    """
    merged: dict[int, dict] = {}
    order: list[int] = []
    for delta in deltas:
        for entry in delta.get("tool_calls") or []:
            index = entry.get("index", 0)
            if index not in merged:
                merged[index] = {
                    "index": index,
                    "id": entry.get("id"),
                    "type": entry.get("type", "function"),
                    "function": {"name": None, "arguments": ""},
                }
                order.append(index)
            function = entry.get("function") or {}
            if function.get("name") is not None:
                merged[index]["function"]["name"] = function["name"]
            merged[index]["function"]["arguments"] += function.get("arguments") or ""
    return [
        merged[index]
        for index in order
        if merged[index]["function"]["name"] is not None
    ]


def _split_tool_call_deltas(call_id, name, arguments):
    """Split a tool call across two deltas (name + partial args, then rest).

    Mirrors how providers stream large arguments, exercising client-side
    reassembly of the merged function_call.
    """
    cut = len(arguments) // 2
    return [
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments[:cut]},
                }
            ]
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": arguments[cut:]}}]},
    ]


def tool_chain_tool_deltas(messages: list) -> list[dict] | None:
    """Streaming deltas for the multi-turn tool-chain scenario, or None.

    Turn state comes from assistant-message count. The server never stores
    state between requests — why counting works that way is explained under
    "step state" in the module docstring. Returns delta dicts
    (no envelope). The simulated conversation — python writes a file, shell
    edits it (proving cross-language execution state), python deliberately
    fails, python recovers, then the model talks:

    - User
      - message: "Please demonstrate a tool chain: write to a file with
        python, modify it with shell, then recover from an error."
    - Assistant
      - tool_call execute(python): write "one" to step1.txt
    - Tool
      - result (empty output)
    - Assistant
      - tool_call execute(shell): echo $(cat step1.txt)-two > step2.txt
    - Tool
      - result
    - Assistant
      - tool_call execute(python): print(undefined_name)
    - Tool
      - result (NameError traceback)
    - Assistant
      - tool_call execute(python): print("recovered")
    - Tool
      - result
    - Assistant
      - message: "Tool chain complete."
    """
    history = _user_history_text(messages).lower()
    if "tool chain" not in history:
        return None
    turns = _assistant_count_since(messages, "tool chain")
    if turns == 0:
        arguments = json.dumps({"language": "python", "code": _CHAIN_WRITE_FILE_CODE})
        return _split_tool_call_deltas("call_step1", "execute", arguments)
    if turns == 1:
        arguments = json.dumps({"language": "shell", "code": _CHAIN_EDIT_FILE_CODE})
        return [_tool_call_delta("call_step2", "execute", arguments)]
    if turns == 2:
        arguments = json.dumps({"language": "python", "code": _CHAIN_FAILING_CODE})
        return [_tool_call_delta("call_step3", "execute", arguments)]
    if turns == 3:
        arguments = json.dumps({"language": "python", "code": _CHAIN_RECOVERY_CODE})
        return [_tool_call_delta("call_step4", "execute", arguments)]
    if turns == 4:
        return [{"content": "Tool chain complete."}]
    # The completion was already delivered; a later user prompt starts a new
    # topic, so fall through to the normal fallback instead of repeating it.
    return None


def tool_chain_text_reply(messages: list) -> str | None:
    """Plain-text reply for the tool-chain scenario in code-block mode, or None.

    Same conversation as tool_chain_tool_deltas, but each assistant code turn
    arrives as a fenced text block instead of a tool_calls delta. Step state
    is derived the same way ("step state" in the module docstring):

    - User
      - message: "Please demonstrate a tool chain: write to a file with
        python, modify it with shell, then recover from an error."
    - Assistant
      - message: ```python block writing "one" to step1.txt
    - Computer
      - console output (empty)
    - Assistant
      - message: ```shell block echoing step1.txt content into step2.txt
    - Computer
      - console output
    - Assistant
      - message: ```python block printing undefined_name
    - Computer
      - console output (NameError traceback)
    - Assistant
      - message: ```python block printing "recovered"
    - Computer
      - console output
    - Assistant
      - message: "Tool chain complete."
    """
    history = _user_history_text(messages).lower()
    if "tool chain" not in history:
        return None
    turns = _assistant_count_since(messages, "tool chain")
    if turns == 0:
        return "```python\n" + _CHAIN_WRITE_FILE_CODE + "\n```"
    if turns == 1:
        return "```shell\n" + _CHAIN_EDIT_FILE_CODE + "\n```"
    if turns == 2:
        return "```python\n" + _CHAIN_FAILING_CODE + "\n```"
    if turns == 3:
        return "```python\n" + _CHAIN_RECOVERY_CODE + "\n```"
    if turns == 4:
        return "Tool chain complete."
    # Same completion boundary as the tool-call path: fall back to normal
    # replies for later unrelated prompts.
    return None


_PARALLEL_KEYWORD = "in parallel"
_PARALLEL_PYTHON_CODE = 'with open("p1.txt", "w") as f:\n    f.write("first")'
_PARALLEL_SHELL_CODE = 'echo "second" > p2.txt'


def parallel_tool_deltas(messages: list) -> list[dict] | None:
    """Streaming deltas for the parallel tool-calls scenario, or None.

    One assistant turn carries TWO tool_calls entries (indexes 0 and 1),
    mirroring how providers batch independent calls. The simulated
    conversation:

    - User
      - message: "Please run two things in parallel: ..."
    - Assistant
      - tool_call execute(python) [index 0]: write "first" to p1.txt
      - tool_call execute(shell) [index 1]: write "second" to p2.txt
    - Tool(s)
      - result(s)
    - Assistant
      - message: "Parallel calls complete."

    Step state follows the same stateless assistant-count pattern as the
    tool chain. There is no text-mode variant: fenced code blocks arrive
    one per turn, so parallelism is only expressible as tool_calls deltas.
    """
    history = _user_history_text(messages).lower()
    if _PARALLEL_KEYWORD not in history:
        return None
    turns = _assistant_count_since(messages, _PARALLEL_KEYWORD)
    if turns == 0:
        python_args = json.dumps({"language": "python", "code": _PARALLEL_PYTHON_CODE})
        shell_args = json.dumps({"language": "shell", "code": _PARALLEL_SHELL_CODE})
        return [
            _tool_call_delta("call_parallel_1", "execute", python_args, index=0),
            _tool_call_delta("call_parallel_2", "execute", shell_args, index=1),
        ]
    tool_results = [
        message
        for message in _messages_since_keyword(messages, _PARALLEL_KEYWORD)
        if message.get("role") == "tool"
    ]
    if turns == 1 or (turns == 2 and len(tool_results) >= 2):
        return [{"content": "Parallel calls complete."}]
    return None


_POLYGLOT_KEYWORD = "polyglot"
_POLYGLOT_JS_CODE = "require('fs').writeFileSync('pj.txt', 'third');"


def polyglot_tool_deltas(messages: list) -> list[dict] | None:
    """Streaming deltas for the third-language scenario, or None.

    A single javascript step through the same tool-call path the python and
    shell steps use, proving scenario coverage is not limited to two
    languages. The simulated conversation:

    - User
      - message: "As a polyglot demo, write ... with javascript."
    - Assistant
      - tool_call execute(javascript): write "third" to pj.txt
    - Tool
      - result
    - Assistant
      - message: "JavaScript step complete."

    Step state follows the same stateless assistant-count pattern as the
    tool chain. No text-mode variant: the point is the tool-call language
    routing, which fenced blocks exercise elsewhere.
    """
    history = _user_history_text(messages).lower()
    if _POLYGLOT_KEYWORD not in history:
        return None
    turns = _assistant_count_since(messages, _POLYGLOT_KEYWORD)
    if turns == 0:
        arguments = json.dumps(
            {"language": "javascript", "code": _POLYGLOT_JS_CODE}
        )
        return [_tool_call_delta("call_polyglot_js", "execute", arguments)]
    if turns == 1:
        return [{"content": "JavaScript step complete."}]
    return None


_RAGGED_PARALLEL_KEYWORD = "ragged parallel"
_RAGGED_VALID_CODE = 'with open("r1.txt", "w") as f:\n    f.write("ragged")'


def ragged_parallel_tool_deltas(messages: list) -> list[dict] | None:
    """Streaming deltas for a ragged parallel turn, or None.

    One assistant turn carries TWO tool_calls entries where entry 0 is
    malformed (`function` is None, as real providers emit for entries the
    model started but never completed) and entry 1 is a valid python
    write — the streaming counterpart to the merge_deltas function=None
    case (#254). The simulated conversation:

    - User
      - message: "Please run a ragged parallel turn: ..."
    - Assistant
      - tool_call entry [index 0]: malformed, function is None
      - tool_call execute(python) [index 1]: write "ragged" to r1.txt
    - Tool(s)
      - result(s)
    - Assistant
      - message: "Ragged parallel complete."

    There is no text-mode variant: like the parallel scenario, raggedness
    is only expressible as tool_calls deltas.
    """
    history = _user_history_text(messages).lower()
    if _RAGGED_PARALLEL_KEYWORD not in history:
        return None
    turns = _assistant_count_since(messages, _RAGGED_PARALLEL_KEYWORD)
    if turns == 0:
        python_args = json.dumps({"language": "python", "code": _RAGGED_VALID_CODE})
        return [
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_ragged_0",
                        "type": "function",
                        "function": None,
                    },
                    {
                        "index": 1,
                        "id": "call_ragged_1",
                        "type": "function",
                        "function": {"name": "execute", "arguments": python_args},
                    },
                ]
            }
        ]
    if turns == 1:
        return [{"content": "Ragged parallel complete."}]
    return None


_SHELL_RECOVERY_KEYWORD = "shell recovery"
_SHELL_REC_WRITE_CODE = 'with open("sr1.txt", "w") as f:\n    f.write("one")'
_SHELL_REC_FAIL_CODE = "cat sr-missing.txt"
_SHELL_REC_FIX_CODE = "cat sr1.txt > sr2.txt"


def shell_recovery_tool_deltas(messages: list) -> list[dict] | None:
    """Streaming deltas for the shell error-recovery scenario, or None.

    The tool chain covers python failing and recovering; this covers the
    same loop for shell — a failing shell step (non-zero exit, stderr)
    must not wedge the conversation, and the next step still executes:

    - User
      - message: "Please demonstrate shell recovery: ..."
    - Assistant
      - tool_call execute(python): write "one" to sr1.txt
    - Tool
      - result (empty output)
    - Assistant
      - tool_call execute(shell): cat sr-missing.txt
    - Tool
      - result (stderr, non-zero exit)
    - Assistant
      - tool_call execute(shell): cat sr1.txt > sr2.txt
    - Tool
      - result
    - Assistant
      - message: "Shell recovery complete."
    """
    history = _user_history_text(messages).lower()
    if _SHELL_RECOVERY_KEYWORD not in history:
        return None
    turns = _assistant_count_since(messages, _SHELL_RECOVERY_KEYWORD)
    if turns == 0:
        arguments = json.dumps({"language": "python", "code": _SHELL_REC_WRITE_CODE})
        return [_tool_call_delta("call_sr1", "execute", arguments)]
    if turns == 1:
        arguments = json.dumps({"language": "shell", "code": _SHELL_REC_FAIL_CODE})
        return [_tool_call_delta("call_sr2", "execute", arguments)]
    if turns == 2:
        arguments = json.dumps({"language": "shell", "code": _SHELL_REC_FIX_CODE})
        return [_tool_call_delta("call_sr3", "execute", arguments)]
    if turns == 3:
        return [{"content": "Shell recovery complete."}]
    return None


def shell_recovery_text_reply(messages: list) -> str | None:
    """Plain-text reply for the shell-recovery scenario in code-block mode.

    Same conversation as shell_recovery_tool_deltas, but each assistant
    code turn arrives as a fenced text block instead of a tool_calls
    delta.
    """
    history = _user_history_text(messages).lower()
    if _SHELL_RECOVERY_KEYWORD not in history:
        return None
    turns = _assistant_count_since(messages, _SHELL_RECOVERY_KEYWORD)
    if turns == 0:
        return "```python\n" + _SHELL_REC_WRITE_CODE + "\n```"
    if turns == 1:
        return "```shell\n" + _SHELL_REC_FAIL_CODE + "\n```"
    if turns == 2:
        return "```shell\n" + _SHELL_REC_FIX_CODE + "\n```"
    if turns == 3:
        return "Shell recovery complete."
    return None


_R_KEYWORD = "r language demo"
_R_CODE = 'writeLines("fourth", "r.txt")'


def r_tool_deltas(messages: list) -> list[dict] | None:
    """Streaming deltas for the fourth-language scenario, or None.

    A single R step through the same tool-call path the python, shell,
    and javascript steps use. The simulated conversation:

    - User
      - message: "As an r language demo, write ... with r."
    - Assistant
      - tool_call execute(r): write "fourth" to r.txt
    - Tool
      - result
    - Assistant
      - message: "R step complete."

    No text-mode variant: like the polyglot scenario, the point is the
    tool-call language routing.
    """
    history = _user_history_text(messages).lower()
    if _R_KEYWORD not in history:
        return None
    turns = _assistant_count_since(messages, _R_KEYWORD)
    if turns == 0:
        arguments = json.dumps({"language": "r", "code": _R_CODE})
        return [_tool_call_delta("call_r_demo", "execute", arguments)]
    if turns == 1:
        return [{"content": "R step complete."}]
    return None


_APPLESCRIPT_KEYWORD = "applescript demo"
_APPLESCRIPT_CODE = 'return "hi"'


def applescript_tool_deltas(messages: list) -> list[dict] | None:
    """Streaming deltas for the AppleScript scenario, or None.

    A single AppleScript step through the same tool-call path the other
    languages use, proving scenario coverage reaches OS-scripting
    languages (executed on macOS via osascript). The simulated
    conversation:

    - User
      - message: 'As an applescript demo, return "hi" with applescript.'
    - Assistant
      - tool_call execute(applescript): return "hi"
    - Tool
      - result
    - Assistant
      - message: "AppleScript step complete."

    No text-mode variant: like the polyglot scenario, the point is the
    tool-call language routing.
    """
    history = _user_history_text(messages).lower()
    if _APPLESCRIPT_KEYWORD not in history:
        return None
    turns = _assistant_count_since(messages, _APPLESCRIPT_KEYWORD)
    if turns == 0:
        arguments = json.dumps({"language": "applescript", "code": _APPLESCRIPT_CODE})
        return [_tool_call_delta("call_as_demo", "execute", arguments)]
    if turns == 1:
        return [{"content": "AppleScript step complete."}]
    return None


def _persist_step(keyword: str, turn: int):
    """One step of the cross-prompt state scenario, or None when done.

    Part one defines a python value and a shell value; part two uses them.
    Each part ends by talking at turn 2; beyond that the scenario is complete
    and returns None so later prompts fall through to the normal fallback.
    """
    if keyword == _STORE_STATE_KEYWORD:
        steps = [
            ("python", _PERSIST_DEFINE_CODE, "persist_step1"),
            ("shell", _PERSIST_EXPORT_CODE, "persist_step2"),
            ("talk", "values defined."),
        ]
    elif keyword == _USE_STATE_KEYWORD:
        steps = [
            ("python", _PERSIST_USE_PYTHON_CODE, "persist_step3"),
            ("shell", _PERSIST_USE_SHELL_CODE, "persist_step4"),
            ("talk", "values verified."),
        ]
    else:
        return None
    if turn >= len(steps):
        return None
    kind = steps[turn][0]
    if kind == "talk":
        return ("text", steps[turn][1])
    _, payload, call_id = steps[turn]
    return ("tool", call_id, kind, payload)


def _latest_persist_part(messages: list) -> str | None:
    """Which persistence part owns the turn, or None.

    Scans user prompts newest-first; the first part keyword found wins, so a
    second user message's part-two prompt takes over from the completed part one.
    """
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if message.get("role") != "user" or not isinstance(
            message.get("content"), str
        ):
            continue
        text = message["content"].lower()
        if _USE_STATE_KEYWORD in text:
            return _USE_STATE_KEYWORD
        if _STORE_STATE_KEYWORD in text:
            return _STORE_STATE_KEYWORD
    return None


def persist_tool_deltas(messages: list) -> list[dict] | None:
    """Streaming deltas for the cross-prompt state scenario, or None.

    Turn state counts assistant messages since the owning part prompt, so the
    two parts stay independent (the stateless "step state" pattern described
    in the module docstring, keyed on each part's prompt). Returns None once
    the part's flow completes
    so later prompts fall through to the normal fallback. The simulated
    conversation spans two user messages in one conversation:

    - User
      - message: "Store values for later: set a python variable and a shell
        variable"
    - Assistant
      - tool_call execute(python): persist_num = 40 + 2
    - Tool
      - result
    - Assistant
      - tool_call execute(shell): export PERSIST_WORD=hello
    - Tool
      - result
    - Assistant
      - message: "values defined."
    - User
      - message: "Use the stored values: print both"
    - Assistant
      - tool_call execute(python): print(persist_num)
    - Tool
      - result (42)
    - Assistant
      - tool_call execute(shell): echo $PERSIST_WORD
    - Tool
      - result (hello)
    - Assistant
      - message: "values verified."
    """
    keyword = _latest_persist_part(messages)
    if keyword is None:
        return None
    step = _persist_step(keyword, _assistant_count_since(messages, keyword))
    if step is None:
        return None
    if step[0] == "text":
        return [{"content": step[1]}]
    _, call_id, language, code = step
    arguments = json.dumps({"language": language, "code": code})
    return [_tool_call_delta(call_id, "execute", arguments)]


def persist_text_reply(messages: list) -> str | None:
    """Plain-text reply for the cross-prompt state scenario, or None.

    Same two-part conversation as persist_tool_deltas, but each assistant
    code turn arrives as a fenced text block instead of a tool_calls delta
    (same keyed "step state" derivation):

    - User
      - message: "Store values for later: ..."
    - Assistant
      - message: ```python block defining persist_num
    - Computer
      - console output
    - Assistant
      - message: ```shell block exporting PERSIST_WORD
    - Computer
      - console output
    - Assistant
      - message: "values defined."
    - User
      - message: "Use the stored values: ..."
    - Assistant
      - message: ```python block printing persist_num
    - Computer
      - console output (42)
    - Assistant
      - message: ```shell block echoing $PERSIST_WORD
    - Computer
      - console output (hello)
    - Assistant
      - message: "values verified."
    """
    keyword = _latest_persist_part(messages)
    if keyword is None:
        return None
    step = _persist_step(keyword, _assistant_count_since(messages, keyword))
    if step is None:
        return None
    if step[0] == "text":
        return step[1]
    _, _, language, code = step
    return "```%s\n%s\n```" % (language, code)


_MAX_TEXT_DELTA = 8
_TEXT_DELTA = re.compile(r"\s*\S+\s*")


def _text_deltas(text: str) -> list[str]:
    """Split prose into word-sized deltas the way a provider streams it.

    A real provider emits a few characters at a time, so a reply arriving as
    one delta never exercises the client's reassembly. Splitting on word
    boundaries (keeping each word's trailing whitespace) makes the deltas
    token-like while guaranteeing that concatenating them reproduces the
    input exactly, spaces included. A word longer than _MAX_TEXT_DELTA is cut
    into pieces, since providers also split long unbroken tokens.
    """
    deltas: list[str] = []
    for word in _TEXT_DELTA.findall(text):
        while len(word) > _MAX_TEXT_DELTA:
            deltas.append(word[:_MAX_TEXT_DELTA])
            word = word[_MAX_TEXT_DELTA:]
        if word:
            deltas.append(word)
    if not deltas and text:
        # Whitespace-only text: no word to attach it to, but the stream still
        # has to carry it or the reassembled message loses characters.
        deltas.append(text)
    return deltas


def stream_reply_chunks(content: str) -> list[str]:
    """Split assistant text into streaming deltas that run_text_llm can parse.

    Fenced replies keep a structural split rather than a token one:
    run_text_llm defers processing while accumulated text ends with a backtick
    (waiting for more of a fence), so the opening fence is separated from the
    language line and the code body never carries leading ``` markers.

    Everything else — prose before a fence, and plain replies with no fence at
    all — is split into word-sized deltas, because that is how a provider
    actually streams and a single-delta reply cannot test reassembly.
    """
    if "```" not in content:
        return _text_deltas(content)

    before, rest = content.split("```", 1)
    chunks: list[str] = _text_deltas(before)

    if "\n" in rest:
        language, code = rest.split("\n", 1)
        chunks.append("```")
        if code.endswith("```"):
            body, _ = code.rsplit("```", 1)
            chunks.append(f"{language}\n{body}")
            chunks.append("```")
        else:
            chunks.append(f"{language}\n{code}")
    else:
        chunks.append(f"```{rest}")

    return [chunk for chunk in chunks if chunk]


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A003
        return

    def do_POST(self):  # noqa: N802
        """Record chat-completion requests and serve canned JSON or streaming replies."""
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else {}
        stream = body.get("stream", False)
        messages = body.get("messages") or []

        # Record before responding, so a test can assert on the request even if
        # the reply path raises.
        owner = getattr(self.server, "mock_server", None)
        if owner is not None:
            owner.requests.append(body)

        # Tool-call mode (function calling): the request carries a tools
        # parameter. Serve streaming tool_calls deltas for known scenarios.
        if body.get("tools"):
            deltas = persist_tool_deltas(messages)
            if deltas is None:
                deltas = tool_chain_tool_deltas(messages)
            if deltas is None:
                deltas = parallel_tool_deltas(messages)
            if deltas is None:
                deltas = polyglot_tool_deltas(messages)
            if deltas is None:
                deltas = ragged_parallel_tool_deltas(messages)
            if deltas is None:
                deltas = shell_recovery_tool_deltas(messages)
            if deltas is None:
                deltas = r_tool_deltas(messages)
            if deltas is None:
                deltas = applescript_tool_deltas(messages)
            if deltas is None:
                deltas = [{"content": "Hello, World!"}]
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for delta in deltas:
                    chunk = {"choices": [{"delta": delta, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                # A stream that requested tool calls terminates with the
                # tool_calls reason, mirroring the OpenAI wire contract;
                # text-only turns terminate with stop.
                terminal_reason = (
                    "tool_calls"
                    if any(
                        delta.get("tool_calls") for delta in deltas
                    )
                    else "stop"
                )
                done = {"choices": [{"delta": {}, "finish_reason": terminal_reason}]}
                self.wfile.write(f"data: {json.dumps(done)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                return
            tool_calls = merge_tool_calls(deltas)
            if tool_calls:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tool_calls,
                }
                finish_reason = "tool_calls"
            else:
                text = "".join(
                    delta.get("content", "")
                    for delta in deltas
                    if isinstance(delta.get("content"), str)
                )
                message = {"role": "assistant", "content": text}
                finish_reason = "stop"
            payload = {
                "choices": [
                    {
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ]
            }
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        content = persist_text_reply(messages)
        if content is None:
            content = tool_chain_text_reply(messages)
        if content is None:
            content = shell_recovery_text_reply(messages)
        if content is None:
            content = pick_reply(body)

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            owner = getattr(self.server, "mock_server", None)
            pieces = (
                [content]
                if owner is not None and owner.single_delta
                else stream_reply_chunks(content)
            )
            for piece in pieces:
                chunk = {
                    "choices": [{"delta": {"content": piece}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            done = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(done)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return

        payload = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ]
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class MockOpenAIServer:
    """In-process HTTP server that mimics OpenAI chat completions for tests."""

    def __init__(self):
        """Initialize a stopped server with empty request history and split text deltas."""
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        # Every request body the handler received, in arrival order. Asserting
        # on what the interpreter *sent* is the point: a provider-side test can
        # only assert on what came back, so a dropped system message or a
        # reordered history is invisible from the response alone.
        self.requests: list[dict] = []
        # Force the whole reply into one delta instead of word-sized ones.
        # OI only ever makes streaming requests (#358), so the single-delta
        # shape is a fake-side regression guard, not a product mode: it proves
        # the harness still passes if the splitter ever returns [content].
        self.single_delta: bool = False

    @property
    def api_base(self) -> str:
        if self._httpd is None:
            raise RuntimeError("server not started")
        host, port = self._httpd.server_address
        return f"http://{host}:{port}/v1"

    def start(self):
        """Serve requests on an available loopback port in a background thread."""
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.mock_server = self
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
