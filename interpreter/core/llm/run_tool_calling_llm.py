import json
import os
import re

from ..terminal.base_language import (
    format_execute_language_description,
    format_language_selector_description,
)
from .utils.convert_to_openai_messages import (
    image_path_exceeds_shrink_threshold,
    image_path_is_decodable,
)
from .utils.merge_deltas import merge_deltas, normalize_delta_to_dict
from .utils.normalize_double_escaped_arguments import (
    normalize_double_escaped_arguments,
)
from .utils.parse_partial_json import parse_partial_json
from .utils.reasoning_lines import (
    FillerLineFilter,
    strip_filler_reasoning_lines,
)
from .utils.stream_usage import record_stream_chunk_usage
from ..utils.check_in import normalize_check_in_interval

def _language_names(interpreter):
    """Lower-case names of the terminal's supported languages."""
    return [
        getattr(lang, "name", "").lower()
        for lang in getattr(interpreter.terminal, "languages", [])
        if getattr(lang, "name", None)
    ]


# Models trained on Claude Code/Codex-style tools often call a language name
# (`bash`, `python`, `javascript`) directly instead of `execute`. Treat those as
# execute calls in that language, so the stored history is rewritten to the
# shape the model should have used.
_LANGUAGE_TOOL_ALIASES = {
    "bash": "bash",
    "sh": "bash",
    "shell": "bash",
    "zsh": "bash",
    "python": "python",
    "python3": "python",
    "py": "python",
    "javascript": "javascript",
    "js": "javascript",
    "node": "javascript",
    "ruby": "ruby",
    "rb": "ruby",
    "perl": "perl",
    "pl": "perl",
    "r": "r",
    "java": "java",
    "powershell": "powershell",
    "pwsh": "powershell",
    "html": "html",
    "react": "react",
    "applescript": "applescript",
    "cmd": "cmd",
    "augeas": "augeas",
}


def _language_tool_alias(function_name, interpreter):
    """The execute language a language-named tool call stands for, or None."""
    name = (function_name or "").strip().lower()
    valid = set(_language_names(interpreter))
    target = _LANGUAGE_TOOL_ALIASES.get(name)
    if target and target in valid:
        return target
    if name in valid:
        return name
    return None


def _alias_code_and_language(function_name, interpreter, raw_arguments):
    """(code, language) for a language-named tool call, or (None, None)."""
    alias = _language_tool_alias(function_name, interpreter)
    if alias is None:
        return None, None
    arguments = raw_arguments
    if isinstance(arguments, str):
        parsed = parse_partial_json(arguments)
        if parsed is None:
            return arguments, alias
        arguments = parsed
    if isinstance(arguments, str):
        return arguments, alias
    if isinstance(arguments, dict):
        code = None
        for key in ("code", "command", "cmd", "input", "script", "source"):
            value = arguments.get(key)
            if isinstance(value, str) and value:
                code = value
                break
        language = arguments.get("language")
        if not isinstance(language, str) or language.lower() not in set(
            _language_names(interpreter)
        ):
            language = alias
        return (code if code is not None else ""), language
    return "", alias


def _stored_call_chunks(name, raw_arguments, tool_call_id, error_msg):
    """The model's rejected call plus its error, or an assistant error without an id."""
    if tool_call_id and isinstance(tool_call_id, str) and tool_call_id.strip():
        yield {
            "role": "assistant",
            "type": "tool_call",
            "tool_call_id": tool_call_id,
            "name": name,
            "arguments": (
                raw_arguments
                if isinstance(raw_arguments, str)
                else json.dumps(raw_arguments)
            ),
            "content": "",
        }
        yield {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "type": "message",
            "content": error_msg,
        }
    else:
        yield {
            "role": "assistant",
            "type": "message",
            "content": f"**Error:** {error_msg}",
        }



tool_schema = {
    "type": "function",
    "function": {
        "name": "execute",
        "description": (
            "Executes code on the user's machine **in the user's local environment** and returns the output. "
            "Provide `code` before `language` in the arguments."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "The command or program to execute (required). This is the payload; "
                        "`language` is only the enum name. For persistent-session languages, "
                        "append only the next missing operation to the live session; reuse "
                        "live imports, variables, functions, directories, or environment state "
                        "already established. Python is the next cell in the same Jupyter/IPython "
                        "kernel. For stateless/display-only languages, send the complete code."
                    ),
                },
                "language": {
                    "type": "string",
                    "description": (
                        "The programming language to execute. Must be one of the enum "
                        "values; this is the language name, never the command or code."
                    ),
                    "enum": [
                        # This will be filled dynamically with the languages OI has access to.
                    ],
                },
                "check_in_interval": {
                    "type": "number",
                    "minimum": 0,
                    "description": (
                        "Optional for long-running commands: seconds without new output "
                        "before the model is asked whether to keep waiting or kill the "
                        "command. Default 120. Set 0 to disable. Use a short interval for "
                        "a command expected to finish quickly and a longer one for a known "
                        "long job; a check-in may extend it."
                    ),
                },
            },
            "required": ["code", "language"],
        },
    },
}

from ..tools.file_edit import EDIT_LANGUAGES

EDIT_LANGUAGES_ENUM = sorted(EDIT_LANGUAGES)

# Raster image formats supported by view_image (vision APIs and Pillow). PDF and other documents are not supported.
VIEW_IMAGE_ALLOWED_EXTENSIONS = frozenset({"png", "jpg", "jpeg", "gif", "webp", "bmp"})

view_image_tool_schema = {
    "type": "function",
    "function": {
        "name": "view_image",
        "description": "Load an image from disk so you can see it. Your vision is better than OCR: prefer this tool over installing/using OCR (Tesseract, pytesseract) to read image files. Only for files that actually exist on the user's machine at an absolute path they gave you or that code wrote. Do not invent paths (e.g. /mnt/data/, /tmp/placeholder). If the user already attached an image in this chat (inline / base64), describe that attachment directly—do not call view_image. Supported formats: PNG, JPEG, GIF, WebP, BMP. PDF is not supported. Path must be absolute (Windows: r'C:\\Users\\...', Mac/Linux: '/home/...').",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute path to an image file. Supported: PNG, JPEG, GIF, WebP, BMP. Must be an absolute path.",
                },
            },
            "required": ["path"],
        },
    },
}


edit_tool_schema = {
    "type": "function",
    "function": {
        "name": "edit",
        "description": (
            "Edit or create a file at an absolute path. "
            "Provide `code`, then `language`, then `target` in the arguments.\n"
            "Languages:\n"
            "  write — code is the full file body (UTF-8): creates the file, or REPLACES it if it exists (the user is shown the diff and must approve first).\n"
            "  sed   — one-line s/// substitutions only; several s/// lines are fine, but a/i/c "
            "insert blocks are not (use gawk or patch). sed is line-oriented: a pattern spanning "
            "a newline never matches, while a multi-line REPLACEMENT (with \\n) is fine. In the "
            "replacement, & expands to the whole match (write \\& for a literal ampersand) and "
            "\\1-\\9 are the capture groups. [abc] is a character class, not a literal string — "
            "escape as \\[string\\]. BRE: bare + is a literal plus, \\+ is the one-or-more "
            "quantifier, so use \\+ only when you mean repetition. If the text contains /, pick a "
            "different delimiter up front (s|old|new|) rather than escaping.\n"
            "  gawk  — GNU awk filter: the program must print the new file to stdout for every "
            "input line (use { print }, or a pattern block ending in next), otherwise lines "
            "disappear. An END-only program replaces the whole file. Rules run once per line, so "
            "print each line exactly once — a pattern block that prints and falls through "
            "duplicates it.\n"
            "  jq    — jq filter for JSON files (in-place). Wrap if-expressions in parentheses in object literals.\n"
            "  yq    — yq (mikefarah) expression (multi-line OK). Supports YAML, JSON, TOML, XML, CSV, "
            "properties files.\n"
            "  poke  — GNU poke statements for binary files; the file is auto-opened (never use .file) and statements apply in place. Addresses are offsets WITH a unit suffix, never bare integers (a bare 0 fails with 'expected offset, got int'): #b counts bits, #B counts bytes, so byte N is N#B, i.e. 8*N#b. Example: uint8 @ 0#B = 0x5A; sets the first byte to 'Z'.\n"
            "  append — code is appended verbatim to the end of the file (file must exist). "
            "No separator newline is added: when the file does not end with a blank line, "
            "start code with \\n (e.g. '\\n## Header\\n...') or the text runs onto the last line. "
            "Line endings are converted to match the file (CRLF preserved).\n"
            "  patch — a BARE unified diff: '--- <file>' / '+++ <file>' header lines then @@ hunks. "
            "Do NOT wrap it in '*** Begin Patch' / '*** Update File:' / '*** End Patch' — patch "
            "cannot read that envelope and reports 'Only garbage was found in the patch input'. "
            "Hunk headers must carry exact counts (@@ -start,count +start,count @@) that match the "
            "file. Give each hunk at least 3 context lines before AND after the change: a hunk whose "
            "last line is an addition is only accepted at true end-of-file, because with no trailing "
            "context patch cannot tell where the change belongs. Number hunk starts against the file "
            "as it is NOW (re-read it if you patched it earlier in this turn); patch applies later "
            "hunks against the already-patched file and searches with an offset.\n"
            "Rules: target must be an absolute path for this OS (C:/... on Windows, /... on Mac/Linux — never Git Bash /c/... style). Never wrap these in bash."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "File body (write) or language-specific edit code",
                },
                "language": {
                    "type": "string",
                    "enum": EDIT_LANGUAGES_ENUM,
                    "description": "write | sed | gawk | jq | yq | poke | append | patch",
                },
                "target": {
                    "type": "string",
                    "description": "Absolute path to the file",
                },
            },
            "required": ["code", "language", "target"],
        },
    },
}


def generate_tool_id(tool_id_num, model=None):
    """
    Generate a tool call ID. For Mistral models, uses 9-character alphanumeric format.
    For other models, uses the original format.

    Mistral requires tool call IDs to match: ^[a-zA-Z0-9]{9}$
    See: https://github.com/mistralai/mistral-common/blob/21ee9f6cee3441e9bb1e6ed2d10173f90bd9b94b/src/mistral_common/protocol/instruct/validator.py#L309
    """
    # Check if this is a Mistral model
    is_mistral = model and ("mistral" in model.lower() or "devstral" in model.lower())

    if is_mistral:
        # Mistral requires exactly 9 alphanumeric characters
        import string
        # Base36: 0-9, a-z (36 characters total)
        base36_chars = string.digits + string.ascii_lowercase
        num = tool_id_num
        suffix = ""
        for _ in range(5):  # 5 digits to make total 9 chars (4 for "tool" + 5 for number)
            suffix = base36_chars[num % 36] + suffix
            num //= 36
        return f"tool{suffix}"
    else:
        # Original format for other models
        return f"toolu_{tool_id_num}"


def _inline_user_image_in_turn_after_last_assistant_text(messages):
    """
    True if any user message after the last assistant *text* reply includes an image_url
    part. Those images are already on the API request; offering view_image spuriously leads
    models to hallucinate filesystem paths (e.g. /mnt/data/image.png) and fail vision.
    """
    last_text_i = -1
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        if isinstance(c, str) and c.strip():
            last_text_i = i
            break
    for m in messages[last_text_i + 1 :]:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for part in c:
            if isinstance(part, dict) and part.get("type") == "image_url":
                return True
    return False


def user_attached_image_in_current_turn(messages):
    """
    True if a user-attached image is already in the current turn.

    This is the LMC counterpart of ``_inline_user_image_in_turn_after_last_assistant_text``.
    It must run before conversion, where the image is still an LMC message and can be
    distinguished from the image injected after a successful ``view_image`` call (marked
    ``viewed_image=True``). Without that distinction, viewing one image hides ``view_image``
    from the schema and the model cannot view another image in the same turn.
    """
    last_text_i = -1
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") != "assistant" or m.get("type") != "message":
            continue
        c = m.get("content")
        if isinstance(c, str) and c.strip():
            last_text_i = i
            break
    for m in messages[last_text_i + 1 :]:
        if m.get("role") != "user" or m.get("type") != "image":
            continue
        if m.get("format") == "description" or m.get("viewed_image") is True:
            continue
        return True
    return False


def merge_consecutive_assistant_messages(messages):
    """Collapse runs of consecutive ``assistant`` messages into single turns.

    A tool-calling turn is stored internally as two assistant messages: a
    content-only preamble (the model narrating its plan) and a separate message
    carrying ``tool_calls`` with empty content and a copy of the reasoning. That
    split shape is not canonical for OpenAI-compatible providers and is actively
    harmful on DeepSeek V4: its chat template emits the ``<|Assistant|>``
    transition token only after user/developer turns, so a second consecutive
    assistant renders with orphaned thinking content and unbalanced think tags.
    The corrupted encoding accumulates across tool rounds and makes the model
    spill paraphrased inner-monologue into the content channel (the repeated
    "Let me do X ... Go ... Write" padding) before it finally emits a tool call.

    Merging restores the canonical single-turn shape the model was trained on:
    ``reasoning_content`` + ``content`` + ``tool_calls`` under one assistant
    message. Content and reasoning are joined with a blank line, and identical
    adjacent reasoning (from our own propagation) is de-duplicated; tool calls
    are concatenated in order.
    """
    merged = []
    for message in messages:
        prev = merged[-1] if merged else None
        if (
            message.get("role") == "assistant"
            and prev is not None
            and prev.get("role") == "assistant"
        ):
            # content: join the non-empty parts, preserving order
            parts = [
                p
                for p in (prev.get("content"), message.get("content"))
                if isinstance(p, str) and p.strip()
            ]
            if parts:
                prev["content"] = "\n\n".join(parts)

            # reasoning: join distinct parts, dropping the duplicate that our
            # propagation copies onto the tool_calls message
            rparts = []
            for r in (prev.get("reasoning_content"), message.get("reasoning_content")):
                if isinstance(r, str) and r.strip() and (not rparts or rparts[-1] != r):
                    rparts.append(r)
            if rparts:
                prev["reasoning_content"] = "\n\n".join(rparts)

            # tool_calls: concatenate in order
            if message.get("tool_calls"):
                prev["tool_calls"] = (prev.get("tool_calls") or []) + message["tool_calls"]

            continue
        merged.append(dict(message))
    return merged


def _merge_user_content(first, second):
    """Combine two user message contents, preserving order and image parts.

    Plain strings are joined with a blank line. If either side is multimodal
    (a list of content parts), both sides are normalized to part lists and
    concatenated so text and image parts keep their original order.
    """
    if isinstance(first, str) and isinstance(second, str):
        parts = [p for p in (first, second) if p and p.strip()]
        return "\n\n".join(parts)

    def to_parts(content):
        if content is None:
            return []
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content else []
        return list(content)

    return to_parts(first) + to_parts(second)


def merge_consecutive_user_messages(messages):
    """Collapse runs of consecutive ``user`` messages into single turns.

    DeepSeek's chat format expects interleaved roles: "deepseek-reasoner does
    not support successive user or assistant messages ... interleave the
    user/assistant messages" (deepseek-ai/DeepSeek-R1#21). Successive same-role
    messages are rejected by some DeepSeek endpoints and, on relays that
    tolerate them, still distort the chat template and the thinking-mode
    reasoning concatenation (the docs describe reasoning as spanning "between
    two user messages").

    OI naturally produces them: resuming a saved session appends a
    ``SYSTEM ALERT`` user message, and attaching an image appends the path as a
    text user message plus the image itself, yielding runs of 2-5 user messages.
    Merging restores the alternating shape without dropping content or images.

    This mirrors DeepSeek's own V4.1 reference encoder: its ``merge_tool_messages``
    appends another user message's blocks onto the previous user message
    (DeepSeek-V4.1-Flash ``encoding/encoding.py``, huggingface.co/deepseek-ai).
    DeepSeek's vision guide likewise says to keep an image and its instruction in
    the same ``content`` array of a single user message.
    """
    merged = []
    for message in messages:
        prev = merged[-1] if merged else None
        if (
            message.get("role") == "user"
            and prev is not None
            and prev.get("role") == "user"
        ):
            prev["content"] = _merge_user_content(
                prev.get("content"), message.get("content")
            )
            continue
        merged.append(dict(message))
    return merged


def _pending_tool_call_id(processed_messages):
    """Id of a tool_call from the current turn that has no response yet.

    Every tool_call must be answered by exactly one tool message, and in order.
    When a result arrives whose call is the immediately preceding assistant entry
    but has not been answered, that call is the one it belongs to -- the request
    is merely ordered unusually, not missing anything. Returning that id lets
    callers pair the result with the real call instead of inventing a second
    one.

    Only the current turn is considered. Models routinely reuse the same id on
    every turn (typically "toolu_1"), so a response from an earlier turn would
    otherwise make the current call look already-answered and cause a spurious
    synthetic call. The turn starts at the last user message, which is also
    where the provider's own ordering rules begin.
    """
    turn_start = 0
    for i in range(len(processed_messages) - 1, -1, -1):
        if processed_messages[i].get("role") == "user":
            turn_start = i
            break
    turn = processed_messages[turn_start:]

    answered = {m.get("tool_call_id") for m in turn if m.get("role") == "tool"}
    for entry in reversed(turn):
        calls = entry.get("tool_calls") or []
        if calls:
            for call in calls:
                if call.get("id") not in answered:
                    return call.get("id")
            return None
        if entry.get("role") == "assistant":
            return None
    return None


def process_messages(messages, model=None):
    processed_messages = []
    last_tool_id = 0

    i = 0
    while i < len(messages):
        message = messages[i]

        if message.get("function_call"):
            last_tool_id += 1
            tool_id = generate_tool_id(last_tool_id, model)

            # Convert function_call to tool_calls
            function = message.pop("function_call")
            # Some providers (e.g. Alibaba via OpenRouter) require function.arguments to be valid JSON string.
            args = function.get("arguments")
            if isinstance(args, dict):
                function = {**function, "arguments": json.dumps(args)}
            message["tool_calls"] = [
                {"id": tool_id, "type": "function", "function": function}
            ]
            processed_messages.append(message)

            # Process the next message if it's a function response
            if i + 1 < len(messages) and messages[i + 1].get("role") == "function":
                next_message = messages[i + 1].copy()
                next_message["role"] = "tool"
                next_message["tool_call_id"] = tool_id
                processed_messages.append(next_message)
                i += 1  # Skip the next message as we've already processed it
            else:
                # Add an empty tool response if there isn't one
                processed_messages.append(
                    {"role": "tool", "tool_call_id": tool_id, "content": ""}
                )

        elif message.get("role") == "function":
            # This handles orphaned function responses: a result whose originating
            # call is missing from the request, so some providers reject it
            # ("tool" messages must follow an assistant with tool_calls).
            #
            # First, check whether the call actually IS present but out of order --
            # a trailing result whose assistant entry is the previous message. The
            # common case, and fabricating a call for it would double-count: the
            # request would carry two tool_calls and one tool response, which every
            # OpenAI-compatible endpoint rejects. Pairing it with the real call is
            # both correct and what the provider expects.
            pending_id = _pending_tool_call_id(processed_messages)
            if pending_id is not None:
                # Copy rather than mutate: callers reuse these message dicts for
                # later requests, and rewriting a stored result in place (a
                # tool_call_id that belonged to a previous turn) corrupts the
                # history for every turn after this one.
                paired = dict(message)
                paired["role"] = "tool"
                paired["tool_call_id"] = pending_id
                processed_messages.append(paired)
                i += 1
                continue

            # Genuinely orphaned: nothing in the request made this call. Do not
            # invent an execute(pass) call — the model sees fake calls in its
            # history and imitates them. With no tool role there is nothing for
            # the provider to pair, so surface the output as a message instead.
            processed_messages.append(
                {
                    "role": "assistant",
                    "content": "[tool output without a matching call] "
                    + str(message.get("content", "")),
                }
            )
            i += 1
            continue

        elif message.get("role") == "tool":
            # Tool messages must follow an assistant message with tool_calls.
            # A result whose call was never stored (an unsupported or malformed
            # call) used to get a synthetic execute(pass) in front of it; the
            # model then saw and imitated that fake call. Surface the output as
            # a message instead — no tool role means nothing to pair.
            prev = processed_messages[-1] if processed_messages else None
            if not prev or "tool_calls" not in prev or not prev.get("tool_calls"):
                processed_messages.append(
                    {
                        "role": "assistant",
                        "content": "[tool output without a matching call] "
                        + str(message.get("content", "")),
                    }
                )
                i += 1
                continue
            processed_messages.append(message)

        else:
            # For non-tool-related messages, just add them as is
            processed_messages.append(message)

        i += 1

    processed_messages = merge_consecutive_assistant_messages(processed_messages)
    processed_messages = merge_consecutive_user_messages(processed_messages)
    return answer_dangling_tool_calls(processed_messages)


def answer_dangling_tool_calls(messages):
    """Give every unanswered ``tool_calls`` entry a ``tool`` response.

    The loop above repairs a tool *response* with no matching call. This handles
    the opposite: a call with no response. That state is what a turn interrupted
    mid-execution leaves in the history -- the model emitted a call, the user
    stopped it before the result was stored, and a later turn (notably the first
    one after ``--conversations`` resumes a session) replays that assistant
    message. Every OpenAI-compatible validator requires each ``tool_calls`` entry
    to be followed by a ``tool`` message with the same ``tool_call_id``, so the
    replayed request is rejected as invalid (a 400) before the model sees any of
    it. Nothing about the conversation is wrong; the history is simply unfinished.

    The inserted response says the call was interrupted. It must not read as a
    successful result, or the model will reason from an outcome that never
    happened.
    """
    answered = {
        m.get("tool_call_id")
        for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id")
    }
    repaired = []
    index = 0
    while index < len(messages):
        message = messages[index]
        repaired.append(message)
        index += 1
        if not message.get("tool_calls"):
            continue
        # Responses to this call sit in the tool messages that immediately
        # follow it; carry them through first so synthetic ones land after the
        # real results rather than in front of them.
        real = []
        while index < len(messages) and messages[index].get("role") == "tool":
            real.append(messages[index])
            index += 1
        repaired.extend(real)
        for call in message["tool_calls"]:
            call_id = call.get("id")
            if not call_id or call_id in answered:
                continue
            answered.add(call_id)
            repaired.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": (
                        "Interrupted: this tool call was never executed. Its result "
                        "does not exist. Re-issue the call if you still need it."
                    ),
                }
            )
    return repaired


def build_request_tools(interpreter, messages=None, lmc_messages=None):
    """Build the ``tools`` array sent on the chat completions API request (deep copy)."""
    import copy

    languages = interpreter.terminal.languages
    execute_tool = copy.deepcopy(tool_schema)
    execute_tool["function"]["parameters"]["properties"]["language"]["enum"] = [
        lang.name.lower() for lang in languages
    ]
    execute_tool["function"]["parameters"]["properties"]["language"]["description"] = (
        format_language_selector_description(languages)
    )
    execute_tool["function"]["description"] = (
        execute_tool["function"]["description"].rstrip()
        + "\n\n"
        + format_execute_language_description(languages)
    )
    tools = [execute_tool, copy.deepcopy(edit_tool_schema)]
    if getattr(interpreter.llm, "supports_vision", None) is True:
        if lmc_messages is not None:
            inline_user_image = user_attached_image_in_current_turn(lmc_messages)
        elif messages is not None:
            inline_user_image = _inline_user_image_in_turn_after_last_assistant_text(
                messages
            )
        else:
            inline_user_image = False
        if not inline_user_image:
            tools.append(copy.deepcopy(view_image_tool_schema))
    return tools


def run_tool_calling_llm(llm, request_params):
    ## Setup

    # Check verbose flag for debug output
    verbose = llm.interpreter.verbose or llm.interpreter.debug

    if verbose:
        print(f"[DEBUG] run_tool_calling_llm called with model: {llm.model}", flush=True)
        if "reasoning" in request_params:
            print(f"[DEBUG] reasoning parameter: {request_params['reasoning']}", flush=True)

    request_params["tools"] = build_request_tools(
        llm.interpreter,
        messages=request_params["messages"],
        lmc_messages=getattr(llm.interpreter, "messages", None),
    )

    # Append tool-calling-specific instructions to the system message (analogous to
    # how run_text_llm appends execution_instructions in markdown/no-functions mode).
    if llm.tool_calling_instructions and request_params["messages"]:
        request_params["messages"][0]["content"] += "\n" + llm.tool_calling_instructions

    if request_params["messages"]:
        llm.interpreter._last_rendered_system_message = request_params["messages"][0][
            "content"
        ]

    request_params["messages"] = process_messages(request_params["messages"], model=llm.model)

    # # This makes any role: tool have the ID of the last tool call
    # last_tool_id = 0
    # for i, message in enumerate(request_params["messages"]):
    #     if "function_call" in message:
    #         last_tool_id += 1
    #         function = message.pop("function_call")
    #         message["tool_calls"] = [
    #             {
    #                 "id": "toolu_" + str(last_tool_id),
    #                 "type": "function",
    #                 "function": function,
    #             }
    #         ]
    #     if message["role"] == "function":
    #         if i != 0 and request_params["messages"][i - 1]["role"] == "tool":
    #             request_params["messages"][i]["content"] += message["content"]
    #             message = None
    #         else:
    #             message["role"] = "tool"
    #             message["tool_call_id"] = "toolu_" + str(last_tool_id)
    # request_params["messages"] = [m for m in request_params["messages"] if m != None]

    # This adds an empty tool response for any tool call without a tool response
    # new_messages = []
    # for i, message in enumerate(request_params["messages"]):
    #     new_messages.append(message)
    #     if "tool_calls" in message:
    #         tool_call_id = message["tool_calls"][0]["id"]
    #         if not any(
    #             m
    #             for m in request_params["messages"]
    #             if m.get("role") == "tool" and m.get("tool_call_id") == tool_call_id
    #         ):
    #             new_messages.append(
    #                 {"role": "tool", "tool_call_id": tool_call_id, "content": ""}
    #             )
    # request_params["messages"] = new_messages

    # messages = request_params["messages"]
    # for i in range(len(messages)):
    #     if messages[i]["role"] == "user" and isinstance(messages[i]["content"], list):
    #         # Found an image from the user
    #         image_message = messages[i]
    #         j = i + 1
    #         while j < len(messages) and messages[j]["role"] == "tool":
    #             # Move the image down until it's after all the role: tools
    #             j += 1
    #         messages.insert(j, image_message)
    #         del messages[i]
    # request_params["messages"] = messages

    # Add OpenAI's recommended function message
    # request_params["messages"][0][
    #     "content"
    # ] += "\nUse ONLY the function you have been provided with — 'execute(language, code)'."

    ## Convert output to LMC format

    accumulated_deltas = {}
    language = None
    code = ""
    function_call_detected = False
    accumulated_review = ""
    review_category = None
    buffer = ""
    content_yielded_during_streaming = False  # Track if content was already yielded
    has_reasoning_content = False  # Track if we have reasoning_content (to delay content output)
    reasoning_streamed = False  # True if we yielded reasoning during the stream (so post-stream only yields remainder)
    reasoning_replace_yielded = False  # True after we yield the replace chunk (must happen before first content chunk)
    reasoning_filter = FillerLineFilter()  # Drops filler-only reasoning lines from the live stream

    for chunk in llm.completions(**request_params):
        record_stream_chunk_usage(llm, chunk)

        if "choices" not in chunk or len(chunk["choices"]) == 0:
            # This happens sometimes
            continue

        raw_delta = chunk["choices"][0]["delta"]

        # Normalize delta to dict immediately - LiteLLM may return Pydantic objects
        # This ensures all code paths work with plain dicts consistently
        delta = normalize_delta_to_dict(raw_delta)

        # Content in a delta of its own after a tool call is a judge layer's
        # review of the code (see below). Content packed into the *same* delta
        # as the tool call carries no such ordering: providers that collapse a
        # turn into a single message (litellm's ollama_chat and Gemini
        # builders) put the assistant's own text there. Position cannot tell
        # the two apart once the message is collapsed, so the review tags do.
        content_is_review = function_call_detected

        # Mark if we see tool_calls (but don't try to parse incomplete streaming data)
        if "tool_calls" in delta and delta["tool_calls"]:
            # Mark that a usable call is present for the review/auth layer.
            # Conversion itself happens after the stream completes. Content
            # packed into the *same* delta as a tool call carries no ordering,
            # so the verdict tags classify it — independently for every such
            # delta, not just the first. A later delta mixing the assistant's
            # narration with a tool-call continuation must not inherit review
            # status from the earlier call.
            content = delta.get("content")
            if content:
                # A review already opened by an earlier content-only delta must
                # stay a review even when the body arrives with a later
                # tool-call fragment and contains no opening tag itself.
                content_is_review = review_category is not None or any(
                    tag in content for tag in ["<safe>", "<warning>", "<unsafe>"]
                )
            for tool_call in delta["tool_calls"]:
                function = (
                    tool_call.get("function")
                    if isinstance(tool_call, dict)
                    else getattr(tool_call, "function", None)
                )
                if not function:
                    continue
                if isinstance(function, dict):
                    name = function.get("name")
                    arguments = function.get("arguments")
                else:
                    name = getattr(function, "name", None)
                    arguments = getattr(function, "arguments", None)
                if not name and not arguments:
                    # An entry with neither a name nor arguments (including
                    # empty strings) carries nothing to merge; keep scanning
                    # the list for a usable entry rather than selecting this
                    # one.
                    continue
                function_call_detected = True
                break

        # Accumulate deltas
        # Note: merge_deltas now handles lists (like tool_calls) properly
        # We accumulate everything during streaming, but only parse after stream completes
        accumulated_deltas = merge_deltas(accumulated_deltas, delta)

        # Track if we have reasoning_content (even if incomplete) - this will delay content output
        if "reasoning_content" in accumulated_deltas and accumulated_deltas.get("reasoning_content"):
            has_reasoning_content = True

        # Stream reasoning_content token-by-token as it arrives. After the stream
        # completes a replace chunk is yielded so the rich display and stored message
        # get clean blockquote formatting. Plain-text mode skips the replace chunk and
        # uses the streamed tokens directly.
        if "reasoning_content" in delta and delta["reasoning_content"]:
            new_chunk = delta["reasoning_content"]
            if isinstance(new_chunk, str):
                reasoning_streamed = True
                cleaned = reasoning_filter.feed(new_chunk)
                if cleaned:
                    yield {"role": "assistant", "type": "message", "format": "reasoning", "content": cleaned}

        if "content" in delta and delta["content"]:
            # Reasoning must finish printing before the reply starts.
            remainder = reasoning_filter.flush()
            if remainder:
                yield {"role": "assistant", "type": "message", "format": "reasoning", "content": remainder}

            if content_is_review:
                # More content after a code block? This is a code review by a judge layer.

                # print("Code safety review:", delta["content"])

                if review_category == None:
                    accumulated_review += delta["content"]

                    if "<unsafe>" in accumulated_review:
                        review_category = "unsafe"
                    if "<warning>" in accumulated_review:
                        review_category = "warning"
                    if "<safe>" in accumulated_review:
                        review_category = "safe"

                # If we have review tags, process as review
                if review_category != None:
                    for tag in [
                        "<safe>",
                        "</safe>",
                        "<warning>",
                        "</warning>",
                        "<unsafe>",
                        "</unsafe>",
                    ]:
                        delta["content"] = delta["content"].replace(tag, "")

                    if re.search("</.*>$", accumulated_review):
                        buffer += delta["content"]
                    elif buffer:
                        yield {
                            "type": "review",
                            "format": review_category,
                            "content": buffer + delta["content"],
                        }
                        buffer = ""
                    else:
                        yield {
                            "type": "review",
                            "format": review_category,
                            "content": delta["content"],
                        }
                        buffer = ""
                else:
                    # function_call_detected is True but no review tags found
                    # This might be regular content, not a review - yield it as message
                    # But only if we don't have actual tool_calls (might be false positive)
                    if not accumulated_deltas.get("tool_calls") and not accumulated_deltas.get("function_call"):
                        # Yield replace chunk before first content so reasoning block is closed with blockquotes before the response.
                        if has_reasoning_content and reasoning_streamed and not reasoning_replace_yielded:
                            full_raw = strip_filler_reasoning_lines(accumulated_deltas.get("reasoning_content") or "")
                            if isinstance(full_raw, str) and full_raw.strip():
                                yield {"role": "assistant", "type": "message", "format": "reasoning", "content": full_raw.rstrip() + "\n\n", "replace": True}
                            reasoning_replace_yielded = True
                        # No actual tool calls, so this is just regular content. Stream it;
                        # reasoning (if any) was already streamed first by the provider.
                        yield {"role": "assistant", "type": "message", "content": delta["content"]}
                        content_yielded_during_streaming = True

            else:
                # Yield replace chunk before first content so reasoning block is closed with blockquotes before the response.
                if has_reasoning_content and reasoning_streamed and not reasoning_replace_yielded:
                    full_raw = strip_filler_reasoning_lines(accumulated_deltas.get("reasoning_content") or "")
                    if isinstance(full_raw, str) and full_raw.strip():
                        yield {"role": "assistant", "type": "message", "format": "reasoning", "content": full_raw.rstrip() + "\n\n", "replace": True}
                    reasoning_replace_yielded = True
                # Stream content as it arrives; reasoning (if any) already streamed first.
                yield {"role": "assistant", "type": "message", "content": delta["content"]}
                content_yielded_during_streaming = True

        if (
            accumulated_deltas.get("function_call")
            and "name" in accumulated_deltas["function_call"]
            and (
                accumulated_deltas["function_call"]["name"] == "python"
                or accumulated_deltas["function_call"]["name"] == "functions"
            )
        ):
            if language is None:
                language = "python"

            # Pull the code string straight out of the "arguments" string
            arguments_str = accumulated_deltas["function_call"]["arguments"]
            # Ensure arguments is a string before slicing
            if isinstance(arguments_str, str):
                code_delta = arguments_str[len(code) :]
                # Update the code
                code = arguments_str
                # Yield the delta
                if code_delta:
                    yield {
                        "role": "assistant",
                        "type": "code",
                        "format": language,
                        "content": code_delta,
                    }

        if (
            accumulated_deltas.get("function_call")
            and "arguments" in accumulated_deltas["function_call"]
            and accumulated_deltas["function_call"]["arguments"]
        ):
            if "arguments" in accumulated_deltas["function_call"]:
                arguments = accumulated_deltas["function_call"]["arguments"]
                arguments = parse_partial_json(arguments)
                if isinstance(arguments, dict):
                    # Some providers escape the JSON a second time; without
                    # this the `language`/`code` lookups below miss and the
                    # call is dropped for the cost of a turn (#566).
                    unescaped = normalize_double_escaped_arguments(arguments)
                    if unescaped is not arguments and llm.interpreter.verbose:
                        print(
                            "Tool-call arguments arrived double-escaped; unescaped one level."
                        )
                    arguments = unescaped

                # Ensure arguments is a dictionary, not a string or None
                if not isinstance(arguments, dict):
                    arguments = None

                if arguments:
                    if (
                        language is None
                        and "language" in arguments
                        and "code"
                        in arguments  # <- This ensures we're *finished* typing language, as opposed to partially done
                        and arguments["language"]
                    ):
                        language = arguments["language"]

                    if language is not None and "code" in arguments:
                        # Ensure code is a string (some models may return other types)
                        code_value = arguments["code"]
                        if not isinstance(code_value, str):
                            # If code is not a string, skip this chunk
                            continue
                        # Calculate the delta (new characters only)
                        code_delta = code_value[len(code) :]
                        # Update the code
                        code = code_value
                        # Yield the delta
                        if code_delta:
                            yield {
                                "role": "assistant",
                                "type": "code",
                                "format": language,
                                "content": code_delta,
                            }
                else:
                    if llm.interpreter.verbose:
                        print("Arguments not a dict.")

    # Reasoning may not end with a newline; emit the held remainder before the
    # post-stream reasoning block replaces the display.
    remainder = reasoning_filter.flush()
    if remainder:
        yield {"role": "assistant", "type": "message", "format": "reasoning", "content": remainder}

    # After stream completes, convert tool_calls to function_call format if needed
    # Don't try to parse incomplete tool_calls during streaming

    # Debug: Always check what we have after stream
    has_tool_calls = "tool_calls" in accumulated_deltas and accumulated_deltas["tool_calls"]
    has_function_call = bool(accumulated_deltas.get("function_call"))
    has_content = "content" in accumulated_deltas and accumulated_deltas.get("content")

    # NOTE: llm.interpreter.verbose sometimes returns False even when --verbose flag is passed.
    # As a workaround, we check the debug attribute which is typically set alongside verbose.
    # If debug is True, we also enable verbose output for consistency.
    # This appears to be related to interpreter instance handling during profile loading.
    verbose = llm.interpreter.verbose or llm.interpreter.debug

    # Debug info only in verbose mode
    if verbose:
        print(f"[DEBUG] After stream - has_tool_calls: {has_tool_calls}, has_function_call: {has_function_call}, has_content: {bool(has_content)}", flush=True)
        print(f"[DEBUG] accumulated_deltas keys: {list(accumulated_deltas.keys())}", flush=True)
        # NOTE: Provider detection removed - OpenRouter routes to different providers (DeepInfra, Together)
        # but this information is only available in OpenRouter's API response metadata, not in LiteLLM chunks.
        # DeepInfra returns reasoning_content as separate field, Together mixes it into content.
        if has_tool_calls:
            print(f"[DEBUG] tool_calls type: {type(accumulated_deltas['tool_calls'])}, value: {json.dumps(accumulated_deltas['tool_calls'], default=str)[:1000]}", flush=True)
        if has_function_call:
            print(f"[DEBUG] function_call: {json.dumps(accumulated_deltas['function_call'], default=str)[:500]}", flush=True)
        if has_content:
            content_preview = str(accumulated_deltas.get("content", ""))[:200]
            print(f"[DEBUG] content preview: {repr(content_preview)}", flush=True)
        if "reasoning_content" in accumulated_deltas:
            reasoning_preview = str(accumulated_deltas.get("reasoning_content", ""))[:200]
            print(f"[DEBUG] reasoning_content preview: {repr(reasoning_preview)}", flush=True)

    # POST-STREAM PROCESSING: Yield in order: reasoning → content → code
    # This ensures the model's thought process is shown before actions

    # 1. REASONING: Yield reasoning_content if present (in block quotes)
    if has_reasoning_content and "reasoning_content" in accumulated_deltas and accumulated_deltas["reasoning_content"]:
        if reasoning_streamed:
            # Replace was already yielded before first content chunk; only yield if we never got any content (no content delta in stream).
            if not reasoning_replace_yielded:
                full_raw = strip_filler_reasoning_lines(accumulated_deltas.get("reasoning_content") or "")
                if isinstance(full_raw, str) and full_raw.strip():
                    yield {"role": "assistant", "type": "message", "format": "reasoning", "content": full_raw.rstrip() + "\n\n", "replace": True}
        else:
            # Provider sent reasoning only at end (e.g. no per-chunk reasoning_content); yield full block
            reasoning_content = accumulated_deltas["reasoning_content"]
            if isinstance(reasoning_content, str) and reasoning_content.strip():
                if verbose:
                    print(f"[DEBUG] reasoning_content length: {len(reasoning_content)}, preview: {repr(reasoning_content[:200])}", flush=True)
                    if "content" in accumulated_deltas:
                        print(f"[DEBUG] content length: {len(accumulated_deltas['content'])}, preview: {repr(accumulated_deltas['content'][:200])}", flush=True)

                yield {"role": "assistant", "type": "message", "format": "reasoning", "content": reasoning_content.rstrip() + "\n\n"}

    # 2. CONTENT: Yield accumulated_review or regular content
    if accumulated_review and review_category == None:
        if accumulated_review.strip():
            yield {"role": "assistant", "type": "message", "content": accumulated_review}
    elif "content" in accumulated_deltas and accumulated_deltas["content"]:
        content = accumulated_deltas["content"]
        if not accumulated_deltas.get("function_call") and not accumulated_deltas.get("tool_calls"):
            if content.strip() and not content_yielded_during_streaming:
                yield {"role": "assistant", "type": "message", "content": content}

    # 3. Finally, process and yield code blocks (function_call/tool_calls)
    tool_call_id_for_error = None  # Store tool_call_id in case we need to yield error as tool response
    if "tool_calls" in accumulated_deltas and accumulated_deltas["tool_calls"]:
        if not accumulated_deltas.get("function_call"):
            # Try to convert tool_calls to function_call format now that stream is complete
            tool_calls = accumulated_deltas["tool_calls"]

            # Debug: log what we received (only in verbose mode)
            if llm.interpreter.verbose:
                print(f"[DEBUG] Converting tool_calls after stream. tool_calls type: {type(tool_calls)}, value: {json.dumps(tool_calls, default=str)[:500]}", flush=True)

            if isinstance(tool_calls, list) and len(tool_calls) > 0:
                converted_call = None
                selected_tool_call = None
                for tool_call in tool_calls:
                    # Entries arrive as objects (with .function) or plain dicts
                    # depending on the provider/litellm version.
                    function = (
                        tool_call.get("function")
                        if isinstance(tool_call, dict)
                        else getattr(tool_call, "function", None)
                    )
                    if not function:
                        continue
                    if isinstance(function, dict):
                        name = function.get("name")
                        arguments = function.get("arguments")
                    else:
                        name = getattr(function, "name", None)
                        arguments = getattr(function, "arguments", None)
                    if not name and not arguments:
                        # An entry with neither a name nor arguments (including
                        # empty strings) carries nothing to merge; keep scanning
                        # for a usable entry.
                        continue
                    if name is not None:
                        # Only the first named call is executed; later named
                        # entries are separate parallel calls.
                        if converted_call is None:
                            converted_call = {"name": name, "arguments": arguments}
                            selected_tool_call = tool_call
                    elif converted_call is not None:
                        # Arguments-only continuation of the selected call.
                        if isinstance(
                            converted_call.get("arguments"), str
                        ) and isinstance(arguments, str):
                            converted_call["arguments"] += arguments

                if converted_call is not None:
                    accumulated_deltas["function_call"] = converted_call
                    function_call_detected = True
                    if isinstance(selected_tool_call, dict) and "id" in selected_tool_call:
                        tool_call_id_for_error = selected_tool_call["id"]
                    elif hasattr(selected_tool_call, "id"):
                        tool_call_id_for_error = selected_tool_call.id
                    if llm.interpreter.verbose:
                        print(
                            f"[DEBUG] Converted tool_call to function_call: name={converted_call['name']}",
                            flush=True,
                        )
                else:
                    # No entry carried a usable function, and the raw tool_calls
                    # list is nothing the merge step can consume.
                    accumulated_deltas.pop("tool_calls", None)

    # Process the converted function_call (if any) to yield code
    if accumulated_deltas.get("function_call"):
        function_call = accumulated_deltas["function_call"]
        function_name = function_call.get("name", "")

        # If we don't have tool_call_id yet, try to extract it from the last assistant message
        if not tool_call_id_for_error:
            # Look at the last message in the conversation to find tool_call_id
            messages = request_params.get("messages", [])
            for message in reversed(messages):
                if message.get("role") == "assistant" and "tool_calls" in message:
                    tool_calls = message["tool_calls"]
                    if isinstance(tool_calls, list) and len(tool_calls) > 0:
                        tool_call = tool_calls[0]
                        if isinstance(tool_call, dict) and "id" in tool_call:
                            tool_call_id_for_error = tool_call["id"]
                            break
                        elif hasattr(tool_call, "id"):
                            tool_call_id_for_error = tool_call.id
                            break

        # Ensure tool_call_id is a non-empty string if we have it
        if tool_call_id_for_error and not isinstance(tool_call_id_for_error, str):
            tool_call_id_for_error = str(tool_call_id_for_error)
        if tool_call_id_for_error == "":
            tool_call_id_for_error = None

        # A language-named direct tool call (bash, python, javascript, ...) is a
        # common model habit; treat it as execute in that language and rewrite
        # the stored history to that shape.
        alias_code, alias_language = _alias_code_and_language(
            function_name, llm.interpreter, function_call.get("arguments")
        )
        if alias_language is not None:
            function_name = "execute"
            alias_arguments = {
                "code": alias_code or "",
                "language": alias_language,
            }
            raw_alias_arguments = function_call.get("arguments")
            if isinstance(raw_alias_arguments, str):
                raw_alias_arguments = parse_partial_json(raw_alias_arguments)
            if isinstance(raw_alias_arguments, dict):
                interval = raw_alias_arguments.get("check_in_interval")
                if interval is not None:
                    alias_arguments["check_in_interval"] = interval
            function_call = {
                "name": "execute",
                "arguments": json.dumps(alias_arguments),
            }

        # Only "execute" is supported as a direct tool call.
        if function_name == "execute":
            raw_arguments = function_call.get("arguments")
            arguments = raw_arguments
            if isinstance(arguments, str):
                arguments = parse_partial_json(arguments)
            if isinstance(arguments, dict):
                # Some providers escape the JSON a second time; without this
                # the `language`/`code` lookups below miss and the call is
                # dropped for the cost of a turn (#566).
                unescaped = normalize_double_escaped_arguments(arguments)
                if unescaped is not arguments and llm.interpreter.verbose:
                    print(
                        "Tool-call arguments arrived double-escaped; unescaped one level."
                    )
                arguments = unescaped

            # Validate arguments and yield code, or yield error as tool response
            if isinstance(arguments, dict):
                valid_languages = set(_language_names(llm.interpreter))
                raw_language = arguments.get("language")
                forced_error = None
                if raw_language is not None and (
                    not isinstance(raw_language, str)
                    or raw_language.lower() not in valid_languages
                ):
                    # Never guess the language. A command or program in
                    # `language` (observed on opencode_go/deepseek-v4.1-flash)
                    # could behave differently under a guessed one; reject it
                    # and let the model send the fields the schema asks for.
                    shown = raw_language
                    if len(shown) > 120:
                        # Don't echo a whole program back into context.
                        shown = shown[:117] + "..."
                    forced_error = (
                        f"Invalid execute call: `language` must be one of "
                        f"{', '.join(sorted(valid_languages))}, but got "
                        f"{shown!r}. The command or program belongs in `code`."
                    )
                    arguments = {}
                    language = None
                if language is None and "language" in arguments and "code" in arguments and arguments["language"]:
                    language = arguments["language"]

                if language is not None and "code" in arguments:
                    code_value = arguments["code"]
                    if isinstance(code_value, str):
                        # Yield the full code (since we converted after stream, code variable is empty)
                        if code_value:
                            code_chunk = {
                                "role": "assistant",
                                "type": "code",
                                "format": language,
                                "content": code_value,
                            }
                            if arguments.get("check_in_interval") is not None:
                                code_chunk["check_in_interval"] = (
                                    normalize_check_in_interval(
                                        arguments["check_in_interval"]
                                    )
                                )
                            yield code_chunk
                        else:
                            # Empty code - yield error as tool response
                            error_msg = "Invalid execute call: code is empty"
                            yield from _stored_call_chunks(function_name, raw_arguments, tool_call_id_for_error, error_msg)
                            if verbose:
                                print(f"[ERROR] {error_msg}. Arguments: {json.dumps(arguments, default=str)}", flush=True)
                    else:
                        # Code is not a string - yield error as tool response
                        error_msg = f"Invalid execute call: code must be a string, got {type(code_value).__name__}"
                        yield from _stored_call_chunks(function_name, raw_arguments, tool_call_id_for_error, error_msg)
                        if verbose:
                            print(f"[ERROR] {error_msg}. Arguments: {json.dumps(arguments, default=str)}", flush=True)
                else:
                    # Missing language or code - yield error as tool response
                    error_msg = forced_error or (
                        "Invalid execute call: expected both `language` and `code`. "
                        f"Got keys: {list(arguments.keys())}. "
                        f"`language` must be one of: "
                        f"{', '.join(sorted(valid_languages))}; put the command or "
                        "program in `code`, not in `language`."
                    )
                    if verbose:
                        print(f"[ERROR] {error_msg}. Arguments: {json.dumps(arguments, default=str)}", flush=True)
                        print(f"[ERROR] tool_call_id_for_error: {repr(tool_call_id_for_error)}, type: {type(tool_call_id_for_error)}", flush=True)

                    yield from _stored_call_chunks(function_name, raw_arguments, tool_call_id_for_error, error_msg)
            else:
                # Arguments is not a dict - yield error as tool response
                error_msg = f"Invalid execute call: arguments must be a dict, got {type(arguments).__name__}"
                yield from _stored_call_chunks(function_name, raw_arguments, tool_call_id_for_error, error_msg)
                if verbose:
                    print(f"[ERROR] {error_msg}. Function call: {json.dumps(function_call, default=str)}", flush=True)
        elif function_name == "view_image":
            arguments = function_call.get("arguments")
            if isinstance(arguments, str):
                arguments = parse_partial_json(arguments)
            path = isinstance(arguments, dict) and arguments.get("path")
            if tool_call_id_for_error:
                # Store the model's call for every outcome. Validation errors used
                # to leave a tool result with no call, and the request-level
                # fallback then invented an execute(python, pass) call the model
                # never made — which it went on to imitate.
                yield {
                    "type": "view_image_call",
                    "tool_call_id": tool_call_id_for_error,
                    "path": path if isinstance(path, str) else "",
                }
            if not path or not isinstance(path, str):
                content = "view_image: path is required and must be a string."
            elif not os.path.isabs(path):
                content = "view_image: path must be absolute (e.g. C:\\Users\\... on Windows, /home/... on Linux/Mac)."
            elif not os.path.exists(path):
                content = f"view_image: file not found: {path}"
            else:
                ext = os.path.splitext(path)[1].lstrip(".").lower()
                if ext not in VIEW_IMAGE_ALLOWED_EXTENSIONS:
                    content = (
                        f"view_image: unsupported file format '.{ext}'. "
                        f"Supported formats: {', '.join(sorted(VIEW_IMAGE_ALLOWED_EXTENSIONS))}. "
                        "PDF and other document formats are not supported."
                    )
                elif not image_path_is_decodable(path):
                    content = f"view_image: could not decode image (corrupted or truncated): {path}"
                else:
                    yield {
                        "type": "view_image_approval",
                        "paths": [path],
                    }
                    # f/r/n from terminal (single prompt): full res / resize / decline. "y" = legacy full res.
                    # The terminal prompt (or async server) records the decision in
                    # this attribute before the generator resumes. A headless
                    # auto_run consumer has nobody to ask, so approve instead of
                    # silently declining — mirroring the terminal's YOLO behavior,
                    # which was previously the only place that approved images.
                    approval = getattr(llm.interpreter, "_view_image_approval", None)
                    if approval is None:
                        if getattr(llm.interpreter, "auto_run", False):
                            approval = (
                                "r"
                                if image_path_exceeds_shrink_threshold(path)
                                else "y"
                            )
                        else:
                            approval = "n"
                    if approval in ("f", "r", "y"):
                        llm.interpreter._pending_view_image_path = path
                        llm.interpreter._pending_view_image_shrink = approval == "r"
                        content = "Image added; you will see it when you continue."
                    else:
                        content = "User declined to show image."
            if tool_call_id_for_error:
                yield {
                    "role": "tool",
                    "tool_call_id": tool_call_id_for_error,
                    "type": "message",
                    "content": content,
                }
            else:
                yield {"role": "assistant", "type": "message", "content": content}
        elif function_name == "edit":
            arguments = function_call.get("arguments")
            if isinstance(arguments, str):
                arguments = parse_partial_json(arguments)

            if isinstance(arguments, dict):
                edit_language = arguments.get("language")
                edit_code = arguments.get("code")
                edit_target = arguments.get("target")

                valid_edit_languages = EDIT_LANGUAGES
                if not edit_language or edit_language not in valid_edit_languages:
                    error_msg = (
                        f"edit: invalid language {edit_language!r}. "
                        f"Must be one of: {', '.join(sorted(valid_edit_languages))}"
                    )
                elif edit_code is None:
                    error_msg = "edit: 'code' is required."
                elif not isinstance(edit_code, str):
                    error_msg = f"edit: 'code' must be a string, got {type(edit_code).__name__}"
                elif not edit_code.strip() and edit_language not in ("write", "append"):
                    error_msg = f"edit: 'code' cannot be empty for language {edit_language!r}."
                elif edit_language == "append" and not edit_code:
                    error_msg = "edit: 'code' cannot be empty for language 'append'."
                elif not edit_target:
                    error_msg = "edit: 'target' is required."
                elif not os.path.isabs(edit_target):
                    error_msg = (
                        f"edit: 'target' must be an absolute path, got: {edit_target!r}"
                    )
                else:
                    error_msg = None

                if error_msg:
                    if tool_call_id_for_error and isinstance(tool_call_id_for_error, str) and tool_call_id_for_error.strip():
                        yield {
                            "role": "tool",
                            "tool_call_id": tool_call_id_for_error,
                            "type": "message",
                            "content": error_msg,
                        }
                    else:
                        yield {"role": "assistant", "type": "message", "content": f"**Error:** {error_msg}"}
                else:
                    yield {
                        "role": "assistant",
                        "type": "edit",
                        "format": edit_language,
                        "content": edit_code,
                        "target": edit_target,
                    }
            else:
                error_msg = f"edit: arguments must be a JSON object, got: {type(arguments).__name__}"
                if tool_call_id_for_error and isinstance(tool_call_id_for_error, str) and tool_call_id_for_error.strip():
                    yield {
                        "role": "tool",
                        "tool_call_id": tool_call_id_for_error,
                        "type": "message",
                        "content": error_msg,
                    }
                else:
                    yield {"role": "assistant", "type": "message", "content": f"**Error:** {error_msg}"}

        elif function_name:
            # Unsupported direct tool (not execute/edit/view_image and not a
            # language alias). Keep the model's call and pair the error.
            error_msg = (
                f"Unsupported direct tool call: '{function_name}'. "
                "Available direct tools: execute, edit, and view_image "
                "(vision models only). To run shell, Python, JavaScript, or "
                "another language, call execute with the command in `code` and "
                "the language name in `language`."
            )
            yield from _stored_call_chunks(
                function_name,
                function_call.get("arguments"),
                tool_call_id_for_error,
                error_msg,
            )

            if verbose:
                print(f"[ERROR] {error_msg}", flush=True)
                print(f"[ERROR] Function call details: {json.dumps(function_call, default=str)}", flush=True)
                if tool_call_id_for_error:
                    print(f"[ERROR] Yielding error as tool response with tool_call_id: {tool_call_id_for_error}", flush=True)
    if buffer and review_category is not None:
        # A verdict that arrived whole in one chunk was buffered waiting for a
        # following chunk that never comes; flush it instead of dropping it
        # (#219).
        yield {
            "type": "review",
            "format": review_category,
            "content": buffer,
        }
        buffer = ""

    if os.getenv("INTERPRETER_REQUIRE_AUTHENTICATION", "False").lower() == "true":
        print("function_call_detected", function_call_detected)
        print("accumulated_review", accumulated_review)
        if function_call_detected and not accumulated_review:
            print("WTF!!!!!!!!!")
            # import pdb
            # pdb.set_trace()
            raise Exception("Judge layer required but did not run.")
