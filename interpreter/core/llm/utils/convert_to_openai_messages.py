import base64
import json
import os
import sys
from datetime import datetime

from .reasoning_lines import strip_filler_reasoning_lines


def data_url_exceeds_shrink_threshold(data_url: str) -> bool:
    """True when base64 data URL string size is over the ~5MB heuristic used before resizing."""
    return sys.getsizeof(str(data_url)) / (1024 * 1024) > 5


def image_path_exceeds_shrink_threshold(path: str) -> bool:
    """Same check as the shrink branch below: build the data URL from disk and test size."""
    extension = path.split(".")[-1].lower()
    with open(path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode("utf-8")
    content = f"data:image/{extension};base64,{encoded_string}"
    return data_url_exceeds_shrink_threshold(content)


# Image formats every major vision API accepts (OpenAI, Anthropic/Claude,
# DeepSeek, Google Gemini, OpenRouter relays). Formats outside this set — BMP,
# TIFF, ICO, HEIC, ... — are rejected with a 400 even when the data URL is
# correctly labeled, so they are re-encoded to PNG before being sent.
PROVIDER_SAFE_IMAGE_FORMATS = frozenset({"png", "jpeg", "webp", "gif"})


def _decode_image(data: bytes):
    """Fully decode image bytes with Pillow, raising on corrupt or truncated data.

    ``Image.open`` only parses the header lazily, so a truncated file still
    reports its declared format until pixels are requested via ``load()``.
    """
    import io

    from PIL import Image

    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def image_path_is_decodable(path: str) -> bool:
    """True when the file at ``path`` is a complete image Pillow can decode."""
    try:
        with open(path, "rb") as image_file:
            _decode_image(image_file.read())
    except Exception:
        return False
    return True


def _normalize_image_format(encoded_string: str, declared_extension: str):
    """Sniff the real image format and return (extension, base64) that a vision API can decode.

    The declared extension can lie (a BMP misnamed ``.png`` gets sent as
    ``data:image/png`` holding BMP bytes, which providers reject), and some
    formats are unsupported even when correctly labeled.  The bytes are fully
    decoded and inspected with Pillow; when the actual format is one a vision
    API can decode it is kept as-is (so GIF/WebP pass through untouched),
    otherwise the image is re-encoded losslessly to PNG.  Returns ``None`` on
    corrupt/truncated/non-image data so the caller can substitute a text
    placeholder instead of sending bytes every provider rejects with the same
    deterministic 400.
    """
    import io

    try:
        image = _decode_image(base64.b64decode(encoded_string))
    except Exception:
        return None

    actual = (image.format or declared_extension).lower()
    actual = {"jpg": "jpeg"}.get(actual, actual)
    if actual in PROVIDER_SAFE_IMAGE_FORMATS:
        return actual, encoded_string

    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return "png", base64.b64encode(buffered.getvalue()).decode("utf-8")


def _lmc_role_to_api_role(role):
    # LMC history uses role "computer" for tool/output chunks; chat APIs only accept
    # system, user, assistant, tool (and provider-specific extras like latest_reminder).
    if role == "computer":
        return "user"
    return role


def _user_ts(message, messages, *, _now=None):
    """Format sent_at for prepending to user message content. Concise: YYYY-MM-DD HH:MM."""
    sent_at = message.get("sent_at")
    if sent_at is not None:
        if isinstance(sent_at, (int, float)):
            return datetime.fromtimestamp(sent_at).strftime("%Y-%m-%d %H:%M")
        return datetime.fromisoformat(str(sent_at).replace("Z", "+00:00")).strftime(
            "%Y-%m-%d %H:%M"
        )
    if _now is None:
        _now = datetime.now()
    last_user = [m for m in messages if m.get("role") == "user"]
    if last_user and message == last_user[-1]:
        return _now.strftime("%Y-%m-%d %H:%M")
    return None


def _use_modern_tool_calls(interpreter) -> bool:
    """Whether to emit modern tool_calls/tool messages instead of legacy function_call/function.

    Strict validators reject an assistant message that carries the deprecated
    ``function_call`` field with empty content and no ``tool_calls`` key
    ("Invalid assistant message: content or tool_calls must be set", 400). The
    OpenCode Go gateway does exactly this, and it does so for *every* model it
    serves, not only the DeepSeek ones. So the whole opencode_go/ route gets the
    modern shape, while genuinely legacy-tolerant providers keep what they had.

    The Go route is recognised by the opencode_go/ prefix, which load() leaves
    intact: it used to rewrite the prefix to openai/<model>, and every gate in
    the codebase that branched on the model name then saw a plain OpenAI model
    and got the wrong answer. self.model now carries the route, so the name is
    enough and the _is_opencode_go flag is a belt-and-braces check for the case
    where a caller has already rewritten it.

    Matching on the name for the DeepSeek cases stays: those routes are
    identified by prefix because they are not ours to flag. Genuine openai/
    models are unaffected, which is the property the old "openai/" alternative
    could not provide -- it matched any OpenAI route with "deepseek" in the
    name, whatever the base URL.

    Every openrouter/ route gets the modern shape too. OpenRouter accepts
    tool_calls/tool universally and translates per upstream provider, while its
    request validator rejects the legacy role outright ("expected one of
    system|user|assistant|tool|developer", 400) -- so a single executed code
    block in history, converted to a function message, poisons every later
    request on the route, retries included, with no recovery except dropping
    the history.
    """
    llm = getattr(interpreter, "llm", None)
    try:
        if getattr(llm, "_is_opencode_go", False):
            return True
        model = getattr(llm, "model", "") or ""
    except Exception:
        return False
    m = model.lower()
    return (
        m.startswith("deepseek/")
        or m.startswith("openrouter/")
        or m.startswith("opencode_go/")
    )


def _pair_unanswered_calls(messages):
    """Give every emitted call a result, so no call is re-rendered as text.

    Strict providers reject a ``tool_call_id`` with no matching result. The old
    fallback turned an unexecuted call into a fenced text block, which taught
    the model that fences are how it runs code — the opposite of the tool
    schema. Insert an explicit "not executed" result instead; a decline has a
    specific result recorded by the terminal.

    Results already present stay untouched; only missing ids get a synthetic
    one, and only adjacent results count as an answer.
    """
    paired = []
    for index, message in enumerate(messages):
        paired.append(message)
        if message.get("role") != "assistant":
            continue

        calls = message.get("tool_calls") or []
        if calls:
            answered = set()
            following = index + 1
            while (
                following < len(messages)
                and messages[following].get("role") == "tool"
            ):
                answered.add(messages[following].get("tool_call_id"))
                following += 1
            for call in calls:
                call_id = call.get("id")
                if call_id not in answered:
                    paired.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": "This call was not executed.",
                        }
                    )
            continue

        function_call = message.get("function_call")
        if function_call:
            name = function_call.get("name")
            following = messages[index + 1] if index + 1 < len(messages) else None
            if not (
                following
                and following.get("role") == "function"
                and following.get("name") == name
            ):
                paired.append(
                    {
                        "role": "function",
                        "name": name,
                        "content": "This call was not executed.",
                    }
                )
    return paired


def _merge_adjacent_tool_results(messages):
    """Collapse consecutive results that answer the same tool call.

    One call must have exactly one result: strict providers reject duplicate
    ``tool_call_id``s, and even tolerant ones let the extra result shift the
    model's reading of which output belongs to which call. Display-only
    languages (html/react) can emit several console chunks for one block, and
    the user-only code chunk between them defeats core's own consecutive-output
    merge.

    Only adjacent messages are merged: an assistant/user message in between
    means a different turn, and a different id/name means a different call.
    """
    merged = []
    for message in messages:
        role = message.get("role")
        key = (
            message.get("tool_call_id")
            if role == "tool"
            else message.get("name")
            if role == "function"
            else None
        )
        previous = merged[-1] if merged else None
        same_call = (
            previous is not None
            and key is not None
            and previous.get("role") == role
            and (
                previous.get("tool_call_id") == key
                if role == "tool"
                else previous.get("name") == key
            )
        )
        if not same_call:
            merged.append(message)
            continue
        parts = [previous.get("content"), message.get("content")]
        real = [
            part
            for part in parts
            if isinstance(part, str) and part.strip() and part != "No output"
        ]
        previous["content"] = "\n".join(real) if real else "No output"
    return merged


def convert_to_openai_messages(
    messages,
    function_calling=True,
    vision=False,
    shrink_images=True,
    interpreter=None,
    stored_offset=0,
    resume_state=None,
    end_state=None,
):
    """
    Converts LMC messages into OpenAI messages.

    `stored_offset` is the absolute stored-history index of `messages[0]`
    (0 for a full conversion). Synthetic tool-call ids are derived from it
    (`oi-call-{absolute index}`) instead of a per-call running counter, so an
    incremental conversion of a history suffix assigns the exact same ids as
    a full rebuild — keeping request prefixes byte-identical for the
    provider's KV cache.

    `resume_state` seeds the cross-message loop state when converting a
    suffix (keys: pending_reasoning, prev_was_reasoning, last_tool_name,
    last_tool_call_id); `end_state`, when given, is filled with the loop's
    final state so a later call can resume from it. Both default to a fresh
    conversion.

    Stored `reasoning_content` is passed through when present. Only thinking
    providers emit it; others are expected to ignore unknown message fields.
    The DeepSeek backfill is gated separately in llm.py.
    """
    new_messages = []
    _resume = resume_state or {}
    pending_assistant_reasoning = _resume.get("pending_reasoning")
    # True when the most recently converted message was a reasoning block.  A
    # reasoning message only *continues* the pending reasoning when the message
    # immediately before it is also reasoning (one thought split across chunks);
    # anything in between — content, code, tool output — means this is a fresh
    # reasoning block from a new LLM call, which replaces the pending value.
    prev_was_reasoning = _resume.get("prev_was_reasoning", False)
    # Track which tool produced the most recent code/edit block so that the
    # following console-output message is attributed to the right function name.
    last_tool_name = _resume.get("last_tool_name", "execute")
    # Modern tool_calls need stable ids shared between a call and its outputs
    # (deterministic per-request so prefix caching stays effective).
    _modern_tools = _use_modern_tool_calls(interpreter)
    last_tool_call_id = _resume.get("last_tool_call_id")
    # if function_calling == False:
    #     prev_message = None
    #     for message in messages:
    #         if message.get("type") == "code":
    #             if prev_message and prev_message.get("role") == "assistant":
    #                 prev_message["content"] += "\n```" + message.get("format", "") + "\n" + message.get("content").strip("\n`") + "\n```"
    #             else:
    #                 message["type"] = "message"
    #                 message["content"] = "```" + message.get("format", "") + "\n" + message.get("content").strip("\n`") + "\n```"
    #         prev_message = message

    #     messages = [message for message in messages if message.get("type") != "code"]

    # The user message template wraps the last thing the user said, so that
    # message has to be located by position: LMC messages carry no id, so
    # comparing them by value also matched every earlier message that happened
    # to repeat the same text. Only "message" types are candidates, because a
    # user-role image (the terminal stores a dragged-in image as text plus a
    # separate image message) is never handled by the branch below, so
    # selecting it dropped the template from that turn entirely.
    last_user_message_index = None
    for index, message in enumerate(messages):
        if message.get("role") == "user" and message.get("type") == "message":
            last_user_message_index = index

    for _mi, message in enumerate(messages, start=stored_offset):
        # Is this for thine eyes?
        if "recipient" in message and message["recipient"] != "assistant":
            continue

        new_message = {}

        # Preserve streamed reasoning for providers that require it in follow-up turns
        # (e.g., DeepSeek/OpenRouter thinking mode). We attach it to the next assistant
        # message so the request payload mirrors the provider's expected shape.
        if (
            message.get("type") == "message"
            and message.get("role", "assistant") == "assistant"
            and message.get("format") == "reasoning"
        ):
            reasoning_text = strip_filler_reasoning_lines(message.get("content"))
            if isinstance(reasoning_text, str):
                if pending_assistant_reasoning is None or not prev_was_reasoning:
                    pending_assistant_reasoning = reasoning_text
                else:
                    pending_assistant_reasoning += reasoning_text
                # Reasoning can arrive after the assistant messages it belongs to (e.g. the
                # code block streamed before the provider sent the thought tokens). Backfill
                # the current run of assistant messages so the tool-call message is never
                # sent without reasoning_content — DeepSeek rejects that with a 400.
                for prev in reversed(new_messages):
                    if prev.get("role") != "assistant":
                        break
                    if "reasoning_content" not in prev:
                        prev["reasoning_content"] = pending_assistant_reasoning
                prev_was_reasoning = True
            continue

        if message["type"] == "message":
            # Default to "assistant" for older saved messages that lack role (e.g. from tool-mode streams).
            role = _lmc_role_to_api_role(message.get("role", "assistant"))
            new_message["role"] = role

            if role == "user" and (
                _mi - stored_offset == last_user_message_index
                or interpreter.always_apply_user_message_template
            ):
                # Only add the template for the last message?
                new_message["content"] = interpreter.user_message_template.replace(
                    "{content}", message["content"]
                )
            else:
                new_message["content"] = message["content"]

            ts = _user_ts(message, messages) if role == "user" else None
            if ts is not None:
                new_message["content"] = f"[{ts}] " + new_message["content"]

            # Preserve tool_call_id for tool role messages (required by OpenRouter and other APIs)
            if role == "tool" and "tool_call_id" in message:
                new_message["tool_call_id"] = message["tool_call_id"]

        elif message["type"] == "code":
            last_tool_name = "execute"
            new_message["role"] = "assistant"
            if function_calling:
                if _modern_tools:
                    last_tool_call_id = f"oi-call-{_mi}"
                    execute_arguments = {
                        "code": message["content"],
                        "language": message["format"],
                    }
                    if message.get("check_in_interval") is not None:
                        execute_arguments["check_in_interval"] = message[
                            "check_in_interval"
                        ]
                    new_message["tool_calls"] = [
                        {
                            "id": last_tool_call_id,
                            "type": "function",
                            "function": {
                                "name": "execute",
                                "arguments": json.dumps(execute_arguments),
                            },
                        }
                    ]
                    # Empty content is valid alongside tool_calls (same shape
                    # real model turns already have); strict providers only
                    # reject messages with NEITHER content NOR tool_calls.
                    new_message["content"] = ""
                else:
                    execute_arguments = {
                        "code": message["content"],
                        "language": message["format"],
                    }
                    if message.get("check_in_interval") is not None:
                        execute_arguments["check_in_interval"] = message[
                            "check_in_interval"
                        ]
                    new_message["function_call"] = {
                        "name": "execute",
                        "arguments": json.dumps(execute_arguments),
                        # parsed_arguments isn't actually an OpenAI thing, it's an OI thing.
                        # but it's soo useful!
                        # "parsed_arguments": {
                        #     "language": message["format"],
                        #     "code": message["content"],
                        # },
                    }
                    # Add empty content to avoid error "openai.error.InvalidRequestError: 'content' is a required property - 'messages.*'"
                    # especially for the OpenAI service hosted on Azure
                    new_message["content"] = ""
            else:
                new_message[
                    "content"
                ] = f"""```{message["format"]}\n{message["content"]}\n```"""

        elif message["type"] == "edit":
            last_tool_name = "edit"
            new_message["role"] = "assistant"
            if function_calling:
                if _modern_tools:
                    last_tool_call_id = f"oi-call-{_mi}"
                    new_message["tool_calls"] = [
                        {
                            "id": last_tool_call_id,
                            "type": "function",
                            "function": {
                                "name": "edit",
                                "arguments": json.dumps({
                                    "code": message["content"],
                                    "language": message["format"],
                                    "target": message["target"],
                                }),
                            },
                        }
                    ]
                    new_message["content"] = ""
                else:
                    new_message["function_call"] = {
                        "name": "edit",
                        "arguments": json.dumps({
                            "code": message["content"],
                            "language": message["format"],
                            "target": message["target"],
                        }),
                    }
                    new_message["content"] = ""
            else:
                new_message["content"] = (
                    f"edit({message['format']}, {message['target']!r}):\n"
                    f"```{message['format']}\n{message['content']}\n```"
                )

        elif message["type"] == "console" and message["format"] == "output":
            # Some console outputs arrive without a content key; default it to an
            # empty string so both the function-calling and plain paths treat it
            # as "No output" instead of raising KeyError on .strip() below.
            # Work on a copy: the caller's stored message must stay unchanged.
            message = message.copy()
            message["content"] = message.get("content", "")
            if type(message["content"]) != str:
                if interpreter.debug:
                    print("\n\n\nStrange chunk found:", message, "\n\n\n")
                message["content"] = str(message["content"])
            if function_calling:
                new_message["role"] = "function"
                new_message["name"] = "execute"
                if message["content"].strip() == "":
                    output_content = "No output"  # I think it's best to be explicit, but we should test this.
                else:
                    output_content = message["content"]
                if _modern_tools and last_tool_call_id is not None:
                    # Modern tool response paired with the call above; the
                    # official tool schema has no `name` field, so omit it.
                    new_message["role"] = "tool"
                    new_message["tool_call_id"] = last_tool_call_id
                    new_message["content"] = output_content
                else:
                    new_message["role"] = "function"
                    new_message["name"] = last_tool_name
                    new_message["content"] = output_content

            else:
                # This should be experimented with.
                if interpreter.code_output_sender == "user":
                    if message["content"].strip() == "":
                        content = interpreter.empty_code_output_template
                    else:
                        content = interpreter.code_output_template.replace(
                            "{content}", message["content"]
                        )

                    new_message["role"] = "user"
                    new_message["content"] = content
                elif interpreter.code_output_sender == "assistant":
                    new_message["role"] = "assistant"
                    new_message["content"] = (
                        "\n```output\n" + message["content"] + "\n```"
                    )

        elif message["type"] == "image":
            if message.get("format") == "description":
                role = _lmc_role_to_api_role(message["role"])
                new_message["role"] = role
                new_message["content"] = message["content"]
                if role == "user":
                    ts = _user_ts(message, messages)
                    if ts is not None:
                        new_message["content"] = f"[{ts}] " + new_message["content"]
            else:
                if vision == False:
                    # If no vision, we only support the format of "description"
                    continue

                if "base64" in message.get("format", ""):
                    # Extract the extension from the format, default to 'png' if not specified
                    if "." in message["format"]:
                        extension = message["format"].split(".")[-1]
                    else:
                        extension = "png"

                    encoded_string = message["content"]

                elif message.get("format") == "path":
                    image_path = message["content"]
                    if not os.path.exists(image_path):
                        new_message = {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"[Image no longer available at: {image_path}. To restore context, the user can put the image back at this path or add it again from its new path in a new message.]",
                                }
                            ],
                        }
                        if message.get("role") == "user":
                            ts = _user_ts(message, messages)
                            if ts is not None:
                                new_message["content"].insert(
                                    0, {"type": "text", "text": f"[{ts}] "}
                                )
                        new_messages.append(new_message)
                        continue
                    # Convert to base64
                    extension = image_path.split(".")[-1].lower()

                    with open(image_path, "rb") as image_file:
                        encoded_string = base64.b64encode(image_file.read()).decode(
                            "utf-8"
                        )

                else:
                    # Probably would be better to move this to a validation pass
                    # Near core, through the whole messages object
                    if "format" not in message:
                        raise Exception("Format of the image is not specified.")
                    else:
                        raise Exception(
                            f"Unrecognized image format: {message['format']}"
                        )

                # Trust the actual image content, not the extension: re-encode
                # anything a vision API can't decode (BMP, TIFF, ICO, ...) to PNG,
                # and use the real format in the data URL so a misnamed file (e.g.
                # a BMP called ".png") isn't sent as undecodable bytes.
                normalized = _normalize_image_format(encoded_string, extension)
                if normalized is None:
                    if message.get("format") == "path":
                        placeholder = (
                            f"[Image at {image_path} could not be decoded "
                            "(corrupted or truncated) and was not sent to the "
                            "model. The user can re-save or re-add the image to "
                            "view it.]"
                        )
                    else:
                        placeholder = (
                            "[Image could not be decoded (corrupted or truncated) "
                            "and was not sent to the model. The user can re-add "
                            "the image to view it.]"
                        )
                    new_message = {
                        "role": "user",
                        "content": [{"type": "text", "text": placeholder}],
                    }
                    if message.get("role") == "user":
                        ts = _user_ts(message, messages)
                        if ts is not None:
                            new_message["content"].insert(
                                0, {"type": "text", "text": f"[{ts}] "}
                            )
                    new_messages.append(new_message)
                    continue
                extension, encoded_string = normalized

                content = f"data:image/{extension};base64,{encoded_string}"
                image_was_resized = False
                use_shrink = (
                    message["shrink"]
                    if "shrink" in message
                    else shrink_images
                )

                if use_shrink:
                    import io

                    from PIL import Image

                    # Shrink to less than 5mb (string size heuristic; good enough for API limits)
                    if data_url_exceeds_shrink_threshold(content):
                        content_size_mb = sys.getsizeof(str(content)) / (1024 * 1024)
                        pil_format = "JPEG" if extension == "jpg" else extension.upper()
                        image_was_resized = True
                        # Decode the base64 image
                        img_data = base64.b64decode(encoded_string)
                        img = Image.open(io.BytesIO(img_data))

                        # Run in a loop to make SURE it's less than 5mb
                        for _ in range(10):
                            # Calculate the scale factor needed to reduce the image size to 4.9 MB
                            scale_factor = (4.9 / content_size_mb) ** 0.5

                            # Calculate the new dimensions
                            new_width = int(img.width * scale_factor)
                            new_height = int(img.height * scale_factor)

                            # Resize the image
                            img = img.resize((new_width, new_height))

                            # Convert the image back to base64
                            buffered = io.BytesIO()
                            img.save(buffered, format=pil_format)
                            encoded_string = base64.b64encode(
                                buffered.getvalue()
                            ).decode("utf-8")

                            # Set the content
                            content = f"data:image/{extension};base64,{encoded_string}"

                            # Recalculate the size of the content in bytes
                            content_size_bytes = sys.getsizeof(str(content))

                            # Convert the size to MB
                            content_size_mb = content_size_bytes / (1024 * 1024)

                            if content_size_mb < 5:
                                break
                        else:
                            print(
                                "Attempted to shrink the image but failed. Sending to the LLM anyway."
                            )

                # OpenAI-style detail: high when sending full-resolution pixels; low when shrinking (smaller tokens).
                _detail = "low" if use_shrink else "high"
                new_message = {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": content, "detail": _detail},
                        }
                    ],
                }

                if message["role"] == "computer":
                    new_message["content"].append(
                        {
                            "type": "text",
                            "text": "This image is the result of the last tool output. What does it mean / are we done?",
                        }
                    )
                if message.get("format") == "path":
                    path_text = "This image is at this path: " + message["content"]
                    if image_was_resized:
                        path_text += (
                            " (Image was resized to fit size limits; fine detail may be reduced.)"
                        )
                    if any(
                        content.get("type") == "text"
                        for content in new_message["content"]
                    ):
                        for content in new_message["content"]:
                            if content.get("type") == "text":
                                content["text"] += "\n" + path_text
                    else:
                        new_message["content"].append(
                            {"type": "text", "text": path_text}
                        )

                if message.get("role") == "user":
                    ts = _user_ts(message, messages)
                    if ts is not None:
                        new_message["content"].insert(
                            0, {"type": "text", "text": f"[{ts}] "}
                        )

        elif message["type"] == "tool_call":
            # Reconstructs a rejected direct tool call with its original id and
            # raw arguments, so process_messages pairs the following tool error
            # with it instead of turning the error into orphan assistant prose.
            tool_call_id = message.get("tool_call_id") or "execute_0"
            new_message["role"] = "assistant"
            new_message["content"] = ""
            new_message["tool_calls"] = [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {
                        "name": message.get("name", "execute"),
                        "arguments": message.get("arguments") or "",
                    },
                }
            ]

        elif message["type"] == "view_image_call":
            # Reconstructs the assistant's view_image tool call so process_messages finds a
            # proper assistant+tool_calls before the tool response, avoiding a synthetic execute.
            tool_call_id = message.get("tool_call_id") or "view_image_0"
            new_message["role"] = "assistant"
            new_message["content"] = ""
            new_message["tool_calls"] = [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {
                        "name": "view_image",
                        "arguments": json.dumps({"path": message["path"]}),
                    },
                }
            ]

        elif message["type"] == "file":
            ts = _user_ts(message, messages)
            content = message["content"]
            if ts is not None:
                content = f"[{ts}] " + content
            new_message = {"role": "user", "content": content}
        elif message["type"] == "error":
            print("Ignoring 'type' == 'error' messages.")
            continue
        else:
            raise Exception(f"Unable to convert this message type: {message}")

        if new_message.get("role") == "assistant" and message.get("reasoning_content"):
            # A stored assistant message may carry its reasoning directly; pass
            # it back so providers such as DeepSeek accept the turn, minus the
            # filler-only lines that teach the model to repeat them.
            new_message["reasoning_content"] = strip_filler_reasoning_lines(
                message["reasoning_content"]
            )

        if pending_assistant_reasoning is not None:
            if new_message.get("role") == "assistant":
                # OpenRouter accepts "reasoning_content" as an alias of "reasoning".
                # We use the alias to match DeepSeek error semantics and maximize compatibility.
                #
                # Propagate to ALL consecutive assistant messages in the same turn, not just
                # the first. When the model returns text preamble + tool_calls together, OI
                # stores them as separate messages (text, then code/tool_call). Both need the
                # same reasoning_content. SiliconFlow (and possibly other providers) return 400
                # if any assistant message in the history is missing reasoning_content.
                new_message["reasoning_content"] = pending_assistant_reasoning
                # Do NOT clear here — carry forward to the next assistant message (e.g. tool_calls).
            elif new_message.get("role") == "user":
                # Only a user message ends the turn. Function/tool responses must NOT reset
                # the pending reasoning: a multi-tool-call turn has several assistant tool-call
                # messages separated by tool output, and every one of them needs the turn's
                # reasoning_content or DeepSeek returns a 400. A new reasoning block replaces
                # the pending value anyway (see the capture block above).
                pending_assistant_reasoning = None

        if isinstance(new_message["content"], str):
            new_message["content"] = new_message["content"].strip()

        # DeepSeek (and OpenRouter's BYOK relay for it) rejects an assistant message
        # that has neither non-empty content nor tool_calls with a 400
        # ("Invalid assistant message: content or tool_calls must be set"). A
        # whitespace-only assistant message — most commonly the loop-mode "\n\n"
        # separator that respond() stores in history, or whitespace-padded content
        # left over from a partial stream — would otherwise be emitted as `content: ""`
        # with no tool_calls. It carries no information to the model, so drop it rather
        # than send a malformed request. Messages with tool_calls (e.g. the synthetic
        # view_image_call reconstruction, or modern tool_calls emitted for strict
        # routes instead of legacy function_call) or non-empty content are always kept.
        if (
            new_message.get("role") == "assistant"
            and not new_message.get("tool_calls")
            and not new_message.get("function_call")
            and not str(new_message.get("content", "") or "").strip()
        ):
            # Do not clear pending_assistant_reasoning here: the next assistant
            # message still belongs to the same turn and needs this reasoning.
            continue

        prev_was_reasoning = False
        new_messages.append(new_message)

    if function_calling == False:
        combined_messages = []
        current_role = None
        current_content = []
        # Accumulate extra fields (e.g. reasoning_content) from messages being merged.
        # These must survive the combining step so that providers like DeepSeek that
        # require reasoning_content to be passed back don't receive a stripped message.
        current_extra: dict = {}

        def _flush(role, content_parts, extra):
            msg = {"role": role, "content": "\n".join(content_parts)}
            msg.update(extra)
            combined_messages.append(msg)

        def _msg_extra(message):
            """Extra fields (not role/content) from a single new_message dict."""
            return {k: v for k, v in message.items() if k not in ("role", "content") and v is not None}

        def _merge_extra(current, message):
            """Accumulate extra fields, joining reasoning instead of overwriting it."""
            extra = _msg_extra(message)
            if extra.get("reasoning_content") and current.get("reasoning_content"):
                extra["reasoning_content"] = (
                    current["reasoning_content"] + "\n" + extra["reasoning_content"]
                )
            current.update(extra)

        for message in new_messages:
            if isinstance(message["content"], str):
                if current_role is None:
                    current_role = message["role"]
                    current_content.append(message["content"])
                    _merge_extra(current_extra, message)
                elif current_role == message["role"]:
                    # Same role: accumulate content and extra fields
                    current_content.append(message["content"])
                    _merge_extra(current_extra, message)
                else:
                    # Role changed: flush the previous block, then start a new one
                    _flush(current_role, current_content, current_extra)
                    current_role = message["role"]
                    current_content = [message["content"]]
                    current_extra = _msg_extra(message)
            else:
                if current_content:
                    _flush(current_role, current_content, current_extra)
                    current_content = []
                    current_extra = {}
                # A non-string message ends the group, so forget its role too:
                # keeping it made the next message of a different role flush an
                # empty group under the stale role first.
                current_role = None
                combined_messages.append(message)

        # Add the last message; use the same newline separator as the others.
        if current_content:
            _flush(current_role, current_content, current_extra)

        new_messages = combined_messages

    if function_calling:
        new_messages = _pair_unanswered_calls(new_messages)
        new_messages = _merge_adjacent_tool_results(new_messages)

    if end_state is not None:
        end_state.update(
            {
                "pending_reasoning": pending_assistant_reasoning,
                "prev_was_reasoning": prev_was_reasoning,
                "last_tool_name": last_tool_name,
                "last_tool_call_id": last_tool_call_id,
            }
        )

    return new_messages
