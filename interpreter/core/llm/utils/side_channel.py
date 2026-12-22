"""Helpers for auxiliary model calls that bypass normal conversation storage.

Long-running command check-ins ask the active model a focused question while a
turn is in progress. They must reuse the active route (wire model, provider,
credentials, headers) without adding their exchange to ``interpreter.messages``.
Side channels bypass ``llm.run()``, so they need the truthful wire facts rather
than the OI route string: prefixes like ``opencode_go/`` and
``dashscope-intl/`` are not resolvable by LiteLLM alone, and their configured
endpoint/key belong to that route.
"""


def summarize_history(
    interpreter,
    *,
    max_messages=10,
    max_content_chars=1000,
    max_total_chars=8000,
):
    """Return a bounded, image-free summary of the latest conversation turns."""
    parts = []
    messages = getattr(interpreter, "messages", None) or []
    for message in messages[-max_messages:]:
        role = message.get("role", "?")
        if message.get("type") == "image":
            parts.append(f"[{role}: <image omitted>]")
            continue
        content = message.get("content", "")
        if not isinstance(content, str):
            content = str(content)
        if len(content) > max_content_chars:
            content = content[:max_content_chars] + "..."
        parts.append(f"[{role}: {content}]")
    return "\n".join(parts)[-max_total_chars:]


def build_side_channel_params(interpreter, messages):
    """Build a LiteLLM completion request for the interpreter's active route."""
    llm = interpreter.llm
    model = llm.wire_model_name() if hasattr(llm, "wire_model_name") else llm.model
    params = {
        "messages": messages,
        "model": model,
        "stream": True,
        "temperature": 0,
    }
    wire_provider = llm.wire_provider() if hasattr(llm, "wire_provider") else None
    if wire_provider:
        params["custom_llm_provider"] = wire_provider
    if getattr(llm, "api_key", None):
        params["api_key"] = llm.api_key
    if getattr(llm, "api_base", None):
        params["api_base"] = llm.api_base
    if getattr(llm, "api_version", None):
        params["api_version"] = llm.api_version
    request_headers = getattr(llm, "request_headers", None)
    headers = request_headers() if callable(request_headers) else None
    if headers:
        params["extra_headers"] = headers
    return params


def complete_side_channel(interpreter, messages):
    """Run a streaming side-channel completion and return the concatenated text."""
    import litellm

    response = ""
    for chunk in litellm.completion(**build_side_channel_params(interpreter, messages)):
        choices = chunk.get("choices") if isinstance(chunk, dict) else getattr(chunk, "choices", None)
        if not choices:
            continue
        choice = choices[0]
        if isinstance(choice, dict):
            delta = choice.get("delta") or {}
            content = delta.get("content") if isinstance(delta, dict) else getattr(delta, "content", None)
        else:
            delta = getattr(choice, "delta", None)
            content = delta.get("content") if isinstance(delta, dict) else getattr(delta, "content", None)
        if isinstance(content, str):
            response += content
    return response
