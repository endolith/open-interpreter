"""Helpers for auxiliary model calls that bypass normal conversation storage.

Long-running command check-ins ask the active model a focused question while a
turn is in progress. They must reuse the active route (wire model, provider,
credentials, headers) without adding their exchange to ``interpreter.messages``.
Side channels bypass ``llm.run()``, so they need the truthful wire facts rather
than the OI route string: prefixes like ``opencode_go/`` and
``dashscope-intl/`` are not resolvable by LiteLLM alone, and their configured
endpoint/key belong to that route.
"""

import queue
import threading
import time

SIDE_CHANNEL_TOTAL_TIMEOUT_SECONDS = 30.0


def _same_model(requested, actual):
    """Whether a response names the requested model (bare ids compare equal)."""
    def bare(name):
        return str(name or "").strip().lower().rsplit("/", 1)[-1]

    return bare(actual) == bare(requested)


def summarize_history(
    interpreter,
    *,
    redact=None,
    max_messages=10,
    max_content_chars=1000,
    max_total_chars=8000,
):
    """Return a bounded, image-free, provider-visible summary of recent turns."""
    parts = []
    messages = getattr(interpreter, "messages", None) or []
    for message in messages[-max_messages:]:
        # Mirror normal chat/convert_to_openai_messages: never send text
        # addressed to someone other than the assistant to the provider.
        if "recipient" in message and message.get("recipient") != "assistant":
            continue
        role = message.get("role", "?")
        if message.get("type") == "image":
            parts.append(f"[{role}: <image omitted>]")
            continue
        content = message.get("content", "")
        if not isinstance(content, str):
            content = str(content)
        if redact is not None:
            content = redact(content)
        if len(content) > max_content_chars:
            content = content[:max_content_chars] + "..."
        parts.append(f"[{role}: {content}]")
    return "\n".join(parts)[-max_total_chars:]


def snapshot_side_channel_route(interpreter):
    """Capture the active route once for redaction and the provider request.

    Loading a route can rewrite the wire model and credentials, so initialize
    it before taking the snapshot. The returned mapping is a plain value: callers
    can decide whether to sanitize and build the request from the same route
    even if interpreter settings change in between.
    """
    llm = interpreter.llm
    # Normal chat calls LLM.load() before sending; direct Terminal execution
    # bypasses that path. Regional aliases and provider flags wire identity and
    # credentials during load, so initialize a still-unloaded route first.
    if not getattr(llm, "_is_loaded", True):
        load = getattr(llm, "load", None)
        if callable(load):
            load()
    model = (
        llm.wire_model_name()
        if hasattr(llm, "wire_model_name")
        else getattr(llm, "model", None)
    )
    wire_provider = llm.wire_provider() if hasattr(llm, "wire_provider") else None
    request_headers = getattr(llm, "request_headers", None)
    headers = request_headers() if callable(request_headers) else None
    return {
        "model": model,
        "wire_provider": wire_provider,
        "api_key": getattr(llm, "api_key", None),
        "api_base": getattr(llm, "api_base", None),
        "api_version": getattr(llm, "api_version", None),
        "headers": headers,
        "sanitize_model": getattr(llm, "model", ""),
        "sanitize_setting": getattr(llm, "sanitize_secrets", "auto"),
        "is_opencode_go": bool(getattr(llm, "_is_opencode_go", False))
        or str(model or "").lower().startswith("opencode_go/"),
    }


def build_side_channel_params(interpreter, messages, route=None):
    """Build a LiteLLM completion request for the interpreter's active route."""
    if route is None:
        route = snapshot_side_channel_route(interpreter)
    params = {
        "messages": messages,
        "model": route.get("model"),
        "stream": True,
        "temperature": 0,
    }
    if route.get("wire_provider"):
        params["custom_llm_provider"] = route["wire_provider"]
    if route.get("api_key"):
        params["api_key"] = route["api_key"]
    if route.get("api_base"):
        params["api_base"] = route["api_base"]
    if route.get("api_version"):
        params["api_version"] = route["api_version"]
    if route.get("headers"):
        params["extra_headers"] = route["headers"]
    return params


def complete_side_channel(interpreter, messages, *, timeout=None):
    """Run a bounded streaming side-channel completion and return its text.

    Stream reads happen in a daemon reader thread so the total deadline is
    enforced even if the provider stalls before sending the next chunk. The
    transport also gets explicit timeout/no-retry settings so the abandoned
    thread and socket do not linger indefinitely.
    """
    import litellm

    if timeout is None:
        timeout = SIDE_CHANNEL_TOTAL_TIMEOUT_SECONDS
    timeout = max(0.0, float(timeout))
    llm = interpreter.llm
    route = getattr(messages, "_side_channel_route", None)
    if route is not None:
        requested_model = route.get("model")
        is_opencode_go = bool(route.get("is_opencode_go"))
    else:
        requested_model = (
            llm.wire_model_name()
            if hasattr(llm, "wire_model_name")
            else getattr(llm, "model", None)
        )
        is_opencode_go = bool(getattr(llm, "_is_opencode_go", False)) or str(
            requested_model or ""
        ).lower().startswith("opencode_go/")
    expected_model = requested_model if is_opencode_go else None

    chunks = queue.Queue()
    cancelled = threading.Event()
    stream_holder = {}

    def _close_stream():
        stream = stream_holder.get("stream")
        if stream is None:
            return
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
                return
            except Exception:
                pass
        # LiteLLM's sync stream wrapper exposes only aclose(); the provider
        # iterator it wraps (for example openai.Stream) owns a sync close()
        # that releases the HTTP response and unblocks a stalled reader. Closing
        # an actively executing generator raises ValueError, which is harmless
        # and caught here; the transport timeout still bounds that case.
        underlying = getattr(stream, "completion_stream", None)
        close = getattr(underlying, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _read_stream():
        stream = None
        try:
            if route is None:
                params = build_side_channel_params(interpreter, messages)
            else:
                params = build_side_channel_params(
                    interpreter, messages, route=route
                )
            if cancelled.is_set():
                return
            params.setdefault("timeout", timeout)
            params.setdefault("max_retries", 0)
            stream = litellm.completion(**params)
            stream_holder["stream"] = stream
            if cancelled.is_set():
                return
            for chunk in stream:
                if cancelled.is_set():
                    break
                chunks.put(("chunk", chunk))
            if not cancelled.is_set():
                chunks.put(("done", None))
        except BaseException as exc:
            if not cancelled.is_set():
                chunks.put(("error", exc))
        finally:
            _close_stream()

    threading.Thread(target=_read_stream, daemon=True).start()
    deadline = time.monotonic() + timeout
    response = ""
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"check-in side-channel request exceeded {timeout:g}s"
                )
            try:
                kind, payload = chunks.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(
                    f"check-in side-channel request exceeded {timeout:g}s"
                )
            if kind == "error":
                raise payload
            if kind == "done":
                break
            chunk = payload
            if isinstance(chunk, dict):
                actual_model = chunk.get("model")
                choices = chunk.get("choices")
            else:
                actual_model = getattr(chunk, "model", None)
                choices = getattr(chunk, "choices", None)
            if (
                expected_model
                and actual_model
                and not _same_model(expected_model, actual_model)
            ):
                raise RuntimeError(
                    f"The provider served `{actual_model}` instead of the requested "
                    f"`{expected_model}` for a check-in; ignoring the decision."
                )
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
    except BaseException:
        cancelled.set()
        _close_stream()
        raise
    return response
