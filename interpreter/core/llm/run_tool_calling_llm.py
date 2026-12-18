import copy
import json
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

from .utils.merge_deltas import merge_deltas
from .utils.normalize_double_escaped_arguments import (
    normalize_double_escaped_arguments,
)
from .utils.parse_partial_json import parse_partial_json

_pending_tool_calls_context = ContextVar("pending_tool_calls_context", default=None)


def history_continues_snapshot(current, snapshot):
    """Whether ``current`` is the same conversation as ``snapshot``.

    A retry passes the unchanged snapshot; an external executor appends the
    assistant response and its tool output to it before continuing. Anything
    else (a shorter history, or one whose leading entries changed) is a
    replacement conversation whose queued calls must not replay.
    """
    return isinstance(current, list) and isinstance(snapshot, list) and (
        current == snapshot
        or (len(current) > len(snapshot) and current[: len(snapshot)] == snapshot)
    )


def _appended_turn_has_user_message(current, snapshot):
    """Whether entries added after ``snapshot`` start a new user turn."""
    return any(
        isinstance(entry, dict) and entry.get("role") == "user"
        for entry in current[len(snapshot) :]
    )


def get_pending_tool_calls(interpreter):
    """Return the pending tool-call queue active for this request.

    A normal conversation keeps its queue on the interpreter between turns.
    Helper requests (``computer.ai.chat``/``fast_llm``) enter an isolated
    context so they cannot consume or publish the owning conversation's queue.
    """
    queue = _pending_tool_calls_context.get()
    if queue is not None:
        return queue
    return getattr(interpreter, "_pending_tool_calls", None)


@contextmanager
def isolated_pending_tool_calls(interpreter):
    """Run a helper request with a private pending tool-call queue.

    ContextVar state is local to the thread/context, so concurrent fast_llm
    workers do not overwrite the owning conversation's interpreter queue.
    """
    token = _pending_tool_calls_context.set([])
    try:
        yield
    finally:
        _pending_tool_calls_context.reset(token)


# Legacy raw-code tool names carry source text rather than JSON arguments.
_RAW_CODE_TOOL_NAMES = ("python", "functions")

tool_schema = {
    "type": "function",
    "function": {
        "name": "execute",
        "description": "Executes code on the user's machine **in the users local environment** and returns the output",
        "parameters": {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "description": "The programming language (required parameter to the `execute` function)",
                    "enum": [
                        # This will be filled dynamically with the languages OI has access to.
                    ],
                },
                "code": {
                    "type": "string",
                    "description": "The code to execute (required)",
                },
            },
            "required": ["language", "code"],
        },
    },
}


def _tool_call_entry_function(entry):
    """Return the function payload of a tool call entry, object or dict."""
    if isinstance(entry, dict):
        return entry.get("function")
    return getattr(entry, "function", None)


def _function_name_and_arguments(function):
    """Return (name, arguments) of a function payload, object or dict."""
    if isinstance(function, dict):
        return function.get("name"), function.get("arguments")
    return getattr(function, "name", None), getattr(function, "arguments", None)


def _tool_call_entry_identity(entry):
    """Return (id, index) of a tool-call entry, object or dict."""
    if isinstance(entry, dict):
        return entry.get("id"), entry.get("index")
    return getattr(entry, "id", None), getattr(entry, "index", None)


def _tool_call_entry_key(entry, position):
    """Return a stable identity for a tool call entry across chunks.

    Streaming providers attach an index to every chunk of a call but the
    id only to its first chunk, so the index leads when present. Entries
    with neither (non-streamed shapes) fall back to their position in the
    chunk — which preserves today's behavior exactly for single-call flows.
    """
    if isinstance(entry, dict):
        if entry.get("index") is not None:
            return ("index", entry["index"])
        return entry.get("id") or ("pos", position)
    index = getattr(entry, "index", None)
    if index is not None:
        return ("index", index)
    return getattr(entry, "id", None) or ("pos", position)


def _queued_call_owns_index(llm, entry_index, queue=None):
    """Whether a call waiting in the queue already claimed this index.

    Providers restamp tool-call indexes per chunk, so an index alone
    identifies nothing: two calls can share one (see
    ``tests/test_parallel_tool_calls.py``). A fragment carrying only an
    index continues the call that claimed it, which may be a queued call
    rather than the primary one; assigning it to the primary would leave
    the queued call truncated and corrupt the primary's arguments.
    """
    if queue is None:
        queue = get_pending_tool_calls(llm.interpreter)
    return any(queued.get("index") == entry_index for queued in queue or ())


def _queued_call_owns_id(llm, entry_id, queue=None):
    """Whether a call waiting in the queue already claimed this id.

    Explicit ids are authoritative, so a late id on the primary call must
    not be adopted when a queued call already owns it: the fragment is that
    queued call's continuation, not the primary's.
    """
    if queue is None:
        queue = get_pending_tool_calls(llm.interpreter)
    return any(entry_id in (queued.get("ids") or ()) for queued in queue or ())


def _queued_call_can_claim_first_index(queue):
    """Whether a queued call opened with an id but has not claimed an index."""
    return any(
        queued.get("ids") and queued.get("index") is None for queued in queue or ()
    )


def _entry_has_function_name(entry):
    """Whether an entry carries a function name rather than a bare continuation."""
    function = _tool_call_entry_function(entry)
    if function is None:
        return False
    name, _arguments = _function_name_and_arguments(function)
    return bool(name)


def _queue_extra_tool_call(llm, entry, key, queue=None):
    """Stash one extra parallel tool call for a later turn.

    The pipeline below executes a single call per turn, so entries beyond
    the first of a parallel response wait on the interpreter instead of
    being silently dropped. Fragments of one queued call are concatenated,
    so calls split across streamed chunks still arrive whole.

    Identity matches the primary path: an id is authoritative, an index is a
    fallback, and an index-only fragment whose call opened without an index
    attaches to the most recent id-only queued call.
    """
    if queue is None:
        queue = get_pending_tool_calls(llm.interpreter)
        if queue is None:
            queue = llm.interpreter._pending_tool_calls = []
    function = _tool_call_entry_function(entry)
    if function is None:
        return
    name, arguments = _function_name_and_arguments(function)
    entry_id, entry_index = _tool_call_entry_identity(entry)
    if not name and not arguments:
        # Keep an identity-bearing empty sibling as a placeholder so its
        # later fragments attach to it instead of the primary call. It is
        # never published unless usable function content arrives.
        if entry_id is None and entry_index is None:
            return
        for queued in queue:
            if (entry_id is not None and entry_id in queued.get("ids", ())) or (
                entry_id is None and entry_index is not None and queued.get("index") == entry_index
            ):
                return
        queue.append({
            "id": str(key),
            "ids": [entry_id] if entry_id is not None else [],
            "index": entry_index,
            "name": None,
            "arguments": "",
            "placeholder": True,
        })
        return

    target = None
    if entry_id is not None:
        for queued in queue:
            if entry_id in queued.get("ids", ()):
                target = queued
                break
    if target is None and entry_index is not None:
        for queued in queue:
            # An index is not an identity: providers restamp indexes per
            # chunk, so two calls can share one. Never attach a fragment
            # carrying a new id to a call that already has a different one.
            if queued.get("index") == entry_index and (
                entry_id is None or not queued.get("ids")
            ):
                target = queued
    if target is None and entry_index is not None and entry_id is None and not name:
        # The call opened with an id but no index; this is its first
        # index-bearing fragment. A fragment that names a function is a
        # separate sibling call, not a continuation of an unindexed one.
        for queued in reversed(queue):
            if queued.get("ids") and queued.get("index") is None:
                target = queued
                break
    if (
        target is None
        and entry_id is None
        and entry_index is None
        and not name
        and queue
    ):
        # Only a nameless continuation fragment attaches to the call in
        # progress. An identity-less entry that names its function is a
        # sibling call of its own: appending its arguments to the previous
        # call would merge two complete sibling calls into one.
        target = queue[-1]

    if target is None:
        target = {
            "id": str(key),
            "ids": [entry_id] if entry_id is not None else [],
            "index": entry_index,
            "name": name,
            "arguments": arguments or "",
        }
        queue.append(target)
        return

    if entry_id is not None and entry_id not in target.setdefault("ids", []):
        target["ids"].append(entry_id)
    if entry_index is not None:
        target["index"] = entry_index
    if name and not target.get("name"):
        target["name"] = name
    target["arguments"] = (target.get("arguments") or "") + (arguments or "")
    if target.get("name") or target["arguments"]:
        target.pop("placeholder", None)


def _queued_tool_call_chunk(queued):
    """Wrap a queued call as a stream chunk the loop below already handles."""
    entry = SimpleNamespace(
        id=queued["id"],
        function=SimpleNamespace(name=queued["name"], arguments=queued["arguments"]),
    )
    return {"choices": [{"delta": {"tool_calls": [entry]}}]}


def process_messages(messages):
    processed_messages = []
    last_tool_id = 0

    i = 0
    while i < len(messages):
        message = messages[i]

        if message.get("function_call"):
            last_tool_id += 1
            tool_id = f"toolu_{last_tool_id}"

            # Convert function_call to tool_calls
            function = message.pop("function_call")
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
            # This handles orphaned function responses
            last_tool_id += 1
            tool_id = f"toolu_{last_tool_id}"

            # Add a tool call before this orphaned tool response
            processed_messages.append(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": tool_id,
                            "type": "function",
                            "function": {
                                "name": "execute",
                                "arguments": "# Automated tool call to fetch more output, triggered by the user.",
                            },
                        }
                    ],
                }
            )

            # Process the function response
            message["role"] = "tool"
            message["tool_call_id"] = tool_id
            processed_messages.append(message)

        else:
            # For non-tool-related messages, just add them as is
            processed_messages.append(message)

        i += 1

    return processed_messages


def run_tool_calling_llm(llm, request_params):
    ## Setup

    # Add languages OI has access to
    tool_schema["function"]["parameters"]["properties"]["language"]["enum"] = [
        i.name.lower() for i in llm.interpreter.computer.terminal.languages
    ]
    request_params["tools"] = [tool_schema]

    request_params["messages"] = process_messages(request_params["messages"])

    # Snapshot the raw conversation before rendering/streaming changes it.
    # Queue provenance tracks user turns, not a dynamic system prompt
    # re-render or the assistant chunks appended while this response streams.
    raw_messages = copy.deepcopy(
        list(getattr(llm.interpreter, "messages", None) or ())
    )
    queue_at_start = getattr(llm.interpreter, "_pending_tool_calls", None)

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
    # Identity of the call executed this turn; entries for any other call
    # in the same response are queued for later turns (see below). The id is
    # the identity that holds; the index is a fallback and may arrive on a
    # later fragment, so both are tracked.
    primary_call_key = None
    primary_call_ids = set()
    primary_call_index = None
    accumulated_review = ""
    review_category = None
    buffer = ""
    # Extra calls found in this response stay response-local until the
    # stream completes: a failed or closed stream must not publish partial
    # tool calls to a later turn.
    staged_calls = []

    pending_calls = get_pending_tool_calls(llm.interpreter)
    if pending_calls:
        current = raw_messages
        raw_last_role = raw_messages[-1].get("role") if raw_messages else None

        def _queued_call_still_continues(queued):
            if queued.get("placeholder"):
                return True
            queued_token = queued.get("messages")
            if queued_token is None:
                return raw_last_role != "user"
            if current == queued_token:
                return True
            continues_own_history = history_continues_snapshot(current, queued_token)
            return continues_own_history and not _appended_turn_has_user_message(
                current, queued_token
            )

        # Drop each stale entry separately: an obsolete batch must not take a
        # newer turn's valid sibling down with it just because it sits first.
        # A same-conversation continuation may append assistant or computer
        # output, including via an external executor, but an appended user
        # message (even hidden behind a computer-output tail) starts a new turn.
        pending_calls[:] = [
            queued
            for queued in pending_calls
            if _queued_call_still_continues(queued)
        ]
    if pending_calls:
        # A previous turn received more tool calls than the pipeline can
        # execute at once: serve the next queued call now, without spending
        # an LLM call, so every call runs in turn order.
        queued = pending_calls.pop(0)
        if queued.get("review"):
            # The original response passed the judge layer; carry its
            # verdict so the replayed call passes the check below too.
            accumulated_review = queued["review"]
        stream = [_queued_tool_call_chunk(queued)]
        active_queue = pending_calls
    else:
        stream = llm.completions(**request_params)
        active_queue = staged_calls

    def _route_tool_call_entry(
        entry, position, entries, primary_entries, opening=False
    ):
        nonlocal primary_call_index
        key = _tool_call_entry_key(entry, position)
        entry_id, entry_index = _tool_call_entry_identity(entry)
        belongs = False
        if opening:
            # The primary was selected from this same delta. Only entries that
            # repeat its identity continue it; a different id, index, or an
            # identity-less sibling is a separate call and must be queued with
            # its claims recorded before the next entry is routed.
            if entry_id is not None:
                belongs = entry_id in primary_call_ids
            elif entry_index is not None:
                belongs = (
                    not _entry_has_function_name(entry)
                    and entry_index == primary_call_index
                )
            else:
                belongs = False
            if belongs:
                primary_entries.append((key, entry))
                if entry_id is not None:
                    primary_call_ids.add(entry_id)
                if entry_index is not None:
                    primary_call_index = entry_index
            else:
                _queue_extra_tool_call(llm, entry, key, queue=active_queue)
            return
        if entry_id is not None:
            if entry_id in primary_call_ids:
                belongs = True
            elif (
                not primary_call_ids
                and not _queued_call_owns_id(llm, entry_id, queue=active_queue)
                and (
                    entry_index is None
                    or primary_call_index is None
                    or entry_index == primary_call_index
                )
            ):
                # The call opened without an id; it may still receive one with
                # a later fragment unless that id already names a queued call.
                belongs = True
        elif entry_index is not None:
            # An index-only fragment continues whichever call claimed that
            # index. Providers restamp indexes per chunk, so the primary call
            # and a queued call can share one. An unclaimed index continues
            # the primary call when this is a bare continuation, including
            # after the provider renumbers it; a named entry with no id is a
            # sibling call and must queue separately.
            named_entry = _entry_has_function_name(entry)
            queued_claims = _queued_call_owns_index(
                llm, entry_index, queue=active_queue
            ) or (
                not named_entry
                and entry_index != primary_call_index
                and _queued_call_can_claim_first_index(active_queue)
            )
            belongs = not queued_claims and not named_entry
        else:
            # An identity-less entry continues the active call. When a
            # parallel call is queued, queue regardless of chunk shape (the
            # multi-entry case already routes it through _queue_extra_tool_call,
            # which attaches it to the latest queued call). Only with nothing
            # queued does a lone nameless entry fall back to the primary call.
            # A named entry is a sibling and must queue.
            belongs = (
                len(entries) == 1
                and not active_queue
                and not _entry_has_function_name(entry)
            )
        if belongs:
            primary_entries.append((key, entry))
            if entry_id is not None:
                primary_call_ids.add(entry_id)
            if entry_index is not None:
                primary_call_index = entry_index
        else:
            # Record the sibling's id/index claims before routing the next
            # entry in this same delta, so its tail attaches to it instead of
            # the primary call.
            _queue_extra_tool_call(llm, entry, key, queue=active_queue)

    stream_truncated = False
    for chunk in stream:
        if "choices" not in chunk or len(chunk["choices"]) == 0:
            # This happens sometimes
            continue

        if chunk["choices"][0].get("finish_reason") == "length":
            stream_truncated = True
        delta = chunk["choices"][0]["delta"]

        # Thinking-model reasoning must reach history even when this delta
        # carries no usable content (a reasoning-only delta, or one the
        # tool-call transform below replaces). Capture it before the
        # transform drops it.
        reasoning = delta.get("reasoning_content") or ""

        # Content in a delta of its own after a tool call is a judge layer's
        # review of the code (see below). Content packed into the *same* delta
        # as the tool call carries no such ordering: providers that collapse a
        # turn into a single message (litellm's ollama_chat and Gemini
        # builders) put the assistant's own text there. Position cannot tell
        # the two apart once the message is collapsed, so the review tags do.
        content_is_review = function_call_detected

        # Convert tool call into function call, which we have great parsing logic for below
        if "tool_calls" in delta and delta["tool_calls"]:
            # Content packed into the *same* delta as a tool call carries no
            # ordering, so the verdict tags classify it — independently for
            # every such delta, not just the first. A later delta mixing the
            # assistant's narration with a tool-call continuation must not
            # inherit review status from the earlier call. Deltas arrive as
            # dicts or objects depending on the provider/litellm version,
            # hence both.
            if isinstance(delta, dict):
                content = delta.get("content")
            else:
                content = getattr(delta, "content", None)

            if content:
                # A review already opened by an earlier content-only delta must
                # stay a review even when the body arrives with a later
                # tool-call fragment and contains no opening tag itself.
                content_is_review = review_category is not None or any(
                    tag in content for tag in ["<safe>", "<warning>", "<unsafe>"]
                )

            # import pdb; pdb.set_trace()
            entries = delta["tool_calls"]
            if primary_call_key is None:
                # The first entry that carries a usable function becomes the
                # call this turn runs. A leading malformed entry must not hide
                # a later valid one (#254).
                chosen = None
                for i, entry in enumerate(entries):
                    function = _tool_call_entry_function(entry)
                    if function is None:
                        continue
                    name, arguments = _function_name_and_arguments(function)
                    if not name and not arguments:
                        continue
                    chosen = i
                    break
                if chosen is None:
                    # No entry in this chunk carries usable function content
                    # yet: leave the primary call unselected and reserve
                    # nothing. Providers stream a call's identity before its
                    # arguments, so committing to the empty entry here would
                    # make a call completed by a later fragment look like a
                    # second, parallel call and queue it instead of running
                    # it (the #254 symptom, one chunk later).
                    primary_entries = []
                else:
                    chosen_entry = entries[chosen]
                    primary_call_key = _tool_call_entry_key(chosen_entry, chosen)
                    entry_id, entry_index = _tool_call_entry_identity(chosen_entry)
                    if entry_id is not None:
                        primary_call_ids.add(entry_id)
                    if entry_index is not None:
                        primary_call_index = entry_index
                    primary_entries = [(primary_call_key, chosen_entry)]
                    # Route every other entry in the opening chunk with the
                    # same identity rules later chunks use. Treating them all
                    # as unexamined extras both queued primary fragments and
                    # let sibling claims attach to the wrong call.
                    for i, entry in enumerate(entries):
                        if i != chosen:
                            _route_tool_call_entry(
                                entry, i, entries, primary_entries, opening=True
                            )
            else:
                # Match fragments the way merge_deltas does: the id is the
                # identity that holds, the index is a fallback, and it may
                # arrive after the call opened. A fresh per-chunk key would
                # give the opening fragment an id key and its index-only
                # continuation a different index key, queuing the rest of the
                # call as a second call with malformed arguments.
                primary_entries = []
                for i, entry in enumerate(entries):
                    _route_tool_call_entry(entry, i, entries, primary_entries)
            function_name = None
            function_arguments = ""
            has_usable_function = False
            for _key, entry in primary_entries:
                function = _tool_call_entry_function(entry)
                if function is None:
                    continue
                name, arguments = _function_name_and_arguments(function)
                # A nameless continuation still belongs to a call in
                # progress: merge_deltas skips its None name and appends the
                # arguments to the accumulated call. An entry with neither a
                # name nor arguments (including empty strings) carries
                # nothing to merge; keep scanning for usable fragments.
                if not name and not arguments:
                    continue
                has_usable_function = True
                if name and not function_name:
                    function_name = name
                if arguments:
                    function_arguments += arguments
            if has_usable_function:
                function_call_detected = True
                delta = {
                    # Carry the content across: rebuilding the delta out of the
                    # tool call alone threw away text sent in the same message.
                    "content": content,
                    "function_call": {
                        "name": function_name,
                        "arguments": function_arguments,
                    },
                }
            else:
                # No entry carried a usable function. The raw tool_calls list is
                # nothing the merge step can consume (merge_deltas cannot
                # dict() it), so drop the key and keep any message content,
                # rather than crashing (#254). dict() works on plain dicts and
                # litellm Delta objects alike; .items() only works on the
                # former (#267). Dropping only tool_calls keeps text and
                # reasoning from the same delta together in history.
                delta = dict(delta)
                delta.pop("tool_calls", None)

        # Accumulate deltas
        accumulated_deltas = merge_deltas(accumulated_deltas, delta)

        if reasoning and not (
            "content" in delta and delta["content"] and not function_call_detected
        ):
            # No message chunk below will carry this reasoning (a
            # reasoning-only delta, a delta replaced by the tool-call
            # transform, or judge-review content), so emit it on its own for
            # history accumulation.
            yield {
                "type": "message",
                "content": "",
                "reasoning_content": reasoning,
            }

        if "content" in delta and delta["content"]:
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
                message_chunk = {"type": "message", "content": delta["content"]}
                if delta.get("reasoning_content"):
                    message_chunk["reasoning_content"] = delta[
                        "reasoning_content"
                    ]
                yield message_chunk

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
            code_delta = accumulated_deltas["function_call"]["arguments"][len(code) :]
            # Update the code
            code = accumulated_deltas["function_call"]["arguments"]
            # Yield the delta
            if code_delta:
                yield {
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
                        # Calculate the delta (new characters only)
                        code_delta = arguments["code"][len(code) :]
                        # Update the code
                        code = arguments["code"]
                        # Yield the delta
                        if code_delta:
                            yield {
                                "type": "code",
                                "format": language,
                                "content": code_delta,
                            }
                else:
                    if llm.interpreter.verbose:
                        print("Arguments not a dict.")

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
        if function_call_detected and not accumulated_review:
            raise Exception("Judge layer required but did not run.")

    def _staged_call_usable(call):
        if not call.get("name") or not call.get("arguments"):
            return False
        # Raw-code calls carry source text, not JSON. JSON validity cannot
        # prove the provider finished writing source text, so a length marker
        # always invalidates them; the stream's finish state is the only
        # completeness signal for raw code.
        if call["name"] in _RAW_CODE_TOOL_NAMES:
            return not stream_truncated
        # Structured calls must be complete JSON with the execute fields the
        # replay path expects, regardless of whether the provider sent a
        # length marker: parse_partial_json would otherwise close a truncated
        # execute prefix and replay it as executable code, and a scalar JSON
        # value would crash replay before the next valid sibling can run.
        try:
            arguments = json.loads(call["arguments"])
        except Exception:
            return False
        if not isinstance(arguments, dict):
            return False
        arguments = normalize_double_escaped_arguments(arguments)
        return isinstance(arguments.get("language"), str) and isinstance(
            arguments.get("code"), str
        )

    publishable = [c for c in staged_calls if _staged_call_usable(c)]
    queue_still_owned = (
        getattr(llm.interpreter, "_pending_tool_calls", None) is queue_at_start
    )
    if publishable and queue_still_owned:
        published = get_pending_tool_calls(llm.interpreter)
        if published is None:
            published = llm.interpreter._pending_tool_calls = []
        published.extend(publishable)

    if queue_still_owned:
        for queued in get_pending_tool_calls(llm.interpreter) or []:
            if queued.get("placeholder"):
                continue
            # Stamp this response's judge-layer verdict on the calls it queued,
            # so replaying them on a later turn carries the original verdict.
            # Entries left over from an earlier response keep their own. Also
            # snapshot the messages they were queued for, so a later user turn
            # is recognized as new input (stale) rather than a retry (serve).
            queued.setdefault("review", accumulated_review)
            queued.setdefault("messages", raw_messages)
