import json
import contextlib
import inspect
import os
import re
import threading
import time
import traceback
import weakref

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import litellm

from ..terminal_interface.utils.display_markdown_message import display_markdown_message
from .render_message import render_message
from .utils.run_capabilities import (
    SUBMISSION_CALLBACK_ATTRIBUTE,
    supports_submission_callback,
)


def _pending_code_message(messages):
    """The code message awaiting execution, ignoring trailing reasoning-only chunks.

    Thinking models can emit a final message chunk carrying only reasoning, which
    lands after the code block. Execution keys off the last meaningful message,
    not strictly messages[-1], or that reasoning chunk silently stops the code
    from running.
    """
    for message in reversed(messages):
        # Transport commands are not conversation content.
        if message.get("type") == "command":
            continue
        if message.get("type") == "code":
            return message
        if (
            message.get("type") == "message"
            and not (message.get("content") or "").strip()
            and message.get("reasoning_content")
        ):
            continue
        return None
    return None


_CONVERSATION_LIFECYCLE_UNSET = object()
_STREAM_OWNER_UNSET = object()
_RESPONSE_WRITE_TRACKERS = weakref.WeakSet()
_RESPONSE_WRITE_TRACKERS_LOCK = threading.RLock()


class ResponseWriteTracker:
    """Track messages written by one provider request so rollback is attempt-scoped.

    Overlapping ownerless/owned responses share the transcript. Created message
    identities plus reversible append/replace operations let a failed provider
    call undo only its own writes, preserving text another response appended to
    the same message and queued input. ``commit_request`` turns the current
    journal into completed history before the next provider request starts.
    """

    def __init__(self):
        self.created = {}
        self._operations = []
        self._originals = []
        self._original_ids = {}
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            _RESPONSE_WRITE_TRACKERS.add(self)

    def has_recorded_writes(self):
        """Return whether this request has uncommitted stored transcript writes."""
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            return bool(self.created or self._operations or self._originals)

    def commit_request(self):
        """Keep writes from a completed provider request out of later rollback."""
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            self.created.clear()
            self._operations.clear()
            self._originals.clear()
            self._original_ids.clear()

    def _created_by_this_request(self, message):
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            return self.created.get(id(message)) is message

    def message_created(self, message):
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            self.created[id(message)] = message

    def touches_message(self, message):
        """Return whether this request has uncommitted writes to ``message``."""
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            return (
                any(created is message for created in self.created.values())
                or any(operation[1] is message for operation in self._operations)
                or any(original is message for original, _ in self._originals)
            )

    def message_modified(self, message):
        """Legacy shallow snapshot hook for callers that mutate without deltas."""
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            message_id = id(message)
            if (
                self._created_by_this_request(message)
                or self._original_ids.get(message_id) is message
            ):
                return
            self._original_ids[message_id] = message
            self._originals.append((message, dict(message) if isinstance(message, dict) else message))

    def message_appended(self, message, key, start, delta):
        """Record a suffix append from the current provider request."""
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            if not delta or self._created_by_this_request(message):
                return
            self._operations.append(
                ("append", message, key, start, delta)
            )

    def message_replaced(self, message, key, old_value, new_value):
        """Record a whole-value replacement from the current provider request."""
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            if self._created_by_this_request(message):
                return
            self._operations.append(
                ("replace", message, key, old_value, new_value)
            )

    @staticmethod
    def _shift_foreign_spans(
        message,
        key,
        position,
        old_length,
        new_length,
        exclude_tracker=None,
    ):
        """Keep other active trackers' append offsets after this removal."""
        shift = new_length - old_length
        if not shift:
            return
        removed_end = position + old_length
        for tracker in tuple(_RESPONSE_WRITE_TRACKERS):
            if tracker is exclude_tracker:
                continue
            operations = []
            for operation in tracker._operations:
                if (
                    operation[0] == "append"
                    and operation[1] is message
                    and operation[2] == key
                    and operation[3] >= removed_end
                ):
                    operation = (
                        operation[0],
                        operation[1],
                        operation[2],
                        operation[3] + shift,
                        operation[4],
                    )
                operations.append(operation)
            tracker._operations = operations

    @staticmethod
    def _remove_appended_text(current, start, delta):
        end = start + len(delta)
        if current[start:end] == delta:
            return current[:start] + current[end:]
        # The prefix or exact tracked span changed underneath us. Preserve it
        # rather than deleting a coincidentally matching occurrence elsewhere.
        return current

    def _undo(self, transcript, copies=None, shift_spans=True):
        with _RESPONSE_WRITE_TRACKERS_LOCK:
            for operation in reversed(self._operations):
                if operation[0] == "append":
                    _, message, key, start, delta = operation
                    target = (
                        copies.get(id(message)) if copies is not None else message
                    )
                    if not isinstance(target, dict):
                        continue
                    current = target.get(key)
                    if isinstance(current, str):
                        updated = self._remove_appended_text(
                            current, start, delta
                        )
                        if updated != current:
                            target[key] = updated
                            if shift_spans:
                                self._shift_foreign_spans(
                                    target,
                                    key,
                                    start,
                                    len(delta),
                                    0,
                                    exclude_tracker=self,
                                )
                elif operation[0] == "replace":
                    _, message, key, old_value, new_value = operation
                    target = (
                        copies.get(id(message)) if copies is not None else message
                    )
                    if not isinstance(target, dict):
                        continue
                    current = target.get(key)
                    if (
                        isinstance(current, str)
                        and isinstance(new_value, str)
                        and isinstance(old_value, str)
                    ):
                        if current.startswith(new_value):
                            target[key] = old_value + current[len(new_value) :]
                            if shift_spans:
                                self._shift_foreign_spans(
                                    target,
                                    key,
                                    0,
                                    len(new_value),
                                    len(old_value),
                                    exclude_tracker=self,
                                )
            for message, snapshot in self._originals:
                target = (
                    copies.get(id(message)) if copies is not None else message
                )
                if isinstance(target, dict) and isinstance(snapshot, dict):
                    target.clear()
                    target.update(snapshot)
            if copies is None:
                transcript[:] = [
                    message
                    for message in transcript
                    if not self._created_by_this_request(message)
                ]
                return
            created_copies = {
                id(copies[id(message)])
                for message in self.created.values()
                if id(message) in copies
            }
            transcript[:] = [
                message
                for message in transcript
                if id(message) not in created_copies
            ]

    def undo(self, transcript):
        self._undo(transcript)

    def project_out(self, transcript, copies):
        """Remove this request from copied transcript entries without shifting live spans."""
        self._undo(transcript, copies=copies, shift_spans=False)


def snapshot_without_uncommitted_writes(transcript, keep_tracker, trackers):
    """Copy the transcript without writes owned by other active responses."""
    with _RESPONSE_WRITE_TRACKERS_LOCK:
        excluded = [
            tracker
            for tracker in trackers
            if tracker is not keep_tracker
            and (tracker.created or tracker._operations or tracker._originals)
        ]
        if not excluded:
            return list(transcript)
        copies = {
            id(message): (
                message.copy() if isinstance(message, dict) else message
            )
            for message in transcript
        }
        projected = [copies[id(message)] for message in transcript]
        for tracker in excluded:
            tracker.project_out(projected, copies)
        return projected


def respond(
    interpreter,
    stream_owner=_STREAM_OWNER_UNSET,
    conversation_lifecycle=_CONVERSATION_LIFECYCLE_UNSET,
    write_tracker=None,
):
    """
    Yields chunks.
    Responds until it decides not to run any more code or say anything else.
    """

    last_unsupported_code = ""
    insert_loop_message = False
    if stream_owner is _STREAM_OWNER_UNSET:
        stream_owner = getattr(interpreter, "_conversation_owner", None)
    if conversation_lifecycle is _CONVERSATION_LIFECYCLE_UNSET:
        conversation_lifecycle = getattr(interpreter, "_conversation_lifecycle", None)

    def still_current():
        # A response stream that was reset/replaced must not run code or mutate
        # the replacement conversation when its generator is resumed. Ownerless
        # responses (AsyncInterpreter) bind to the lifecycle token because they
        # have no stream-owner identity to compare.
        if (
            conversation_lifecycle is not None
            and getattr(interpreter, "_conversation_lifecycle", None)
            is not conversation_lifecycle
        ):
            return False
        return (
            stream_owner is None
            or getattr(interpreter, "_conversation_owner", None) is stream_owner
        )

    def mark_cancelled():
        if stream_owner is not None and hasattr(stream_owner, "response_cancelled"):
            stream_owner.response_cancelled = True
        elif stream_owner is None:
            interpreter._response_cancelled = True

    def mark_failed():
        if stream_owner is not None and hasattr(stream_owner, "response_failed"):
            stream_owner.response_failed = True
        elif stream_owner is None:
            interpreter._response_failed = True

    def mark_incomplete():
        if stream_owner is not None:
            try:
                stream_owner.response_incomplete = True
            except AttributeError:
                pass
        else:
            interpreter._response_incomplete = True

    conversation_lock = getattr(interpreter, "_conversation_lock", None)

    def current_under_lock():
        with conversation_lock or contextlib.nullcontext():
            return still_current()

    def lifecycle_current():
        return (
            conversation_lifecycle is None
            or getattr(interpreter, "_conversation_lifecycle", None)
            is conversation_lifecycle
        )

    def run_accepts_keyword(run, name):
        try:
            parameters = inspect.signature(run).parameters
        except (TypeError, ValueError):
            return None
        parameter = parameters.get(name)
        if (
            parameter is not None
            and parameter.kind is not inspect.Parameter.POSITIONAL_ONLY
        ):
            return True
        return any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )

    def run_accepts_launch_callback(run):
        try:
            parameter = inspect.signature(run).parameters.get(
                "_launch_is_current"
            )
        except (TypeError, ValueError):
            return False
        if parameter is not None and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
        # A forwarding wrapper (such as Computer.run) hides the terminal's
        # parameters behind **kwargs; only an explicit forwarding marker lets
        # this private keyword through rather than guessing from **kwargs.
        return bool(getattr(run, SUBMISSION_CALLBACK_ATTRIBUTE, False))

    def run_computer(language, code, **kwargs):
        run = interpreter.computer.run
        accepts_lifecycle = run_accepts_keyword(run, "conversation_lifecycle")
        if conversation_lifecycle is not None and accepts_lifecycle is not False:
            kwargs["conversation_lifecycle"] = conversation_lifecycle
        if "_on_submit" in kwargs and not supports_submission_callback(run):
            kwargs.pop("_on_submit")
        if "_launch_is_current" in kwargs and not run_accepts_launch_callback(run):
            kwargs.pop("_launch_is_current")
        return run(language, code, **kwargs)

    def launch_is_current(transcript, pending=None):
        """Check ownership and the captured transcript under the conversation lock.

        An ownerless response (for example one driven directly by AsyncInterpreter)
        has no token for ``still_current()`` to compare. Comparing the live
        transcript identity and, before execution, the pending code message keeps
        a reset between confirmation and launch from running in the replacement.
        """
        with conversation_lock or contextlib.nullcontext():
            if not still_current() or interpreter.messages is not transcript:
                return False
            if pending is not None and _pending_code_message(transcript) is not pending:
                return False
            return True

    def consume_computer_stream(stream, transcript, pending=None):
        """Consume a prepared sync request outside the terminal lock.

        Match the blocking ``Terminal.run(stream=False)`` coalescing contract
        while checking ownership between chunks, so reset can revoke the response
        without waiting for a long synchronous sync request to finish.
        """
        output_messages = []
        completed = False
        try:
            for chunk in stream:
                if not launch_is_current(transcript, pending):
                    return None
                if chunk.get("format") == "active_line":
                    continue
                if (
                    output_messages
                    and output_messages[-1].get("type") == chunk["type"]
                    and output_messages[-1].get("format") == chunk["format"]
                ):
                    output_messages[-1]["content"] += chunk["content"]
                else:
                    output_messages.append(chunk)
            completed = True
        finally:
            if not completed:
                close_stream = getattr(stream, "close", None)
                if callable(close_stream):
                    try:
                        close_stream()
                    except Exception:
                        pass
        if not launch_is_current(transcript, pending):
            return None
        return output_messages

    def prune_result_messages(transcript):
        if stream_owner is None:
            return
        result_messages = getattr(stream_owner, "result_messages", None)
        if not isinstance(result_messages, list):
            return
        live_ids = {id(message) for message in transcript}
        result_messages[:] = [
            message for message in result_messages if id(message) in live_ids
        ]

    def discard_incomplete_response(
        previous_last_message=None,
        transcript=None,
        baseline_message_ids=None,
        tracker=None,
    ):
        with conversation_lock or contextlib.nullcontext():
            if not still_current():
                return
            # Same-conversation loop compaction can replace the list object
            # while lifecycle and ownership remain current. Roll back against
            # the live transcript so failed partial writes do not survive it.
            if tracker is not None:
                tracker.undo(interpreter.messages)
                prune_result_messages(interpreter.messages)
                return
            if transcript is None:
                transcript = interpreter.messages
            if interpreter.messages is not transcript:
                transcript = interpreter.messages
            if previous_last_message is not None:
                original_message, snapshot = previous_last_message
                for index, current in enumerate(transcript):
                    if current is not original_message:
                        continue
                    if isinstance(current, dict) and isinstance(snapshot, dict):
                        # Restore in place so the submitted message keeps its
                        # identity for core's failed-turn removal, and an earlier
                        # assistant message remains the same object.
                        current.clear()
                        current.update(snapshot)
                    else:
                        transcript[index] = snapshot
                    break
            if baseline_message_ids is not None:
                # Commands popped by AsyncInterpreter during the request shift
                # the transcript, so the initial start index can no longer
                # identify the attempt's output. Remove only messages created
                # since the attempt started, preserving transport/user input.
                transcript[:] = [
                    message
                    for message in transcript
                    if id(message) in baseline_message_ids
                    or (
                        isinstance(message, dict)
                        and (
                            message.get("type") == "command"
                            or message.get("role") == "user"
                        )
                    )
                ]
            prune_result_messages(transcript)

    recovery_pending = False
    while True:
        if not still_current():
            return
        ## RENDER SYSTEM MESSAGE ##

        system_message = interpreter.system_message

        # Add language-specific system messages
        for language in interpreter.computer.terminal.languages:
            if hasattr(language, "system_message"):
                system_message += "\n\n" + language.system_message

        # Add custom instructions
        if interpreter.custom_instructions:
            system_message += "\n\n" + interpreter.custom_instructions

        # Add computer API system message
        if interpreter.computer.import_computer_api:
            if interpreter.computer.system_message not in system_message:
                system_message = (
                    system_message + "\n\n" + interpreter.computer.system_message
                )

        # Storing the messages so they're accessible in the interpreter's computer
        # no... this is a huge time sink.....
        # if interpreter.sync_computer:
        #     output = interpreter.computer.run(
        #         "python", f"messages={interpreter.messages}"
        #     )

        ## Rendering ↓
        rendered_system_message = render_message(interpreter, system_message)
        ## Rendering ↑

        rendered_system_message = {
            "role": "system",
            "type": "message",
            "content": rendered_system_message,
        }

        if insert_loop_message:
            # Yield two newlines to separate the LLMs reply from previous messages.
            if not current_under_lock():
                return
            yield {"role": "assistant", "type": "message", "content": "\n\n"}
            if not current_under_lock():
                return

        # Capture ownership, the active transcript, and the exact LLM input in
        # one locked section. Reset can otherwise clear the transcript between
        # the ownership guard and the provider call.
        with conversation_lock or contextlib.nullcontext():
            if not still_current():
                return
            active_messages = interpreter.messages
            assert (
                len(active_messages) > 0
            ), (
                "User message was not passed in. You need to pass in at least one message."
            )
            messages_for_llm = [rendered_system_message] + active_messages.copy()
            if insert_loop_message:
                messages_for_llm.append(
                    {
                        "role": "user",
                        "type": "message",
                        "content": loop_message,
                    }
                )
                insert_loop_message = False
            pending_code = _pending_code_message(active_messages)

        ### RUN THE LLM ###

        # Did the LLM add anything to the conversation this time around? An
        # empty reply is stored nowhere, so the transcript is unchanged and
        # re-prompting would send the identical request again, forever.
        llm_made_progress = True

        if pending_code is None:
            # No code is pending: call the LLM. A code block runs below.
            transcript_before_llm = (
                len(active_messages),
                active_messages[-1].get("content"),
            )
            if write_tracker is not None:
                write_tracker.commit_request()
            baseline_message_ids = {id(message) for message in active_messages}
            previous_last_message = (
                (
                    active_messages[-1],
                    # Shallow snapshot: streaming only replaces text/reasoning
                    # keys, and unrelated metadata may hold uncopyable objects.
                    dict(active_messages[-1]),
                )
                if active_messages
                and isinstance(active_messages[-1], dict)
                and active_messages[-1].get("role") == "assistant"
                else None
            )
            try:
                for chunk in interpreter.llm.run(messages_for_llm):
                    if not lifecycle_current():
                        return
                    yield {"role": "assistant", **chunk}
                    if not still_current():
                        return
                with conversation_lock or contextlib.nullcontext():
                    if not still_current():
                        return
                    request_recorded_writes = None
                    if write_tracker is not None:
                        has_recorded_writes = getattr(
                            write_tracker, "has_recorded_writes", None
                        )
                        if callable(has_recorded_writes):
                            request_recorded_writes = bool(has_recorded_writes())
                        # The provider request finished: its output is now a
                        # completed reply, not provisional rollback text.
                        write_tracker.commit_request()
                    if request_recorded_writes is not None:
                        # An overlapping response may own the transcript tail,
                        # while this request extended an earlier message. Judge
                        # progress from this request's own journal in that case;
                        # an empty provider reply records no writes.
                        llm_made_progress = request_recorded_writes
                    else:
                        llm_made_progress = (
                            len(interpreter.messages),
                            interpreter.messages[-1].get("content"),
                        ) != transcript_before_llm
                    # A hosted retry completes recovery only when it produced a
                    # stored reply or pending code. A stream that yields nothing
                    # must stay incomplete so the exit handler suppresses save.
                    if recovery_pending and (
                        llm_made_progress
                        or _pending_code_message(interpreter.messages) is not None
                    ):
                        recovery_pending = False

            except litellm.exceptions.BudgetExceededError:
                recovery_pending = False
                mark_failed()
                mark_incomplete()
                discard_incomplete_response(
                    previous_last_message,
                    active_messages,
                    baseline_message_ids,
                    tracker=write_tracker,
                )
                if not current_under_lock():
                    return
                interpreter.display_message(
                    f"""> Max budget exceeded

                    **Session spend:** ${litellm._current_cost}
                    **Max budget:** ${interpreter.llm.max_budget}

                    Press CTRL-C then run `interpreter --max_budget [higher USD amount]` to proceed.
                """
                )
                break

            except Exception as e:
                error_message = str(e).lower()
                if not current_under_lock():
                    # A reset/replacement superseded this response while the
                    # provider was failing. Do not show model-access prompts or
                    # apply choices to the replacement conversation.
                    recovery_pending = False
                    mark_failed()
                    mark_incomplete()
                    discard_incomplete_response(
                        previous_last_message,
                        active_messages,
                        baseline_message_ids,
                        tracker=write_tracker,
                    )
                    return

                if (
                    isinstance(e, litellm.exceptions.RateLimitError)
                    and ("exceeded" in error_message or
                         "insufficient_quota" in error_message)
                ):
                    recovery_pending = False
                    mark_cancelled()
                    mark_incomplete()
                    discard_incomplete_response(
                        previous_last_message,
                        active_messages,
                        baseline_message_ids,
                        tracker=write_tracker,
                    )
                    display_markdown_message(
                        f""" > You ran out of current quota for OpenAI's API, please check your plan and billing details. You can either wait for the quota to reset or upgrade your plan.

                        To check your current usage and billing details, visit the [OpenAI billing page](https://platform.openai.com/settings/organization/billing/overview).

                        You can also use `interpreter --max_budget [higher USD amount]` to set a budget for your sessions.
                        """
                    )
                    break

                # Discard the failed attempt's partial output before prompting
                # or re-raising so a later successful turn cannot persist it.
                discard_incomplete_response(
                    previous_last_message,
                    active_messages,
                    baseline_message_ids,
                    tracker=write_tracker,
                )

                if (
                    interpreter.offline == False
                    and ("auth" in error_message or
                         "api key" in error_message)
                ):
                    mark_failed()
                    mark_incomplete()
                    # Provide extra information on how to change API keys, if
                    # we encounter that error (Many people writing GitHub
                    # issues were struggling with this)
                    output = traceback.format_exc()
                    raise Exception(
                        f"{output}\n\nThere might be an issue with your API key(s).\n\nTo reset your API key (we'll use OPENAI_API_KEY for this example, but you may need to reset your ANTHROPIC_API_KEY, HUGGINGFACE_API_KEY, etc):\n        Mac/Linux: 'export OPENAI_API_KEY=your-key-here'. Update your ~/.zshrc on MacOS or ~/.bashrc on Linux with the new key if it has already been persisted there.,\n        Windows: 'setx OPENAI_API_KEY your-key-here' then restart terminal.\n\n"
                    )

                elif (
                    not recovery_pending
                    and interpreter.offline == False
                    and "not have access" in error_message
                ):
                    # Check for invalid model in error message and then fallback.
                    if (
                        "invalid model" in error_message
                        or "model does not exist" in error_message
                    ):
                        provider_message = f"\n\nThe model '{interpreter.llm.model}' does not exist or is invalid. Please check the model name and try again.\n\nWould you like to try Open Interpreter's hosted `i` model instead? (y/n)\n\n  "
                    elif "groq" in error_message:
                        provider_message = f"\n\nYou do not have access to {interpreter.llm.model}. Please check with Groq for more details.\n\nWould you like to try Open Interpreter's hosted `i` model instead? (y/n)\n\n  "
                    else:
                        provider_message = f"\n\nYou do not have access to {interpreter.llm.model}. If you are using an OpenAI model, you may need to add a payment method and purchase credits for the OpenAI API billing page (this is different from ChatGPT Plus).\n\nhttps://platform.openai.com/account/billing/overview\n\nWould you like to try Open Interpreter's hosted `i` model instead? (y/n)\n\n"

                    print(provider_message)

                    response = input()
                    print("")  # <- Aesthetic choice

                    if response.strip().lower() == "y":
                        with conversation_lock or contextlib.nullcontext():
                            if (
                                not still_current()
                                or interpreter.messages is not active_messages
                            ):
                                return
                            interpreter.llm.model = "i"
                        # The hosted retry needs a successful reply before this
                        # turn counts as saved; defer the terminal failure flags
                        # until we know whether recovery succeeds.
                        recovery_pending = True
                        interpreter.display_message(f"> Model set to `i`")
                        interpreter.display_message(
                            "***Note:*** *Conversations with this model will be used to train our open-source model.*\n"
                        )
                        # Rollback removed the failed partial assistant reply,
                        # so loop readiness would otherwise see the original
                        # user turn and exit without ever trying the accepted
                        # hosted model. Explicitly start the recovery request.
                        continue

                    else:
                        mark_failed()
                        mark_incomplete()
                        raise
                elif interpreter.offline and not interpreter.os:
                    mark_failed()
                    mark_incomplete()
                    raise
                else:
                    mark_failed()
                    mark_incomplete()
                    raise

        ### RUN CODE (if it's there) ###

        code_message = None
        with conversation_lock or contextlib.nullcontext():
            if (
                not still_current()
                or interpreter.messages is not active_messages
            ):
                return
            code_message = _pending_code_message(active_messages)
        if code_message is not None:
            if interpreter.verbose:
                print("Running code:", code_message)

            try:
                # Check ownership, the transcript, and the selected pending
                # message together before normalization mutates it.
                early_action = None
                early_message = None
                with conversation_lock or contextlib.nullcontext():
                    if (
                        not still_current()
                        or interpreter.messages is not active_messages
                        or _pending_code_message(active_messages) is not code_message
                    ):
                        return
                    # What language/code do you want to run?
                    language = code_message["format"].lower().strip()
                    code = code_message["content"]

                    if code.startswith("`\n"):
                        code = code[2:].strip()
                        if interpreter.verbose:
                            print("Removing `\n")
                        code_message["content"] = code  # So the LLM can see it.

                    # A common hallucination
                    if code.startswith("functions.execute("):
                        edited_code = code.replace("functions.execute(", "").rstrip(")")
                        try:
                            code_dict = json.loads(edited_code)
                            language = code_dict.get("language", language)
                            code = code_dict.get("code", code)
                            code_message[
                                "content"
                            ] = code  # So the LLM can see it.
                            code_message[
                                "format"
                            ] = language  # So the LLM can see it.
                        except:
                            pass

                    # print(code)
                    # print("---")
                    # time.sleep(2)

                    if code.strip().endswith("executeexecute"):
                        code = code.replace("executeexecute", "")
                        try:
                            code_message[
                                "content"
                            ] = code  # So the LLM can see it.
                        except:
                            pass

                    if code.replace("\n", "").replace(" ", "").startswith('{"language":'):
                        try:
                            code_dict = json.loads(code)
                            if set(code_dict.keys()) == {"language", "code"}:
                                language = code_dict["language"]
                                code = code_dict["code"]
                                code_message[
                                    "content"
                                ] = code  # So the LLM can see it.
                                code_message[
                                    "format"
                                ] = language  # So the LLM can see it.
                        except:
                            pass

                    if code.replace("\n", "").replace(" ", "").startswith("{language:"):
                        try:
                            code = code.replace("language: ", '"language": ').replace(
                                "code: ", '"code": '
                            )
                            code_dict = json.loads(code)
                            if set(code_dict.keys()) == {"language", "code"}:
                                language = code_dict["language"]
                                code = code_dict["code"]
                                code_message[
                                    "content"
                                ] = code  # So the LLM can see it.
                                code_message[
                                    "format"
                                ] = language  # So the LLM can see it.
                        except:
                            pass

                    # Normalize aliases ("bash" -> "shell", "py" -> "python") after
                    # the wrapped-code extraction above, which can replace the
                    # language again (`{"language": "py", ...}`). This must run
                    # before the python-only fix-ups below so aliased blocks share
                    # one process and hit them (#323). Via get_language (rather
                    # than Terminal.canonical_language) so stubbed terminals in
                    # tests keep working.
                    lang_class = interpreter.computer.terminal.get_language(language)
                    if lang_class is not None:
                        language = lang_class.name.lower()
                        code_message["format"] = language

                    if (
                        language == "text"
                        or language == "markdown"
                        or language == "plaintext"
                    ):
                        # It does this sometimes just to take notes. Let it, it's useful.
                        # In the future we should probably not detect this behavior as code at all.
                        real_content = code_message["content"]
                        code_message.clear()
                        code_message.update(
                            {
                                "role": "assistant",
                                "type": "message",
                                "content": f"```\n{real_content}\n```",
                            }
                        )
                        continue

                    # Is this language enabled/supported?
                    if interpreter.computer.terminal.get_language(language) is None:
                        output = f"`{language}` disabled or not supported."
                        early_action = "unsupported"
                        early_message = {
                            "role": "computer",
                            "type": "console",
                            "format": "output",
                            "content": output,
                        }
                    # Is there any code at all?
                    elif code.strip() == "":
                        early_action = "empty"
                        early_message = {
                            "role": "computer",
                            "type": "console",
                            "format": "output",
                            "content": "Code block was empty. Please try again, be sure to write code before executing.",
                        }

                if early_action == "unsupported":
                    if not launch_is_current(active_messages):
                        return
                    yield early_message
                    # Let the response continue so it can deal with the unsupported code in another way. Also prevent looping on the same piece of code.
                    if code != last_unsupported_code:
                        last_unsupported_code = code
                        continue
                    else:
                        break
                if early_action == "empty":
                    if not launch_is_current(active_messages):
                        return
                    yield early_message
                    # Without breaking, the loop re-enters this branch forever because
                    # the code message is still empty.
                    break

                # Yield a message, such that the user can stop code execution if they want to
                if not launch_is_current(active_messages, code_message):
                    return
                try:
                    yield {
                        "role": "computer",
                        "type": "confirmation",
                        "format": "execution",
                        "content": {
                            "type": "code",
                            "format": language,
                            "content": code,
                        },
                    }
                except GeneratorExit:
                    # The user might exit here.
                    # We need to tell python what we (the generator) should do if they exit
                    break

                with conversation_lock or contextlib.nullcontext():
                    if (
                        not still_current()
                        or interpreter.messages is not active_messages
                        or _pending_code_message(active_messages) is not code_message
                    ):
                        return
                    # They may have edited the code! Grab it again
                    code = [
                        m for m in active_messages if m["type"] == "code"
                    ][-1]["content"]

                # don't let it import computer — we handle that!
                if interpreter.computer.import_computer_api and language == "python":
                    code = code.replace("import computer\n", "pass\n")
                    code = re.sub(
                        r"import computer\.(\w+) as (\w+)", r"\2 = computer.\1", code
                    )
                    code = re.sub(
                        r"from computer import (.+)",
                        lambda m: "\n".join(
                            f"{x.strip()} = computer.{x.strip()}"
                            for x in m.group(1).split(", ")
                        ),
                        code,
                    )
                    code = re.sub(r"import computer\.\w+\n", "pass\n", code)
                    # If it does this it sees the screenshot twice (which is expected jupyter behavior)
                    if any(
                        code.strip().split("\n")[-1].startswith(text)
                        for text in [
                            "computer.display.view",
                            "computer.display.screenshot",
                            "computer.view",
                            "computer.screenshot",
                        ]
                    ):
                        code = code + "\npass"

                # sync up some things (is this how we want to do this?)
                interpreter.computer.verbose = interpreter.verbose
                interpreter.computer.debug = interpreter.debug
                interpreter.computer.emit_images = interpreter.llm.supports_vision
                interpreter.computer.max_output = interpreter.max_output

                terminal_lock = getattr(
                    getattr(interpreter.computer, "terminal", None),
                    "_run_lock",
                    None,
                )
                if not hasattr(type(terminal_lock), "__enter__"):
                    terminal_lock = None

                # sync up the interpreter's computer with your computer
                try:
                    if interpreter.sync_computer and language == "python":
                        # Terminal rechecks this launch callback atomically
                        # before claiming its run token; consuming the stream
                        # unlocked keeps reset responsive during kernel work.
                        if not launch_is_current(active_messages, code_message):
                            return
                        computer_dict = interpreter.computer.to_dict()
                        if "_hashes" in computer_dict:
                            computer_dict.pop("_hashes")
                        if "system_message" in computer_dict:
                            computer_dict.pop("system_message")
                        computer_json = json.dumps(computer_dict)
                        if not launch_is_current(active_messages, code_message):
                            return
                        sync_code = f"""import json\ncomputer.load_dict(json.loads('''{computer_json}'''))"""
                        sync_tracked = supports_submission_callback(
                            interpreter.computer.run
                        )

                        def run_sync_until_submitted():
                            sync_submitted = False

                            def mark_sync_submitted():
                                nonlocal sync_submitted
                                sync_submitted = True

                            sync_stream = run_computer(
                                "python",
                                sync_code,
                                stream=True,
                                _on_submit=mark_sync_submitted,
                                _launch_is_current=lambda: launch_is_current(
                                    active_messages, code_message
                                ),
                            )
                            result = consume_computer_stream(
                                sync_stream, active_messages, code_message
                            )
                            return result, sync_submitted

                        for attempt in range(2):
                            sync_result, sync_submitted = (
                                run_sync_until_submitted()
                            )
                            if sync_result is None:
                                return
                            if not sync_tracked or sync_submitted:
                                break
                            if attempt == 0 and not launch_is_current(
                                active_messages, code_message
                            ):
                                return
                        if sync_tracked and not sync_submitted:
                            yield {
                                "role": "computer",
                                "type": "console",
                                "format": "output",
                                "content": (
                                    "Code was not run: the pre-execution computer "
                                    "sync was superseded before submission."
                                ),
                            }
                            return
                except Exception as e:
                    if interpreter.debug:
                        raise
                    print(str(e))
                    print("Failed to sync iComputer with your Computer. Continuing...")

                ## ↓ CODE IS RUN HERE

                submitted = False
                stream_yielded_output = False
                submission_tracked = supports_submission_callback(
                    interpreter.computer.run
                )

                def mark_submitted():
                    nonlocal submitted
                    submitted = True

                if not launch_is_current(active_messages, code_message):
                    return
                # Terminal constructs a missing runtime outside both locks and
                # rechecks this launch callback before claiming its run token,
                # so reset can revoke the response or terminate runtimes even
                # while runtime construction is blocked.
                computer_stream = run_computer(
                    language,
                    code,
                    stream=True,
                    _on_submit=mark_submitted,
                    _launch_is_current=lambda: launch_is_current(
                        active_messages, code_message
                    ),
                )
                for line in computer_stream:
                    if not launch_is_current(active_messages):
                        return
                    stream_yielded_output = True
                    yield {"role": "computer", **line}
                    if not launch_is_current(active_messages):
                        return

                ## ↑ CODE IS RUN HERE

                if not launch_is_current(active_messages):
                    return
                if submission_tracked and not submitted and not stream_yielded_output:
                    yield {
                        "role": "computer",
                        "type": "console",
                        "format": "output",
                        "content": (
                            "Code was not run: the submission was superseded "
                            "before execution."
                        ),
                    }

                # sync up your computer with the interpreter's computer
                try:
                    if interpreter.sync_computer and language == "python":
                        # Terminal constructs and claims the sync launch with
                        # the same lifecycle handoff; only the final ownership
                        # check and snapshot application reacquire both locks,
                        # in reset's terminal-then-conversation order.
                        if not launch_is_current(active_messages):
                            return
                        sync_stream = run_computer(
                            "python",
                            """
                            import json
                            computer_dict = computer.to_dict()
                            if '_hashes' in computer_dict:
                                computer_dict.pop('_hashes')
                            if "system_message" in computer_dict:
                                computer_dict.pop("system_message")
                            print(json.dumps(computer_dict))
                            """,
                            stream=True,
                            _launch_is_current=lambda: launch_is_current(
                                active_messages
                            ),
                        )
                        result = consume_computer_stream(sync_stream, active_messages)
                        if result is None:
                            return
                        result = result[-1]["content"]
                        with terminal_lock or contextlib.nullcontext():
                            with conversation_lock or contextlib.nullcontext():
                                if (
                                    not still_current()
                                    or interpreter.messages is not active_messages
                                ):
                                    return
                                interpreter.computer.load_dict(
                                    json.loads(result.strip('"').strip("'"))
                                )
                except Exception as e:
                    if interpreter.debug:
                        raise
                    print(str(e))
                    print("Failed to sync your Computer with iComputer. Continuing.")

                # yield final "active_line" message, as if to say, no more code is running. unhighlight active lines
                # (is this a good idea? is this our responsibility? i think so — we're saying what line of code is running! ...?)
                if not launch_is_current(active_messages):
                    return
                yield {
                    "role": "computer",
                    "type": "console",
                    "format": "active_line",
                    "content": None,
                }

            except KeyboardInterrupt:
                mark_cancelled()
                break  # It's fine.
            except Exception:
                if not launch_is_current(active_messages):
                    return
                yield {
                    "role": "computer",
                    "type": "console",
                    "format": "output",
                    "content": traceback.format_exc(),
                }

        else:
            ## LOOP MESSAGE
            # This makes it utter specific phrases if it doesn't want to be told to "Proceed."

            def transfer_compacted_result_ownership(removed, kept):
                """Point active response results at the assistant message that absorbed their reply."""
                for tracker in tuple(
                    getattr(interpreter, "_active_response_write_trackers", ())
                ):
                    result_messages = getattr(tracker, "result_messages", None)
                    if not isinstance(result_messages, list) or not any(
                        message is removed for message in result_messages
                    ):
                        continue
                    preserved = []
                    kept_present = False
                    for message in result_messages:
                        if message is kept:
                            if kept_present:
                                continue
                            kept_present = True
                            preserved.append(message)
                        elif message is removed:
                            if not kept_present:
                                preserved.append(kept)
                                kept_present = True
                        else:
                            preserved.append(message)
                    result_messages[:] = preserved

            loop_message = interpreter.loop_message
            if interpreter.os:
                loop_message = loop_message.replace(
                    "If the entire task I asked for is done,",
                    "If the entire task I asked for is done, take a screenshot to verify it's complete, or if you've already taken a screenshot and verified it's complete,",
                )
            loop_breakers = interpreter.loop_breakers

            conversation_lock = getattr(interpreter, "_conversation_lock", None)
            with conversation_lock or contextlib.nullcontext():
                if not still_current():
                    return
                loop_ready = bool(
                    interpreter.loop
                    and llm_made_progress
                    and interpreter.messages
                    and interpreter.messages[-1].get("role", "") == "assistant"
                    and not any(
                        task_status in interpreter.messages[-1].get("content", "")
                        for task_status in loop_breakers
                    )
                )
                if loop_ready:
                    # Remove past loop_message messages in place so this
                    # response keeps its captured transcript identity.
                    interpreter.messages[:] = [
                        message
                        for message in interpreter.messages
                        if message.get("content", "") != loop_message
                    ]
                    active_trackers = tuple(
                        getattr(
                            interpreter, "_active_response_write_trackers", ()
                        )
                    )

                    def has_uncommitted_text(message):
                        return any(
                            tracker.touches_message(message)
                            for tracker in active_trackers
                        )

                    # Combine adjacent assistant messages, so hopefully it learns to just keep going!
                    combined_messages = []
                    for message in interpreter.messages:
                        if (
                            combined_messages
                            and message["role"] == "assistant"
                            and combined_messages[-1]["role"] == "assistant"
                            and message["type"] == "message"
                            and combined_messages[-1]["type"] == "message"
                            and not has_uncommitted_text(combined_messages[-1])
                            and not has_uncommitted_text(message)
                        ):
                            combined_messages[-1]["content"] += (
                                "\n" + message["content"]
                            )
                            transfer_compacted_result_ownership(
                                message, combined_messages[-1]
                            )
                        else:
                            combined_messages.append(message)
                    interpreter.messages[:] = combined_messages
            if loop_ready:
                # Send model the loop_message:
                insert_loop_message = True

                continue

            # Doesn't want to run code. We're done!
            break

    if recovery_pending:
        mark_failed()
        mark_incomplete()
    return
