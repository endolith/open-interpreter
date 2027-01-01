import asyncio
import contextlib
import contextvars
import hashlib
import inspect
import json
import os
import shutil
import socket
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse

import shortuuid
from pydantic import BaseModel
from starlette.websockets import WebSocketState

from .core import OpenInterpreter

last_start_time = 0

try:
    from janus import AsyncQueueShutDown as _JanusAsyncQueueShutDown
    from janus import SyncQueueShutDown as _JanusSyncQueueShutDown
except ImportError:

    class _JanusAsyncQueueShutDown(Exception):
        pass

    class _JanusSyncQueueShutDown(Exception):
        pass


try:
    import janus
    import uvicorn
    from fastapi import (
        APIRouter,
        FastAPI,
        File,
        Form,
        HTTPException,
        Request,
        UploadFile,
        WebSocket,
        WebSocketException,
    )
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
    from starlette.status import HTTP_400_BAD_REQUEST, HTTP_403_FORBIDDEN
except:
    # Server dependencies are not required by the main package.
    pass


complete_message = {"role": "server", "type": "status", "content": "complete"}
cancelled_message = {"role": "server", "type": "status", "content": "cancelled"}
_RESPOND_LIFECYCLE_UNSET = object()
_OUTPUT_QUEUE_UNSET = object()
_OUTPUT_QUEUE_RESET = object()
_ANY_WORKER = object()
_DETACHED_QUEUE_CLEANUP_TASKS = set()
_DETACHED_QUEUE_CLEANUP_LOCK = threading.Lock()
_OUTPUT_SOURCE_HOLDER = contextvars.ContextVar("_OUTPUT_SOURCE_HOLDER", default=None)

LOCAL_ORIGIN_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})


def is_websocket_origin_allowed(origin: Optional[str]) -> bool:
    """
    Browsers attach an Origin header to cross-origin WebSocket connections. Reject
    remote origins so a page open in another site cannot drive a loopback server.

    Non-browser clients (for example the Python websockets library) usually omit
    Origin; allow missing values so local tooling keeps working.
    """
    if not origin:
        return True
    if origin == "null":
        return True

    parsed = urlparse(origin)
    if parsed.scheme != "http":
        return False
    if parsed.hostname not in LOCAL_ORIGIN_HOSTS:
        return False
    return True


# Top-level interpreter attributes that must not be changed via POST /settings.
SENSITIVE_SERVER_SETTINGS = frozenset(
    {"auto_run", "safe_mode", "system_message", "messages"}
)
SENSITIVE_LLM_SETTINGS = frozenset({"api_base", "api_key"})
# Attributes that hold an object, so POST /settings only writes their sub-keys.
NESTED_SERVER_SETTINGS = frozenset({"llm", "computer"})


def confirmation_digest(confirmation_content: Dict[str, Any]) -> str:
    """
    Stable digest for a confirmation payload so approval can be bound to reviewed code.
    """
    language = confirmation_content.get("format", "")
    code = confirmation_content.get("content", "")
    payload = f"{language}\0{code}".encode()
    return hashlib.sha256(payload).hexdigest()


class AsyncInterpreter(OpenInterpreter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.respond_thread = None
        self.stop_event = threading.Event()
        self.output_queue = None
        self.unsent_messages = deque()
        self._reset_detached_output_queue_local = threading.local()
        self._respond_iterator = None
        self._respond_iterator_owner = None
        self._respond_iterator_lifecycle = None
        self._approval_event = threading.Event()
        self._approval_granted = False
        self._approval_owner = None
        self._confirmation_owner = None
        self._approval_lifecycle = None
        self._confirmation_lifecycle = None
        self.pending_confirmation = None
        self.pending_confirmation_digest = None
        self.id = os.getenv("INTERPRETER_ID", datetime.now().timestamp())
        self.print = False  # Will print output

        self.require_acknowledge = (
            os.getenv("INTERPRETER_REQUIRE_ACKNOWLEDGE", "False").lower() == "true"
        )
        self.acknowledged_outputs = []

        self.server = Server(self)

        # For the 01. This lets the OAI compatible server accumulate context before responding.
        self.context_mode = False

    def _conversation_reset_locked(self, previous_lifecycle):
        """Revoke old-lifecycle approvals and channels at the lifecycle swap."""
        super()._conversation_reset_locked(previous_lifecycle)
        current_lifecycle = getattr(self, "_conversation_lifecycle", None)
        if self._approval_lifecycle is not current_lifecycle:
            self._approval_granted = False
            self._approval_owner = None
            self._approval_lifecycle = None
            self._approval_event.set()
        if self._confirmation_lifecycle is not current_lifecycle:
            self.pending_confirmation = None
            self.pending_confirmation_digest = None
            self._confirmation_owner = None
            self._confirmation_lifecycle = None
        previous_queue = self.output_queue
        # Parked frames belong to the conversation being replaced and must not
        # lead a reconnecting client into the new turn.
        self.unsent_messages.clear()
        if previous_queue is None:
            return None
        try:
            # Allocate the replacement channel before any new turn can admit
            # output. Closing the old channel cancels a sender parked in
            # await output(), so it reconnects instead of staying bound to the
            # detached turn or forwarding an old complete frame.
            self.output_queue = janus.Queue()
            local_state = getattr(self, "_reset_detached_output_queue_local", None)
            stack = (
                getattr(local_state, "stack", None) if local_state is not None else None
            )
            if stack:
                stack[-1][0] = previous_queue
            # Wake a sender parked on the detached channel before base reset starts
            # blocking runtime teardown. The sender can then settle the old turn and
            # read successor output from the replacement queue while teardown runs;
            # the finalizer below still closes the channel if reset fails early.
            self._wake_detached_output_queue(previous_queue)
            # Close the detached channel in the hook itself. Callers may be
            # interrupted during the return handoff or before they close the
            # returned queue; closing here keeps that interrupt window safe.
            self._close_detached_output_queue(previous_queue)
            if stack:
                stack[-1][1] = True
        except BaseException:
            # Direct callers of this hook do not run reset()'s finalizer, so an
            # interrupt after the swap must still wake and close the old channel.
            # Only close it when the replacement actually became current.
            if self.output_queue is not previous_queue:
                try:
                    self._close_detached_output_queue(previous_queue)
                    if stack:
                        stack[-1][1] = True
                except BaseException:
                    pass
            raise
        return None

    @staticmethod
    def _wake_detached_output_queue(queue):
        if queue is None:
            return
        try:
            # Janus close() does not wake getters parked on async_q.get(),
            # so hand each waiter a sentinel before closing the detached
            # queue; output() then reconnects to the replacement queue. A
            # single put notifies only one condition waiter, leaving other
            # connected clients parked until close().
            waiter_counts = []
            for attribute in (
                "_async_not_empty_waiting",
                "_sync_not_empty_waiting",
            ):
                count = getattr(queue, attribute, 0)
                if isinstance(count, int) and count > 0:
                    waiter_counts.append(count)
            wake_count = max(waiter_counts, default=1)
            for _ in range(wake_count):
                queue.sync_q.put(_OUTPUT_QUEUE_RESET)
        except Exception:
            pass

    @staticmethod
    def _close_detached_output_queue(queue):
        if queue is None:
            return
        AsyncInterpreter._wake_detached_output_queue(queue)
        try:
            # Janus 2's close() is shutdown(immediate=True), which drains the
            # sentinel before a parked getter can read it. A non-immediate
            # shutdown wakes the getter and keeps queued items readable first.
            shutdown = getattr(type(queue), "shutdown", None)
            if callable(shutdown):
                shutdown(queue, immediate=False)
            else:
                queue.close()
        except Exception:
            pass
        try:
            # shutdown()/close() wakes blocked getters, but Janus keeps notifier
            # tasks in queue._pending until the event loop drains them. resets
            # are synchronous and can come from another thread, so finish that
            # cleanup on the queue's own loop instead of dropping the tasks.
            wait_closed = getattr(queue, "wait_closed", None)
            loop = getattr(queue, "_loop", None)
            if (
                callable(wait_closed)
                and loop is not None
                and loop.is_running()
                and not loop.is_closed()
            ):
                async def finish_queue_cleanup():
                    try:
                        await wait_closed()
                    except Exception:
                        pass

                def schedule_cleanup():
                    task = loop.create_task(finish_queue_cleanup())
                    with _DETACHED_QUEUE_CLEANUP_LOCK:
                        _DETACHED_QUEUE_CLEANUP_TASKS.add(task)

                    def discard(task):
                        with _DETACHED_QUEUE_CLEANUP_LOCK:
                            _DETACHED_QUEUE_CLEANUP_TASKS.discard(task)

                    task.add_done_callback(discard)

                loop.call_soon_threadsafe(schedule_cleanup)
        except Exception:
            pass

    def _park_unsent_output(self, payload, source_queue=None):
        """Park output only while its channel is still the live one."""
        lock = getattr(self, "_conversation_lock", None)
        with lock or contextlib.nullcontext():
            if source_queue is not None and self.output_queue is not source_queue:
                return False
            self.unsent_messages.append(payload)
            return True

    def reset(self):
        # Captured for subclasses/tests that replace OpenInterpreter.reset()
        # without running the lifecycle hook. Each invocation also keeps its
        # detached queue on a per-thread stack so overlapping resets never
        # close or clear another call's queue.
        local_state = getattr(self, "_reset_detached_output_queue_local", None)
        if local_state is None:
            local_state = self._reset_detached_output_queue_local = (
                threading.local()
            )
        stack = getattr(local_state, "stack", None)
        if stack is None:
            stack = local_state.stack = []
        detached_frame = [None, False]
        stack.append(detached_frame)
        previous_queue = self.output_queue
        previous_approval_owner = self._approval_owner
        previous_confirmation_owner = self._confirmation_owner
        queue_to_close = None
        try:
            queue_to_close = super().reset()
            if queue_to_close is None:
                with self._conversation_lock:
                    if (
                        previous_approval_owner is not None
                        and self._approval_owner is previous_approval_owner
                    ):
                        self._approval_granted = False
                        self._approval_owner = None
                        self._approval_lifecycle = None
                        self._approval_event.set()
                    if (
                        previous_confirmation_owner is not None
                        and self._confirmation_owner is previous_confirmation_owner
                    ):
                        self._clear_pending_confirmation(
                            owner=previous_confirmation_owner
                        )
                    if (
                        previous_queue is not None
                        and self.output_queue is previous_queue
                    ):
                        self.output_queue = janus.Queue()
                        queue_to_close = previous_queue
            return queue_to_close
        finally:
            # The lifecycle hook detaches the queue before runtime shutdown.
            # Wake and close it even if shutdown raises, so no connected sender
            # stays parked on the old channel, then preserve that exception.
            detached_queue = detached_frame[0]
            hook_closed = detached_frame[1]
            if detached_queue is not None and not hook_closed:
                queue_to_close = detached_queue
            elif (
                not hook_closed
                and queue_to_close is None
                and previous_queue is not None
                and self.output_queue is not previous_queue
            ):
                queue_to_close = previous_queue
            stack.pop()
            if not hook_closed:
                self._close_detached_output_queue(queue_to_close)

    def _clear_pending_confirmation(self, owner=_ANY_WORKER):
        lock = getattr(self, "_conversation_lock", None)
        with lock or contextlib.nullcontext():
            if owner is not _ANY_WORKER and self._confirmation_owner is not owner:
                return False
            self.pending_confirmation = None
            self.pending_confirmation_digest = None
            self._confirmation_owner = None
            self._confirmation_lifecycle = None
            return True

    def _cancel_pending_approval(self, owner=_ANY_WORKER):
        lock = getattr(self, "_conversation_lock", None)
        with lock or contextlib.nullcontext():
            if owner is not _ANY_WORKER and self._approval_owner is not owner:
                return False
            self._approval_granted = False
            self._approval_lifecycle = None
            self._approval_event.set()
            return True

    def _reset_respond_iterator(self, owner=_ANY_WORKER):
        lock = getattr(self, "_conversation_lock", None)
        with lock or contextlib.nullcontext():
            if owner is _ANY_WORKER:
                self._respond_iterator = None
                self._respond_iterator_owner = None
                self._respond_iterator_lifecycle = None
                self._approval_owner = None
                self._approval_lifecycle = None
                self._clear_pending_confirmation()
                return
            if self._respond_iterator_owner is owner:
                self._respond_iterator = None
                self._respond_iterator_owner = None
                self._respond_iterator_lifecycle = None
            if self._approval_owner is owner:
                self._approval_owner = None
                self._approval_lifecycle = None
            self._clear_pending_confirmation(owner=owner)

    def _approve_pending_confirmation(self, digest: Optional[str] = None) -> bool:
        lock = getattr(self, "_conversation_lock", None)
        with lock or contextlib.nullcontext():
            if self.pending_confirmation is None:
                return False

            if digest is not None and digest != self.pending_confirmation_digest:
                return False

            self._approval_granted = True
            self._approval_event.set()
            return True

    async def input(self, chunk):
        """
        Accumulates LMC chunks onto interpreter.messages.
        When it hits an "end" flag, calls interpreter.respond().
        """

        conversation_lock = getattr(self, "_conversation_lock", None)
        if "start" in chunk:
            # If the user is starting something, the interpreter should stop.
            # Command blocks (e.g. go/stop) must not tear down a thread waiting on approval.
            if (
                self.respond_thread is not None
                and self.respond_thread.is_alive()
                and chunk.get("type") != "command"
            ):
                self.stop_event.set()
                self._cancel_pending_approval()
                self.respond_thread.join()
            with conversation_lock or contextlib.nullcontext():
                self.accumulate(chunk)
        elif "content" in chunk:
            with conversation_lock or contextlib.nullcontext():
                self.accumulate(chunk)
        elif "end" in chunk:
            # If the user is done talking, the interpreter should respond.

            run_code = None  # Will later default to auto_run unless the user makes a command here

            # But first, process any commands. Serialize the check-and-pop
            # with provider rollback, which rewrites this transcript under the
            # same conversation lock.
            command = None
            with conversation_lock or contextlib.nullcontext():
                conversation_lifecycle = getattr(
                    self, "_conversation_lifecycle", None
                )
                conversation_output_queue = self.output_queue
                if self.messages and self.messages[-1].get("type") == "command":
                    command = self.messages[-1]["content"]
                    self.messages.pop()
                elif conversation_output_queue is None:
                    # Install the turn's queue before a consumer can create a
                    # different one. The final identity check then rejects only
                    # an actual reset/load rotation, not a normal first output.
                    conversation_output_queue = janus.Queue()
                    self.output_queue = conversation_output_queue

            if command is not None:
                if command == "stop":
                    # Any start flag would have stopped it a moment ago, but to be sure:
                    self.stop_event.set()
                    self._cancel_pending_approval()
                    if self.respond_thread is not None and self.respond_thread.is_alive():
                        self.respond_thread.join()
                    return
                if command == "go" or command.startswith("go:"):
                    digest = None
                    if command.startswith("go:"):
                        digest = command.split(":", 1)[1]

                    if not self._approve_pending_confirmation(digest):
                        if self.output_queue is not None:
                            self.output_queue.sync_q.put(
                                {
                                    "role": "server",
                                    "type": "error",
                                    "content": "No pending code approval matches that request.",
                                }
                            )
                            self.output_queue.sync_q.put(complete_message)
                        return

                    # Approval resumes the existing respond thread; do not start a new one.
                    if self.respond_thread is not None and self.respond_thread.is_alive():
                        return

                    if self.output_queue is not None:
                        self.output_queue.sync_q.put(
                            {
                                "role": "server",
                                "type": "error",
                                "content": "No active response is waiting for code approval.",
                            }
                        )
                        self.output_queue.sync_q.put(complete_message)
                    return

            self.stop_event.clear()
            with conversation_lock or contextlib.nullcontext():
                # The end frame was captured with the conversation it was
                # dispatched against. A reset/load since inspection must not
                # launch the old frame on the replacement or reset its iterator.
                if getattr(self, "_conversation_lifecycle", None) is not (
                    conversation_lifecycle
                ):
                    return
                if self.output_queue is not conversation_output_queue:
                    return
                self._reset_respond_iterator()
                if conversation_output_queue is None:
                    conversation_output_queue = janus.Queue()
                    self.output_queue = conversation_output_queue
            respond_args = (
                run_code,
                conversation_lifecycle,
                conversation_output_queue,
            )
            try:
                respond_signature = inspect.signature(self.respond)
            except (TypeError, ValueError):
                pass
            else:
                try:
                    respond_signature.bind(*respond_args)
                except TypeError:
                    # Subclasses written before the lifecycle and queue
                    # parameters still receive the merge-base run_code turn.
                    respond_args = (run_code,)
            respond_thread = threading.Thread(
                target=self.respond,
                args=respond_args,
            )
            with conversation_lock or contextlib.nullcontext():
                # Re-check at the actual launch point, after Thread creation.
                if getattr(self, "_conversation_lifecycle", None) is not (
                    conversation_lifecycle
                ):
                    return
                if self.output_queue is not conversation_output_queue:
                    return
                # Publish the handle before start(): the worker can run
                # respond() before start() returns, and restored commands need
                # to see the same thread to stop or serialise against. Retain
                # it after an interrupted start too; joins guard against a
                # thread whose OS launch never happened.
                self.respond_thread = respond_thread
                respond_thread.start()

    async def _output_with_channel(self, settled_reset_serial=None):
        while True:
            conversation_lock = getattr(self, "_conversation_lock", None)
            with conversation_lock or contextlib.nullcontext():
                if (
                    settled_reset_serial is not None
                    and getattr(self, "_conversation_reset_serial", 0)
                    != settled_reset_serial
                ):
                    # A reset landed after the sender settled its previous
                    # serial but before selecting the channel to wait on.
                    # Surface it now instead of blocking on the replacement.
                    return _OUTPUT_QUEUE_RESET, self.output_queue
                queue = self.output_queue
                if queue is None:
                    queue = self.output_queue = janus.Queue()
            try:
                output = await queue.async_q.get()
            except (RuntimeError, _JanusAsyncQueueShutDown):
                if queue is not self.output_queue:
                    continue
                raise
            if output is _OUTPUT_QUEUE_RESET:
                # Surface the reset to transports that must settle the old
                # turn for their client. Plain output() callers retry on the
                # replacement channel below.
                return output, queue
            if queue is not self.output_queue:
                # Reset detached this turn's queue. Drop anything already
                # queued on it and surface the reset so the websocket sender
                # can settle the old turn before reading the replacement.
                return _OUTPUT_QUEUE_RESET, queue
            return output, queue

    async def output(self):
        while True:
            output, _queue = await self._output_with_channel()
            if output is _OUTPUT_QUEUE_RESET:
                continue
            # Remember which channel produced this frame so websocket overrides
            # can distinguish a revoked predecessor frame from replacement-turn
            # output after a reset. The holder is task-local so overlapping
            # override reads cannot overwrite each other's metadata.
            source_holder = _OUTPUT_SOURCE_HOLDER.get()
            if source_holder is not None:
                source_holder["queue"] = _queue
            return output

    def _ownerless_respond_and_store(self, conversation_lifecycle=None):
        """Start an ownerless stored response without adopting another turn's token."""
        kwargs = {"stream_owner": None}
        if conversation_lifecycle is not None:
            kwargs["conversation_lifecycle"] = conversation_lifecycle
        try:
            return self._respond_and_store(**kwargs)
        except TypeError as exc:
            message = str(exc)
            if conversation_lifecycle is not None and "conversation_lifecycle" in message:
                try:
                    return self._respond_and_store(stream_owner=None)
                except TypeError as fallback_exc:
                    if "stream_owner" not in str(fallback_exc):
                        raise
            elif "stream_owner" not in message:
                raise
        # Both keyword shapes are unsupported: fall back to the original
        # no-argument hook, still without adopting an existing response token.
        return self._respond_and_store()

    def respond(
        self,
        run_code=None,
        conversation_lifecycle=_RESPOND_LIFECYCLE_UNSET,
        output_queue=_OUTPUT_QUEUE_UNSET,
    ):
        conversation_lock = getattr(self, "_conversation_lock", None)
        if (
            conversation_lifecycle is _RESPOND_LIFECYCLE_UNSET
            or output_queue is _OUTPUT_QUEUE_UNSET
        ):
            with conversation_lock or contextlib.nullcontext():
                if conversation_lifecycle is _RESPOND_LIFECYCLE_UNSET:
                    stream_lifecycle = getattr(
                        self, "_conversation_lifecycle", None
                    )
                else:
                    stream_lifecycle = conversation_lifecycle
                    if (
                        output_queue is _OUTPUT_QUEUE_UNSET
                        and getattr(self, "_conversation_lifecycle", None)
                        is not stream_lifecycle
                    ):
                        # A stale worker must not create or attach to the
                        # replacement conversation's default output queue.
                        return
                if output_queue is _OUTPUT_QUEUE_UNSET:
                    if self.output_queue is None:
                        self.output_queue = janus.Queue()
                    output_queue = self.output_queue
        else:
            stream_lifecycle = conversation_lifecycle
        worker = object()
        worker_iterator = None

        def stream_is_current():
            return (
                getattr(self, "_conversation_lifecycle", None) is stream_lifecycle
            )

        def settle_cancelled_turn():
            if output_queue is not None:
                for payload in (cancelled_message, complete_message):
                    try:
                        output_queue.sync_q.put(payload)
                    except (
                        RuntimeError,
                        _JanusAsyncQueueShutDown,
                        _JanusSyncQueueShutDown,
                    ):
                        # Reset closes the detached channel; a parked sender
                        # was already cancelled, so no terminal frame is needed.
                        pass

        for attempt in range(5):  # 5 attempts
            try:
                if run_code is None:
                    run_code = self.auto_run

                sent_chunks = False

                with conversation_lock or contextlib.nullcontext():
                    if not stream_is_current():
                        self._cancel_pending_approval(worker)
                        self._reset_respond_iterator(worker)
                        settle_cancelled_turn()
                        return

                    if (
                        self._respond_iterator_lifecycle is not None
                        and self._respond_iterator_lifecycle is not stream_lifecycle
                    ):
                        revoked_owner = self._respond_iterator_owner
                        self._respond_iterator = None
                        self._respond_iterator_owner = None
                        self._respond_iterator_lifecycle = None
                        if revoked_owner is not None:
                            self._cancel_pending_approval(revoked_owner)
                            self._reset_respond_iterator(revoked_owner)

                    if self._respond_iterator is None:
                        respond_source = self._ownerless_respond_and_store(
                            stream_lifecycle
                        )
                        worker_iterator = iter(respond_source)
                        self._respond_iterator = worker_iterator
                        self._respond_iterator_owner = worker
                        self._respond_iterator_lifecycle = stream_lifecycle
                    elif self._respond_iterator_owner is None:
                        self._respond_iterator_owner = worker
                        self._respond_iterator_lifecycle = stream_lifecycle
                        worker_iterator = self._respond_iterator
                    elif self._respond_iterator_owner is worker:
                        worker_iterator = self._respond_iterator
                    else:
                        return

                while True:
                    if self.stop_event.is_set():
                        self._cancel_pending_approval(worker)
                        self._reset_respond_iterator(worker)
                        return

                    try:
                        chunk_og = next(worker_iterator)
                    except StopIteration:
                        self._reset_respond_iterator(worker)
                        break

                    if not stream_is_current():
                        self._cancel_pending_approval(worker)
                        self._reset_respond_iterator(worker)
                        settle_cancelled_turn()
                        return

                    chunk = (
                        chunk_og.copy()
                    )  # This fixes weird double token chunks. Probably a deeper problem?

                    if chunk["type"] == "confirmation":
                        if run_code:
                            run_code = False
                        elif not self.auto_run:
                            with conversation_lock or contextlib.nullcontext():
                                if not stream_is_current():
                                    self._cancel_pending_approval(worker)
                                    self._reset_respond_iterator(worker)
                                    settle_cancelled_turn()
                                    return
                                self.pending_confirmation = chunk["content"]
                                self.pending_confirmation_digest = confirmation_digest(
                                    chunk["content"]
                                )
                                self._confirmation_owner = worker
                                self._confirmation_lifecycle = stream_lifecycle
                                self._approval_owner = worker
                                self._approval_lifecycle = stream_lifecycle
                                chunk["confirmation_id"] = (
                                    self.pending_confirmation_digest
                                )

                                if self.print:
                                    print("\n")
                                if self.debug:
                                    print("Interpreter produced this chunk:", chunk)

                                output_queue.sync_q.put(chunk)
                                sent_chunks = True

                                self._approval_granted = False
                                # Each confirmation owns its wakeup event. A
                                # successor worker installs a fresh event rather
                                # than clearing a revoked worker's already-set
                                # event before that worker resumes.
                                approval_event = threading.Event()
                                self._approval_event = approval_event
                                output_queue.sync_q.put(complete_message)
                            approval_event.wait()

                            with conversation_lock or contextlib.nullcontext():
                                approved = (
                                    stream_is_current()
                                    and self._approval_owner is worker
                                    and self._approval_granted
                                )
                                if not approved:
                                    # The turn was already marked complete above,
                                    # before parking on the approval. Sending a
                                    # second one here would land as the first
                                    # frame of whatever the client sends next.
                                    self._cancel_pending_approval(worker)
                                    self._reset_respond_iterator(worker)
                                    return

                                self._clear_pending_confirmation(worker)
                            continue

                    if self.stop_event.is_set():
                        self._cancel_pending_approval(worker)
                        self._reset_respond_iterator(worker)
                        return

                    if self.print:
                        if "start" in chunk:
                            print("\n")
                        if chunk["type"] in ["code", "console"] and "format" in chunk:
                            if "start" in chunk:
                                print(
                                    "\n------------\n\n```" + chunk["format"],
                                    flush=True,
                                )
                            if "end" in chunk:
                                print("\n```\n\n------------\n\n", flush=True)
                        if chunk.get("format") != "active_line":
                            if "format" in chunk and "base64" in chunk["format"]:
                                print("\n[An image was produced]")
                            else:
                                content = chunk.get("content", "")
                                content = (
                                    str(content)
                                    .encode("ascii", "ignore")
                                    .decode("ascii")
                                )
                                print(content, end="", flush=True)

                    if self.debug:
                        print("Interpreter produced this chunk:", chunk)

                    output_queue.sync_q.put(chunk)
                    sent_chunks = True

                if not stream_is_current():
                    self._cancel_pending_approval(worker)
                    self._reset_respond_iterator(worker)
                    settle_cancelled_turn()
                    return

                if not sent_chunks:
                    print("ERROR. NO CHUNKS SENT. TRYING AGAIN.")
                    print("Messages:", self.messages)
                    messages = [
                        "Hello? Answer please.",
                        "Just say something, anything.",
                        "Are you there?",
                        "Can you respond?",
                        "Please reply.",
                    ]
                    with conversation_lock or contextlib.nullcontext():
                        if not stream_is_current():
                            self._cancel_pending_approval(worker)
                            self._reset_respond_iterator(worker)
                            settle_cancelled_turn()
                            return
                        self.messages.append(
                            {
                                "role": "user",
                                "type": "message",
                                "content": messages[attempt % len(messages)],
                            }
                        )
                    time.sleep(1)
                else:
                    output_queue.sync_q.put(complete_message)
                    if self.debug:
                        print("\nServer response complete.\n")
                    return

            except Exception as e:
                if not stream_is_current():
                    self._cancel_pending_approval(worker)
                    self._reset_respond_iterator(worker)
                    settle_cancelled_turn()
                    return
                error = traceback.format_exc() + "\n" + str(e)
                error_message = {
                    "role": "server",
                    "type": "error",
                    "content": traceback.format_exc() + "\n" + str(e),
                }
                try:
                    output_queue.sync_q.put(error_message)
                    output_queue.sync_q.put(complete_message)
                    print("\n\n--- SENT ERROR: ---\n\n")
                    print(error)
                    print("\n\n--- (ERROR ABOVE WAS SENT) ---\n\n")
                finally:
                    # A failed worker must release its iterator even if the
                    # terminal frame could not be published. Owner-scoped
                    # cleanup leaves any successor worker untouched.
                    with conversation_lock or contextlib.nullcontext():
                        self._cancel_pending_approval(worker)
                        self._reset_respond_iterator(worker)
                return

            except BaseException:
                # Ctrl-C can escape next(), the approval wait, or another
                # blocking call without entering the Exception handler above.
                # Release only this worker's iterator/approval so any successor
                # keeps its own state.
                with conversation_lock or contextlib.nullcontext():
                    self._cancel_pending_approval(worker)
                    self._reset_respond_iterator(worker)
                raise

        if not stream_is_current():
            self._cancel_pending_approval(worker)
            self._reset_respond_iterator(worker)
            settle_cancelled_turn()
            return
        error_message = {
            "role": "server",
            "type": "error",
            "content": "No chunks sent or unknown error.",
        }
        output_queue.sync_q.put(error_message)
        output_queue.sync_q.put(complete_message)
        raise Exception("No chunks sent or unknown error.")

    def accumulate(self, chunk):
        """
        Accumulates LMC chunks onto interpreter.messages.
        """
        if type(chunk) == str:
            chunk = json.loads(chunk)

        if type(chunk) == dict:
            if chunk.get("format") == "active_line":
                # We don't do anything with these.
                pass

            elif "content" in chunk and not (
                len(self.messages) > 0
                and (
                    (
                        "type" in self.messages[-1]
                        and chunk.get("type") != self.messages[-1].get("type")
                    )
                    or (
                        "format" in self.messages[-1]
                        and chunk.get("format") != self.messages[-1].get("format")
                    )
                )
            ):
                if len(self.messages) == 0:
                    raise Exception(
                        "You must send a 'start: True' chunk first to create this message."
                    )
                # Append to an existing message
                if (
                    "type" not in self.messages[-1]
                ):  # It was created with a type-less start message
                    self.messages[-1]["type"] = chunk["type"]
                if (
                    chunk.get("format") and "format" not in self.messages[-1]
                ):  # It was created with a type-less start message
                    self.messages[-1]["format"] = chunk["format"]
                if "content" not in self.messages[-1]:
                    self.messages[-1]["content"] = chunk["content"]
                else:
                    self.messages[-1]["content"] += chunk["content"]

            # elif "content" in chunk and (len(self.messages) > 0 and self.messages[-1] == {'role': 'user', 'start': True}):
            #     # Last message was {'role': 'user', 'start': True}. Just populate that with this chunk
            #     self.messages[-1] = chunk.copy()

            elif "start" in chunk or (
                len(self.messages) > 0
                and (
                    chunk.get("type") != self.messages[-1].get("type")
                    or chunk.get("format") != self.messages[-1].get("format")
                )
            ):
                # Create a new message
                chunk_copy = (
                    chunk.copy()
                )  # So we don't modify the original chunk, which feels wrong.
                if "start" in chunk_copy:
                    chunk_copy.pop("start")
                if "content" not in chunk_copy:
                    chunk_copy["content"] = ""
                self.messages.append(chunk_copy)

        elif type(chunk) == bytes:
            if self.messages[-1]["content"] == "":  # We initialize as an empty string ^
                self.messages[-1]["content"] = b""  # But it actually should be bytes
            self.messages[-1]["content"] += chunk


def authenticate_function(key):
    """
    This function checks if the provided key is valid for authentication.

    Returns True if the key is valid, False otherwise.
    """
    # Fetch the API key from the environment variables. If it's not set, return True.
    api_key = os.getenv("INTERPRETER_API_KEY", None)

    # If the API key is not set in the environment variables, return True.
    # Otherwise, check if the provided key matches the fetched API key.
    # Return True if they match, False otherwise.
    if api_key is None:
        return True
    else:
        return key == api_key


def create_router(async_interpreter):
    router = APIRouter()

    @router.get("/heartbeat")
    async def heartbeat():
        return {"status": "alive"}

    @router.get("/")
    async def home():
        return PlainTextResponse(
            """
            <!DOCTYPE html>
            <html>
            <head>
                <title>Chat</title>
            </head>
            <body>
                <form action="" onsubmit="sendMessage(event)">
                    <textarea id="messageInput" rows="10" cols="50" autocomplete="off"></textarea>
                    <button>Send</button>
                </form>
                <button id="approveCodeButton">Approve Code</button>
                <button id="authButton">Send Auth</button>
                <div id="messages"></div>
                <script>
                    var ws = new WebSocket("ws://"""
            + async_interpreter.server.host
            + ":"
            + str(async_interpreter.server.port)
            + """/");
                    var lastMessageElement = null;
                    var lastConfirmationId = null;

                    ws.onmessage = function(event) {

                        var eventData = JSON.parse(event.data);

                        if (eventData.type === "confirmation" && eventData.confirmation_id) {
                            lastConfirmationId = eventData.confirmation_id;
                        }

                        """
            + (
                """
                        
                        // Acknowledge receipt
                        var acknowledge_message = {
                            "ack": eventData.id
                        };
                        ws.send(JSON.stringify(acknowledge_message));

                        """
                if async_interpreter.require_acknowledge
                else ""
            )
            + """

                        if (lastMessageElement == null) {
                            lastMessageElement = document.createElement('p');
                            document.getElementById('messages').appendChild(lastMessageElement);
                            lastMessageElement.innerHTML = "<br>"
                        }

                        if ((eventData.role == "assistant" && eventData.type == "message" && eventData.content) ||
                            (eventData.role == "computer" && eventData.type == "console" && eventData.format == "output" && eventData.content) ||
                            (eventData.role == "assistant" && eventData.type == "code" && eventData.content)) {
                            lastMessageElement.innerHTML += eventData.content;
                        } else {
                            lastMessageElement.innerHTML += "<br><br>" + JSON.stringify(eventData) + "<br><br>";
                        }
                    };
                    function sendMessage(event) {
                        event.preventDefault();
                        var input = document.getElementById("messageInput");
                        var message = input.value;
                        if (message.startsWith('{') && message.endsWith('}')) {
                            message = JSON.stringify(JSON.parse(message));
                            ws.send(message);
                        } else {
                            var startMessageBlock = {
                                "role": "user",
                                //"type": "message",
                                "start": true
                            };
                            ws.send(JSON.stringify(startMessageBlock));

                            var messageBlock = {
                                "role": "user",
                                "type": "message",
                                "content": message
                            };
                            ws.send(JSON.stringify(messageBlock));

                            var endMessageBlock = {
                                "role": "user",
                                //"type": "message",
                                "end": true
                            };
                            ws.send(JSON.stringify(endMessageBlock));
                        }
                        var userMessageElement = document.createElement('p');
                        userMessageElement.innerHTML = '<b>' + input.value + '</b><br>';
                        document.getElementById('messages').appendChild(userMessageElement);
                        lastMessageElement = document.createElement('p');
                        document.getElementById('messages').appendChild(lastMessageElement);
                        input.value = '';
                    }
                function approveCode() {
                    var startCommandBlock = {
                        "role": "user",
                        "type": "command",
                        "start": true
                    };
                    ws.send(JSON.stringify(startCommandBlock));

                    var commandBlock = {
                        "role": "user",
                        "type": "command",
                        "content": lastConfirmationId ? ("go:" + lastConfirmationId) : "go"
                    };
                    ws.send(JSON.stringify(commandBlock));

                    var endCommandBlock = {
                        "role": "user",
                        "type": "command",
                        "end": true
                    };
                    ws.send(JSON.stringify(endCommandBlock));
                }
                function authenticate() {
                    var authBlock = {
                        "auth": "dummy-api-key"
                    };
                    ws.send(JSON.stringify(authBlock));
                }

                document.getElementById("approveCodeButton").addEventListener("click", approveCode);
                document.getElementById("authButton").addEventListener("click", authenticate);
                </script>
            </body>
            </html>
            """,
            media_type="text/html",
        )

    @router.websocket("/")
    async def websocket_endpoint(websocket: WebSocket):
        origin = websocket.headers.get("origin")
        if not is_websocket_origin_allowed(origin):
            raise WebSocketException(code=1008, reason="Origin not allowed")

        await websocket.accept()

        try:  # solving it ;)/ # killian super wrote this

            async def receive_input():
                authenticated = False
                while True:
                    try:
                        if websocket.client_state != WebSocketState.CONNECTED:
                            return
                        data = await websocket.receive()

                        if (
                            not authenticated
                            and os.getenv("INTERPRETER_REQUIRE_AUTH") != "False"
                        ):
                            if "text" in data:
                                data = json.loads(data["text"])
                                if "auth" in data:
                                    if async_interpreter.server.authenticate(
                                        data["auth"]
                                    ):
                                        authenticated = True
                                        await websocket.send_text(
                                            json.dumps({"auth": True})
                                        )
                            if not authenticated:
                                await websocket.send_text(json.dumps({"auth": False}))
                            continue

                        if data.get("type") == "websocket.receive":
                            if "text" in data:
                                data = json.loads(data["text"])
                                if (
                                    async_interpreter.require_acknowledge
                                    and "ack" in data
                                ):
                                    async_interpreter.acknowledged_outputs.append(
                                        data["ack"]
                                    )
                                    continue
                            elif "bytes" in data:
                                data = data["bytes"]
                            await async_interpreter.input(data)
                        elif data.get("type") == "websocket.disconnect":
                            print("Client wants to disconnect, that's fine..")
                            return
                        else:
                            print("Invalid data:", data)
                            continue

                    except Exception as e:
                        error = traceback.format_exc() + "\n" + str(e)
                        error_message = {
                            "role": "server",
                            "type": "error",
                            "content": traceback.format_exc() + "\n" + str(e),
                        }
                        if websocket.client_state == WebSocketState.CONNECTED:
                            await websocket.send_text(json.dumps(error_message))
                            await websocket.send_text(json.dumps(complete_message))
                            print("\n\n--- SENT ERROR: ---\n\n")
                        else:
                            print(
                                "\n\n--- ERROR (not sent due to disconnected state): ---\n\n"
                            )
                        print(error)
                        print("\n\n--- (ERROR ABOVE) ---\n\n")

            async def send_output():
                def park_output(payload, source_queue=None, reset_serial=None):
                    helper = getattr(async_interpreter, "_park_unsent_output", None)
                    lock = getattr(
                        async_interpreter, "_conversation_lock", None
                    ) or contextlib.nullcontext()
                    if callable(helper):
                        if reset_serial is None:
                            return helper(payload, source_queue)
                        with lock:
                            if (
                                getattr(
                                    async_interpreter,
                                    "_conversation_reset_serial",
                                    0,
                                )
                                != reset_serial
                            ):
                                return False
                            return helper(payload, source_queue)
                    with lock:
                        if (
                            source_queue is not None
                            and async_interpreter.output_queue is not source_queue
                        ):
                            return False
                        if reset_serial is not None and getattr(
                            async_interpreter,
                            "_conversation_reset_serial",
                            0,
                        ) != reset_serial:
                            return False
                        async_interpreter.unsent_messages.append(payload)
                        return True

                settled_reset_serial = getattr(
                    async_interpreter, "_conversation_reset_serial", 0
                )

                async def deliver_terminal_reset_frames():
                    """Deliver cancelled and complete frames for a pending reset.

                    A frame that reached the socket but missed its acknowledgement
                    still settled the client. A frame whose send failed keeps the
                    reset obligation owned by this sender until retried or the
                    socket disconnects, so successor output cannot overtake it.
                    """
                    cancelled_delivered = False
                    while True:
                        if websocket.client_state != WebSocketState.CONNECTED:
                            return False
                        if not cancelled_delivered:
                            delivered = []
                            await send_message(
                                dict(cancelled_message), delivered=delivered
                            )
                            if delivered:
                                cancelled_delivered = True
                            else:
                                continue
                        if websocket.client_state != WebSocketState.CONNECTED:
                            return False
                        delivered = []
                        await send_message(dict(complete_message), delivered=delivered)
                        if delivered:
                            return True

                def retire_output_task(task):
                    """Cancel an obsolete override read without blocking reset."""
                    task.cancel()

                    def consume(done):
                        if done.cancelled():
                            return
                        try:
                            done.exception()
                        except BaseException:
                            pass

                    task.add_done_callback(consume)

                async def await_override_output():
                    """Await an output() override while remaining reset-aware.

                    A custom override may be blocked on the old queue, so poll
                    the reset serial and cancel the revoked read instead of
                    holding reset frames behind it until the replacement turn
                    provides output. A frame whose recorded source queue is the
                    replacement channel is successor output and must survive;
                    frames from a detached queue belong to the revoked
                    lifecycle and are dropped.
                    """
                    no_recorded_queue = object()
                    conversation_lock = getattr(
                        async_interpreter, "_conversation_lock", None
                    )
                    with conversation_lock or contextlib.nullcontext():
                        start_serial = getattr(
                            async_interpreter, "_conversation_reset_serial", 0
                        )
                        start_queue = getattr(
                            async_interpreter, "output_queue", None
                        )
                        pending_reset = start_serial != settled_reset_serial
                    if pending_reset:
                        # Reset landed after the previous settle point but
                        # before this read captured its baseline. Surface it so
                        # terminal reset frames are not skipped.
                        return _OUTPUT_QUEUE_RESET, None
                    source_holder = {"queue": no_recorded_queue}
                    source_token = _OUTPUT_SOURCE_HOLDER.set(source_holder)
                    try:
                        task = asyncio.ensure_future(async_interpreter.output())
                        try:
                            while not task.done():
                                current_serial = getattr(
                                    async_interpreter,
                                    "_conversation_reset_serial",
                                    0,
                                )
                                if current_serial != start_serial:
                                    recorded_queue = source_holder["queue"]
                                    with (
                                        conversation_lock
                                        or contextlib.nullcontext()
                                    ):
                                        current_queue = getattr(
                                            async_interpreter,
                                            "output_queue",
                                            None,
                                        )
                                    if (
                                        recorded_queue is not no_recorded_queue
                                        and current_queue is not None
                                        and recorded_queue is current_queue
                                    ):
                                        # The override already consumed a frame
                                        # from the replacement channel. Let its
                                        # post-processing finish so the fresh
                                        # frame is delivered after reset settles.
                                        await asyncio.wait({task}, timeout=0.05)
                                        continue
                                    retire_output_task(task)
                                    return _OUTPUT_QUEUE_RESET, None
                                await asyncio.wait({task}, timeout=0.05)
                            output = task.result()
                        except asyncio.CancelledError:
                            if not task.done():
                                retire_output_task(task)
                            else:
                                try:
                                    completed_output = task.result()
                                except BaseException:
                                    completed_output = None
                                else:
                                    if completed_output is not _OUTPUT_QUEUE_RESET:
                                        recorded_queue = source_holder["queue"]
                                        with (
                                            conversation_lock
                                            or contextlib.nullcontext()
                                        ):
                                            current_serial = getattr(
                                                async_interpreter,
                                                "_conversation_reset_serial",
                                                0,
                                            )
                                            current_queue = getattr(
                                                async_interpreter,
                                                "output_queue",
                                                None,
                                            )
                                        if recorded_queue is no_recorded_queue:
                                            still_current = (
                                                current_serial == start_serial
                                                and (
                                                    start_queue is None
                                                    or current_queue is start_queue
                                                )
                                            )
                                        else:
                                            still_current = (
                                                current_queue is not None
                                                and recorded_queue is current_queue
                                            )
                                        if still_current:
                                            park_output(
                                                completed_output, current_queue
                                            )
                            raise
                        recorded_queue = source_holder["queue"]
                        with conversation_lock or contextlib.nullcontext():
                            current_serial = getattr(
                                async_interpreter,
                                "_conversation_reset_serial",
                                0,
                            )
                            current_queue = getattr(
                                async_interpreter, "output_queue", None
                            )
                        if recorded_queue is no_recorded_queue:
                            if current_serial != start_serial or (
                                start_queue is not None
                                and current_queue is not start_queue
                            ):
                                return _OUTPUT_QUEUE_RESET, None
                            return output, current_queue
                        if (
                            current_queue is not None
                            and recorded_queue is current_queue
                        ):
                            # Replacement queue output is fresh even when a
                            # reset changed the serial during the read.
                            return output, recorded_queue
                        return _OUTPUT_QUEUE_RESET, None
                    finally:
                        _OUTPUT_SOURCE_HOLDER.reset(source_token)

                async def settle_reset():
                    """Settle a reset that happened while delivery was in flight.

                    The detached queue's sentinel wakes an idle reader, but a
                    sender awaiting delivery returns to the replacement queue
                    instead. Compare the reset token it was sending under with
                    the current one so reset is still observable, and advance
                    the settled serial only after the terminal frames are sent.
                    """
                    nonlocal settled_reset_serial
                    saw_reset = False
                    while True:
                        current_serial = getattr(
                            async_interpreter, "_conversation_reset_serial", 0
                        )
                        if current_serial == settled_reset_serial:
                            return saw_reset
                        saw_reset = True
                        if not await deliver_terminal_reset_frames():
                            settled_reset_serial = getattr(
                                async_interpreter, "_conversation_reset_serial", 0
                            )
                            return True
                        settled_reset_serial = current_serial

                while True:
                    if websocket.client_state != WebSocketState.CONNECTED:
                        return
                    try:
                        if await settle_reset():
                            continue
                        # First, try to send any unsent messages
                        conversation_lock = getattr(
                            async_interpreter, "_conversation_lock", None
                        )
                        reset_settled = False
                        while True:
                            # send_message returns False without awaiting when the
                            # socket is gone, so a disconnected client with a
                            # stuck message would otherwise spin this loop forever
                            # and starve the event loop (blocking new connections).
                            if websocket.client_state != WebSocketState.CONNECTED:
                                return
                            with conversation_lock or contextlib.nullcontext():
                                if not async_interpreter.unsent_messages:
                                    output = None
                                    sent_lifecycle = None
                                else:
                                    output = async_interpreter.unsent_messages[0]
                                    sent_lifecycle = getattr(
                                        async_interpreter,
                                        "_conversation_lifecycle",
                                        None,
                                    )
                            if output is None:
                                break
                            if async_interpreter.debug:
                                print("This was unsent, sending it again:", output)

                            success = await send_message(
                                output, source_lifecycle=sent_lifecycle
                            )
                            if await settle_reset():
                                reset_settled = True
                                break
                            if success:
                                # A reset can clear the parked queue (or enqueue a
                                # replacement turn) while the acknowledgement is in
                                # flight. Only pop the exact frame/lifecycle we sent.
                                with conversation_lock or contextlib.nullcontext():
                                    if (
                                        getattr(
                                            async_interpreter,
                                            "_conversation_lifecycle",
                                            None,
                                        )
                                        is sent_lifecycle
                                        and async_interpreter.unsent_messages
                                        and (
                                            async_interpreter.unsent_messages[0]
                                            is output
                                        )
                                    ):
                                        async_interpreter.unsent_messages.popleft()

                        if reset_settled:
                            continue
                        # If we've sent all unsent messages, get a new output
                        with conversation_lock or contextlib.nullcontext():
                            has_unsent = bool(async_interpreter.unsent_messages)
                        if not has_unsent:
                            with conversation_lock or contextlib.nullcontext():
                                retrieval_reset_serial = getattr(
                                    async_interpreter,
                                    "_conversation_reset_serial",
                                    0,
                                )
                            if (
                                "output" not in vars(async_interpreter)
                                and getattr(type(async_interpreter), "output", None)
                                is AsyncInterpreter.output
                                and callable(
                                    getattr(
                                        async_interpreter,
                                        "_output_with_channel",
                                        None,
                                    )
                                )
                            ):
                                output, source_queue = (
                                    await async_interpreter._output_with_channel(
                                        settled_reset_serial=settled_reset_serial
                                    )
                                )
                            else:
                                output, source_queue = await await_override_output()
                            if output is _OUTPUT_QUEUE_RESET:
                                # The old turn's queue detached during reset.
                                # Settle it for this client before consuming
                                # anything from the successor channel, and do
                                # not park a terminal frame for a later turn.
                                if not await settle_reset() and (
                                    websocket.client_state
                                    == WebSocketState.CONNECTED
                                ):
                                    await deliver_terminal_reset_frames()
                                continue
                            def park_retrieved_output():
                                """Keep an unconfirmed retrieved frame for retry."""
                                if source_queue is None:
                                    # A queue-free override can return a frame
                                    # without the channel identity that reset
                                    # uses to discard stale output. Compare the
                                    # lifecycle serial so only a frame still
                                    # owned by this retrieval is parked.
                                    return park_output(
                                        output,
                                        reset_serial=retrieval_reset_serial,
                                    )
                                return park_output(output, source_queue)

                            try:
                                if await settle_reset():
                                    with (
                                        conversation_lock
                                        or contextlib.nullcontext()
                                    ):
                                        current_reset_serial = getattr(
                                            async_interpreter,
                                            "_conversation_reset_serial",
                                            0,
                                        )
                                        current_queue = getattr(
                                            async_interpreter,
                                            "output_queue",
                                            None,
                                        )
                                    if source_queue is not None:
                                        if current_queue is not source_queue:
                                            continue
                                    elif (
                                        current_reset_serial
                                        != retrieval_reset_serial
                                    ):
                                        # A queue-free override can return a
                                        # frame without the channel identity
                                        # that reset uses to discard stale
                                        # output. Compare the lifecycle serial
                                        # instead so that frame cannot arrive
                                        # after the terminal frames.
                                        continue
                                success = await send_message(
                                    output,
                                    source_queue,
                                    source_reset_serial=(
                                        retrieval_reset_serial
                                        if source_queue is None
                                        else None
                                    ),
                                )
                            except asyncio.CancelledError:
                                # Cancelled during reset settlement or delivery
                                # (e.g. the client went away while awaiting
                                # terminal-frame acknowledgement): park only an
                                # unconfirmed frame still owned by this
                                # retrieval; reset has dropped old lifecycles.
                                park_retrieved_output()
                                raise
                            try:
                                reset_during_delivery = await settle_reset()
                            except asyncio.CancelledError:
                                if not success:
                                    park_retrieved_output()
                                raise
                            if reset_during_delivery:
                                continue
                            if not success:
                                park_retrieved_output()
                                if async_interpreter.debug:
                                    print(
                                        f"Added message to unsent_messages queue after failed attempts: {output}"
                                    )

                    except Exception as e:
                        error = traceback.format_exc() + "\n" + str(e)
                        error_message = {
                            "role": "server",
                            "type": "error",
                            "content": error,
                        }
                        park_output(error_message)
                        park_output(complete_message)
                        print("\n\n--- ERROR (will be sent when possible): ---\n\n")
                        print(error)
                        print(
                            "\n\n--- (ERROR ABOVE WILL BE SENT WHEN POSSIBLE) ---\n\n"
                        )

            lifecycle_unset = object()

            async def send_message(
                output,
                source_queue=None,
                source_lifecycle=lifecycle_unset,
                delivered=None,
                source_reset_serial=None,
            ):
                retry_lock = getattr(async_interpreter, "_conversation_lock", None)
                if isinstance(output, dict) and "id" in output:
                    id = output["id"]
                else:
                    id = shortuuid.uuid()
                    if (
                        isinstance(output, dict)
                        and async_interpreter.require_acknowledge
                    ):
                        output["id"] = id

                for attempt in range(20):
                    # time.sleep(0.5)

                    if websocket.client_state != WebSocketState.CONNECTED:
                        return False
                    if (
                        source_queue is not None
                        or source_lifecycle is not lifecycle_unset
                        or source_reset_serial is not None
                    ):
                        with retry_lock or contextlib.nullcontext():
                            if (
                                source_queue is not None
                                and async_interpreter.output_queue is not source_queue
                            ):
                                return False
                            if (
                                source_lifecycle is not lifecycle_unset
                                and getattr(
                                    async_interpreter,
                                    "_conversation_lifecycle",
                                    None,
                                )
                                is not source_lifecycle
                            ):
                                return False
                            if (
                                source_reset_serial is not None
                                and getattr(
                                    async_interpreter,
                                    "_conversation_reset_serial",
                                    0,
                                )
                                != source_reset_serial
                            ):
                                return False

                    try:
                        # print("sending:", output)

                        if isinstance(output, bytes):
                            await websocket.send_bytes(output)
                            if delivered is not None:
                                delivered.append(True)
                            return True  # Haven't set up ack for this
                        else:
                            if async_interpreter.require_acknowledge:
                                output["id"] = id
                            if async_interpreter.debug:
                                print("Sending this over the websocket:", output)
                            await websocket.send_text(json.dumps(output))
                            if delivered is not None:
                                delivered.append(True)

                        if async_interpreter.require_acknowledge:
                            acknowledged = False
                            for _ in range(100):
                                if id in async_interpreter.acknowledged_outputs:
                                    async_interpreter.acknowledged_outputs.remove(id)
                                    acknowledged = True
                                    if async_interpreter.debug:
                                        print("This output was acknowledged:", output)
                                    break
                                await asyncio.sleep(0.0001)

                            if acknowledged:
                                return True
                            else:
                                if async_interpreter.debug:
                                    print("Acknowledgement not received for:", output)
                                return False
                        else:
                            return True

                    except Exception as e:
                        print(
                            f"Failed to send output on attempt number: {attempt + 1}. Output was: {output}"
                        )
                        print(f"Error: {str(e)}")
                        traceback.print_exc()
                        await asyncio.sleep(0.01)

                # If we've reached this point, we've failed to send after 100 attempts
                if output not in async_interpreter.unsent_messages:
                    print("Failed to send message:", output)
                else:
                    print(
                        "Failed to send message, also it was already in unsent queue???:",
                        output,
                    )

                return False

            # gather() would wait for both, but send_output() parks on
            # `await output()` and only rechecks the socket at the top of its
            # loop. When the client disconnects, receive_input() returns while
            # send_output() stays parked; the next queue item then wakes this
            # dead consumer (janus notifies the oldest waiter first), which
            # steals the item before noticing the socket is gone. Every
            # disconnect leaves one more parked consumer, each swallowing one
            # message of the next turn. So run them as tasks and cancel the
            # other the moment one finishes — a cancelled `await output()` does
            # not dequeue, so the item is left for the live connection.
            receive_task = asyncio.ensure_future(receive_input())
            send_task = asyncio.ensure_future(send_output())
            try:
                done, pending = await asyncio.wait(
                    {receive_task, send_task}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                # asyncio.wait does not cancel its children when this endpoint
                # is itself cancelled (uvicorn shutdown), unlike gather, so
                # clean up on every exit path or a parked send_task survives.
                for task in (receive_task, send_task):
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass
            for task in done:
                task.result()  # re-raise anything the finished task failed with

        except Exception as e:
            error = traceback.format_exc() + "\n" + str(e)
            error_message = {
                "role": "server",
                "type": "error",
                "content": error,
            }
            park = getattr(async_interpreter, "_park_unsent_output", None)
            if callable(park):
                park(error_message)
                park(complete_message)
            else:
                async_interpreter.unsent_messages.append(error_message)
                async_interpreter.unsent_messages.append(complete_message)
            print("\n\n--- ERROR (will be sent when possible): ---\n\n")
            print(error)
            print("\n\n--- (ERROR ABOVE WILL BE SENT WHEN POSSIBLE) ---\n\n")

    # TODO
    @router.post("/")
    async def post_input(payload: Dict[str, Any]):
        try:
            await async_interpreter.input(payload)
            return {"status": "success"}
        except Exception as e:
            # Caller-facing validation errors are part of this local server's
            # contract. CodeQL's py/stack-trace-exposure finding is accepted
            # risk and dismissed in Security; it is not suppressed inline.
            return JSONResponse({"error": str(e)}, status_code=500)

    @router.post("/settings")
    async def set_settings(payload: Dict[str, Any]):
        # Validate the whole payload before applying any of it, so a key that is
        # refused cannot leave the keys in front of it already written.
        for key, value in payload.items():
            if key in SENSITIVE_SERVER_SETTINGS:
                return JSONResponse(
                    status_code=HTTP_403_FORBIDDEN,
                    content={
                        "error": f"The setting {key} is not modifiable through the server due to security constraints."
                    },
                )
            if key in NESTED_SERVER_SETTINGS:
                if not isinstance(value, dict):
                    # Assigning a scalar here would replace the object itself, so
                    # every later turn would fail on the missing attributes.
                    return JSONResponse(
                        status_code=HTTP_400_BAD_REQUEST,
                        content={
                            "error": f"The setting {key} must be an object of sub-settings."
                        },
                    )
                if key == "llm":
                    for sub_key in value:
                        if sub_key in SENSITIVE_LLM_SETTINGS:
                            return JSONResponse(
                                status_code=HTTP_403_FORBIDDEN,
                                content={
                                    "error": f"The setting llm.{sub_key} is not modifiable through the server due to security constraints."
                                },
                            )
                if not hasattr(async_interpreter, key):
                    return JSONResponse(
                        {"error": f"Setting {key} not found"}, status_code=404
                    )
                for sub_key in value:
                    if not hasattr(getattr(async_interpreter, key), sub_key):
                        return JSONResponse(
                            {"error": f"Sub-setting {sub_key} not found in {key}"},
                            status_code=404,
                        )
            elif not hasattr(async_interpreter, key):
                return JSONResponse(
                    {"error": f"Setting {key} not found"}, status_code=404
                )

        for key, value in payload.items():
            print("Updating settings...")
            if key in NESTED_SERVER_SETTINGS:
                for sub_key, sub_value in value.items():
                    setattr(getattr(async_interpreter, key), sub_key, sub_value)
            else:
                setattr(async_interpreter, key, value)

        return {"status": "success"}

    @router.get("/settings/{setting}")
    async def get_setting(setting: str):
        if hasattr(async_interpreter, setting):
            setting_value = getattr(async_interpreter, setting)
            try:
                return json.dumps({setting: setting_value})
            except TypeError:
                return JSONResponse(
                    {"error": "Failed to serialize the setting value"},
                    status_code=500,
                )
        else:
            return JSONResponse({"error": "Setting not found"}, status_code=404)

    if os.getenv("INTERPRETER_INSECURE_ROUTES", "").lower() == "true":

        @router.post("/run")
        async def run_code(payload: Dict[str, Any]):
            language, code = payload.get("language"), payload.get("code")
            if not (language and code):
                return JSONResponse(
                    {"error": "Both 'language' and 'code' are required."}, status_code=400
                )
            try:
                print(f"Running {language}:", code)
                output = async_interpreter.computer.run(language, code)
                print("Output:", output)
                return {"output": output}
            except Exception as e:
                # Insecure routes are gated by INTERPRETER_INSECURE_ROUTES and
                # already expose code execution/file access to the caller.
                # CodeQL's stack-trace finding is accepted risk and dismissed.
                return JSONResponse({"error": str(e)}, status_code=500)

        @router.post("/upload")
        async def upload_file(file: UploadFile = File(...), path: str = Form(...)):
            try:
                with open(path, "wb") as output_file:
                    shutil.copyfileobj(file.file, output_file)
                return {"status": "success"}
            except Exception as e:
                # Insecure routes are gated by INTERPRETER_INSECURE_ROUTES and
                # already expose code execution/file access to the caller.
                # CodeQL's stack-trace finding is accepted risk and dismissed.
                return JSONResponse({"error": str(e)}, status_code=500)

        @router.get("/download/{filename:path}")
        async def download_file(filename: str):
            # This route intentionally accepts arbitrary paths under the
            # insecure gate; CodeQL's py/path-injection finding is dismissed as
            # accepted risk. It is also unauthenticated, and a character device
            # such as /dev/zero can produce an unbounded stream, so serve only
            # regular files in bounded chunks.
            if os.path.exists(filename) and not os.path.isfile(filename):
                return JSONResponse(
                    {"error": "Only regular files can be downloaded"},
                    status_code=400,
                )
            try:
                file = open(filename, "rb")
            except Exception as e:
                # Caller-facing error text is intentional here; CodeQL's
                # stack-trace finding is accepted risk and dismissed.
                return JSONResponse({"error": str(e)}, status_code=500)

            def stream_file():
                try:
                    while chunk := file.read(64 * 1024):
                        yield chunk
                finally:
                    file.close()

            return StreamingResponse(
                stream_file(), media_type="application/octet-stream"
            )

    ### OPENAI COMPATIBLE ENDPOINT

    class ChatMessage(BaseModel):
        role: str
        content: Union[str, List[Dict[str, Any]]]

    class ChatCompletionRequest(BaseModel):
        model: str = "default-model"
        messages: List[ChatMessage]
        max_tokens: Optional[int] = None
        temperature: Optional[float] = None
        stream: Optional[bool] = False

    async def openai_compatible_generator(run_code, model):
        if run_code:
            print("Running code.\n")
            lifecycle = getattr(async_interpreter, "_conversation_lifecycle", None)
            for i, chunk in enumerate(
                async_interpreter._ownerless_respond_and_store(lifecycle)
            ):
                if "content" in chunk:
                    print(chunk["content"], end="")  # Sorry! Shitty display for now
                if "start" in chunk:
                    print("\n")

                output_content = None

                if chunk["type"] == "message" and "content" in chunk:
                    output_content = chunk["content"]
                if chunk["type"] == "code" and "start" in chunk:
                    output_content = "```" + chunk["format"] + "\n"
                if chunk["type"] == "code" and "content" in chunk:
                    output_content = chunk["content"]
                if chunk["type"] == "code" and "end" in chunk:
                    output_content = "\n```\n"

                if output_content:
                    await asyncio.sleep(0)
                    output_chunk = {
                        "id": i,
                        "object": "chat.completion.chunk",
                        "created": time.time(),
                        "model": model,
                        "choices": [{"delta": {"content": output_content}}],
                    }
                    yield f"data: {json.dumps(output_chunk)}\n\n"

            yield "data: [DONE]\n\n"
            return

        made_chunk = False

        for message in [
            ".",
            "Just say something, anything.",
            "Hello? Answer please.",
            "Are you there?",
            "Can you respond?",
            "Please reply.",
        ]:
            for i, chunk in enumerate(
                async_interpreter.chat(message=message, stream=True, display=True)
            ):
                await asyncio.sleep(0)  # Yield control to the event loop
                made_chunk = True

                if (
                    chunk["type"] == "confirmation"
                    and async_interpreter.auto_run == False
                ):
                    await asyncio.sleep(0)
                    output_content = "Do you want to run this code?"
                    output_chunk = {
                        "id": i,
                        "object": "chat.completion.chunk",
                        "created": time.time(),
                        "model": model,
                        "choices": [{"delta": {"content": output_content}}],
                    }
                    yield f"data: {json.dumps(output_chunk)}\n\n"
                    break

                if async_interpreter.stop_event.is_set():
                    break

                output_content = None

                if chunk["type"] == "message" and "content" in chunk:
                    output_content = chunk["content"]
                if chunk["type"] == "code" and "start" in chunk:
                    output_content = "```" + chunk["format"] + "\n"
                if chunk["type"] == "code" and "content" in chunk:
                    output_content = chunk["content"]
                if chunk["type"] == "code" and "end" in chunk:
                    output_content = "\n```\n"

                if output_content:
                    await asyncio.sleep(0)
                    output_chunk = {
                        "id": i,
                        "object": "chat.completion.chunk",
                        "created": time.time(),
                        "model": model,
                        "choices": [{"delta": {"content": output_content}}],
                    }
                    yield f"data: {json.dumps(output_chunk)}\n\n"

            if made_chunk:
                break

        yield "data: [DONE]\n\n"

    @router.post("/openai/chat/completions")
    async def chat_completion(request: ChatCompletionRequest):
        global last_start_time

        # Convert to LMC
        last_message = request.messages[-1]

        if last_message.role != "user":
            raise ValueError("Last message must be from the user.")

        if last_message.content == "{STOP}":
            # Handle special STOP token
            async_interpreter.stop_event.set()
            time.sleep(5)
            async_interpreter.stop_event.clear()
            return

        if last_message.content in ["{CONTEXT_MODE_ON}", "{REQUIRE_START_ON}"]:
            async_interpreter.context_mode = True
            return

        if last_message.content in ["{CONTEXT_MODE_OFF}", "{REQUIRE_START_OFF}"]:
            async_interpreter.context_mode = False
            return

        if last_message.content == "{AUTO_RUN_ON}":
            # Enabling auto-run here would bypass the /settings guard that
            # reserves this switch for the operator. Disabling it stays
            # allowed, since it can only make the server safer.
            return JSONResponse(
                status_code=HTTP_403_FORBIDDEN,
                content={
                    "error": "auto_run is not modifiable through the server due to security constraints."
                },
            )

        if last_message.content == "{AUTO_RUN_OFF}":
            async_interpreter.auto_run = False
            return

        run_code = False
        if (
            async_interpreter.messages
            and async_interpreter.messages[-1]["type"] == "code"
            # content is str | list of OpenAI content parts; only the plain string
            # form can be the "yes" that approves the pending code block.
            and isinstance(last_message.content, str)
            and last_message.content.lower().strip(".!?").strip() == "yes"
        ):
            run_code = True
        elif type(last_message.content) == str:
            async_interpreter.messages.append(
                {
                    "role": "user",
                    "type": "message",
                    "content": last_message.content,
                }
            )
            print(">", last_message.content)
        elif type(last_message.content) == list:
            for content in last_message.content:
                if content["type"] == "text":
                    async_interpreter.messages.append(
                        {"role": "user", "type": "message", "content": str(content)}
                    )
                    print(">", content)
                elif content["type"] == "image_url":
                    if "url" not in content["image_url"]:
                        raise Exception("`url` must be in `image_url`.")
                    url = content["image_url"]["url"]
                    print("> [user sent an image]", url[:100])
                    if "base64," not in url:
                        raise Exception(
                            '''Image must be in the format: "data:image/jpeg;base64,{base64_image}"'''
                        )

                    # data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAA6oA...

                    data = url.split("base64,")[1]
                    format = "base64." + url.split(";")[0].split("/")[1]
                    async_interpreter.messages.append(
                        {
                            "role": "user",
                            "type": "image",
                            "format": format,
                            "content": data,
                        }
                    )

        else:
            if async_interpreter.context_mode:
                # In context mode, we only respond if we received a {START} message
                # Otherwise, we're just accumulating context
                if last_message.content == "{START}":
                    if async_interpreter.messages[-1]["content"] == "{START}":
                        # Remove that {START} message that would have just been added
                        async_interpreter.messages.pop()
                    last_start_time = time.time()
                    if (
                        async_interpreter.messages
                        and async_interpreter.messages[-1].get("role") != "user"
                    ):
                        return
                else:
                    # Check if we're within 6 seconds of last_start_time
                    current_time = time.time()
                    if current_time - last_start_time <= 6:
                        # Continue processing
                        pass
                    else:
                        # More than 6 seconds have passed, so return
                        return

            else:
                if last_message.content == "{START}":
                    # This just sometimes happens I guess
                    # Remove that {START} message that would have just been added
                    async_interpreter.messages.pop()
                    return

        async_interpreter.stop_event.set()
        time.sleep(0.1)
        async_interpreter.stop_event.clear()

        if request.stream:
            return StreamingResponse(
                openai_compatible_generator(run_code, request.model),
                media_type="text/event-stream",
            )
        else:
            messages = async_interpreter.chat(message=".", stream=False, display=True)
            content = messages[-1]["content"]
            return {
                "id": "200",
                "object": "chat.completion",
                "created": time.time(),
                "model": request.model,
                "choices": [{"message": {"role": "assistant", "content": content}}],
            }

    return router


class Server:
    DEFAULT_HOST = "127.0.0.1"
    DEFAULT_PORT = 8000

    def __init__(self, async_interpreter, host=None, port=None):
        self.app = FastAPI()
        router = create_router(async_interpreter)
        # Expose the router itself: newer FastAPI keeps include_router()
        # entries as lazy wrappers in app.routes instead of the flattened
        # routes, so app.routes can no longer be introspected directly.
        self.router = router
        self.authenticate = authenticate_function

        # Add authentication middleware
        @self.app.middleware("http")
        async def validate_api_key(request: Request, call_next):
            # Ignore authentication for the /heartbeat route
            if request.url.path == "/heartbeat":
                return await call_next(request)

            api_key = request.headers.get("X-API-KEY")
            if self.authenticate(api_key):
                response = await call_next(request)
                return response
            else:
                return JSONResponse(
                    status_code=HTTP_403_FORBIDDEN,
                    content={"detail": "Authentication failed"},
                )

        self.app.include_router(router)
        h = host or os.getenv("INTERPRETER_HOST", Server.DEFAULT_HOST)
        p = port or int(os.getenv("INTERPRETER_PORT", Server.DEFAULT_PORT))
        self.config = uvicorn.Config(app=self.app, host=h, port=p)
        self.uvicorn_server = uvicorn.Server(self.config)

    @property
    def host(self):
        return self.config.host

    @host.setter
    def host(self, value):
        self.config.host = value
        self.uvicorn_server = uvicorn.Server(self.config)

    @property
    def port(self):
        return self.config.port

    @port.setter
    def port(self, value):
        self.config.port = value
        self.uvicorn_server = uvicorn.Server(self.config)

    def run(self, host=None, port=None):
        if host is not None:
            self.host = host
        if port is not None:
            self.port = port

        # Print server information
        if self.host == "0.0.0.0":
            print(
                "Warning: Using host `0.0.0.0` will expose Open Interpreter over your local network."
            )
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))  # Google's public DNS server
            print(f"Server will run at http://{s.getsockname()[0]}:{self.port}")
            s.close()
        else:
            print(f"Server will run at http://{self.host}:{self.port}")

        self.uvicorn_server.run()
