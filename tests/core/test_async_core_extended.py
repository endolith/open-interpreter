import asyncio
import inspect
import os
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.helpers import ObservingRLock

from interpreter.core.async_core import (
    AsyncInterpreter,
    Server,
    authenticate_function,
    cancelled_message,
    complete_message,
)


def test_authenticate_function_no_env_key_allows_all():
    """When INTERPRETER_API_KEY is unset, the async server accepts any client key."""
    with mock.patch.dict(os.environ, {}, clear=True):
        os.environ.pop("INTERPRETER_API_KEY", None)
        assert authenticate_function("anything") is True


def test_authenticate_function_requires_matching_key():
    """When INTERPRETER_API_KEY is set, only that exact key is accepted."""
    with mock.patch.dict(os.environ, {"INTERPRETER_API_KEY": "secret"}):
        assert authenticate_function("secret") is True
        assert authenticate_function("wrong") is False


def test_accumulate_creates_message_on_start():
    """Streaming chunks must begin with start=True before content is stored."""
    async_i = AsyncInterpreter()
    async_i.messages = []
    async_i.accumulate({"role": "user", "type": "message", "start": True})
    async_i.accumulate({"role": "user", "type": "message", "content": "hello"})
    assert async_i.messages[-1]["content"] == "hello"


def test_accumulate_appends_same_type_content():
    """Consecutive chunks of the same type/format append to one message."""
    async_i = AsyncInterpreter()
    async_i.messages = [{"role": "user", "type": "message", "content": "hi"}]
    async_i.accumulate({"role": "user", "type": "message", "content": " there"})
    assert async_i.messages[-1]["content"] == "hi there"


def test_accumulate_requires_start_before_content():
    """accumulate() rejects content chunks that arrive before a start=True chunk for that message."""
    async_i = AsyncInterpreter()
    async_i.messages = []
    with pytest.raises(Exception, match="start"):
        async_i.accumulate({"role": "user", "type": "message", "content": "oops"})


def test_input_start_chunk_stops_active_response():
    """A new start chunk should stop the active response before buffering the new turn."""
    async_i = AsyncInterpreter()
    mock_thread = mock.Mock()
    mock_thread.is_alive.return_value = True
    async_i.respond_thread = mock_thread
    async_i.messages = []

    asyncio.run(async_i.input({"role": "user", "type": "message", "start": True}))

    mock_thread.join.assert_called_once()
    assert async_i.stop_event.is_set()
    assert async_i.messages == [
        {"role": "user", "type": "message", "content": ""},
    ]


def test_input_end_chunk_with_queued_stop_command_joins_response_thread():
    """An end chunk should honor a queued stop command without starting respond()."""
    async_i = AsyncInterpreter()
    mock_thread = mock.Mock()
    async_i.respond_thread = mock_thread
    async_i.messages = [{"role": "user", "type": "command", "content": "stop"}]

    with mock.patch("interpreter.core.async_core.threading.Thread") as thread_cls:
        asyncio.run(async_i.input({"role": "user", "type": "message", "end": True}))

    mock_thread.join.assert_called_once()
    assert async_i.stop_event.is_set()
    thread_cls.assert_not_called()
    assert async_i.messages == []


def test_accumulate_accepts_bytes_content():
    """accumulate() stores bytes content on the current message as bytes."""
    async_i = AsyncInterpreter()
    async_i.messages = [{"role": "user", "type": "message", "content": ""}]
    async_i.accumulate(b"\x00\x01")
    assert async_i.messages[-1]["content"] == b"\x00\x01"


def test_accumulate_appends_bytes_to_bytes_content():
    """accumulate() concatenates bytes onto an existing bytes message."""
    async_i = AsyncInterpreter()
    async_i.messages = [{"role": "user", "type": "message", "content": b"\x00"}]
    async_i.accumulate(b"\x01")
    assert async_i.messages[-1]["content"] == b"\x00\x01"


def test_input_serializes_transcript_mutations_under_conversation_lock():
    """Command-frame accumulation and pop hold the provider rollback lock."""

    class TrackingLock:
        def __init__(self):
            self.depth = 0
            self.entries = 0

        def __enter__(self):
            self.depth += 1
            self.entries += 1
            return self

        def __exit__(self, *_exc):
            self.depth -= 1
            return False

    class TrackingMessages(list):
        def append(self, value):
            assert lock.depth > 0
            return super().append(value)

        def pop(self, *args):
            assert lock.depth > 0
            return super().pop(*args)

    lock = TrackingLock()
    async_i = AsyncInterpreter(offline=True)
    async_i._conversation_lock = lock
    async_i.messages = TrackingMessages()

    asyncio.run(async_i.input({"role": "user", "type": "message", "start": True}))
    asyncio.run(
        async_i.input({"role": "user", "type": "message", "content": "hello"})
    )
    async_i.messages = TrackingMessages(
        [{"role": "user", "type": "command", "content": "stop"}]
    )
    asyncio.run(async_i.input({"role": "user", "type": "command", "end": True}))

    assert lock.entries >= 3
    assert async_i.messages == []
    assert async_i.stop_event.is_set()


def test_respond_emits_error_message_when_generator_raises():
    """respond() must surface generator exceptions as an error chunk on the output queue."""
    async_i = AsyncInterpreter()
    mock_q = mock.MagicMock()
    async_i.output_queue = mock.MagicMock(sync_q=mock_q)

    def failing_generator():
        raise RuntimeError("kaboom")
        yield  # pragma: no cover

    with mock.patch.object(async_i, "_respond_and_store", failing_generator):
        async_i.respond()

    error_chunks = [
        call.args[0] for call in mock_q.put.call_args_list if call.args[0]["type"] == "error"
    ]
    assert len(error_chunks) == 1
    assert "kaboom" in error_chunks[0]["content"]


def test_respond_does_not_retry_after_reset_supersedes_worker():
    """Provider rollback cancellation after a reset must not nudge or retry."""
    async_i = AsyncInterpreter(offline=True)
    mock_q = mock.MagicMock()
    async_i.output_queue = mock.MagicMock(sync_q=mock_q)
    async_i.auto_run = True
    async_i.messages = []
    calls = {"n": 0}

    def reset_during_response(**_kwargs):
        calls["n"] += 1
        async_i._conversation_lifecycle = object()
        return iter(())

    with mock.patch.object(
        async_i, "_respond_and_store", side_effect=reset_during_response
    ), mock.patch("interpreter.core.async_core.time.sleep"):
        async_i.respond()

    assert calls["n"] == 1
    assert async_i.messages == []
    assert [call.args[0] for call in mock_q.put.call_args_list] == [
        cancelled_message,
        complete_message,
    ]


def test_respond_retries_when_generator_is_empty():
    """respond() must retry when the generator yields nothing and then raise a final error."""
    async_i = AsyncInterpreter()
    mock_q = mock.MagicMock()
    async_i.output_queue = mock.MagicMock(sync_q=mock_q)
    async_i.auto_run = True

    empty_response = mock.MagicMock(return_value=iter(()))

    with mock.patch.object(async_i, "_respond_and_store", empty_response):
        with mock.patch("interpreter.core.async_core.time.sleep"):
            with pytest.raises(Exception, match="No chunks sent"):
                async_i.respond()

    assert empty_response.call_count == 5

    error_chunks = [
        call.args[0]
        for call in mock_q.put.call_args_list
        if call.args[0]["type"] == "error"
    ]
    assert len(error_chunks) >= 1


def test_respond_emits_error_when_response_is_empty():
    """respond() must put an error message when the response iterable is empty."""
    async_i = AsyncInterpreter()
    mock_q = mock.MagicMock()
    async_i.output_queue = mock.MagicMock(sync_q=mock_q)
    async_i.auto_run = True

    with mock.patch.object(async_i, "_respond_and_store", return_value=[]):
        with mock.patch("interpreter.core.async_core.time.sleep"):
            with pytest.raises(Exception, match="No chunks sent"):
                async_i.respond()

    error_chunks = [
        call.args[0]
        for call in mock_q.put.call_args_list
        if call.args[0]["type"] == "error"
    ]
    assert len(error_chunks) >= 1


def test_run_does_not_advertise_a_dead_retries_parameter():
    """run() must not expose retry behaviour it never implements (#166).

    The signature used to accept ``retries=5`` while the retry loop was
    commented out, so callers expecting a bind failure to be retried silently
    got no retry at all.  Removing the parameter makes that absence explicit
    and turns a lingering ``retries=`` call into an immediate TypeError.
    """
    params = list(inspect.signature(Server.run).parameters)
    assert params == ["self", "host", "port"]

    server = Server(AsyncInterpreter())
    server.uvicorn_server = mock.Mock()
    with pytest.raises(TypeError):
        server.run(retries=3)
    server.uvicorn_server.run.assert_not_called()


def test_end_frame_worker_keeps_captured_lifecycle_after_reset():
    """A worker started by an end frame must not adopt a replacement lifecycle."""
    import asyncio

    async_i = AsyncInterpreter()
    original_queue = mock.MagicMock(sync_q=mock.MagicMock())
    async_i.output_queue = original_queue
    async_i.messages = [
        {"role": "user", "type": "message", "content": "hello"}
    ]
    old_lifecycle = object()
    async_i._conversation_lifecycle = old_lifecycle
    captured = {}

    class FakeThread:
        def __init__(self, target=None, args=()):
            captured["target"] = target
            captured["args"] = args

        def start(self):
            pass

    with mock.patch("interpreter.core.async_core.threading.Thread", FakeThread):
        asyncio.run(async_i.input({"type": "message", "end": True}))

    async_i._conversation_lifecycle = object()
    successor_queue = mock.MagicMock(sync_q=mock.MagicMock())
    async_i.output_queue = successor_queue
    stale_store = mock.Mock(
        side_effect=AssertionError("stale worker must not call the provider")
    )
    with mock.patch.object(async_i, "_respond_and_store", stale_store):
        captured["target"](*captured["args"])

    stale_store.assert_not_called()
    assert async_i.messages == [
        {"role": "user", "type": "message", "content": "hello"}
    ]
    successor_queue.sync_q.put.assert_not_called()
    assert [
        call.args[0]
        for call in original_queue.sync_q.put.call_args_list
    ] == [cancelled_message, complete_message]


def test_no_chunk_recovery_does_not_append_after_reset_wins_lock():
    """A reset at the recovery lock discards the pending nudge without appending."""
    async_i = AsyncInterpreter()
    async_i.output_queue = mock.MagicMock(sync_q=mock.MagicMock())
    async_i.auto_run = True
    async_i.messages = [
        {"role": "user", "type": "message", "content": "hello"}
    ]
    original = list(async_i.messages)

    provider_calls = []

    def empty_stream():
        provider_calls.append(1)
        return iter(())

    cleanup = {"done": False}
    real_reset = async_i._reset_respond_iterator

    def reset_then_mark(*args, **kwargs):
        try:
            return real_reset(*args, **kwargs)
        finally:
            cleanup["done"] = True

    class ResetOnLock:
        def __enter__(self):
            self.entries += 1
            if cleanup["done"] and not self.recovery_lock_entered:
                self.recovery_lock_entered = True
                async_i._conversation_lifecycle = object()
            return self

        def __exit__(self, *exc_info):
            return False

        entries = 0
        recovery_lock_entered = False

    lock = ResetOnLock()
    async_i._conversation_lock = lock
    with mock.patch.object(
        async_i, "_reset_respond_iterator", side_effect=reset_then_mark
    ), mock.patch.object(
        async_i, "_respond_and_store", side_effect=empty_stream
    ), mock.patch("interpreter.core.async_core.time.sleep") as sleep:
        async_i.respond()

    assert lock.recovery_lock_entered
    assert provider_calls == [1]
    assert async_i.messages == original
    sleep.assert_not_called()


def test_stale_respond_worker_preserves_successor_state():
    """A stale worker cannot clear a successor iterator or approval state."""
    async_i = AsyncInterpreter(offline=True)
    old_queue = mock.MagicMock()
    async_i.output_queue = old_queue
    async_i.auto_run = False
    entered = threading.Event()
    release = threading.Event()
    old_lifecycle = object()
    async_i._conversation_lifecycle = old_lifecycle

    def stale_stream():
        entered.set()
        assert release.wait(5)
        yield {"role": "assistant", "type": "message", "content": "stale"}

    async_i._respond_iterator = stale_stream()
    worker = threading.Thread(target=async_i.respond, daemon=True)
    worker.start()
    assert entered.wait(5)

    successor_iterator = iter([{"role": "assistant", "type": "message", "content": "new"}])
    successor_owner = object()
    async_i._conversation_lifecycle = object()
    async_i._respond_iterator = successor_iterator
    async_i._respond_iterator_owner = successor_owner
    async_i.pending_confirmation = {"format": "python", "content": "print(1)"}
    async_i._confirmation_owner = successor_owner
    async_i._approval_granted = False
    async_i._approval_event.clear()
    async_i._approval_owner = successor_owner
    release.set()
    worker.join(5)

    assert not worker.is_alive()
    assert async_i._respond_iterator is successor_iterator
    assert async_i._respond_iterator_owner is successor_owner
    assert async_i._confirmation_owner is successor_owner
    assert async_i.pending_confirmation == {"format": "python", "content": "print(1)"}
    assert async_i._approval_owner is successor_owner
    assert async_i._approval_event.is_set() is False
    assert [
        call.args[0] for call in old_queue.sync_q.put.call_args_list
    ] == [cancelled_message, complete_message]


def test_direct_respond_after_reset_replaces_revoked_iterator():
    """A replacement direct respond starts its provider instead of seeing stale ownership."""
    async_i = AsyncInterpreter(offline=True)
    async_i.print = False
    async_i.auto_run = False
    old_queue = mock.MagicMock()
    new_queue = mock.MagicMock()
    async_i.output_queue = old_queue
    old_lifecycle = object()
    new_lifecycle = object()
    async_i._conversation_lifecycle = old_lifecycle
    entered = threading.Event()
    release = threading.Event()
    seen = []

    def provider(lifecycle=None):
        seen.append(lifecycle)
        if lifecycle is old_lifecycle:
            entered.set()
            assert release.wait(5)
        yield {"role": "assistant", "type": "message", "content": "fresh"}

    with mock.patch.object(
        async_i, "_ownerless_respond_and_store", side_effect=provider
    ):
        worker = threading.Thread(target=async_i.respond, daemon=True)
        worker.start()
        assert entered.wait(5)
        async_i._conversation_lifecycle = new_lifecycle
        async_i.output_queue = new_queue
        async_i._conversation_lock = threading.RLock()
        async_i.respond()
        payloads = [
            call.args[0] for call in new_queue.sync_q.put.call_args_list
        ]
        assert seen == [old_lifecycle, new_lifecycle]
        assert {"role": "assistant", "type": "message", "content": "fresh"} in payloads
        assert complete_message in payloads
        release.set()
        worker.join(5)

    assert not worker.is_alive()
    assert async_i._respond_iterator is None
    assert async_i._respond_iterator_owner is None


def test_keyboard_interrupt_during_respond_releases_owned_iterator():
    """Ctrl-C from a provider iterator clears only that worker's response state."""
    async_i = AsyncInterpreter(offline=True)
    async_i.output_queue = mock.MagicMock()
    async_i.auto_run = False

    class InterruptingStream:
        def __iter__(self):
            return self

        def __next__(self):
            raise KeyboardInterrupt

    async_i._respond_and_store = lambda *_args, **_kwargs: InterruptingStream()
    with pytest.raises(KeyboardInterrupt):
        async_i.respond()
    assert async_i._respond_iterator is None
    assert async_i._respond_iterator_owner is None


def test_keyboard_interrupt_during_approval_releases_owned_iterator():
    """Ctrl-C while awaiting approval clears the direct caller's worker state."""
    async_i = AsyncInterpreter(offline=True)
    async_i.auto_run = False
    queue = mock.MagicMock()
    async_i.output_queue = queue
    confirmation = {
        "type": "confirmation",
        "role": "computer",
        "content": {"format": "python", "content": "print(1)"},
    }
    replies = iter([
        iter([confirmation]),
        iter([{"role": "assistant", "type": "message", "content": "recovered"}]),
    ])
    class InterruptingEvent(threading.Event):
        def wait(self, timeout=None):
            raise KeyboardInterrupt

    with mock.patch.object(
        async_i,
        "_ownerless_respond_and_store",
        side_effect=lambda *_args, **_kwargs: next(replies),
    ), mock.patch.object(
        threading, "Event", InterruptingEvent
    ):
        with pytest.raises(KeyboardInterrupt):
            async_i.respond()
        assert async_i._respond_iterator is None
        assert async_i._respond_iterator_owner is None
        assert async_i._approval_owner is None
        assert async_i.pending_confirmation is None
        async_i.respond()

    assert async_i._respond_iterator is None
    assert async_i._respond_iterator_owner is None
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads[-2:] == [
        {"role": "assistant", "type": "message", "content": "recovered"},
        complete_message,
    ]


def test_reset_rotates_queue_when_a_worker_is_cancelled():
    """A cancelled worker settles into its old queue, not the successor's."""
    async_i = AsyncInterpreter(offline=True)
    old_queue = mock.MagicMock()
    async_i.output_queue = old_queue
    async_i.respond_thread = mock.Mock(is_alive=mock.Mock(return_value=True))

    def replace_lifecycle(instance):
        instance._conversation_lifecycle = object()

    with mock.patch(
        "interpreter.core.async_core.OpenInterpreter.reset",
        autospec=True,
        side_effect=replace_lifecycle,
    ):
        async_i.reset()

    assert async_i.output_queue is not None
    assert async_i.output_queue is not old_queue
    old_queue.close.assert_called_once_with()


def test_reset_revokes_and_signals_approval_owned_by_reset_worker():
    """Reset denies and wakes a worker waiting on the approval it owns."""
    async_i = AsyncInterpreter(offline=True)
    owner = object()
    async_i._approval_owner = owner
    async_i._confirmation_owner = owner
    async_i.pending_confirmation = {"format": "python", "content": "x"}
    async_i.pending_confirmation_digest = "digest"
    async_i._approval_granted = False
    async_i._approval_event.clear()

    def base_reset():
        async_i._conversation_lifecycle = object()

    with mock.patch(
        "interpreter.core.async_core.OpenInterpreter.reset",
        side_effect=base_reset,
    ):
        async_i.reset()

    assert async_i._approval_granted is False
    assert async_i._approval_event.is_set()
    assert async_i._approval_owner is None
    assert async_i.pending_confirmation is None
    assert async_i.pending_confirmation_digest is None


def test_reset_preserves_confirmation_owned_by_successor_worker():
    """Reset must not clear state published by a successor during base reset."""
    async_i = AsyncInterpreter(offline=True)
    old_owner = object()
    successor = object()
    payload = {"format": "python", "content": "successor"}
    async_i._approval_owner = old_owner
    async_i._confirmation_owner = old_owner
    async_i.pending_confirmation = {"format": "python", "content": "old"}
    async_i.pending_confirmation_digest = "old-digest"
    async_i._approval_granted = False
    async_i._approval_event.clear()

    def base_reset():
        async_i._conversation_lifecycle = object()
        async_i._approval_owner = successor
        async_i._confirmation_owner = successor
        async_i.pending_confirmation = payload
        async_i.pending_confirmation_digest = "new-digest"

    with mock.patch(
        "interpreter.core.async_core.OpenInterpreter.reset",
        side_effect=base_reset,
    ):
        async_i.reset()

    assert async_i._approval_owner is successor
    assert async_i._confirmation_owner is successor
    assert async_i.pending_confirmation is payload
    assert async_i.pending_confirmation_digest == "new-digest"
    assert async_i._approval_event.is_set() is False
    assert async_i._approval_granted is False


def test_reset_closes_old_output_queue_and_cancels_waiter():
    """Closing the detached queue wakes an output() waiter instead of hanging."""
    import janus

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        old_queue = janus.Queue()
        async_i.output_queue = old_queue

        def base_reset():
            async_i._conversation_lifecycle = object()

        with mock.patch(
            "interpreter.core.async_core.OpenInterpreter.reset",
            side_effect=base_reset,
        ):
            waiter = asyncio.create_task(async_i.output())
            await asyncio.sleep(0)
            async_i.reset()
            assert async_i.output_queue is not old_queue
            fresh = {"role": "server", "type": "status", "content": "fresh"}
            async_i.output_queue.sync_q.put(fresh)
            assert await asyncio.wait_for(waiter, timeout=1) is fresh

    asyncio.run(scenario())


def test_output_reconnects_when_janus_detached_queue_shuts_down():
    """Janus shutdown from a detached queue reconnects output() to its replacement."""
    from interpreter.core import async_core

    async def scenario():
        async_i = AsyncInterpreter(offline=True)

        class FreshAsyncQueue:
            async def get(self):
                return "fresh"

        class ReplacementQueue:
            async_q = FreshAsyncQueue()

        replacement = ReplacementQueue()

        class DetachedAsyncQueue:
            async def get(self):
                async_i.output_queue = replacement
                raise async_core._JanusAsyncQueueShutDown()

        class DetachedQueue:
            async_q = DetachedAsyncQueue()

        async_i.output_queue = DetachedQueue()
        assert await async_i.output() == "fresh"

    asyncio.run(scenario())


def test_reset_failure_still_closes_detached_output_queue():
    """Runtime shutdown failure preserves the error but still wakes the old channel."""
    import asyncio

    import janus

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        old_queue = janus.Queue()
        async_i.output_queue = old_queue

        def failing_base_reset():
            async_i.output_queue = janus.Queue()
            raise RuntimeError("shutdown failed")

        with mock.patch(
            "interpreter.core.async_core.OpenInterpreter.reset",
            side_effect=failing_base_reset,
        ):
            waiter = asyncio.create_task(async_i.output())
            await asyncio.sleep(0)
            with pytest.raises(RuntimeError, match="shutdown failed"):
                async_i.reset()
            fresh = {"role": "server", "type": "status", "content": "fresh"}
            async_i.output_queue.sync_q.put(fresh)
            assert await asyncio.wait_for(waiter, timeout=1) is fresh
            assert old_queue.closed

    asyncio.run(scenario())


def test_reset_hook_closes_old_queue_when_wake_interrupted():
    """A direct reset-hook interrupt after the swap still closes the old channel."""
    import janus

    async_i = AsyncInterpreter(offline=True)
    old_queue = janus.Queue()
    async_i.output_queue = old_queue
    original_wake = AsyncInterpreter._wake_detached_output_queue

    def interrupt_once(queue):
        AsyncInterpreter._wake_detached_output_queue = original_wake
        raise KeyboardInterrupt

    with mock.patch.object(
        AsyncInterpreter,
        "_wake_detached_output_queue",
        side_effect=interrupt_once,
    ):
        with pytest.raises(KeyboardInterrupt):
            async_i._conversation_reset_locked(None)

    assert async_i.output_queue is not old_queue
    assert old_queue.closed
    async_i.output_queue.close()


def test_reset_hook_closes_old_queue_when_install_interrupted():
    """An interrupt immediately after installing the replacement closes the old queue."""

    class InterruptingInstallInterpreter(AsyncInterpreter):
        def __init__(self, *args, **kwargs):
            object.__setattr__(self, "_interrupt_queue_install", False)
            super().__init__(*args, **kwargs)

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "output_queue" and getattr(
                self, "_interrupt_queue_install", False
            ):
                object.__setattr__(self, "_interrupt_queue_install", False)
                raise KeyboardInterrupt

    import janus

    async_i = InterruptingInstallInterpreter(offline=True)
    old_queue = janus.Queue()
    async_i.output_queue = old_queue
    async_i._interrupt_queue_install = True

    with pytest.raises(KeyboardInterrupt):
        async_i._conversation_reset_locked(None)

    assert async_i.output_queue is not old_queue
    assert old_queue.closed
    async_i.output_queue.close()


def test_reset_hook_leaves_current_queue_open_when_swap_interrupted():
    """An interrupt before installing the replacement leaves the old queue open."""
    import janus

    async_i = AsyncInterpreter(offline=True)
    old_queue = janus.Queue()
    async_i.output_queue = old_queue

    with mock.patch(
        "interpreter.core.async_core.janus.Queue",
        side_effect=KeyboardInterrupt,
    ):
        with pytest.raises(KeyboardInterrupt):
            async_i._conversation_reset_locked(None)

    assert async_i.output_queue is old_queue
    assert not old_queue.closed
    old_queue.close()


def test_detached_output_channel_surfaces_reset_for_sender():
    """A frame dropped from a detached queue returns the reset sentinel."""
    import janus

    from interpreter.core import async_core

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        replacement = janus.Queue()

        class DetachedAsyncQueue:
            async def get(self):
                async_i.output_queue = replacement
                return "old detached frame"

        class DetachedQueue:
            async_q = DetachedAsyncQueue()

        detached = DetachedQueue()
        async_i.output_queue = detached
        output, source_queue = await async_i._output_with_channel()
        assert output is async_core._OUTPUT_QUEUE_RESET
        assert source_queue is detached

        replacement.sync_q.put("fresh")
        assert await async_i.output() == "fresh"
        replacement.close()

    asyncio.run(scenario())


def test_output_channel_surfaces_reset_before_selecting_replacement():
    """A reset after settlement returns its notification without waiting."""
    import janus

    from interpreter.core import async_core

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        old_queue = janus.Queue()
        replacement = janus.Queue()
        async_i.output_queue = old_queue
        settled_serial = getattr(async_i, "_conversation_reset_serial", 0)
        async_i.output_queue = replacement
        async_i._conversation_reset_serial = settled_serial + 1

        output, source_queue = await asyncio.wait_for(
            async_i._output_with_channel(settled_reset_serial=settled_serial),
            timeout=1,
        )
        assert output is async_core._OUTPUT_QUEUE_RESET
        assert source_queue is replacement
        old_queue.close()
        replacement.close()

    asyncio.run(scenario())


def test_stale_output_channel_is_not_parked_after_reset():
    """A failed/superseded delivery cannot repark an old channel's frame."""
    import janus

    async_i = AsyncInterpreter(offline=True)
    old_queue = janus.Queue()
    async_i.output_queue = janus.Queue()
    frame = {"role": "assistant", "type": "message", "content": "old"}
    assert async_i._park_unsent_output(frame, old_queue) is False
    assert list(async_i.unsent_messages) == []
    assert async_i._park_unsent_output(frame, async_i.output_queue) is True
    assert list(async_i.unsent_messages) == [frame]
    old_queue.close()


def test_end_frame_reset_before_thread_start_does_not_reset_successor_iterator():
    """A reset between capture and launch prevents the old end frame starting."""
    import asyncio

    async_i = AsyncInterpreter(offline=True)
    old_queue = mock.MagicMock()
    async_i.output_queue = old_queue
    async_i.messages = [{"role": "user", "type": "message", "content": "hello"}]
    async_i.respond_thread = None
    successor_iterator = object()
    successor_owner = object()

    class ResettingThread:
        def __init__(self, target=None, args=()):
            async_i._conversation_lifecycle = object()
            async_i.output_queue = mock.MagicMock()
            async_i._respond_iterator = successor_iterator
            async_i._respond_iterator_owner = successor_owner

        def start(self):
            raise AssertionError("stale end frame must not start a worker")

    with mock.patch("interpreter.core.async_core.threading.Thread", ResettingThread):
        asyncio.run(async_i.input({"type": "message", "end": True}))

    assert async_i._respond_iterator is successor_iterator
    assert async_i._respond_iterator_owner is successor_owner


def test_direct_respond_installs_and_uses_missing_output_queue():
    """A direct respond() creates one queue and publishes to that same channel."""
    async_i = AsyncInterpreter()
    async_i.output_queue = None
    async_i.print = False
    async_i.messages = []

    with mock.patch.object(
        async_i,
        "_ownerless_respond_and_store",
        return_value=iter([{"type": "message", "content": "hello"}]),
    ):
        async_i.respond()

    assert async_i.output_queue is not None
    assert async_i.output_queue.sync_q.get_nowait() == {
        "type": "message",
        "content": "hello",
    }
    async_i.output_queue.close()


def test_direct_respond_captures_lifecycle_and_queue_together_under_reset():
    """A reset before direct respond() locks cannot pair an old lifecycle with the successor queue."""
    async_i = AsyncInterpreter(offline=True)
    async_i.print = False
    async_i.messages = []
    original_queue = mock.MagicMock(sync_q=mock.MagicMock())
    original_lifecycle = object()
    async_i.output_queue = original_queue
    async_i._conversation_lifecycle = original_lifecycle
    successor_lifecycle = object()
    successor_queue = mock.MagicMock(sync_q=mock.MagicMock())
    inner_lock = async_i._conversation_lock
    reset_pending = {"value": True}

    class ResettingLock:
        def __enter__(self):
            inner_lock.acquire()
            if reset_pending["value"]:
                reset_pending["value"] = False
                async_i._conversation_lifecycle = successor_lifecycle
                async_i.output_queue = successor_queue
                async_i.messages = []
            return self

        def __exit__(self, *_exc):
            inner_lock.release()
            return False

    async_i._conversation_lock = ResettingLock()
    seen_lifecycles = []

    def fresh_response(lifecycle=None):
        seen_lifecycles.append(lifecycle)
        return iter([{"type": "message", "content": "fresh"}])

    with mock.patch.object(
        async_i,
        "_ownerless_respond_and_store",
        side_effect=fresh_response,
    ):
        async_i.respond()

    assert seen_lifecycles == [successor_lifecycle]
    payloads = [
        call.args[0]
        for call in successor_queue.sync_q.put.call_args_list
    ]
    assert cancelled_message not in payloads
    assert payloads[0] == {"type": "message", "content": "fresh"}
    assert complete_message in payloads


def test_reset_hook_closes_detached_queue_before_returning():
    """The hook closes the old channel itself so a lost return value cannot leak it."""
    import janus

    async_i = AsyncInterpreter(offline=True)
    old_queue = janus.Queue()
    async_i.output_queue = old_queue

    returned = async_i._conversation_reset_locked(None)

    assert returned is None
    assert async_i.output_queue is not old_queue
    assert old_queue.closed
    async_i.output_queue.close()


def test_reset_and_close_detached_output_queue_tolerate_none_and_errors():
    """Reset returns no old queue when absent; cleanup ignores put and close failures."""
    async_i = AsyncInterpreter()
    async_i._approval_lifecycle = getattr(async_i, "_conversation_lifecycle", None)
    async_i._confirmation_lifecycle = getattr(async_i, "_conversation_lifecycle", None)
    async_i.output_queue = None
    assert async_i._conversation_reset_locked(None) is None

    class BadQueue:
        sync_q = SimpleNamespace(put=mock.Mock(side_effect=RuntimeError("put")))
        close = mock.Mock(side_effect=RuntimeError("close"))

    bad = BadQueue()
    AsyncInterpreter._close_detached_output_queue(bad)
    bad.sync_q.put.assert_called_once()
    bad.close.assert_called_once()
    AsyncInterpreter._close_detached_output_queue(None)


def test_detached_output_queue_shutdown_preserves_queued_sentinel():
    """Janus 2 queues drain queued items through non-immediate shutdown, not close()."""
    class JanusTwoQueue:
        sync_q = SimpleNamespace(put=mock.Mock())

        def __init__(self):
            self.shutdown_calls = []
            self.close_calls = []

        def shutdown(self, immediate=False):
            self.shutdown_calls.append(immediate)

        def close(self):
            self.close_calls.append(True)

    queue = JanusTwoQueue()
    AsyncInterpreter._close_detached_output_queue(queue)
    assert queue.sync_q.put.call_count == 1
    assert queue.shutdown_calls == [False]
    assert queue.close_calls == []


def test_detached_output_queue_shutdown_schedules_wait_closed_cleanup():
    """Janus notifier tasks finish on the queue loop before reset cleanup ends."""
    import asyncio
    import interpreter.core.async_core as async_core

    async def scenario():
        class JanusTwoQueue:
            sync_q = SimpleNamespace(put=mock.Mock())

            def __init__(self):
                self.shutdown_calls = []
                self.close_calls = []
                self.waited = False
                self._loop = asyncio.get_running_loop()

            def shutdown(self, immediate=False):
                self.shutdown_calls.append(immediate)

            def close(self):
                self.close_calls.append(True)

            async def wait_closed(self):
                self.waited = True

        queue = JanusTwoQueue()
        AsyncInterpreter._close_detached_output_queue(queue)
        for _ in range(5):
            if queue.waited and not async_core._DETACHED_QUEUE_CLEANUP_TASKS:
                break
            await asyncio.sleep(0)
        assert queue.shutdown_calls == [False]
        assert queue.close_calls == []
        assert queue.waited is True
        assert async_core._DETACHED_QUEUE_CLEANUP_TASKS == set()

    asyncio.run(scenario())


def test_detached_output_queue_real_janus_cleans_tasks_without_warnings():
    """A real Janus reset drains notifier tasks with no pending-task warnings."""
    import gc
    import warnings
    import weakref

    import janus

    import interpreter.core.async_core as async_core

    async def scenario():
        queue = janus.Queue()
        parked = asyncio.create_task(queue.async_q.get())
        await asyncio.sleep(0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            AsyncInterpreter._close_detached_output_queue(queue)
            assert await asyncio.wait_for(parked, 1) is async_core._OUTPUT_QUEUE_RESET
            for _ in range(20):
                if (
                    not async_core._DETACHED_QUEUE_CLEANUP_TASKS
                    and not list(getattr(queue, "_pending", ()))
                ):
                    break
                await asyncio.sleep(0)
            assert async_core._DETACHED_QUEUE_CLEANUP_TASKS == set()
            assert not list(getattr(queue, "_pending", ()))
            assert queue.closed is True
            queue_ref = weakref.ref(queue)
            del queue
            gc.collect()
            await asyncio.sleep(0)
            assert queue_ref() is None
        messages = [str(warning.message).lower() for warning in caught]
        assert not any(
            "pending" in message or "destroyed" in message or "never awaited" in message
            for message in messages
        )

    asyncio.run(scenario())


def test_overlapping_resets_close_their_own_detached_output_queues():
    """Concurrent resets keep per-call detached queues instead of sharing one slot."""
    import janus

    async_i = AsyncInterpreter(offline=True)
    first_queue = janus.Queue()
    second_queue = None
    async_i.output_queue = first_queue
    first_detached = threading.Event()
    second_detached = threading.Event()
    release_first = threading.Event()
    release_second = threading.Event()
    closed = []

    def fake_base_reset():
        with async_i._conversation_lock:
            previous_lifecycle = getattr(async_i, "_conversation_lifecycle", None)
            async_i._conversation_lifecycle = object()
            async_i._conversation_reset_locked(previous_lifecycle)
        if threading.current_thread().name == "first-reset":
            first_detached.set()
            assert release_first.wait(5)
        else:
            second_detached.set()
            assert release_second.wait(5)
        return None

    original_close = AsyncInterpreter._close_detached_output_queue

    def record_close(queue):
        closed.append(queue)
        return original_close(queue)

    errors = []

    def run_reset():
        try:
            async_i.reset()
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    with mock.patch(
        "interpreter.core.async_core.OpenInterpreter.reset",
        side_effect=fake_base_reset,
    ), mock.patch.object(async_i, "_close_detached_output_queue", side_effect=record_close):
        try:
            first_thread = threading.Thread(target=run_reset, name="first-reset")
            second_thread = threading.Thread(target=run_reset, name="second-reset")
            first_thread.start()
            assert first_detached.wait(5)
            second_queue = async_i.output_queue
            second_thread.start()
            assert second_detached.wait(5)
            release_first.set()
            first_thread.join(5)
            release_second.set()
            second_thread.join(5)
        finally:
            release_first.set()
            release_second.set()
            for queue in (first_queue, second_queue, async_i.output_queue):
                try:
                    queue.close()
                except Exception:
                    pass

    assert errors == []
    assert first_queue in closed
    assert second_queue in closed
    assert first_queue.closed
    assert second_queue.closed


@pytest.mark.parametrize(
    "method_name",
    [
        "_clear_pending_confirmation",
        "_cancel_pending_approval",
        "_reset_respond_iterator",
        "_approve_pending_confirmation",
    ],
)
def test_pending_confirmation_helpers_hold_conversation_lock(method_name):
    """Every owner-scoped pending-state helper serializes with conversation reset."""
    async_i = AsyncInterpreter()
    observing_lock = ObservingRLock()
    async_i._conversation_lock = observing_lock
    entered = threading.Event()
    release = threading.Event()

    def hold_lock():
        with observing_lock:
            entered.set()
            release.wait(5)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert entered.wait(5)
    results = []
    caller = threading.Thread(
        target=lambda: results.append(getattr(async_i, method_name)())
    )
    caller.start()
    try:
        assert observing_lock.attempted.wait(5)
    finally:
        release.set()
    caller.join(5)
    holder.join(5)
    assert len(results) == 1


class _FakeWebSocket:
    def __init__(self, on_send=None):
        from starlette.websockets import WebSocketState

        self.headers = {}
        self._client_state = WebSocketState.CONNECTED
        self.on_state_read = None
        self.sent = []
        self.accepted = False
        self._release = asyncio.Event()
        self._on_send = on_send

    @property
    def client_state(self):
        if self.on_state_read is not None:
            self.on_state_read()
        return self._client_state

    @client_state.setter
    def client_state(self, value):
        self._client_state = value

    async def accept(self):
        self.accepted = True

    async def receive(self):
        await self._release.wait()
        return {"type": "websocket.disconnect"}

    async def send_text(self, text):
        self.sent.append(text)
        if self._on_send is not None:
            await self._on_send(text)

    async def send_bytes(self, data):
        self.sent.append(data)
        if self._on_send is not None:
            await self._on_send(data)

    def disconnect(self):
        from starlette.websockets import WebSocketState

        self.client_state = WebSocketState.DISCONNECTED
        self._release.set()


def _websocket_endpoint(server):
    for route in server.router.routes:
        if (
            getattr(route, "path", None) == "/"
            and getattr(route.endpoint, "__name__", None) == "websocket_endpoint"
        ):
            return route.endpoint
    raise AssertionError("websocket endpoint not found")


def test_close_detached_output_queue_swallows_wait_closed_error():
    """A detached queue whose wait_closed raises is still dropped from cleanup tasks."""
    from interpreter.core import async_core

    async def scenario():
        class Queue:
            sync_q = SimpleNamespace(put=mock.Mock())

            def __init__(self):
                self._loop = asyncio.get_running_loop()

            def shutdown(self, immediate=False):
                pass

            async def wait_closed(self):
                raise RuntimeError("wait_closed failed")

        AsyncInterpreter._close_detached_output_queue(Queue())
        for _ in range(20):
            await asyncio.sleep(0)
            if not async_core._DETACHED_QUEUE_CLEANUP_TASKS:
                break
        assert async_core._DETACHED_QUEUE_CLEANUP_TASKS == set()

    asyncio.run(scenario())


def test_close_detached_output_queue_swallows_loop_lookup_errors():
    """A detached queue whose _loop lookup raises is closed without propagating."""

    class Queue:
        sync_q = SimpleNamespace(put=mock.Mock())

        def shutdown(self, immediate=False):
            pass

        @property
        def _loop(self):
            raise RuntimeError("no loop")

    AsyncInterpreter._close_detached_output_queue(Queue())


def test_reset_initializes_missing_thread_local_state():
    """reset() recreates the detached-queue thread local when it is missing."""
    async_i = AsyncInterpreter(offline=True)
    async_i._reset_detached_output_queue_local = None
    async_i.output_queue = None
    with mock.patch(
        "interpreter.core.async_core.OpenInterpreter.reset", return_value=None
    ):
        async_i.reset()
    assert async_i._reset_detached_output_queue_local is not None
    assert async_i._reset_detached_output_queue_local.stack == []


class _CountingLock:
    def __init__(self, trigger_on, callback):
        self._lock = threading.RLock()
        self._entries = 0
        self._trigger_on = trigger_on
        self._callback = callback

    def __enter__(self):
        self._lock.acquire()
        self._entries += 1
        if self._entries == self._trigger_on:
            self._callback()
        return self

    def __exit__(self, *exc):
        self._lock.release()
        return False


def test_input_end_frame_aborts_when_lifecycle_changes_at_lock():
    """A rotation of the conversation lifecycle aborts input before starting a thread."""
    async_i = AsyncInterpreter(offline=True)
    async_i.output_queue = mock.MagicMock()
    async_i.messages = [{"role": "user", "type": "message", "content": "hi"}]

    def rotate_lifecycle():
        async_i._conversation_lifecycle = object()

    async_i._conversation_lock = _CountingLock(2, rotate_lifecycle)
    with mock.patch("interpreter.core.async_core.threading.Thread") as thread_cls:
        asyncio.run(async_i.input({"type": "message", "end": True}))
    thread_cls.assert_not_called()


def test_input_end_frame_aborts_when_output_queue_rotates_at_lock():
    """A new output queue while input is ending aborts before starting a thread."""
    async_i = AsyncInterpreter(offline=True)
    async_i.output_queue = mock.MagicMock()
    async_i.messages = [{"role": "user", "type": "message", "content": "hi"}]
    replacement = mock.MagicMock()

    async_i._conversation_lock = _CountingLock(
        2, lambda: setattr(async_i, "output_queue", replacement)
    )
    with mock.patch("interpreter.core.async_core.threading.Thread") as thread_cls:
        asyncio.run(async_i.input({"type": "message", "end": True}))
    thread_cls.assert_not_called()
    assert async_i.output_queue is replacement


def test_input_end_frame_with_unknown_command_creates_missing_output_queue():
    """Ending input with an unknown command creates the missing conversation queue."""
    async_i = AsyncInterpreter(offline=True)
    async_i.output_queue = None
    async_i.messages = [{"role": "user", "type": "command", "content": "unknown"}]
    started = []

    class FakeThread:
        def __init__(self, target=None, args=()):
            self.target = target
            self.args = args

        def start(self):
            started.append(True)

    with mock.patch("interpreter.core.async_core.threading.Thread", FakeThread):
        asyncio.run(async_i.input({"type": "message", "end": True}))
    assert started == [True]
    assert async_i.output_queue is not None
    assert async_i.messages == []
    async_i.output_queue.close()


def test_input_end_frame_aborts_when_output_queue_rotates_after_thread_creation():
    """A new output queue after thread creation aborts before starting the worker."""
    async_i = AsyncInterpreter(offline=True)
    async_i.output_queue = mock.MagicMock()
    async_i.messages = [{"role": "user", "type": "message", "content": "hi"}]
    replacement = mock.MagicMock()
    started = []

    class RotatingThread:
        def __init__(self, target=None, args=()):
            async_i.output_queue = replacement

        def start(self):
            started.append(True)

    with mock.patch("interpreter.core.async_core.threading.Thread", RotatingThread):
        asyncio.run(async_i.input({"type": "message", "end": True}))
    assert started == []
    assert async_i.output_queue is replacement


def test_output_with_channel_installs_missing_queue_and_delivers():
    """_output_with_channel lazily creates an output queue and returns its frame."""

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        async_i.output_queue = None
        task = asyncio.create_task(async_i._output_with_channel())
        await asyncio.sleep(0)
        assert async_i.output_queue is not None
        frame = {"role": "server", "type": "message", "content": "hi"}
        async_i.output_queue.sync_q.put(frame)
        output, queue = await asyncio.wait_for(task, 1)
        assert output is frame
        assert queue is async_i.output_queue
        async_i.output_queue.close()

    asyncio.run(scenario())


def test_output_with_channel_reraises_shutdown_on_current_queue():
    """A closed current output queue propagates the shutdown error."""
    class BrokenAsyncQueue:
        async def get(self):
            raise RuntimeError("closed")

    class Queue:
        async_q = BrokenAsyncQueue()

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        async_i.output_queue = Queue()
        with pytest.raises(RuntimeError, match="closed"):
            await async_i._output_with_channel()

    asyncio.run(scenario())


def test_direct_respond_accepts_explicit_lifecycle_with_default_queue():
    """A supplied lifecycle uses the interpreter's existing output queue."""
    async_i = AsyncInterpreter(offline=True)
    lifecycle = object()
    async_i._conversation_lifecycle = lifecycle
    queue = mock.MagicMock()
    async_i.output_queue = queue
    chunk = {"role": "assistant", "type": "message", "content": "ok"}
    with mock.patch.object(
        async_i, "_ownerless_respond_and_store", return_value=iter([chunk])
    ):
        async_i.respond(conversation_lifecycle=lifecycle)
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads == [chunk, complete_message]


def test_direct_respond_cancelled_settlement_skips_none_queue():
    """A stale direct respond with no output queue does not attempt settlement puts."""
    async_i = AsyncInterpreter(offline=True)
    async_i._conversation_lifecycle = object()
    async_i.respond(conversation_lifecycle=object(), output_queue=None)


def test_direct_respond_cancelled_settlement_ignores_closed_sync_queue():
    """Settlement put failures on a closed sync queue are swallowed."""
    async_i = AsyncInterpreter(offline=True)
    async_i._conversation_lifecycle = object()
    queue = SimpleNamespace(
        sync_q=SimpleNamespace(put=mock.Mock(side_effect=RuntimeError("closed")))
    )
    async_i.respond(conversation_lifecycle=object(), output_queue=queue)
    assert queue.sync_q.put.call_count == 2


def test_direct_respond_adopts_ownerless_existing_iterator():
    """An existing ownerless iterator is adopted by the responding worker."""
    async_i = AsyncInterpreter(offline=True)
    lifecycle = object()
    async_i._conversation_lifecycle = lifecycle
    chunk = {"role": "assistant", "type": "message", "content": "adopted"}
    async_i._respond_iterator = iter([chunk])
    async_i._respond_iterator_owner = None
    async_i._respond_iterator_lifecycle = None
    queue = mock.MagicMock()
    async_i.output_queue = queue
    with mock.patch.object(
        async_i,
        "_ownerless_respond_and_store",
        side_effect=AssertionError("must not create a provider"),
    ):
        async_i.respond()
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads == [chunk, complete_message]


def test_direct_respond_reuses_same_worker_iterator_across_retries():
    """The retry loop reuses an iterator already owned by the same worker."""
    async_i = AsyncInterpreter(offline=True)
    lifecycle = object()
    async_i._conversation_lifecycle = lifecycle
    async_i._respond_iterator = iter(())
    async_i._respond_iterator_owner = None
    async_i._respond_iterator_lifecycle = None
    async_i.output_queue = mock.MagicMock()
    with (
        mock.patch.object(async_i, "_reset_respond_iterator"),
        mock.patch.object(
            async_i,
            "_ownerless_respond_and_store",
            side_effect=AssertionError("must not create a provider"),
        ),
        mock.patch("interpreter.core.async_core.time.sleep"),
    ):
        with pytest.raises(Exception, match="No chunks sent"):
            async_i.respond()


def test_direct_respond_returns_when_iterator_owned_by_other_worker():
    """A live iterator owned by a different worker makes respond return without output."""
    async_i = AsyncInterpreter(offline=True)
    lifecycle = object()
    async_i._conversation_lifecycle = lifecycle
    existing = iter([{"role": "assistant", "type": "message", "content": "x"}])
    async_i._respond_iterator = existing
    async_i._respond_iterator_owner = object()
    async_i._respond_iterator_lifecycle = lifecycle
    queue = mock.MagicMock()
    async_i.output_queue = queue
    with mock.patch.object(
        async_i,
        "_ownerless_respond_and_store",
        side_effect=AssertionError("must not create a provider"),
    ):
        async_i.respond()
    assert async_i._respond_iterator is existing
    queue.sync_q.put.assert_not_called()


def test_direct_respond_publishes_confirmation_after_run_code_grant():
    """run_code=True downgrades to a normal confirmation chunk when auto_run is off."""
    async_i = AsyncInterpreter(offline=True)
    async_i.auto_run = False
    queue = mock.MagicMock()
    async_i.output_queue = queue
    confirmation = {
        "type": "confirmation",
        "role": "computer",
        "content": {"format": "python", "content": "print(1)"},
    }
    console = {"type": "console", "format": "output", "content": "1"}
    with mock.patch.object(
        async_i,
        "_ownerless_respond_and_store",
        return_value=iter([confirmation, console]),
    ):
        async_i.respond(run_code=True)
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads[0] == confirmation
    assert payloads[1] == console
    assert payloads[-1] == complete_message
    assert async_i.pending_confirmation is None


def test_direct_respond_confirmation_prints_and_resumes_after_approval(capsys):
    """An approved confirmation prints debug output and resumes to completion."""
    async_i = AsyncInterpreter(offline=True)
    async_i.auto_run = False
    async_i.print = True
    async_i.debug = True
    queue = mock.MagicMock()
    async_i.output_queue = queue
    confirmation = {
        "type": "confirmation",
        "role": "computer",
        "content": {"format": "python", "content": "print(1)"},
    }
    class GrantingEvent(threading.Event):
        def wait(self, timeout=None):
            async_i._approval_granted = True
            return True

    with (
        mock.patch.object(
            async_i,
            "_ownerless_respond_and_store",
            return_value=iter([confirmation]),
        ),
        mock.patch.object(threading, "Event", GrantingEvent),
    ):
        async_i.respond()
    out = capsys.readouterr().out
    assert "Interpreter produced this chunk:" in out
    assert "\n" in out
    assert "Server response complete." in out
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads[0]["type"] == "confirmation"
    assert "confirmation_id" in payloads[0]
    assert payloads[1] == complete_message
    assert payloads[2] == complete_message
    assert async_i.pending_confirmation is None


def test_direct_respond_confirmation_denied_when_approval_not_granted():
    """A confirmation whose approval wait returns unset cancels the turn."""
    async_i = AsyncInterpreter(offline=True)
    async_i.auto_run = False
    queue = mock.MagicMock()
    async_i.output_queue = queue
    confirmation = {
        "type": "confirmation",
        "role": "computer",
        "content": {"format": "python", "content": "print(1)"},
    }
    class DenyingEvent(threading.Event):
        def wait(self, timeout=None):
            return None

    with (
        mock.patch.object(
            async_i,
            "_ownerless_respond_and_store",
            return_value=iter([confirmation]),
        ),
        mock.patch.object(threading, "Event", DenyingEvent),
    ):
        async_i.respond()
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads[0]["type"] == "confirmation"
    assert payloads[1] == complete_message
    assert len(payloads) == 2
    assert async_i.pending_confirmation is None


def test_direct_respond_confirmation_cancelled_by_stream_change():
    """A lifecycle rotation at the confirmation lock cancels and settles the turn."""
    async_i = AsyncInterpreter(offline=True)
    async_i.auto_run = False
    lifecycle = object()
    async_i._conversation_lifecycle = lifecycle
    queue = mock.MagicMock()
    async_i.output_queue = queue
    state = {"armed": False}
    confirmation = {
        "type": "confirmation",
        "role": "computer",
        "content": {"format": "python", "content": "print(1)"},
    }

    def stream():
        state["armed"] = True
        yield confirmation

    def flip_lifecycle():
        if state["armed"]:
            async_i._conversation_lifecycle = object()

    async_i._conversation_lock = _CountingLock(2, flip_lifecycle)
    with mock.patch.object(
        async_i, "_ownerless_respond_and_store", return_value=stream()
    ):
        async_i.respond(conversation_lifecycle=lifecycle, output_queue=queue)
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads == [cancelled_message, complete_message]
    assert async_i.pending_confirmation is None


def test_direct_respond_prints_chunk_variants_when_print_and_debug_enabled(capsys):
    """Print/debug rendering handles code start/end, images, and ascii-ignored text."""
    async_i = AsyncInterpreter(offline=True)
    async_i.print = True
    async_i.debug = True
    queue = mock.MagicMock()
    async_i.output_queue = queue
    chunks = [
        {"type": "code", "format": "python", "start": True, "content": ""},
        {"type": "code", "format": "python", "end": True, "content": ""},
        {"type": "console", "format": "base64", "content": "..."},
        {"type": "message", "content": "héllo"},
    ]
    with mock.patch.object(
        async_i, "_ownerless_respond_and_store", return_value=iter(chunks)
    ):
        async_i.respond()
    out = capsys.readouterr().out
    assert "```python" in out
    assert "[An image was produced]" in out
    assert "hllo" in out
    assert "Server response complete." in out
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads == [*chunks, complete_message]


def test_direct_respond_exception_after_reset_settles_cancelled():
    """A provider exception after a stream reset settles cancelled instead of surfacing."""
    async_i = AsyncInterpreter(offline=True)
    lifecycle = object()
    async_i._conversation_lifecycle = lifecycle
    queue = mock.MagicMock()
    async_i.output_queue = queue

    def stale_stream():
        async_i._conversation_lifecycle = object()
        raise RuntimeError("stale boom")
        yield

    with mock.patch.object(
        async_i, "_ownerless_respond_and_store", return_value=stale_stream()
    ):
        async_i.respond()
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads == [cancelled_message, complete_message]


def test_direct_respond_final_failure_after_reset_settles_cancelled():
    """Exhausting retries after a silent reset settles cancelled instead of raising."""
    async_i = AsyncInterpreter(offline=True)
    lifecycle = object()
    async_i._conversation_lifecycle = lifecycle
    queue = mock.MagicMock()
    async_i.output_queue = queue
    attempts = {"n": 0}
    sleeps = {"n": 0}

    def empty_stream(*_args, **_kwargs):
        attempts["n"] += 1
        return iter(())

    def flip_on_last_sleep(_seconds):
        sleeps["n"] += 1
        if sleeps["n"] == 5:
            async_i._conversation_lifecycle = object()

    with (
        mock.patch.object(
            async_i, "_ownerless_respond_and_store", side_effect=empty_stream
        ),
        mock.patch(
            "interpreter.core.async_core.time.sleep",
            side_effect=flip_on_last_sleep,
        ),
    ):
        async_i.respond()
    assert attempts["n"] == 5
    assert sleeps["n"] == 5
    payloads = [call.args[0] for call in queue.sync_q.put.call_args_list]
    assert payloads == [cancelled_message, complete_message]


def test_websocket_sends_unsent_then_settles_reset_frames():
    """A reset during an unsent send makes the endpoint settle reset and emit terminal frames."""
    import json

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        queued = {"role": "server", "type": "message", "content": "queued"}
        async_i.unsent_messages.append(queued)
        payloads = []
        ws = None

        async def on_send(text):
            payloads.append(json.loads(text))
            if len(payloads) == 1:
                async_i._conversation_reset_serial += 1
            elif payloads[-1] == complete_message:
                ws.disconnect()

        ws = _FakeWebSocket(on_send=on_send)
        endpoint = _websocket_endpoint(async_i.server)
        await asyncio.wait_for(endpoint(ws), 2)
        return payloads, ws, list(async_i.unsent_messages)

    with mock.patch.dict(os.environ, {"INTERPRETER_REQUIRE_AUTH": "False"}):
        payloads, ws, unsent = asyncio.run(scenario())
    assert ws.accepted is True
    assert payloads == [{"role": "server", "type": "message", "content": "queued"}, cancelled_message, complete_message]
    assert unsent == [{"role": "server", "type": "message", "content": "queued"}]


def test_websocket_unsent_reset_skips_delivery_when_disconnected():
    """A reset after the client disconnects skips terminal-frame delivery."""
    import json

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        queued = {"role": "server", "type": "message", "content": "queued"}
        async_i.unsent_messages.append(queued)
        payloads = []
        ws = None

        async def on_send(text):
            payloads.append(json.loads(text))
            async_i._conversation_reset_serial += 1
            ws.disconnect()

        ws = _FakeWebSocket(on_send=on_send)
        endpoint = _websocket_endpoint(async_i.server)
        await asyncio.wait_for(endpoint(ws), 2)
        return payloads, list(async_i.unsent_messages)

    with mock.patch.dict(os.environ, {"INTERPRETER_REQUIRE_AUTH": "False"}):
        payloads, unsent = asyncio.run(scenario())
    assert payloads == [{"role": "server", "type": "message", "content": "queued"}]
    assert unsent == [{"role": "server", "type": "message", "content": "queued"}]


def test_websocket_stale_queue_sentinel_delivers_terminal_frames():
    """A detached output queue sentinel makes the endpoint deliver reset frames."""
    import json

    async def scenario():
        async_i = AsyncInterpreter(offline=True)

        class AsyncQueue:
            async def get(self):
                async_i.output_queue = SimpleNamespace()
                return {"role": "server", "type": "message", "content": "stale"}

        class Queue:
            async_q = AsyncQueue()

        async_i.output_queue = Queue()
        payloads = []
        ws = None

        async def on_send(text):
            payload = json.loads(text)
            payloads.append(payload)
            if payload == complete_message:
                ws.disconnect()

        ws = _FakeWebSocket(on_send=on_send)
        endpoint = _websocket_endpoint(async_i.server)
        await asyncio.wait_for(endpoint(ws), 2)
        return payloads

    with mock.patch.dict(os.environ, {"INTERPRETER_REQUIRE_AUTH": "False"}):
        payloads = asyncio.run(scenario())
    assert payloads == [cancelled_message, complete_message]


def test_websocket_reset_replaces_source_queue_during_settlement():
    """A source queue replaced while settling a reset discards the fetched frame."""
    import json

    async def scenario():
        async_i = AsyncInterpreter(offline=True)

        class AsyncQueue:
            async def get(self):
                async_i._conversation_reset_serial += 1
                return {"role": "server", "type": "message", "content": "old"}

        class Queue:
            async_q = AsyncQueue()

        async_i.output_queue = Queue()
        payloads = []
        ws = None

        async def on_send(text):
            payload = json.loads(text)
            payloads.append(payload)
            if payload == complete_message:
                async_i.output_queue = SimpleNamespace()
                ws.disconnect()

        ws = _FakeWebSocket(on_send=on_send)
        endpoint = _websocket_endpoint(async_i.server)
        await asyncio.wait_for(endpoint(ws), 2)
        return payloads

    with mock.patch.dict(os.environ, {"INTERPRETER_REQUIRE_AUTH": "False"}):
        payloads = asyncio.run(scenario())
    assert payloads == [cancelled_message, complete_message]


def test_websocket_inner_exception_parks_error_via_helper():
    """An inner output exception is parked with the interpreter's park helper."""

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        ws = _FakeWebSocket()

        async def failing_output(**_kwargs):
            ws.disconnect()
            raise RuntimeError("output boom")

        async_i._output_with_channel = failing_output
        endpoint = _websocket_endpoint(async_i.server)
        await asyncio.wait_for(endpoint(ws), 2)
        return list(async_i.unsent_messages)

    unsent = asyncio.run(scenario())
    assert len(unsent) == 2
    assert "output boom" in unsent[0]["content"]
    assert unsent[1] == complete_message


def test_websocket_inner_exception_parks_error_without_helper():
    """Without a callable park helper an inner failure still appends unsent messages."""

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        async_i._park_unsent_output = None
        ws = _FakeWebSocket()

        async def failing_output(**_kwargs):
            ws.disconnect()
            raise RuntimeError("fallback boom")

        async_i._output_with_channel = failing_output
        endpoint = _websocket_endpoint(async_i.server)
        await asyncio.wait_for(endpoint(ws), 2)
        return list(async_i.unsent_messages)

    unsent = asyncio.run(scenario())
    assert len(unsent) == 2
    assert "fallback boom" in unsent[0]["content"]
    assert unsent[1] == complete_message


def test_websocket_outer_exception_parks_error_via_helper():
    """An outer endpoint failure parks error and complete messages via the helper."""

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        ws = _FakeWebSocket()
        endpoint = _websocket_endpoint(async_i.server)
        with mock.patch(
            "interpreter.core.async_core.asyncio.wait",
            side_effect=RuntimeError("wait failed"),
        ):
            await asyncio.wait_for(endpoint(ws), 2)
        return list(async_i.unsent_messages)

    unsent = asyncio.run(scenario())
    assert len(unsent) == 2
    assert "wait failed" in unsent[0]["content"]
    assert unsent[1] == complete_message


def test_websocket_outer_exception_parks_error_without_helper():
    """Without a park helper an outer endpoint failure appends unsent messages directly."""

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        async_i._park_unsent_output = None
        ws = _FakeWebSocket()
        endpoint = _websocket_endpoint(async_i.server)
        with mock.patch(
            "interpreter.core.async_core.asyncio.wait",
            side_effect=RuntimeError("outer failed"),
        ):
            await asyncio.wait_for(endpoint(ws), 2)
        return list(async_i.unsent_messages)

    unsent = asyncio.run(scenario())
    assert len(unsent) == 2
    assert "outer failed" in unsent[0]["content"]
    assert unsent[1] == complete_message


def test_direct_respond_returns_when_stop_event_set_after_chunk():
    """A stop requested before processing a chunk cancels the respond iterator."""
    async_i = AsyncInterpreter(offline=True)
    queue = mock.MagicMock()
    async_i.output_queue = queue
    chunk = {"role": "assistant", "type": "message", "content": "ignored"}
    async_i.stop_event.set()
    with mock.patch.object(
        async_i, "_ownerless_respond_and_store", return_value=iter([chunk])
    ):
        async_i.respond()
    queue.sync_q.put.assert_not_called()


def test_websocket_delivers_and_pops_unsent_message():
    """A successfully delivered unsent message is popped after settlement check."""
    import json

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        queued = {"role": "server", "type": "message", "content": "queued"}
        async_i.unsent_messages.append(queued)
        payloads = []
        ws = None

        async def on_send(text):
            payloads.append(json.loads(text))
            ws.disconnect()

        ws = _FakeWebSocket(on_send=on_send)
        endpoint = _websocket_endpoint(async_i.server)
        await asyncio.wait_for(endpoint(ws), 2)
        return payloads, list(async_i.unsent_messages)

    with mock.patch.dict(os.environ, {"INTERPRETER_REQUIRE_AUTH": "False"}):
        payloads, unsent = asyncio.run(scenario())
    assert payloads == [{"role": "server", "type": "message", "content": "queued"}]
    assert unsent == []


def test_websocket_fallback_park_rejects_frame_from_detached_queue():
    """The non-callable park fallback drops a failed frame whose source queue detached."""
    import json

    async def no_sleep(_seconds):
        return None

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        async_i._park_unsent_output = None
        initial_queue = None
        replacement_queue = None
        payloads = []
        ws = None
        attempts = {"n": 0}

        class ReplacementAsyncQueue:
            async def get(self):
                ws.disconnect()
                return {"role": "server", "type": "message", "content": "after"}

        class ReplacementQueue:
            async_q = ReplacementAsyncQueue()

        class InitialAsyncQueue:
            async def get(self):
                return {"role": "server", "type": "message", "content": "first"}

        class InitialQueue:
            async_q = InitialAsyncQueue()

        initial_queue = InitialQueue()
        replacement_queue = ReplacementQueue()
        async_i.output_queue = initial_queue

        async def on_send(text):
            payloads.append(json.loads(text))
            attempts["n"] += 1
            if async_i.output_queue is initial_queue:
                async_i.output_queue = replacement_queue
            raise RuntimeError("send failed")

        ws = _FakeWebSocket(on_send=on_send)
        endpoint = _websocket_endpoint(async_i.server)
        with (
            mock.patch("interpreter.core.async_core.asyncio.sleep", new=no_sleep),
            mock.patch("interpreter.core.async_core.traceback.print_exc"),
            mock.patch("builtins.print"),
        ):
            await asyncio.wait_for(endpoint(ws), 2)
        return payloads, list(async_i.unsent_messages), attempts["n"]

    with mock.patch.dict(os.environ, {"INTERPRETER_REQUIRE_AUTH": "False"}):
        payloads, unsent, attempts = asyncio.run(scenario())
    assert attempts == 1
    assert payloads == [
        {"role": "server", "type": "message", "content": "first"}
    ]
    assert unsent == [{"role": "server", "type": "message", "content": "after"}]


def test_websocket_reset_retries_cancelled_frame_after_send_failures():
    """Failed cancelled-frame deliveries retry until one succeeds before disconnect."""
    import json

    async def no_sleep(_seconds):
        return None

    async def scenario():
        async_i = AsyncInterpreter(offline=True)
        queued = {"role": "server", "type": "message", "content": "queued"}
        async_i.unsent_messages.append(queued)
        payloads = []
        ws = None
        cancelled_attempts = {"n": 0}

        async def on_send(text):
            payload = json.loads(text)
            payloads.append(payload)
            if payload == queued:
                async_i._conversation_reset_serial += 1
            elif payload == cancelled_message:
                cancelled_attempts["n"] += 1
                if cancelled_attempts["n"] < 21:
                    raise RuntimeError("cancelled send failed")
                ws.disconnect()

        ws = _FakeWebSocket(on_send=on_send)
        endpoint = _websocket_endpoint(async_i.server)
        with (
            mock.patch("interpreter.core.async_core.asyncio.sleep", new=no_sleep),
            mock.patch("interpreter.core.async_core.traceback.print_exc"),
            mock.patch("builtins.print"),
        ):
            await asyncio.wait_for(endpoint(ws), 2)
        return payloads, cancelled_attempts["n"]

    with mock.patch.dict(os.environ, {"INTERPRETER_REQUIRE_AUTH": "False"}):
        payloads, cancelled_attempts = asyncio.run(scenario())
    assert cancelled_attempts == 21
    assert payloads[0] == {"role": "server", "type": "message", "content": "queued"}
    assert payloads[-1] == cancelled_message
    assert complete_message not in payloads


def test_direct_respond_returns_when_stop_set_during_chunk_copy():
    """A stop raised while copying a chunk is observed before output is sent."""
    async_i = AsyncInterpreter(offline=True)
    queue = mock.MagicMock()
    async_i.output_queue = queue

    class Chunk(dict):
        def copy(self):
            async_i.stop_event.set()
            return super().copy()

    chunk = Chunk({"role": "assistant", "type": "message", "content": "ignored"})
    with mock.patch.object(
        async_i, "_ownerless_respond_and_store", return_value=iter([chunk])
    ):
        async_i.respond()
    queue.sync_q.put.assert_not_called()


def test_websocket_top_of_loop_settles_reset_after_continue():
    """A reset observed at the top of the outer send loop continues and settles frames."""
    import json

    async def scenario():
        async_i = AsyncInterpreter(offline=True)

        class AsyncQueue:
            async def get(self):
                async_i._conversation_reset_serial += 1
                return {"role": "server", "type": "message", "content": "old"}

        class Queue:
            async_q = AsyncQueue()

        async_i.output_queue = Queue()
        payloads = []
        rounds = {"n": 0}
        ws = None

        async def on_send(text):
            payload = json.loads(text)
            payloads.append(payload)
            if payload == complete_message:
                rounds["n"] += 1
                if rounds["n"] == 1:
                    async_i.output_queue = SimpleNamespace()

                    def trigger():
                        ws.on_state_read = None
                        async_i._conversation_reset_serial += 1

                    ws.on_state_read = trigger
                else:
                    ws.disconnect()

        ws = _FakeWebSocket(on_send=on_send)
        endpoint = _websocket_endpoint(async_i.server)
        await asyncio.wait_for(endpoint(ws), 2)
        return payloads

    with mock.patch.dict(os.environ, {"INTERPRETER_REQUIRE_AUTH": "False"}):
        payloads = asyncio.run(scenario())
    assert payloads == [
        cancelled_message,
        complete_message,
        cancelled_message,
        complete_message,
    ]


def test_websocket_sends_bytes_output():
    """A bytes output frame is sent over the websocket's bytes channel."""
    async def scenario():
        async_i = AsyncInterpreter(offline=True)

        class AsyncQueue:
            async def get(self):
                return b"binary"

        class Queue:
            async_q = AsyncQueue()

        async_i.output_queue = Queue()
        ws = None

        async def on_send(data):
            if isinstance(data, bytes):
                ws.disconnect()

        ws = _FakeWebSocket(on_send=on_send)
        endpoint = _websocket_endpoint(async_i.server)
        await asyncio.wait_for(endpoint(ws), 2)
        return ws.sent

    with mock.patch.dict(os.environ, {"INTERPRETER_REQUIRE_AUTH": "False"}):
        sent = asyncio.run(scenario())
    assert sent == [b"binary"]


def test_wake_detached_output_queue_accepts_none():
    """Waking an absent detached queue is a no-op."""
    AsyncInterpreter._wake_detached_output_queue(None)


def test_reset_hook_swallows_close_failure_while_propagating_interrupt():
    """A cleanup failure during an interrupted reset must not mask the original error."""
    async_i = AsyncInterpreter(offline=True)
    old_queue = object()
    async_i.output_queue = old_queue
    close = mock.Mock(side_effect=RuntimeError("close failed"))
    async_i._wake_detached_output_queue = mock.Mock(
        side_effect=RuntimeError("wake failed")
    )
    async_i._close_detached_output_queue = close

    with pytest.raises(RuntimeError, match="wake failed"):
        async_i._conversation_reset_locked(None)

    close.assert_called_once_with(old_queue)
    assert async_i.output_queue is not old_queue
