import asyncio
import inspect
import os
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
from unittest import mock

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
