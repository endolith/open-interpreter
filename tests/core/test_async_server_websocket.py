"""Tests for the async server WebSocket endpoint and authentication layer.

The browser-facing WebSocket interface (websocket_endpoint/receive_input/
send_output) and the HTTP auth middleware (validate_api_key) are how external
clients actually talk to Open Interpreter, so a regression here breaks every
frontend integration at once. These tests exercise the full flow end-to-end
through TestClient.websocket_connect.
"""

import asyncio
import json
import threading
import time
from unittest import mock

import pytest
import janus
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from interpreter.core.async_core import AsyncInterpreter, Server, authenticate_function


async def _hang_output():
    """Stub for interpreter.output() that parks forever without spinning.

    send_output() polls output() continuously once connected; a stub that
    returns immediately would busy-loop and race the assertions below.
    asyncio.sleep keeps the task cancellable, so gather() unwinds cleanly
    when the test client disconnects.
    """
    await asyncio.sleep(3600)


@pytest.fixture
def interpreter():
    """A fresh AsyncInterpreter for the websocket flow tests."""
    return AsyncInterpreter()


@pytest.fixture
def client(interpreter, monkeypatch):
    """A TestClient bound to the interpreter's server app with auth open."""
    monkeypatch.delenv("INTERPRETER_API_KEY", raising=False)
    return TestClient(Server(interpreter).app)


@pytest.fixture
def ws_pair(client, interpreter):
    """(client, interpreter, input-mock) with output emission parked."""
    interpreter.output = _hang_output
    interpreter.require_acknowledge = False
    inp = mock.AsyncMock()
    interpreter.input = inp
    return client, interpreter, inp


def _handshake(ws):
    """Complete the mandatory auth exchange for a server with no API key set."""
    ws.send_text(json.dumps({"auth": "not-checked-without-api-key"}))
    assert ws.receive_json() == {"auth": True}


def test_heartbeat_bypasses_api_key_auth(monkeypatch, interpreter):
    """With an API key configured, /heartbeat must stay reachable without a key."""
    monkeypatch.setenv("INTERPRETER_API_KEY", "secret")
    client = TestClient(Server(interpreter).app)
    response = client.get("/heartbeat")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_requests_without_key_allowed_when_no_api_key_configured(monkeypatch, client):
    """No INTERPRETER_API_KEY means open access: requests pass with any/no header."""
    monkeypatch.delenv("INTERPRETER_API_KEY", raising=False)
    response = client.get("/settings/auto_run")
    assert response.status_code == 200


def test_missing_api_key_header_rejected(monkeypatch, client):
    """When INTERPRETER_API_KEY is set, requests without X-API-KEY get 403."""
    monkeypatch.setenv("INTERPRETER_API_KEY", "secret")
    response = client.get("/settings/auto_run")
    assert response.status_code == 403
    assert response.json() == {"detail": "Authentication failed"}


def test_wrong_api_key_rejected(monkeypatch, client):
    """A non-matching X-API-KEY value is rejected with 403."""
    monkeypatch.setenv("INTERPRETER_API_KEY", "secret")
    response = client.get("/settings/auto_run", headers={"X-API-KEY": "wrong"})
    assert response.status_code == 403


def test_correct_api_key_accepted(monkeypatch, client):
    """The matching X-API-KEY grants normal access to protected routes."""
    monkeypatch.setenv("INTERPRETER_API_KEY", "secret")
    response = client.get("/settings/auto_run", headers={"X-API-KEY": "secret"})
    assert response.status_code == 200


def test_authenticate_function_open_when_no_key(monkeypatch):
    """Without INTERPRETER_API_KEY, authenticate_function accepts everything."""
    monkeypatch.delenv("INTERPRETER_API_KEY", raising=False)
    assert authenticate_function(None) is True
    assert authenticate_function("anything") is True


def test_authenticate_function_requires_exact_match(monkeypatch):
    """With INTERPRETER_API_KEY set, only an equal string authenticates."""
    monkeypatch.setenv("INTERPRETER_API_KEY", "secret")
    assert authenticate_function("secret") is True
    assert authenticate_function("Secret") is False
    assert authenticate_function(None) is False


def test_host_and_port_setters_rebuild_uvicorn_server():
    """Assigning host/port updates uvicorn's config with a fresh server object.

    The setters intentionally recreate self.uvicorn_server so changes made
    after __init__ are picked up by run(); document that contract.
    """
    server = Server(AsyncInterpreter())
    old = server.uvicorn_server
    server.host = "127.0.0.3"
    assert server.host == "127.0.0.3"
    assert server.uvicorn_server is not old
    old = server.uvicorn_server
    server.port = 6001
    assert server.port == 6001
    assert server.uvicorn_server is not old


def test_foreign_origin_rejected_before_accept(client):
    """Browser origins off localhost are refused with policy code 1008."""
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with client.websocket_connect("/", headers={"Origin": "http://evil.example"}):
            pass  # pragma: no cover - connection should be refused
    assert excinfo.value.code == 1008
    assert excinfo.value.reason == "Origin not allowed"


def test_correct_auth_receives_confirmation(ws_pair):
    """The socket echoes {\"auth\": True} after an accepted credential."""
    client, _, _ = ws_pair
    with client.websocket_connect("/") as ws:
        _handshake(ws)


def test_wrong_credential_reports_failure_then_can_retry(ws_pair, monkeypatch):
    """Bad credentials yield {\"auth\": False}; a later good one still works."""
    client, _, _ = ws_pair
    monkeypatch.setenv("INTERPRETER_API_KEY", "secret")
    with client.websocket_connect("/") as ws:
        ws.send_text(json.dumps({"auth": "bad"}))
        assert ws.receive_json() == {"auth": False}
        ws.send_text(json.dumps({"auth": "secret"}))
        assert ws.receive_json() == {"auth": True}


def test_payload_before_authentication_is_discarded_not_processed(ws_pair):
    """LMC chunks sent pre-auth are swallowed (no input()), answered auth:False.

    KNOWN BUG-ish: payloads silently disappear instead of being queued until
    auth completes; clients unaware of the handshake lose their first message.
    Documenting current behavior.
    """
    client, _, inp = ws_pair
    with client.websocket_connect("/") as ws:
        ws.send_text(json.dumps({"role": "user", "start": True}))
        assert ws.receive_json() == {"auth": False}
    assert inp.await_count == 0


@pytest.mark.xfail(
    reason="#249: pre-auth payloads are dropped instead of queued",
    strict=True,
    raises=AssertionError,
)
def test_payload_before_authentication_is_queued_then_delivered(ws_pair):
    """xfail for #249: a pre-auth payload must reach input() after the handshake.

    Today the frame is answered {"auth": False} and then silently lost (see the
    discard pin above), so the client loses its first message whenever it races
    the handshake. The intended behavior is to hold the raw frame and deliver
    it once authentication completes.

    Pinned as xfail: it passes the day #249 is fixed.
    """
    client, _, inp = ws_pair
    with client.websocket_connect("/") as ws:
        ws.send_text(json.dumps({"role": "user", "start": True}))
        assert ws.receive_json() == {"auth": False}
        _handshake(ws)
    inp.assert_awaited_once_with({"role": "user", "start": True})


def test_payload_before_authentication_never_delivered_without_auth(ws_pair):
    """Queued pre-auth payloads die with the connection if auth never completes.

    No handshake means no delivery, under either behavior: today the frame is
    dropped outright, and after #249 it is held but the queue is discarded on
    disconnect. Either way input() is never reached.
    """
    client, _, inp = ws_pair
    with client.websocket_connect("/") as ws:
        ws.send_text(json.dumps({"role": "user", "start": True}))
        assert ws.receive_json() == {"auth": False}
    assert inp.await_count == 0


@pytest.mark.xfail(
    reason="#249: pre-auth binary frames are dropped instead of queued",
    strict=True,
    raises=AssertionError,
)
def test_binary_payload_before_authentication_is_queued_then_delivered(ws_pair):
    """xfail for #249: a pre-auth binary frame must reach input() raw post-auth.

    Same queue-then-deliver contract as the text payload above, except bytes
    frames bypass JSON parsing and arrive unchanged — mirroring how
    authenticated binary frames are already handled.

    Pinned as xfail: it passes the day #249 is fixed.
    """
    client, _, inp = ws_pair
    with client.websocket_connect("/") as ws:
        ws.send_bytes(b"\x00\x01binary")
        assert ws.receive_json() == {"auth": False}
        _handshake(ws)
    inp.assert_awaited_once_with(b"\x00\x01binary")


@pytest.mark.xfail(
    reason="#249: pre-auth frames are dropped, so nothing survives to be filtered",
    strict=True,
    raises=AssertionError,
)
def test_failed_auth_attempt_is_never_queued(ws_pair, monkeypatch):
    """xfail for #249: a rejected credential is answered, never queued.

    Auth attempts must not enter the pending queue: replaying one post-handshake
    would feed {"auth": ...} to input(). After a later successful handshake only
    the real payload may arrive. Today nothing survives at all (everything is
    dropped), so the final assertion fails alongside the queue tests above.

    Pinned as xfail: it passes the day #249 is fixed.
    """
    client, _, inp = ws_pair
    monkeypatch.setenv("INTERPRETER_API_KEY", "secret")
    with client.websocket_connect("/") as ws:
        ws.send_text(json.dumps({"auth": "bad"}))
        assert ws.receive_json() == {"auth": False}
        ws.send_text(json.dumps({"role": "user", "start": True}))
        assert ws.receive_json() == {"auth": False}
        ws.send_text(json.dumps({"auth": "secret"}))
        assert ws.receive_json() == {"auth": True}
    inp.assert_awaited_once_with({"role": "user", "start": True})


def test_authenticated_chunk_forwarded_parsed(ws_pair):
    """After the handshake, an LMC chunk reaches input() as the parsed dict."""
    client, _, inp = ws_pair
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        ws.send_text(json.dumps({"role": "user", "start": True}))
    inp.assert_awaited_once_with({"role": "user", "start": True})


def test_binary_frame_forwarded_raw(ws_pair):
    """Bytes frames bypass JSON parsing and reach input() unchanged."""
    client, _, inp = ws_pair
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        ws.send_bytes(b"\x00\x01binary")
    inp.assert_awaited_once_with(b"\x00\x01binary")


def test_acknowledgement_recorded_and_not_forwarded(
    ws_pair, monkeypatch
):
    """require_acknowledge turns {\"ack\": id} frames into receipt bookkeeping.

    They must be recorded in acknowledged_outputs and never reach input().
    """
    client, interp, inp = ws_pair
    interp.require_acknowledge = True
    interp.acknowledged_outputs.clear()
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        ws.send_text(json.dumps({"ack": "msg-id-1"}))
    assert interp.acknowledged_outputs == ["msg-id-1"]
    assert inp.await_count == 0


def test_invalid_json_after_handshake_emits_server_error(ws_pair):
    """Garbage text frames produce a server error chunk + complete marker.

    The receive_input except branch formats the traceback and pushes both an
    error message and complete_message back over the socket while connected.
    """
    client, _, inp = ws_pair
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        ws.send_text("{not valid json!!")
        error = ws.receive_json()
        done = ws.receive_json()
    assert error["type"] == "error"
    assert error["role"] == "server"
    assert "JSONDecodeError" in error["content"]
    assert done == {"role": "server", "type": "status", "content": "complete"}
    assert inp.await_count == 0


def _emit(interpreter, *messages):
    """Replace output() so it yields `messages` then parks, in order.

    Returns a gate the test opens after the handshake. Emission has to be held
    back until then: send_output is gathered alongside receive_input, so a stub
    that produced immediately would deliver its payload *before* the auth reply,
    and every assertion downstream would be reading the wrong frame.

    The gate polls with a sleep rather than blocking, so the task stays
    cancellable and the client can still disconnect.
    """
    pending = list(messages)
    gate = {"open": False}

    async def output():
        while not gate["open"]:
            await asyncio.sleep(0.001)
        if pending:
            return pending.pop(0)
        await asyncio.sleep(3600)

    interpreter.output = output
    return gate


def test_output_reaches_a_connected_client(ws_pair):
    """The send side delivers interpreter output to an authenticated socket.

    The receive side is covered elsewhere; this is the other half of the same
    endpoint, and without it a chat turn produces nothing on the client no matter
    how correctly the input was parsed.
    """
    client, interp, _ = ws_pair
    gate = _emit(interp, {"role": "assistant", "type": "message", "content": "hello"})

    with client.websocket_connect("/") as ws:
        _handshake(ws)
        gate["open"] = True
        got = ws.receive_json()

    assert got == {"role": "assistant", "type": "message", "content": "hello"}


def test_bytes_output_is_sent_as_a_binary_frame(ws_pair):
    """A bytes output is framed with send_bytes, not JSON-encoded.

    Binary payloads (screenshots, audio) would otherwise be serialised as a
    string of escaped characters and arrive corrupt.
    """
    client, interp, _ = ws_pair
    gate = _emit(interp, b"\x89PNG\r\n\x1a\nrawbytes")

    with client.websocket_connect("/") as ws:
        _handshake(ws)
        gate["open"] = True
        got = ws.receive_bytes()

    assert got == b"\x89PNG\r\n\x1a\nrawbytes"


def test_acknowledged_output_gets_an_id_and_waits_for_the_ack(ws_pair):
    """With require_acknowledge on, the server assigns an id and withholds delivery.

    The client is expected to echo `{"ack": id}`; nothing is delivered until it
    does. Both halves matter — the id has to be attached to the payload, and the
    ack has to be what releases it.
    """
    client, interp, _ = ws_pair
    interp.require_acknowledge = True
    interp.acknowledged_outputs.clear()
    gate = _emit(interp, {"role": "assistant", "type": "message", "content": "hi"})

    # The list is instrumented so a removal is *observable*. Polling for
    # emptiness is not enough: the list is empty before the ack is recorded, so a
    # naive poll passes immediately whether or not the ack was ever processed —
    # and, as CodeRabbit pointed out, whether or not the removal ever ran.
    removals = []
    real_list = interp.acknowledged_outputs

    class RecordingList(list):
        def remove(self, value, *args, **kwargs):
            removals.append(value)
            return super().remove(value, *args, **kwargs)

    interp.acknowledged_outputs = RecordingList(real_list)

    with client.websocket_connect("/") as ws:
        _handshake(ws)
        gate["open"] = True
        payload = ws.receive_json()
        assert payload["id"], "an un-acked output must be given an id"

        ws.send_text(json.dumps({"ack": payload["id"]}))

        # Wait for the removal rather than asserting instantly. Sending the ack
        # only records the id; `send_message` notices it on its next pass through
        # a 0.1ms poll loop and removes it. Asserting the moment the ack is
        # written races that and loses on a loaded runner — it passed locally
        # every time and failed on both CI versions. Exiting the socket first is
        # worse: that cancels the task before it can observe the ack at all.
        for _ in range(150):
            if removals:
                break
            time.sleep(0.02)

    assert payload["id"] in removals, (
        f"the acknowledged id should be consumed by send_message; removals={removals}"
    )
    assert interp.acknowledged_outputs == [], (
        "a satisfied ack is consumed, not retained"
    )




def test_an_unacknowledged_output_is_queued_for_retry(ws_pair):
    """An output the client never acks is kept, not dropped.

    send_message gives up after its wait window and reports failure, and
    send_output then parks the message in `unsent_messages` to be retried. If it
    were discarded instead, a slow or briefly-disconnected client would silently
    lose assistant output — which is exactly the case acknowledgement exists to
    protect.
    """
    client, interp, _ = ws_pair
    interp.require_acknowledge = True
    interp.acknowledged_outputs.clear()
    interp.unsent_messages.clear()
    gate = _emit(interp, {"role": "assistant", "type": "message", "content": "unacked"})

    with client.websocket_connect("/") as ws:
        _handshake(ws)
        gate["open"] = True
        ws.receive_json()  # receive it; deliberately never ack

        # Poll while still connected. Closing the socket cancels the background
        # task, and send_message has a ~10ms ack window to elapse first, so
        # asserting after the `with` block observes a cancelled coroutine that
        # never reached its append.
        for _ in range(100):
            if interp.unsent_messages:
                break
            time.sleep(0.02)

    assert any(
        isinstance(m, dict) and m.get("content") == "unacked"
        for m in interp.unsent_messages
    ), f"expected the unacked output to be retained, got {interp.unsent_messages}"


def test_unacked_fresh_output_survives_disconnect(ws_pair, monkeypatch):
    """A disconnect during acknowledgement parks the in-flight output (#349).

    send_message() waits for an ack after putting bytes on the wire. If the
    client goes away mid-wait, the endpoint cancels send_task; CancelledError
    bypasses the `except Exception` handler, and a fresh output (never
    queued) would be lost to the reconnect. It must land in unsent_messages.
    The ack-wait tick is gated so the disconnect deterministically lands
    inside the acknowledgement window instead of racing its ~10ms budget.
    """
    import asyncio as asyncio_mod

    client, interp, _ = ws_pair
    interp.require_acknowledge = True
    calls = 0

    async def _output():
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"role": "assistant", "content": "hello"}
        await asyncio_mod.sleep(3600)

    interp.output = _output
    gate = asyncio_mod.Event()
    real_sleep = asyncio_mod.sleep

    async def _gated_sleep(delay):
        if delay == 0.0001:
            await gate.wait()
        else:
            await real_sleep(delay)

    monkeypatch.setattr(asyncio_mod, "sleep", _gated_sleep)
    with client.websocket_connect("/") as ws:
        # The auth reply and the immediate output race (separate tasks), so
        # accept either arrival order instead of the strict _handshake().
        ws.send_text(json.dumps({"auth": "not-checked-without-api-key"}))
        first = ws.receive_json()
        second = ws.receive_json()
        assert {"auth": True} in (first, second)
        other = second if first == {"auth": True} else first
        assert other["content"] == "hello"
    assert any(
        m.get("content") == "hello" for m in interp.unsent_messages
    ), "unacknowledged fresh output must be parked for the next connection"


def test_cancel_after_override_consumes_output_parks_completed_frame(
    ws_pair, monkeypatch
):
    """A disconnect-cancelled sender keeps the frame its completed override read consumed."""
    client, interp, _ = ws_pair
    delattr(interp, "output")
    frame = {"role": "assistant", "type": "message", "content": "consumed"}

    class SubclassOutputInterpreter(AsyncInterpreter):
        async def output(self):
            return await super().output()

    interp.__class__ = SubclassOutputInterpreter
    import interpreter.core.async_core as async_core

    real_wait = async_core.asyncio.wait
    parked_in_wait = threading.Event()

    async def wait_after_task_completes(tasks, *args, **kwargs):
        if len(tasks) == 1 and kwargs.get("timeout") == 0.05:
            while not all(task.done() for task in tasks):
                await real_wait(tasks, timeout=0.05)
            parked_in_wait.set()
            await asyncio.sleep(3600)
        return await real_wait(tasks, *args, **kwargs)

    class AsyncioProxy:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        def wait(self, tasks, *args, **kwargs):
            return wait_after_task_completes(tasks, *args, **kwargs)

    monkeypatch.setattr(async_core, "asyncio", AsyncioProxy())
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        deadline = time.time() + 5
        while interp.output_queue is None and time.time() < deadline:
            time.sleep(0.01)
        assert interp.output_queue is not None
        interp.output_queue.sync_q.put(frame)
        deadline = time.time() + 5
        while not parked_in_wait.is_set() and time.time() < deadline:
            time.sleep(0.01)
        assert parked_in_wait.is_set()
    assert frame in interp.unsent_messages


def test_cancel_during_reset_settlement_parks_successor_frame(ws_pair, monkeypatch):
    """A successor frame consumed by an override survives cancellation during reset settlement."""
    import asyncio as asyncio_mod

    client, interp, _ = ws_pair
    interp.require_acknowledge = True
    interp.computer.terminate = mock.Mock()
    delattr(interp, "output")
    fresh = {
        "role": "assistant",
        "type": "message",
        "content": "fresh successor",
    }
    consumed = threading.Event()

    class SubclassOutputInterpreter(AsyncInterpreter):
        async def output(self):
            frame = await super().output()
            if frame is fresh:
                consumed.set()
            return frame

    interp.__class__ = SubclassOutputInterpreter
    ack_gate = asyncio_mod.Event()
    ack_wait = threading.Event()
    poll_entered = threading.Event()
    allow_poll = threading.Event()
    real_wait = asyncio_mod.wait
    real_sleep = asyncio_mod.sleep

    async def gated_sleep(delay):
        if delay == 0.0001:
            ack_wait.set()
            await ack_gate.wait()
        else:
            await real_sleep(delay)

    async def wait_after_consumption(tasks, *args, **kwargs):
        if len(tasks) == 1 and kwargs.get("timeout") == 0.05:
            if not poll_entered.is_set():
                poll_entered.set()
                while not allow_poll.is_set():
                    await asyncio_mod.sleep(0.01)
        return await real_wait(tasks, *args, **kwargs)

    class AsyncioProxy:
        def __getattr__(self, name):
            return getattr(asyncio_mod, name)

        def wait(self, tasks, *args, **kwargs):
            return wait_after_consumption(tasks, *args, **kwargs)

    import interpreter.core.async_core as async_core

    monkeypatch.setattr(async_core, "asyncio", AsyncioProxy())
    monkeypatch.setattr(asyncio_mod, "sleep", gated_sleep)
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        deadline = time.time() + 5
        while interp.output_queue is None and time.time() < deadline:
            time.sleep(0.01)
        assert interp.output_queue is not None
        assert poll_entered.wait(5)

        interp.reset()
        interp.output_queue.sync_q.put(fresh)
        assert consumed.wait(5)
        allow_poll.set()
        assert ack_wait.wait(5)

    assert fresh in interp.unsent_messages


def test_subclass_output_override_bypasses_channel_internal(ws_pair):
    """An AsyncInterpreter subclass output override is awaited instead of bypassed."""
    client, interp, _ = ws_pair

    calls = 0

    class SubclassOutputInterpreter(AsyncInterpreter):
        async def output(self):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"role": "assistant", "content": "subclass"}
            await asyncio.sleep(3600)

    del interp.output
    interp.__class__ = SubclassOutputInterpreter
    interp._output_with_channel = mock.AsyncMock(
        side_effect=AssertionError("channel internal bypassed subclass output")
    )
    with client.websocket_connect("/") as ws:
        ws.send_text(json.dumps({"auth": "not-checked-without-api-key"}))
        messages = [ws.receive_json(), ws.receive_json()]
        assert {"auth": True} in messages
        assert any(message.get("content") == "subclass" for message in messages)


def test_overlapping_output_overrides_keep_source_metadata_local(ws_pair):
    """Concurrent override reads must not mistake each other's frame for a reset."""
    client, interp, _ = ws_pair
    del interp.output
    release_reads = threading.Event()
    readers = 0
    frame = {"role": "assistant", "type": "message", "content": "shared frame"}

    class SubclassOutputInterpreter(AsyncInterpreter):
        async def output(self):
            nonlocal readers
            readers += 1
            while not release_reads.is_set():
                await asyncio.sleep(0.01)
            return dict(frame)

    interp.__class__ = SubclassOutputInterpreter
    with client.websocket_connect("/") as first_ws, client.websocket_connect(
        "/"
    ) as second_ws:
        _handshake(first_ws)
        _handshake(second_ws)
        deadline = time.monotonic() + 5
        while readers < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert readers == 2
        release_reads.set()
        assert first_ws.receive_json() == frame
        assert second_ws.receive_json() == frame


def test_reset_during_output_retrieval_drops_stale_channel_frame(ws_pair):
    """Output obtained before a channel switch is not delivered after the reset."""
    client, interp, _ = ws_pair
    stale_queue = object()
    fresh_queue = janus.Queue()
    interp.output_queue = stale_queue
    calls = 0

    async def output_with_channel(settled_reset_serial=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            interp.output_queue = fresh_queue
            return (
                {"role": "assistant", "type": "message", "content": "stale"},
                stale_queue,
            )
        if calls == 2:
            return (
                {"role": "assistant", "type": "message", "content": "fresh"},
                fresh_queue,
            )
        await asyncio.sleep(3600)

    # The ws_pair fixture installs instance output(); remove it so send_output
    # takes the channel-aware branch that preserves the retrieved queue.
    delattr(interp, "output")
    interp._output_with_channel = output_with_channel
    with client.websocket_connect("/") as ws:
        ws.send_text(json.dumps({"auth": "not-checked-without-api-key"}))
        first = ws.receive_json()
        second = ws.receive_json()
        messages = [first, second]
        assert {"auth": True} in messages
        delivered = [m for m in messages if m != {"auth": True}]
        assert delivered == [
            {"role": "assistant", "type": "message", "content": "fresh"}
        ]



def test_parked_output_retry_does_not_send_after_lifecycle_change(ws_pair, monkeypatch):
    """A retry sleeps across reset without sending the parked frame on a second attempt."""
    import interpreter.core.async_core as async_core

    client, interp, _ = ws_pair
    stale = {"role": "assistant", "type": "message", "content": "stale parked"}
    interp.unsent_messages.append(stale)
    rotated = threading.Event()
    calls = {"stale": 0}
    real_dumps = async_core.json.dumps

    def fail_then_rotate(value, *args, **kwargs):
        if value is stale:
            calls["stale"] += 1
            if calls["stale"] == 1:
                with interp._conversation_lock:
                    interp._conversation_lifecycle = object()
                    interp.unsent_messages.clear()
                rotated.set()
                raise RuntimeError("send interrupted")
        return real_dumps(value, *args, **kwargs)

    monkeypatch.setattr(async_core.json, "dumps", fail_then_rotate)
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        assert rotated.wait(5)
        time.sleep(0.05)

    assert calls["stale"] == 1
    assert stale not in interp.unsent_messages


def test_reset_interrupts_pending_output_override_before_successor(ws_pair):
    """A reset settles terminal frames while a subclass override waits on the old queue."""
    client, interp, _ = ws_pair
    delattr(interp, "output")

    class SubclassOutputInterpreter(AsyncInterpreter):
        async def output(self):
            return await super().output()

    interp.__class__ = SubclassOutputInterpreter
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        deadline = time.time() + 5
        while interp.output_queue is None and time.time() < deadline:
            time.sleep(0.01)
        assert interp.output_queue is not None

        interp.reset()
        first = ws.receive_json()
        second = ws.receive_json()
        assert [first, second] == [
            {"role": "server", "type": "status", "content": "cancelled"},
            {"role": "server", "type": "status", "content": "complete"},
        ]

        fresh = {
            "role": "assistant",
            "type": "message",
            "content": "fresh successor",
        }
        interp.output_queue.sync_q.put(fresh)
        assert ws.receive_json() == fresh


def test_reset_during_output_override_read_delivers_fresh_successor(ws_pair):
    """A successor frame retrieved by an override during reset is delivered."""
    client, interp, _ = ws_pair
    delattr(interp, "output")

    class SubclassOutputInterpreter(AsyncInterpreter):
        async def output(self):
            return await super().output()

    interp.__class__ = SubclassOutputInterpreter
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        deadline = time.time() + 5
        while interp.output_queue is None and time.time() < deadline:
            time.sleep(0.01)
        assert interp.output_queue is not None

        interp.reset()
        fresh = {
            "role": "assistant",
            "type": "message",
            "content": "fresh successor",
        }
        interp.output_queue.sync_q.put(fresh)
        first = ws.receive_json()
        second = ws.receive_json()
        assert [first["content"], second["content"]] == [
            "cancelled",
            "complete",
        ]
        assert ws.receive_json() == fresh


def test_reset_during_successor_override_processing_delivers_frame(ws_pair):
    """Reset must not cancel a successor frame already consumed by an override."""
    client, interp, _ = ws_pair
    delattr(interp, "output")
    obtained = threading.Event()
    fresh = {
        "role": "assistant",
        "type": "message",
        "content": "fresh successor",
    }

    class SubclassOutputInterpreter(AsyncInterpreter):
        async def output(self):
            frame = await super().output()
            if frame is fresh:
                obtained.set()
                await asyncio.sleep(0.2)
            return frame

    interp.__class__ = SubclassOutputInterpreter
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        deadline = time.time() + 5
        while interp.output_queue is None and time.time() < deadline:
            time.sleep(0.01)
        assert interp.output_queue is not None

        interp.reset()
        interp.output_queue.sync_q.put(fresh)
        assert obtained.wait(5)
        first = ws.receive_json()
        second = ws.receive_json()
        assert [first["content"], second["content"]] == [
            "cancelled",
            "complete",
        ]
        assert ws.receive_json() == fresh


def test_override_settles_reset_before_read_captures_baseline(ws_pair):
    """Reset just before an override read still emits the terminal frames."""
    from collections import deque

    client, interp, _ = ws_pair
    delattr(interp, "output")
    interp.computer.terminate = mock.Mock()

    class SubclassOutputInterpreter(AsyncInterpreter):
        async def output(self):
            return await super().output()

    interp.__class__ = SubclassOutputInterpreter
    triggered = threading.Event()

    class ResetOnCheckDeque(deque):
        def __len__(self):
            if (
                not triggered.is_set()
                and getattr(interp, "_conversation_reset_serial", 0) >= 1
            ):
                triggered.set()
                interp.reset()
            return super().__len__()

    interp.unsent_messages = ResetOnCheckDeque()
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        deadline = time.time() + 5
        while interp.output_queue is None and time.time() < deadline:
            time.sleep(0.01)
        assert interp.output_queue is not None

        interp.reset()
        first = ws.receive_json()
        second = ws.receive_json()
        assert [first["content"], second["content"]] == [
            "cancelled",
            "complete",
        ]
        assert triggered.wait(5)
        third = ws.receive_json()
        fourth = ws.receive_json()
        assert [third["content"], fourth["content"]] == [
            "cancelled",
            "complete",
        ]


def test_reset_after_output_override_retrieval_drops_stale_frame(ws_pair):
    """A frame retrieved by an override before reset is discarded after it."""
    client, interp, _ = ws_pair
    delattr(interp, "output")
    obtained = threading.Event()
    calls = 0

    class SubclassOutputInterpreter(AsyncInterpreter):
        async def output(self):
            nonlocal calls
            calls += 1
            frame = await super().output()
            if calls == 1:
                obtained.set()
                await asyncio.sleep(0.5)
            return frame

    interp.__class__ = SubclassOutputInterpreter
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        deadline = time.time() + 5
        while interp.output_queue is None and time.time() < deadline:
            time.sleep(0.01)
        assert interp.output_queue is not None
        stale = {
            "role": "assistant",
            "type": "message",
            "content": "stale predecessor",
        }
        interp.output_queue.sync_q.put(stale)
        assert obtained.wait(5)

        interp.reset()
        first = ws.receive_json()
        second = ws.receive_json()
        assert [first, second] == [
            {"role": "server", "type": "status", "content": "cancelled"},
            {"role": "server", "type": "status", "content": "complete"},
        ]

        fresh = {
            "role": "assistant",
            "type": "message",
            "content": "fresh successor",
        }
        interp.output_queue.sync_q.put(fresh)
        assert ws.receive_json() == fresh


def test_reset_notifies_client_and_drops_blocked_provider_output(ws_pair):
    """A reset during blocked provider work tells the client and excludes stale output."""
    client, interp, _ = ws_pair
    # Use the real transport output path and input method; the fixture replaces
    # both to keep unrelated websocket tests inert.
    delattr(interp, "output")
    delattr(interp, "input")
    # Queue/lifecycle behavior is under test; language shutdown is irrelevant.
    interp.computer.terminate = mock.Mock()
    provider_started = threading.Event()
    release_provider = threading.Event()

    def blocked_response(*args, **kwargs):
        def chunks():
            provider_started.set()
            assert release_provider.wait(5)
            yield {
                "role": "assistant",
                "type": "message",
                "content": "stale old turn",
            }

        return chunks()

    with mock.patch.object(
        interp, "_respond_and_store", side_effect=blocked_response
    ):
        with client.websocket_connect("/") as ws:
            _handshake(ws)
            asyncio.run(interp.input({"role": "user", "type": "message", "end": True}))
            assert provider_started.wait(5)

            interp.reset()
            first = ws.receive_json()
            second = ws.receive_json()
            assert [first, second] == [
                {"role": "server", "type": "status", "content": "cancelled"},
                {"role": "server", "type": "status", "content": "complete"},
            ]

            release_provider.set()
            worker = interp.respond_thread
            assert worker is not None
            worker.join(5)
            assert not worker.is_alive()

            fresh = {
                "role": "assistant",
                "type": "message",
                "content": "fresh successor",
            }
            interp.output_queue.sync_q.put(fresh)
            assert ws.receive_json() == fresh


def test_reset_wakes_detached_queue_before_blocking_teardown(ws_pair):
    """Successor output reaches the sender while runtime teardown is blocked."""
    client, interp, _ = ws_pair
    delattr(interp, "output")
    teardown_started = threading.Event()
    release_teardown = threading.Event()

    def blocked_terminate():
        teardown_started.set()
        assert release_teardown.wait(5)

    interp.computer.terminate = mock.Mock(side_effect=blocked_terminate)
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        deadline = time.time() + 5
        while interp.output_queue is None and time.time() < deadline:
            time.sleep(0.01)
        assert interp.output_queue is not None

        reset_thread = threading.Thread(target=interp.reset)
        reset_thread.start()
        try:
            assert teardown_started.wait(5)
            first = ws.receive_json()
            second = ws.receive_json()
            assert [first, second] == [
                {"role": "server", "type": "status", "content": "cancelled"},
                {"role": "server", "type": "status", "content": "complete"},
            ]
            fresh = {
                "role": "assistant",
                "type": "message",
                "content": "fresh while teardown blocked",
            }
            interp.output_queue.sync_q.put(fresh)
            assert ws.receive_json() == fresh
            assert reset_thread.is_alive()
        finally:
            release_teardown.set()
            reset_thread.join(5)
        assert not reset_thread.is_alive()


def test_reset_wakes_all_detached_queue_waiters_before_blocking_teardown():
    """Every async getter parked on a detached queue receives a reset sentinel."""
    from interpreter.core.async_core import _OUTPUT_QUEUE_RESET

    async def scenario():
        detached = janus.Queue()

        async def wait_for_output():
            return await detached.async_q.get()

        waiters = [asyncio.create_task(wait_for_output()) for _ in range(2)]
        deadline = time.monotonic() + 5
        while (
            getattr(detached, "_async_not_empty_waiting", 0) < 2
            and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.01)
        assert detached._async_not_empty_waiting == 2

        AsyncInterpreter._wake_detached_output_queue(detached)
        assert await asyncio.wait_for(asyncio.gather(*waiters), 2) == [
            _OUTPUT_QUEUE_RESET,
            _OUTPUT_QUEUE_RESET,
        ]
        detached.close()
        await detached.wait_closed()

    asyncio.run(scenario())


def test_reset_during_ack_wait_settles_before_successor_output(ws_pair, monkeypatch):
    """Reset observed after an acknowledgement wait still settles the old turn."""
    import asyncio as asyncio_mod

    client, interp, _ = ws_pair
    interp.require_acknowledge = True
    interp.acknowledged_outputs.clear()
    interp.unsent_messages.clear()
    interp.computer.terminate = mock.Mock()
    delattr(interp, "output")
    delattr(interp, "input")
    ack_wait_started = threading.Event()
    release_ack_wait = threading.Event()
    real_sleep = asyncio_mod.sleep

    async def gated_sleep(delay):
        if delay == 0.0001:
            ack_wait_started.set()
            while not release_ack_wait.is_set():
                await real_sleep(0.001)
            await real_sleep(0)
        else:
            await real_sleep(delay)

    monkeypatch.setattr(asyncio_mod, "sleep", gated_sleep)
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        for _ in range(500):
            if interp.output_queue is not None:
                break
            time.sleep(0.01)
        assert interp.output_queue is not None
        stale = {
            "role": "assistant",
            "type": "message",
            "content": "stale old turn",
        }
        interp.output_queue.sync_q.put(stale)
        assert ws.receive_json()["content"] == "stale old turn"
        assert ack_wait_started.wait(5)

        interp.reset()
        fresh = {
            "role": "assistant",
            "type": "message",
            "content": "fresh successor",
        }
        interp.output_queue.sync_q.put(fresh)
        release_ack_wait.set()

        settled = [ws.receive_json(), ws.receive_json()]
        assert [message["content"] for message in settled] == [
            "cancelled",
            "complete",
        ]
        assert ws.receive_json()["content"] == "fresh successor"


def test_reset_before_channel_selection_settles_without_successor(ws_pair):
    """Reset between settlement and queue selection still ends the old turn."""
    client, interp, _ = ws_pair
    delattr(interp, "output")
    delattr(interp, "input")
    interp.computer.terminate = mock.Mock()
    original = interp._output_with_channel
    calls = 0

    async def reset_before_select(settled_reset_serial=None):
        nonlocal calls
        calls += 1
        if calls == 2:
            # The first reset settled; reset again in the gap before the
            # sender selects the replacement queue.
            interp.reset()
        return await original(settled_reset_serial=settled_reset_serial)

    interp._output_with_channel = reset_before_select
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        interp.reset()
        settled_first = [ws.receive_json(), ws.receive_json()]
        settled_second = [ws.receive_json(), ws.receive_json()]
        assert settled_first == [
            {"role": "server", "type": "status", "content": "cancelled"},
            {"role": "server", "type": "status", "content": "complete"},
        ]
        assert settled_second == settled_first
        assert calls >= 3


def test_reset_terminal_frames_retry_before_successor_after_send_failure(ws_pair):
    """A failed reset terminal send is retried before successor output."""
    from starlette.websockets import WebSocket

    client, interp, _ = ws_pair
    delattr(interp, "output")
    delattr(interp, "input")
    interp.computer.terminate = mock.Mock()
    real_send_text = WebSocket.send_text
    failures = {"remaining": 20}

    async def flaky_send_text(self, data):
        payload = json.loads(data)
        if payload.get("content") == "cancelled" and failures["remaining"] > 0:
            failures["remaining"] -= 1
            raise RuntimeError("transient terminal send failure")
        return await real_send_text(self, data)

    with client.websocket_connect("/") as ws:
        _handshake(ws)
        for _ in range(500):
            if interp.output_queue is not None:
                break
            time.sleep(0.01)
        assert interp.output_queue is not None
        with mock.patch.object(WebSocket, "send_text", flaky_send_text):
            interp.reset()
            fresh = {
                "role": "assistant",
                "type": "message",
                "content": "fresh successor",
            }
            interp.output_queue.sync_q.put(fresh)
            first = ws.receive_json()
            second = ws.receive_json()
            assert [first["content"], second["content"]] == ["cancelled", "complete"]
            assert ws.receive_json() == fresh
            assert failures["remaining"] == 0


def test_queue_free_override_drops_frame_when_reset_follows_retrieval(ws_pair):
    """A queue-free output override cannot deliver stale output after reset."""
    client, interp, _ = ws_pair
    delattr(interp, "output")
    obtained = threading.Event()
    calls = 0

    class QueueFreeOutputInterpreter(AsyncInterpreter):
        async def output(self):
            nonlocal calls
            calls += 1
            if calls == 1:
                obtained.set()
                await asyncio.sleep(0.2)
                return {
                    "role": "assistant",
                    "type": "message",
                    "content": "stale queue-free frame",
                }
            await asyncio.sleep(3600)

    interp.__class__ = QueueFreeOutputInterpreter
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        assert obtained.wait(5)
        interp.reset()
        first = ws.receive_json()
        second = ws.receive_json()
        assert [first, second] == [
            {"role": "server", "type": "status", "content": "cancelled"},
            {"role": "server", "type": "status", "content": "complete"},
        ]
        time.sleep(0.35)
        assert all(
            message.get("content") != "stale queue-free frame"
            for message in interp.unsent_messages
        )


def test_queue_free_override_retry_rejected_after_reset(ws_pair):
    """A failed queue-free frame retry cannot resend across a reset."""
    from starlette.websockets import WebSocket

    client, interp, _ = ws_pair
    delattr(interp, "output")
    first_attempt = threading.Event()
    allow_return = threading.Event()
    calls = 0
    delivery_attempts = 0
    start_serial = getattr(interp, "_conversation_reset_serial", 0)
    real_send_text = WebSocket.send_text

    class QueueFreeOutputInterpreter(AsyncInterpreter):
        async def output(self):
            nonlocal calls
            calls += 1
            if calls == 1:
                while not allow_return.is_set():
                    await asyncio.sleep(0.005)
                return {
                    "role": "assistant",
                    "type": "message",
                    "content": "stale queue-free retry",
                }
            await asyncio.sleep(3600)

    async def fail_until_reset(self, data):
        nonlocal delivery_attempts
        payload = json.loads(data)
        if payload.get("content") == "stale queue-free retry":
            delivery_attempts += 1
            first_attempt.set()
            while (
                getattr(interp, "_conversation_reset_serial", 0) == start_serial
            ):
                await asyncio.sleep(0.005)
            raise RuntimeError("send interrupted")
        return await real_send_text(self, data)

    interp.__class__ = QueueFreeOutputInterpreter
    with client.websocket_connect("/") as ws:
        _handshake(ws)
        with mock.patch.object(WebSocket, "send_text", fail_until_reset):
            allow_return.set()
            assert first_attempt.wait(5)
            interp.reset()
            first = ws.receive_json()
            second = ws.receive_json()
            assert [first, second] == [
                {"role": "server", "type": "status", "content": "cancelled"},
                {"role": "server", "type": "status", "content": "complete"},
            ]
            time.sleep(0.2)
    assert delivery_attempts == 1
    assert all(
        message.get("content") != "stale queue-free retry"
        for message in interp.unsent_messages
    )
