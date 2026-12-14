import asyncio
import hashlib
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
        self._respond_iterator = None
        self._approval_event = threading.Event()
        self._approval_granted = False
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

    def _clear_pending_confirmation(self):
        self.pending_confirmation = None
        self.pending_confirmation_digest = None

    def _cancel_pending_approval(self):
        self._approval_granted = False
        self._approval_event.set()

    def _reset_respond_iterator(self):
        self._respond_iterator = None
        self._clear_pending_confirmation()

    def _approve_pending_confirmation(self, digest: Optional[str] = None) -> bool:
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
            self.accumulate(chunk)
        elif "content" in chunk:
            self.accumulate(chunk)
        elif "end" in chunk:
            # If the user is done talking, the interpreter should respond.

            run_code = None  # Will later default to auto_run unless the user makes a command here

            # But first, process any commands.
            if self.messages[-1].get("type") == "command":
                command = self.messages[-1]["content"]
                self.messages = self.messages[:-1]

                if command == "stop":
                    # Any start flag would have stopped it a moment ago, but to be sure:
                    self.stop_event.set()
                    self._cancel_pending_approval()
                    if self.respond_thread is not None:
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
            self._reset_respond_iterator()
            self.respond_thread = threading.Thread(
                target=self.respond, args=(run_code,)
            )
            self.respond_thread.start()

    async def output(self):
        if self.output_queue == None:
            self.output_queue = janus.Queue()
        return await self.output_queue.async_q.get()

    def respond(self, run_code=None):
        for attempt in range(5):  # 5 attempts
            try:
                if run_code is None:
                    run_code = self.auto_run

                sent_chunks = False

                if self._respond_iterator is None:
                    self._respond_iterator = iter(self._respond_and_store())

                while True:
                    if self.stop_event.is_set():
                        self._cancel_pending_approval()
                        self._reset_respond_iterator()
                        return

                    try:
                        chunk_og = next(self._respond_iterator)
                    except StopIteration:
                        self._reset_respond_iterator()
                        break

                    chunk = (
                        chunk_og.copy()
                    )  # This fixes weird double token chunks. Probably a deeper problem?

                    if chunk["type"] == "confirmation":
                        if run_code:
                            run_code = False
                        elif not self.auto_run:
                            self.pending_confirmation = chunk["content"]
                            self.pending_confirmation_digest = confirmation_digest(
                                chunk["content"]
                            )
                            chunk["confirmation_id"] = self.pending_confirmation_digest

                            if self.print:
                                print("\n")
                            if self.debug:
                                print("Interpreter produced this chunk:", chunk)

                            self.output_queue.sync_q.put(chunk)
                            sent_chunks = True

                            self._approval_granted = False
                            self._approval_event.clear()
                            self.output_queue.sync_q.put(complete_message)
                            self._approval_event.wait()

                            if not self._approval_granted:
                                # The turn was already marked complete above, before
                                # parking on the approval. Sending a second one here
                                # would land as the first frame of whatever the
                                # client sends next.
                                self._reset_respond_iterator()
                                return

                            self._clear_pending_confirmation()
                            continue

                    if self.stop_event.is_set():
                        self._cancel_pending_approval()
                        self._reset_respond_iterator()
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

                    self.output_queue.sync_q.put(chunk)
                    sent_chunks = True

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
                    self.messages.append(
                        {
                            "role": "user",
                            "type": "message",
                            "content": messages[attempt % len(messages)],
                        }
                    )
                    time.sleep(1)
                else:
                    self.output_queue.sync_q.put(complete_message)
                    if self.debug:
                        print("\nServer response complete.\n")
                    return

            except Exception as e:
                error = traceback.format_exc() + "\n" + str(e)
                error_message = {
                    "role": "server",
                    "type": "error",
                    "content": traceback.format_exc() + "\n" + str(e),
                }
                self.output_queue.sync_q.put(error_message)
                self.output_queue.sync_q.put(complete_message)
                print("\n\n--- SENT ERROR: ---\n\n")
                print(error)
                print("\n\n--- (ERROR ABOVE WAS SENT) ---\n\n")
                return

        error_message = {
            "role": "server",
            "type": "error",
            "content": "No chunks sent or unknown error.",
        }
        self.output_queue.sync_q.put(error_message)
        self.output_queue.sync_q.put(complete_message)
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
                while True:
                    if websocket.client_state != WebSocketState.CONNECTED:
                        return
                    try:
                        # First, try to send any unsent messages
                        while async_interpreter.unsent_messages:
                            # send_message returns False without awaiting when the
                            # socket is gone, so a disconnected client with a
                            # stuck message would otherwise spin this loop forever
                            # and starve the event loop (blocking new connections).
                            if websocket.client_state != WebSocketState.CONNECTED:
                                return
                            output = async_interpreter.unsent_messages[0]
                            if async_interpreter.debug:
                                print("This was unsent, sending it again:", output)

                            success = await send_message(output)
                            if success:
                                async_interpreter.unsent_messages.popleft()

                        # If we've sent all unsent messages, get a new output
                        if not async_interpreter.unsent_messages:
                            output = await async_interpreter.output()
                            try:
                                success = await send_message(output)
                            except asyncio.CancelledError:
                                # Cancelled mid-delivery (e.g. the client went
                                # away while awaiting acknowledgement): delivery
                                # is unconfirmed and this fresh output lives
                                # nowhere else, so park it for the next
                                # connection instead of dropping it. Queued
                                # outputs need no such guard — they stay in
                                # the deque until a confirmed send pops them.
                                async_interpreter.unsent_messages.append(output)
                                raise
                            if not success:
                                async_interpreter.unsent_messages.append(output)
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
                        async_interpreter.unsent_messages.append(error_message)
                        async_interpreter.unsent_messages.append(complete_message)
                        print("\n\n--- ERROR (will be sent when possible): ---\n\n")
                        print(error)
                        print(
                            "\n\n--- (ERROR ABOVE WILL BE SENT WHEN POSSIBLE) ---\n\n"
                        )

            async def send_message(output):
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

                    try:
                        # print("sending:", output)

                        if isinstance(output, bytes):
                            await websocket.send_bytes(output)
                            return True  # Haven't set up ack for this
                        else:
                            if async_interpreter.require_acknowledge:
                                output["id"] = id
                            if async_interpreter.debug:
                                print("Sending this over the websocket:", output)
                            await websocket.send_text(json.dumps(output))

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
            for i, chunk in enumerate(async_interpreter._respond_and_store()):
                if (
                    chunk["type"] == "confirmation"
                    and async_interpreter.auto_run == False
                ):
                    # "yes" approved only the block that was pending when the
                    # request arrived; respond() runs that block without
                    # yielding a confirmation of its own. A confirmation here
                    # therefore guards newly generated code, so stop and ask
                    # instead of executing it on the earlier approval.
                    await asyncio.sleep(0)
                    output_chunk = {
                        "id": i,
                        "object": "chat.completion.chunk",
                        "created": time.time(),
                        "model": model,
                        "choices": [
                            {"delta": {"content": "Do you want to run this code?"}}
                        ],
                    }
                    yield f"data: {json.dumps(output_chunk)}\n\n"
                    break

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

            async_interpreter._save_conversation()
            yield "data: [DONE]\n\n"
            return

        made_chunk = False

        for message in [
            # First try the content already in messages (appended by
            # chat_completion) without adding any turn of our own; only if
            # the model stays silent do the nudges below get appended.
            None,
            "Just say something, anything.",
            "Hello? Answer please.",
            "Are you there?",
            "Can you respond?",
            "Please reply.",
        ]:
            if message is not None:
                async_interpreter.messages.append(
                    {"role": "user", "type": "message", "content": message}
                )
            # Drive the turn directly: chat() cannot run without appending
            # (display=False requires a message) or without prompting
            # (display=True with no message reads input()).
            async_interpreter.responding = True
            try:
                turn = async_interpreter._respond_and_store()
                for i, chunk in enumerate(turn):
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
            finally:
                async_interpreter.responding = False

            if made_chunk:
                break

        async_interpreter._save_conversation()
        yield "data: [DONE]\n\n"

    @router.post("/openai/chat/completions")
    async def chat_completion(request: ChatCompletionRequest):
        global last_start_time

        # Convert to LMC
        last_message = request.messages[-1]

        if last_message.role != "user":
            raise ValueError("Last message must be from the user.")

        if isinstance(last_message.content, str):
            content_text = last_message.content
        else:
            # OpenAI parts-list content, as vision-capable clients send
            content_text = " ".join(
                str(part.get("text", ""))
                for part in last_message.content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        token = content_text.strip()

        if token == "{STOP}":
            # Handle special STOP token
            async_interpreter.stop_event.set()
            time.sleep(5)
            async_interpreter.stop_event.clear()
            return

        if token in ["{CONTEXT_MODE_ON}", "{REQUIRE_START_ON}"]:
            async_interpreter.context_mode = True
            return

        if token in ["{CONTEXT_MODE_OFF}", "{REQUIRE_START_OFF}"]:
            async_interpreter.context_mode = False
            return

        if token == "{AUTO_RUN_ON}":
            # Enabling auto-run here would bypass the /settings guard that
            # reserves this switch for the operator. Disabling it stays
            # allowed, since it can only make the server safer.
            return JSONResponse(
                status_code=HTTP_403_FORBIDDEN,
                content={
                    "error": "auto_run is not modifiable through the server due to security constraints."
                },
            )

        if token == "{AUTO_RUN_OFF}":
            async_interpreter.auto_run = False
            return

        def append_user_content():
            """Append the text/image parts of the request; say whether any landed.

            A caller can pass a valid parts list that appends nothing at all
            (an empty list, or only unsupported parts such as input_audio).
            respond() asserts on a non-empty transcript, so the caller needs to
            know before dispatching a turn that can only fail there.
            """
            appended = False
            if type(last_message.content) == str:
                async_interpreter.messages.append(
                    {
                        "role": "user",
                        "type": "message",
                        "content": last_message.content,
                    }
                )
                print(">", last_message.content)
                appended = True
            else:
                for content in last_message.content:
                    if content["type"] == "text":
                        # ChatMessage only types the parts list as Dict[str, Any],
                        # so a client can send a non-string `text` (e.g. a number).
                        # Store the string form: respond() calls .strip() on every
                        # message's content, and an int there raises a 500.
                        text = str(content.get("text", ""))
                        async_interpreter.messages.append(
                            {
                                "role": "user",
                                "type": "message",
                                "content": text,
                            }
                        )
                        print(">", text)
                        appended = True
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
                        appended = True
            return appended

        run_code = False
        if (
            async_interpreter.messages
            and async_interpreter.messages[-1]["type"] == "code"
            # Content may be a string or OpenAI text parts; compare the
            # normalized text so both forms can approve the pending code.
            and token.lower().strip(".!?").strip() == "yes"
        ):
            run_code = True
        elif async_interpreter.context_mode:
            # In context mode, we only respond on a {START} message.
            # Otherwise we're just accumulating context.
            if content_text.strip() == "{START}":
                last_start_time = time.time()
                if (
                    async_interpreter.messages
                    and async_interpreter.messages[-1].get("role") != "user"
                ):
                    return
                if not any(
                    message.get("role") == "user"
                    for message in async_interpreter.messages
                ):
                    # Nothing accumulated to answer yet
                    return
            else:
                # Check if we're within 6 seconds of last_start_time
                current_time = time.time()
                if current_time - last_start_time > 6:
                    # More than 6 seconds have passed: accumulate, don't respond
                    append_user_content()
                    return
                # Within 6 seconds of {START}: fall through and respond
                append_user_content()
        elif content_text.strip() == "{START}":
            # This just sometimes happens I guess — ignore it
            return
        else:
            if not append_user_content():
                # Nothing usable was appended: responding would reach
                # respond()'s non-empty-history assertion and 500. Source
                # images and audio are out of scope here; only text and
                # image_url parts are understood.
                return JSONResponse(
                    status_code=HTTP_400_BAD_REQUEST,
                    content={
                        "error": "The last message contains no text or image content."
                    },
                )

        async_interpreter.stop_event.set()
        time.sleep(0.1)
        async_interpreter.stop_event.clear()

        if request.stream:
            return StreamingResponse(
                openai_compatible_generator(run_code, request.model),
                media_type="text/event-stream",
            )
        else:
            # The user content is already in messages: drive the turn
            # directly. chat() cannot run without appending (display=False
            # requires a message, which would duplicate the turn) or without
            # prompting (display=True with no message reads input()).
            async_interpreter.responding = True
            start_len = len(async_interpreter.messages)
            awaiting_approval = False
            turn = async_interpreter._respond_and_store()
            try:
                for chunk in turn:
                    # With auto_run off, the confirmation chunk is the approval
                    # gate. Nothing here can approve it, so stop before
                    # respond() reaches computer.run; closing the generator
                    # raises GeneratorExit at the yield and skips execution.
                    # This applies to an approving "yes" too: with a pending
                    # block it runs without a confirmation, so the first
                    # confirmation seen here guards the next block, not the
                    # already-approved one.
                    if (
                        chunk.get("type") == "confirmation"
                        and async_interpreter.auto_run == False
                    ):
                        awaiting_approval = True
                        break
            finally:
                # _respond_and_store may be a generator (closeable) or a plain
                # iterator in tests; only the former needs closing.
                close = getattr(turn, "close", None)
                if close is not None:
                    close()
                async_interpreter.responding = False
            # Save after the finally so a turn stopped at an unapproved
            # confirmation is still persisted.
            async_interpreter._save_conversation()
            new_messages = async_interpreter.messages[start_len:]
            content = new_messages[-1]["content"] if new_messages else ""
            if awaiting_approval:
                # The streaming path sends this prompt when it stops at the
                # confirmation. A non-streaming client gets only the code
                # otherwise, with no signal that it must reply "yes".
                prompt = "Do you want to run this code?"
                content = f"{content}\n\n{prompt}" if content else prompt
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

    def run(self, host=None, port=None, retries=5):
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

        # for _ in range(retries):
        #     try:
        #         self.uvicorn_server.run()
        #         break
        #     except KeyboardInterrupt:
        #         break
        #     except ImportError as e:
        #         if _ == 4:  # If this is the last attempt
        #             raise ImportError(
        #                 str(e)
        #                 + """\n\nPlease ensure you have run `pip install "open-interpreter[server]"` to install server dependencies."""
        #             )
        #     except:
        #         print("An unexpected error occurred:", traceback.format_exc())
        #         print("Server restarting.")
