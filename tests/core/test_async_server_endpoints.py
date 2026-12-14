import json
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from interpreter.core.async_core import AsyncInterpreter, Server


@pytest.fixture(autouse=True)
def _reset_last_start_time(monkeypatch):
    """Keep context-mode timing from leaking across tests."""
    import interpreter.core.async_core as async_core

    monkeypatch.setattr(async_core, "last_start_time", 0)


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    """Hide INTERPRETER_API_KEY from the auth middleware for every test here.

    The middleware resolves `server.authenticate` per request and
    `authenticate_function` re-reads the environment each time, so an exported
    key would answer 403 to every request below and fail them for a reason
    unrelated to what they check. No test in this file sets the key itself, so
    clearing it cannot mask an assertion about it.
    """
    monkeypatch.delenv("INTERPRETER_API_KEY", raising=False)


@pytest.fixture
def server_pair():
    """Build a (TestClient, AsyncInterpreter) pair for a fresh server."""
    interpreter = AsyncInterpreter()
    return TestClient(Server(interpreter).app), interpreter


@pytest.fixture
def interpreter():
    """A fresh AsyncInterpreter for building ad-hoc test servers."""
    return AsyncInterpreter()


@pytest.fixture
def client(server_pair):
    return server_pair[0]


@pytest.fixture
def client_no_raise(interpreter):
    """TestClient that converts endpoint exceptions into 500 responses."""
    return TestClient(Server(interpreter).app, raise_server_exceptions=False)


@pytest.fixture
def insecure_pair(monkeypatch):
    """(TestClient, AsyncInterpreter) pair with the insecure routes registered.

    create_router() reads INTERPRETER_INSECURE_ROUTES at router build time, so
    the env var must be set before Server() is constructed.
    """
    monkeypatch.setenv("INTERPRETER_INSECURE_ROUTES", "true")
    interpreter = AsyncInterpreter()
    return TestClient(Server(interpreter).app), interpreter


def test_heartbeat_endpoint(client):
    """GET /heartbeat returns a simple aliveness payload."""
    response = client.get("/heartbeat")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_home_endpoint_serves_html(client):
    """GET / serves the HTML chat page."""
    response = client.get("/")
    assert response.status_code == 200
    assert "<!DOCTYPE html>" in response.text


def test_post_input_returns_success(client):
    """POST / accepts an LMC chunk and reports success."""
    response = client.post("/", json={"role": "user", "type": "message", "start": True})
    assert response.status_code == 200
    assert response.json() == {"status": "success"}


def test_post_input_propagates_error(client, server_pair):
    """POST / returns a 500 with the error message when input() fails."""
    _, interpreter = server_pair
    interpreter.input = mock.AsyncMock(side_effect=ValueError("boom"))
    response = client.post("/", json={"role": "user", "type": "message", "start": True})
    assert response.status_code == 500
    assert response.json() == {"error": "boom"}


def test_post_settings_missing_computer_object_returns_404(
    client, server_pair, monkeypatch
):
    """A known nested setting is a 404 when the interpreter lacks that object.

    This covers the defensive branch where llm/computer is not present on the
    interpreter; the normal AsyncInterpreter always has both.
    """
    _, interpreter = server_pair
    monkeypatch.delattr(interpreter, "computer")

    response = client.post("/settings", json={"computer": {"verbose": True}})
    assert response.status_code == 404
    assert response.json() == {"error": "Setting computer not found"}


def test_get_setting_returns_serialized_value(client):
    """GET /settings/{name} returns the serialized interpreter attribute."""
    response = client.get("/settings/auto_run")
    assert response.status_code == 200
    assert json.loads(json.loads(response.text)) == {"auto_run": False}


def test_get_setting_unknown_name_returns_404(client):
    """GET /settings/{name} for an unknown name returns a 404 response."""
    response = client.get("/settings/no_such_setting")
    assert response.status_code == 404
    assert response.json() == {"error": "Setting not found"}


def test_post_settings_unknown_llm_subsetting_returns_404(client):
    """POST /settings with an unknown llm sub-key returns a 404 response."""
    response = client.post("/settings", json={"llm": {"no_such_subkey": True}})
    assert response.status_code == 404
    assert response.json() == {
        "error": "Sub-setting no_such_subkey not found in llm"
    }


def test_post_settings_unknown_top_level_key_returns_404(client):
    """POST /settings with an unknown top-level key returns a 404 response."""
    response = client.post("/settings", json={"no_such_setting": True})
    assert response.status_code == 404
    assert response.json() == {"error": "Setting no_such_setting not found"}


def test_chat_completion_rejects_non_user_last_message(client_no_raise):
    """The OpenAI-compatible endpoint requires the last message to be from the user."""
    response = client_no_raise.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "assistant", "content": "hi"}]},
    )
    assert response.status_code == 500


def test_chat_completion_stop_token(client, server_pair):
    """The {STOP} sentinel sets then clears the stop event without a response."""
    _, interpreter = server_pair
    with mock.patch("interpreter.core.async_core.time.sleep"):
        response = client.post(
            "/openai/chat/completions",
            json={"messages": [{"role": "user", "content": "{STOP}"}]},
        )
    assert response.status_code == 200
    assert not interpreter.stop_event.is_set()


def test_chat_completion_context_mode_on(client, server_pair):
    """{CONTEXT_MODE_ON} and {REQUIRE_START_ON} enable context mode."""
    _, interpreter = server_pair
    for token in ["{CONTEXT_MODE_ON}", "{REQUIRE_START_ON}"]:
        client.post(
            "/openai/chat/completions",
            json={"messages": [{"role": "user", "content": token}]},
        )
        assert interpreter.context_mode is True


def test_chat_completion_context_mode_off(client, server_pair):
    """{CONTEXT_MODE_OFF} and {REQUIRE_START_OFF} disable context mode."""
    _, interpreter = server_pair
    interpreter.context_mode = True
    for token in ["{CONTEXT_MODE_OFF}", "{REQUIRE_START_OFF}"]:
        client.post(
            "/openai/chat/completions",
            json={"messages": [{"role": "user", "content": token}]},
        )
        assert interpreter.context_mode is False


def test_chat_completion_cannot_enable_auto_run(client, server_pair):
    """{AUTO_RUN_ON} is refused, matching the /settings guard (#304).

    Changing auto_run through /settings is a 403 because it disables the
    confirmation prompt. The chat endpoint used to flip the same flag with no
    check, so any client holding the API key could bypass that guard.
    """
    _, interpreter = server_pair
    interpreter.auto_run = False

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "{AUTO_RUN_ON}"}]},
    )

    assert response.status_code == 403
    assert "auto_run" in response.json()["error"]
    assert interpreter.auto_run is False


def test_chat_completion_can_disable_auto_run(client, server_pair):
    """{AUTO_RUN_OFF} stays allowed: it can only make the server safer."""
    _, interpreter = server_pair
    interpreter.auto_run = True

    client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "{AUTO_RUN_OFF}"}]},
    )

    assert interpreter.auto_run is False


def test_chat_completion_text_message_returns_assistant_reply(client, server_pair):
    """A plain text user message is appended and answered via _respond_and_store."""
    _, interpreter = server_pair

    def _turn():
        interpreter.messages.append({"role": "assistant", "content": "Hello there"})
        return iter(
            [{"role": "assistant", "type": "message", "content": "Hello there"}]
        )

    interpreter._respond_and_store = mock.MagicMock(side_effect=_turn)

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "chat.completion"
    assert payload["choices"][0]["message"]["content"] == "Hello there"
    assert any(
        m.get("content") == "hello" for m in interpreter.messages
    ), "the user message should be stored"


def test_chat_completion_list_text_content(client, server_pair):
    """A content list with a text part is appended as a user message."""
    _, interpreter = server_pair

    def _turn():
        interpreter.messages.append({"role": "assistant", "content": "ok"})
        return iter([{"role": "assistant", "type": "message", "content": "ok"}])

    interpreter._respond_and_store = mock.MagicMock(side_effect=_turn)
    response = client.post(
        "/openai/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]}
            ]
        },
    )
    assert response.status_code == 200
    assert any(
        m.get("type") == "message" for m in interpreter.messages
    ), "the text part should become a message"


def test_chat_completion_non_string_text_part_is_stored_as_string(
    client_no_raise, interpreter
):
    """A numeric text part is stored as a string so the real respond() can inspect it.

    The parts list is typed as Dict[str, Any], so clients can send a non-string
    `text`. respond() calls .strip() on every message's content, so storing the
    int unchanged raised AttributeError and turned the request into a 500.
    This drives the real _respond_and_store()/respond() path, not a mock.
    """
    interpreter.llm.run = lambda msgs: iter(
        [{"role": "assistant", "type": "message", "content": "ok"}]
    )

    response = client_no_raise.post(
        "/openai/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": 123}]}
            ]
        },
    )

    assert response.status_code == 200
    assert interpreter.messages[0]["content"] == "123"


def test_chat_completion_list_base64_image(client, server_pair):
    """A content list with a base64 image becomes an image message."""
    _, interpreter = server_pair

    def _turn():
        interpreter.messages.append({"role": "assistant", "content": "ok"})
        return iter([{"role": "assistant", "type": "message", "content": "ok"}])

    interpreter._respond_and_store = mock.MagicMock(side_effect=_turn)
    url = "data:image/png;base64,iVBORw0KGgo="
    response = client.post(
        "/openai/chat/completions",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": url}}],
                }
            ]
        },
    )
    assert response.status_code == 200
    image_messages = [m for m in interpreter.messages if m.get("type") == "image"]
    assert len(image_messages) == 1
    assert image_messages[0]["format"] == "base64.png"
    assert image_messages[0]["content"] == "iVBORw0KGgo="


def test_chat_completion_image_url_without_url_raises(client_no_raise):
    """An image_url part missing the url field is rejected."""
    response = client_no_raise.post(
        "/openai/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {}}]}
            ]
        },
    )
    assert response.status_code == 500


def test_chat_completion_image_url_without_base64_raises(client_no_raise):
    """An image_url that is not a base64 data URI is rejected."""
    response = client_no_raise.post(
        "/openai/chat/completions",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "http://x/y.png"}}
                    ],
                }
            ]
        },
    )
    assert response.status_code == 500


def test_chat_completion_list_content_while_code_is_pending(client_no_raise, interpreter):
    """
    Parts-list content sent while a code block awaits approval is handled, not 500.

    The approval test called .lower() on the request content, which is str or a
    list of OpenAI content parts. A vision-capable client answering "Do you want
    to run this code?" sends the list form, so the endpoint raised AttributeError
    at exactly the moment the user was trying to reply to the confirmation.
    """
    interpreter.messages = [
        {
            "role": "assistant",
            "type": "code",
            "format": "python",
            "content": "print(1)",
        }
    ]
    interpreter._respond_and_store = mock.MagicMock(
        return_value=iter([{"role": "assistant", "content": "ok"}])
    )

    response = client_no_raise.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": [{"type": "text", "text": "yes"}]}]},
    )

    assert response.status_code == 200


def test_chat_completion_empty_parts_list_is_rejected(client_no_raise, interpreter):
    """An empty parts list appends nothing, so it is refused before dispatch.

    respond() asserts that the transcript is non-empty. Without this guard the
    request reached that assertion and returned a 500 on a fresh interpreter,
    turning a malformed client payload into an apparent server fault.
    """
    response = client_no_raise.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": []}]},
    )

    assert response.status_code == 400
    assert "no text or image" in response.json()["error"]


def test_chat_completion_parts_without_text_or_image_are_rejected(
    client_no_raise, interpreter
):
    """A parts list with only unsupported entries (e.g. input_audio) is refused.

    Nothing in such a payload becomes a message, so dispatching it would leave
    the transcript empty and fail respond()'s non-empty-history assertion.
    """
    response = client_no_raise.post(
        "/openai/chat/completions",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "AAAA", "format": "wav"},
                        }
                    ],
                }
            ]
        },
    )

    assert response.status_code == 400
    assert "no text or image" in response.json()["error"]


def test_non_streaming_yes_approves_only_the_pending_code_block(
    client, server_pair
):
    """A non-streaming "yes" must not approve code generated after the pending block.

    respond() runs the pending code without yielding a confirmation, so the first
    confirmation in this turn guards the next block. It has to stop the turn and
    report the approval prompt; otherwise run_code stays true and that block
    executes unreviewed.
    """
    _, interpreter = server_pair
    interpreter.auto_run = False
    interpreter.messages = [
        {
            "role": "assistant",
            "type": "code",
            "format": "python",
            "content": "print(1)",
        }
    ]
    interpreter._respond_and_store = mock.MagicMock(
        return_value=iter(
            [
                {"role": "assistant", "type": "message", "content": "ran"},
                {
                    "role": "computer",
                    "type": "confirmation",
                    "content": {"format": "python", "content": "print(2)"},
                },
            ]
        )
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}]},
    )

    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert "Do you want to run this code?" in content


def test_chat_completion_stream_run_code(client, server_pair):
    """Streaming a 'yes' after a code message streams chunks from _respond_and_store."""
    _, interpreter = server_pair
    interpreter.messages = [
        {
            "role": "assistant",
            "type": "code",
            "format": "python",
            "content": "print(1)",
        }
    ]
    interpreter._respond_and_store = mock.MagicMock(
        return_value=iter(
            [
                {"role": "assistant", "type": "message", "content": "hi"},
                {"role": "assistant", "type": "code", "start": True, "format": "python"},
                {"role": "assistant", "type": "code", "end": True, "format": "python"},
            ]
        )
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )
    assert response.status_code == 200
    assert "chat.completion.chunk" in response.text
    assert "hi" in response.text


def test_chat_completion_stream_confirmation_breaks(client, server_pair):
    """A confirmation chunk with auto_run off asks and stops streaming."""
    _, interpreter = server_pair
    interpreter.auto_run = False
    interpreter._respond_and_store = mock.MagicMock(
        return_value=iter(
            [
                {
                    "role": "computer",
                    "type": "confirmation",
                    "content": {"format": "python", "content": "print(1)"},
                }
            ]
        )
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )
    assert response.status_code == 200
    assert "Do you want to run this code?" in response.text


def test_streaming_yes_approves_only_the_pending_code_block(client, server_pair):
    """A streaming "yes" stops at the next confirmation instead of running it.

    The approved stream used to ignore confirmations entirely, so a block the
    model generated after the pending one executed without another approval.
    respond() runs the pending block without yielding a confirmation of its
    own, so the first confirmation here guards new code and must end the stream
    with the prompt.
    """
    _code_stream_pair(
        server_pair,
        [
            {"role": "assistant", "type": "message", "content": "running"},
            {
                "role": "computer",
                "type": "confirmation",
                "content": {"format": "python", "content": "print(2)"},
            },
            {"role": "assistant", "type": "message", "content": "SHOULD NOT APPEAR"},
        ],
    ).auto_run = False

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )

    assert response.status_code == 200
    assert "Do you want to run this code?" in response.text
    assert "SHOULD NOT APPEAR" not in response.text


def test_chat_completion_stream_message_via_chat(client, server_pair):
    """Streaming a normal message streams chunks produced by _respond_and_store."""
    _, interpreter = server_pair
    interpreter._respond_and_store = mock.MagicMock(
        return_value=iter(
            [{"role": "assistant", "type": "message", "content": "hi"}]
        )
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    )
    assert response.status_code == 200
    assert "hi" in response.text


def test_insecure_routes_not_registered_by_default(monkeypatch):
    """The /run route is absent unless INTERPRETER_INSECURE_ROUTES is enabled."""
    monkeypatch.delenv("INTERPRETER_INSECURE_ROUTES", raising=False)
    interpreter = AsyncInterpreter()
    client = TestClient(Server(interpreter).app)
    response = client.post("/run", json={"language": "python", "code": "1+1"})
    assert response.status_code == 404


def test_insecure_run_route(insecure_pair):
    """With INTERPRETER_INSECURE_ROUTES=true, /run executes code via the computer."""
    client, interpreter = insecure_pair
    interpreter.computer.run = mock.MagicMock(return_value="42")

    response = client.post("/run", json={"language": "python", "code": "1+1"})
    assert response.status_code == 200
    assert response.json() == {"output": "42"}


def test_insecure_run_route_requires_language_and_code(insecure_pair):
    """The /run route rejects requests missing language or code with a 400."""
    client, _ = insecure_pair

    response = client.post("/run", json={"language": "python"})
    assert response.status_code == 400
    assert response.json() == {
        "error": "Both 'language' and 'code' are required."
    }


def test_insecure_run_route_propagates_error(insecure_pair):
    """The /run route returns a 500 when computer.run raises."""
    client, interpreter = insecure_pair
    interpreter.computer.run = mock.MagicMock(side_effect=RuntimeError("oops"))

    response = client.post("/run", json={"language": "python", "code": "1+1"})
    assert response.status_code == 500
    assert response.json() == {"error": "oops"}


def test_insecure_upload_route(insecure_pair, tmp_path):
    """The /upload route writes the uploaded file to the requested path."""
    client, _ = insecure_pair
    target = tmp_path / "out.txt"

    response = client.post(
        "/upload",
        files={"file": ("in.txt", b"payload")},
        data={"path": str(target)},
    )
    assert response.status_code == 200
    assert target.read_text() == "payload"


def test_insecure_upload_route_propagates_error(insecure_pair):
    """The /upload route returns a 500 when it cannot write the file."""
    client, _ = insecure_pair

    response = client.post(
        "/upload",
        files={"file": ("in.txt", b"payload")},
        data={"path": "/no/such/dir/out.txt"},
    )
    assert response.status_code == 500
    assert "No such file or directory" in response.json()["error"]


def test_insecure_download_route(insecure_pair, tmp_path):
    """The /download route streams a file at an absolute path."""
    client, _ = insecure_pair
    source = tmp_path / "file.bin"
    source.write_bytes(b"xyz")

    response = client.get(f"/download/{source}")
    assert response.status_code == 200
    assert response.content == b"xyz"


def test_insecure_download_route_missing_file(insecure_pair):
    """The /download route returns a 500 for a missing file."""
    client, _ = insecure_pair

    response = client.get("/download/nope.bin")
    assert response.status_code == 500
    assert "No such file or directory" in response.json()["error"]


def test_insecure_download_route_rejects_non_regular_file(insecure_pair, tmp_path):
    """The /download route refuses directories and special files.

    The wide path route must not stream /dev/zero or another unbounded source.
    A directory exercises the same non-regular-file guard portably.
    """
    client, _ = insecure_pair

    response = client.get(f"/download/{tmp_path}")
    assert response.status_code == 400
    assert response.json() == {"error": "Only regular files can be downloaded"}


def _deltas(body):
    """Extract the streamed delta content strings, skipping the [DONE] sentinel."""
    deltas = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            continue
        deltas.append(json.loads(payload)["choices"][0]["delta"]["content"])
    return deltas


def _frames(body):
    """Extract every decoded SSE frame from a response body, skipping [DONE]."""
    frames = []
    for line in body.splitlines():
        if line.startswith("data: ") and line[len("data: ") :] != "[DONE]":
            frames.append(json.loads(line[len("data: ") :]))
    return frames


def _code_stream_pair(server_pair, chunks):
    """Point a server's interpreter at a canned run-code chunk stream."""
    _, interpreter = server_pair
    interpreter.messages = [
        {
            "role": "assistant",
            "type": "code",
            "format": "python",
            "content": "print(1)",
        }
    ]
    interpreter._respond_and_store = mock.MagicMock(return_value=iter(chunks))
    return interpreter


def test_stream_wraps_generated_code_in_a_markdown_fence(client, server_pair):
    """Code start/end chunks bracket the code as a fenced block.

    An OpenAI-compatible client renders the deltas verbatim, so without the
    fences a caller would display bare source with no code block around it.
    """
    _code_stream_pair(
        server_pair,
        [
            {"role": "assistant", "type": "code", "start": True, "format": "python"},
            {"role": "assistant", "type": "code", "content": "print(1)", "format": "python"},
            {"role": "assistant", "type": "code", "end": True, "format": "python"},
        ],
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )

    assert _deltas(response.text) == ["```python\n", "print(1)", "\n```\n"]


def test_stream_fence_names_the_chunk_language(client, server_pair):
    """The opening fence carries the chunk's own format, not a fixed language.

    Code streamed as javascript has to be labelled as such or a client will
    highlight Python that is not Python.
    """
    _code_stream_pair(
        server_pair,
        [
            {"role": "assistant", "type": "code", "start": True, "format": "javascript"},
            {"role": "assistant", "type": "code", "end": True, "format": "javascript"},
        ],
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )

    assert _deltas(response.text)[0] == "```javascript\n"


def test_stream_skips_chunks_with_nothing_to_render(client, server_pair):
    """A chunk with no content, no fence marker and no message role emits no frame.

    Carriage such as active_line updates and bare end-of-stream markers would
    otherwise reach the client as empty deltas and blank out the rendered message.
    """
    _code_stream_pair(
        server_pair,
        [
            {"role": "assistant", "type": "message", "content": "visible"},
            {
                "role": "output",
                "type": "console",
                "format": "active_line",
                "content": "ls -la",
            },
            {"role": "assistant", "type": "message"},
        ],
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )

    assert _deltas(response.text) == ["visible"]


def test_stream_breaks_on_a_chunk_with_no_type(client, server_pair):
    """A chunk missing `type` raises inside the generator and truncates the stream.

    The generator reads chunk["type"] unguarded on every chunk, so a producer that
    omits the field kills the response mid-flight. Headers are already sent by then,
    so the caller sees a truncated 200 rather than an error. Pinned as-is: this
    campaign is characterization only, and the fix belongs with the producer that
    should always set `type`.
    """
    _code_stream_pair(
        server_pair,
        [
            {"role": "assistant", "type": "message", "content": "visible"},
            {"role": "output", "format": "active_line", "content": "ls -la"},
        ],
    )

    with pytest.raises(KeyError):
        client.post(
            "/openai/chat/completions",
            json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
        )


def test_stream_frames_carry_the_openai_chunk_envelope(client, server_pair):
    """Each frame identifies itself as a chat.completion.chunk echoing the request model.

    Clients switch on `object` to tell a chunk from a terminal response, and some
    display the `model` field, so both have to be present and correct (issue #366).
    """
    _code_stream_pair(
        server_pair,
        [{"role": "assistant", "type": "message", "content": "hi"}],
    )

    response = client.post(
        "/openai/chat/completions",
        json={
            "messages": [{"role": "user", "content": "yes"}],
            "model": "gpt-4o-mini",
            "stream": True,
        },
    )

    frame = _frames(response.text)[0]
    assert frame["object"] == "chat.completion.chunk"
    assert frame["model"] == "gpt-4o-mini"
    assert isinstance(frame["created"], (int, float))


def test_stream_frame_ids_increase_with_each_chunk(client, server_pair):
    """Frame ids follow the source chunk index so a client can detect gaps.

    A repeated or reset id would make a client believe a chunk was retransmitted
    and duplicate content it has already rendered.
    """
    _code_stream_pair(
        server_pair,
        [
            {"role": "assistant", "type": "message", "content": "one"},
            {"role": "assistant", "type": "message", "content": "two"},
        ],
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )

    assert [frame["id"] for frame in _frames(response.text)] == [0, 1]


def test_stream_is_served_as_event_stream(client, server_pair):
    """The streaming response is typed text/event-stream (issue #366)."""
    _code_stream_pair(
        server_pair,
        [{"role": "assistant", "type": "message", "content": "hi"}],
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )

    assert response.headers["content-type"].startswith("text/event-stream")


def test_stream_ends_with_a_done_sentinel(client, server_pair):
    """The stream terminates with a `data: [DONE]` frame (issue #366)."""
    _code_stream_pair(
        server_pair,
        [{"role": "assistant", "type": "message", "content": "hi"}],
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )

    assert response.text.rstrip().endswith("data: [DONE]")


def test_non_stream_envelope_echoes_the_requested_model(client, server_pair):
    """A non-streaming reply reports the model the caller asked for.

    Clients route on the model name, so answering with a hardcoded one would make
    every request look like it came from the same backend.
    """
    _, interpreter = server_pair

    def _turn():
        interpreter.messages.append(
            {"role": "assistant", "type": "message", "content": "hi"}
        )
        return iter([{"role": "assistant", "type": "message", "content": "hi"}])

    interpreter._respond_and_store = mock.MagicMock(side_effect=_turn)

    response = client.post(
        "/openai/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "model": "gpt-4o-mini",
        },
    )

    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "gpt-4o-mini"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "hi"}


def test_non_stream_model_defaults_to_default_model(client, server_pair):
    """Omitting the model yields the documented `default-model` placeholder.

    A different default would be echoed straight back to the caller, so the
    placeholder is part of the request contract.
    """
    _, interpreter = server_pair

    def _turn():
        interpreter.messages.append(
            {"role": "assistant", "type": "message", "content": "hi"}
        )
        return iter([{"role": "assistant", "type": "message", "content": "hi"}])

    interpreter._respond_and_store = mock.MagicMock(side_effect=_turn)

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )

    assert response.json()["model"] == "default-model"


def test_stream_model_echoes_the_request(client, server_pair):
    """Streaming frames echo the requested model like the non-streaming path (issue #366)."""
    _code_stream_pair(
        server_pair,
        [{"role": "assistant", "type": "message", "content": "hi"}],
    )

    response = client.post(
        "/openai/chat/completions",
        json={
            "messages": [{"role": "user", "content": "yes"}],
            "model": "gpt-4o-mini",
            "stream": True,
        },
    )

    assert _frames(response.text)[0]["model"] == "gpt-4o-mini"


def test_confirmation_does_not_ask_when_auto_run_is_on(client, server_pair):
    """With auto_run enabled a confirmation is not turned into a prompt.

    The code is already authorised to run, so asking "do you want to run this
    code?" would stall an unattended caller on a question it cannot answer.
    """
    _, interpreter = server_pair
    interpreter.auto_run = True
    interpreter._respond_and_store = mock.MagicMock(
        return_value=iter(
            [
                {
                    "role": "computer",
                    "type": "confirmation",
                    "content": {"format": "python", "content": "print(1)"},
                }
            ]
        )
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "yes"}], "stream": True},
    )

    assert "Do you want to run this code?" not in response.text


def test_stream_stops_when_the_stop_flag_is_set_mid_response(client, server_pair):
    """A stop raised after the first chunk ends the stream there.

    The chunk already in hand is dropped rather than forwarded, so an interrupted
    turn does not leak a partial delta the caller never cancelled.
    """
    _, interpreter = server_pair
    interpreter.auto_run = False

    def turn_with_stop():
        """Yield one message chunk, then raise the stop flag before the next."""
        yield {"role": "assistant", "type": "message", "content": "first"}
        interpreter.stop_event.set()
        yield {"role": "assistant", "type": "message", "content": "dropped"}

    interpreter._respond_and_store = mock.MagicMock(side_effect=turn_with_stop)

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    )

    assert _deltas(response.text) == ["first"]


def test_silent_model_is_nudged_with_escalating_prompts(client, server_pair):
    """A model that returns nothing is retried with progressively blunter prompts.

    This is the recovery path for a silent provider, so both the number of
    attempts and their distinctness matter: repeating one prompt would make the
    retries useless.
    """
    _, interpreter = server_pair
    interpreter.auto_run = False
    interpreter._respond_and_store = mock.MagicMock(side_effect=lambda: iter([]))

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    )

    assert interpreter._respond_and_store.call_count == 6
    nudges = [
        m["content"]
        for m in interpreter.messages
        if m.get("role") == "user" and m.get("content") != "hello"
    ]
    assert len(nudges) == 5
    assert len(set(nudges)) == 5
    assert nudges[0] == "Just say something, anything."


def test_nudge_loop_stops_as_soon_as_a_reply_arrives(client, server_pair):
    """A reply on the first attempt means no further nudges are sent.

    Otherwise every answered request would pay for the whole retry ladder and
    leave six spurious turns in the transcript.
    """
    _, interpreter = server_pair
    interpreter.auto_run = False
    interpreter._respond_and_store = mock.MagicMock(
        return_value=iter(
            [{"role": "assistant", "type": "message", "content": "hi"}]
        )
    )

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    )

    assert "hi" in response.text
    assert interpreter._respond_and_store.call_count == 1


def test_context_mode_accumulates_plain_message(client, server_pair):
    """With context mode enabled, an ordinary message accumulates without replying.

    #324 moved the context_mode check into the path a real request takes,
    so the flag now gates dispatch: background turns are stored and return
    without driving the model until {START} arrives.
    """
    _, interpreter = server_pair
    interpreter._respond_and_store = mock.MagicMock(
        side_effect=lambda: iter(
            [{"role": "assistant", "type": "message", "content": "hi"}]
        )
    )
    # Reset the global so the 6-second window check doesn't fall through
    # due to a prior test having set last_start_time recently.
    import interpreter.core.async_core as async_core
    async_core.last_start_time = 0
    client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "{CONTEXT_MODE_ON}"}]},
    )
    assert interpreter.context_mode is True

    response = client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )

    assert response.status_code == 200
    assert interpreter._respond_and_store.call_count == 0
    assert any(
        m.get("role") == "user" and m.get("content") == "hello"
        for m in interpreter.messages
    )


def test_content_that_is_neither_text_nor_a_list_is_rejected(client, server_pair):
    """Only str and list message content is accepted, closing off the other branch.

    Every other JSON type fails validation, which is what makes the context-mode
    branch below the str/list dispatch unreachable. Pinned so that if the schema
    ever widens, this test is the one that notices the branch became reachable.
    """
    _, interpreter = server_pair
    interpreter._respond_and_store = mock.MagicMock(
        side_effect=lambda: iter(
            [{"role": "assistant", "type": "message", "content": "hi"}]
        )
    )

    for content in (123, 4.5, True, None, {"text": "hi"}):
        response = client.post(
            "/openai/chat/completions",
            json={"messages": [{"role": "user", "content": content}]},
        )
        assert response.status_code == 422, content

    assert interpreter._respond_and_store.call_count == 0


def _post(client, content):
    """POST one user turn to the OpenAI-compatible endpoint."""
    return client.post(
        "/openai/chat/completions",
        json={"messages": [{"role": "user", "content": content}]},
    )


def _counting_interpreter(interpreter):
    """Replace chat() with a recorder so a test can see whether it was called.

    Whether the endpoint invokes chat() at all is the whole question for context
    mode: replying is what chat() drives.

    The stub still returns a well-formed reply, because the endpoint indexes the
    result (`messages[-1]`) and an empty list makes it raise IndexError instead of
    the behaviour under test.
    """
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return [{"role": "assistant", "content": "ok"}]

    interpreter._respond_and_store = mock.MagicMock(side_effect=record)
    return calls


def test_context_mode_on_is_accepted_and_sets_the_flag(client, server_pair):
    """`{CONTEXT_MODE_ON}` is recognised and flips context_mode.

    The toggle itself works. What does not work is anything reading it, which is
    what the next three tests pin.
    """
    _, interpreter = server_pair
    _counting_interpreter(interpreter)

    # The flag is reset before each alias is tried. Leaving it True from the
    # previous toggle makes an alias that no longer exists indistinguishable from
    # one that works: an unrecognised token is just appended as a message and the
    # stale True survives. Same for clearing, which needs a pre-set True to be
    # observable at all.
    for on_token, off_token in (
        ("{CONTEXT_MODE_ON}", "{CONTEXT_MODE_OFF}"),
        ("{REQUIRE_START_ON}", "{REQUIRE_START_OFF}"),
    ):
        interpreter.context_mode = False
        assert _post(client, on_token).status_code == 200
        assert interpreter.context_mode is True, f"{on_token} should enable context mode"

        interpreter.context_mode = True
        assert _post(client, off_token).status_code == 200
        assert interpreter.context_mode is False, f"{off_token} should disable context mode"


def test_context_mode_does_not_reply_to_ordinary_context():
    """With context mode on, a context line must not be answered (issue #324).

    Context mode exists so an always-listening client can stream background
    context in without the assistant replying to every fragment — only `{START}`
    should produce output (fixed in #436: the flag is now read on the real
    request path instead of sitting behind an unreachable branch).
    """
    interpreter = AsyncInterpreter()
    client = TestClient(Server(interpreter).app)
    calls = _counting_interpreter(interpreter)

    _post(client, "{CONTEXT_MODE_ON}")
    calls.clear()

    _post(client, "I am reading a file about pandas.")
    assert calls == [], "context mode should accumulate silently, not drive a turn"


def test_start_token_is_consumed_and_answers_accumulated_context():
    """`{START}` is consumed as a trigger, not stored as a message (issue #324).

    In context mode `{START}` answers whatever context has accumulated: the
    marker never lands in history as a user turn, and the response is driven
    (fixed in #436 — the marker used to fall into the plain-str branch and
    sit in history as literal text while the stripping branch never ran).
    """
    interpreter = AsyncInterpreter()
    client = TestClient(Server(interpreter).app)
    calls = _counting_interpreter(interpreter)

    _post(client, "{CONTEXT_MODE_ON}")
    _post(client, "I am reading a file about pandas.")
    calls.clear()

    _post(client, "{START}")

    stored = [m.get("content") for m in interpreter.messages]
    assert "{START}" not in stored, "the marker is consumed, not stored"
    assert len(calls) == 1, "one answer turn is driven for the accumulated context"
