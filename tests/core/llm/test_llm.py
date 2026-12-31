import sys
import threading
import time

import requests
from types import SimpleNamespace
from unittest import mock

import pytest
from interpreter.core.llm import llm as llm_module

from interpreter import OpenInterpreter
from interpreter.core.llm.llm import (
    Llm,
    SuppressDebugFilter,
    _auxiliary_title_request_context,
    _auxiliary_title_token_count,
    _get_title_encoding,
    _title_text_token_count,
    _trim_auxiliary_title_messages,
)
from tests.helpers import TEST_LLM_MODEL


class _LocalTitleEncoding:
    """Deterministic one-token-per-UTF-8-byte encoder for title budget tests."""

    def encode(self, text, disallowed_special=()):
        return list(text.encode("utf-8"))


_LOCAL_TITLE_ENCODING = _LocalTitleEncoding()


@pytest.fixture(autouse=True)
def _use_local_title_encoding(monkeypatch):
    """Keep title counting tests local and independent of tiktoken downloads."""
    monkeypatch.setattr(
        "interpreter.core.llm.llm._get_title_encoding",
        lambda *_args, **_kwargs: _LOCAL_TITLE_ENCODING,
    )


def _title_count(messages):
    return _auxiliary_title_token_count(
        messages, encoding=_LOCAL_TITLE_ENCODING
    )


@pytest.fixture(autouse=True)
def _isolate_litellm_drop_params():
    """fixed_litellm_completions mutates the process-global litellm.drop_params;
    restore it after each test so it can't leak between tests."""
    import litellm

    original = getattr(litellm, "drop_params", None)
    yield
    litellm.drop_params = original

_MESSAGES = [
    {"role": "system", "type": "message", "content": "system"},
    {"role": "user", "type": "message", "content": "hello"},
]


def _run_title(llm, messages, **kwargs):
    with _auxiliary_title_request_context():
        return list(llm.run(messages, **kwargs))


def _run_maybe_auxiliary(llm, messages, auxiliary):
    if auxiliary:
        return _run_title(llm, messages)
    return list(llm.run(messages))


def _capture_llm_params(interpreter, temperature):
    interpreter.llm.temperature = temperature
    interpreter.llm.supports_functions = True
    interpreter.llm.supports_vision = False
    interpreter.llm._is_loaded = True
    interpreter.llm.model = TEST_LLM_MODEL

    captured = {}

    def capture_params(llm, params):
        captured["params"] = params
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm.run_tool_calling_llm", side_effect=capture_params
    ):
        list(interpreter.llm.run(_MESSAGES))

    return captured["params"]


def test_temperature_zero_is_sent_to_llm_api():
    """temperature=0.0 must reach the API; `if self.temperature:` skipped it (falsy)."""

    params = _capture_llm_params(OpenInterpreter(), 0.0)
    assert params["temperature"] == 0.0


def test_temperature_none_omitted_from_llm_api():
    """Unset temperature must not be sent; API should use its own default."""
    params = _capture_llm_params(OpenInterpreter(), None)
    assert "temperature" not in params


def test_suppress_debug_filter_blocks_cost_map_messages():
    """SuppressDebugFilter hides LiteLLM cost-map debug noise from logs."""
    filt = SuppressDebugFilter()
    record = mock.Mock()
    record.getMessage.return_value = "loading cost map data"
    assert filt.filter(record) is False
    record.getMessage.return_value = "normal log line"
    assert filt.filter(record) is True


def test_llm_clamps_max_tokens_to_context_window():
    """max_tokens is capped to context_window // 2 before calling the API."""
    interpreter = SimpleNamespace(
        shrink_images=True,
        display_message=mock.Mock(),
        computer=SimpleNamespace(vision=SimpleNamespace(query=mock.Mock())),
        os=False,
        verbose=False,
        debug=False,
    )
    llm = Llm(interpreter)
    llm._is_loaded = True
    llm.context_window = 1000
    llm.max_tokens = 5000
    llm.supports_functions = False
    llm.supports_vision = False

    messages = [{"role": "system", "type": "message", "content": "sys"}]

    with mock.patch.object(llm, "load"):
        with mock.patch(
            "interpreter.core.llm.llm.convert_to_openai_messages",
            return_value=[{"role": "system", "content": "sys"}],
        ):
            with mock.patch("interpreter.core.llm.llm.tt.trim", return_value=([], {})):
                with mock.patch(
                    "interpreter.core.llm.llm.run_text_llm", return_value=iter([])
                ):
                    list(llm.run(messages))
    assert llm.max_tokens == 200


def test_llm_run_requires_system_first():
    """llm.run rejects message lists that do not start with a system message."""
    interpreter = SimpleNamespace(
        shrink_images=True,
        display_message=mock.Mock(),
        computer=SimpleNamespace(vision=SimpleNamespace(query=mock.Mock())),
    )
    llm = Llm(interpreter)
    with pytest.raises(AssertionError, match="system"):
        list(llm.run([{"role": "user", "type": "message", "content": "hi"}]))


def _interp(**attrs):
    interp = SimpleNamespace(
        shrink_images=True,
        os=False,
        verbose=False,
        debug=False,
        display_message=mock.Mock(),
        computer=SimpleNamespace(
            vision=SimpleNamespace(
                query=mock.Mock(return_value="description"),
                ocr=mock.Mock(return_value="ocr text"),
            ),
            import_computer_api=True,
        ),
    )
    for name, value in attrs.items():
        setattr(interp, name, value)
    return interp


def _run_capture(llm, messages, function_calling=True, **run_kwargs):
    """Run llm.run() with the LLM plumbing stubbed out and return a dict whose
    "params" key holds the params that would be sent to the underlying runner."""
    target = "run_tool_calling_llm" if function_calling else "run_text_llm"
    captured = {}

    def fake_run(llm_obj, params):
        captured["params"] = params
        return iter(())

    with mock.patch(f"interpreter.core.llm.llm.{target}", side_effect=fake_run):
        with mock.patch(
            "interpreter.core.llm.llm.convert_to_openai_messages",
            side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
        ):
            with mock.patch(
                "interpreter.core.llm.llm.tt.trim", side_effect=lambda msgs, **kwargs: msgs
            ):
                list(llm.run(messages, **run_kwargs))
    return captured


def test_run_remaps_claude_35_model():
    """llm.run rewrites legacy claude-3.5 model names before calling the API."""
    llm = Llm(_interp())
    llm.model = "claude-3.5"
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False

    captured = _run_capture(
        llm,
        [
            {"role": "system", "type": "message", "content": "s"},
            {"role": "user", "type": "message", "content": "hi"},
        ],
    )

    assert captured["params"]["model"] == "claude-sonnet-4-6"
    assert llm.model == "claude-sonnet-4-6"


def test_run_dispatches_to_text_runner_without_functions():
    """llm.run uses the text runner when the model doesn't support functions."""
    llm = Llm(_interp())
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False

    captured = _run_capture(
        llm,
        [
            {"role": "system", "type": "message", "content": "s"},
            {"role": "user", "type": "message", "content": "hi"},
        ],
        function_calling=False,
    )

    assert captured["params"]["stream"] is True
    assert captured["params"]["messages"][0]["content"] == "hi"


def test_run_includes_optional_llm_params():
    """llm.run forwards api_key/api_base/api_version/max_tokens/temperature."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    llm.api_key = "key"
    llm.api_base = "http://x"
    llm.api_version = "2024"
    llm.max_tokens = 100
    llm.temperature = 0.5

    captured = _run_capture(
        llm,
        [
            {"role": "system", "type": "message", "content": "s"},
            {"role": "user", "type": "message", "content": "hi"},
        ],
    )

    params = captured["params"]
    assert params["api_key"] == "key"
    assert params["api_base"] == "http://x"
    assert params["api_version"] == "2024"
    assert params["max_tokens"] == 100
    assert params["temperature"] == 0.5


def test_run_max_tokens_override_is_per_call():
    """A per-call max_tokens override is sent without mutating the shared limit."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.max_tokens = 100

    captured = _run_capture(
        llm,
        [
            {"role": "system", "type": "message", "content": "s"},
            {"role": "user", "type": "message", "content": "ping"},
        ],
        function_calling=False,
        max_tokens=1,
    )

    assert captured["params"]["max_tokens"] == 1
    assert llm.max_tokens == 100


def test_run_sends_reasoning_effort_to_openrouter():
    """reasoning_effort reaches the API, including OpenRouter's extra_body shape."""
    llm = Llm(_interp())
    llm._is_loaded = True
    llm.model = "openrouter/~deepseek/deepseek-flash-latest"
    llm.supports_functions = True
    llm.supports_vision = False
    llm.context_window = 128000
    llm.max_tokens = 100
    llm.reasoning_effort = "low"

    params = _run_capture(
        llm,
        [
            {"role": "system", "type": "message", "content": "s"},
            {"role": "user", "type": "message", "content": "hi"},
        ],
    )["params"]

    assert params["reasoning_effort"] == "low"
    assert params["extra_body"]["reasoning"]["effort"] == "low"


def test_run_sends_reasoning_effort_without_openrouter_extra_body():
    """Non-OpenRouter providers get the top-level parameter only."""
    llm = Llm(_interp())
    llm._is_loaded = True
    llm.model = "deepseek/deepseek-v4.1-flash"
    llm.supports_functions = True
    llm.supports_vision = False
    llm.context_window = 128000
    llm.max_tokens = 100
    llm.reasoning_effort = "low"

    params = _run_capture(
        llm,
        [
            {"role": "system", "type": "message", "content": "s"},
            {"role": "user", "type": "message", "content": "hi"},
        ],
    )["params"]

    assert params["reasoning_effort"] == "low"
    assert "extra_body" not in params


def test_run_never_sends_a_conversation_id():
    """llm.run must not attach a conversation_id to the request.

    conversation_id only ever existed to group chats for the hosted `i` model,
    which was removed. Sending it to arbitrary providers leaks an internal
    session identifier and confuses providers that do not know the field.
    """
    interp = _interp()
    interp.conversation_id = "conv-1"
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False

    captured = _run_capture(
        llm,
        [
            {"role": "system", "type": "message", "content": "s"},
            {"role": "user", "type": "message", "content": "hi"},
        ],
    )

    assert "conversation_id" not in captured["params"]


def test_run_auto_detects_function_support():
    """llm.run queries litellm to decide function support when unset."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = None
    llm.supports_vision = False

    with mock.patch(
        "interpreter.core.llm.llm.litellm.supports_function_calling",
        return_value=True,
    ):
        captured = _run_capture(
            llm,
            [
                {"role": "system", "type": "message", "content": "s"},
                {"role": "user", "type": "message", "content": "hi"},
            ],
        )

    assert llm.supports_functions is True
    assert "messages" in captured["params"]


def test_run_trims_images_in_os_mode_to_last_two():
    """In OS mode llm.run keeps only the last two image messages."""
    interp = _interp(os=True, verbose=True)
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = True
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "image", "content": "0"},
        {"role": "user", "type": "image", "content": "1"},
        {"role": "user", "type": "image", "content": "2"},
    ]

    _run_capture(llm, messages)

    remaining = [m["content"] for m in messages if m["type"] == "image"]
    assert remaining == ["1", "2"]


def test_run_trims_middle_images_outside_os_mode():
    """llm.run keeps the first and last two image messages, dropping the middle."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = True
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "image", "content": "0"},
        {"role": "user", "type": "image", "content": "1"},
        {"role": "user", "type": "image", "content": "2"},
        {"role": "user", "type": "image", "content": "3"},
        {"role": "user", "type": "image", "content": "4"},
    ]

    _run_capture(llm, messages)

    remaining = [m["content"] for m in messages if m["type"] == "image"]
    assert remaining == ["0", "3", "4"]


def test_run_renders_path_image_for_non_vision_model():
    """Without vision support, llm.run replaces a path image with a text
    description from the vision renderer plus OCR."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    img_msg = {
        "role": "user",
        "type": "image",
        "format": "path",
        "content": "/tmp/x.png",
    }
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        img_msg,
    ]

    _run_capture(llm, messages)

    assert img_msg["format"] == "description"
    assert "description" in img_msg["content"]
    assert "ocr text" in img_msg["content"]
    assert "The image I'm referring to" in img_msg["content"]
    interp.display_message.assert_any_call("\n  *Viewing image...*\n")


def test_run_import_error_on_vision_blanks_image():
    """llm.run blanks the image content when the vision renderer exists but
    raises ImportError."""
    interp = _interp()
    interp.computer.vision.query.side_effect = ImportError
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    img_msg = {"role": "user", "type": "image", "format": "path", "content": "/tmp/x.png"}
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        img_msg,
    ]

    _run_capture(llm, messages)

    assert img_msg["format"] == "description"
    assert img_msg["content"] == ""


def test_model_setter_resets_load_state():
    """Assigning a new model marks the LLM as needing a reload."""
    llm = Llm(_interp())
    llm._is_loaded = True
    llm.model = "gpt-4o"
    assert llm._is_loaded is False


def test_load_fetches_context_window_from_litellm():
    """llm.load fills in context_window/max_tokens from litellm's model info."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "gpt-4o"
    llm.context_window = None
    llm.max_tokens = None
    with mock.patch(
        "interpreter.core.llm.llm.litellm.get_model_info",
        return_value={"max_input_tokens": 8000, "max_output_tokens": 4000},
    ):
        llm.load()

    assert llm.context_window == 8000
    assert llm.max_tokens == 1600


def test_load_fallback_defers_context_publication_when_context_changes():
    """A concurrent context change is not overwritten by litellm fallback info."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "unknown-model"
    llm.context_window = None
    llm.max_tokens = None

    def lookup(**_kwargs):
        llm.context_window = 4000
        return {"max_input_tokens": 128000, "max_output_tokens": 8192}

    with mock.patch(
        "interpreter.core.llm.llm.litellm.get_model_info", side_effect=lookup
    ):
        assert llm.load() is True

    assert llm.context_window == 4000
    assert llm.max_tokens == 800


def test_load_fallback_does_not_publish_after_model_change():
    """Fallback limits are discarded if another caller switches models during lookup."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "unknown-model"
    llm.context_window = None
    llm.max_tokens = None

    def lookup(**_kwargs):
        llm.model = "other-model"
        return {"max_input_tokens": 128000, "max_output_tokens": 8192}

    with mock.patch(
        "interpreter.core.llm.llm.litellm.get_model_info", side_effect=lookup
    ):
        assert llm.load() is False

    assert llm.context_window is None
    assert llm.max_tokens is None


def test_load_fallback_keeps_concurrently_configured_max_tokens():
    """Fallback lookup does not overwrite a max_tokens value set during the read."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "unknown-model"
    llm.context_window = None
    llm.max_tokens = None

    def lookup(**_kwargs):
        llm.max_tokens = 77
        return {"max_input_tokens": 128000, "max_output_tokens": 8192}

    with mock.patch(
        "interpreter.core.llm.llm.litellm.get_model_info", side_effect=lookup
    ):
        assert llm.load() is True

    assert llm.context_window == 128000
    assert llm.max_tokens == 77


def test_load_ollama_downloads_and_pings_model():
    """llm.load for an ollama model pulls it if missing, reads its context
    window, and pings it to force a load."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"

    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": []}  # llama3 not downloaded
    show_response = mock.Mock()
    show_response.json.return_value = {"model_info": {"llama3.context_length": 8192}}

    with mock.patch("interpreter.core.llm.llm.requests.get", return_value=tags_response):
        with mock.patch(
            "interpreter.core.llm.llm.requests.post",
            side_effect=[mock.Mock(), show_response],
        ) as post:
            llm.load()

    post.assert_any_call(
        "http://ollama:11434/api/pull", json={"name": "llama3:latest"}
    )
    assert llm.context_window == 8192
    assert llm.max_tokens == 1638
    interp.computer.ai._warm_up_ollama.assert_called_once_with(
        auxiliary_title_request=False
    )
    interp.display_message.assert_any_call("*Model loaded.*\n")


def test_load_ollama_title_warmup_propagates_interrupt_policy():
    """Title warm-up passes the auxiliary request policy to the internal Ollama ping."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    llm.context_window = 8192
    llm.max_tokens = 1638
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}

    with mock.patch("interpreter.core.llm.llm.requests.get", return_value=tags_response):
        llm.load(auxiliary_title_request=True)

    interp.computer.ai._warm_up_ollama.assert_called_once_with(
        auxiliary_title_request=True
    )


def test_load_ollama_title_startup_requests_are_bounded():
    """Title warm-up bounds metadata requests and never pulls a missing model."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {
        "model_info": {"llama3.context_length": 8192}
    }

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ) as get, mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ) as post:
        llm.load(auxiliary_title_request=True)

    get.assert_called_once()
    assert get.call_args.args == ("http://ollama:11434/api/tags",)
    assert get.call_args.kwargs["stream"] is True
    assert 0 < get.call_args.kwargs["timeout"] <= 10
    assert len(post.call_args_list) == 1
    show_call = post.call_args_list[0]
    assert show_call.args == ("http://ollama:11434/api/show",)
    assert show_call.kwargs["json"] == {"name": "llama3:latest"}
    assert show_call.kwargs["stream"] is True
    assert 0 < show_call.kwargs["timeout"] <= 10


def test_load_ollama_stale_show_does_not_publish_or_restore_over_selection():
    """A model chosen during /api/show loads later with only its own limits."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {
        "models": [{"name": "llama3:latest"}, {"name": "qwen3:latest"}]
    }
    stale_show = mock.Mock()
    stale_show.json.return_value = {
        "model_info": {"llama3.context_length": 8192}
    }
    replacement_show = mock.Mock()
    replacement_show.json.return_value = {
        "model_info": {"qwen3.context_length": 4096}
    }
    show_calls = 0

    def post(url, **kwargs):
        nonlocal show_calls
        if url.endswith("/api/show"):
            show_calls += 1
            if show_calls == 1:
                llm.model = "ollama/qwen3"
                return stale_show
            return replacement_show
        return mock.Mock()

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch("interpreter.core.llm.llm.requests.post", side_effect=post):
        assert llm.load() is False
        assert llm.model == "ollama/qwen3"
        assert llm.context_window is None
        assert llm.max_tokens is None
        assert llm._is_loaded is False
        interp.computer.ai._warm_up_ollama.assert_not_called()

        assert llm.load() is True

    assert llm.model == "ollama/qwen3:latest"
    assert llm.context_window == 4096
    assert llm.max_tokens == 819
    interp.computer.ai._warm_up_ollama.assert_called_once_with(
        auxiliary_title_request=False
    )


def test_load_ollama_title_missing_model_does_not_download():
    """A generated title fails without provisioning a missing Ollama model."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": []}

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch("interpreter.core.llm.llm.requests.post") as post:
        assert llm.load(auxiliary_title_request=True, announce=False) is False

    post.assert_not_called()
    interp.computer.ai._warm_up_ollama.assert_not_called()
    assert llm._is_loaded is False


def test_load_ollama_title_startup_timeout_is_retryable():
    """A title startup timeout propagates without terminating and leaves load retryable."""
    import requests

    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", side_effect=requests.Timeout("slow")
    ):
        with pytest.raises(requests.Timeout):
            llm.load(auxiliary_title_request=True)

    assert llm._is_loaded is False
    interp.display_message.assert_not_called()
    interp.computer.ai._warm_up_ollama.assert_not_called()


def test_load_ollama_title_warmup_keyboard_interrupt_propagates():
    """Ctrl-C during title warm-up propagates and restores retryable readiness."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(
        _warm_up_ollama=mock.Mock(side_effect=KeyboardInterrupt)
    )
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    llm.context_window = 8192
    llm.max_tokens = 1638
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}

    with mock.patch("interpreter.core.llm.llm.requests.get", return_value=tags_response):
        with pytest.raises(KeyboardInterrupt):
            llm.load(auxiliary_title_request=True)

    assert llm._is_loaded is False
    assert llm.max_tokens == 1638


def test_load_ollama_ping_failure_restores_max_tokens_and_readiness():
    """A failed Ollama warm-up ping preserves max_tokens and allows a retry load."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(
        _warm_up_ollama=mock.Mock(side_effect=RuntimeError("ping failed"))
    )
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    llm.context_window = 8192
    llm.max_tokens = 1638
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}

    with mock.patch("interpreter.core.llm.llm.requests.get", return_value=tags_response):
        with pytest.raises(RuntimeError, match="ping failed"):
            llm.load()

    assert llm.max_tokens == 1638
    assert llm._is_loaded is False


def test_load_ollama_exits_when_ollama_unreachable():
    """llm.load exits (SystemExit) with a download hint when ollama isn't
    reachable."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    with mock.patch(
        "interpreter.core.llm.llm.requests.get", side_effect=Exception("no ollama")
    ):
        with mock.patch("builtins.exit", side_effect=SystemExit):
            with pytest.raises(SystemExit):
                llm.load()

    assert "Ollama not found" in interp.display_message.call_args[0][0]
    assert "ollama.com" in interp.display_message.call_args[0][0]


def test_fixed_litellm_completions_retries_then_raises_first_error():
    """fixed_litellm_completions retries all attempts and re-raises the first error."""
    from interpreter.core.llm.llm import fixed_litellm_completions

    with mock.patch(
        "interpreter.core.llm.llm.litellm.completion",
        side_effect=[RuntimeError(f"failure {i}") for i in range(4)],
    ) as completion:
        with pytest.raises(RuntimeError, match="failure 0"):
            list(fixed_litellm_completions(model="gpt-4o", messages=[]))

    assert completion.call_count == 4


def test_fixed_litellm_completions_uses_dummy_key_on_auth_error():
    """A missing API key triggers one retry with a dummy key."""
    from interpreter.core.llm.llm import fixed_litellm_completions

    auth_error = type("AuthenticationError", (Exception,), {})
    calls = []

    def fake_completion(**params):
        calls.append(params)
        if len(calls) == 1:
            raise auth_error("no key")
        return iter(())

    with mock.patch("interpreter.core.llm.llm.litellm.completion", side_effect=fake_completion):
        with mock.patch(
            "interpreter.core.llm.llm.litellm.exceptions.AuthenticationError", auth_error
        ):
            list(fixed_litellm_completions(model="gpt-4o", messages=[]))

    assert "api_key" not in calls[0]
    assert calls[1]["api_key"] == "x"
    assert len(calls) == 2


def test_fixed_litellm_completions_strips_latest_and_sets_stop_for_local():
    """Local models get stop tokens and :latest suffixes are stripped."""
    from interpreter.core.llm.llm import fixed_litellm_completions

    captured = {}
    with mock.patch(
        "interpreter.core.llm.llm.litellm.completion",
        side_effect=lambda **params: (captured.update(params), iter(()))[1],
    ):
        list(fixed_litellm_completions(model="local-llama3:latest", messages=[], stop=None))

    assert captured["model"] == "local-llama3"
    assert captured["stop"] == ["<|assistant|>", "<|end|>", "<|eot_id|>"]


def test_run_model_i_raises_removal_error():
    """llm.run refuses the removed hosted `i` model with a clear message.

    The hosted `i` model was shut down; its endpoint now accepts requests and
    returns an empty body. Silently pointing at it produced sessions that
    appeared to hang, so the model name must fail fast and name a replacement.
    """
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    llm.model = "i"

    with pytest.raises(ValueError, match="has been removed"):
        _run_capture(
            llm,
            [
                {"role": "system", "type": "message", "content": "s"},
                {"role": "user", "type": "message", "content": "hi"},
            ],
        )

    assert llm.api_base is None
    assert llm.api_key is None
    assert not hasattr(interp, "conversation_id")


def test_run_auto_detects_vision_support_true():
    """llm.run queries litellm to decide vision support when unset (true)."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = None

    with mock.patch("interpreter.core.llm.llm.litellm.supports_vision", return_value=True):
        _run_capture(
            llm,
            [
                {"role": "system", "type": "message", "content": "s"},
                {"role": "user", "type": "message", "content": "hi"},
            ],
        )

    assert llm.supports_vision is True


def test_run_auto_detects_vision_support_false():
    """llm.run queries litellm to decide vision support when unset (false)."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = None

    with mock.patch("interpreter.core.llm.llm.litellm.supports_vision", return_value=False):
        _run_capture(
            llm,
            [
                {"role": "system", "type": "message", "content": "s"},
                {"role": "user", "type": "message", "content": "hi"},
            ],
        )

    assert llm.supports_vision is False


def test_run_auto_detect_vision_falls_back_on_error():
    """llm.run defaults supports_vision to False when litellm's check raises."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = None

    with mock.patch(
        "interpreter.core.llm.llm.litellm.supports_vision", side_effect=Exception
    ):
        _run_capture(
            llm,
            [
                {"role": "system", "type": "message", "content": "s"},
                {"role": "user", "type": "message", "content": "hi"},
            ],
        )

    assert llm.supports_vision is False


def test_run_auto_detect_function_support_falls_back_on_error():
    """llm.run defaults supports_functions to False when litellm's check raises."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = None
    llm.supports_vision = False

    with mock.patch(
        "interpreter.core.llm.llm.litellm.supports_function_calling", side_effect=Exception
    ):
        _run_capture(
            llm,
            [
                {"role": "system", "type": "message", "content": "s"},
                {"role": "user", "type": "message", "content": "hi"},
            ],
            function_calling=False,
        )

    assert llm.supports_functions is False


def test_run_auto_detect_function_support_false():
    """llm.run sets supports_functions False when litellm says the model can't."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = None
    llm.supports_vision = False

    with mock.patch(
        "interpreter.core.llm.llm.litellm.supports_function_calling", return_value=False
    ):
        _run_capture(
            llm,
            [
                {"role": "system", "type": "message", "content": "s"},
                {"role": "user", "type": "message", "content": "hi"},
            ],
            function_calling=False,
        )

    assert llm.supports_functions is False


def test_run_trims_to_context_window_when_max_tokens_unset():
    """With max_tokens unset, llm.run trims to the full context window."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    llm.context_window = 2000
    llm.max_tokens = None

    trim_kwargs = {}
    with mock.patch(
        "interpreter.core.llm.llm.tt.trim",
        side_effect=lambda msgs, **kwargs: (trim_kwargs.update(kwargs), msgs)[1],
    ):
        with mock.patch(
            "interpreter.core.llm.llm.run_tool_calling_llm", return_value=iter(())
        ):
            with mock.patch(
                "interpreter.core.llm.llm.convert_to_openai_messages",
                side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
            ):
                list(
                    llm.run(
                        [
                            {"role": "system", "type": "message", "content": "s"},
                            {"role": "user", "type": "message", "content": "hi"},
                        ]
                    )
                )

    assert trim_kwargs["max_tokens"] == 2000


def test_run_reserves_completion_budget_when_trimming_an_auxiliary_title_request():
    """A title request must leave room in the context window for its own reply.

    With max_tokens unset the prompt is trimmed to the whole context window, but
    a title request still asks for a completion reserve capped at 20% of that
    window. Sending both makes prompt plus completion exceed the window, which
    providers reject, so the auxiliary trim has to subtract the completion
    budget (and LiteLLM's buffer) from the prompt budget. Ordinary turns keep
    the full window.
    """
    trim_max_tokens = {}

    def run_with(auxiliary):
        interp = _interp()
        llm = Llm(interp)
        llm._is_loaded = True
        llm.supports_functions = False
        llm.supports_vision = False
        llm.context_window = 4000
        llm.max_tokens = None
        trim_kwargs = {}

        with mock.patch(
            "interpreter.core.llm.llm.tt.trim",
            side_effect=lambda msgs, **kwargs: (trim_kwargs.update(kwargs), msgs)[1],
        ), mock.patch(
            "interpreter.core.llm.llm._trim_auxiliary_title_messages",
            side_effect=lambda msgs, **kwargs: (trim_kwargs.update(kwargs), msgs)[1],
        ):
            with mock.patch(
                "interpreter.core.llm.llm.run_text_llm", return_value=iter(())
            ):
                with mock.patch(
                    "interpreter.core.llm.llm.convert_to_openai_messages",
                    side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
                ):
                    _run_maybe_auxiliary(
                        llm,
                        [
                            {"role": "system", "type": "message", "content": "s"},
                            {"role": "user", "type": "message", "content": "hi"},
                        ],
                        auxiliary,
                    )
        return trim_kwargs["max_tokens"]

    trim_max_tokens["ordinary"] = run_with(False)
    trim_max_tokens["auxiliary"] = run_with(True)

    assert trim_max_tokens["ordinary"] == 4000
    # 20% completion reserve plus the 25-token buffer, minus the marginal cost
    # of budgeting the system message once.
    system_tokens = _title_count(
        [{"role": "system", "content": "s"}]
    ) - _title_count([])
    assert trim_max_tokens["auxiliary"] == 4000 - 800 - 25 - system_tokens


def test_run_shows_terminal_hint_when_trim_unknown_model():
    """llm.run falls back to 8000 tokens and shows a hint when the model is unknown."""
    interp = _interp(in_terminal_interface=True)
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    llm.context_window = None
    llm.max_tokens = None

    trim_calls = {"count": 0}

    def failing_trim(*args, **kwargs):
        trim_calls["count"] += 1
        if trim_calls["count"] == 1:
            raise Exception("unknown model")
        return [{"role": "user", "content": "hi"}]

    captured = {}
    with mock.patch(
        "interpreter.core.llm.llm.run_tool_calling_llm",
        side_effect=lambda llm_obj, params: (captured.update({"params": params}), iter(()))[1],
    ):
        with mock.patch(
            "interpreter.core.llm.llm.convert_to_openai_messages",
            side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
        ):
            with mock.patch("interpreter.core.llm.llm.tt.trim", side_effect=failing_trim):
                list(
                    llm.run(
                        [
                            {"role": "system", "type": "message", "content": "s"},
                            {"role": "user", "type": "message", "content": "hi"},
                        ]
                    )
                )

    assert "We were unable to determine the context window" in interp.display_message.call_args[0][0]
    assert "interpreter --context_window" in interp.display_message.call_args[0][0]


def test_auxiliary_title_request_trims_unknown_model_without_hint():
    """An automatic title trims with the 8000-token fallback without chatter.

    The title prompt has one user message, which matches the ordinary
    single-message branch that prints the unknown-model hint. An automatic
    title runs after a no-display turn, so that notice would leak into the
    user's stream; the auxiliary request must skip the notice but keep the
    fallback trim and capped output budget.
    """
    interp = _interp(in_terminal_interface=True)
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = None
    llm.max_tokens = None

    trim_calls = []
    captured = {}

    def trim_unknown_then_fallback(msgs, **kwargs):
        trim_calls.append(kwargs)
        return msgs

    def capture_params(llm_obj, params):
        captured["params"] = params
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=capture_params
    ), mock.patch(
        "interpreter.core.llm.llm.convert_to_openai_messages",
        side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
    ), mock.patch(
        "interpreter.core.llm.llm._trim_auxiliary_title_messages",
        side_effect=trim_unknown_then_fallback,
    ):
        _run_title(
            llm,
            [
                {"role": "system", "type": "message", "content": "s"},
                {"role": "user", "type": "message", "content": "hi"},
            ],
        )

    interp.display_message.assert_not_called()
    system_tokens = _title_count(
        [{"role": "system", "content": "s"}]
    ) - _title_count([])
    assert trim_calls[-1]["max_tokens"] == 8000 - 2048 - system_tokens
    assert captured["params"]["max_tokens"] == 2048
    assert captured["params"]["suppress_dummy_key_notice"] is True


def test_run_shows_python_hint_when_trim_unknown_model_not_terminal():
    """The non-terminal fallback hint mentions self.context_window instead."""
    interp = _interp(in_terminal_interface=False)
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    llm.context_window = None
    llm.max_tokens = None

    trim_calls = {"count": 0}

    def failing_trim(*args, **kwargs):
        trim_calls["count"] += 1
        if trim_calls["count"] == 1:
            raise Exception("unknown model")
        return [{"role": "user", "content": "hi"}]

    with mock.patch(
        "interpreter.core.llm.llm.run_tool_calling_llm",
        return_value=iter(()),
    ):
        with mock.patch(
            "interpreter.core.llm.llm.convert_to_openai_messages",
            side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
        ):
            with mock.patch("interpreter.core.llm.llm.tt.trim", side_effect=failing_trim):
                list(
                    llm.run(
                        [
                            {"role": "system", "type": "message", "content": "s"},
                            {"role": "user", "type": "message", "content": "hi"},
                        ]
                    )
                )

    assert "We were unable to determine the context window" in interp.display_message.call_args[0][0]
    assert "self.context_window" in interp.display_message.call_args[0][0]


def test_run_reunites_system_message_when_trim_always_fails():
    """When all trimming fails, llm.run reunites the system message with the messages."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    llm.context_window = 2000
    llm.max_tokens = 1000

    def always_fail(*args, **kwargs):
        raise Exception("trim always fails")

    captured = {}
    with mock.patch(
        "interpreter.core.llm.llm.run_tool_calling_llm",
        side_effect=lambda llm_obj, params: (captured.update({"params": params}), iter(()))[1],
    ):
        with mock.patch(
            "interpreter.core.llm.llm.convert_to_openai_messages",
            side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
        ):
            with mock.patch("interpreter.core.llm.llm.tt.trim", side_effect=always_fail):
                list(
                    llm.run(
                        [
                            {"role": "system", "type": "message", "content": "s"},
                            {"role": "user", "type": "message", "content": "hi"},
                        ]
                    )
                )

    assert captured["params"]["messages"][0] == {"role": "system", "content": "s"}


def test_run_sets_litellm_max_budget():
    """llm.run forwards max_budget to the litellm global budget manager."""
    import interpreter.core.llm.llm as llm_mod

    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    llm.max_budget = 10.0

    with mock.patch.object(llm_mod.litellm, "max_budget", None):
        _run_capture(
            llm,
            [
                {"role": "system", "type": "message", "content": "s"},
                {"role": "user", "type": "message", "content": "hi"},
            ],
        )
        assert llm_mod.litellm.max_budget == 10.0


def test_load_returns_early_when_already_loaded():
    """llm.load is a no-op when the model is already loaded."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.load()
    assert llm._is_loaded is True


def test_load_swallows_get_model_info_error():
    """llm.load leaves context_window None when litellm can't identify the model."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "unknown-model"
    llm.context_window = None
    with mock.patch(
        "interpreter.core.llm.llm.litellm.get_model_info", side_effect=Exception
    ):
        llm.load()
    assert llm.context_window is None


def test_fixed_litellm_completions_drops_unknown_params():
    """litellm.drop_params stays True so unsupported params are dropped."""
    import interpreter.core.llm.llm as llm_mod
    from interpreter.core.llm.llm import fixed_litellm_completions

    with mock.patch.object(
        llm_mod.litellm, "completion", side_effect=lambda **params: iter(())
    ):
        list(fixed_litellm_completions(model="gpt-4o", messages=[]))
    assert llm_mod.litellm.drop_params is True


def test_fixed_litellm_completions_exits_on_keyboard_interrupt():
    """A KeyboardInterrupt during completion calls sys.exit(0)."""
    import interpreter.core.llm.llm as llm_mod
    from interpreter.core.llm.llm import fixed_litellm_completions

    with mock.patch.object(llm_mod.litellm, "completion", side_effect=KeyboardInterrupt):
        with mock.patch.object(
            llm_mod.sys, "exit", side_effect=SystemExit
        ) as exit_mock:
            with pytest.raises(SystemExit):
                list(fixed_litellm_completions(model="gpt-4o", messages=[]))
    # The first KeyboardInterrupt terminates the generator via sys.exit(0);
    # assert it was called exactly once, so retries don't continue silently.
    exit_mock.assert_called_once_with(0)


def test_fixed_litellm_completions_preserves_keyboard_interrupt_for_auxiliary_requests():
    """An auxiliary request aborts only itself when Ctrl-C arrives.

    A title is best-effort and must never end the user's session, so a request
    that sets ``preserve_keyboard_interrupt`` re-raises instead of exiting. The
    flag is not a LiteLLM kwarg and must be stripped before the call.
    """
    import interpreter.core.llm.llm as llm_mod
    from interpreter.core.llm.llm import fixed_litellm_completions

    seen_params = {}

    def interrupt(**params):
        seen_params.update(params)
        raise KeyboardInterrupt

    with mock.patch.object(llm_mod.litellm, "completion", side_effect=interrupt):
        with mock.patch.object(llm_mod.sys, "exit") as exit_mock:
            with pytest.raises(KeyboardInterrupt):
                list(
                    fixed_litellm_completions(
                        model="gpt-4o",
                        messages=[],
                        preserve_keyboard_interrupt=True,
                    )
                )

    exit_mock.assert_not_called()
    assert "preserve_keyboard_interrupt" not in seen_params


def test_run_verbose_logs_image_removal():
    """In verbose mode llm.run logs each removed middle image."""
    interp = _interp(verbose=True)
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = True
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "image", "content": "0"},
        {"role": "user", "type": "image", "content": "1"},
        {"role": "user", "type": "image", "content": "2"},
        {"role": "user", "type": "image", "content": "3"},
    ]

    with mock.patch("interpreter.core.llm.llm.print") as print_mock:
        _run_capture(llm, messages)

    print_mock.assert_any_call("Removing image message!")


def test_run_path_image_without_import_api_has_no_postcursor():
    """Without the computer API, a path image gets no vision-query postcursor."""
    interp = _interp()
    interp.computer.import_computer_api = False
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    img_msg = {"role": "user", "type": "image", "format": "path", "content": "/tmp/x.png"}
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        img_msg,
    ]

    _run_capture(llm, messages)

    assert img_msg["format"] == "description"
    assert "The image I'm referring to" in img_msg["content"]
    assert "computer.vision.query" not in img_msg["content"]


def test_run_base64_image_uses_imagine_precursor():
    """Non-path images get the 'Imagine...' precursor when vision isn't supported."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    img_msg = {
        "role": "user",
        "type": "image",
        "format": "base64",
        "content": "data:image/png;base64,xxx",
    }
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        img_msg,
    ]

    _run_capture(llm, messages)

    assert "Imagine I have just shown you an image" in img_msg["content"]


def test_run_prepends_empty_system_message():
    """llm.run re-adds an empty system message to keep the system role first."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    messages = [
        {"role": "system", "type": "message", "content": ""},
        {"role": "user", "type": "message", "content": "hi"},
    ]

    captured = _run_capture(llm, messages)

    assert captured["params"]["messages"][0]["role"] == "system"
    assert captured["params"]["messages"][0]["content"] == ""

def test_auxiliary_title_request_skips_the_profile_user_template():
    """A title request must not be wrapped in a profile's code-snippet template.

    With the Qwen/Gemma2 profile active the user template asks for a Python
    snippet, so a title request sent through it can come back as code instead
    of a short title. The auxiliary flag has to reach the converter, while
    ordinary user turns keep the template.
    """
    interpreter = SimpleNamespace(
        shrink_images=False,
        os=False,
        verbose=False,
        debug=False,
        in_terminal_interface=False,
        display_message=mock.Mock(),
        user_message_template=(
            "Write a ```python code snippet that would answer this query: {content}"
        ),
        always_apply_user_message_template=False,
        code_output_template="Output:\n{content}",
        empty_code_output_template="(no output)",
        code_output_sender="user",
        computer=SimpleNamespace(
            vision=SimpleNamespace(query=mock.Mock(), ocr=mock.Mock()),
            import_computer_api=False,
        ),
    )
    llm = Llm(interpreter)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False

    captured = {}

    def capture_params(**params):
        captured["params"] = params
        return iter(())

    llm.completions = capture_params
    messages = [
        {"role": "system", "type": "message", "content": "sys"},
        {"role": "user", "type": "message", "content": "Give a title"},
    ]

    _run_title(llm, messages)

    user_contents = [
        message["content"]
        for message in captured["params"]["messages"]
        if message["role"] == "user"
    ]
    assert user_contents == ["Give a title"]
    # ``run_text_llm`` pops the plain-stream and skip-instructions flags before
    # calling completions, so check one that survives: only the auxiliary
    # branch tightens the timeout.
    assert captured["params"]["timeout"] == 120

    with mock.patch(
        "interpreter.core.llm.llm.tt.trim",
        side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
    ):
        list(llm.run(messages))

    user_contents = [
        message["content"]
        for message in captured["params"]["messages"]
        if message["role"] == "user"
    ]
    assert user_contents == [
        "Write a ```python code snippet that would answer this query: Give a title"
    ]
    assert "timeout" not in captured["params"]




def _capture_auxiliary_title_params(
    context_window, max_tokens, user_content="hi", model="gpt-4o", system_content="s"
):
    """Run one auxiliary title request with the trim and runner stubbed."""
    captured = {"params": None, "trim": []}

    def fake_run(llm_obj, params):
        captured["params"] = params
        return iter(())

    def record_trim(msgs, **kwargs):
        captured["trim"].append(kwargs)
        return msgs

    llm = Llm(_interp())
    llm.model = model
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = context_window
    llm.max_tokens = max_tokens

    with mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=fake_run
    ), mock.patch(
        "interpreter.core.llm.llm.convert_to_openai_messages",
        side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
    ), mock.patch(
        "interpreter.core.llm.llm._trim_auxiliary_title_messages",
        side_effect=record_trim,
    ):
        _run_title(
            llm,
            [
                {"role": "system", "type": "message", "content": system_content},
                {"role": "user", "type": "message", "content": user_content},
            ],
        )
    return captured


def test_auxiliary_title_request_uses_the_capped_output_limit():
    """The trim budget and the request must reserve the same capped output.

    With max_tokens set, the title request sends only min(max_tokens, 2048)
    output tokens. Reserving the full max_tokens for trimming would leave a
    prompt too small to carry the transcript.
    """
    captured = _capture_auxiliary_title_params(context_window=10000, max_tokens=3900)

    system_tokens = _title_count(
        [{"role": "system", "content": "s"}]
    ) - _title_count([])
    assert captured["params"]["max_tokens"] == 2048
    assert captured["trim"][-1]["max_tokens"] == 10000 - 2048 - 25 - system_tokens
    assert "system_message" not in captured["trim"][-1]


def test_auxiliary_title_request_skips_when_prompt_cannot_fit():
    """A title request whose minimal prompt exceeds the budget is skipped.

    With max_tokens set, the prompt budget is context_window minus the capped
    output and the 25-token buffer; a transcript that cannot fit inside it
    must not be sent. With max_tokens unset, a window too small to fit the
    title prompt after its scaled reserve and buffer also skips the request.
    """
    oversized = _capture_auxiliary_title_params(
        context_window=3000,
        max_tokens=2048,
        user_content="word " * 1000,
    )
    assert len(oversized["trim"]) == 1
    assert oversized["params"] is None

    too_small = _capture_auxiliary_title_params(context_window=25, max_tokens=None)
    assert too_small["trim"] == []
    assert too_small["params"] is None


def test_auxiliary_title_request_keeps_a_short_transcript_near_budget():
    """A prompt that fits one system copy and a short transcript is sent.

    tokentrim 0.1.13 double-deducts a passed system_message; at the boundary
    where there is room for one copy of the title instructions plus the short
    transcript, trimming must keep the transcript and the guard must count
    the exact provider list.
    """
    system_text = "Title instructions " * 20
    converted = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": "hi"},
    ]
    messages_in = [
        {"role": "system", "type": "message", "content": system_text},
        {"role": "user", "type": "message", "content": "hi"},
    ]
    combined = _title_count(converted)
    system_standalone = _title_count([converted[0]])
    assert combined < 2 * system_standalone

    llm = Llm(_interp())
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = combined + 2048 + 25
    llm.max_tokens = 2048
    captured = {}

    def fake_run(llm_obj, params):
        captured["params"] = params
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=fake_run
    ), mock.patch(
        "interpreter.core.llm.llm.convert_to_openai_messages",
        return_value=converted,
    ):
        _run_title(llm, messages_in)

    assert captured["params"]["messages"] == converted


def test_auxiliary_title_request_accounts_for_listed_model_limit():
    """A listed tokentrim model still reserves output when context_window is unset."""
    from tokentrim.tokentrim import MODEL_MAX_TOKENS

    model = "gpt-3.5-turbo"
    listed_limit = MODEL_MAX_TOKENS[model]
    captured = _capture_auxiliary_title_params(
        context_window=None,
        max_tokens=None,
        model=model,
        user_content="hi",
    )

    system_tokens = _title_count(
        [{"role": "system", "content": "s"}]
    ) - _title_count([])
    assert captured["params"]["max_tokens"] == 2048
    assert len(captured["trim"]) == 1
    assert (
        captured["trim"][0]["max_tokens"]
        == listed_limit - 2048 - 25 - system_tokens
    )
    assert "encoding" in captured["trim"][0]
    assert [m["role"] for m in captured["params"]["messages"]] == [
        "system",
        "user",
    ]


def test_auxiliary_title_request_skips_oversized_listed_model_prompt():
    """A transcript exceeding the listed model's output-adjusted budget is not sent."""
    from tokentrim.tokentrim import MODEL_MAX_TOKENS

    model = "gpt-3.5-turbo"
    captured = _capture_auxiliary_title_params(
        context_window=None,
        max_tokens=None,
        model=model,
        user_content="word " * MODEL_MAX_TOKENS[model],
    )

    assert len(captured["trim"]) == 1
    assert captured["params"] is None


def test_auxiliary_title_request_skips_when_system_alone_exceeds_budget():
    """A positive title budget smaller than one system message is skipped."""
    system_tokens = _title_count(
        [{"role": "system", "content": "s"}]
    ) - _title_count([])
    captured = _capture_auxiliary_title_params(
        context_window=2048 + 25 + system_tokens - 1,
        max_tokens=2048,
    )

    assert captured["trim"] == []
    assert captured["params"] is None


def test_fixed_litellm_completions_suppresses_dummy_key_notice(capsys):
    """A quiet auxiliary request keeps the dummy-key retry off the terminal."""
    import interpreter.core.llm.llm as llm_mod
    from interpreter.core.llm.llm import fixed_litellm_completions

    auth_error = type("AuthenticationError", (Exception,), {})
    calls = []

    def fake_completion(**params):
        calls.append(params)
        if len(calls) == 1:
            raise auth_error("no key")
        return iter(())

    with mock.patch.object(llm_mod.litellm, "completion", side_effect=fake_completion):
        with mock.patch.object(
            llm_mod.litellm.exceptions,
            "AuthenticationError",
            auth_error,
        ):
            with mock.patch.object(llm_mod.logger, "warning") as warning:
                with mock.patch.object(llm_mod.logger, "debug") as debug:
                    list(
                        fixed_litellm_completions(
                            model="gpt-4o",
                            messages=[],
                            suppress_dummy_key_notice=True,
                        )
                    )

    assert calls[1]["api_key"] == "x"
    assert "suppress_dummy_key_notice" not in calls[0]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    warning.assert_not_called()
    debug.assert_called_once()


def test_auxiliary_title_request_skips_function_support_detection():
    """Title requests use the text runner and must not probe or cache function support."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = None
    llm.supports_vision = False
    captured = {}

    def capture_text(_llm, params):
        captured["params"] = params
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm.litellm.supports_function_calling",
        side_effect=AssertionError("should not probe"),
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=capture_text
    ):
        _run_title(llm, _MESSAGES)

    assert llm.supports_functions is None
    assert "conversation_title_plain_stream" in captured["params"]


def test_function_support_probe_propagates_keyboard_interrupt():
    """Ctrl-C during capability detection is not cached as unsupported."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = None
    llm.supports_vision = False
    with mock.patch(
        "interpreter.core.llm.llm.litellm.supports_function_calling",
        side_effect=KeyboardInterrupt,
    ):
        with pytest.raises(KeyboardInterrupt):
            list(llm.run(_MESSAGES))
    assert llm.supports_functions is None


@pytest.mark.parametrize("failure", [RuntimeError("download failed"), KeyboardInterrupt()])
@pytest.mark.parametrize(
    "failing_endpoint, installed_models",
    [
        ("pull", []),
        ("show", [{"name": "llama3:latest"}]),
    ],
)
def test_load_ollama_startup_failure_clears_readiness(
    failing_endpoint, installed_models, failure
):
    """Pull/show failures during Ollama startup clear readiness so the next call retries."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": installed_models}

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", side_effect=failure
    ) as post:
        with pytest.raises(type(failure)):
            llm.load()
    assert post.call_args[0][0].endswith(f"/api/{failing_endpoint}")
    assert llm._is_loaded is False


def test_load_model_info_keyboard_interrupt_clears_readiness():
    """Ctrl-C while querying model info propagates and permits a later load retry."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "unknown-model"
    llm.context_window = None
    with mock.patch(
        "interpreter.core.llm.llm.litellm.get_model_info",
        side_effect=KeyboardInterrupt,
    ):
        with pytest.raises(KeyboardInterrupt):
            llm.load()
    assert llm._is_loaded is False


def test_run_rejects_override_clamped_to_zero_by_tiny_context_window():
    """A positive override that rounds to zero is rejected, not silently omitted."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 4
    llm.max_tokens = 100
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "message", "content": "ping"},
    ]

    with mock.patch(
        "interpreter.core.llm.llm.run_text_llm",
        side_effect=AssertionError("invalid override must not dispatch"),
    ):
        with pytest.raises(ValueError, match="zero after clamping"):
            list(llm.run(messages, max_tokens=5))

    assert llm.max_tokens == 100


def test_run_validates_max_tokens_override_without_mutating_configured_cap(capsys):
    """An invalid configured cap must not distort or be changed by a per-call override."""
    llm = Llm(_interp())
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 1000
    llm.max_tokens = 5000
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "message", "content": "ping"},
    ]

    with _auxiliary_title_request_context():
        captured = _run_capture(
            llm, messages, function_calling=False, max_tokens=1
        )

    assert captured["params"]["max_tokens"] == 1
    assert llm.max_tokens == 5000
    assert "Warning" not in capsys.readouterr().out

    with _auxiliary_title_request_context():
        captured = _run_capture(
            llm, messages, function_calling=False, max_tokens=2000
        )
    assert captured["params"]["max_tokens"] == 200
    assert llm.max_tokens == 5000
    assert "Warning" not in capsys.readouterr().out


def test_run_rejects_nonpositive_max_tokens_override():
    """A nonpositive per-call output cap must fail before any provider dispatch."""
    llm = Llm(_interp())
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    for invalid in (0, -1):
        with pytest.raises(ValueError, match="max_tokens must be positive"):
            list(llm.run(_MESSAGES, max_tokens=invalid))


def test_run_raises_retryable_error_when_ordinary_load_skips_dispatch():
    """An ordinary request must not look like an empty successful turn after skipped startup."""
    llm = Llm(_interp())
    llm._is_loaded = False
    with mock.patch.object(llm, "load", return_value=False):
        with pytest.raises(RuntimeError, match="startup did not dispatch"):
            list(llm.run(_MESSAGES))


def test_run_rejects_public_auxiliary_title_policy_kwarg():
    """A forwarding caller cannot opt into auxiliary conversion through run()."""
    llm = Llm(_interp())
    with pytest.raises(TypeError):
        llm.run(_MESSAGES, auxiliary_title_request=True)


def test_ollama_auto_title_load_suppresses_and_explicit_load_announces(capsys):
    """Automatic title startup is silent; explicit startup announcements still show."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    interp.computer.ai = SimpleNamespace(
        _warm_up_ollama=mock.Mock(return_value="ok")
    )
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {
        "model_info": {"llama3.context_length": 8192}
    }

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ):
        llm.load(auxiliary_title_request=True, announce=False)

    out = capsys.readouterr().out
    assert llm._is_loaded is True
    assert "Loading" not in out
    interp.display_message.assert_not_called()
    interp.computer.ai._warm_up_ollama.assert_called_once_with(
        auxiliary_title_request=True
    )

    llm._is_loaded = False
    llm.context_window = None
    llm.max_tokens = None
    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ):
        llm.load(auxiliary_title_request=True)

    assert "Loading llama3" in capsys.readouterr().out
    interp.display_message.assert_called_once_with("*Model loaded.*\n")


def test_ollama_auto_title_missing_model_stays_silent(capsys):
    """Automatic titling neither downloads a missing model nor announces loading."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    interp.computer.ai = SimpleNamespace(
        _warm_up_ollama=mock.Mock(return_value="ok")
    )
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": []}

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch("interpreter.core.llm.llm.requests.post") as post:
        assert llm.load(auxiliary_title_request=True, announce=False) is False

    out = capsys.readouterr().out
    assert "Downloading" not in out
    assert "Loading" not in out
    interp.display_message.assert_not_called()
    post.assert_not_called()


def test_ollama_title_warmup_skip_is_not_reported_loaded_and_can_retry():
    """A zero-budget title ping stays unloaded until the context window is corrected."""
    from interpreter.core.computer.ai.ai import Ai

    interp = _interp()
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    llm.supports_functions = False
    llm.supports_vision = False
    computer = SimpleNamespace(interpreter=interp)
    computer.ai = Ai(computer)
    interp.llm = llm
    interp.computer.ai = computer.ai
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {
        "model_info": {"llama3.context_length": 26}
    }
    retry_show_response = mock.Mock()
    retry_show_response.json.return_value = {
        "model_info": {"llama3.context_length": 8192}
    }

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm",
        side_effect=AssertionError("skipped warm-up must not dispatch"),
    ):
        llm.load(auxiliary_title_request=True, announce=False)

    assert llm._is_loaded is False
    assert llm.context_window is None
    assert llm.max_tokens is None
    interp.display_message.assert_not_called()

    dispatched = []

    def fake_run_text(llm_obj, params):
        dispatched.append(params)
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=retry_show_response
    ), mock.patch(
        "interpreter.core.llm.llm.convert_to_openai_messages",
        side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=fake_run_text
    ):
        llm.load(auxiliary_title_request=True, announce=False)

    assert llm._is_loaded is True
    assert llm.context_window == 8192
    assert llm.max_tokens == 1638
    assert len(dispatched) == 1
    assert dispatched[0]["max_tokens"] == 1


def test_internal_auxiliary_context_and_no_user_message_short_circuit():
    """The internal context sets the request policy and empty user requests return early."""
    from interpreter.core.llm.llm import _AUXILIARY_REQUEST

    llm = Llm(_interp())
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    messages = [
        {"role": "system", "type": "message", "content": "system only"},
    ]

    with llm._auxiliary_title_request(announce=False):
        assert _AUXILIARY_REQUEST.get() == {"announce": False}
        assert list(llm.run(messages)) == []
    assert _AUXILIARY_REQUEST.get() is None


def test_auxiliary_title_request_clamps_invalid_configured_cap_locally(capsys):
    """Automatic titling neither warns about nor rewrites an invalid configured cap."""
    llm = Llm(_interp())
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 4000
    llm.max_tokens = 5000
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "message", "content": "ping"},
    ]

    with _auxiliary_title_request_context():
        captured = _run_capture(llm, messages, function_calling=False)

    assert "Warning" not in capsys.readouterr().out
    assert llm.max_tokens == 5000
    assert captured["params"]["max_tokens"] <= 800


def test_auxiliary_title_request_propagates_trim_keyboard_interrupt():
    """Ctrl-C during fallback prompt trimming is not swallowed as a trim failure."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = None
    llm.max_tokens = None
    runner = mock.Mock(return_value=iter(()))

    with mock.patch(
        "interpreter.core.llm.llm._trim_auxiliary_title_messages",
        side_effect=KeyboardInterrupt,
    ), mock.patch(
        "interpreter.core.llm.llm.convert_to_openai_messages",
        side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm", runner
    ):
        with pytest.raises(KeyboardInterrupt):
            _run_title(llm, _MESSAGES)

    runner.assert_not_called()


def test_title_run_stops_when_model_load_returns_unsuccessful():
    """A title request must not dispatch after load reports it could not prepare."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = False
    llm.supports_functions = False
    llm.supports_vision = False

    with mock.patch.object(llm, "load", return_value=False), mock.patch(
        "interpreter.core.llm.llm.run_text_llm",
        side_effect=AssertionError("must not dispatch"),
    ):
        with _auxiliary_title_request_context():
            assert list(llm.run(_MESSAGES)) == []


def test_title_tokenizer_failure_uses_conservative_budget_fallback():
    """Tokenizer initialization failure trims with a byte upper bound."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 500
    llm.max_tokens = 100
    messages = [
        {"role": "system", "type": "message", "content": "system"},
        {"role": "user", "type": "message", "content": "x" * 2000},
    ]
    captured = {}

    def capture_params(llm_obj, params):
        captured["params"] = params
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm._get_title_encoding", return_value=None
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=capture_params
    ):
        with _auxiliary_title_request_context():
            list(llm.run(messages))

    sent = captured["params"]["messages"]
    assert sent[0] == {"role": "system", "content": "system"}
    assert sent[1]["content"].startswith("xxx")
    assert len(sent[1]["content"]) < 2000
    expected_bound = 3
    for message in sent:
        expected_bound += 4
        for key, value in message.items():
            expected_bound += len(str(value).encode("utf-8", "surrogatepass"))
            if key == "name":
                expected_bound += 2
            expected_bound += len(str(key).encode("utf-8", "surrogatepass"))
    assert expected_bound <= 500 - 100 - 25


def test_auxiliary_title_request_counts_literal_tokenizer_markers(capsys):
    """Literal tokenizer markers are ordinary text and cannot hide prompt size."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 500
    llm.max_tokens = 100
    marker_content = "<|endoftext|> " + "word " * 400
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "message", "content": marker_content},
    ]
    captured = {}
    encode_calls = []

    class RecordingEncoder:
        def encode(self, text, **options):
            encode_calls.append((text, options))
            return _LOCAL_TITLE_ENCODING.encode(text, **options)

    def capture_params(llm_obj, params):
        captured["params"] = params
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm._get_title_encoding",
        return_value=RecordingEncoder(),
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=capture_params
    ), mock.patch(
        "interpreter.core.llm.llm.convert_to_openai_messages",
        side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
    ):
        with _auxiliary_title_request_context():
            list(llm.run(messages))

    assert "Failed to parse" not in capsys.readouterr().out
    sent = captured["params"]["messages"]
    assert sent[1]["content"].startswith("<|endoftext|>")
    assert len(sent[1]["content"]) < len(marker_content)
    assert _title_count(sent) <= 500 - 100 - 25
    assert any(
        "<|endoftext|>" in text and options.get("disallowed_special") == ()
        for text, options in encode_calls
    )


def test_auxiliary_title_trim_keeps_bounded_start_and_end_with_marker():
    """Oversized transcript excerpt retains both ends around an omission marker."""
    content = "BEGIN " + ("middle " * 400) + "END"
    trimmed = _trim_auxiliary_title_messages(
        [{"role": "user", "content": content}],
        max_tokens=200,
        encoding=_LOCAL_TITLE_ENCODING,
    )
    result = trimmed[0]["content"]
    assert result.startswith("BEGIN")
    assert result.endswith("END")
    assert "middle of conversation omitted" in result
    assert len(result) < len(content)
    assert _title_count(trimmed) <= 200


def test_auxiliary_title_uses_tokenizer_for_selected_model():
    """Title budgeting resolves and uses the selected model's tokenizer."""
    llm = Llm(_interp())
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.model = "gpt-4o"
    selected_models = []

    def get_encoding(model=None):
        selected_models.append(model)
        return _LOCAL_TITLE_ENCODING

    with mock.patch(
        "interpreter.core.llm.llm._get_title_encoding", side_effect=get_encoding
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm", return_value=iter(())
    ):
        with _auxiliary_title_request_context():
            list(llm.run(_MESSAGES))

    assert selected_models
    assert set(selected_models) == {"gpt-4o"}


def test_auxiliary_title_request_rejects_oversized_result_from_trimmer():
    """The final guard rejects an oversized prompt even after trimming."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 500
    llm.max_tokens = 100
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {
            "role": "user",
            "type": "message",
            "content": "<|endoftext|> " + "word " * 400,
        },
    ]

    with mock.patch(
        "interpreter.core.llm.llm._trim_auxiliary_title_messages",
        side_effect=lambda msgs, max_tokens, **_kwargs: msgs,
    ), mock.patch(
        "interpreter.core.llm.llm.convert_to_openai_messages",
        side_effect=lambda msgs, system_message=None, **kwargs: (
            ([{"role": "system", "content": system_message}] if system_message is not None else [])
            + list(msgs)
        ),
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm",
        side_effect=AssertionError("oversized title prompt must not dispatch"),
    ):
        with _auxiliary_title_request_context():
            assert list(llm.run(messages)) == []


def test_title_token_count_does_not_ignore_an_uncounted_field():
    """An encoder failure falls back to bytes for that field rather than zero."""

    class BrokenEncoding:
        def encode(self, text, disallowed_special=()):
            raise RuntimeError("encoder failed")

    messages = [{"role": "user", "content": "word " * 20}]
    assert _auxiliary_title_token_count(
        messages, encoding=BrokenEncoding()
    ) == _title_count(messages)


def test_title_tokenizer_keyboard_interrupt_propagates():
    """Ctrl-C during title token counting is not swallowed by the fallback."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 500
    llm.max_tokens = 100

    class InterruptEncoding:
        def encode(self, text, disallowed_special=()):
            raise KeyboardInterrupt

    with mock.patch(
        "interpreter.core.llm.llm._get_title_encoding",
        return_value=InterruptEncoding(),
    ):
        with _auxiliary_title_request_context():
            with pytest.raises(KeyboardInterrupt):
                list(llm.run(_MESSAGES))


def test_title_encoding_resolves_selected_model_and_caches_failure(monkeypatch):
    """Model tokenizer lookup caches successes and conservative failures."""
    monkeypatch.setattr(llm_module, "_TITLE_ENCODINGS", {})
    encoding = object()
    lookups = []

    def encoding_for_model(model):
        lookups.append(model)
        if model == "unknown-model":
            raise KeyError(model)
        return encoding

    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        SimpleNamespace(encoding_for_model=encoding_for_model),
    )
    assert _get_title_encoding("gpt-4o") is encoding
    assert _get_title_encoding("gpt-4o") is encoding
    assert lookups == ["gpt-4o"]

    assert _get_title_encoding("unknown-model") is None
    assert _get_title_encoding("unknown-model") is None
    assert lookups == ["gpt-4o", "unknown-model"]


def test_title_encoding_transient_failure_is_not_cached(monkeypatch):
    """A transient tokenizer load failure is retried instead of disabling titles."""
    monkeypatch.setattr(llm_module, "_TITLE_ENCODINGS", {})
    encoding = object()
    calls = []

    def encoding_for_model(model):
        calls.append(model)
        if len(calls) == 1:
            raise RuntimeError("encoding download failed")
        return encoding

    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        SimpleNamespace(encoding_for_model=encoding_for_model),
    )
    assert _get_title_encoding("gpt-4o") is None
    assert _get_title_encoding("gpt-4o") is encoding
    assert calls == ["gpt-4o", "gpt-4o"]


def test_title_encoding_propagates_interrupt_and_falls_back_to_none(monkeypatch):
    """Ctrl-C is not cached, while ordinary tokenizer failures are conservative."""
    monkeypatch.setattr(llm_module, "_TITLE_ENCODINGS", {})

    def interrupted_model(model):
        raise KeyboardInterrupt

    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        SimpleNamespace(encoding_for_model=interrupted_model),
    )
    with pytest.raises(KeyboardInterrupt):
        _get_title_encoding("gpt-4o")

    retry_encoding = object()
    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        SimpleNamespace(encoding_for_model=lambda model: retry_encoding),
    )
    assert _get_title_encoding("gpt-4o") is retry_encoding


def test_default_title_encoding_initializes_once_and_handles_errors(monkeypatch):
    """The default cl100k tokenizer initializes once and falls back on failure."""
    monkeypatch.setattr(llm_module, "_TITLE_ENCODING_READY", False)
    monkeypatch.setattr(llm_module, "_TITLE_ENCODING", None)
    encoding = object()
    initializations = []

    def get_encoding(name):
        initializations.append(name)
        return encoding

    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        SimpleNamespace(get_encoding=get_encoding),
    )
    assert _get_title_encoding() is encoding
    assert _get_title_encoding() is encoding
    assert initializations == ["cl100k_base"]

    monkeypatch.setattr(llm_module, "_TITLE_ENCODING_READY", False)

    def interrupted_encoding(name):
        raise KeyboardInterrupt

    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        SimpleNamespace(get_encoding=interrupted_encoding),
    )
    with pytest.raises(KeyboardInterrupt):
        _get_title_encoding()

    retry_encoding = object()
    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        SimpleNamespace(get_encoding=lambda name: retry_encoding),
    )
    assert _get_title_encoding() is retry_encoding

    monkeypatch.setattr(llm_module, "_TITLE_ENCODING_READY", False)
    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        SimpleNamespace(get_encoding=lambda name: (_ for _ in ()).throw(ValueError(name))),
    )
    assert _get_title_encoding() is None


def test_title_token_count_without_encoder_uses_utf8_bytes():
    """An unavailable tokenizer still counts every UTF-8 byte of a field."""
    assert _title_text_token_count("héllo", None) == len("héllo".encode())


def test_auxiliary_title_count_defaults_encoder_and_handles_non_dicts(monkeypatch):
    """Default counting handles raw messages, names, and unavailable encoders."""
    monkeypatch.setattr(llm_module, "_get_title_encoding", lambda: None)
    messages = [
        {"role": "user", "content": "hi", "name": "caller"},
        "raw message",
    ]
    expected = 3
    for message in messages:
        expected += 4
        if not isinstance(message, dict):
            expected += len(str(message).encode())
            continue
        for key, value in message.items():
            expected += len(str(value).encode())
            if key == "name":
                expected += 2
            expected += len(str(key).encode())
    assert _auxiliary_title_token_count(messages) == expected


def test_trim_title_messages_defaults_encoder_and_bounds_tiny_budget(monkeypatch):
    """Trimming handles default encoding and reports no fit for tiny messages."""
    monkeypatch.setattr(llm_module, "_get_title_encoding", lambda: None)
    assert _trim_auxiliary_title_messages([], None) == []
    assert _trim_auxiliary_title_messages([], 0) == []
    assert _trim_auxiliary_title_messages([{"role": "user", "content": "x"}], 1) == []
    assert _trim_auxiliary_title_messages([{"role": "user", "content": "long text"}], 1) == []
    kept = _trim_auxiliary_title_messages(
        [{"role": "user", "content": "hello world"}], 100
    )
    assert kept == [{"role": "user", "content": "hello world"}]


def test_ollama_metadata_deadline_is_shared_and_bounds_parsing():
    """Metadata tags/show and body parsing share one bounded startup budget."""
    import threading

    import requests
    from interpreter.core.llm import llm as llm_module

    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {
        "model_info": {"llama3.context_length": 8192}
    }
    seen_timeouts = []

    def bounded(callback, timeout=None, **_kwargs):
        seen_timeouts.append(timeout)
        return callback()

    times = iter([0.0, 2.0, 2.0, 4.0, 4.0])
    with mock.patch.object(
        llm_module.time, "monotonic", side_effect=lambda: next(times)
    ), mock.patch.object(
        llm_module, "_run_with_metadata_deadline", side_effect=bounded
    ), mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ):
        assert llm.load(auxiliary_title_request=True, announce=False) is True

    assert seen_timeouts == [8.0, 6.0]

    release = threading.Event()
    try:
        with pytest.raises(requests.Timeout):
            llm_module._run_with_metadata_deadline(
                lambda: (release.wait(2), {"model_info": {}})[1], 0.01
            )
    finally:
        release.set()


def test_ollama_metadata_deadline_covers_a_stalled_response_body():
    """A response whose body never finishes times out inside load()."""
    import threading
    import time

    import requests
    from interpreter.core.llm import llm as llm_module

    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    endpoint = "http://ollama-stalled-body:11434"
    llm.api_base = endpoint
    release = threading.Event()
    entered = threading.Event()
    finished = threading.Event()
    response = requests.Response()
    response.status_code = 200
    response.encoding = "utf-8"

    def stalled_body(chunk_size=8192):
        entered.set()
        try:
            assert release.wait(5)
            yield b"{}"
        finally:
            finished.set()

    response.iter_content = stalled_body

    # Keep the deadline from advancing until the worker has entered the body,
    # so a busy runner cannot time out before the condition under test exists.
    def monotonic():
        return 100.0 if entered.is_set() else 0.0

    class EntrySynchronizedEvent(threading.Event):
        def wait(self, timeout=None):
            assert entered.wait(2)
            return super().wait(timeout)

    try:
        with mock.patch.object(
            llm_module, "OLLAMA_TITLE_METADATA_TIMEOUT", 0.05
        ), mock.patch.object(
            llm_module, "time", SimpleNamespace(monotonic=monotonic)
        ), mock.patch.object(
            llm_module,
            "threading",
            SimpleNamespace(Event=EntrySynchronizedEvent, Thread=threading.Thread),
        ), mock.patch(
            "interpreter.core.llm.llm.requests.get", return_value=response
        ):
            with pytest.raises(requests.Timeout):
                llm.load(auxiliary_title_request=True, announce=False)
        assert entered.is_set()
    finally:
        release.set()
    assert finished.wait(5)
    deadline = time.monotonic() + 5
    while (
        endpoint in llm_module._OLLAMA_METADATA_IN_FLIGHT
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT


def test_load_ollama_timeout_preserves_limits_set_while_tags_pending():
    """Metadata timeout cleanup only reverts limits that startup wrote."""
    import requests

    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama-title-limits:11434"

    def slow_tags(url, **kwargs):
        llm.context_window = 111
        llm.max_tokens = 22
        raise requests.Timeout("slow tags")

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", side_effect=slow_tags
    ):
        with pytest.raises(requests.Timeout):
            llm.load(auxiliary_title_request=True, announce=False)

    assert llm._is_loaded is False
    assert llm.context_window == 111
    assert llm.max_tokens == 22


def test_load_ollama_skipped_warmup_preserves_superseded_limit():
    """Failed startup restores only discoveries the caller did not replace."""
    interp = _interp()

    def skip_warmup(**kwargs):
        llm.max_tokens = 222
        return False

    interp.computer.ai = SimpleNamespace(_warm_up_ollama=skip_warmup)
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {
        "model_info": {"llama3.context_length": 8192}
    }

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ):
        assert llm.load(auxiliary_title_request=True, announce=False) is False

    assert llm._is_loaded is False
    assert llm.context_window is None
    assert llm.max_tokens == 222


def test_auxiliary_title_context_does_not_leak_into_nested_request():
    """The outer title policy is passed explicitly, not inherited by nested runs."""
    from interpreter.core.llm.llm import _AUXILIARY_REQUEST

    outer = Llm(_interp())
    inner = Llm(_interp())
    captured = {}

    def outer_impl(messages, auxiliary_context, *, max_tokens=None):
        captured["outer"] = auxiliary_context
        assert _AUXILIARY_REQUEST.get() is None
        list(inner.run(messages))
        assert _AUXILIARY_REQUEST.get() is None
        if False:
            yield

    def inner_impl(messages, auxiliary_context, *, max_tokens=None):
        captured["inner"] = auxiliary_context
        if False:
            yield

    outer._run_with_auxiliary_context = outer_impl
    inner._run_with_auxiliary_context = inner_impl
    messages = [{"role": "user", "type": "message", "content": "title"}]

    with outer._auxiliary_title_request(announce=False):
        list(outer.run(messages))
        assert _AUXILIARY_REQUEST.get() == {"announce": False}

    assert captured == {"outer": {"announce": False}, "inner": None}
    assert _AUXILIARY_REQUEST.get() is None


def test_auxiliary_title_excerpt_accepts_exact_full_prompt_budget():
    """The shortest marked excerpt fits exactly without double-counting framing."""
    marker = llm_module._TITLE_MESSAGE_OMITTED_MARKER
    content = "A" + ("x" * 100) + "Z"
    expected = [{"role": "user", "content": "A" + marker + "Z"}]
    budget = _auxiliary_title_token_count(
        expected, encoding=_LOCAL_TITLE_ENCODING
    )

    trimmed = _trim_auxiliary_title_messages(
        [{"role": "user", "content": content}],
        max_tokens=budget,
        encoding=_LOCAL_TITLE_ENCODING,
    )

    assert trimmed == expected
    assert _auxiliary_title_token_count(
        trimmed, encoding=_LOCAL_TITLE_ENCODING
    ) == budget
    assert _trim_auxiliary_title_messages(
        [{"role": "user", "content": content}],
        max_tokens=budget - 1,
        encoding=_LOCAL_TITLE_ENCODING,
    ) == []


def test_metadata_deadline_releases_endpoint_when_worker_start_fails():
    """A worker that cannot start must release the endpoint reservation for retry."""
    from interpreter.core.llm import llm as llm_module

    endpoint = "http://worker-start-failure:11434"
    import threading

    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("start failed")

    with mock.patch.object(
        llm_module,
        "threading",
        SimpleNamespace(Thread=FailingThread, Event=threading.Event),
    ):
        with pytest.raises(RuntimeError, match="start failed"):
            llm_module._run_with_metadata_deadline(
                lambda: "never", timeout=1, endpoint_key=endpoint
            )

    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT
    assert (
        llm_module._run_with_metadata_deadline(
            lambda: "retry", timeout=1, endpoint_key=endpoint
        )
        == "retry"
    )
    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT



def test_metadata_deadline_releases_endpoint_when_thread_creation_fails():
    """Thread construction failure leaves the endpoint free for a later retry."""
    import threading

    from interpreter.core.llm import llm as llm_module

    endpoint = "http://thread-creation-failure:11434"

    class RaisingThread:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("creation failed")

    with mock.patch.object(
        llm_module,
        "threading",
        SimpleNamespace(Thread=RaisingThread, Event=threading.Event),
    ):
        with pytest.raises(RuntimeError, match="creation failed"):
            llm_module._run_with_metadata_deadline(
                lambda: "never", timeout=1, endpoint_key=endpoint
            )

    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT
    assert (
        llm_module._run_with_metadata_deadline(
            lambda: "retry", timeout=1, endpoint_key=endpoint
        )
        == "retry"
    )
    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT


def test_metadata_deadline_cancels_worker_when_start_interrupts_after_launch():
    """A start interrupted after creating its thread does not run or hold the endpoint."""
    import threading

    from interpreter.core.llm import llm as llm_module

    endpoint = "http://interrupted-thread-start:11434"
    callbacks = []
    created = []

    class InterruptingThread:
        def __init__(self, target=None, args=(), kwargs=None, daemon=None):
            self._target = target
            self._args = args
            self._kwargs = kwargs or {}
            self._daemon = daemon

        def start(self):
            worker = threading.Thread(
                target=self._target,
                args=self._args,
                kwargs=self._kwargs,
                daemon=self._daemon,
            )
            worker.start()
            created.append(worker)
            raise KeyboardInterrupt("start interrupted")

    with mock.patch.object(
        llm_module,
        "threading",
        SimpleNamespace(Thread=InterruptingThread, Event=threading.Event),
    ):
        with pytest.raises(KeyboardInterrupt, match="start interrupted"):
            llm_module._run_with_metadata_deadline(
                lambda: callbacks.append("called"), timeout=1, endpoint_key=endpoint
            )

    for worker in created:
        worker.join(2)
    assert callbacks == []
    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT
    assert (
        llm_module._run_with_metadata_deadline(
            lambda: "retry", timeout=1, endpoint_key=endpoint
        )
        == "retry"
    )
    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT

def test_metadata_deadline_releases_registration_when_handoff_interrupts():
    """Interrupting proceed.set() cancels the worker without leaking its endpoint."""
    import threading
    import time

    from interpreter.core.llm import llm as llm_module

    endpoint = "http://interrupted-handoff:11434"
    callbacks = []

    class InterruptingEvent:
        def __init__(self):
            self._event = threading.Event()
            self._set_calls = 0

        def wait(self, timeout=None):
            return self._event.wait(timeout)

        def is_set(self):
            return self._event.is_set()

        def set(self):
            self._set_calls += 1
            if self._set_calls == 1:
                raise KeyboardInterrupt("handoff interrupted")
            self._event.set()

    events = []

    def make_event():
        event = InterruptingEvent() if not events else threading.Event()
        events.append(event)
        return event

    with mock.patch.object(llm_module, "_MetadataEvent", make_event):
        with pytest.raises(KeyboardInterrupt, match="handoff interrupted"):
            llm_module._run_with_metadata_deadline(
                lambda: callbacks.append("called"), timeout=1, endpoint_key=endpoint
            )

    deadline = time.monotonic() + 2
    while endpoint in llm_module._OLLAMA_METADATA_IN_FLIGHT and time.monotonic() < deadline:
        time.sleep(0.01)
    assert callbacks == []
    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT
    assert (
        llm_module._run_with_metadata_deadline(
            lambda: "retry", timeout=1, endpoint_key=endpoint
        )
        == "retry"
    )


def test_metadata_deadline_rejects_overlapping_endpoint_work():
    """A second metadata request for an endpoint with unresolved work times out."""
    from interpreter.core.llm import llm as llm_module

    endpoint = "http://busy-metadata:11434"
    with llm_module._OLLAMA_METADATA_IN_FLIGHT_LOCK:
        llm_module._OLLAMA_METADATA_IN_FLIGHT.add(endpoint)
    try:
        with pytest.raises(requests.Timeout, match="still unresolved"):
            llm_module._run_with_metadata_deadline(
                lambda: {"models": []},
                timeout=1,
                endpoint_key=endpoint,
            )
    finally:
        with llm_module._OLLAMA_METADATA_IN_FLIGHT_LOCK:
            llm_module._OLLAMA_METADATA_IN_FLIGHT.discard(endpoint)


def test_auxiliary_context_falls_back_to_plain_text_contextvar():
    """Direct auxiliary-context calls still honor the outer plain-text request flag."""
    interpreter = _interp()
    interpreter.user_message_template = "{content}"
    interpreter.always_apply_user_message_template = False
    llm = Llm(interpreter)
    llm._is_loaded = True
    llm.model = TEST_LLM_MODEL
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 8000
    llm.max_tokens = 1000
    messages = [
        {"role": "system", "type": "message", "content": "system"},
        {"role": "user", "type": "message", "content": "hello"},
    ]
    from interpreter.core.llm import llm as llm_module

    captured = {}

    def capture_text(_llm, params):
        captured["params"] = params
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=capture_text
    ), mock.patch(
        "interpreter.core.llm.llm.tt.trim",
        side_effect=lambda msgs, **kwargs: msgs,
    ):
        with llm_module._plain_text_request_context():
            assert list(llm._run_with_auxiliary_context(messages, None)) == []
    assert captured["params"]["conversation_title_plain_stream"] is True
    assert captured["params"]["skip_execution_instructions"] is True


def test_load_ollama_streaming_http_response_parses_tags():
    """Real requests.Response tag bodies are streamed through the metadata deadline."""
    import requests

    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    llm.context_window = 8192
    llm.max_tokens = 1638

    class StreamingResponse(requests.Response):
        def iter_content(self, chunk_size=1, decode_unicode=False):
            yield b'{"models": [{"name": "llama3:latest"}]}'

    response = StreamingResponse()
    response.status_code = 200
    response.encoding = "utf-8"
    response.close = mock.Mock()
    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=response
    ):
        assert llm.load(announce=False) is True
    response.close.assert_called_once()


def test_load_ollama_returns_false_when_model_changes_during_tags():
    """A model selection during tag lookup aborts the stale load before show."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}

    def select_other(*args, **kwargs):
        llm.model = "ollama/other"
        return tags_response

    with mock.patch("interpreter.core.llm.llm.requests.get", side_effect=select_other):
        assert llm.load(auxiliary_title_request=True) is False
    interp.computer.ai._warm_up_ollama.assert_not_called()


def test_load_ollama_returns_false_when_model_changes_after_announcement():
    """A model change while announcing startup stops before warm-up dispatch."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {"model_info": {"llama3.context_length": 8192}}

    def announce_selects_other(text, *args, **kwargs):
        llm.model = "ollama/other"

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ), mock.patch("builtins.print", side_effect=announce_selects_other):
        assert llm.load(announce=True) is False
    interp.computer.ai._warm_up_ollama.assert_not_called()


def test_load_ollama_returns_false_when_model_changes_during_warmup():
    """A model selected while warming up discards the stale warm-up completion."""
    interp = _interp()
    def warm_other(*args, **kwargs):
        llm.model = "ollama/other"
        return None

    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock(side_effect=warm_other))
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    llm.context_window = 8192
    llm.max_tokens = 1638
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ):
        assert llm.load(announce=False) is False


def test_load_ollama_returns_false_when_model_changes_in_loaded_message():
    """A model change while displaying completion prevents returning success."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    llm.context_window = 8192
    llm.max_tokens = 1638

    def display_selects_other(text):
        llm.model = "ollama/other"

    interp.display_message = mock.Mock(side_effect=display_selects_other)
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ):
        assert llm.load(announce=True) is False


def test_auxiliary_title_stops_when_token_count_is_unavailable():
    """Uncountable title messages return no title instead of dispatching."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 500
    llm.max_tokens = 100
    messages = [
        {"role": "system", "type": "message", "content": "system"},
        {"role": "user", "type": "message", "content": "hello"},
    ]
    with mock.patch.object(
        llm_module, "_auxiliary_title_token_count", return_value=None
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm",
        side_effect=AssertionError("must not dispatch"),
    ):
        assert _run_title(llm, messages) == []


def test_auxiliary_title_stops_when_trimming_removes_all_user_turns():
    """A title prompt without a remaining user turn is not dispatched."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 500
    llm.max_tokens = 100
    messages = [
        {"role": "system", "type": "message", "content": "system"},
        {"role": "user", "type": "message", "content": "hello"},
    ]
    with mock.patch.object(
        llm_module, "_trim_auxiliary_title_messages", return_value=[]
    ), mock.patch(
        "interpreter.core.llm.llm.run_text_llm",
        side_effect=AssertionError("must not dispatch"),
    ):
        assert _run_title(llm, messages) == []


def test_metadata_endpoint_is_released_before_done_wakes_waiter():
    """A completed metadata worker releases its endpoint before signaling done."""
    import threading

    from interpreter.core.llm import llm as llm_module

    endpoint = "http://release-order:11434"
    observations = []

    class ObservingEvent:
        def __init__(self):
            self._event = threading.Event()

        def wait(self, timeout=None):
            return self._event.wait(timeout)

        def set(self):
            with llm_module._OLLAMA_METADATA_IN_FLIGHT_LOCK:
                observations.append(endpoint in llm_module._OLLAMA_METADATA_IN_FLIGHT)
            self._event.set()

    with mock.patch.object(
        llm_module,
        "threading",
        SimpleNamespace(Event=ObservingEvent, Thread=threading.Thread),
    ):
        assert llm_module._run_with_metadata_deadline(
            lambda: {"models": []}, timeout=5, endpoint_key=endpoint
        ) == {"models": []}

    assert observations == [False]
    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT


def test_load_ollama_unresolved_metadata_worker_blocks_only_titles():
    """Ordinary Ollama loads bypass title metadata reservations while titles stay bounded."""
    import requests
    from interpreter.core.llm import llm as llm_module

    interp = _interp()
    interp.computer.ai = SimpleNamespace(
        _warm_up_ollama=mock.Mock(return_value=True)
    )
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    endpoint = "http://busy-load:11434"
    llm.api_base = endpoint
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {"model_info": {"llama3.context_length": 8192}}
    with llm_module._OLLAMA_METADATA_IN_FLIGHT_LOCK:
        llm_module._OLLAMA_METADATA_IN_FLIGHT.add(endpoint)
    try:
        with mock.patch("builtins.exit", side_effect=AssertionError("must not exit")), mock.patch(
            "interpreter.core.llm.llm.requests.get", return_value=tags_response
        ), mock.patch(
            "interpreter.core.llm.llm.requests.post", return_value=show_response
        ):
            assert llm.load(announce=False) is True
            assert endpoint in llm_module._OLLAMA_METADATA_IN_FLIGHT
            assert interp.display_message.call_count == 0

            llm._is_loaded = False
            llm.context_window = None
            with pytest.raises(requests.Timeout, match="still unresolved"):
                llm.load(auxiliary_title_request=True, announce=False)
        assert llm._is_loaded is False
        assert endpoint in llm_module._OLLAMA_METADATA_IN_FLIGHT
    finally:
        with llm_module._OLLAMA_METADATA_IN_FLIGHT_LOCK:
            llm_module._OLLAMA_METADATA_IN_FLIGHT.discard(endpoint)


def test_auxiliary_title_scales_default_output_reserve_to_small_windows():
    """A one-line title reserves 20% of a small window instead of a fixed 2048 tokens."""
    from interpreter.core.core import _CONVERSATION_TITLE_SYSTEM_PROMPT

    fitted = _capture_auxiliary_title_params(
        context_window=3900,
        max_tokens=None,
        system_content=_CONVERSATION_TITLE_SYSTEM_PROMPT,
    )
    assert fitted["params"] is not None
    assert fitted["params"]["max_tokens"] == int(3900 * 0.2)

    still_too_small = _capture_auxiliary_title_params(
        context_window=2048,
        max_tokens=None,
        system_content=_CONVERSATION_TITLE_SYSTEM_PROMPT,
    )
    assert still_too_small["params"] is None

    large = _capture_auxiliary_title_params(
        context_window=20000,
        max_tokens=None,
    )
    assert large["params"]["max_tokens"] == 2048


def test_auxiliary_title_internal_flags_only_for_fixed_completions():
    """The default LiteLLM wrapper receives its internal flags and 120-second timeout."""
    captured = _capture_auxiliary_title_params(context_window=10000, max_tokens=None)

    assert captured["params"]["timeout"] == 120
    assert captured["params"]["preserve_keyboard_interrupt"] is True
    assert captured["params"]["suppress_dummy_key_notice"] is True


def test_auxiliary_title_custom_completions_fixed_signature_receives_supported_kwargs():
    """A custom completions callable with no timeout parameter still accepts title requests."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    received = []

    def legacy(messages, model, stream, max_tokens, temperature):
        received.append(
            {
                "messages": messages,
                "model": model,
                "stream": stream,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return iter(())

    llm.completions = legacy
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "message", "content": "hi"},
    ]

    assert _run_title(llm, messages) == []

    assert len(received) == 1
    assert set(received[0]) == {
        "messages",
        "model",
        "stream",
        "max_tokens",
        "temperature",
    }


def test_auxiliary_title_custom_completions_with_timeout_receives_only_timeout():
    """A custom completions callable declaring timeout gets 120s but no internal flags."""
    llm = Llm(_interp())
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    received = []

    def with_timeout(messages, model, stream, max_tokens, temperature, timeout):
        received.append({"timeout": timeout, "max_tokens": max_tokens})
        return iter(())

    llm.completions = with_timeout
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "message", "content": "hi"},
    ]

    assert _run_title(llm, messages) == []

    assert received == [{"timeout": 120, "max_tokens": 2048}]


def test_ollama_metadata_endpoint_reservation_only_for_title_requests():
    """Ordinary Ollama loads do not contend with title metadata reservations."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    endpoint = "http://ollama-reservation-test:11434"
    llm.api_base = endpoint
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {"model_info": {"llama3.context_length": 8192}}
    endpoint_keys = []

    def record_endpoint(callback, timeout=None, *, endpoint_key=None):
        endpoint_keys.append(endpoint_key)
        return callback()

    monkeypatch = mock.patch.object(
        llm_module, "_run_with_metadata_deadline", side_effect=record_endpoint
    )
    with monkeypatch, mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ):
        assert llm.load(announce=False) is True
        assert endpoint_keys == [None, None]
        endpoint_keys.clear()
        llm._is_loaded = False
        llm.context_window = None
        assert llm.load(auxiliary_title_request=True, announce=False) is True
        assert endpoint_keys == [endpoint, endpoint]


def test_trim_title_messages_handles_tiny_non_string_and_short_content():
    """Title trimming skips non-text messages and handles exact-length excerpts."""
    encoding = _LOCAL_TITLE_ENCODING
    assert _trim_auxiliary_title_messages([123], max_tokens=1, encoding=encoding) == []
    assert (
        _trim_auxiliary_title_messages(
            [{"role": "user", "content": ["not", "text"]}],
            max_tokens=1,
            encoding=encoding,
        )
        == []
    )
    assert (
        _trim_auxiliary_title_messages(
            [{"role": "user", "content": "ab"}],
            max_tokens=1,
            encoding=encoding,
        )
        == []
    )


def test_metadata_deadline_without_timeout_reserves_and_releases_endpoint():
    """A deadline-free endpoint callback reserves its endpoint and rejects overlap."""
    endpoint = "http://no-timeout-metadata:11434"
    assert (
        llm_module._run_with_metadata_deadline(
            lambda: "ok", timeout=None, endpoint_key=endpoint
        )
        == "ok"
    )
    assert endpoint not in llm_module._OLLAMA_METADATA_IN_FLIGHT

    with llm_module._OLLAMA_METADATA_IN_FLIGHT_LOCK:
        llm_module._OLLAMA_METADATA_IN_FLIGHT.add(endpoint)
    try:
        with pytest.raises(requests.Timeout, match="still unresolved"):
            llm_module._run_with_metadata_deadline(
                lambda: "overlap", timeout=None, endpoint_key=endpoint
            )
    finally:
        with llm_module._OLLAMA_METADATA_IN_FLIGHT_LOCK:
            llm_module._OLLAMA_METADATA_IN_FLIGHT.discard(endpoint)


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (None, None),
        ({"architecture": {"input_modalities": ["text", "image"]}}, True),
        ({"architecture": {"input_modalities": ["text"]}}, False),
        ("catalog-error", None),
    ],
    ids=["missing", "vision", "text-only", "catalog-error"],
)
def test_supports_vision_falls_back_to_openrouter_catalog(entry, expected):
    """OpenRouter slugs use the catalog modality or return unknown on catalog failure."""
    with mock.patch(
        "interpreter.core.llm.llm.litellm.supports_vision", return_value=False
    ):
        if entry == "catalog-error":
            with mock.patch(
                "interpreter.core.llm.llm.openrouter_model_entry",
                side_effect=llm_module.OpenRouterCatalogError("offline"),
            ):
                assert llm_module._supports_vision("openrouter/foo") is expected
        else:
            with mock.patch(
                "interpreter.core.llm.llm.openrouter_model_entry",
                return_value=entry,
            ):
                assert llm_module._supports_vision("openrouter/foo") is expected


def test_callable_accepts_keyword_defaults_true_when_uninspectable():
    """An uninspectable callback is assumed to accept the lifecycle keyword."""
    with mock.patch(
        "interpreter.core.llm.llm.inspect.signature",
        side_effect=ValueError("no signature"),
    ):
        assert (
            llm_module._callable_accepts_keyword(
                lambda value: value, "conversation_lifecycle"
            )
            is True
        )


def test_run_raises_when_openrouter_vision_support_is_unknown():
    """An unlisted OpenRouter model aborts before sending instead of dropping images."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = "openrouter/unlisted-model"
    llm.supports_functions = False
    llm._is_loaded = True

    with mock.patch(
        "interpreter.core.llm.llm.litellm.supports_vision", return_value=False
    ), mock.patch(
        "interpreter.core.llm.llm.openrouter_model_entry", return_value=None
    ):
        with pytest.raises(
            llm_module.OpenRouterCatalogError, match="Could not determine"
        ):
            _run_capture(llm, _MESSAGES)

    assert llm.supports_vision is None


def test_run_os_mode_single_and_multiple_images_respects_verbose():
    """OS image trimming keeps a single image and skips removal logs when quiet."""
    interp = _interp(os=True, verbose=False)
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = True
    single = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "image", "content": "only"},
    ]
    _run_capture(llm, single)
    assert [m["content"] for m in single if m["type"] == "image"] == ["only"]

    multiple = [
        {"role": "system", "type": "message", "content": "s"},
        {"role": "user", "type": "image", "content": "0"},
        {"role": "user", "type": "image", "content": "1"},
        {"role": "user", "type": "image", "content": "2"},
    ]
    _run_capture(llm, multiple)
    assert [m["content"] for m in multiple if m["type"] == "image"] == ["1", "2"]


def test_run_non_vision_image_description_skips_renderer_and_missing_renderer():
    """Description images skip rendering; absent renderer skips conversion entirely."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = True
    llm.supports_vision = False
    llm.vision_renderer = mock.Mock()
    described = {
        "role": "user",
        "type": "image",
        "format": "description",
        "content": "already described",
    }
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        described,
    ]
    _run_capture(llm, messages)
    llm.vision_renderer.assert_not_called()
    assert described["content"] == "already described"

    llm.vision_renderer = None
    rendered = {
        "role": "user",
        "type": "image",
        "format": "path",
        "content": "/tmp/x.png",
    }
    messages = [
        {"role": "system", "type": "message", "content": "s"},
        rendered,
    ]
    _run_capture(llm, messages)
    assert rendered["format"] == "path"
    assert rendered["content"] == "/tmp/x.png"


def test_run_keeps_existing_system_role_when_system_message_is_empty():
    """An empty system message does not prepend a duplicate when one is already present."""
    interp = _interp()
    llm = Llm(interp)
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    captured = {}
    converted = [
        {"role": "system", "content": ""},
        {"role": "system", "content": "existing"},
        {"role": "user", "content": "hi"},
    ]

    def fake_run(_llm, params):
        captured["params"] = params
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=fake_run
    ), mock.patch(
        "interpreter.core.llm.llm.convert_to_openai_messages",
        return_value=converted,
    ), mock.patch(
        "interpreter.core.llm.llm.tt.trim",
        side_effect=lambda msgs, **kwargs: msgs,
    ):
        list(llm.run(_MESSAGES))

    assert captured["params"]["messages"][0] == {
        "role": "system",
        "content": "existing",
    }


def test_load_ollama_aux_title_non_ok_response_closes_stream():
    """An HTTP error response for title tags is closed and treated as missing."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    response = requests.Response()
    response.status_code = 500
    response.close = mock.Mock()

    with mock.patch(
        "interpreter.core.llm.llm._run_with_metadata_deadline",
        side_effect=lambda callback, *args, **kwargs: callback(),
    ), mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=response
    ):
        assert llm.load(auxiliary_title_request=True, announce=False) is False

    response.close.assert_called_once()
    assert llm._is_loaded is False


def test_load_ollama_non_aux_metadata_contention_returns_false():
    """Ordinary Ollama startup treats unresolved title metadata as transient contention."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"

    with mock.patch(
        "interpreter.core.llm.llm._run_with_metadata_deadline",
        side_effect=llm_module._OllamaMetadataContention("busy"),
    ), mock.patch("builtins.exit", side_effect=AssertionError("must not exit")):
        assert llm.load(announce=False) is False

    assert llm._is_loaded is False
    interp.computer.ai._warm_up_ollama.assert_not_called()


def test_load_ollama_downloads_quietly_without_announcement():
    """announce=False pulls a missing model without printing the download message."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": []}
    show_response = mock.Mock()
    show_response.json.return_value = {
        "model_info": {"llama3.context_length": 8192}
    }

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post",
        side_effect=[mock.Mock(), show_response],
    ) as post:
        assert llm.load(announce=False) is True

    post.assert_any_call(
        "http://ollama:11434/api/pull", json={"name": "llama3:latest"}
    )
    assert all(
        "Downloading" not in call.args[0]
        for call in interp.display_message.call_args_list
    )


def test_load_ollama_finds_context_length_after_non_context_key():
    """Context discovery skips unrelated model_info keys before the context key."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {
        "model_info": {
            "general.architecture": "llama",
            "llama3.context_length": 4096,
        }
    }

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ):
        assert llm.load(announce=False) is True

    assert llm.context_window == 4096


def test_load_ollama_falls_back_to_litellm_when_show_has_no_context_key():
    """A show response without context length defers to litellm model info."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {"model_info": {"general.architecture": "llama"}}

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ), mock.patch(
        "interpreter.core.llm.llm.litellm.get_model_info",
        return_value={"max_input_tokens": 2048, "max_output_tokens": 409},
    ):
        assert llm.load(announce=False) is True

    assert llm.context_window == 2048
    assert llm.max_tokens == 409


def test_load_ollama_warmup_error_after_model_change_propagates():
    """A warm-up error after selecting another model preserves the new selection."""
    interp = _interp()

    def warm_then_fail(*args, **kwargs):
        llm.model = "ollama/other"
        raise RuntimeError("ping failed after switch")

    interp.computer.ai = SimpleNamespace(
        _warm_up_ollama=mock.Mock(side_effect=warm_then_fail)
    )
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {
        "model_info": {"llama3.context_length": 8192}
    }

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ):
        with pytest.raises(RuntimeError, match="ping failed after switch"):
            llm.load(announce=False)

    assert llm.model == "ollama/other"


def test_load_ollama_outer_error_after_model_change_propagates():
    """An outer startup error after a model switch does not clear the new model's state."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"

    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}

    def switch_and_fail(*args, **kwargs):
        llm.model = "ollama/other"
        raise RuntimeError("show failed after switch")

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", side_effect=switch_and_fail
    ):
        with pytest.raises(RuntimeError, match="show failed after switch"):
            llm.load(announce=False)

    assert llm.model == "ollama/other"


def test_load_ollama_preset_max_tokens_survives_context_discovery():
    """A user-configured max_tokens is not overwritten after context fallback discovery."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    llm.max_tokens = 500
    tags_response = mock.Mock()
    tags_response.ok = True
    tags_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
    show_response = mock.Mock()
    show_response.json.return_value = {"model_info": {"general.architecture": "llama"}}

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ), mock.patch(
        "interpreter.core.llm.llm.requests.post", return_value=show_response
    ), mock.patch(
        "interpreter.core.llm.llm.litellm.get_model_info",
        return_value={"max_input_tokens": 2048, "max_output_tokens": 409},
    ):
        assert llm.load(announce=False) is True

    assert llm.context_window == 2048
    assert llm.max_tokens == 500


def test_fill_reasoning_content_normalizes_assistant_history():
    """Reasoning normalization fills placeholders, preserves real reasoning, and resets on user."""
    tool_call = [{"id": "call", "type": "function", "function": {"name": "f"}}]
    params = {
        "model": "deepseek-chat",
        "tools": [{"type": "function"}],
        "messages": [
            {"role": "system", "content": "s"},
            {
                "role": "assistant",
                "reasoning_content": ["non", "string"],
                "tool_calls": tool_call,
            },
            {
                "role": "assistant",
                "reasoning_content": ".",
                "tool_calls": tool_call,
            },
            {"role": "assistant", "reasoning_content": "Executing the requested command."},
            {
                "role": "assistant",
                "reasoning_content": "actual reasoning",
                "tool_calls": tool_call,
            },
            {"role": "assistant", "tool_calls": tool_call},
            {"role": "user", "content": "next"},
            {"role": "assistant", "tool_calls": tool_call},
            {"role": "assistant", "content": "plain"},
        ],
    }

    llm_module._fill_reasoning_content(params)

    messages = params["messages"]
    assert messages[1]["reasoning_content"] == "."
    assert messages[2]["reasoning_content"] == "."
    assert messages[3]["reasoning_content"] == ""
    assert messages[4]["reasoning_content"] == "actual reasoning"
    assert messages[5]["reasoning_content"] == "actual reasoning"
    assert messages[7]["reasoning_content"] == "."
    assert messages[8]["reasoning_content"] == ""


def test_fill_reasoning_content_ignores_non_dict_extra_body():
    """A non-dict extra_body is treated as absent instead of crashing normalization."""
    params = {"model": "deepseek-chat", "extra_body": ["not", "a", "dict"], "messages": []}
    llm_module._fill_reasoning_content(params)
    assert params["extra_body"] == ["not", "a", "dict"]


def test_fixed_litellm_completions_yields_chunks_and_returns():
    """A successful completion stream yields every chunk and exits without retry."""
    from interpreter.core.llm.llm import fixed_litellm_completions

    chunks = [{"chunk": 1}, {"chunk": 2}]
    with mock.patch(
        "interpreter.core.llm.llm.litellm.completion",
        return_value=iter(chunks),
    ) as completion:
        assert list(fixed_litellm_completions(model="gpt-4o", messages=[])) == chunks

    completion.assert_called_once()


def test_fixed_litellm_completions_does_not_retry_after_streaming_chunk():
    """A mid-stream exception after yielding a chunk is surfaced without replay."""
    from interpreter.core.llm.llm import fixed_litellm_completions

    def failing_stream(**params):
        yield {"chunk": 1}
        raise RuntimeError("midstream failure")

    with mock.patch(
        "interpreter.core.llm.llm.litellm.completion",
        side_effect=failing_stream,
    ) as completion:
        stream = fixed_litellm_completions(model="gpt-4o", messages=[])
        assert next(stream) == {"chunk": 1}
        with pytest.raises(RuntimeError, match="midstream failure"):
            list(stream)

    completion.assert_called_once()


def test_run_fallback_trim_error_on_multiple_messages_retries_with_budget():
    """A model-info trim failure with several messages skips the warning and retries."""
    interp = _interp()
    llm = Llm(interp)
    llm.model = TEST_LLM_MODEL
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = None
    llm.max_tokens = None
    messages = [
        {"role": "system", "type": "message", "content": "system"},
        {"role": "user", "type": "message", "content": "one"},
        {"role": "user", "type": "message", "content": "two"},
    ]
    trimmed = [{"role": "user", "content": "trimmed"}]
    captured = {}

    def fake_run(_llm, params):
        captured["params"] = params
        return iter(())

    with mock.patch(
        "interpreter.core.llm.llm.run_text_llm", side_effect=fake_run
    ), mock.patch(
        "interpreter.core.llm.llm.tt.trim",
        side_effect=[RuntimeError("model unknown"), trimmed],
    ) as trim, mock.patch(
        "interpreter.core.llm.llm.convert_to_openai_messages",
        return_value=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
        ],
    ), mock.patch(
        "interpreter.core.llm.llm._fill_reasoning_content"
    ):
        list(llm.run(messages))

    assert trim.call_count == 2
    assert trim.call_args_list[1].kwargs["max_tokens"] == 8000
    assert captured["params"]["messages"] == trimmed


def test_load_ollama_non_response_error_tags_skip_close_and_treat_as_missing():
    """A non-Response tag error object without .ok is treated as no models."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    response = mock.Mock()
    response.ok = False

    with mock.patch(
        "interpreter.core.llm.llm._run_with_metadata_deadline",
        side_effect=lambda callback, *args, **kwargs: callback(),
    ), mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=response
    ):
        assert llm.load(auxiliary_title_request=True, announce=False) is False

    response.json.assert_not_called()
    response.close.assert_not_called()


def test_load_ollama_aux_tag_error_after_model_switch_propagates():
    """An auxiliary tag failure after switching models propagates without touching new state."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"

    def switch_and_fail(*args, **kwargs):
        llm.model = "ollama/other"
        raise RuntimeError("tag lookup failed after switch")

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", side_effect=switch_and_fail
    ):
        with pytest.raises(RuntimeError, match="tag lookup failed after switch"):
            llm.load(auxiliary_title_request=True, announce=False)

    assert llm.model == "ollama/other"
    interp.computer.ai._warm_up_ollama.assert_not_called()


def test_load_ollama_aux_missing_model_after_switch_skips_state_cleanup():
    """A title request whose model was switched during tags returns before model setup."""
    interp = _interp()
    interp.computer.ai = SimpleNamespace(_warm_up_ollama=mock.Mock())
    llm = Llm(interp)
    llm.model = "ollama/llama3"
    llm.api_base = "http://ollama:11434"
    tags_response = mock.Mock()
    tags_response.ok = True

    def switch_in_json():
        llm.model = "ollama/other"
        return {"models": []}

    tags_response.json.side_effect = switch_in_json

    with mock.patch(
        "interpreter.core.llm.llm.requests.get", return_value=tags_response
    ):
        assert llm.load(auxiliary_title_request=True, announce=False) is False

    assert llm.model == "ollama/other"
    interp.computer.ai._warm_up_ollama.assert_not_called()


def test_ollama_warmup_request_prefers_live_context_and_max_tokens():
    """Limits changed during Ollama discovery take precedence over discovered ones."""
    llm = Llm(_interp())
    llm.model = "ollama/model"
    llm._is_loaded = True
    llm.supports_functions = False
    llm.supports_vision = False
    llm.context_window = 4096
    llm.max_tokens = 1024
    captured = {}

    def capture_params(_llm, params):
        captured["params"] = params
        return iter(())

    limits_token = llm_module._OLLAMA_LOADING_LIMITS.set(
        ("ollama/model", 8192, 1638)
    )
    ping_token = llm_module._OLLAMA_WARMUP_PING.set(True)
    try:
        with mock.patch(
            "interpreter.core.llm.llm.run_text_llm", side_effect=capture_params
        ), mock.patch(
            "interpreter.core.llm.llm.convert_to_openai_messages",
            side_effect=lambda msgs, system_message=None, **kwargs: (
                ([{"role": "system", "content": system_message}]
                 if system_message is not None else [])
                + list(msgs)
            ),
        ), mock.patch(
            "interpreter.core.llm.llm.tt.trim",
            side_effect=lambda msgs, **kwargs: msgs,
        ):
            list(llm.run(_MESSAGES))
    finally:
        llm_module._OLLAMA_WARMUP_PING.reset(ping_token)
        llm_module._OLLAMA_LOADING_LIMITS.reset(limits_token)

    assert captured["params"]["max_tokens"] == 1024


def test_title_encoding_lookup_rejects_duplicate_inflight_lookup(monkeypatch):
    """A duplicate lookup for a tokenizer already in flight fails immediately."""
    endpoint = ("model", "busy-model")
    monkeypatch.setattr(
        llm_module, "_TITLE_ENCODING_LOOKUPS_IN_FLIGHT", {endpoint}
    )
    monkeypatch.setattr(llm_module, "_TITLE_ENCODING_LOOKUP_OWNERS", {})

    with pytest.raises(TimeoutError, match="already in flight"):
        llm_module._run_title_encoding_lookup(
            endpoint, lambda: pytest.fail("duplicate lookup ran its callback")
        )


@pytest.mark.parametrize("failure", [RuntimeError("start failed"), KeyboardInterrupt("start interrupted")])
def test_title_encoding_lookup_releases_reservation_when_start_fails(monkeypatch, failure):
    """A failed or interrupted lookup start leaves no stale in-flight reservation."""
    monkeypatch.setattr(llm_module, "_TITLE_ENCODING_LOOKUPS_IN_FLIGHT", set())
    monkeypatch.setattr(llm_module, "_TITLE_ENCODING_LOOKUP_OWNERS", {})
    monkeypatch.setattr(llm_module, "TITLE_ENCODING_LOOKUP_TIMEOUT", 0.05)
    started_workers = []

    if isinstance(failure, KeyboardInterrupt):
        class FailingThread:
            def __init__(self, target=None, args=(), kwargs=None, daemon=None):
                self._worker = threading.Thread(
                    target=target, args=args, kwargs=kwargs or {}, daemon=daemon
                )

            def start(self):
                self._worker.start()
                started_workers.append(self._worker)
                raise failure
    else:
        class FailingThread:
            def __init__(self, *args, **kwargs):
                pass

            def start(self):
                raise failure

    with mock.patch.object(
        llm_module,
        "threading",
        SimpleNamespace(Thread=FailingThread, Event=threading.Event),
    ):
        with pytest.raises(type(failure)):
            llm_module._run_title_encoding_lookup(
                ("model", "interrupted-model"),
                lambda: pytest.fail("cancelled worker ran its callback"),
            )
    for worker in started_workers:
        worker.join(2)
        assert not worker.is_alive()
    assert ("model", "interrupted-model") not in llm_module._TITLE_ENCODING_LOOKUPS_IN_FLIGHT
    assert ("model", "interrupted-model") not in llm_module._TITLE_ENCODING_LOOKUP_OWNERS


def test_title_encoding_lookup_releases_registration_when_handoff_interrupts(monkeypatch):
    """Interrupting proceed.set() cancels an unhanded lookup without leaking its token."""
    monkeypatch.setattr(llm_module, "_TITLE_ENCODING_LOOKUPS_IN_FLIGHT", set())
    monkeypatch.setattr(llm_module, "_TITLE_ENCODING_LOOKUP_OWNERS", {})
    callbacks = []
    events = []

    class InterruptingEvent:
        def __init__(self):
            self._event = threading.Event()
            self._set_calls = 0

        def wait(self, timeout=None):
            return self._event.wait(timeout)

        def is_set(self):
            return self._event.is_set()

        def set(self):
            self._set_calls += 1
            if self._set_calls == 1:
                raise KeyboardInterrupt("handoff interrupted")
            self._event.set()

    def make_event():
        event = InterruptingEvent() if not events else threading.Event()
        events.append(event)
        return event

    endpoint = ("model", "handoff-interrupted")
    with mock.patch.object(llm_module, "_MetadataEvent", make_event):
        with pytest.raises(KeyboardInterrupt, match="handoff interrupted"):
            llm_module._run_title_encoding_lookup(
                endpoint, lambda: callbacks.append("called")
            )

    deadline = time.monotonic() + 2
    while (
        endpoint in llm_module._TITLE_ENCODING_LOOKUPS_IN_FLIGHT
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    assert callbacks == []
    assert endpoint not in llm_module._TITLE_ENCODING_LOOKUPS_IN_FLIGHT
    assert endpoint not in llm_module._TITLE_ENCODING_LOOKUP_OWNERS


def test_title_encoding_lookup_deadline_falls_back_without_caching(monkeypatch):
    """A blocked tiktoken lookup returns the byte-count fallback at the deadline."""
    monkeypatch.setattr(llm_module, "_TITLE_ENCODINGS", {})
    monkeypatch.setattr(llm_module, "TITLE_ENCODING_LOOKUP_TIMEOUT", 0.05)
    monkeypatch.setattr(llm_module, "_TITLE_ENCODING_LOOKUPS_IN_FLIGHT", set())
    started = threading.Event()
    release = threading.Event()

    def encoding_for_model(model):
        started.set()
        assert release.wait(5)
        return object()

    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        SimpleNamespace(encoding_for_model=encoding_for_model),
    )

    class EntrySynchronizedEvent(threading.Event):
        """Hold the deadline wait until the lookup worker has actually entered."""

        def wait(self, timeout=None):
            assert started.wait(2)
            return super().wait(timeout)

    try:
        with mock.patch.object(
            llm_module,
            "threading",
            SimpleNamespace(
                Event=EntrySynchronizedEvent, Thread=threading.Thread
            ),
        ):
            began = time.monotonic()
            assert _get_title_encoding("slow-model") is None
            assert time.monotonic() - began < 2
        assert started.is_set()
        assert "slow-model" not in llm_module._TITLE_ENCODINGS
    finally:
        release.set()
    deadline = time.monotonic() + 5
    while (
        ("model", "slow-model") in llm_module._TITLE_ENCODING_LOOKUPS_IN_FLIGHT
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    assert ("model", "slow-model") not in llm_module._TITLE_ENCODING_LOOKUPS_IN_FLIGHT
