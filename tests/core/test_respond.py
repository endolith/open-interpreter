import io
import itertools
from types import SimpleNamespace
from unittest import mock

import pytest
from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text

from interpreter import OpenInterpreter
from interpreter.core.respond import (
    _error_body,
    _pending_code_message,
    display_provider_error,
    respond,
)


class FakeLanguage:
    name = "Python"
    file_extension = "py"


def _code_interpreter(*, language="python", code="1+1"):
    terminal = SimpleNamespace(
        languages=[FakeLanguage()],
        get_language=lambda lang: FakeLanguage() if lang == "python" else None,
    )

    def run(lang, code_to_run, **run_kwargs):
        yield {"type": "console", "format": "output", "content": "42"}

    computer = SimpleNamespace(
        terminal=terminal,
        import_computer_api=False,
        system_message="",
        run=run,
        verbose=False,
        debug=False,
        emit_images=False,
        max_output=2800,
        save_skills=True,
        to_dict=lambda: {},
    )

    return SimpleNamespace(
        system_message="You are helpful.",
        custom_instructions="",
        messages=[
            {"role": "assistant", "type": "code", "format": language, "content": code}
        ],
        computer=computer,
        llm=SimpleNamespace(run=lambda msgs: iter([]), supports_vision=False, max_budget=0),
        verbose=False,
        debug=False,
        auto_run=True,
        loop=False,
        loop_message="continue",
        loop_breakers=[],
        sync_computer=False,
        offline=True,
        os=False,
        display_message=mock.Mock(),
        max_output=2800,
    )


def test_unsupported_language_yields_console_output():
    """Unknown language names produce a console error instead of executing code."""
    interpreter = _code_interpreter(language="brainfuck", code="++")
    chunks = list(itertools.islice(respond(interpreter), 3))
    outputs = [c for c in chunks if c.get("format") == "output"]
    assert outputs
    assert "disabled or not supported" in outputs[0]["content"]


def test_text_language_converted_to_assistant_message():
    """Code blocks with language 'text' are stored as plain assistant messages, not executed."""
    interpreter = _code_interpreter(language="text", code="notes here")
    list(itertools.islice(respond(interpreter), 1))
    assert interpreter.messages[-1]["type"] == "message"
    assert "notes here" in interpreter.messages[-1]["content"]


def test_py_alias_normalizes_to_python():
    """A ```py fence runs as python: canonical format stored, run called with 'python' (issue #323)."""
    interpreter = _code_interpreter(language="py", code="x = 1")
    seen = []
    inner_run = interpreter.computer.run

    def recording_run(lang, code_to_run, **run_kwargs):
        seen.append(lang)
        return inner_run(lang, code_to_run, **run_kwargs)

    interpreter.computer.run = recording_run
    interpreter.computer.terminal = SimpleNamespace(
        languages=[FakeLanguage()],
        get_language=lambda lang: FakeLanguage() if lang in ("python", "py") else None,
    )
    list(itertools.islice(respond(interpreter), 10))
    assert seen and all(lang == "python" for lang in seen)
    assert interpreter.messages[-1]["format"] == "python"


def test_functions_execute_hallucination_parsed():
    """LLM hallucinations like functions.execute({...}) are parsed into real executable code."""
    code = 'functions.execute({"language": "python", "code": "7*6"})'
    interpreter = _code_interpreter(code=code)
    gen = respond(interpreter)
    list(itertools.islice(gen, 3))
    assert interpreter.messages[0]["content"] == "7*6"
    assert interpreter.messages[0]["format"] == "python"


def test_executeexecute_suffix_stripped():
    """A trailing 'executeexecute' artifact from model output is removed before code runs."""
    interpreter = _code_interpreter(code="print(1)executeexecute")
    list(itertools.islice(respond(interpreter), 3))
    assert interpreter.messages[0]["content"] == "print(1)"


def test_json_code_block_parsed():
    """JSON-shaped code content is parsed to extract language and code fields for execution."""
    interpreter = _code_interpreter(code='{"language": "python", "code": "8*8"}')
    list(itertools.islice(respond(interpreter), 3))
    assert interpreter.messages[0]["content"] == "8*8"


def test_json_code_block_alias_normalizes_to_python():
    """A JSON-wrapped block saying "py" is normalized after extraction (issue #323).

    The alias normalization used to run before the wrapped-code branches, which
    replace the language again — so `{"language": "py", ...}` bypassed the
    python-only fix-ups and stored "py" instead of "python".
    """
    interpreter = _code_interpreter(code='{"language": "py", "code": "x = 1"}')
    seen = []
    inner_run = interpreter.computer.run

    def recording_run(lang, code_to_run, **run_kwargs):
        seen.append(lang)
        return inner_run(lang, code_to_run, **run_kwargs)

    interpreter.computer.run = recording_run
    interpreter.computer.terminal = SimpleNamespace(
        languages=[FakeLanguage()],
        get_language=lambda lang: FakeLanguage() if lang in ("python", "py") else None,
    )
    list(itertools.islice(respond(interpreter), 10))

    assert seen and all(lang == "python" for lang in seen)
    assert interpreter.messages[-1]["format"] == "python"


def test_llm_run_when_last_message_not_code():
    """When the last message is not code, respond delegates to llm.run instead of executing."""
    interpreter = _code_interpreter()
    interpreter.messages = [{"role": "user", "type": "message", "content": "hi"}]
    interpreter.llm.run = lambda msgs: iter([{"type": "message", "content": "hello"}])
    chunks = list(respond(interpreter))
    assert {"role": "assistant", "type": "message", "content": "hello"} in chunks


def _message_interpreter():
    """An interpreter whose last message is plain text (no code to execute)."""
    interpreter = _code_interpreter()
    interpreter.messages = [{"role": "user", "type": "message", "content": "hi"}]
    return interpreter


def test_respond_assembles_full_system_message():
    """respond() builds the system message from the base, language-specific
    messages, custom instructions, and the computer API message."""
    interpreter = _message_interpreter()
    interpreter.computer.import_computer_api = True
    interpreter.computer.system_message = "COMPUTER MSG"
    interpreter.custom_instructions = "CUSTOM MSG"

    class LangWithSystemMessage:
        name = "Python"
        file_extension = "py"
        system_message = "LANG MSG"

    interpreter.computer.terminal.languages = [LangWithSystemMessage()]
    captured = {}
    interpreter.llm.run = lambda msgs: (captured.update(msgs=msgs), iter([]))[1]

    list(respond(interpreter))

    content = captured["msgs"][0]["content"]
    assert content.startswith("You are helpful.")
    assert "LANG MSG" in content
    assert "CUSTOM MSG" in content
    assert "COMPUTER MSG" in content


def _panel_text(mock_rich_print):
    """Return the text a Panel was asked to render.

    str(Panel) is just the object repr, so assertions reach into the Markdown
    renderable the Panel wraps and read its source text -- that is what the
    user ends up looking at once Rich renders it.
    """
    panel = mock_rich_print.call_args[0][0]
    renderable = panel.renderable
    return str(getattr(renderable, "markup", renderable))


def _hint_text(interpreter):
    """Return the hint messages respond() passed to display_message."""
    return " ".join(
        str(call.args[0])
        for call in interpreter.display_message.call_args_list
        if call.args
    )


def _render_panel(panel, encoding="utf-8"):
    """Render a Panel the way Rich would and return the visible text."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, write_through=True)
    console = Console(
        file=stream,
        force_terminal=False,
        color_system=None,
        width=80,
        legacy_windows=False,
    )
    console.print(panel)
    stream.flush()
    return raw.getvalue().decode(encoding)


def test_respond_handles_budget_exceeded():
    """respond() reports the session/max budget and stops on BudgetExceededError.

    max_budget lives on interpreter.llm, not on the interpreter itself (the CLI
    flag and the profile loader both write interpreter.llm.max_budget). The
    handler read interpreter.max_budget, so reaching the budget raised
    AttributeError instead of showing the message. The fake interpreter now
    carries max_budget where the real one does, so the message must render.
    """
    import litellm

    interpreter = _message_interpreter()
    interpreter.llm.max_budget = 5

    def run(msgs):
        raise litellm.exceptions.BudgetExceededError(current_cost=0, max_budget=5)

    interpreter.llm.run = run
    list(respond(interpreter))

    shown = interpreter.display_message.call_args[0][0]
    assert "Max budget exceeded" in shown
    assert "5" in shown  # the limit is reported, not swallowed by an AttributeError


def test_respond_shows_the_providers_own_auth_error():
    """An auth error is shown verbatim and re-raised, not rewritten as OpenAI advice.

    The provider's message names the provider and the credential that failed,
    which is what the reader needs. Substituting generic "issue with your API
    key" text lost that, and pointed users at OPENAI_API_KEY regardless of
    which provider had actually refused the request.
    """
    interpreter = _message_interpreter()
    interpreter.offline = False

    def run(msgs):
        raise Exception("litellm.AuthenticationError: anthropic api key sk-ant-... invalid")

    interpreter.llm.run = run
    with mock.patch("interpreter.core.respond.rich_print") as rich:
        with pytest.raises(Exception, match="anthropic api key"):
            list(respond(interpreter))

    assert "anthropic api key" in _panel_text(rich)
    assert "Check the API key" in _hint_text(interpreter)


def test_respond_does_not_swallow_a_rate_limit_error():
    """A quota failure reaches the caller instead of ending the session silently.

    The old handler printed a billing paragraph and did not re-raise, so a rate
    limit ended the turn with no output and no exception -- the user saw a
    message and then nothing else happened.
    """
    import litellm

    interpreter = _message_interpreter()
    interpreter.offline = False

    def run(msgs):
        raise litellm.exceptions.RateLimitError(
            "You exceeded your current quota", "openai", "gpt-4o"
        )

    interpreter.llm.run = run
    with mock.patch("interpreter.core.respond.rich_print") as rich:
        with pytest.raises(litellm.exceptions.RateLimitError):
            list(respond(interpreter))

    assert "exceeded your current quota" in _panel_text(rich)
    assert "rate-limited" in _hint_text(interpreter)


def test_respond_reports_a_mistyped_model_as_a_mistyped_model():
    """A wrong model name is reported as a wrong model name, not a billing problem.

    The provider says "The model 'gpt-4oo' does not exist or you do not have
    access to it". The old handler looked for the literal substring "model does
    not exist", which does not appear there, so it fell through to its default
    branch and told the user to add a payment method.
    """
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4oo"

    def run(msgs):
        raise Exception(
            "litellm.BadRequestError: The model `gpt-4oo` does not exist "
            "or you do not have access to it."
        )

    interpreter.llm.run = run
    with mock.patch("interpreter.core.respond.rich_print") as rich:
        with pytest.raises(Exception, match="does not exist"):
            list(respond(interpreter))

    rendered = _panel_text(rich)
    assert "does not exist" in rendered
    assert "payment method" not in rendered
    assert "billing" not in rendered.lower()
    assert "Check the model name" in _hint_text(interpreter)


def test_respond_reraises_an_error_that_rejects_the_displayed_marker():
    """An exception type that rejects new attributes still reaches the caller.

    respond() marks the error it has already shown so the interactive loop does
    not print it a second time. That marker is best-effort: when the exception's
    type forbids new attributes, the provider's error must still propagate
    rather than being replaced by the marker's AttributeError.
    """

    class ReadOnlyError(Exception):
        def __setattr__(self, name, value):
            raise AttributeError(f"{name} is read-only")

    interpreter = _message_interpreter()
    interpreter.llm.model = "gpt-4o"

    def run(msgs):
        raise ReadOnlyError("provider refused")

    interpreter.llm.run = run
    with mock.patch("interpreter.core.respond.rich_print"):
        with pytest.raises(ReadOnlyError, match="provider refused"):
            list(respond(interpreter))


def test_respond_error_does_not_prompt_or_change_the_model():
    """An access error shows the provider's message and re-raises, with no prompt.

    The old handler asked whether to switch to Open Interpreter's hosted `i`
    model and blocked on input(), which also broke headless runs. Nothing is
    asked and the configured model is left alone.
    """
    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.model = "gpt-4o"

    def run(msgs):
        raise Exception("You do not have access to this model")

    interpreter.llm.run = run
    with mock.patch("builtins.input") as prompt:
        with mock.patch("interpreter.core.respond.rich_print"):
            with pytest.raises(Exception, match="have access"):
                list(respond(interpreter))

    prompt.assert_not_called()
    assert interpreter.llm.model == "gpt-4o"
    assert "account has access" in _hint_text(interpreter)


def test_respond_generic_error_adds_no_hint():
    """An unrecognized failure shows only the provider's panel, with no guessed advice."""
    interpreter = _message_interpreter()
    interpreter.offline = False

    def run(msgs):
        raise Exception("something odd happened")

    interpreter.llm.run = run
    with mock.patch("interpreter.core.respond.rich_print"):
        with pytest.raises(Exception, match="something odd"):
            list(respond(interpreter))

    assert "Hint:" not in _hint_text(interpreter)


def test_respond_auth_hint_mentions_a_profile_api_key():
    """When llm.api_key is configured, the auth hint explains the provider mismatch."""
    import litellm

    interpreter = _message_interpreter()
    interpreter.offline = False
    interpreter.llm.api_key = "configured"

    def run(msgs):
        raise litellm.exceptions.AuthenticationError(
            "invalid key", "anthropic", "claude"
        )

    interpreter.llm.run = run
    with mock.patch("interpreter.core.respond.rich_print"):
        with pytest.raises(litellm.exceptions.AuthenticationError):
            list(respond(interpreter))

    assert "llm.api_key" in _hint_text(interpreter)


def test_respond_not_found_error_hints_at_the_model_name():
    """A 404 from the provider adds a model-name hint without billing advice."""
    import litellm

    interpreter = _message_interpreter()
    interpreter.offline = False

    def run(msgs):
        raise litellm.exceptions.NotFoundError("model not found", "openai", "gpt-x")

    interpreter.llm.run = run
    with mock.patch("interpreter.core.respond.rich_print"):
        with pytest.raises(litellm.exceptions.NotFoundError):
            list(respond(interpreter))

    assert "Check the model name" in _hint_text(interpreter)
    assert "billing" not in _hint_text(interpreter).lower()


def test_display_provider_error_names_the_exception_type_when_there_is_no_message():
    """A provider that raises without a message still produces a usable panel.

    Empty-string errors are rare but real; an empty box tells the user nothing
    about what failed.
    """
    with mock.patch("interpreter.core.respond.rich_print") as rich:
        display_provider_error(Exception(""))

    assert "Exception" in _panel_text(rich)


def test_display_provider_error_unwraps_an_html_body():
    """An HTML error page is converted to readable text instead of shown as markup.

    Gateways commonly answer a failed request with an HTML page. Rendered as
    Markdown, the markup is noise that buries the status line the user needs.
    """
    error = (
        "litellm.APIError: OpenrouterException - <!DOCTYPE html><html><body>"
        "<h1>502 Bad Gateway</h1></body></html>"
    )
    rendered = str(_error_body(error))

    assert "502 Bad Gateway" in rendered
    assert "OpenrouterException" in rendered
    assert "<!DOCTYPE" not in rendered


def test_display_provider_error_leaves_plain_text_alone():
    """A normal error message is passed through untouched."""
    error = "litellm.BadRequestError: unsupported parameter: 'reasoning_effort'"
    assert _error_body(error) == error


def test_display_provider_error_preserves_diagnostic_tokens():
    """Plain provider text must be rendered literally, not parsed as Markdown.

    Rich Markdown drops tokens like ``<image>``, turning an actionable provider
    message into a confusing one. The panel must use Text for plain errors and
    the rendered output must still contain the token.
    """
    error = Exception("Unexpected token <image> in prompt")
    with mock.patch("interpreter.core.respond.rich_print") as rich:
        display_provider_error(error)

    panel = rich.call_args[0][0]
    assert isinstance(panel.renderable, Text)
    assert "<image>" in _render_panel(panel)


def test_display_provider_error_uses_markdown_for_converted_html():
    """HTML error pages stay readable after being converted to Markdown."""
    error = Exception(
        "litellm.APIError: OpenrouterException - <!DOCTYPE html><html><body>"
        "<h1>502 Bad Gateway</h1></body></html>"
    )
    with mock.patch("interpreter.core.respond.rich_print") as rich:
        display_provider_error(error)

    panel = rich.call_args[0][0]
    assert isinstance(panel.renderable, Markdown)
    rendered = _render_panel(panel)
    assert "502 Bad Gateway" in rendered
    assert "<h1>" not in rendered


def test_display_provider_error_escapes_unencodable_text(capsys):
    """Strict ASCII stdout must still get a readable, non-crashing error panel.

    A provider message can contain characters the terminal cannot encode. The
    first rendering raises UnicodeEncodeError; the escaped fallback must print
    the message instead, so display_provider_error does not replace the
    original provider failure.
    """
    encoding_error = UnicodeEncodeError(
        "ascii", "modèle", 0, 1, "ordinal not in range(128)"
    )
    with mock.patch(
        "interpreter.core.respond.rich_print", side_effect=encoding_error
    ):
        display_provider_error(Exception("modèle 不可用"))

    rendered = capsys.readouterr().out
    assert "mod\\xe8le" in rendered
    assert "\\u4e0d\\u53ef\\u7528" in rendered
    assert "Provider error" in rendered


def test_display_provider_error_never_masks_the_original_error():
    """Even when Rich cannot print either panel, display fails silently."""
    encoding_error = UnicodeEncodeError(
        "ascii", "modèle", 0, 1, "ordinal not in range(128)"
    )
    with mock.patch("interpreter.core.respond.rich_print", side_effect=encoding_error):
        display_provider_error(Exception("modèle 不可用"))


def test_display_provider_error_formats_a_json_body_as_bullets():
    """A JSON error body is rendered as bullets, not one minified line.

    OpenRouter and DeepSeek answer a failed request with {"error": {...}}.
    Left as a string, the fields that make it actionable (message, type, code)
    run together; as bullets they line up under the provider's own wording.
    The text before the JSON still names the exception class and provider.
    """
    error = (
        'litellm.BadRequestError: Error code: 400 - {"error": '
        '{"message": "The model `gpt-4oo` does not exist", '
        '"type": "invalid_request_error", "code": "model_not_found"}}'
    )
    rendered = str(_error_body(error))

    assert "litellm.BadRequestError" in rendered
    assert "- **message**: The model `gpt-4oo` does not exist" in rendered
    assert "- **type**: invalid_request_error" in rendered
    assert "- **code**: model_not_found" in rendered
    assert '{"error"' not in rendered


def test_display_provider_error_formats_nested_json_and_lists():
    """Nested objects and list items keep their structure as nested bullets.

    A list can mix objects and plain values; plain values become plain bullets
    at the list's own indent instead of being dropped or stringified with
    their surrounding JSON.
    """
    error = (
        '{"error": {"message": "bad", '
        '"details": [{"field": "model"}, {"field": "key"}, "missing_api_key"]}}'
    )
    rendered = str(_error_body(error))

    assert "- **error**:" in rendered
    assert "  - **message**: bad" in rendered
    assert "  - **details**:" in rendered
    assert "      - **field**: model" in rendered
    assert "      - **field**: key" in rendered
    assert "    - missing_api_key" in rendered


def test_display_provider_error_leaves_a_python_repr_body_alone():
    """litellm renders the body as a Python repr, which is not JSON.

    Single-quoted reprs must pass through rather than being half-parsed; the
    JSON formatter is deliberately strict and silent when parsing fails.
    """
    error = "litellm.BadRequestError: Error code: 400 - {'error': {'message': 'bad'}}"
    assert _error_body(error) == error


def test_display_provider_error_keeps_the_fields_when_the_message_is_vague():
    """A provider's own wording can be vague or wrong; its fields stay visible.

    #467 shows the provider's message instead of substituting our prose, which
    is right when the message is accurate but not when it is just "Bad
    Request". Rendering the JSON body as bullets keeps `type`, `param` and
    `code` in the panel exactly then, so it still says what was objected to.
    """
    error = (
        'litellm.BadRequestError: Error code: 400 - {"error": '
        '{"message": "Bad Request", "type": "invalid_request_error", '
        '"param": "reasoning_effort", "code": "invalid_value"}}'
    )
    rendered = str(_error_body(error))

    assert "- **message**: Bad Request" in rendered
    assert "- **type**: invalid_request_error" in rendered
    assert "- **param**: reasoning_effort" in rendered
    assert "- **code**: invalid_value" in rendered


def test_error_body_falls_back_when_json_nesting_exceeds_the_recursion_limit():
    """A deeply nested body must not replace the provider's error.

    json.loads and the recursive bullet builder raise RecursionError once a
    body is nested past the interpreter's limit. Left uncaught, that escaped
    before the panel printed, so the CLI showed a formatter crash instead of
    the provider's message.
    """
    depth = 20000
    error = "litellm.APIError: " + '{"x":' * depth + "0" + "}" * depth
    assert _error_body(error) == error


def test_display_provider_error_keeps_text_after_the_json_body():
    """Text after the JSON body stays visible instead of being dropped.

    litellm appends "LiteLLM Retried: N times" after the provider's body when
    it retried the request. The JSON branch slices at the last "}", so that
    trailing context used to disappear even though the raw message showed it.
    """
    error = (
        'litellm.APIError: Error code: 502 - {"error": {"message": "upstream"}}'
        "\nLiteLLM Retried: 2 times"
    )
    rendered = str(_error_body(error))

    assert "- **message**: upstream" in rendered
    assert rendered.endswith("LiteLLM Retried: 2 times")


def test_respond_offline_errors_are_re_raised():
    """Offline sessions re-raise errors rather than swallowing them."""
    interpreter = _message_interpreter()
    interpreter.llm.model = "gpt-4o"

    def run(msgs):
        raise Exception("You do not have access to this model")

    interpreter.llm.run = run
    with mock.patch("interpreter.core.respond.rich_print"):
        with pytest.raises(Exception, match="have access"):
            list(respond(interpreter))


def test_respond_rewrites_import_computer():
    """Python code is stripped of `import computer` when the computer API is
    enabled."""
    interpreter = _code_interpreter(code="import computer\nprint('hi')")
    interpreter.computer.import_computer_api = True
    captured = []

    def run(lang, code, stream=False):
        captured.append(code)
        return iter([{"type": "console", "format": "output", "content": "ok"}])

    interpreter.computer.run = run
    list(itertools.islice(respond(interpreter), 3))

    assert captured
    assert "import computer\n" not in captured[0]
    assert "print('hi')" in captured[0]


def test_respond_parses_bare_json_language_dict():
    """Bare {language: ..., code: ...} dicts are parsed like JSON code blocks."""
    interpreter = _code_interpreter(code='{language: "python", code: "9*9"}')
    list(itertools.islice(respond(interpreter), 3))
    assert interpreter.messages[0]["content"] == "9*9"


def test_respond_yields_traceback_when_code_runner_fails():
    """A failing code runner yields the traceback as console output."""
    interpreter = _code_interpreter()

    def run(lang, code, stream=False):
        raise RuntimeError("nope")

    interpreter.computer.run = run
    chunks = list(itertools.islice(respond(interpreter), 4))
    outputs = [c for c in chunks if c.get("format") == "output"]
    assert any("RuntimeError" in c["content"] for c in outputs)


def test_respond_loop_message_is_inserted():
    """respond() appends the loop message and re-runs the LLM until a loop
    breaker appears."""
    interpreter = _code_interpreter()
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "partial answer"}
    ]
    interpreter.loop = True
    interpreter.loop_message = "Proceed."
    interpreter.loop_breakers = ["The task is complete"]
    captured = {}

    def make_run():
        calls = {"n": 0}

        def run(msgs):
            captured["msgs"] = msgs
            calls["n"] += 1
            if calls["n"] == 1:
                # First response has no loop breaker, so respond() inserts the
                # loop message for the next turn.
                interpreter.messages.append(
                    {"role": "assistant", "type": "message", "content": "still working"}
                )
            else:
                # The second response completes the task.
                interpreter.messages.append(
                    {
                        "role": "assistant",
                        "type": "message",
                        "content": "The task is complete",
                    }
                )
            return iter([])

        return run

    interpreter.llm.run = make_run()
    list(respond(interpreter))

    assert captured["msgs"][-1]["content"] == "Proceed."


def test_respond_os_mode_expands_loop_message():
    """In OS mode the loop message asks for a verification screenshot."""
    interpreter = _code_interpreter()
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "partial"}
    ]
    interpreter.loop = True
    interpreter.loop_message = (
        "If the entire task I asked for is done, stop."
    )
    interpreter.loop_breakers = ["stop"]
    interpreter.os = True
    captured = {}

    def make_run():
        calls = {"n": 0}

        def run(msgs):
            captured["msgs"] = msgs
            calls["n"] += 1
            if calls["n"] == 1:
                interpreter.messages.append(
                    {"role": "assistant", "type": "message", "content": "still working"}
                )
            else:
                interpreter.messages.append(
                    {
                        "role": "assistant",
                        "type": "message",
                        "content": "The task is done, stop",
                    }
                )
            return iter([])

        return run

    interpreter.llm.run = make_run()
    list(respond(interpreter))

    assert "take a screenshot to verify" in captured["msgs"][-1]["content"]


def test_respond_requires_messages():
    """respond() raises AssertionError when called with an empty message list."""
    interpreter = _code_interpreter()
    interpreter.messages = []
    with pytest.raises(AssertionError, match="User message was not passed"):
        next(respond(interpreter))


def test_pending_code_message_ignores_trailing_reasoning():
    """A trailing reasoning-only chunk must not hide the code awaiting execution."""
    code = {"role": "assistant", "type": "code", "format": "python", "content": "1+1"}
    reasoning = {
        "role": "assistant",
        "type": "message",
        "content": "",
        "reasoning_content": "done thinking",
    }

    assert _pending_code_message([code, reasoning]) is code
    assert (
        _pending_code_message(
            [
                code,
                reasoning,
                {
                    "role": "computer",
                    "type": "console",
                    "format": "output",
                    "content": "42",
                },
            ]
        )
        is None
    )


def test_respond_loop_stops_when_the_reply_adds_nothing():
    """A reply that leaves the transcript unchanged makes no progress, so loop
    mode must stop instead of re-sending the identical request forever. Without
    this, an empty completion (a content filter stop, an empty provider
    response) livelocks respond() and bills one request per spin."""
    interpreter = _code_interpreter()
    interpreter.messages = [
        {"role": "assistant", "type": "message", "content": "Working on it."}
    ]
    interpreter.loop = True
    interpreter.loop_message = "Proceed."
    interpreter.loop_breakers = ["The task is complete"]

    calls = {"n": 0}

    def run(msgs):
        calls["n"] += 1
        if calls["n"] > 5:
            raise RuntimeError("respond() kept re-prompting after an empty reply")
        # An empty reply: nothing is yielded, so nothing is ever stored.
        return iter([])

    interpreter.llm.run = run
    list(respond(interpreter))

    assert calls["n"] == 1


def test_loop_mode_terminates_on_empty_completions():
    """End to end, through the real llm.run and _respond_and_store: when the
    provider returns empty completions, chat() in loop mode must return instead
    of re-sending the same paid request at an unchanging transcript."""
    interpreter = OpenInterpreter(
        disable_telemetry=True, conversation_history=False, loop=True
    )
    interpreter.llm.model = "gpt-4o"
    interpreter.llm._is_loaded = True
    interpreter.llm.api_key = "x"
    interpreter.llm.supports_functions = False
    interpreter.llm.supports_vision = False
    interpreter.llm.context_window = 8000
    interpreter.llm.max_tokens = 1000

    calls = {"n": 0}

    def completions(**params):
        calls["n"] += 1
        if calls["n"] > 5:
            raise RuntimeError("loop mode kept re-prompting after an empty reply")
        if calls["n"] == 1:
            yield {
                "choices": [
                    {"delta": {"content": "Working on it."}, "finish_reason": None}
                ]
            }
            yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        else:
            # An empty reply, e.g. a content filter stop.
            yield {
                "choices": [
                    {"delta": {"content": None}, "finish_reason": "content_filter"}
                ]
            }

    interpreter.llm.completions = completions

    interpreter.chat("do the thing", display=False)

    assert calls["n"] == 2
    assert interpreter.messages[-1]["content"].strip() == "Working on it."


def test_alias_normalization_updates_the_code_message_not_trailing_reasoning():
    """A py block followed by a reasoning-only chunk stores python on the code."""
    code = {
        "role": "assistant",
        "type": "code",
        "format": "py",
        "content": "x = 1",
    }
    reasoning = {
        "role": "assistant",
        "type": "message",
        "content": "",
        "reasoning_content": "done thinking",
    }
    interpreter = _code_interpreter(language="py", code="x = 1")
    interpreter.messages = [code, reasoning]
    interpreter.computer.terminal = SimpleNamespace(
        languages=[FakeLanguage()],
        get_language=lambda lang: FakeLanguage() if lang in ("python", "py") else None,
    )

    list(itertools.islice(respond(interpreter), 10))

    assert code["format"] == "python"
    assert "format" not in reasoning


def test_error_body_without_prefix_returns_converted_body():
    """An error that starts with markup converts without a prefix line.

    When there is no exception text before the HTML marker, the converted
    body stands alone instead of gaining a leading blank line.
    """
    error = "<!DOCTYPE html><html><body><h1>502 Bad Gateway</h1></body></html>"
    rendered = str(_error_body(error))

    assert "502 Bad Gateway" in rendered
    assert "<!DOCTYPE" not in rendered


def test_error_body_returns_original_when_conversion_fails(monkeypatch):
    """A crashing HTML converter falls back to the raw error text.

    The panel must never hide the provider's message behind a converter
    bug, so _error_body returns the input untouched on failure.
    """
    import interpreter.core.respond as respond_module

    class _BoomConverter:
        body_width = 0

        def handle(self, *_args, **_kwargs):
            raise ValueError("converter blew up")

    monkeypatch.setattr(respond_module.html2text, "HTML2Text", _BoomConverter)
    error = "litellm.APIError: Problem - <!DOCTYPE html><html><body>x</body></html>"

    assert _error_body(error) == error


def test_error_body_returns_original_when_conversion_yields_no_text(monkeypatch):
    """A converter that strips the whole page must not blank out the error.

    _error_body_parts only switches to Markdown when it has text to show; an
    empty conversion falls back to the original string so the panel still
    names the failure instead of rendering an empty box.
    """
    import interpreter.core.respond as respond_module

    class _EmptyConverter:
        body_width = 0

        def handle(self, *_args, **_kwargs):
            return "   "

    monkeypatch.setattr(respond_module.html2text, "HTML2Text", _EmptyConverter)
    error = "<!DOCTYPE html><html><body></body></html>"

    assert _error_body(error) == error


def test_display_provider_error_survives_a_failing_buffer_clear(monkeypatch):
    """Clearing Rich's poisoned buffer is best-effort, not a new failure path.

    A console without a clearable buffer must not replace the provider's error
    with a cleanup exception; the escaped fallback still renders on a fresh
    ASCII console.
    """
    import interpreter.core.respond as respond_module

    encoding_error = UnicodeEncodeError(
        "ascii", "modèle", 0, 1, "ordinal not in range(128)"
    )

    class _NoBufferConsole:
        class _buffer:
            @staticmethod
            def clear():
                raise RuntimeError("no buffer")

    printed = []

    class _RecordingConsole:
        def __init__(self, *_args, **_kwargs):
            pass

        def print(self, renderable):
            printed.append(renderable)

    monkeypatch.setattr(
        respond_module, "rich_print", mock.Mock(side_effect=encoding_error)
    )
    monkeypatch.setattr(respond_module, "get_console", lambda: _NoBufferConsole())
    monkeypatch.setattr(respond_module, "Console", _RecordingConsole)

    display_provider_error(Exception("modèle 不可用"))

    assert len(printed) == 1
    assert "mod\\xe8le" in printed[0].renderable.plain


def test_display_provider_error_falls_back_to_stderr_when_the_console_is_dead(
    monkeypatch, capsys
):
    """If even the fresh ASCII console fails, the message still reaches stderr.

    Losing the panel is acceptable; losing the provider's message is not.
    """
    import interpreter.core.respond as respond_module

    encoding_error = UnicodeEncodeError(
        "ascii", "modèle", 0, 1, "ordinal not in range(128)"
    )

    class _BrokenConsole:
        def __init__(self, *_args, **_kwargs):
            pass

        def print(self, *_args, **_kwargs):
            raise RuntimeError("console is dead")

    monkeypatch.setattr(
        respond_module, "rich_print", mock.Mock(side_effect=encoding_error)
    )
    monkeypatch.setattr(respond_module, "Console", _BrokenConsole)

    display_provider_error(Exception("modèle 不可用"))

    err = capsys.readouterr().err
    assert "Provider error:" in err
    assert "mod\\xe8le" in err


def test_display_provider_error_swallows_a_failing_last_resort_print(monkeypatch):
    """A closed stderr must not let error display mask the original failure."""
    import interpreter.core.respond as respond_module

    encoding_error = UnicodeEncodeError(
        "ascii", "modèle", 0, 1, "ordinal not in range(128)"
    )

    class _BrokenConsole:
        def __init__(self, *_args, **_kwargs):
            pass

        def print(self, *_args, **_kwargs):
            raise RuntimeError("console is dead")

    monkeypatch.setattr(
        respond_module, "rich_print", mock.Mock(side_effect=encoding_error)
    )
    monkeypatch.setattr(respond_module, "Console", _BrokenConsole)
    monkeypatch.setattr("builtins.print", mock.Mock(side_effect=OSError("closed")))

    display_provider_error(Exception("modèle 不可用"))
