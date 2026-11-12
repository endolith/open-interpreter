import os

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import sys

# Note: litellm in DEV mode will load .env files from the current directory
# and all parent directories. This can lead to unexpected API keys being loaded
# if there are .env files in parent folders.
import litellm

litellm.suppress_debug_info = True
litellm.REPEATED_STREAMING_CHUNK_LIMIT = 99999999

import copy
import json
import logging
import subprocess
import time

import requests
import tokentrim as tt

from .providers import OpenRouterCatalogError, openrouter_model_entry

from .run_text_llm import run_text_llm
from .run_tool_calling_llm import (
    build_tool_schema,
    process_messages,
    run_tool_calling_llm,
    tool_conversion_overhead,
    tool_schema,
)
from .utils.cache_aware_trim import (
    ContextOverflowError,
    _count_text,
    _get_encoding,
    _retained_history,
    cache_aware_trim,
)
from .utils.convert_to_openai_messages import convert_to_openai_messages

# Create or get the logger
logger = logging.getLogger("LiteLLM")


class SuppressDebugFilter(logging.Filter):
    def filter(self, record):
        # Suppress only the specific message containing the keywords
        if "cost map" in record.getMessage():
            return False  # Suppress this log message
        return True  # Allow all other messages


def _supports_vision(model: str) -> bool | None:
    """Return whether litellm knows the model accepts image input.

    litellm's registry lags provider releases and does not know some
    ``openrouter/`` slugs, which would make OI treat a vision model as
    text-only and silently drop images. Fall back to the OpenRouter catalog,
    which is authoritative for the exact slug.

    Returns None when the catalog cannot be fetched, so the caller can abort
    before sending the request and retry on a later run instead of treating
    the model as text-only.
    """
    try:
        if litellm.supports_vision(model):
            return True
        if model.lower().startswith("openrouter/"):
            entry = openrouter_model_entry(model)
            if entry is None:
                # The catalog is reachable but does not list this slug, so its
                # capability is unknown, not text-only. Fail the request
                # instead of silently dropping images.
                return None
            modalities = (entry.get("architecture") or {}).get("input_modalities") or []
            return "image" in modalities
    except OpenRouterCatalogError:
        return None
    except Exception:
        pass
    return False


def _messages_contain_images(messages):
    """Whether any converted message carries an `image_url` content part.

    Image parts are base64 data URLs, not text: tokenizing them literally makes
    one screenshot look larger than an entire context window, so the trim
    branch below must count them differently (see ``cache_aware_trim``).
    """
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                return True
    return False


def _image_trim_limit(llm, model):
    """Token budget for image-bearing prompts, mirroring the branches below.

    Returns ``None`` when neither an explicit window nor a known model is
    available; the caller then falls back to the same conservative 8000-token
    budget the text path warns about for unknown models.
    """
    if llm.context_window and llm.max_tokens:
        return llm.context_window - llm.max_tokens - 25  # arbitrary buffer
    if llm.context_window:
        return llm.context_window
    if model:
        try:
            window = litellm.get_model_info(model).get("max_input_tokens")
        except Exception:
            window = None
        if window:
            return window - (llm.max_tokens or 0) - 25
    return None


def _runner_request_overhead(llm, model):
    """Tokens the selected runner adds to the request after trimming.

    `cache_aware_trim` sees only the conversation, but `run_tool_calling_llm`
    attaches the `execute` tool schema and `run_text_llm` appends
    `execution_instructions` to the system message.  Both count against the
    provider's context window, so trimming must leave room for them or a prompt
    that fits on paper is still rejected.  The schema is measured with the
    interpreter's real language list: the template's empty enum undercounts the
    text the provider receives.
    """
    if llm.supports_functions:
        try:
            payload = [build_tool_schema(llm)]
        except AttributeError:
            # An interpreter without a terminal (stub or test wiring) cannot
            # fill the language enum; measure the template instead of charging
            # zero.
            payload = [tool_schema]
    else:
        payload = llm.execution_instructions
    if not payload:
        return 0
    return _count_text(json.dumps(payload), _get_encoding(model), model)


def _image_trim_reserve(llm, messages, model, known_endpoint=True):
    """Tokens to reserve when trimming an image-bearing conversation.

    On top of the runner's fixed additions (the tool schema or the text
    runner's instructions), the tool-calling runner rewrites legacy
    `function_call` turns into `tool_calls` after trimming.  That rewrite adds
    ids and wrappers per call, so the budget must leave room for the delta or
    a history that fits on paper is rejected once it is sent in the modern
    shape.  The request is also backfilled with copied reasoning text after
    trimming (see ``_reasoning_backfill_overhead``), so the budget covers that
    growth as well.  A text-only run has neither.
    """
    reserve = _runner_request_overhead(llm, model)
    if getattr(llm, "supports_functions", False):
        reserve += tool_conversion_overhead(messages, model, known_endpoint)
        reserve += _reasoning_backfill_overhead(messages, model, known_endpoint)
    return reserve


def _known_endpoint(llm):
    """Whether the model name vouches for the provider's image accounting.

    A custom endpoint — set on the instance, on LiteLLM, or in the standard
    environment variables LiteLLM honours — may route `openai/gpt-4o` to a
    server that bills images differently.  The model name alone then cannot
    vouch for the cheap low-detail floor, and the estimator must take its
    conservative bound.  The trimmer and the reserve share this flag so they
    cannot disagree about which estimate applies.
    """
    return not (
        getattr(llm, "api_base", None)
        or getattr(litellm, "api_base", None)
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
    )


def _trim_image_messages(llm, messages, system_message, token_limit, model):
    """Trim an image-bearing conversation, reserving room for the runner.

    The reserve depends on the messages that survive trimming: the
    tool-calling runner rewrites legacy `function_call` turns and backfills
    reasoning text, so a reserve measured on the whole history is inflated by
    content that is about to be dropped and over-trims the prompt.  Measure the
    reserve on the retained tail instead and iterate to a fixed point.

    Both reserves grow with the number of retained messages, so the second
    trim (with the smaller, tail-measured reserve) keeps a superset of the
    first pass's tail.  That larger tail can only need more reserve; if it
    does, the final trim reserves that amount and therefore keeps a suffix of
    the measured tail, which needs no more than it.  The result always fits.
    """
    known_endpoint = _known_endpoint(llm)

    def trim(reserve):
        return cache_aware_trim(
            messages,
            system_message=system_message,
            token_limit=token_limit,
            retention_ratio=1.0,
            model=model,
            known_endpoint=known_endpoint,
            reserve_tokens=reserve,
        )

    reserve = _image_trim_reserve(llm, messages, model, known_endpoint=known_endpoint)
    trimmed = trim(reserve)
    actual = _image_trim_reserve(
        llm, _retained_history(trimmed), model, known_endpoint=known_endpoint
    )
    if actual >= reserve:
        return trimmed
    trimmed = trim(actual)
    grown = _image_trim_reserve(
        llm, _retained_history(trimmed), model, known_endpoint=known_endpoint
    )
    if grown <= actual:
        return trimmed
    return trim(grown)


class Llm:
    """
    A stateless LMC-style LLM with some helpful properties.
    """

    def __init__(self, interpreter):
        # Add the filter to the logger
        logger.addFilter(SuppressDebugFilter())

        # Store a reference to parent interpreter
        self.interpreter = interpreter

        # OpenAI-compatible chat completions "endpoint"
        self.completions = fixed_litellm_completions

        # Settings
        self.model = "gpt-4o"
        self.temperature = 0.0

        self.supports_vision = None  # Will try to auto-detect
        self.vision_renderer = (
            self.interpreter.computer.vision.query
        )  # Will only use if supports_vision is False

        self.supports_functions = None  # Will try to auto-detect
        self.execution_instructions = "To execute code on the user's machine, write a markdown code block. Specify the language after the ```. You will receive the output. Use any programming language."  # If supports_functions is False, this will be added to the system message

        # Optional settings
        self.context_window = None
        self.max_tokens = None
        # Model-specific reasoning effort (e.g. DeepSeek V4 low/high/max).
        # Passed through as configured; the provider validates it.
        self.reasoning_effort = None
        self.api_base = None
        self.api_key = None
        self.api_version = None
        self._is_loaded = False

        # Budget manager powered by LiteLLM
        self.max_budget = None

    def run(self, messages):
        """
        We're responsible for formatting the call into the llm.completions object,
        starting with LMC messages in interpreter.messages, going to OpenAI compatible messages into the llm,
        respecting whether it's a vision or function model, respecting its context window and max tokens, etc.

        And then processing its output, whether it's a function or non function calling model, into LMC format.
        """

        if not self._is_loaded:
            self.load()

        if (
            self.max_tokens is not None
            and self.context_window is not None
            and self.max_tokens > self.context_window
        ):
            print(
                "Warning: max_tokens is larger than context_window. Setting max_tokens to be 0.2 times the context_window."
            )
            self.max_tokens = int(0.2 * self.context_window)

        # Assertions
        assert (
            messages[0]["role"] == "system"
        ), "First message must have the role 'system'"
        for msg in messages[1:]:
            assert (
                msg["role"] != "system"
            ), "No message after the first can have the role 'system'"

        model = self.model
        if model in [
            "claude-3.5",
            "claude-3-5",
            "claude-3.5-sonnet",
            "claude-3-5-sonnet",
        ]:
            model = "claude-sonnet-4-6"
            self.model = "claude-sonnet-4-6"
        # The free, hosted `i` model was shut down. Fail loudly instead of
        # silently pointing at a dead endpoint.
        if model == "i":
            raise ValueError(
                "The hosted `i` model has been removed. "
                "Please choose a different model, e.g. `interpreter --model gpt-4o` "
                "or `interpreter --local` for a local model."
            )

        # Detect function support
        if self.supports_functions == None:
            try:
                if litellm.supports_function_calling(model):
                    self.supports_functions = True
                else:
                    self.supports_functions = False
            except:
                self.supports_functions = False

        # Resolve before touching messages so an unresolved model fails before
        # the first model call, not only when an image arrives.
        if self.supports_vision is None:
            detected = _supports_vision(model)
            if detected is None:
                raise OpenRouterCatalogError(
                    f"Could not determine whether {model} accepts images: the "
                    "OpenRouter model catalog could not be fetched, or the model "
                    "is not listed in it. Retry, or set `supports_vision` "
                    "explicitly (e.g. `interpreter.llm.supports_vision = True`) "
                    "to proceed."
                )
            # Auto-detected values are dropped when the model changes; an
            # explicit assignment goes through the property setter instead.
            self._supports_vision = detected
            self._supports_vision_is_manual = False

        # Never hand None to conversion: it only treats False as "no images".
        vision_for_run = self.supports_vision is True
        image_messages = [msg for msg in messages if msg["type"] == "image"]

        # Trim image messages if they're there
        if vision_for_run:
            if self.interpreter.os:
                # Keep only the last two images if the interpreter is running in OS mode
                if len(image_messages) > 1:
                    for img_msg in image_messages[:-2]:
                        messages.remove(img_msg)
                        if self.interpreter.verbose:
                            print("Removing image message!")
            else:
                # Delete all the middle ones (leave only the first and last 2 images) from messages_for_llm
                if len(image_messages) > 3:
                    for img_msg in image_messages[1:-2]:
                        messages.remove(img_msg)
                        if self.interpreter.verbose:
                            print("Removing image message!")
                # Idea: we could set detail: low for the middle messages, instead of deleting them
        elif self.supports_vision is False and self.vision_renderer:
            for img_msg in image_messages:
                if img_msg["format"] != "description":
                    self.interpreter.display_message("\n  *Viewing image...*\n")

                    if img_msg["format"] == "path":
                        precursor = f"The image I'm referring to ({img_msg['content']}) contains the following: "
                        if self.interpreter.computer.import_computer_api:
                            postcursor = f"\nIf you want to ask questions about the image, run `computer.vision.query(path='{img_msg['content']}', query='(ask any question here)')` and a vision AI will answer it."
                        else:
                            postcursor = ""
                    else:
                        precursor = "Imagine I have just shown you an image with this description: "
                        postcursor = ""

                    try:
                        image_description = self.vision_renderer(lmc=img_msg)
                        ocr = self.interpreter.computer.vision.ocr(lmc=img_msg)

                        # It would be nice to format this as a message to the user and display it like: "I see: image_description"

                        img_msg["content"] = (
                            precursor
                            + image_description
                            + "\n---\nI've OCR'd the image, this is the result (this may or may not be relevant. If it's not relevant, ignore this): '''\n"
                            + ocr
                            + "\n'''"
                            + postcursor
                        )
                        img_msg["format"] = "description"

                    except ImportError:
                        print(
                            "\nTo use local vision, run `pip install 'open-interpreter[local]'`.\n"
                        )
                        img_msg["format"] = "description"
                        img_msg["content"] = ""

        # Convert to OpenAI messages format
        messages = convert_to_openai_messages(
            messages,
            function_calling=self.supports_functions,
            vision=vision_for_run,
            shrink_images=self.interpreter.shrink_images,
            interpreter=self.interpreter,
        )

        system_message = messages[0]["content"]
        messages = messages[1:]

        # Trim messages
        try:
            if _messages_contain_images(messages):
                # `tokentrim` tokenizes a base64 image as text, so one screenshot
                # can outweigh the whole window and either raise (a multipart
                # content list is not encodable as a string) or evict every
                # other turn. Count image parts at their fixed provider cost
                # instead. retention_ratio=1.0 keeps this a plain sliding
                # window, matching the text branches below.  `_known_endpoint`
                # decides whether the model name vouches for the provider's
                # image accounting, and the trimmer and reserve share it so
                # they cannot disagree about which estimate applies.
                token_limit = _image_trim_limit(self, model)
                if token_limit is None:
                    # Unknown window and unknown model: the same conservative
                    # 8000-token budget the text path warns about.  A known
                    # window that leaves no room (<= 0) is *not* replaced; the
                    # trimmer reports it as an overflow instead of silently
                    # sending a prompt the provider will reject.
                    token_limit = 8000
                messages = _trim_image_messages(
                    self, messages, system_message, token_limit, model
                )
            elif self.context_window and self.max_tokens:
                trim_to_be_this_many_tokens = (
                    self.context_window - self.max_tokens - 25
                )  # arbitrary buffer
                messages = tt.trim(
                    messages,
                    system_message=system_message,
                    max_tokens=trim_to_be_this_many_tokens,
                )
            elif self.context_window and not self.max_tokens:
                # Just trim to the context window if max_tokens not set
                messages = tt.trim(
                    messages,
                    system_message=system_message,
                    max_tokens=self.context_window,
                )
            else:
                try:
                    messages = tt.trim(
                        messages, system_message=system_message, model=model
                    )
                except Exception:
                    if len(messages) == 1:
                        if self.interpreter.in_terminal_interface:
                            self.interpreter.display_message(
                                """
**We were unable to determine the context window of this model.** Defaulting to 8000.

If your model can handle more, run `interpreter --context_window {token limit} --max_tokens {max tokens per response}`.

Continuing...
                            """
                            )
                        else:
                            self.interpreter.display_message(
                                """
**We were unable to determine the context window of this model.** Defaulting to 8000.

If your model can handle more, run `self.context_window = {token limit}`.

Also please set `self.max_tokens = {max tokens per response}`.

Continuing...
                            """
                            )
                    messages = tt.trim(
                        messages, system_message=system_message, max_tokens=8000
                    )
        except ContextOverflowError:
            # The current turn (or the reserved tool schema) cannot fit the
            # window. Sending it anyway would be rejected by the provider, and
            # silently dropping the prompt would lose what the user just
            # asked. Let the caller report it.
            raise
        except Exception as exc:
            # Trimming is best-effort: a model or provider whose limits we can't
            # determine shouldn't abort the turn. Report it rather than silently
            # sending the full, oversized history to the API.
            logger.warning("Could not trim messages: %s", exc)

            # Reunite system message with messages
            messages = [{"role": "system", "content": system_message}] + messages

        # If there should be a system message, there should be a system message!
        # Empty system messages appear to be deleted :(
        if system_message == "":
            if messages[0]["role"] != "system":
                messages = [{"role": "system", "content": system_message}] + messages

        ## Start forming the request

        params = {
            "model": model,
            "messages": messages,
            "stream": True,
        }

        # Optional inputs
        if self.api_key:
            params["api_key"] = self.api_key
        if self.api_base:
            params["api_base"] = self.api_base
        if self.api_version:
            params["api_version"] = self.api_version
        if self.max_tokens:
            params["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
            if model.startswith("openrouter/"):
                extra_body = params.setdefault("extra_body", {})
                extra_body.setdefault("reasoning", {})["effort"] = (
                    self.reasoning_effort
                )

        # Set some params directly on LiteLLM
        if self.max_budget:
            litellm.max_budget = self.max_budget
        if self.interpreter.verbose:
            litellm.set_verbose = True

        if self.supports_functions:
            yield from run_tool_calling_llm(self, params)
        else:
            yield from run_text_llm(self, params)

    # If you change model, set _is_loaded to false
    @property
    def supports_vision(self):
        return self._supports_vision

    @supports_vision.setter
    def supports_vision(self, value):
        self._supports_vision = value
        # None means "auto-detect"; a concrete value is an explicit override
        # that a model change must not clear.
        self._supports_vision_is_manual = value is not None

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, value):
        changed = value != getattr(self, "_model", None)
        self._model = value
        self._is_loaded = False
        # A cached auto-detection belongs to the old model; drop it so the next
        # run detects the new one. An explicit override is preserved.
        if changed and not getattr(self, "_supports_vision_is_manual", False):
            self._supports_vision = None

    def load(self):
        if self._is_loaded:
            return

        if self.model.startswith("ollama/") and not ":" in self.model:
            self.model = self.model + ":latest"

        self._is_loaded = True

        if self.model.startswith("ollama/"):
            model_name = self.model.replace("ollama/", "")
            api_base = getattr(self, "api_base", None) or os.getenv(
                "OLLAMA_HOST", "http://localhost:11434"
            )
            names = []
            try:
                # List out all downloaded ollama models. Will fail if ollama isn't installed
                response = requests.get(f"{api_base}/api/tags")
                if response.ok:
                    data = response.json()
                    names = [
                        model["name"]
                        for model in data["models"]
                        if "name" in model and model["name"]
                    ]

            except Exception as e:
                print(str(e))
                self.interpreter.display_message(
                    f"> Ollama not found\n\nPlease download Ollama from [ollama.com](https://ollama.com/) to use `{model_name}`.\n"
                )
                exit()

            # Download model if not already installed
            if model_name not in names:
                self.interpreter.display_message(f"\nDownloading {model_name}...\n")
                requests.post(f"{api_base}/api/pull", json={"name": model_name})

            # Get context window if not set
            if self.context_window == None:
                response = requests.post(
                    f"{api_base}/api/show", json={"name": model_name}
                )
                model_info = response.json().get("model_info", {})
                context_length = None
                for key in model_info:
                    if "context_length" in key:
                        context_length = model_info[key]
                        break
                if context_length is not None:
                    self.context_window = context_length
            if self.max_tokens == None:
                if self.context_window != None:
                    self.max_tokens = int(self.context_window * 0.2)

            # Send a ping, which will actually load the model
            model_name = model_name.replace(":latest", "")
            print(f"Loading {model_name}...\n")

            old_max_tokens = self.max_tokens
            self.max_tokens = 1
            self.interpreter.computer.ai.chat("ping")
            self.max_tokens = old_max_tokens

            self.interpreter.display_message("*Model loaded.*\n")

        # Validate LLM should be moved here!!

        if self.context_window == None:
            try:
                model_info = litellm.get_model_info(model=self.model)
                self.context_window = model_info["max_input_tokens"]
                if self.max_tokens == None:
                    self.max_tokens = min(
                        int(self.context_window * 0.2), model_info["max_output_tokens"]
                    )
            except:
                pass


def _fill_reasoning_content(params):
    """Fill reasoning_content for DeepSeek thinking-mode tool requests.

    DeepSeek/OpenRouter require the field on every prior assistant message when
    the request carries tools, including turns where the model did not think;
    a missing field or "" on a tool_calls message is a 400. The fill is gated
    on the request carrying tools (without them the field is ignored), on a
    DeepSeek model id or real thinking history, and off when reasoning is
    explicitly disabled.

    Adapted from develop commits 654c27d405 and d3c2245642.
    """
    model = params.get("model", "")
    extra_body = params.get("extra_body") or {}
    if not isinstance(extra_body, dict):
        extra_body = {}
    thinking = extra_body.get("thinking")
    thinking_disabled = (
        isinstance(thinking, dict) and thinking.get("type") == "disabled"
    )
    reasoning_disabled = (
        extra_body.get("include_reasoning") is False
        or params.get("include_reasoning") is False
        or thinking_disabled
    )
    uses_deepseek = "deepseek" in str(model).lower()
    placeholder = "."
    legacy_placeholder = "Executing the requested command."
    has_thinking_history = any(
        isinstance(m, dict)
        and m.get("role") == "assistant"
        and isinstance(m.get("reasoning_content"), str)
        and (m["reasoning_content"] or "").strip()
        not in (placeholder, legacy_placeholder)
        for m in params.get("messages", []) or []
    )
    carries_tools = bool(params.get("tools") or params.get("functions"))
    if not (
        (uses_deepseek or has_thinking_history)
        and carries_tools
        and not reasoning_disabled
    ):
        return

    last_reasoning = None
    for msg in params.get("messages", []) or []:
        if msg.get("role") == "assistant":
            if "reasoning_content" in msg:
                rc = msg.get("reasoning_content")
                if not isinstance(rc, str):
                    # A relay can send a list/dict here; normalize it rather
                    # than calling .strip() on a non-string.
                    rc = ""
                    msg["reasoning_content"] = ""
                if (rc or "").strip() in (placeholder, legacy_placeholder):
                    last_reasoning = None
                    if msg.get("tool_calls"):
                        msg["reasoning_content"] = placeholder
                    else:
                        msg["reasoning_content"] = ""
                else:
                    last_reasoning = rc
                    if not (rc or "").strip() and msg.get("tool_calls"):
                        msg["reasoning_content"] = placeholder
            elif msg.get("tool_calls"):
                msg["reasoning_content"] = (
                    last_reasoning if last_reasoning else placeholder
                )
            else:
                msg["reasoning_content"] = ""
        elif msg.get("role") == "user":
            last_reasoning = None


def _reasoning_backfill_overhead(messages, model, known_endpoint=True):
    """Tokens `_fill_reasoning_content` copies into a tool request after trimming.

    The trimmer counts the history as it exists: an assistant `tool_calls` turn
    without `reasoning_content` costs just its visible text.  Before the
    request is sent, `fixed_litellm_completions` copies the latest reasoning
    text onto every such turn, which can add a large block per call, and legacy
    `function_call` turns only become `tool_calls` inside `process_messages`,
    after the trim.  Measure that growth on a converted copy so the trim budget
    leaves room for it.  Only positive per-message additions are counted: a
    retained suffix can keep the copied text even when the placeholders it
    replaced were trimmed away, so the reservation must not subtract them.

    The fill is a no-op without tools or without a DeepSeek model id or real
    thinking history, in which case this returns 0.
    """
    converted = process_messages(copy.deepcopy(messages))
    backfilled = copy.deepcopy(converted)
    _fill_reasoning_content(
        {"model": model, "messages": backfilled, "tools": [tool_schema]}
    )
    encoding = _get_encoding(model)
    growth = 0
    for before, after in zip(converted, backfilled):
        previous = before.get("reasoning_content")
        previous = previous if isinstance(previous, str) else ""
        current = after.get("reasoning_content")
        current = current if isinstance(current, str) else ""
        growth += max(
            0,
            _count_text(current, encoding, model, known_endpoint)
            - _count_text(previous, encoding, model, known_endpoint),
        )
    return growth


def fixed_litellm_completions(**params):
    """
    Just uses a dummy API key, since we use litellm without an API key sometimes.
    Hopefully they will fix this!
    """

    if "local" in params.get("model"):
        # Kinda hacky, but this helps sometimes
        params["stop"] = ["<|assistant|>", "<|end|>", "<|eot_id|>"]

    litellm.drop_params = True

    params["model"] = params["model"].replace(":latest", "")

    _fill_reasoning_content(params)

    # Run completion
    attempts = 4
    first_error = None

    params["num_retries"] = 0

    for attempt in range(attempts):
        started = False
        try:
            for chunk in litellm.completion(**params):
                started = True
                yield chunk
            return  # If the completion is successful, exit the function
        except KeyboardInterrupt:
            print("Exiting...")
            sys.exit(0)
        except Exception as e:
            if started:
                # The stream already delivered chunks to the consumer before it
                # failed (a dropped connection, a mid-stream error event).
                # Retrying restarts litellm.completion from the beginning, so
                # those chunks are replayed: the consumer duplicates prose, or
                # concatenates the partial tool-call arguments with the restart
                # into a string that never parses and executes only the prefix.
                # A mid-stream failure cannot be retried safely, so surface it.
                raise
            if attempt == 0:
                # Store the first error
                first_error = e
            if (
                isinstance(e, litellm.exceptions.AuthenticationError)
                and "api_key" not in params
            ):
                print(
                    "LiteLLM requires an API key. Trying again with a dummy API key. In the future, if this fixes it, please set a dummy API key to prevent this message. (e.g `interpreter --api_key x` or `self.api_key = 'x'`)"
                )
                # So, let's try one more time with a dummy API key:
                params["api_key"] = "x"
            if attempt == 1:
                # Try turning up the temperature?
                params["temperature"] = params.get("temperature", 0.0) + 0.1

    if first_error is not None:
        raise first_error  # If all attempts fail, raise the first error
