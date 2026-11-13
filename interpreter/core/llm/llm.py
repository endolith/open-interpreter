import os

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import sys

from ..utils.lazy_import import lazy_import, lazy_import_deferred

# Note: litellm in DEV mode will load .env files from the current directory
# and all parent directories. This can lead to unexpected API keys being loaded
# if there are .env files in parent folders.
#
# Importing it lazily keeps litellm's ~4s import out of interpreter construction.
# A lazily imported module is safe to read attributes from: the first real use
# performs the import. The process-wide settings below cannot live at module
# scope, though, because assigning them is itself a use.
litellm = lazy_import("litellm", optional=False)

# requests is only used by the local-provider helpers (Ollama model listing and
# pulls). Keeping it deferred means a run that talks to a hosted provider never
# imports requests/urllib3.
requests = lazy_import_deferred("requests")


def _configure_litellm():
    """Apply OI's process-wide litellm settings before the module is used."""
    litellm.suppress_debug_info = True
    litellm.REPEATED_STREAMING_CHUNK_LIMIT = 99999999


import json
import logging
import re
import uuid

import tokentrim as tt
from rich import print as rich_print

from ...terminal_interface.utils.local_storage_path import get_storage_path
from .providers import OpenRouterCatalogError, openrouter_model_entry
from .run_text_llm import run_text_llm
from .utils.provider_quirks import resolve_quirks

def _supports_vision(model: str) -> bool | None:
    """Whether litellm (or OpenRouter's catalog) knows the model takes images.

    Returns None when the OpenRouter catalog cannot be fetched, so the caller can
    fail before sending rather than silently dropping images.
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


# Appended to the system message in tool-calling mode. Tool names, parameters, languages,
# and execution modes live only in request.tools JSON — not duplicated here.
_TOOL_CALLING_INSTRUCTIONS = (
    "Use only the tools in this request (`execute`, `edit`, and `view_image` when present). "
    "Read each tool's JSON schema for parameters and languages.\n\n"
    "OI's internal storage shows an `execute` call as a code message; emit the "
    "tool call itself, not that internal structure. "
    "If you want the user to read code, put it in your message: it is shown and "
    "never run. If you want it to run, call the `execute` tool with arguments "
    '{"code": "<the command or program>", "language": "<enum name>"} '
    '(for example `{"code": "print(1)", "language": "python"}`). '
    "A fenced code block in message content is never executed. "
    "Do not call a language name (`bash`, `python`, `javascript`, …) as a tool; "
    "the tool is `execute`, and the language goes in its `language` field. "
    "Do not call any other name as a tool (e.g. toolbox.web.answer). "
    "Those are Python APIs: call them from inside the `code` value. "
    "When the task provides image files, view them with `view_image` — your "
    "vision is better than OCR — before falling back to Tesseract or similar."
)

# from .run_function_calling_llm import run_function_calling_llm
from .run_tool_calling_llm import run_tool_calling_llm
from .utils.cache_aware_trim import cache_aware_trim
from .utils.conversion_cache import cached_convert_and_trim
from .utils.convert_to_openai_messages import convert_to_openai_messages
from .utils.sanitize_secrets import sanitize_messages, should_sanitize_for_model
from .utils.sanitize_surrogates import sanitize_surrogates_in_place


class FunctionCallingNotSupportedError(Exception):
    """Raised when a model doesn't support function calling"""
    pass


class ModelNotFoundError(Exception):
    """Raised when a model doesn't exist or isn't accessible"""
    pass


class AccessDeniedError(Exception):
    """Raised when access to a model is denied"""
    pass

# Cache of OpenRouter /api/v1/models entries keyed by model slug. Reasoning
# contract and modalities are fetched at most once per process; the list rarely
# changes within a session and a network round-trip per probe is wasteful.
_openrouter_model_entries = {}

# OpenCode Go serves its catalog over three different wire formats, and a model
# sent to the wrong one is not necessarily rejected -- the gateway can answer
# with a different model entirely. OI only speaks chat completions, so these are
# the Go models we must refuse rather than silently mis-route.
#   /v1/chat/completions  the rest (GLM, Kimi, DeepSeek, MiMo, Hy3, ...)
#   /v1/messages          Anthropic wire format
#   /v1/responses         OpenAI Responses wire format
# Source: https://opencode.ai/docs/go/ (endpoint table), which also serves the
# live list at https://opencode.ai/zen/go/v1/models.
_OPENCODE_GO_DEFAULT_BASE = "https://opencode.ai/zen/go/v1"
# Go models that are NOT served over /chat/completions, keyed by the wire format
# they do use. Taken from the endpoint table in opencode.ai/docs/go (retrieved
# 2026-09-29); the live catalog is also at GET https://opencode.ai/zen/go/v1/models.
# LiteLLM has no entry for these ids, so OI has to carry the fact itself.
#
# Everything else in the Go catalog -- glm-*, kimi-*, mimo-*, longcat-*, hy*,
# deepseek-v4*, space-bunny-free -- is chat/completions and works unmodified.
_OPENCODE_GO_MESSAGES_MODELS = frozenset(
    {
        "minimax-m2.5",
        "minimax-m2.7",
        "minimax-m3",
        "qwen3.6-plus",
        "qwen3.7-max",
        "qwen3.7-plus",
        "qwen3.8-flash",
        "qwen3.8-max",
    }
)
_OPENCODE_GO_RESPONSES_MODELS = frozenset(
    {
        "grok-4.6",
        "grok-4.7",
        "gpt-5.6-luna",
        "gpt-6-luna",
        "muse-spark-1.2-contributor",
        "muse-spark-1.3-contributor",
    }
)
# Go models that accept image input. LiteLLM's registry does not know the Go
# ids, so `litellm.supports_vision` returns False for all of them and OI would
# silently render images to text descriptions instead of sending them -- a
# capability loss with no error. Only "vision" in the published name marks a Go
# model as multimodal, so the list is deliberately small rather than guessed.
_OPENCODE_GO_VISION_MODELS = frozenset(
    {
        "deepseek-v4-flash-vision-exp",
    }
)

# Where the Go catalog's metadata comes from, and why not the gateway itself.
#
# The gateway does expose GET /zen/go/v1/models, but that response is an
# OpenAI-shaped list of ids only: no context window, no per-model endpoint. The
# upstream catalog that OpenCode itself renders /models from is models.dev, which
# does carry `limit.context` and `limit.output` for the opencode-go provider. The
# same conclusion is reached independently in other clients of this gateway,
# which keep a static context-window table *and* consult models.dev, precisely
# because the gateway omits the numbers.
#
# So: models.dev is the source of truth, fetched once per process and cached in
# memory, and the table below is the offline fallback. The fallback is not
# decoration -- this lookup runs during load(), so an unreachable or
# rate-limited catalog must not block a conversation, and a wrong context window
# is far less harmful than none.
_MODELS_DEV_URL = "https://models.dev/api.json"
_MODELS_DEV_PROVIDER = "opencode-go"
_MODELS_DEV_TIMEOUT = 5.0

# Context and output limits for the Go catalog, from models.dev (retrieved
# 2026-09-29). Only consulted when the live catalog cannot be reached, so a
# network failure costs accuracy rather than correctness.
_OPENCODE_GO_MODEL_LIMITS = {
    "deepseek-v4-flash": (1000000, 384000),
    "deepseek-v4-flash-vision-exp": (1000000, 384000),
    "deepseek-v4-pro": (1000000, 384000),
    "deepseek-v4.1-flash": (1000000, 384000),
    "glm-5.2": (1000000, 131072),
    "glm-5.3": (1000000, 131072),
    "glm-5.3-flash": (1000000, 131072),
    "gpt-5.6-luna": (1050000, 128000),
    "gpt-6-luna": (1050000, 128000),
    "grok-4.5": (500000, 500000),
    "grok-4.6": (500000, 500000),
    "grok-4.7": (500000, 500000),
    "hy3": (256000, 128000),
    "hy4-preview": (1024000, 64000),
    "kimi-k2.6": (262144, 65536),
    "kimi-k2.7-code": (262144, 262144),
    "kimi-k3": (1048576, 131072),
    "longcat-2.0": (1000000, 131072),
    "longcat-2.5-preview-free": (1000000, 131072),
    "mimo-v2.5": (1000000, 128000),
    "mimo-v2.5-pro": (1048576, 128000),
    "mimo-v2.6-flash": (1048576, 131072),
    "mimo-v2.6-pro": (1048576, 131072),
    "minimax-m2.7": (204800, 131072),
    "minimax-m3": (1000000, 131072),
    "muse-spark-1.2-contributor": (1048576, 131072),
    "muse-spark-1.3-contributor": (1048576, 131072),
    "qwen3.6-plus": (1000000, 65536),
    "qwen3.7-max": (1000000, 65536),
    "qwen3.7-plus": (1000000, 65536),
    "qwen3.8-flash": (1000000, 131072),
    "qwen3.8-max": (1000000, 131072),
    "space-bunny-free": (1048576, 524288),
    # Dropped from the live catalog as superseded by glm-5.2/5.3, but still
    # listed in the published endpoint table, so it keeps a real limit instead of
    # falling back to 8000 for a model that is plainly large.
    "glm-5.1": (1000000, 131072),
}

# Process-lifetime cache: model name -> (context_window, max_output). Fetching is
# deliberately not repeated per request; the catalog changes on the scale of
# weeks, not seconds. Underscore-prefixed because tests reset it to exercise the
# offline fallback.
_opencode_go_limits_cache = None


def _fetch_opencode_go_model_limits():
    """Read the Go catalog's context/output limits from models.dev.

    Returns a dict keyed by model id, or None if the catalog could not be read.
    Never raises: this runs during load() and a conversation must not fail
    because a third-party metadata site is down, rate-limiting, or unreachable
    from a restricted network.
    """
    try:
        import json
        import urllib.request

        # models.dev 403s a default urllib User-Agent, so identify the client.
        request = urllib.request.Request(
            _MODELS_DEV_URL, headers={"User-Agent": "open-interpreter"}
        )
        with urllib.request.urlopen(request, timeout=_MODELS_DEV_TIMEOUT) as response:
            catalog = json.load(response)
        provider = (catalog or {}).get(_MODELS_DEV_PROVIDER) or {}
        models = provider.get("models") or {}
        limits = {}
        for model_id, meta in models.items():
            limit = (meta or {}).get("limit") or {}
            context, output = limit.get("context"), limit.get("output")
            if isinstance(context, int) and context > 0:
                limits[model_id] = (context, output if isinstance(output, int) else None)
        return limits or None
    except Exception:
        return None


def _opencode_go_model_limits():
    """Every Go model's limits, from the live catalog, fetched at most once.

    Without this, load() falls through to litellm.get_model_info, which knows
    nothing about these ids under any spelling, and the conversation is silently
    trimmed to an 8000-token window. For space-bunny-free that is 8000 against
    a real 1,048,576 -- a hundredfold over-trim that discards history the model
    could have used. The user is never asked to know this number; the catalog
    carries it.
    """
    global _opencode_go_limits_cache
    if _opencode_go_limits_cache is None:
        _opencode_go_limits_cache = _fetch_opencode_go_model_limits() or {}
    return _opencode_go_limits_cache


def _opencode_go_limits_for(model_name):
    """(context_window, max_output) for a Go model id, or (None, None).

    An explicit context_window or max_tokens set by the user always wins; this
    only fills in what they left unset.
    """
    limits = _opencode_go_model_limits()
    found = limits.get(model_name) or _OPENCODE_GO_MODEL_LIMITS.get(model_name)
    if not found:
        return None, None
    context, output = found
    return context, output


def _is_opencode_go_base(api_base):
    """Whether an already-configured api_base is OpenCode Go's own.

    Used to tell "the user pointed this model at Go on purpose" (keep it) apart
    from "a base left over from another provider" (replace it), so that a stale
    api_base cannot send the Go key to a host that will reject it. Anything
    local, another vendor, or plain OpenAI is treated as not-Go; localhost is
    always allowed so a proxy in front of Go still works.
    """
    if not api_base:
        return False
    base = api_base.lower()
    if "opencode" in base or "zen/go" in base:
        return True
    host = base.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    return host in ("localhost", "127.0.0.1", "::1")


def _is_opencode_go_key(api_key):
    """Whether an already-configured api_key is shaped like an OpenCode Go credential.

    Go keys start with ``oc_`` (``oc_sk_...``). Anything else is assumed to belong
    to another provider, so that stale keys from the profile -- an OpenAI key left
    there by OI's onboarding, for example -- cannot be sent to the gateway instead
    of OPENCODE_GO_API_KEY. Sending a foreign key yields exactly ``Invalid API
    key.``, which blames the Go key that never arrived.

    The ``oc_`` prefix is what makes this test work at all: ``sk-`` is the format
    shared by OpenAI, Anthropic, DashScope and *Zen*, so an ``sk-`` key here is
    never assumed to be a Go key. Do not "fix" this to accept ``sk-`` on the
    strength of a source about Zen credentials -- that is a different product, and
    accepting ``sk-`` would hand every foreign key straight to the gateway.
    """
    return bool(api_key) and api_key.lower().startswith(("oc_",))

# Models already warned about during this process when both a reasoning_effort and
# include_reasoning: false are configured. That combination cannot take effect (a
# disabled model does not think), and providers ignore the effort rather than
# erroring, so the note is printed once instead of every turn.
_warned_effort_without_reasoning = set()

# Create or get the logger
logger = logging.getLogger("LiteLLM")


class SuppressDebugFilter(logging.Filter):
    def filter(self, record):
        # Suppress only the specific message containing the keywords
        if "cost map" in record.getMessage():
            return False  # Suppress this log message
        return True  # Allow all other messages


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
        self.model = "gpt-4o-mini"
        self.temperature = 0

        self.supports_vision = None  # Will try to auto-detect
        self.vision_renderer = (
            self.interpreter.toolbox.vision.query
        )  # Will only use if supports_vision is False

        self.supports_functions = None  # Will try to auto-detect
        self.execution_instructions = (
            "To execute code on the user's machine, write a fenced code block "
            "with the language after the opening fence. A fenced block always "
            "runs and you will receive its output. To show code without running "
            "it, use inline code (single backticks); do not put it in a fence."
        )  # If supports_functions is False, this will be added to the system message
        # Appended to the system message only when supports_functions is True (tool-calling mode).
        # Mirrors execution_instructions: profiles/local models can set this to False to suppress it.
        self.tool_calling_instructions = _TOOL_CALLING_INSTRUCTIONS

        # Optional settings
        self.context_window = None
        self.max_tokens = None
        self.api_base = None
        self.api_key = None
        self.api_version = None
        # Extra HTTP headers merged into every litellm request (e.g. a gateway's
        # session or tenant header). OI could not send custom headers at all before
        # this; a few providers reject requests that omit one.
        self.extra_headers = None
        # Set when the opencode_go/ prefix is in use; adds the gateway's required
        # x-opencode-session header per request.
        self._is_opencode_go = False
        # The bare model id DashScope expects on the wire, when a region alias is
        # in use (dashscope-intl/, dashscope-us/). None for every other route,
        # including plain dashscope/ where the prefix is the wire name.
        self._dashscope_wire_model = None
        self._is_loaded = False
        # What load() itself put in api_key/api_base for the current route.
        # The model setter compares against these so a credential resolved for
        # one provider is not carried into another, while a value the user
        # assigned is left untouched.
        self._route_api_key = None
        self._route_api_base = None

        # Sanitize secrets (API keys, passwords) from messages before sending to API LLMs.
        # "auto" = sanitize for remote models, skip for local (ollama/local/jan). "on"/"off" override.
        self.sanitize_secrets = "auto"

        # Debug: when True, append the outgoing request params and the streamed
        # response to JSONL files under the logs dir for inspection. Settable via
        # the profile (llm.log_litellm_requests: true) or OI_LOG_LITELLM_REQUESTS=1.
        self.log_litellm_requests = False

        # Budget manager powered by LiteLLM
        self.max_budget = None

        # Cache-aware truncation: when the prompt outgrows the context window,
        # drop a *variable* number of whole turns down to `retention_ratio` of
        # the budget (0.8 keeps 80% of the window, dropping the oldest 20%).
        # Because the cut overshoots the limit by the retention margin and lands
        # on a complete-turn boundary, the prefix stays stable for several
        # consecutive turns and the provider's KV prefix cache stays warm —
        # unlike a per-turn sliding window which busts the cache every call.
        # None (default) falls back to tokentrim's sliding-window behaviour.
        # See: https://github.com/character-ai/prompt-poet#cache-aware-truncation-explained
        self.retention_ratio = None

        # Reasoning settings: Use include_reasoning=True to request reasoning tokens
        # (delta.reasoning_content) from OpenRouter/LiteLLM. Use reasoning_effort
        # ("low", "medium", "high") to control the intensity of thinking for OpenAI o1/o3 models.
        self.include_reasoning = None  # None (auto), True, or False
        self.reasoning_effort = None   # "low", "medium", "high"

        # Filled from the final streaming chunk when the API sends usage (see stream_usage.record_stream_chunk_usage).
        self.last_completion_usage = None

        # Incremental conversion cache (see conversion_cache.py): stashes the
        # full converted history + token costs between calls so unchanged
        # prefixes are not reconverted or recounted. In-memory only.
        self._conversion_cache = None

    def run(self, messages, *, auxiliary_title_request=False):
        """
        We're responsible for formatting the call into the llm.completions object,
        starting with LMC messages in interpreter.messages, going to OpenAI compatible messages into the llm,
        respecting whether it's a vision or function model, respecting its context window and max tokens, etc.

        And then processing its output, whether it's a function or non function calling model, into LMC format.

        auxiliary_title_request: one-off naming completion — text path only, tight max_tokens,
        no reasoning request, LiteLLM timeout, and no code-execution system suffix on the prompt.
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

        # LiteLLM's registry keys DashScope models as dashscope/<model>; the
        # region prefixes are ours, not its. Query the spelling it knows so tool
        # and vision support are not silently missed (the old openai/<model>
        # rewrite was a miss on both).
        _metadata_model = (
            f"dashscope/{self._dashscope_wire_model}"
            if self._dashscope_wire_model
            else model
        )

        # Detect function support
        if self.supports_functions == None:
            # Every Go model is a coding model served over /chat/completions, and
            # the gateway's whole purpose is agent traffic, so all of them take
            # tools. Asking litellm.supports_function_calling instead returns
            # False for all of them -- it has no entry for these ids under any
            # spelling -- and that is not a harmless miss: a False here does not
            # merely disable a feature, it selects run_text_llm() instead of the
            # tool-calling runner, so no tool schema is ever sent and the model
            # has to hand back fenced code blocks instead of tool calls. That is
            # the worst version of this bug class, because it looks like the
            # model is just being awkward with tools rather than like a
            # misconfiguration.
            if self._is_opencode_go:
                self.supports_functions = True
            else:
                try:
                    if litellm.supports_function_calling(_metadata_model):
                        self.supports_functions = True
                    else:
                        self.supports_functions = False
                except:
                    self.supports_functions = False

        # Detect vision support
        if self.supports_vision is None:
            detected = _supports_vision(_metadata_model)
            if detected is None:
                raise OpenRouterCatalogError(
                    f"Could not determine whether {_metadata_model} accepts images: "
                    "the OpenRouter model catalog could not be fetched, or the model "
                    "is not listed in it. Retry, or set `supports_vision` "
                    "explicitly (e.g. `interpreter.llm.supports_vision = True`) "
                    "to proceed."
                )
            self._supports_vision = detected
            self._supports_vision_is_manual = False

        # Render images to descriptions for non-vision models up front. This
        # mutates stored image dicts in place, but idempotently: already
        # rendered images are skipped, so later calls are a no-op scan. It
        # runs on every call (including cache-aware fast paths) so the
        # incremental conversion cache always sees settled content.
        # (Middle-image culling lives in conversion_cache's full path and is
        # skipped on fast paths, where the culled set provably cannot change.)
        image_messages = [msg for msg in messages if msg["type"] == "image"]
        if self.supports_vision:
            if self.interpreter.os:
                # Keep only the last two images when running in OS mode.
                if len(image_messages) > 1:
                    for img_msg in image_messages[:-2]:
                        messages.remove(img_msg)
                        if self.interpreter.verbose:
                            print("Removing image message!")
            else:
                # Keep the first and last two images; drop the middle ones.
                if len(image_messages) > 3:
                    for img_msg in image_messages[1:-2]:
                        messages.remove(img_msg)
                        if self.interpreter.verbose:
                            print("Removing image message!")
        elif self.supports_vision is False and self.vision_renderer:
            for img_msg in image_messages:
                if img_msg["format"] != "description":
                    self.interpreter.display_message("\n  *Viewing image...*\n")

                    if img_msg["format"] == "path":
                        precursor = f"The image I'm referring to ({img_msg['content']}) contains the following: "
                        if self.interpreter.toolbox.import_toolbox_api:
                            postcursor = f"\nIf you want to ask questions about the image, run `toolbox.vision.query(path='{img_msg['content']}', query='(ask any question here)')` and a vision AI will answer it."
                        else:
                            postcursor = ""
                    else:
                        precursor = "Imagine I have just shown you an image with this description: "
                        postcursor = ""

                    try:
                        image_description = self.vision_renderer(lmc=img_msg)
                        ocr = self.interpreter.toolbox.vision.ocr(lmc=img_msg)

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
                        if img_msg.get("role") == "computer":
                            img_msg["role"] = "user"

                    except ImportError:
                        # For toolbox-generated images, use a simple message instead of showing installation prompt
                        if img_msg.get("role") == "computer":
                            img_msg["format"] = "description"
                            img_msg["content"] = "An image was generated by the code execution."
                            img_msg["role"] = "user"
                        else:
                            print(
                                "\nTo use local vision, run `pip install 'open-interpreter[local]'`.\n"
                            )
                            img_msg["format"] = "description"
                            img_msg["content"] = ""

        # Cache-aware branch converts (incrementally) inside the trim step
        # below; every other branch converts here exactly as before.
        cache_aware = (
            bool(self.retention_ratio and self.context_window)
            and not auxiliary_title_request
        )
        if not cache_aware:
            # Convert to OpenAI messages format
            messages = convert_to_openai_messages(
                messages,
                function_calling=self.supports_functions,
                vision=self.supports_vision,
                shrink_images=self.interpreter.shrink_images,
                interpreter=self.interpreter,
            )

            system_message = messages[0]["content"]
            messages = messages[1:]
        else:
            # The helper below converts (incrementally) and trims. Seed
            # system_message from the derived head; the except fallback below
            # replaces it from converted output (or raises the real conversion
            # error), so this seed only matters if messages is empty.
            raw_head = messages[0]["content"]
            system_message = (
                raw_head.strip() if isinstance(raw_head, str) else raw_head
            )

        # Trim messages
        pre_trim_messages = messages
        try:
            if cache_aware:
                # Cache-aware truncation: when the prompt outgrows the window,
                # drop a variable number of whole turns down to `retention_ratio`
                # of the budget so the prefix stays stable for the next several
                # turns and the provider's KV prefix cache stays warm — unlike a
                # per-turn sliding window which invalidates the cache on every
                # call once the context fills up. cached_convert_and_trim also
                # performs the conversion, reusing the stashed conversion and
                # token costs for the unchanged history prefix.
                token_limit = self.context_window - (self.max_tokens or 0) - 25
                # Like every other trim branch, this returns the trimmed list
                # WITH the system message re-prepended (cache_aware_trim's
                # contract); do not strip it again or the request goes out
                # without a system prompt.
                messages = cached_convert_and_trim(
                    self, messages, token_limit, model
                )
                system_message = messages[0]["content"]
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
                except:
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
        except:
            # If we're trimming messages, this won't work.
            # If we're trimming from a model we don't know, this won't work.
            # Better not to fail until `messages` is too big, just for frustrations sake, I suppose.

            if cache_aware:
                # Conversion runs inside cached_convert_and_trim, so on failure
                # `messages` is still the raw derived list -- reuniting it with
                # a system message below would send unconverted roles to the
                # provider (a misleading 400 that hides the real error). Run
                # the legacy full conversion instead: a genuinely
                # unconvertible chunk raises its real error here, and anything
                # else proceeds converted but untrimmed, like this fallback
                # does for trim failures on the other branches.
                converted = convert_to_openai_messages(
                    pre_trim_messages,
                    function_calling=self.supports_functions,
                    vision=self.supports_vision,
                    shrink_images=self.interpreter.shrink_images,
                    interpreter=self.interpreter,
                )
                system_message = converted[0]["content"]
                messages = converted[1:]

            # Reunite system message with messages
            messages = [{"role": "system", "content": system_message}] + messages

            pass

        # If there should be a system message, there should be a system message!
        # Empty system messages appear to be deleted :(
        if system_message == "":
            if messages[0]["role"] != "system":
                messages = [{"role": "system", "content": system_message}] + messages

        if should_sanitize_for_model(model, self.sanitize_secrets):
            sanitize_messages(messages)

        ## Start forming the request

        params = {
            "model": model,
            "messages": messages,
            "stream": True,
        }

        # Routes that speak the OpenAI protocol could not hand LiteLLM their
        # truthful self.model: it has no provider for an opencode_go/ prefix, and
        # for a DashScope region alias it only knows the dashscope/ spelling.
        # Hand it the two facts separately instead -- the bare wire name and an
        # explicit provider -- and keep the route name intact for the gates.
        #
        # The wire name is parked under a private key and applied only at the end
        # of fixed_litellm_completions, after every policy decision has been made
        # from the truthful model string. Writing it into params["model"] here
        # instead made that dict carry a name no longer derived from self.model,
        # so each gate downstream silently read a different model than the one the
        # route was chosen for: the bare "deepseek-v4.1-flash" matched no prefix
        # and lost its reasoning_content fill, producing the thinking-mode 400.
        # Wire-format rules belong to transport, not routing.
        if self.wire_model_name() != self.model:
            params["_oi_wire_model"] = self.wire_model_name()
            params["custom_llm_provider"] = self.wire_provider()

        # Resolve the route's wire quirks once, from the truthful route name (and
        # the wire id for gateways that hide the upstream in it). Everything below
        # reads this table instead of re-deriving provider behavior from whichever
        # model string happens to be in params.
        quirks = resolve_quirks(self.model, self.wire_model_name())

        if self._is_opencode_go:
            # The Go gateway may answer a misrouted request with a fallback model
            # instead of an error. Remember what the user actually chose so the
            # transport can reject the substitution.
            params["_oi_expected_model"] = self.wire_model_name()

        # Forward the debug-logging preference to fixed_litellm_completions, which
        # is a module-level function without access to this Llm instance. It pops
        # this key before handing params to litellm, so it never reaches the wire.
        params["_oi_log_requests"] = bool(self.log_litellm_requests)

        # OpenAI-compatible: final stream chunk may include usage (prompt/completion/cached breakdown).
        stream_options = {"include_usage": True}

        # Reasoning tokens: Some models support separate reasoning content
        # Set to {"exclude": True} to disable, or remove this line to allow reasoning tokens
        # params["reasoning"] = {"exclude": True}

        # OpenRouter provider preferences: Ensure consistent behavior across providers
        # For OpenRouter models, require providers to support all parameters to avoid inconsistency
        if model.startswith("deepseek/"):
            # LiteLLM maps include_reasoning / reasoning_effort to DeepSeek's thinking API.
            if getattr(litellm, "supports_reasoning", None) and litellm.supports_reasoning(
                model=model or self.model
            ):
                if self.include_reasoning is not False:
                    params["include_reasoning"] = (
                        True if self.include_reasoning is None else self.include_reasoning
                    )
                    stream_options["include_reasoning"] = params["include_reasoning"]

        if model.startswith("openrouter/"):
            params["provider"] = {
                "require_parameters": True,  # Only use providers that support all request parameters
                "allow_fallbacks": False,     # Disable fallbacks to maintain consistency
            }
            # Request streaming reasoning when the model supports it, so LiteLLM forwards
            # delta.reasoning_content from OpenRouter. Requires LiteLLM v1.63.5+ (BerriAI/litellm#8631).
            # Only set for models that support reasoning to avoid 400 on non-reasoning OpenRouter models.
            if getattr(litellm, "supports_reasoning", None) and litellm.supports_reasoning(model=model or self.model):
                # We use extra_body to pass reasoning parameters for OpenRouter models.
                # This ensures the tokens are requested via both legacy and modern API formats.
                params["extra_body"] = params.get("extra_body", {})
                params["extra_body"]["include_reasoning"] = True
                params["extra_body"]["reasoning"] = {"enabled": True}

                # Also set standard params for LiteLLM to handle unified mapping
                params["include_reasoning"] = True
                stream_options["include_reasoning"] = True

        # Override reasoning settings if explicitly set on interpreter.llm. The
        # value is passed through as-is: whether an endpoint permits disabling
        # reasoning is the API's decision, and its error (e.g. "Reasoning is
        # mandatory for this endpoint and cannot be disabled") is surfaced to the
        # user like any other provider error rather than being silently swallowed.
        if self.include_reasoning is not None:
            params["include_reasoning"] = self.include_reasoning
            stream_options["include_reasoning"] = self.include_reasoning
            if model.startswith("openrouter/"):
                params["extra_body"] = params.get("extra_body", {})
                params["extra_body"]["include_reasoning"] = self.include_reasoning
                params["extra_body"]["reasoning"] = {"enabled": self.include_reasoning}

        if self.reasoning_effort:
            # Pass the requested level through as-is. OpenRouter advertises a
            # restricted set of effort levels per model (e.g. GLM-5.3 and DeepSeek
            # V4 list low/high/max), but we deliberately do not pre-filter against
            # it: the advertised set changes over time, and the server remaps or
            # rejects on its own. If it rejects the value, that error is surfaced
            # to the user like any other provider error instead of the setting
            # being silently dropped.
            #
            # include_reasoning: false is a genuine contradiction: a model told not
            # to think cannot honor an effort level, and providers silently ignore
            # the effort rather than erroring (verified against OpenRouter/DeepSeek:
            # reasoning {enabled: false, effort: "low"} returns 200 with no
            # reasoning). We still send what was configured, but warn once so the
            # user is not surprised the effort did nothing.
            if (
                self.include_reasoning is False
                and model not in _warned_effort_without_reasoning
            ):
                self.interpreter.display_message(
                    f"> **Note:** `reasoning_effort: {self.reasoning_effort}` has no "
                    "effect while `include_reasoning` is false, so the model will not think."
                )
                _warned_effort_without_reasoning.add(model)
            params["reasoning_effort"] = self.reasoning_effort
            if model.startswith("openrouter/"):
                params["extra_body"] = params.get("extra_body", {})
                if "reasoning" not in params["extra_body"]:
                    params["extra_body"]["reasoning"] = {}
                params["extra_body"]["reasoning"]["effort"] = self.reasoning_effort

        # DashScope spells the same concepts differently: `enable_thinking` and
        # `thinking_budget` in `extra_body`. Sending OpenAI's `reasoning_effort`
        # alongside them would be a second, unsupported parameter for the same
        # knob, so the route that has a native spelling owns it.
        if quirks.thinking_param is not None:
            params.pop("reasoning_effort", None)

        # DashScope's OpenAI-compatible endpoint takes thinking controls in
        # `extra_body`: `enable_thinking` (bool) and `thinking_budget` (tokens).
        # They are not OpenAI parameters, so LiteLLM will not add them, and
        # because thinking is on by default for the Qwen 3.5+ families the user
        # has no other way to turn it off or cap it. `preserve_thinking` is only
        # meaningful when there is prior reasoning to preserve; sending it on a
        # cold history would ask the model to preserve nothing.
        if quirks.thinking_param is not None:
            extra_body = params.get("extra_body") or {}
            if self.include_reasoning is not None:
                extra_body[quirks.thinking_param] = bool(self.include_reasoning)
            elif self.reasoning_effort is not None:
                extra_body[quirks.thinking_param] = True
            if quirks.thinking_budget_param and isinstance(
                self.reasoning_effort, int
            ):
                extra_body[quirks.thinking_budget_param] = self.reasoning_effort
            if quirks.preserve_thinking_param and any(
                isinstance(m, dict)
                and m.get("role") == "assistant"
                and isinstance(m.get("reasoning_content"), str)
                and m["reasoning_content"].strip()
                for m in messages
            ):
                extra_body[quirks.preserve_thinking_param] = True
            if extra_body:
                params["extra_body"] = extra_body

        # Usage accounting is a convenience, not part of the answer, so a route
        # that rejects `stream_options` simply does without it.
        if quirks.stream_options:
            params["stream_options"] = stream_options

        # Optional inputs
        if self.api_key:
            params["api_key"] = self.api_key
        if self.api_base:
            params["api_base"] = self.api_base
        if self.api_version:
            params["api_version"] = self.api_version
        if self.extra_headers or self._is_opencode_go:
            # Copied per request so the session header tracks conversation_id
            # across a %reset, and so the caller's own dict is never mutated.
            headers = dict(self.extra_headers or {})
            if self._is_opencode_go:
                headers.setdefault(
                    "x-opencode-session", self.interpreter.conversation_id
                )
            params["extra_headers"] = headers
        if self.max_tokens:
            params["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            params["temperature"] = self.temperature

        if auxiliary_title_request:
            # Avoid huge reasoning streams and hung streams with no wall clock (OpenRouter etc.).
            # Not a litellm re-import — this path still uses the same completions() generator.
            params["timeout"] = 120
            # OpenRouter (and other providers) thinking/reasoning models consume max_tokens
            # with internal reasoning tokens even when reasoning streaming is disabled.
            # With max_tokens=128, finish_reason='length' was observed with zero visible output
            # (all tokens consumed by internal thinking) for deepseek/deepseek-v4-flash.
            # litellm.supports_reasoning() does not detect all reasoning models reliably, so
            # we can't use it to branch here. A large cap is safe for all models: non-reasoning
            # models stop at "stop" well within this budget; reasoning models need the headroom
            # for thinking tokens before the title is produced.
            params["max_tokens"] = min(int(params.get("max_tokens") or 2048), 2048)
            params["include_reasoning"] = False
            params.pop("reasoning_effort", None)
            if "stream_options" in params:
                params["stream_options"].pop("include_reasoning", None)
            if model.startswith("openrouter/") and params.get("extra_body"):
                eb = params["extra_body"]
                eb.pop("include_reasoning", None)
                eb.pop("reasoning", None)
            params["skip_execution_instructions"] = True
            # ``run_text_llm`` treats ```...``` as executable code blocks and can yield zero
            # chunks when the model returns a one-line fenced title (no newline after the
            # fence). Plain streaming maps ``delta.content`` directly to messages for
            # ``%rename`` / auto-title only.
            params["conversation_title_plain_stream"] = True

        # Set some params directly on LiteLLM
        if self.max_budget:
            litellm.max_budget = self.max_budget
        # NOTE: We don't enable litellm.set_verbose here because it causes massive output
        # showing every single streaming chunk. Open Interpreter's verbose mode should
        # only show our own debug messages, not LiteLLM's internal logging.
        # if self.interpreter.verbose:
        #     litellm.set_verbose = True

        if self.supports_functions and not auxiliary_title_request:
            # yield from run_function_calling_llm(self, params)
            try:
                yield from run_tool_calling_llm(self, params)
            except FunctionCallingNotSupportedError as e:
                # Model doesn't support function calling, fall back to text mode
                # Imported here so rich.panel (and with it rich.text/rich.box) stays
                # off startup; this warning is only reachable inside a run.
                from rich.panel import Panel

                message = (
                    "Model doesn't support function calling, falling back to text mode.\n\n"
                    "Tip: Use `--no-llm_supports_functions` to skip function calling and avoid this message."
                )
                panel = Panel(
                    message,
                    border_style="yellow",
                    title="Warning",
                    title_align="left"
                )
                rich_print(panel)
                print("")  # Add space after message
                self.supports_functions = False
                # Re-convert messages for text mode
                messages = convert_to_openai_messages(
                    self.interpreter.messages,
                    function_calling=False,
                    vision=self.supports_vision,
                    shrink_images=self.interpreter.shrink_images,
                    interpreter=self.interpreter,
                )
                params["messages"] = messages
                # Remove tools parameter if present (it was added by run_tool_calling_llm)
                params.pop("tools", None)
                yield from run_text_llm(self, params)
        else:
            yield from run_text_llm(self, params)
        # Let ModelNotFoundError and AccessDeniedError bubble up to respond.py for proper handling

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
        # Credentials load() resolved for the previous route must not follow the
        # switch: a DASHSCOPE key or aliyuncs.com base sent to DeepSeek (or an
        # OpenAI key sent to Alibaba) is a cross-vendor disclosure. Only values
        # that load() itself supplied are dropped; a key or base the user
        # assigned is theirs to keep.
        #
        # Ownership decides, not load state. `_is_loaded` is false after any
        # assignment -- including a no-op `llm.model = llm.model` -- and after a
        # load() that fails once it has captured a base, so gating the cleanup
        # on it skipped the very cases the cleanup exists for. Comparing the
        # value with what load() recorded keeps explicit overrides intact.
        if changed:
            route_api_key = getattr(self, "_route_api_key", None)
            route_api_base = getattr(self, "_route_api_base", None)
            if route_api_key is not None and self.api_key == route_api_key:
                self.api_key = None
            if route_api_base is not None and self.api_base == route_api_base:
                self.api_base = None
            self._route_api_key = None
            self._route_api_base = None

    def _assign_internal_model(self, value):
        """Record load()'s own rewrite of the model id without a route switch.

        load() normalizes some ids (opencode_go/GLM-5.2 -> its lowercase
        spelling, ollama/<model> -> <model>:latest). That is not a user
        changing models, so it must not clear the credentials or the vision
        detection load() just resolved for that route. Going through the
        property cleared both whenever the normalized spelling differed,
        which is every id that was written with uppercase letters.
        """
        self._model = value
        self._is_loaded = False

    def wire_model_name(self):
        """The model id to put on the wire when it differs from self.model.

        Some routes keep self.model truthful (the route identity every gate
        reads) but cannot hand LiteLLM that string: it has no provider for the
        prefix, or only knows the model under a different spelling. Those send a
        bare id plus an explicit provider instead. Anything that bypasses run()
        -- the Jupyter stdin side-channel, for one -- must ask here rather than
        reuse self.model.
        """
        if self._dashscope_wire_model:
            return self._dashscope_wire_model
        if self._is_opencode_go:
            return self.model.split("/", 1)[1]
        return self.model

    def wire_provider(self):
        """LiteLLM's custom_llm_provider for this route, or None to infer it.

        None means "the model string already routes correctly on its own".
        """
        if self._dashscope_wire_model or self._is_opencode_go:
            return "openai"
        return None

    def _openrouter_model_entry(self, model):
        """
        Fetch the OpenRouter /api/v1/models entry for an openrouter model.

        OpenRouter proxies any provider's models, so LiteLLM's registry often
        doesn't list new ones (e.g. openrouter/qwen/qwen3.7-plus). OpenRouter's
        model list is authoritative for input modalities, so this cached fetch
        backs the vision probe. Returns the entry dict, or None if the model is
        not openrouter/ or the list can't be fetched.
        """
        if not model.lower().startswith("openrouter/"):
            return None
        slug = model.split("openrouter/", 1)[-1]
        if slug in _openrouter_model_entries:
            return _openrouter_model_entries[slug]
        try:
            response = requests.get(
                "https://openrouter.ai/api/v1/models",
                headers={
                    "HTTP-Referer": os.environ.get("OR_SITE_URL", ""),
                    "X-Title": os.environ.get("OR_APP_NAME", "Open Interpreter"),
                },
                timeout=10,
            )
            response.raise_for_status()
            for entry in response.json().get("data", []):
                if entry.get("id") == slug:
                    _openrouter_model_entries[slug] = entry
                    return entry
        except Exception as e:
            if self.interpreter.verbose:
                print(f"Could not fetch OpenRouter model entry: {e}")
        _openrouter_model_entries[slug] = None
        return None

    def _openrouter_supports_vision(self, model):
        """
        Returns True if an openrouter model accepts image input.

        Consulted when LiteLLM's registry can't confirm vision support, since the
        registry often lags provider releases. Falls back to False if the model
        list can't be fetched.
        """
        entry = self._openrouter_model_entry(model)
        if entry is None:
            return False
        modalities = (entry.get("architecture") or {}).get("input_modalities") or []
        return "image" in modalities

    def load(self):
        if self._is_loaded:
            return

        _configure_litellm()

        # Route explicit DashScope models to DashScope defaults (OpenAI-compatible).
        # Prefixes avoid ambiguous auto-routing vs other providers (e.g. deepseek/*).
        # Slugs:
        # - dashscope-intl/<model> (Singapore ap-southeast-1)
        # - dashscope-us/<model> (Virginia, US us-east-1)
        model_lower = self.model.lower()
        dashscope_route = None
        # Clear before detection so switching away from a region alias cannot
        # leave a stale wire name behind (load() may run more than once).
        self._dashscope_wire_model = None
        if model_lower.startswith("dashscope-intl/"):
            dashscope_route = (
                self.model.split("/", 1)[1].lower(),
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            )
        elif model_lower.startswith("dashscope-us/"):
            dashscope_route = (
                self.model.split("/", 1)[1].lower(),
                "https://dashscope-us.aliyuncs.com/compatible-mode/v1",
            )
        if dashscope_route is not None:
            model_name, _dashscope_default_base = dashscope_route
            if self.api_base is None:
                self.api_base = _dashscope_default_base
                self._route_api_base = _dashscope_default_base
            # The route's own credential wins over a key carried in from another
            # model/profile (often an OpenAI key from OI onboarding), so that
            # key cannot shadow the real DashScope key.
            env_key = os.environ.get("DASHSCOPE_API_KEY")
            if env_key:
                self.api_key = env_key
                self._route_api_key = env_key
            # Qwen3.5 is a unified vision-language architecture — there are no separate
            # VL variants because every model in the family natively supports image input.
            # Keep this explicit: it also covers variants the registry has not listed.
            if model_name.startswith("qwen3.5") and self.supports_vision is None:
                self.supports_vision = True
            # Keep self.model truthful. Rewriting it to openai/<model> destroyed
            # the route identity every gate reads, and it did not even buy
            # metadata: LiteLLM's registry knows the model as dashscope/<model>
            # (tools and context window), while openai/<model> is a total miss --
            # so the rewrite silently disabled tool calling for these routes.
            # The compatible endpoint is still reached over the OpenAI protocol;
            # that fact is carried by the wire name plus wire_provider() at send
            # time, not by lying about which model the user asked for.
            self._dashscope_wire_model = model_name

        # OpenCode Go (OpenAI-compatible chat completions). Like DashScope, the
        # gateway speaks the OpenAI protocol under a prefix LiteLLM cannot infer,
        # so the bare id and provider travel separately (see wire_model_name).
        # Unlike DashScope the key is NOT optional: without one the request would
        # otherwise fall back to an ambient OPENAI_API_KEY and send that
        # credential to opencode.ai. Fail loudly instead of leaking it.
        if model_lower.startswith("opencode_go/"):
            model_name = self.model.split("/", 1)[1].lower()
            if (
                model_name in _OPENCODE_GO_MESSAGES_MODELS
                or model_name in _OPENCODE_GO_RESPONSES_MODELS
            ):
                wire_format = (
                    "Anthropic messages"
                    if model_name in _OPENCODE_GO_MESSAGES_MODELS
                    else "OpenAI responses"
                )
                raise ValueError(
                    f"The OpenCode Go model '{model_name}' is only served over the "
                    f"{wire_format} API, which Open Interpreter does not speak. "
                    "Sending it to /chat/completions does not fail cleanly -- the "
                    "gateway may answer with a different model. Pick a Go model "
                    "served over chat completions (deepseek-*, glm-*, kimi-*, "
                    "mimo-*), or use a client with full OpenCode Go support."
                )
            # The prefix names the provider, so a base URL left over from another
            # provider (a local model in default.yaml, a previous --api_base, an
            # OPENAI_API_BASE) must not silently take over: the Go key would be
            # sent to that host and OpenAI would reject it with a confusing
            # "Invalid API key" instead of a request ever reaching opencode.ai.
            # An explicit Go override still wins, and so does an api_base the
            # user set for this model on purpose -- only a base that is
            # demonstrably a *different* provider is replaced.
            go_base = os.environ.get("OPENCODE_GO_API_BASE", _OPENCODE_GO_DEFAULT_BASE)
            if self.api_base is None or not _is_opencode_go_base(self.api_base):
                self.api_base = go_base
                self._route_api_base = go_base
            # Same reasoning as api_base: the profile may still hold an api_key
            # saved for a different provider (often an OpenAI key from OI's
            # onboarding). Sending that to the Go gateway produces exactly
            # "Invalid API key." at 401, which blames the Go key the user set
            # via the environment but never reaches the gateway. An explicit
            # OPENCODE_GO_API_KEY therefore wins over a non-Go-shaped profile
            # key; a Go-shaped key the user put in the profile is kept.
            if self.api_key is None or not _is_opencode_go_key(self.api_key):
                env_key = os.environ.get("OPENCODE_GO_API_KEY")
                if env_key:
                    self.api_key = env_key
                    self._route_api_key = env_key
                # Without an override, a non-Go-shaped profile key cannot be
                # sent to the gateway; leaving it in place would repeat the
                # "Invalid API key." failure the check above exists to prevent.
                elif self.api_key is not None and not _is_opencode_go_key(self.api_key):
                    self.api_key = None
            if not self.api_key:
                raise ValueError(
                    "The opencode_go/ model prefix requires an OpenCode Go API key. "
                    "Set OPENCODE_GO_API_KEY, or set llm.api_key in your profile. "
                    "(Reusing OPENAI_API_KEY is not supported -- it is a different "
                    "credential and would be rejected by the gateway.)"
                )
            # Go rejects requests with no x-opencode-session. A stable per-
            # conversation id keeps its provider routing and prompt cache warm
            # across turns; an unset value would be replaced per request, which
            # passes the check but earns no caching. The value is filled in per
            # request (see run()) rather than stored here, so that it tracks
            # conversation_id when %reset mints a new one.
            # LiteLLM does not know the openai/<go-model> spelling, so its vision
            # probe reports False for every Go model; without this a Go model
            # that does take images would have them replaced by text
            # descriptions, silently and without an error.
            if model_name in _OPENCODE_GO_VISION_MODELS and self.supports_vision is None:
                self.supports_vision = True
            self._is_opencode_go = True
            # self.model deliberately keeps the opencode_go/ prefix.
            #
            # It used to be rewritten to openai/<model> here, because that is how
            # OI told LiteLLM to use an OpenAI-compatible endpoint. The problem is
            # that self.model then served two purposes at once: the LiteLLM
            # routing key *and* OI's record of which model the user asked for.
            # Everything downstream that branches on provider read the routing
            # key and was told a lie, so opencode_go/space-bunny-free looked
            # exactly like openai/gpt-4o. That single overloading caused a
            # series of silent misroutings -- a wrong tool-call format, a missing
            # reasoning field, vision being turned off -- each of which looked
            # like an unrelated bug.
            #
            # The two roles are now separate. self.model stays truthful, and the
            # wire name plus provider are passed to LiteLLM explicitly in run()
            # via custom_llm_provider. Verified against the gateway: the outgoing
            # request is identical to the rewritten form.
            self._assign_internal_model(f"opencode_go/{model_name}")

        # DeepSeek API (OpenAI-compatible). Keep deepseek/<model> for LiteLLM routing.
        if model_lower.startswith("deepseek/"):
            if self.api_base is None:
                self.api_base = os.environ.get(
                    "DEEPSEEK_API_BASE", "https://api.deepseek.com"
                )
                self._route_api_base = self.api_base
            # Same precedence as DashScope: the route's own key wins over one
            # carried in from a different model, so an OpenAI profile key is not
            # sent to api.deepseek.com.
            env_key = os.environ.get("DEEPSEEK_API_KEY")
            if env_key:
                self.api_key = env_key
                self._route_api_key = env_key

        if self.model.startswith("ollama/") and not ":" in self.model:
            self._assign_internal_model(self.model + ":latest")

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
            self.interpreter.toolbox.ai.chat("ping")
            self.max_tokens = old_max_tokens

            self.interpreter.display_message("*Model loaded.*\n")

        # Validate LLM should be moved here!!

        # A Go model resolves from the catalog first. litellm.get_model_info knows
        # nothing about these ids under any spelling, so without this the
        # conversation is trimmed to an 8000-token default regardless of how large
        # the model actually is.
        if self._is_opencode_go:
            _go_context, go_output = _opencode_go_limits_for(
                self.model.split("/", 1)[1]
            )
            if self.context_window is None and _go_context:
                self.context_window = _go_context
            if self.max_tokens is None:
                # Mirror the generic rule below: a fifth of the window, capped by
                # the model's real output limit when the catalog states one.
                if self.context_window:
                    _output_budget = min(int(self.context_window * 0.2), go_output or 0)
                    self.max_tokens = _output_budget or None
        elif self.context_window == None:
            try:
                model_info = litellm.get_model_info(model=self.model)
                self.context_window = model_info["max_input_tokens"]
                if self.max_tokens == None:
                    self.max_tokens = min(
                        int(self.context_window * 0.2), model_info["max_output_tokens"]
                    )
            except:
                pass


def _dump_litellm_response(request_id, model, chunks):
    """Append the verbatim streamed response for one request to the debug JSONL.

    Paired with the outgoing-request dump by ``request_id`` so a looping turn can
    be inspected end to end: exactly what was sent, and exactly what the model
    streamed back (finish_reason, content, reasoning_content, tool_calls). The
    ``chunks`` field is the raw provider stream; ``assembled`` is litellm's merged
    view of it. Opt-in via the same OI_LOG_LITELLM_REQUESTS=1 switch.
    """
    try:
        import datetime as _dt

        dump_dir = get_storage_path("logs")
        os.makedirs(dump_dir, exist_ok=True)
        dump_path = os.path.join(dump_dir, "litellm_responses.jsonl")

        record = {
            "request_id": request_id,
            "ts": _dt.datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "chunk_count": len(chunks),
            "chunks": [
                c.model_dump() if hasattr(c, "model_dump") else str(c) for c in chunks
            ],
        }
        try:
            built = litellm.stream_chunk_builder(chunks)
            choice = built.choices[0] if built and built.choices else None
            if choice is not None:
                msg = choice.message
                tool_calls = []
                for tc in getattr(msg, "tool_calls", None) or []:
                    fn = getattr(tc, "function", None)
                    tool_calls.append(
                        {
                            "id": getattr(tc, "id", None),
                            "name": getattr(fn, "name", None),
                            "arguments": getattr(fn, "arguments", None),
                        }
                    )
                record["assembled"] = {
                    "finish_reason": choice.finish_reason,
                    "content": getattr(msg, "content", None),
                    "reasoning_content": getattr(msg, "reasoning_content", None),
                    "tool_calls": tool_calls,
                }
        except Exception as e:
            record["assemble_error"] = f"{type(e).__name__}: {e}"

        with open(dump_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        print(f"\n[Dumped response to {dump_path}]", flush=True)
    except Exception:
        pass


def _same_model(requested, actual):
    """Whether a response's model name denotes the model that was requested.

    Some providers answer with a qualified spelling (``qwen/qwen3.6-plus``) for
    the id that was sent, so compare the bare id. A different id is not an
    alias: it is a substitution.
    """
    def bare(name):
        return str(name or "").strip().lower().rsplit("/", 1)[-1]

    return bare(actual) == bare(requested)


def _assert_served_model(chunks, requested):
    """Fail the turn if the provider answers with a model that was not requested.

    A gateway that substitutes a fallback still returns 200, so nothing
    downstream can tell the user that the code it is about to approve was
    written by a different model. Check the first chunk, before the stream is
    consumed, and refuse rather than accept the substitution.
    """
    checked = False
    for chunk in chunks:
        if not checked:
            checked = True
            actual = getattr(chunk, "model", None)
            if actual and not _same_model(requested, actual):
                raise RuntimeError(
                    f"The provider served `{actual}` instead of the requested "
                    f"`{requested}`. Open Interpreter stops here instead of "
                    "using a model you did not choose."
                )
        yield chunk


def fixed_litellm_completions(**params):
    """
    Just uses a dummy API key, since we use litellm without an API key sometimes.
    Hopefully they will fix this!
    """

    _configure_litellm()

    if "local" in params.get("model"):
        # Kinda hacky, but this helps sometimes
        params["stop"] = ["<|assistant|>", "<|end|>", "<|eot_id|>"]

    litellm.drop_params = True

    params["model"] = params["model"].replace(":latest", "")

    # Run completion
    # Keep provider retries explicit in respond.py so user choices ("n = stop")
    # are the single source of truth for retry behavior.
    params["num_retries"] = 0
    tried_dummy_key = False

    # DeepSeek models via OpenRouter have thinking mode enabled by default and require
    # reasoning_content on EVERY prior assistant message in the request — even turns
    # where the model chose not to think (empty string is accepted). Without this
    # the API returns 400 "reasoning_content must be passed back to the API".
    #
    # Primary fix: convert_to_openai_messages propagates reasoning_content to every
    # assistant message in a turn — text preamble, every tool-call message, and tool
    # output turns alike.  It survives tool/function responses in between so that a
    # multi-tool-call turn never leaves a tool-call message without the reasoning it
    # actually generated.  SiliconFlow (used as an OpenRouter backend) strictly
    # enforces this — passing "" on a tool_calls message triggers 400 when the model
    # actually returned reasoning.
    #
    # This is a secondary/belt-and-suspenders pass that catches any remaining assistant
    # messages that slipped through (e.g. synthetic messages injected by process_messages).
    # It makes sure every assistant message carries the current turn's reasoning (or ""
    # for turns where the model did not think), since DeepSeek requires the field to be
    # present.  We skip this only when reasoning was explicitly disabled by the caller.
    _model = params.get("model", "")
    _extra_body = params.get("extra_body", {})
    _thinking_switch = (
        _extra_body.get("thinking") if isinstance(_extra_body, dict) else None
    )
    _reasoning_explicitly_disabled = (
        _extra_body.get("include_reasoning") is False
        or params.get("include_reasoning") is False
        or (
            isinstance(_thinking_switch, dict)
            and _thinking_switch.get("type") == "disabled"
        )
    )
    # params["model"] is the WIRE name here, not self.model: for the opencode_go
    # route run() strips the prefix (model.split("/", 1)[1]), so
    # opencode_go/deepseek-v4.1-flash arrives as the bare id
    # "deepseek-v4.1-flash" with no prefix at all. Match the bare id too —
    # matching only prefixed spellings 400s on the exact model above, whose
    # thinking-mode history otherwise goes out with reasoning_content missing
    # on reasoning-less tool-call turns.
    #
    # The gateway relays DeepSeek with the same thinking mode, so a request
    # carrying tools and an assistant tool_calls message without reasoning_content
    # comes back as a bare 400 {'model': 'deepseek-v4.1-flash'} with no
    # explanation. Only DeepSeek model names are matched by the name gate, so
    # plain openai/ models (gpt-*, o3, ...) and the non-DeepSeek Go models are
    # untouched by it.
    _uses_deepseek_reasoning_history = "deepseek" in str(_model).lower()
    # Thinking mode is a provider behavior, not a name spelling: any request
    # already carrying REAL reasoning_content is in thinking mode with its
    # provider, whatever the model string says. A non-thinking provider never
    # emits the field, so this gate cannot misfire on GPT-style models — and
    # it covers thinking models under names no list anticipates (the list has
    # now missed twice: the openai/ rewrite before, the bare opencode_go wire
    # name now). Placeholders are excluded as evidence: they are ours, not the
    # provider's, so a ". "-only history (real reasoning trimmed away, or a
    # mid-conversation switch to a non-thinking model) does not keep the fill
    # running on speculation.
    _has_thinking_history = any(
        isinstance(m, dict)
        and m.get("role") == "assistant"
        and isinstance(m.get("reasoning_content"), str)
        and (m["reasoning_content"] or "").strip()
        and (m["reasoning_content"] or "").strip()
        not in (
            ".",
            "Executing the requested command.",
        )
        for m in params.get("messages", []) or []
    )
    # The guide keys this on the request, not the history: with `tools` present the
    # reasoning_content of ALL previous turns must come back (even turns where the
    # model called no tool), and without `tools` the field is ignored and never
    # concatenated -- so filling it there only mutates stored messages and bloats
    # the request. Gate on what the request actually carries.
    _carries_tools = bool(params.get("tools") or params.get("functions"))
    if (
        (_uses_deepseek_reasoning_history or _has_thinking_history)
        and _carries_tools
        and not _reasoning_explicitly_disabled
    ):
        # DeepSeek's thinking mode guide (api-docs.deepseek.com/guides/thinking_mode)
        # requires that, for requests carrying `tools`, the reasoning_content of every
        # previous turn be passed back -- including turns where the model called no
        # tool. The reference implementation agrees: the V4.1 checkpoint encoder that
        # DeepInfer loads (github.com/deepseek-ai/DeepInfer, eval/common/encoder.py ->
        # encoding/encoding.py) resolves drop_thinking with
        #   if any(m.get("tools") for m in full_messages):
        #       effective_drop_thinking = False
        # and only then renders every assistant turn's reasoning; without tools it
        # drops reasoning from turns before the last user message. The direct
        # DeepSeek API tolerates an empty string, but the OpenRouter BYOK relay used
        # here validates strictly: BOTH "" and a missing field on a tool_calls message
        # trigger a 400 — only a non-empty value is accepted. The model genuinely
        # produces no reasoning on some trivial tool-call turns (e.g. "ok" -> execute
        # code) and that reasoning is unrecoverable, so we must not emit "". We
        # synthesize a neutral placeholder instead so the request succeeds. A fabricated
        # thought is semantically wrong but harmless compared to a hard 400; the model
        # already sees the tool_calls and can reconstruct intent from them.
        #
        # This is a well-known cross-ecosystem failure mode, not a quirk of this repo:
        # the same 400 ("The `reasoning_content` in the thinking mode must be passed
        # back to the API") was reported and worked around in litellm
        # (github.com/BerriAI/litellm/issues/26395, #28045, #27439 — #27439 documents
        # that the litellm fix only covers the `deepseek/` prefix and never fires for
        # `openrouter/` routes), langchain (github.com/langchain-ai/langchain/issues/37174),
        # Qwen Code (github.com/QwenLM/qwen-code/issues/3579), Spring AI
        # (github.com/spring-projects/spring-ai/issues/6026), and OpenCode
        # (github.com/anomalyco/opencode/issues/24722). The ecosystem consensus is to
        # inject a placeholder when no reasoning was produced; Qwen Code's maintainers
        # explicitly chose "an empty string or space", but OpenRouter's BYOK relay for
        # the `~deepseek/...-latest` tilde alias rejects even "" and requires non-empty.
        # litellm's provider-side fix (BerriAI/litellm#28057, `_fill_reasoning_content`)
        # also injects a single space, but it only runs for `deepseek/` with thinking
        # explicitly enabled and never for `openrouter/`, so OI fills the field here.
        # Because only the OpenRouter relay strictly needs a non-empty filler (the
        # direct api.deepseek.com accepts "" on reasoning-less tool-call turns), this
        # placeholder exists for the relay; a real chain of thought is always passed
        # through untouched and is never replaced by the placeholder.
        # Semantically inert placeholder: the API only requires a non-empty value on
        # tool_calls messages, but the text is fed back to the model as its own prior
        # reasoning (DeepSeek's interleaved thinking mode). A phrase like the previous
        # "Executing the requested command." reads as a completed action and gets echoed
        # back as real reasoning — which taught the model that narrating an action without
        # executing it is acceptable. A lone period has no content the model can imitate.
        _no_reasoning_placeholder = "."
        # Pre-change placeholder that may still be stored in old conversations. Treat it as
        # "no reasoning" too so contaminated history heals itself on the next request.
        _legacy_no_reasoning_placeholder = "Executing the requested command."
        last_reasoning = None
        for msg in params.get("messages", []):
            if msg.get("role") == "assistant":
                if "reasoning_content" in msg:
                    rc = msg.get("reasoning_content")
                    if not isinstance(rc, str):
                        # A non-string payload cannot be sent back verbatim.
                        # Treat it as no reasoning and normalize below.
                        rc = ""
                        msg["reasoning_content"] = rc
                    if (rc or "").strip() in (
                        _no_reasoning_placeholder,
                        _legacy_no_reasoning_placeholder,
                    ):
                        # No real reasoning on this turn (either a legacy placeholder echoed
                        # into the stored conversation, or the inert marker from a previous
                        # request). Reset the propagation chain — a placeholder must never be
                        # forwarded onto later messages as if the model had thought it.
                        last_reasoning = None
                        # Only tool_calls messages need a non-empty value (DeepSeek 400s on
                        # "" there); plain assistant messages accept "".
                        if msg.get("tool_calls"):
                            msg["reasoning_content"] = _no_reasoning_placeholder
                        else:
                            msg["reasoning_content"] = ""
                    else:
                        last_reasoning = rc
                        # A tool-call message that already carries "" (e.g. attached by
                        # convert_to_openai_messages) is just as fatal as a missing field —
                        # DeepSeek 400s on empty reasoning for tool_calls.  Normalize it to a
                        # placeholder so the request never goes out with "".
                        if not (rc or "").strip() and msg.get("tool_calls"):
                            msg["reasoning_content"] = _no_reasoning_placeholder
                else:
                    # Propagate the turn's real reasoning when the model thought; only fall
                    # back to a placeholder for turns with no thinking.  Passing "" where the
                    # model actually reasoned is exactly what triggers the 400 on tool-call turns.
                    if msg.get("tool_calls"):
                        msg["reasoning_content"] = (
                            last_reasoning
                            if last_reasoning
                            else _no_reasoning_placeholder
                        )
                    else:
                        msg["reasoning_content"] = ""
            elif msg.get("role") == "user":
                last_reasoning = None

    # The wire spelling is a transport detail, not routing information: take it
    # out of params here so every gate below reads the truthful route name, and
    # put it back just before the call. See the parking comment in run().
    _wire_model = params.pop("_oi_wire_model", None)
    _expected_model = params.pop("_oi_expected_model", None)

    params = sanitize_surrogates_in_place(params)

    # Debug: dump the exact outgoing request params (model, messages, tools,
    # extra_body, stream_options) to a JSONL file before litellm sends them.
    # Opt-in via OI_LOG_LITELLM_REQUESTS=1; the literal dict handed to
    # litellm.completion() is what becomes the wire request, so this captures
    # what the provider actually receives (modulo litellm's internal transforms).
    # Each line is one request: {"ts": ..., "model": ..., "messages": [...], ...}.
    debug_dump = bool(params.pop("_oi_log_requests", False)) or (
        os.environ.get("OI_LOG_LITELLM_REQUESTS") == "1"
    )
    debug_request_id = str(uuid.uuid4()) if debug_dump else None

    if debug_dump:
        try:
            import datetime as _dt
            dump_dir = get_storage_path("logs")
            os.makedirs(dump_dir, exist_ok=True)
            dump_path = os.path.join(
                dump_dir, "litellm_requests.jsonl"
            )
            with open(dump_path, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "request_id": debug_request_id,
                            "ts": _dt.datetime.now().isoformat(timespec="seconds"),
                            "model": params.get("model"),
                            "wire_model": _wire_model,
                            "messages": params.get("messages"),
                            "tools": params.get("tools"),
                            "extra_body": params.get("extra_body"),
                            "stream_options": params.get("stream_options"),
                            "include_reasoning": params.get("include_reasoning"),
                            "reasoning_effort": params.get("reasoning_effort"),
                            "temperature": params.get("temperature"),
                            "max_tokens": params.get("max_tokens"),
                        },
                        default=str,
                    )
                    + "\n"
                )
            print(f"\n[Dumped outgoing request to {dump_path}]", flush=True)
        except Exception:
            pass

    if _wire_model is not None:
        # Mirror the ":latest" normalisation applied to the route name above so
        # the override cannot smuggle a suffix past it.
        params["model"] = _wire_model.replace(":latest", "")

    while True:
        started = False
        try:
            completion = litellm.completion(**params)
            if completion is None:
                # litellm can come back with no response at all -- a provider that
                # returns an empty stream, or a wrapper in the call path that
                # short-circuits. Iterating None raises TypeError from deep
                # inside the stream, and nothing classifies a TypeError as a
                # provider fault, so it escapes the retry loop and unwinds the
                # whole session with a bare traceback and no prompt. Report what
                # actually happened instead: the provider gave us nothing, which
                # respond.py already knows how to surface as a retry.
                raise litellm.exceptions.APIConnectionError(
                    message="litellm.completion returned no response",
                    llm_provider=params.get("custom_llm_provider") or "litellm",
                    model=params.get("model") or "",
                )
            if _expected_model is not None:
                completion = _assert_served_model(completion, _expected_model)
            if debug_dump:
                _chunks = []
                for _chunk in completion:
                    _chunks.append(_chunk)
                    started = True
                    yield _chunk
                _dump_litellm_response(
                    debug_request_id, params.get("model"), _chunks
                )
                return
            for _chunk in completion:
                started = True
                yield _chunk
            return  # If the completion is successful, exit the function
        except KeyboardInterrupt:
            # Re-raise so terminal_interface.py's outer handler can cancel the
            # current response and return to the prompt, rather than exiting.
            raise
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
            # Diagnostic: DeepSeek's "reasoning_content must be passed back" 400 is hard to
            # reproduce without the exact request, so when it fires, dump a compact view of
            # the outgoing messages (reasoning status per message) to a file for debugging.
            if "reasoning_content" in str(e):
                try:
                    import os as _os
                    import datetime as _dt
                    dump_dir = get_storage_path("logs")
                    _os.makedirs(dump_dir, exist_ok=True)
                    dump_path = _os.path.join(
                        dump_dir, f"reasoning_400_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    )
                    with open(dump_path, "w") as f:
                        json.dump(
                            [
                                {
                                    "role": m.get("role"),
                                    "has_function_call": bool(m.get("function_call")),
                                    "has_tool_calls": bool(m.get("tool_calls")),
                                    "reasoning_len": len(m["reasoning_content"])
                                    if isinstance(m.get("reasoning_content"), str)
                                    else ("missing" if "reasoning_content" not in m else m.get("reasoning_content")),
                                    "content": (m.get("content") or "")[:200],
                                }
                                for m in params.get("messages", [])
                            ],
                            f,
                            indent=2,
                        )
                    print(f"\n[Dump of failing request written to {dump_path}]", flush=True)
                except Exception:
                    pass
            # Check if this is a function-calling-not-supported error.
            # Only check for this if we're actually trying to use function calling.
            if "tools" in params:
                error_message = str(e).lower()
                if any(
                    phrase in error_message
                    for phrase in [
                        "no endpoints found that support tool use",
                        "tool use",
                        "function calling",
                        "tool calling",
                    ]
                ):
                    raise FunctionCallingNotSupportedError(str(e)) from e

            # LiteLLM sometimes requires an api_key parameter even when the backend
            # provider ignores it. Retry exactly once with a dummy key, then surface
            # the error so respond.py's retry prompt controls subsequent retries.
            if (
                isinstance(e, litellm.exceptions.AuthenticationError)
                and "api_key" not in params
                and not tried_dummy_key
                and not started
            ):
                print(
                    "LiteLLM requires an API key. Trying again with a dummy API key. In the future, if this fixes it, please set a dummy API key to prevent this message. (e.g `interpreter --api_key x` or `self.api_key = 'x'`)"
                )
                params["api_key"] = "x"
                tried_dummy_key = True
                continue

            # Bubble up all provider errors to respond.py for user-facing handling.
            raise
