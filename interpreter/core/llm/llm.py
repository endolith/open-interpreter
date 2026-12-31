import contextlib
import contextvars
import inspect
import json
import os

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import sys

# Note: litellm in DEV mode will load .env files from the current directory
# and all parent directories. This can lead to unexpected API keys being loaded
# if there are .env files in parent folders.
import litellm

litellm.suppress_debug_info = True
litellm.REPEATED_STREAMING_CHUNK_LIMIT = 99999999

import logging
import subprocess
import threading
from threading import Event as _MetadataEvent
import time

import requests
import tokentrim as tt
from tokentrim.tokentrim import MODEL_MAX_TOKENS

from .providers import OpenRouterCatalogError, openrouter_model_entry

from .run_text_llm import run_text_llm
from .run_tool_calling_llm import run_tool_calling_llm
from .utils.convert_to_openai_messages import convert_to_openai_messages

# Create or get the logger
logger = logging.getLogger("LiteLLM")

# A title request asks for one short line. One constant keeps the request cap,
# the reserved completion budget, and their tests in agreement.
AUXILIARY_TITLE_MAX_TOKENS = 2048

# Generated %rename title requests must not wait forever if a local
# Ollama server accepts startup requests but never replies. Metadata probes
# get a short bound; a model pull gets a separate download allowance.
OLLAMA_TITLE_METADATA_TIMEOUT = 10

# tiktoken has no timeout argument and may download tokenizer assets on first
# use. Title generation is best-effort, so bound its initialization and let
# the caller fall back to the conservative byte bound.
TITLE_ENCODING_LOOKUP_TIMEOUT = 5

_TITLE_ENCODING_READY = False
_TITLE_ENCODING = None
_TITLE_ENCODINGS = {}
_TITLE_ENCODING_UNAVAILABLE = object()
_ENCODING_UNSET = object()
_TITLE_ENCODING_LOOKUPS_IN_FLIGHT = set()
_TITLE_ENCODING_LOOKUP_OWNERS = {}
_TITLE_ENCODING_LOOKUP_LOCK = threading.Lock()


def _run_title_encoding_lookup(endpoint_key, callback):
    """Run one tokenizer lookup within a bounded deadline.

    A timed-out tiktoken lookup cannot be cancelled because tiktoken exposes no
    timeout hook. Keep its daemon worker alive until it settles, and reject
    duplicate lookups for that tokenizer while it is still in flight so retries
    cannot accumulate blocked threads.
    """
    owner_token = object()
    result = {}
    state = {"registered": False, "active": False, "cancelled": False}
    done = threading.Event()
    # Keep the startup gate independent of tests that patch threading.Event
    # to synchronize callback entry.
    proceed = _MetadataEvent()

    def release_owned_lookup_locked():
        if _TITLE_ENCODING_LOOKUP_OWNERS.get(endpoint_key) is owner_token:
            _TITLE_ENCODING_LOOKUPS_IN_FLIGHT.discard(endpoint_key)
            _TITLE_ENCODING_LOOKUP_OWNERS.pop(endpoint_key, None)

    def target():
        proceed.wait()
        with _TITLE_ENCODING_LOOKUP_LOCK:
            if state["cancelled"]:
                return
            state["active"] = True
        try:
            result["value"] = callback()
        except BaseException as exc:
            result["error"] = exc
        finally:
            with _TITLE_ENCODING_LOOKUP_LOCK:
                state["active"] = False
                state["registered"] = False
                release_owned_lookup_locked()
            done.set()

    try:
        with _TITLE_ENCODING_LOOKUP_LOCK:
            if endpoint_key in _TITLE_ENCODING_LOOKUPS_IN_FLIGHT:
                raise TimeoutError("tokenizer lookup already in flight")
            threading.Thread(target=target, daemon=True).start()
            # Register ownership only after start() returns. An interrupt during
            # start() cancels the waiting worker instead of releasing a live
            # lookup that may still be active in its callback.
            state["registered"] = True
            _TITLE_ENCODING_LOOKUP_OWNERS[endpoint_key] = owner_token
            _TITLE_ENCODING_LOOKUPS_IN_FLIGHT.add(endpoint_key)
        proceed.set()
        if not done.wait(TITLE_ENCODING_LOOKUP_TIMEOUT):
            raise TimeoutError("tokenizer lookup deadline exceeded")
        if "error" in result:
            raise result["error"]
        return result["value"]
    except BaseException:
        with _TITLE_ENCODING_LOOKUP_LOCK:
            state["cancelled"] = True
            if not state["active"] and state["registered"]:
                state["registered"] = False
                release_owned_lookup_locked()
        proceed.set()
        raise


def _get_title_encoding(model=None):
    """Return the title tokenizer for the selected model or a conservative None."""
    global _TITLE_ENCODING_READY, _TITLE_ENCODING
    if model is not None:
        if model in _TITLE_ENCODINGS:
            cached = _TITLE_ENCODINGS[model]
            return None if cached is _TITLE_ENCODING_UNAVAILABLE else cached
        try:
            import tiktoken

            try:
                encoding = _run_title_encoding_lookup(
                    ("model", model),
                    lambda: tiktoken.encoding_for_model(model),
                )
            except KeyError:
                raise LookupError(f"no tokenizer for {model}")
        except KeyboardInterrupt:
            raise
        except LookupError:
            _TITLE_ENCODINGS[model] = _TITLE_ENCODING_UNAVAILABLE
            return None
        except TimeoutError:
            return None
        except Exception:
            # A transient load failure (for example a failed encoding
            # download) must not disable titles for the rest of the process.
            return None
        _TITLE_ENCODINGS[model] = encoding
        return encoding
    if not _TITLE_ENCODING_READY:
        try:
            import tiktoken

            _TITLE_ENCODING = _run_title_encoding_lookup(
                ("default", "cl100k_base"),
                lambda: tiktoken.get_encoding("cl100k_base"),
            )
        except KeyboardInterrupt:
            raise
        except TimeoutError:
            return None
        except Exception:
            _TITLE_ENCODING = None
        _TITLE_ENCODING_READY = True
    return _TITLE_ENCODING


def _title_text_byte_bound(text):
    """Upper-bound tokens for ordinary text in a byte-level BPE tokenizer."""
    return len(text.encode("utf-8", "surrogatepass"))


def _title_text_token_count(text, encoding):
    """Count text as ordinary content, including literal tokenizer markers."""
    if encoding is None:
        return _title_text_byte_bound(text)
    try:
        return len(encoding.encode(text, disallowed_special=()))
    except KeyboardInterrupt:
        raise
    except Exception:
        # An uncounted field is never treated as zero; a byte bound cannot
        # underestimate supported byte-level tokenizers.
        return _title_text_byte_bound(text)


def _auxiliary_title_token_count(messages, encoding=_ENCODING_UNSET):
    """Count a title request, treating literal tokenizer markers as text.

    Title generation must not fail or send an unchecked prompt just because
    the selected model's encoder is unavailable. Passing encoding=None
    explicitly requests that conservative byte fallback.
    """
    if encoding is _ENCODING_UNSET:
        encoding = _get_title_encoding()
    total = 3
    for message in messages:
        total += 4
        if not isinstance(message, dict):
            total += _title_text_byte_bound(str(message))
            continue
        for key, value in message.items():
            text = str(value)
            if encoding is None:
                total += _title_text_byte_bound(text)
            else:
                total += _title_text_token_count(text, encoding)
            if key == "name":
                total += 2
            # Including key bytes keeps the unavailable-tokenizer estimate a
            # true upper bound even for unusual message fields.
            if encoding is None:
                total += _title_text_byte_bound(str(key))
    return total


_TITLE_MESSAGE_OMITTED_MARKER = "\n\n[ … middle of conversation omitted … ]\n\n"


def _trim_auxiliary_title_messages(
    messages, max_tokens, encoding=_ENCODING_UNSET
):
    """Trim a title transcript with the same counter used for its final guard."""
    if encoding is _ENCODING_UNSET:
        encoding = _get_title_encoding()
    if max_tokens is None or max_tokens <= 0:
        return []
    kept = []
    for message in reversed(messages):
        candidate = [message] + kept
        if _auxiliary_title_token_count(candidate, encoding=encoding) <= max_tokens:
            kept = candidate
            continue

        shortened = None
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content = message["content"]
            marker = _TITLE_MESSAGE_OMITTED_MARKER

            def excerpt(kept_chars):
                if kept_chars >= len(content):
                    return content
                prefix_len = (kept_chars + 1) // 2
                suffix_len = kept_chars - prefix_len
                return content[:prefix_len] + marker + content[-suffix_len:]

            if len(content) >= 2:
                # The marker replaces the middle, so at least one character
                # from each end of the content remains.
                low, high = 2, len(content)
                while low < high:
                    middle = (low + high + 1) // 2
                    trial = dict(message)
                    trial["content"] = excerpt(middle)
                    if (
                        _auxiliary_title_token_count(
                            [trial] + kept, encoding=encoding
                        )
                        <= max_tokens
                    ):
                        low = middle
                    else:
                        high = middle - 1
                trial = dict(message)
                trial["content"] = excerpt(low)
                if (
                    _auxiliary_title_token_count(
                        [trial] + kept, encoding=encoding
                    )
                    <= max_tokens
                ):
                    shortened = trial
        if shortened is not None:
            kept = [shortened] + kept
        break
    return kept

# Title generation is an internal request policy, never a public run() option:
# an embedding that forwards caller keyword arguments must not be able to
# switch ordinary conversation messages onto the auxiliary converter path.
_AUXILIARY_REQUEST = contextvars.ContextVar("oi_auxiliary_title_request", default=None)
_PLAIN_TEXT_REQUEST = contextvars.ContextVar("oi_plain_text_request", default=False)
_PLAIN_TEXT_RUN = contextvars.ContextVar("oi_plain_text_run", default=_ENCODING_UNSET)
_OLLAMA_LOADING_LIMITS = contextvars.ContextVar("oi_ollama_loading_limits", default=None)
_OLLAMA_WARMUP_PING = contextvars.ContextVar("oi_ollama_warmup_ping", default=False)
_OLLAMA_METADATA_IN_FLIGHT = set()
_OLLAMA_METADATA_OWNERS = {}
_OLLAMA_METADATA_IN_FLIGHT_LOCK = threading.Lock()


class _OllamaMetadataContention(requests.Timeout):
    """The endpoint still has an unresolved metadata worker from an earlier try."""


_OLLAMA_METADATA_CONTENTION_MESSAGE = (
    "Previous Ollama metadata request is still unresolved"
)


@contextlib.contextmanager
def _auxiliary_title_request_context(announce=True):
    token = _AUXILIARY_REQUEST.set({"announce": announce})
    try:
        yield
    finally:
        _AUXILIARY_REQUEST.reset(token)


@contextlib.contextmanager
def _plain_text_request_context():
    """Keep an internal text-only request on the non-executing text stream."""
    token = _PLAIN_TEXT_REQUEST.set(True)
    try:
        yield
    finally:
        _PLAIN_TEXT_REQUEST.reset(token)


@contextlib.contextmanager
def _ollama_warmup_ping_context():
    token = _OLLAMA_WARMUP_PING.set(True)
    try:
        yield
    finally:
        _OLLAMA_WARMUP_PING.reset(token)


def _run_with_metadata_deadline(callback, timeout=None, *, endpoint_key=None):
    """Run one Ollama metadata request and parse within a total deadline.

    A timed-out metadata request keeps its worker alive until blocked I/O
    settles. At most one unresolved worker per endpoint is allowed so repeated
    title attempts cannot accumulate them; once it settles a retry may start.
    """
    owner_token = object()

    def claim_endpoint_locked():
        if endpoint_key in _OLLAMA_METADATA_IN_FLIGHT:
            raise _OllamaMetadataContention(
                _OLLAMA_METADATA_CONTENTION_MESSAGE
            )
        _OLLAMA_METADATA_OWNERS[endpoint_key] = owner_token
        _OLLAMA_METADATA_IN_FLIGHT.add(endpoint_key)

    def release_owned_endpoint_locked():
        if (
            endpoint_key is not None
            and _OLLAMA_METADATA_OWNERS.get(endpoint_key) is owner_token
        ):
            _OLLAMA_METADATA_IN_FLIGHT.discard(endpoint_key)
            _OLLAMA_METADATA_OWNERS.pop(endpoint_key, None)

    if timeout is None:
        if endpoint_key is None:
            return callback()
        try:
            with _OLLAMA_METADATA_IN_FLIGHT_LOCK:
                claim_endpoint_locked()
            return callback()
        finally:
            with _OLLAMA_METADATA_IN_FLIGHT_LOCK:
                release_owned_endpoint_locked()

    result = {}
    state = {"registered": False, "active": False, "cancelled": False}
    # Keep the done event on the module attribute tests can observe; the
    # startup gate is an internal lifecycle primitive and must not be swapped
    # for a completion observer.
    done = threading.Event()
    proceed = _MetadataEvent()
    cancelled = _MetadataEvent()

    def target():
        # Wait until start() either succeeds and records the endpoint
        # reservation, or fails and cancels this worker. A thread whose
        # start() raises after the OS created it must not run callback work
        # after the caller has already moved on.
        proceed.wait()
        with _OLLAMA_METADATA_IN_FLIGHT_LOCK:
            if state["cancelled"]:
                return
            state["active"] = True
        try:
            result["value"] = callback()
        except BaseException as exc:
            result["error"] = exc
        finally:
            with _OLLAMA_METADATA_IN_FLIGHT_LOCK:
                state["active"] = False
                state["registered"] = False
                release_owned_endpoint_locked()
            done.set()

    def start_worker():
        worker = threading.Thread(target=target, daemon=True)
        worker.start()

    try:
        with _OLLAMA_METADATA_IN_FLIGHT_LOCK:
            if endpoint_key is not None:
                if endpoint_key in _OLLAMA_METADATA_IN_FLIGHT:
                    raise _OllamaMetadataContention(
                        _OLLAMA_METADATA_CONTENTION_MESSAGE
                    )
            start_worker()
            if endpoint_key is not None:
                # Record ownership before mutating the shared sets: if an
                # interrupt lands during registration, cleanup still knows
                # whether this invocation owns the reservation.
                state["registered"] = True
                _OLLAMA_METADATA_OWNERS[endpoint_key] = owner_token
                _OLLAMA_METADATA_IN_FLIGHT.add(endpoint_key)
        proceed.set()
        if not done.wait(timeout):
            raise requests.Timeout(
                f"Ollama metadata request exceeded {timeout} seconds"
            )
        if "error" in result:
            raise result["error"]
        return result["value"]
    except BaseException:
        # Cancel an un-handed-off worker and release only its own reservation.
        # If the worker is already active, its callback owns the reservation
        # until its finally block settles the endpoint.
        with _OLLAMA_METADATA_IN_FLIGHT_LOCK:
            state["cancelled"] = True
            if not state["active"] and state["registered"]:
                state["registered"] = False
                release_owned_endpoint_locked()
        proceed.set()
        raise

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


def _callable_accepts_keyword(callback, keyword):
    """Return whether passing keyword by name is valid for callback."""
    try:
        parameters = inspect.signature(callback).parameters
    except (TypeError, ValueError):
        return True
    parameter = parameters.get(keyword)
    if parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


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

    def _auxiliary_title_request(self, announce=True):
        """Internal context for an authorized title completion, never public API."""
        return _auxiliary_title_request_context(announce=announce)

    def run(self, messages, *, max_tokens=None):
        """
        We're responsible for formatting the call into the llm.completions object,
        starting with LMC messages in interpreter.messages, going to OpenAI compatible messages into the llm,
        respecting whether it's a vision or function model, respecting its context window and max tokens, etc.

        And then processing its output, whether it's a function or non function calling model, into LMC format.

        max_tokens: optional positive per-call output cap without mutating the
        shared setting.
        """
        auxiliary_context = _AUXILIARY_REQUEST.get()
        plain_text_context = _PLAIN_TEXT_REQUEST.get()
        loading_limits_context = _OLLAMA_LOADING_LIMITS.get()
        warmup_ping = _OLLAMA_WARMUP_PING.get()

        def isolated_steps():
            raw = self._run_with_auxiliary_context(
                messages, auxiliary_context, max_tokens=max_tokens
            )
            sentinel = object()
            send_value = sentinel
            try:
                while True:
                    token = _AUXILIARY_REQUEST.set(None)
                    plain_token = _PLAIN_TEXT_REQUEST.set(False)
                    plain_run_token = _PLAIN_TEXT_RUN.set(plain_text_context)
                    limits_token = _OLLAMA_LOADING_LIMITS.set(
                        loading_limits_context if warmup_ping else None
                    )
                    ping_token = _OLLAMA_WARMUP_PING.set(False)
                    try:
                        if send_value is sentinel:
                            yielded = next(raw)
                        else:
                            yielded = raw.send(send_value)
                    except StopIteration as stop:
                        return stop.value
                    finally:
                        _OLLAMA_WARMUP_PING.reset(ping_token)
                        _OLLAMA_LOADING_LIMITS.reset(limits_token)
                        _PLAIN_TEXT_RUN.reset(plain_run_token)
                        _PLAIN_TEXT_REQUEST.reset(plain_token)
                        _AUXILIARY_REQUEST.reset(token)
                    send_value = yield yielded
            finally:
                # Close provider resources under the request's own policies,
                # but never leave those policies installed between yields.
                token = _AUXILIARY_REQUEST.set(None)
                plain_token = _PLAIN_TEXT_REQUEST.set(False)
                plain_run_token = _PLAIN_TEXT_RUN.set(plain_text_context)
                limits_token = _OLLAMA_LOADING_LIMITS.set(
                    loading_limits_context if warmup_ping else None
                )
                ping_token = _OLLAMA_WARMUP_PING.set(False)
                try:
                    raw.close()
                finally:
                    _OLLAMA_WARMUP_PING.reset(ping_token)
                    _OLLAMA_LOADING_LIMITS.reset(limits_token)
                    _PLAIN_TEXT_RUN.reset(plain_run_token)
                    _PLAIN_TEXT_REQUEST.reset(plain_token)
                    _AUXILIARY_REQUEST.reset(token)

        # Bind both internal policies only around provider advances. The
        # provider callback may start another interpreter request while this
        # generator is suspended; that request must not inherit this title's
        # conversion policy or skip its own user_message_template.
        return isolated_steps()

    def _run_with_auxiliary_context(
        self, messages, auxiliary_context, *, max_tokens=None
    ):
        auxiliary_title_request = auxiliary_context is not None
        plain_text_request = _PLAIN_TEXT_RUN.get()
        if plain_text_request is _ENCODING_UNSET:
            plain_text_request = _PLAIN_TEXT_REQUEST.get()
        announce = (
            auxiliary_context.get("announce", True)
            if auxiliary_context is not None
            else True
        )

        if max_tokens is not None and max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens!r}")

        if not self._is_loaded:
            loaded = self.load(
                auxiliary_title_request=auxiliary_title_request, announce=announce
            )
            if loaded is False:
                if auxiliary_title_request or plain_text_request:
                    return False
                raise RuntimeError(
                    "Model startup did not dispatch because the selected model "
                    "changed; retry the request."
                )

        loading_limits = _OLLAMA_LOADING_LIMITS.get()
        if loading_limits is not None and loading_limits[0] == self.model:
            context_window = (
                self.context_window
                if self.context_window is not None
                else loading_limits[1]
            )
            configured_max_tokens = (
                self.max_tokens
                if self.max_tokens is not None
                else loading_limits[2]
            )
        else:
            context_window = self.context_window
            configured_max_tokens = self.max_tokens

        if max_tokens is None:
            effective_max_tokens = configured_max_tokens
            if (
                effective_max_tokens is not None
                and context_window is not None
                and effective_max_tokens > context_window
            ):
                if auxiliary_title_request:
                    # A title request is an internal, best-effort call. Do not
                    # warn or rewrite the caller's configured limit from it.
                    effective_max_tokens = int(0.2 * context_window)
                else:
                    print(
                        "Warning: max_tokens is larger than context_window. Setting max_tokens to be 0.2 times the context_window."
                    )
                    configured_max_tokens = int(0.2 * context_window)
                    self.max_tokens = configured_max_tokens
                    effective_max_tokens = configured_max_tokens
        else:
            effective_max_tokens = max_tokens
            if (
                effective_max_tokens is not None
                and context_window is not None
                and effective_max_tokens > context_window
            ):
                # A per-call override is validated locally and must not warn
                # about or mutate the configured setting used by later calls.
                effective_max_tokens = int(0.2 * context_window)
            if effective_max_tokens is not None and effective_max_tokens <= 0:
                raise ValueError(
                    "max_tokens becomes zero after clamping to context_window "
                    f"(got {context_window!r})"
                )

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
        title_encoding = (
            _get_title_encoding(model) if auxiliary_title_request else _ENCODING_UNSET
        )
        # The free, hosted `i` model was shut down. Fail loudly instead of
        # silently pointing at a dead endpoint.
        if model == "i":
            raise ValueError(
                "The hosted `i` model has been removed. "
                "Please choose a different model, e.g. `interpreter --model gpt-4o` "
                "or `interpreter --local` for a local model."
            )

        # Detect function support. Title requests always use the text runner,
        # so they neither need this probe nor should cache a keyboard interrupt
        # as an unsupported function model.
        if self.supports_functions == None and not (
            auxiliary_title_request or plain_text_request
        ):
            try:
                if litellm.supports_function_calling(model):
                    self.supports_functions = True
                else:
                    self.supports_functions = False
            except Exception:
                self.supports_functions = False

        # Title requests carry only text, so they must not resolve (or cache)
        # vision support: an unreachable OpenRouter catalog must not block a
        # title completion that would otherwise succeed.
        if auxiliary_title_request or plain_text_request:
            vision_for_run = False
        else:
            # Resolve before touching messages so an unresolved model fails
            # before the first model call, not only when an image arrives.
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
            auxiliary=auxiliary_title_request,
        )

        system_message = messages[0]["content"]
        messages = messages[1:]

        title_output_tokens = None
        title_prompt_budget = None
        if auxiliary_title_request:
            # One capped output limit drives both the completion request and
            # the prompt budget, so their sum cannot exceed the context window.
            if effective_max_tokens:
                title_output_tokens = min(
                    int(effective_max_tokens), AUXILIARY_TITLE_MAX_TOKENS
                )
            elif context_window:
                # A small configured window cannot spare a fixed 2048-token
                # completion reserve for a one-line title. Cap the default
                # reserve at 20% so the prompt still fits; the existing guard
                # keeps rejecting prompts that remain too large.
                title_output_tokens = min(
                    AUXILIARY_TITLE_MAX_TOKENS,
                    max(1, int(0.2 * context_window)),
                )
            else:
                title_output_tokens = AUXILIARY_TITLE_MAX_TOKENS
            if context_window and effective_max_tokens:
                title_prompt_budget = (
                    context_window - title_output_tokens - 25
                )
            elif context_window:
                title_prompt_budget = max(
                    0, context_window - title_output_tokens - 25
                )
            else:
                # LiteLLM may not know a model whose token limit tokentrim
                # publishes. Give the title prompt only the room left after
                # its completion cap and the shared trim buffer instead of
                # relying on tokentrim's 75% default without room for output.
                listed_limit = MODEL_MAX_TOKENS.get(model)
                if isinstance(listed_limit, (int, float)) and listed_limit > 0:
                    title_prompt_budget = max(
                        0, int(listed_limit) - title_output_tokens - 25
                    )
                else:
                    title_prompt_budget = max(0, 8000 - title_output_tokens)

        auxiliary_transcript_budget = None
        if auxiliary_title_request:
            user_messages = [m for m in messages if m.get("role") == "user"]
            if not user_messages:
                return False
            if title_prompt_budget is not None:
                # tokentrim 0.1.13 subtracts a passed system_message twice
                # from max_tokens and prepends it to the result. Trim the
                # transcript against the budget left after one copy and build
                # the provider list ourselves so the guard below counts the
                # exact list that will be sent. Subtract only the marginal
                # cost of adding the system message: both standalone counts
                # include tokentrim's shared trailing overhead.
                system_count = _auxiliary_title_token_count(
                    [{"role": "system", "content": system_message}],
                    encoding=title_encoding,
                )
                empty_count = _auxiliary_title_token_count(
                    [], encoding=title_encoding
                )
                if system_count is None or empty_count is None:
                    return False
                system_tokens = system_count - empty_count
                if system_tokens >= title_prompt_budget:
                    return False
                auxiliary_transcript_budget = title_prompt_budget - system_tokens

        # Trim messages
        try:
            if context_window and effective_max_tokens:
                reserved_output_tokens = (
                    title_output_tokens
                    if auxiliary_title_request
                    else effective_max_tokens
                )
                if auxiliary_title_request:
                    trim_to_be_this_many_tokens = title_prompt_budget
                else:
                    trim_to_be_this_many_tokens = (
                        context_window - reserved_output_tokens - 25
                    )  # arbitrary buffer
                if auxiliary_title_request and title_prompt_budget is not None:
                    messages = _trim_auxiliary_title_messages(
                        messages,
                        max_tokens=auxiliary_transcript_budget,
                        encoding=title_encoding,
                    )
                    messages = [
                        {"role": "system", "content": system_message}
                    ] + messages
                else:
                    messages = tt.trim(
                        messages,
                        system_message=system_message,
                        max_tokens=trim_to_be_this_many_tokens,
                    )
            elif context_window and not effective_max_tokens:
                # Just trim to the context window if max_tokens not set. A
                # title request still gets a completion back (capped above), so
                # its prompt has to leave room for one or the provider rejects
                # the prompt-plus-completion total.
                trim_to_be_this_many_tokens = (
                    title_prompt_budget
                    if auxiliary_title_request
                    else context_window
                )
                if auxiliary_title_request and title_prompt_budget is not None:
                    messages = _trim_auxiliary_title_messages(
                        messages,
                        max_tokens=auxiliary_transcript_budget,
                        encoding=title_encoding,
                    )
                    messages = [
                        {"role": "system", "content": system_message}
                    ] + messages
                else:
                    messages = tt.trim(
                        messages,
                        system_message=system_message,
                        max_tokens=trim_to_be_this_many_tokens,
                    )
            elif auxiliary_title_request and title_prompt_budget is not None:
                # Known context-window requests were handled above; this
                # branch covers a listed model limit when context_window is
                # unset. Trim the transcript against the remaining budget and
                # add the system message once, as tokentrim double-deducts it.
                messages = _trim_auxiliary_title_messages(
                    messages,
                    max_tokens=auxiliary_transcript_budget,
                    encoding=title_encoding,
                )
                messages = [
                    {"role": "system", "content": system_message}
                ] + messages
            else:
                try:
                    messages = tt.trim(
                        messages, system_message=system_message, model=model
                    )
                except BaseException as trim_error:
                    if auxiliary_title_request and isinstance(
                        trim_error, KeyboardInterrupt
                    ):
                        raise
                    if len(messages) == 1 and not auxiliary_title_request:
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
                    fallback_budget = 8000
                    if auxiliary_title_request and title_output_tokens is not None:
                        # The provider counts the capped title completion
                        # against the same total, so the prompt must leave room
                        # for it even when the model's context is unknown.
                        fallback_budget = max(0, fallback_budget - title_output_tokens)
                        system_tokens = _auxiliary_title_token_count(
                            [{"role": "system", "content": system_message}],
                            encoding=title_encoding,
                        ) - _auxiliary_title_token_count(
                            [], encoding=title_encoding
                        )
                        messages = _trim_auxiliary_title_messages(
                            messages,
                            max_tokens=max(0, fallback_budget - system_tokens),
                            encoding=title_encoding,
                        )
                        messages = [
                            {"role": "system", "content": system_message}
                        ] + messages
                    else:
                        messages = tt.trim(
                            messages,
                            system_message=system_message,
                            max_tokens=fallback_budget,
                        )
        except BaseException as trim_error:
            if auxiliary_title_request and isinstance(trim_error, KeyboardInterrupt):
                raise
            # If we're trimming messages, this won't work.
            # If we're trimming from a model we don't know, this won't work.
            # Better not to fail until `messages` is too big, just for frustrations sake, I suppose.

            # Reunite system message with messages
            messages = [{"role": "system", "content": system_message}] + messages

            pass

        if auxiliary_title_request and title_prompt_budget is not None:
            final_count = _auxiliary_title_token_count(
                messages, encoding=title_encoding
            )
            if final_count is None or final_count > title_prompt_budget:
                return False

        if auxiliary_title_request and not any(
            message.get("role") == "user" for message in messages
        ):
            return False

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
        if effective_max_tokens:
            params["max_tokens"] = effective_max_tokens
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
            if model.startswith("openrouter/"):
                extra_body = params.setdefault("extra_body", {})
                extra_body.setdefault("reasoning", {})["effort"] = (
                    self.reasoning_effort
                )

        if auxiliary_title_request:
            fixed_completions = self.completions is fixed_litellm_completions
            if fixed_completions or _callable_accepts_keyword(
                self.completions, "timeout"
            ):
                params["timeout"] = 120
            params["max_tokens"] = title_output_tokens
            if fixed_completions:
                # A title is best-effort: Ctrl-C while waiting for it must abort
                # the request, not the whole interpreter session. These flags
                # are not LiteLLM kwargs; ``fixed_litellm_completions`` pops them.
                params["preserve_keyboard_interrupt"] = True
                params["suppress_dummy_key_notice"] = True
            params["skip_execution_instructions"] = True
            # ``run_text_llm`` treats ```...``` as executable code blocks and can yield zero
            # chunks when the model returns a one-line fenced title (no newline after the
            # fence). Plain streaming maps ``delta.content`` directly to messages for
            # ``%rename`` only.
            params["conversation_title_plain_stream"] = True
        elif plain_text_request:
            # Summaries are independent text completions: do not inject code
            # execution instructions, and drain the completion without letting
            # the fence parser stop at the first closing ``` block.
            params["skip_execution_instructions"] = True
            params["conversation_title_plain_stream"] = True

        # Set some params directly on LiteLLM
        if self.max_budget:
            litellm.max_budget = self.max_budget
        if self.interpreter.verbose:
            litellm.set_verbose = True

        if (
            self.supports_functions
            and not auxiliary_title_request
            and not plain_text_request
        ):
            yield from run_tool_calling_llm(self, params)
        else:
            yield from run_text_llm(self, params)
        return True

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

    def load(self, auxiliary_title_request=False, announce=True):
        if self._is_loaded:
            return True

        if self.model.startswith("ollama/") and not ":" in self.model:
            self.model = self.model + ":latest"

        loading_model = self.model
        self._is_loaded = True
        previous_context_window = self.context_window
        previous_max_tokens = self.max_tokens
        discovered_context_window = None
        discovered_max_tokens = None
        fallback_context_window = None
        fallback_max_output_tokens = None

        try:
            if self.model.startswith("ollama/"):
                model_name = self.model.replace("ollama/", "")
                api_base = getattr(self, "api_base", None) or os.getenv(
                    "OLLAMA_HOST", "http://localhost:11434"
                )
                names = []
                metadata_deadline = (
                    time.monotonic() + OLLAMA_TITLE_METADATA_TIMEOUT
                    if auxiliary_title_request
                    else None
                )

                def remaining_metadata_timeout():
                    if metadata_deadline is None:
                        return None
                    remaining = metadata_deadline - time.monotonic()
                    if remaining <= 0:
                        raise requests.Timeout(
                            "Ollama metadata requests exceeded "
                            f"{OLLAMA_TITLE_METADATA_TIMEOUT} seconds"
                        )
                    return remaining

                def read_metadata_json(response):
                    if not isinstance(response, requests.Response):
                        return response.json()
                    try:
                        chunks = []
                        for chunk in response.iter_content(chunk_size=8192):
                            remaining_metadata_timeout()
                            chunks.append(chunk)
                        return json.loads(
                            b"".join(chunks).decode(
                                response.encoding or "utf-8"
                            )
                        )
                    finally:
                        response.close()

                try:
                    # List out all downloaded ollama models. Will fail if ollama isn't installed

                    def fetch_tags():
                        response = requests.get(
                            f"{api_base}/api/tags",
                            timeout=remaining_metadata_timeout(),
                            stream=True,
                        )
                        if not response.ok:
                            if isinstance(response, requests.Response):
                                response.close()
                            return response, None
                        data = read_metadata_json(response)
                        return response, data

                    response, data = _run_with_metadata_deadline(
                        fetch_tags,
                        remaining_metadata_timeout(),
                        endpoint_key=api_base if auxiliary_title_request else None,
                    )
                    if data is not None:
                        names = [
                            model["name"]
                            for model in data["models"]
                            if "name" in model and model["name"]
                        ]

                except Exception as e:
                    if self.model == loading_model:
                        self._is_loaded = False
                    if auxiliary_title_request:
                        # A title request is best-effort: propagate the timeout
                        # so the caller returns the existing filename, without
                        # terminating the interactive session.
                        raise
                    if isinstance(e, _OllamaMetadataContention):
                        # A previous title probe's worker may still be blocked
                        # on this endpoint. It is transient load contention, not
                        # a missing Ollama install; let a later turn retry.
                        return False
                    print(str(e))
                    self.interpreter.display_message(
                        f"> Ollama not found\n\nPlease download Ollama from [ollama.com](https://ollama.com/) to use `{model_name}`.\n"
                    )
                    exit()

                # A title request must not provision/download a model as a
                # side effect. Only an interactive model load may pull it.
                if model_name not in names and auxiliary_title_request:
                    if self.model == loading_model:
                        self._is_loaded = False
                    return False

                # Download model if not already installed
                if model_name not in names:
                    if announce:
                        self.interpreter.display_message(
                            f"\nDownloading {model_name}...\n"
                        )
                    requests.post(
                        f"{api_base}/api/pull",
                        json={"name": model_name},
                    )

                # Get context window if not set
                if self.model != loading_model:
                    return False
                if self.context_window == None:

                    def fetch_show():
                        response = requests.post(
                            f"{api_base}/api/show",
                            json={"name": model_name},
                            timeout=remaining_metadata_timeout(),
                            stream=True,
                        )
                        return response, read_metadata_json(response)

                    response, show_data = _run_with_metadata_deadline(
                        fetch_show,
                        remaining_metadata_timeout(),
                        endpoint_key=api_base if auxiliary_title_request else None,
                    )
                    if self.model != loading_model:
                        return False
                    model_info = show_data.get("model_info", {})
                    context_length = None
                    for key in model_info:
                        if "context_length" in key:
                            context_length = model_info[key]
                            break
                    if context_length is not None:
                        discovered_context_window = context_length
                effective_context_window = (
                    self.context_window
                    if self.context_window is not None
                    else discovered_context_window
                )
                if self.max_tokens == None and effective_context_window is not None:
                    discovered_max_tokens = int(effective_context_window * 0.2)

                # Send a ping, which will actually load the model
                model_name = model_name.replace(":latest", "")
                if announce:
                    print(f"Loading {model_name}...\n")

                if self.model != loading_model:
                    return False
                loading_limits_token = _OLLAMA_LOADING_LIMITS.set(
                    (
                        loading_model,
                        discovered_context_window,
                        discovered_max_tokens,
                    )
                )
                try:
                    dispatched = self.interpreter.computer.ai._warm_up_ollama(
                        auxiliary_title_request=auxiliary_title_request
                    )
                except BaseException:
                    if self.model == loading_model:
                        self._is_loaded = False
                    raise
                finally:
                    _OLLAMA_LOADING_LIMITS.reset(loading_limits_token)
                if self.model != loading_model:
                    return False
                if dispatched is False:
                    # The warm-up request was skipped (for example, the
                    # one-token prompt budget was zero). The model is not
                    # loaded yet, so a later call can retry after the context
                    # window is corrected.
                    self._is_loaded = False
                    return False

                if announce:
                    self.interpreter.display_message("*Model loaded.*\n")

            # Validate LLM should be moved here!!

            if (
                self.context_window == None
                and discovered_context_window is None
            ):
                try:
                    model_info = litellm.get_model_info(model=self.model)
                    fallback_context_window = model_info["max_input_tokens"]
                    if self.max_tokens == None:
                        fallback_max_output_tokens = model_info[
                            "max_output_tokens"
                        ]
                except Exception:
                    pass
        except BaseException:
            if self.model == loading_model:
                self._is_loaded = False
            raise
        if self.model != loading_model:
            return False
        if (
            discovered_context_window is not None
            and self.context_window is previous_context_window
        ):
            self.context_window = discovered_context_window
        if (
            fallback_context_window is not None
            and self.context_window is previous_context_window
        ):
            self.context_window = fallback_context_window
        if (
            discovered_max_tokens is not None
            and self.max_tokens is previous_max_tokens
        ):
            effective_context_window = (
                self.context_window
                if self.context_window is not None
                else discovered_context_window
            )
            if effective_context_window is not None:
                self.max_tokens = int(effective_context_window * 0.2)
        if (
            fallback_max_output_tokens is not None
            and self.max_tokens is previous_max_tokens
        ):
            effective_context_window = (
                self.context_window
                if self.context_window is not None
                else fallback_context_window
            )
            if effective_context_window is not None:
                self.max_tokens = min(
                    int(effective_context_window * 0.2),
                    fallback_max_output_tokens,
                )
        return True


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


def fixed_litellm_completions(**params):
    """
    Just uses a dummy API key, since we use litellm without an API key sometimes.
    Hopefully they will fix this!
    """

    # Not a LiteLLM kwarg: an auxiliary request sets it so that Ctrl-C aborts
    # only that request instead of ending the whole session.
    preserve_keyboard_interrupt = params.pop("preserve_keyboard_interrupt", False)
    suppress_dummy_key_notice = params.pop("suppress_dummy_key_notice", False)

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
            if preserve_keyboard_interrupt:
                raise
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
                notice = "LiteLLM requires an API key. Trying again with a dummy API key. In the future, if this fixes it, please set a dummy API key to prevent this message. (e.g `interpreter --api_key x` or `self.api_key = 'x'`)"
                if suppress_dummy_key_notice:
                    logger.debug(notice)
                else:
                    print(notice)
                # So, let's try one more time with a dummy API key:
                params["api_key"] = "x"
            if attempt == 1:
                # Try turning up the temperature?
                params["temperature"] = params.get("temperature", 0.0) + 0.1

    if first_error is not None:
        raise first_error  # If all attempts fail, raise the first error
