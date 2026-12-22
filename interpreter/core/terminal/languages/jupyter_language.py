"""
This is NOT jupyter language, this is just python.
Gotta split this out, generalize it, and move all the python additions to python.py, which imports this
"""

import ast
import hashlib
import logging
import os
import queue
import re
import sys
import threading
import time
import traceback

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

from ..base_language import BaseLanguage
from ...utils.lazy_import import lazy_import

# Deferred so starting a kernel does not import litellm; it is only needed when
# the kernel asks OI to run an auxiliary completion.
litellm = lazy_import("litellm", optional=False)

DEBUG_MODE = False


def _build_introspect_install_code():
    """Return kernel code installing the bare `introspect` global.

    Loads interpreter/core/utils/introspect.py by absolute path (NOT
    `import interpreter`, whose package __init__ constructs OpenInterpreter
    and would slow every kernel boot). Returns None when the file is
    missing so the caller can warn instead of failing the boot.
    """
    path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ),
        "utils",
        "introspect.py",
    )
    if not os.path.exists(path):
        return None
    return (
        "import importlib.util as _oi_u\n"
        "_oi_s = _oi_u.spec_from_file_location('_oi_introspect', %r)\n"
        "_oi_m = _oi_u.module_from_spec(_oi_s)\n"
        "_oi_s.loader.exec_module(_oi_m)\n"
        "introspect = _oi_m.introspect\n"
        "del _oi_u, _oi_s, _oi_m" % path
    )

# When running from an executable, ipykernel calls itself infinitely
# This is a workaround to detect it and launch it manually
if "ipykernel_launcher" in sys.argv:
    if sys.path[0] == "":
        del sys.path[0]

    from ipykernel import kernelapp as app

    app.launch_new_instance()
    sys.exit(0)


# The kernel is a loopback TCP connection with per-connection HMAC signing; the
# "without encryption" warning is about local eavesdropping, which needs the
# same user's connection file. Keep ERROR so real kernel errors still show.
_QUIET_KERNEL_ARGUMENTS = ["--log-level=ERROR"]


def _display_data_chunk(data):
    """Map a display_data/execute_result data dict onto one output chunk.

    Every representation leaves a record: unknown types report themselves
    instead of vanishing, so dropped output never looks like no output.
    """
    if "image/png" in data:
        return {
            "type": "image",
            "format": "base64.png",
            "content": data["image/png"],
        }
    elif "image/jpeg" in data:
        return {
            "type": "image",
            "format": "base64.jpeg",
            "content": data["image/jpeg"],
        }
    elif "text/html" in data:
        return {
            "type": "code",
            "format": "html",
            "content": data["text/html"],
        }
    elif "text/plain" in data:
        return {
            "type": "console",
            "format": "output",
            "content": data["text/plain"],
        }
    elif "application/javascript" in data:
        return {
            "type": "code",
            "format": "javascript",
            "content": data["application/javascript"],
        }
    return {
        "type": "console",
        "format": "output",
        "content": (
            "(unrendered " + ", ".join(data) + " output)"
            if data
            else "(unrendered empty output)"
        ),
    }


class JupyterLanguage(BaseLanguage):
    file_extension = "py"
    name = "python"

    # Defaults for instances created without __init__ (e.g. in tests that skip
    # kernel startup). __init__ overrides them.
    interpreter = None
    # msg_id of the execute_request currently being listened for, and a counter
    # that fences a lingering listener off once a newer request starts: a
    # listener only consumes the channel while its generation is current, so one
    # left over from an abandoned run exits instead of stealing a newer run's
    # messages. Class-level so a freshly built language is in a known state.
    _execution_id = None
    _listener_generation = 0

    imported_modules = set()
    function_fingerprints = {}
    variable_fingerprints = {}

    def _start_kernel(self):
        """Start the kernel, keeping Ctrl+C away from it on Windows and muting its TCP warning."""
        if sys.platform == "win32":
            # On Windows, Ctrl+C is delivered to every process attached to the
            # console, including the kernel subprocess. An idle kernel then
            # dies with "IndexError: pop from an empty deque" in its asyncio
            # loop (tornado), printing a traceback on exit. Put the kernel in
            # its own process group (CREATE_NEW_PROCESS_GROUP) so it never
            # sees the console Ctrl+C.
            # NOTE: do NOT use independent=True for this: it also drops the
            # JPY_PARENT_PID handle, and a kernel with no parent handle
            # prints the scary "ipython kernel entry point, Ctrl-C will not
            # work" NOTE at startup and would outlive a dead parent.
            # Passing creationflags explicitly keeps parent-handle + interrupt
            # event wiring intact. Interrupts still work: jupyter_client
            # interrupts via JPY_INTERRUPT_EVENT, not console events.
            try:
                from _winapi import CREATE_NEW_PROCESS_GROUP
            except ImportError:  # pragma: no cover - win32 fallback
                try:
                    from _subprocess import CREATE_NEW_PROCESS_GROUP  # type: ignore[no-redef]
                except ImportError:
                    CREATE_NEW_PROCESS_GROUP = 0x00000200
            try:
                self.km.start_kernel(
                    creationflags=CREATE_NEW_PROCESS_GROUP,
                    extra_arguments=_QUIET_KERNEL_ARGUMENTS,
                )
            except TypeError:
                # jupyter_client too old to forward Popen kwargs — fall back
                # to a shared process group (original behavior).
                self.km.start_kernel()
        else:
            self.km.start_kernel(extra_arguments=_QUIET_KERNEL_ARGUMENTS)

    def __init__(self, interpreter):
        self.interpreter = interpreter


        # Imported here rather than at module scope: importing jupyter_client
        # costs ~169 ms, and the Interpreter constructs its Terminal (and so
        # imports every language module) without starting any kernel. A kernel
        # is the first thing that needs it.
        from jupyter_client import KernelManager

        self.km = KernelManager(kernel_name="python3")
        self._start_kernel()
        self.kc = self.km.client()
        self.kc.start_channels()
        while not self.kc.is_alive():
            time.sleep(0.1)
        time.sleep(0.5)

        self.listener_thread = None
        self.finish_flag = False

        # Modules known to be bound in the kernel's user namespace. Populated
        # from each block's imports and refreshed from the REPL-state line the
        # kernel reports after every run, so redundant top-level `import X`
        # lines can be stripped before execution.
        self.imported_modules = set()

        # Fingerprints of top-level user definitions already bound in the
        # kernel, refreshed wholesale from the hidden `##oi_fp##` marker after
        # every run. Functions are keyed by their normalized-source fingerprint,
        # scalar variables by their repr fingerprint — so a redundant identical
        # `def f` / `x = 5` can be stripped before execution.
        self.function_fingerprints = {}
        self.variable_fingerprints = {}

        # Use Inline by default for broad compatibility. Users can opt into a GUI backend
        # (e.g. TkAgg/QtAgg) by setting INTERPRETER_MPL_BACKEND or MPLBACKEND.
        # INTERPRETER_MPL_BACKEND takes precedence so Open Interpreter can control behavior.
        configured_backend = os.environ.get("INTERPRETER_MPL_BACKEND", "").strip()
        backend_source = "INTERPRETER_MPL_BACKEND"
        if not configured_backend:
            configured_backend = os.environ.get("MPLBACKEND", "").strip()
            backend_source = "MPLBACKEND"

        if configured_backend:
            code = f"""
import matplotlib
matplotlib.use({configured_backend!r})
import matplotlib.pyplot as plt
_oi_mpl_backend_hint_shown = False
_oi_mpl_original_show = plt.show
def _oi_mpl_show_with_hint(*args, **kwargs):
    global _oi_mpl_backend_hint_shown
    if not _oi_mpl_backend_hint_shown:
        print("Matplotlib backend set by {backend_source}={configured_backend!r}.")
        _oi_mpl_backend_hint_shown = True
    # GUI backends (e.g. TkAgg) can block the OI loop on show(); default to
    # non-blocking so users can interact with the figure while code execution continues.
    kwargs.setdefault("block", False)
    return _oi_mpl_original_show(*args, **kwargs)
plt.show = _oi_mpl_show_with_hint
""".strip()
        else:
            code = """
%matplotlib inline
import matplotlib.pyplot as plt
_oi_mpl_backend_hint_shown = False
_oi_mpl_original_show = plt.show
def _oi_mpl_show_with_hint(*args, **kwargs):
    global _oi_mpl_backend_hint_shown
    if not _oi_mpl_backend_hint_shown:
        print("Matplotlib backend not set; defaulting to inline. Set INTERPRETER_MPL_BACKEND=TkAgg (or MPLBACKEND=TkAgg) for interactive GUI plots (pan/zoom).")
        _oi_mpl_backend_hint_shown = True
    return _oi_mpl_original_show(*args, **kwargs)
plt.show = _oi_mpl_show_with_hint
""".strip()

        for _ in self.run(code):
            pass

        # Configure IPython display formatter to prefer markdown or plain text
        # so that pandas doesn't output dataframes as HTML tables (which are
        # then themselves executed).
        ipython_config = """
from IPython import get_ipython
ip = get_ipython()
ip.display_formatter.active_types = ['text/markdown', 'text/plain']
""".strip()

        for _ in self.run(ipython_config):
            pass

        # Install the bare `introspect` global so the model lists an
        # object's real methods/signatures before calling them, instead of
        # guessing names. Unconditional (NOT via the lazy toolbox gate,
        # which only fires when code mentions toolbox/ai2) so it never
        # NameErrors on first use. Survives reset: terminate() drops the
        # language instance, and the next run rebuilds it through __init__.
        _oi_introspect_code = _build_introspect_install_code()
        if _oi_introspect_code is None:
            logging.warning("introspect.py not found; `introspect` unavailable")
        else:
            for _ in self.run(_oi_introspect_code):
                pass

        # DISABLED because it doesn't work??
        # Disable color outputs in the terminal, which don't look good in OI and aren't useful
        # code = """
        # from IPython.core.getipython import get_ipython
        # get_ipython().colors = 'NoColor'
        # """
        # self.run(code)

    def terminate(self):
        # Idempotent, exception-safe shutdown. Ctrl+C (or a second Ctrl+C,
        # or an already-dead kernel) must never produce a traceback here.
        # `now=True` kills the process instead of waiting on a graceful
        # ZMQ shutdown round-trip that can hang when the kernel already died
        # from a console Ctrl event.
        try:
            kc = getattr(self, "kc", None)
            if kc is not None:
                try:
                    kc.stop_channels()
                except Exception:
                    pass
        finally:
            km = getattr(self, "km", None)
            if km is not None:
                try:
                    if getattr(km, "has_kernel", False):
                        try:
                            km.shutdown_kernel(now=True)
                        except Exception:
                            try:
                                km.kill_kernel()
                            except Exception:
                                pass
                except Exception:
                    pass

    def _kernel_is_alive(self):
        """Whether the kernel process is still running.

        Client channels can stay open after the process exits, so checking
        `kc.is_alive()` is not enough: `os._exit(0)` leaves them open and the
        run waits forever for an idle message that cannot arrive.
        """
        km = getattr(self, "km", None)
        if km is None:
            return True
        try:
            return bool(km.is_alive())
        except Exception:
            return True

    def _ensure_kernel(self):
        """Recreate the kernel after a hard exit, with OI's setup applied.

        Re-running __init__ is deliberate: a bare restart would leave the new
        kernel without the matplotlib backend, the display formatter, or the
        `introspect` global, and the model depends on all three.
        """
        if self._kernel_is_alive():
            return
        self.finish_flag = True
        try:
            if getattr(self, "kc", None):
                self.kc.stop_channels()
        except Exception:
            pass
        try:
            self.km.shutdown_kernel(now=True)
        except Exception:
            pass
        self.__init__(self.interpreter)

    def run(self, code, execution_token=None):
        rejected = getattr(self, "_rejected_execution_tokens", None)
        if rejected is None:
            rejected = self._rejected_execution_tokens = set()

        def mark_rejected():
            rejected.add(execution_token)

        try:
            blocking = _blocking_input_call(code)
        except BaseException:
            mark_rejected()
            raise
        if blocking:
            mark_rejected()
            yield {
                "type": "console",
                "format": "output",
                "content": _BLOCKING_INPUT_MESSAGE.format(name=blocking),
            }
            return

        try:
            self._ensure_kernel()
        except BaseException:
            mark_rejected()
            raise
        if not self._kernel_is_alive():
            mark_rejected()
            yield {
                "type": "console",
                "format": "output",
                "content": "The Python kernel could not be restarted.",
            }
            return
        deadline = time.time() + 10
        while not self.kc.is_alive() and time.time() < deadline:
            time.sleep(0.1)

        self.last_output_time = time.time()
        self.last_output_message_time = time.time()

        ################################################################
        ### OFFICIAL OPEN INTERPRETER GOVERNMENT ISSUE SKILL LIBRARY ###
        ################################################################

        # try:
        #     functions = string_to_python(code)
        # except:
        #     # Non blocking
        #     functions = {}

        # if self.toolbox.save_skills and functions:
        #     skill_library_path = self.toolbox.skills.path

        #     if not os.path.exists(skill_library_path):
        #         os.makedirs(skill_library_path)

        #     for filename, function_code in functions.items():
        #         with open(f"{skill_library_path}/{filename}.py", "w") as file:
        #             file.write(function_code)

        self.finish_flag = False
        try:
            try:
                preprocessed_code = self.preprocess_code(code)
            except:
                # Any errors produced here are our fault.
                # Also, for python, you don't need them! It's just for active_line and stuff. Just looks pretty.
                preprocessed_code = code
            message_queue = queue.Queue()
            self._execute_code(preprocessed_code, message_queue)
            for output in self._capture_output(message_queue):
                self._maybe_update_imported_modules(output)
                yield output

            if (
                getattr(self, "kc", None)
                and self.kc.is_alive()
                and self._kernel_is_alive()
            ):
                for output in self._get_active_state():
                    self._maybe_update_imported_modules(output)
                    yield output
        except GeneratorExit:
            raise  # gotta pass this up!
        except KeyboardInterrupt:
            # Properly handle KeyboardInterrupt: interrupt kernel, clear queue, set finish flag
            self.finish_flag = True
            try:
                self.km.interrupt_kernel()
            except:
                pass
            # Clear any remaining messages from the queue to prevent output sync issues
            while not message_queue.empty():
                try:
                    message_queue.get_nowait()
                except queue.Empty:
                    break
            yield {"type": "console", "format": "output", "content": "KeyboardInterrupt\n"}
        except:
            content = traceback.format_exc()
            yield {"type": "console", "format": "output", "content": content}

    def _execute_code(self, code, message_queue):
        # An earlier run's listener may still be alive if its generator was
        # abandoned before it exited. It reads the same iopub channel, so
        # stop and join it first — otherwise it would steal this run's
        # messages and could set finish_flag on this run's idle status.
        previous_listener = getattr(self, "listener_thread", None)
        if previous_listener is not None and previous_listener.is_alive():
            # Only clear the flag if this stop signal is ours: a caller may
            # have set finish_flag to request an interrupt, and that request
            # must still be honored by the new listener.
            already_stopping = getattr(self, "finish_flag", False)
            self.finish_flag = True
            previous_listener.join(timeout=5)
            if previous_listener.is_alive():
                # Still stuck (e.g. inside the input-patience model call,
                # which only notices the flag once it returns). Keep the stop
                # signal set and give it more time — sending the next request
                # now would let it consume this run's messages from the
                # shared channel. Bounded so one stuck thread cannot hang
                # new runs forever; the generation check below keeps any
                # overlap from corrupting the new run.
                for _ in range(5):
                    previous_listener.join(timeout=5)
                    if not previous_listener.is_alive():
                        break
            if not already_stopping:
                self.finish_flag = False

        # Every request gets a generation number. A listener only consumes
        # the channel while its generation is current; once a newer request
        # starts, a lingering listener exits instead of stealing messages.
        generation = getattr(self, "_listener_generation", 0) + 1
        self._listener_generation = generation

        # Send the request first so its message id is known before anything
        # listens. Every iopub message carries the id of the request that
        # caused it in parent_header, which is the only way to tell this
        # execution's output from an earlier one's.
        execution_id = self.kc.execute(code)
        self._execution_id = execution_id

        def iopub_message_listener(execution_id=execution_id, generation=generation):
            # Bound as defaults so this listener always filters against the
            # request id from its own execute call, even if a later run
            # overwrites self._execution_id.
            max_retries = 100
            while True:
                if generation != self._listener_generation:
                    # A newer request started: stop consuming the channel so
                    # the current listener gets this run's messages.
                    return
                # A hard exit (os._exit, OOM, segfault) closes the channels
                # without sending idle; stop waiting and report it.
                if not self._kernel_is_alive():
                    message_queue.put(
                        {
                            "type": "console",
                            "format": "output",
                            "content": "The Python kernel exited. It will restart on the next run.",
                        }
                    )
                    self.finish_flag = True

                    return
                # If self.finish_flag = True, and we didn't set it (we do below), we need to stop. That's our "stop"
                if self.finish_flag == True:
                    if DEBUG_MODE:
                        print("interrupting kernel!!!!!")
                    self.km.interrupt_kernel()
                    return
                # For async usage
                if (
                    hasattr(self.interpreter, "stop_event")
                    and self.interpreter.stop_event.is_set()
                ):
                    self.km.interrupt_kernel()
                    self.finish_flag = True
                    return
                try:
                    input_patience = int(
                        os.environ.get("INTERPRETER_TERMINAL_INPUT_PATIENCE", 15)
                    )
                    if (
                        time.time() - self.last_output_time > input_patience
                        and time.time() - self.last_output_message_time > input_patience
                    ):
                        self.last_output_message_time = time.time()

                        try:
                            self._maybe_send_input()
                        except Exception:
                            # The input check is a best-effort side-channel LLM
                            # call. It must never break kernel polling — e.g.
                            # a long conversation can exceed the provider's
                            # input limit. Just assume no input is needed.
                            if DEBUG_MODE:
                                print(
                                    "Input check failed, skipping:",
                                    traceback.format_exc(),
                                )

                    msg = self.kc.iopub_channel.get_msg(timeout=0.05)
                except queue.Empty:
                    continue
                except Exception as e:
                    max_retries -= 1
                    if max_retries < 0:
                        self.finish_flag = True
                        raise
                    print("Jupyter error, retrying:", str(e))
                    continue

                # An earlier execution's messages can still be in the channel:
                # interrupt_kernel() returns before the kernel has finished
                # emitting, and stop() abandons the listener without draining.
                # parent_header names the request that produced this message,
                # so anything that is not this execution's is skipped — before
                # last_output_time, so stale traffic cannot pass for activity.
                parent_id = (msg.get("parent_header") or {}).get("msg_id")
                if parent_id and parent_id != execution_id:
                    continue

                self.last_output_time = time.time()

                if DEBUG_MODE:
                    print("-----------" * 10)
                    print("Message received:", msg["content"])
                    print("-----------" * 10)

                if (
                    msg["header"]["msg_type"] == "status"
                    and msg["content"]["execution_state"] == "idle"
                ):
                    # Set finish_flag and return when the kernel becomes idle
                    if DEBUG_MODE:
                        print("from thread: kernel is idle")
                    self.finish_flag = True
                    return

                content = msg["content"]

                if msg["msg_type"] == "stream":
                    line, active_line = self.detect_active_line(content["text"])
                    active_line_enabled = (
                        os.environ.get("INTERPRETER_ACTIVE_LINE_DETECTION", "True").lower()
                        == "true"
                    )
                    if active_line and active_line_enabled:
                        message_queue.put(
                            {
                                "type": "console",
                                "format": "active_line",
                                "content": active_line,
                            }
                        )
                    message_queue.put(
                        {"type": "console", "format": "output", "content": line}
                    )
                elif msg["msg_type"] == "error":
                    ename = content.get("ename", "")
                    content = "\n".join(content["traceback"])
                    # Remove color codes
                    ansi_escape = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")
                    content = ansi_escape.sub("", content)
                    if ename in ("AttributeError", "NameError"):
                        content += (
                            "\n\nHint: if you guessed an attribute or method "
                            "name, call introspect(<object>, '<keyword>') "
                            "first to list the object's real methods and "
                            "signatures, then use exactly what it shows."
                        )
                    message_queue.put(
                        {
                            "type": "console",
                            "format": "output",
                            "content": content,
                        }
                    )
                elif msg["msg_type"] in ["display_data", "execute_result"]:
                    message_queue.put(_display_data_chunk(content["data"]))

        self.listener_thread = threading.Thread(target=iopub_message_listener)
        # self.listener_thread.daemon = True
        self.listener_thread.start()

        if DEBUG_MODE:
            print(
                "thread is on:", self.listener_thread.is_alive(), self.listener_thread
            )

    def _maybe_send_input(self):
        """Ask the LLM whether a long-running program needs stdin, and send it.

        Best-effort side channel: callers must catch all exceptions. The
        conversation is summarized (never sent whole) so image payloads and
        long histories can't blow past the provider's input limit.
        """
        parts = []
        for m in (self.interpreter.messages or [])[-10:]:
            role = m.get("role", "?")
            if m.get("type") == "image":
                parts.append(f"[{role}: <image omitted>]")
                continue
            content = m.get("content", "")
            if not isinstance(content, str):
                content = str(content)
            if len(content) > 1000:
                content = content[:1000] + "…"
            parts.append(f"[{role}: {content}]")
        history = "\n".join(parts)[-8000:]

        text = (
            f"{history}\n\nThe program above has been running for over 15 seconds. "
            "It might require user input. Are there keystrokes that the user "
            "should type in, to proceed after the last command?"
        )
        # A brief pause may just be a slow command; a very long one may be stuck.
        stall_seconds = time.time() - self.last_output_time
        if stall_seconds > 500:
            text += (
                " If you think the process is frozen, or that the user wasn't "
                f"expecting it to run for this long (it has been {stall_seconds} "
                "seconds since last output) then say <input>CTRL-C</input>."
            )

        messages = [
            {
                "role": "system",
                "type": "message",
                "content": "You are an expert programming assistant. You will help the user determine if they should enter input into the terminal, per the user's requests. If you think the user would want you to type something into stdin, enclose it in <input></input> XML tags, like <input>y</input> to type 'y'.",
            },
            {"role": "user", "type": "message", "content": text},
        ]
        # Side channels bypass llm.run(), so they must ask the route for the wire
        # facts rather than reuse self.model: prefixes like opencode_go/ and
        # dashscope-intl/ are OI route names that LiteLLM cannot resolve alone
        # (it has no provider for them, or knows the model under another
        # spelling), and the endpoint/key below belong to that route.
        params = {
            "messages": messages,
            "model": self.interpreter.llm.wire_model_name(),
            "stream": True,
            "temperature": 0,
        }
        wire_provider = self.interpreter.llm.wire_provider()
        if wire_provider:
            params["custom_llm_provider"] = wire_provider
        if self.interpreter.llm.api_key:
            params["api_key"] = self.interpreter.llm.api_key
        if self.interpreter.llm.api_base:
            params["api_base"] = self.interpreter.llm.api_base
        if self.interpreter.llm.api_version:
            params["api_version"] = self.interpreter.llm.api_version
        headers = self.interpreter.llm.request_headers()
        if headers:
            params["extra_headers"] = headers

        response = ""
        for chunk in litellm.completion(**params):
            content = chunk.choices[0].delta.content
            if type(content) == str:
                response += content

        # Parse the response for input tags
        input_match = re.search(r"<input>(.*?)</input>", response)
        if input_match:
            user_input = input_match.group(1)
            # Stop the listener once input has been handled: the listener's next
            # pass sees finish_flag, interrupts the kernel and returns.
            self.finish_flag = True
            # CTRL-C is a signal, not text: never type it into the process.
            if user_input.upper() != "CTRL-C":
                self.kc.input(user_input)


    def detect_active_line(self, line):
        if "##active_line" in line:
            # Split the line by "##active_line" and grab the last element
            last_active_line = line.split("##active_line")[-1]
            # Split the last active line by "##" and grab the first element
            try:
                active_line = int(last_active_line.split("##")[0])
            except:
                active_line = 0
            # Remove all ##active_line{number}##\n
            line = re.sub(r"##active_line\d+##\n", "", line)
            return line, active_line
        return line, None

    def _capture_output(self, message_queue):
        while True:
            time.sleep(0.1)

            # For async usage
            if (
                hasattr(self.interpreter, "stop_event")
                and self.interpreter.stop_event.is_set()
            ):
                self.finish_flag = True
                break

            if self.listener_thread:
                try:
                    output = message_queue.get(timeout=0.1)
                    if DEBUG_MODE:
                        print(output)
                    yield output

                except queue.Empty:
                    if self.finish_flag:
                        time.sleep(0.1)

                        try:
                            output = message_queue.get(timeout=0.1)
                            if DEBUG_MODE:
                                print(output)
                            yield output
                        except queue.Empty:
                            if DEBUG_MODE:
                                print("we're done")
                            break
                    elif not self._kernel_is_alive():
                        while not message_queue.empty():
                            yield message_queue.get()
                        self.finish_flag = True
                        break
                    elif (
                        self.listener_thread is not None
                        and not self.listener_thread.is_alive()
                        and message_queue.empty()
                    ):
                        # The listener died without setting finish_flag; the
                        # run must not wait forever for output that cannot come.
                        self.finish_flag = True
                        break
                except KeyboardInterrupt:
                    # Handle KeyboardInterrupt during output capture
                    self.finish_flag = True
                    # Clear any remaining messages to prevent sync issues
                    while not message_queue.empty():
                        try:
                            message_queue.get_nowait()
                        except queue.Empty:
                            break
                    break

    def take_rejected_execution(self, run_token=None):
        """Report and clear a refused token so Terminal can restore ownership."""
        rejected = getattr(self, "_rejected_execution_tokens", None)
        if rejected is None:
            return False
        matched = run_token in rejected
        rejected.discard(run_token)
        return matched

    def stop(self):
        self.finish_flag = True

    def _get_active_state(self):
        state_code = """
import types as __oi_types
import os as __oi_os
__oi_globals = globals()
__oi_cwd = __oi_os.getcwd()
__oi_exclude = ['In', 'Out', 'get_ipython', 'exit', 'quit', 'open', 'original_ps1', 'is_wsl', 'REPLHooks', 'get_last_command', 'PS1', 'ip', 'plt', 'introspect']
__oi_mods = []
__oi_funcs = []
__oi_vars = []

for __oi_k, __oi_v in list(__oi_globals.items()):
    if __oi_k.startswith('_') or __oi_k in __oi_exclude:
        continue
    if isinstance(__oi_v, __oi_types.ModuleType):
        __oi_mods.append(__oi_k)
    elif callable(__oi_v):
        __oi_funcs.append(__oi_k)
    else:
        __oi_vars.append(__oi_k)

__oi_parts = [f"CWD: {__oi_cwd}"]
if __oi_mods:
    __oi_parts.append(f"Already imported: {', '.join(__oi_mods)}")
if __oi_vars:
    __oi_parts.append(f"Variables: {', '.join(__oi_vars)}")
if __oi_funcs:
    __oi_parts.append(f"Functions/Classes: {', '.join(__oi_funcs)}")

# Fingerprint top-level user definitions so the client can strip a
# re-definition that is byte-for-byte identical (same normalized AST) to one
# already bound in the kernel. Functions/classes are fingerprinted from their
# source; scalar variables (immutables the client can literal_eval) from their
# repr. Anything un-fingerprintable is simply omitted — the client then never
# strips that name, which is the safe default. Caps bound the cost of running
# this after every cell.
import ast as __oi_ast
import inspect as __oi_inspect
import hashlib as __oi_hashlib
__oi_fp_parts = []
__oi_fn_n = 0
for __oi_k in __oi_funcs:
    if __oi_fn_n >= 50:
        break
    __oi_o = __oi_globals[__oi_k]
    try:
        __oi_src = __oi_inspect.getsource(__oi_o)
        if len(__oi_src) > 20000:
            continue
        # The executed code has `print('##active_lineN##')` markers injected by
        # the client's preprocessor; they must not be part of the fingerprint
        # (the client fingerprints the raw definition text).
        import re as __oi_re
        __oi_src = __oi_re.sub(
            r"^\\s*print\\('##active_line\\d+##'\\)\\s*$", "", __oi_src, flags=__oi_re.M
        )
        __oi_fp_parts.append(
            __oi_k + '=fn:' + __oi_hashlib.sha1(
                __oi_ast.dump(__oi_ast.parse(__oi_src).body[0]).encode()
            ).hexdigest()
        )
        __oi_fn_n += 1
    except Exception:
        pass
__oi_var_n = 0
for __oi_k in __oi_vars:
    if __oi_var_n >= 50:
        break
    __oi_v = __oi_globals[__oi_k]
    if not (__oi_v is None or isinstance(__oi_v, (bool, int, float, complex, str, bytes))):
        continue
    __oi_r = repr(__oi_v)
    if len(__oi_r) > 200:
        continue
    __oi_fp_parts.append(
        __oi_k + '=var:' + __oi_hashlib.sha1(__oi_r.encode()).hexdigest()
    )
    __oi_var_n += 1
if __oi_fp_parts:
    print('##oi_fp##' + ','.join(__oi_fp_parts))

__oi_res = f"\\n[Python REPL State: {' | '.join(__oi_parts)}]"
print(__oi_res)
"""
        message_queue = queue.Queue()
        self.finish_flag = False
        self._execute_code(state_code.strip(), message_queue)

        # Buffer the state output until the kernel goes idle, then extract
        # the hidden fingerprint marker from the COMPLETE text. The marker
        # is one long line that can arrive split across stream messages (or
        # glued to other text) — line-anchored parsing of individual chunks
        # leaks raw marker text into visible output.
        buf = ""
        template = None
        for output in self._capture_output(message_queue):
            content = output.get("content")
            if (
                output.get("type") == "console"
                and output.get("format") == "output"
                and isinstance(content, str)
            ):
                buf += content
                template = {**output}
                continue
            yield output
        m = re.search(r"##oi_fp##([^\r\n]*)", buf)
        if m:
            self._update_fingerprints("##oi_fp##" + m.group(1))
        clean = re.sub(r"##oi_fp##[^\r\n]*", "", buf)
        for line in clean.split("\n"):
            if line:
                yield {
                    **(template or {"type": "console", "format": "output"}),
                    "content": line,
                }

    _STATE_MODULES_RE = re.compile(r"Already imported:\s*([^|\]]*)")

    def _update_fingerprints(self, marker):
        """Parse the hidden ``##oi_fp##`` marker into the tracked fingerprint dicts.

        The kernel emits one marker per run with ``name=fn:<sha1>`` (function
        source fingerprint) and ``name=var:<sha1>`` (scalar repr fingerprint)
        entries, comma-separated. Adopted wholesale each run so the client's
        view is authoritative and always matches the kernel's live namespace —
        e.g. a later cell that rebinds ``f = other`` updates f's fingerprint
        and a stale ``def f`` is no longer stripped.
        """
        fn_fps, var_fps = {}, {}
        for token in marker[len("##oi_fp##") :].split(","):
            name, _, value = token.partition("=")
            if not name or not value:
                continue
            if value.startswith("fn:"):
                fn_fps[name] = value[len("fn:") :]
            elif value.startswith("var:"):
                var_fps[name] = value[len("var:") :]
        self.function_fingerprints = fn_fps
        self.variable_fingerprints = var_fps

    def _maybe_update_imported_modules(self, output):
        """Refresh the tracked module set from the kernel's REPL-state line.

        The kernel reports exactly which modules are bound in its user
        namespace after every run, so when that line appears we adopt it
        wholesale — this corrects optimistic entries recorded from blocks that
        failed to execute (e.g. an `import sklearn` that raised).
        """
        if not isinstance(output, dict):
            return
        content = output.get("content")
        if not isinstance(content, str):
            return
        m = self._STATE_MODULES_RE.search(content)
        if not m:
            return
        modules = [name.strip() for name in m.group(1).split(",") if name.strip()]
        if modules:
            self.imported_modules = set(modules)

    def strip_boilerplate(self, code):
        """Return (stripped_code, notice) after removing redundant top-level boilerplate.

        Two passes:
        - ``strip_redundant_imports`` drops plain ``import X`` lines for
          allowlisted boilerplate modules the kernel reports as already bound.
          It deliberately does NOT learn new imports from the code it is
          handed: recording ``import time`` here would make a second
          ``strip_boilerplate`` call (e.g. from ``preprocess_code`` during the
          same execution) strip that import before it ever ran, breaking code
          that genuinely needs it. Only the kernel's authoritative REPL-state
          line drives ``imported_modules``.
        - ``strip_redundant_definitions_and_assignments`` drops top-level
          ``def``/``async def`` and scalar assignments (``x = 5``) that
          re-define, byte-for-byte identical, an object already bound in the
          kernel (matched by fingerprint). A redefinition with different code
          is always kept.
        """
        if not getattr(self.interpreter, "strip_redundant_code", True):
            return code, None
        stripped, removed = strip_redundant_imports(code, self.imported_modules)
        notices = []
        if removed:
            distinct = sorted(set(removed))[:4]
            label = "imports" if len(set(removed)) > 1 else "import"
            notices.append(
                f"Removed redundant {label} {', '.join(distinct)} (already imported)."
            )
        stripped, defs_removed, vars_removed = strip_redundant_definitions_and_assignments(
            stripped, self.function_fingerprints, self.variable_fingerprints
        )
        if defs_removed:
            distinct = sorted(set(defs_removed))[:4]
            label = "definitions of" if len(defs_removed) > 1 else "definition of"
            notices.append(
                f"Removed redundant {label} {', '.join(distinct)} (already defined identically)."
            )
        if vars_removed:
            distinct = sorted(set(vars_removed))[:4]
            label = "assignments to" if len(vars_removed) > 1 else "assignment to"
            notices.append(
                f"Removed redundant {label} {', '.join(distinct)} (already set to that value)."
            )
        if notices:
            return stripped, "; ".join(notices)
        return stripped, None

    def preprocess_code(self, code):
        code, _ = self.strip_boilerplate(code)
        return preprocess_python(code)


# Modules we're willing to drop a redundant top-level `import X` for. Only
# side-effect-free imports that LLMs habitually repeat at the top of every cell
# are listed. Deliberately NOT included: modules whose import has side effects
# (e.g. matplotlib picks a backend), and the near-universal aliased imports
# (`import numpy as np`, `import pandas as pd`, `import matplotlib.pyplot as plt`)
# — those have aliases/dots and are never stripped anyway. Stripping also
# requires the module to already be bound in the kernel, so a first import
# (with any real side effect) is never affected.
REMOVABLE_BOILERPLATE_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "re",
        "json",
        "time",
        "datetime",
        "random",
        "math",
        "subprocess",
        "glob",
        "shutil",
        "pathlib",
        "string",
        "typing",
        "tempfile",
        "uuid",
        "hashlib",
        "base64",
        "io",
        "csv",
        "statistics",
        "secrets",
        "pprint",
        "copy",
        "warnings",
        "platform",
        "textwrap",
        "collections",
        "functools",
        "itertools",
        "logging",
        "argparse",
        "heapq",
        "bisect",
        "decimal",
        "fractions",
        "operator",
        "queue",
        "threading",
        "struct",
        "zlib",
        "gzip",
        "pickle",
        "sqlite3",
        "socket",
        "requests",
    }
)


def strip_redundant_imports(code, imported_modules):
    """Drop top-level ``import X`` lines for boilerplate modules already bound.

    Only plain, single-line, column-0 imports without aliases or dotted names
    are considered (``import os``, ``import os, sys``), and only while they sit
    in the *leading* block — before the first executable statement (comments
    and blank lines may precede them). An ``import`` after any other statement
    is never stripped: it may re-bind a name that was assigned earlier (e.g.
    ``os = "string"`` followed by ``import os``) or be an intentional mid-cell
    import, so removing it could break the code. The module must also be in
    REMOVABLE_BOILERPLATE_IMPORTS: a deliberately tiny allowlist of
    side-effect-free stdlib modules that LLMs habitually re-import and that the
    kernel already binds at startup. Anything else — matplotlib and other
    imports with side effects, aliased/dotted/``from X import y`` lines, and
    indented function-scope imports — is always left alone.

    Returns ``(stripped_code, removed_module_names)`` so the caller can notify
    the user about what was dropped.
    """
    removed = []
    if not imported_modules:
        return code, removed
    kept_lines = []
    in_leading = True
    for line in code.splitlines():
        if line.strip() == "" or line.lstrip().startswith("#"):
            kept_lines.append(line)  # blank/comment — stay in the leading block
            continue
        if in_leading:
            m = re.match(r"^import\s+(.+)$", line)
            if m:
                names = [name.split("#")[0].strip() for name in m.group(1).split(",")]
                if not names or any(" as " in name or "." in name for name in names):
                    kept_lines.append(line)
                    continue
                if all(
                    name in imported_modules
                    and name in REMOVABLE_BOILERPLATE_IMPORTS
                    for name in names
                ):
                    removed.extend(names)  # redundant boilerplate — drop the line
                    continue
                kept_lines.append(line)
                continue
            if re.match(r"^from\s+\S+\s+import\s", line):
                kept_lines.append(line)  # never stripped, but still part of the leading block
                continue
            in_leading = False  # first executable statement ends the leading block
        kept_lines.append(line)
    return "\n".join(kept_lines), removed


def strip_redundant_definitions_and_assignments(code, function_fps, variable_fps):
    """Drop top-level definitions/scalar assignments already bound identically.

    Removes a top-level ``def``/``async def`` whose normalized source
    fingerprint matches one the kernel already binds to that name, and a
    single-name scalar assignment (``x = 5``, ``x = "abc"``, ``x = None``)
    whose repr fingerprint matches. The fingerprint match means the re-run is a
    no-op, so removing it cannot change behavior. A redefinition with different
    code always survives.

    Safety rules:
    - Only *top-level* statements are considered; anything inside a function/
      class/block is untouched.
    - A statement is stripped only if its name is not bound earlier in the
      cell (``def f`` then a *different* ``def f`` keeps both; ``x = 6`` then
      ``x = 5`` keeps both — stripping the second would change the result).
      Kept statements mark the names they bind (assigns, defs, imports,
      for/with targets, walrus, ``del``), so a later same-name candidate is
      conservatively kept.
    - Mutable objects, non-literal RHS (``2 + 3``, ``int("5")``, ``f(x)``) and
      anything the kernel couldn't fingerprint are never stripped (the kernel
      only fingerprints immutable scalars, so ``x = [1, 2]`` has no matching
      entry and is left alone — re-assigning a fresh list isn't a no-op).
    - The span of each removed statement is re-parsed after removal; if that
      produces invalid Python (e.g. a shared ``x = 5; y = 6`` line), the
      statement is kept. Compound statements never share a ``;`` line, so defs
      have no such seam.

    Returns ``(stripped_code, removed_function_names, removed_var_names)``.
    """
    removed_funcs, removed_vars = [], []
    if not function_fps and not variable_fps:
        return code, removed_funcs, removed_vars

    work = code
    bound = set()
    while True:
        try:
            tree = ast.parse(work)
        except SyntaxError:
            break  # magics / `!cmd` / incomplete code — never touch it
        if not tree.body:
            break
        for stmt in tree.body:
            span, kind = _redundant_span(stmt, work, function_fps, variable_fps, bound)
            if span is None:
                bound |= _bound_names(stmt)
                continue
            # Try the removal; re-parse to verify it doesn't break the cell.
            candidate = work[: span[0]] + work[span[1] :]
            try:
                ast.parse(candidate)
            except SyntaxError:
                bound |= _bound_names(stmt)  # unsafe — keep it, treat as bound
                continue
            work = candidate
            if kind == "fn":
                removed_funcs.append(stmt.name)
            else:
                removed_vars.append(stmt.targets[0].id)
            break  # offsets shifted — restart the walk on the new text
        else:
            break  # no candidate removals in this pass
    return work, removed_funcs, removed_vars


def _bound_names(stmt):
    """Names a top-level statement binds, for in-cell redundancy tracking.

    Conservative: anything assigned anywhere in the statement's subtree counts,
    even inside nested function bodies — over-marking only suppresses stripping,
    never causes a wrong strip.
    """
    names = set()
    for node in ast.walk(stmt):
        # `del x` uses Del ctx (not Store); either way the name's prior
        # binding no longer holds after the statement, so a later identical
        # reassign must be kept.
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names.add(stmt.name)
    elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
        for alias in stmt.names:
            names.add(alias.asname or alias.name.split(".")[0])
    return names


def _redundant_span(stmt, source, function_fps, variable_fps, bound):
    """Return (span, kind) if ``stmt`` is a redundant definition, else (None, None).

    ``span`` is (start_offset, end_offset) into ``source``. ``kind`` is "fn"
    for functions or "var" for scalar assignments.
    """
    start_line = stmt.lineno
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if stmt.name not in function_fps or stmt.name in bound:
            return None, None
        try:
            fp = _function_fingerprint(stmt)
        except Exception:
            return None, None
        if fp != function_fps[stmt.name]:
            return None, None
        if stmt.decorator_list:
            start_line = min(d.lineno for d in stmt.decorator_list)
        return _span_offsets(source, start_line, 0, stmt.end_lineno, stmt.end_col_offset), "fn"

    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(
        stmt.targets[0], ast.Name
    ):
        name = stmt.targets[0].id
        if name not in variable_fps or name in bound:
            return None, None
        try:
            value = ast.literal_eval(stmt.value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return None, None  # not a literal — can't be a no-op re-assign
        if _value_fingerprint(value) != variable_fps[name]:
            return None, None
        start, end = _span_offsets(
            source, stmt.lineno, stmt.col_offset, stmt.end_lineno, stmt.end_col_offset
        )
        # Only strip an assignment that occupies its own line. A shared line
        # (`x = 5; y = 6`) leaves a dangling `;` or a now-undefined sibling if
        # one target is removed, and re-parsing can't catch the semantics, so
        # require nothing non-whitespace before or after the span on its line.
        line_start = _span_offsets(source, stmt.lineno, 0, stmt.lineno, 0)[0]
        line_tail = source[end:].split("\n", 1)[0]
        if source[line_start:start].strip() or line_tail.strip():
            return None, None
        return (start, end), "var"

    return None, None


def _span_offsets(source, start_line, start_col, end_line, end_col):
    """Convert line/col positions to absolute string offsets."""
    offsets = [0]
    for line in source.split("\n"):
        offsets.append(offsets[-1] + len(line) + 1)  # +1 for the newline
    start = offsets[start_line - 1] + start_col
    end = offsets[end_line - 1] + end_col
    return start, end


def _function_fingerprint(stmt):
    """Normalized source fingerprint of a FunctionDef/AsyncFunctionDef node.

    Uses ``ast.dump`` of the node (structure only, no line numbers or
    formatting), matching the kernel's ``ast.dump(ast.parse(src).body[0])``.
    """
    return hashlib.sha1(ast.dump(stmt).encode()).hexdigest()


def _value_fingerprint(value):
    """Repr fingerprint of an immutable scalar, matching the kernel's ``var:`` entries."""
    return hashlib.sha1(repr(value).encode()).hexdigest()


def _blocking_input_call(code):
    """Name of the stdin-blocking builtin called in `code`, or None.

    input() in a kernel cell blocks on a read that nothing will ever satisfy:
    there is no terminal attached. The cell never returns, the end-of-execution
    marker is never emitted, and the turn hangs with the reader thread alive and
    waiting -- so Ctrl-C cannot break that either.

    Detected on the AST rather than by text match, so `input` used as a variable
    name, inside a comment, or as `.input()` on some other object is left alone.
    Code that does not parse passes through untouched: the kernel reports the
    syntax error itself, and adding a second complaint about it helps nobody.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in ("input", "raw_input"):
            return func.id
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "input"
            and isinstance(func.value, ast.Name)
            and func.value.id == "builtins"
        ):
            return "builtins.input"
    return None


_BLOCKING_INPUT_MESSAGE = (
    "This code calls {name}(), which reads from stdin. The kernel has no terminal "
    "attached, so the call blocks and this turn would never end.\n\n"
    "Ask the user in your reply instead, then wait for their next message."
)

def preprocess_python(code):
    """
    Add active line markers
    Wrap in a try except
    """

    code = code.strip()

    # Add print commands that tell us what the active line is
    # but don't do this if any line starts with ! or %
    if (
        not any(line.strip().startswith(("!", "%")) for line in code.split("\n"))
        and os.environ.get("INTERPRETER_ACTIVE_LINE_DETECTION", "True").lower()
        == "true"
    ):
        code = add_active_line_prints(code)

    # Wrap in a try except (DISABLED)
    # code = wrap_in_try_except(code)

    code = _drop_blank_lines_outside_strings(code)

    return code


def _lines_inside_multiline_strings(code):
    """1-based line numbers that fall inside a multi-line string literal.

    Uses the tokenizer rather than tracking triple quotes by hand, because a
    hand-rolled scan cannot tell a real delimiter from one inside a string
    (`"he said \"\"\""`) or from a `#` comment mentioning quotes.
    """
    import io
    import tokenize

    protected = set()
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type in (tokenize.STRING, getattr(tokenize, "FSTRING_START", -1)):
                if token.end[0] > token.start[0]:
                    protected.update(range(token.start[0], token.end[0] + 1))
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        # Unparseable code: fall back to the caller's naive handling rather than
        # guessing. It is about to fail in the kernel anyway.
        return None
    return protected


def _drop_blank_lines_outside_strings(code):
    """Remove blank lines, except where they are part of a string literal.

    Blank lines have to go: a blank line inside an indented block ends the
    block, so a cell like `class C:` followed by an empty line silently loses
    every method after it. But dropping *every* whitespace-only line also
    deletes blank lines inside triple-quoted strings, which silently rewrites
    the string's value -- a Python cell holding a file body, a SQL script or a
    text template produces different content than it was given, which is the
    same damage as a file being edited with its blank lines stripped.

    Only the lines the tokenizer reports as being inside a multi-line string
    are kept. Lines inside a single-line string cannot be blank, so they need no
    special handling.
    """
    protected = _lines_inside_multiline_strings(code)
    if protected is None:
        code_lines = code.split("\n")
        return "\n".join(c for c in code_lines if c.strip() != "")

    out = []
    for index, line in enumerate(code.split("\n"), start=1):
        if line.strip() == "" and index not in protected:
            continue
        out.append(line)
    return "\n".join(out)


def add_active_line_prints(code):
    """
    Add print statements indicating line numbers to a python string.
    """
    # Replace newlines and comments with pass statements, so the line numbers are accurate (ast will remove them otherwise)
    code_lines = code.split("\n")
    in_multiline_string = False
    for i in range(len(code_lines)):
        line = code_lines[i]
        if '"""' in line or "'''" in line:
            in_multiline_string = not in_multiline_string
        if not in_multiline_string and (line.strip().startswith("#") or line == ""):
            whitespace = len(line) - len(line.lstrip(" "))
            code_lines[i] = " " * whitespace + "pass"
    processed_code = "\n".join(code_lines)
    try:
        tree = ast.parse(processed_code)
    except:
        # If you can't parse the processed version, try the unprocessed version before giving up
        tree = ast.parse(code)
    transformer = AddLinePrints()
    new_tree = transformer.visit(tree)
    return ast.unparse(new_tree)


class AddLinePrints(ast.NodeTransformer):
    """
    Transformer to insert print statements indicating the line number
    before every executable line in the AST.
    """

    def insert_print_statement(self, line_number):
        """Inserts a print statement for a given line number."""
        return ast.Expr(
            value=ast.Call(
                func=ast.Name(id="print", ctx=ast.Load()),
                args=[ast.Constant(value=f"##active_line{line_number}##")],
                keywords=[],
            )
        )

    def process_body(self, body):
        """Processes a block of statements, adding print calls."""
        new_body = []

        # In case it's not iterable:
        if not isinstance(body, list):
            body = [body]

        for sub_node in body:
            if hasattr(sub_node, "lineno"):
                new_body.append(self.insert_print_statement(sub_node.lineno))
            new_body.append(sub_node)

        return new_body

    def visit(self, node):
        """Overridden visit to transform nodes."""
        new_node = super().visit(node)

        # If node has a body, process it
        if hasattr(new_node, "body"):
            new_node.body = self.process_body(new_node.body)

        # If node has an orelse block (like in for, while, if), process it
        if hasattr(new_node, "orelse") and new_node.orelse:
            new_node.orelse = self.process_body(new_node.orelse)

        # Special case for Try nodes as they have multiple blocks
        if isinstance(new_node, ast.Try):
            for handler in new_node.handlers:
                handler.body = self.process_body(handler.body)
            if new_node.finalbody:
                new_node.finalbody = self.process_body(new_node.finalbody)

        return new_node


def wrap_in_try_except(code):
    # Add import traceback
    code = "import traceback\n" + code

    # Parse the input code into an AST
    parsed_code = ast.parse(code)

    # Wrap the entire code's AST in a single try-except block
    try_except = ast.Try(
        body=parsed_code.body,
        handlers=[
            ast.ExceptHandler(
                type=ast.Name(id="Exception", ctx=ast.Load()),
                name=None,
                body=[
                    ast.Expr(
                        value=ast.Call(
                            func=ast.Attribute(
                                value=ast.Name(id="traceback", ctx=ast.Load()),
                                attr="print_exc",
                                ctx=ast.Load(),
                            ),
                            args=[],
                            keywords=[],
                        )
                    ),
                ],
            )
        ],
        orelse=[],
        finalbody=[],
    )

    # Assign the try-except block as the new body
    parsed_code.body = [try_except]

    # Convert the modified AST back to source code
    return ast.unparse(parsed_code)


def string_to_python(code_as_string):
    parsed_code = ast.parse(code_as_string)

    # Initialize containers for different categories
    import_statements = []
    functions = []
    functions_dict = {}

    # Traverse the AST
    for node in ast.walk(parsed_code):
        # Check for import statements
        if isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom):
            for alias in node.names:
                # Handling the alias in import statements
                if alias.asname:
                    import_statements.append(f"import {alias.name} as {alias.asname}")
                else:
                    import_statements.append(f"import {alias.name}")
        # Check for function definitions
        elif isinstance(node, ast.FunctionDef):
            if node.name.startswith("_"):
                # ignore private functions
                continue

            # Keep the whole definition (signature, defaults, annotations,
            # decorators and body) rather than rebuilding a zero-argument def.
            functions.append({"name": node.name, "code": ast.unparse(node)})

    for func in functions:
        # Consolidating import statements and function definition
        function_content = "\n".join(import_statements) + "\n\n"
        function_content += func["code"] + "\n"

        # Adding to dictionary
        functions_dict[func["name"]] = function_content

    return functions_dict
