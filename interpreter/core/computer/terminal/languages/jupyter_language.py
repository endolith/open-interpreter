"""
This is NOT jupyter language, this is just python. 
Gotta split this out, generalize it, and move all the python additions to python.py, which imports this
"""

import ast
import logging
import os
import queue
import re
import sys
import threading
import time
import traceback

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import litellm
from jupyter_client import KernelManager

from ..base_language import BaseLanguage

DEBUG_MODE = False

# When running from an executable, ipykernel calls itself infinitely
# This is a workaround to detect it and launch it manually
if "ipykernel_launcher" in sys.argv:
    if sys.path[0] == "":
        del sys.path[0]

    from ipykernel import kernelapp as app

    app.launch_new_instance()
    sys.exit(0)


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
    name = "Python"
    aliases = ["py"]

    # msg_id of the execute_request currently being listened for, and a counter
    # that fences a lingering listener off once a newer request starts: a
    # listener only consumes the channel while its generation is current, so one
    # left over from an abandoned run exits instead of stealing a newer run's
    # messages. Class-level so a freshly built language is in a known state.
    _execution_id = None
    _listener_generation = 0
    _listener_request = None
    _starting_request = None
    _starting_requests = None

    def __init__(self, computer):
        self.computer = computer

        self.km = KernelManager(kernel_name="python3")
        self.km.start_kernel()
        self.kc = self.km.client()
        self.kc.start_channels()
        while not self.kc.is_alive():
            time.sleep(0.1)
        time.sleep(0.5)

        self.listener_thread = None
        self.finish_flag = False
        # Listener completion must not need the terminal launch lock: a
        # synchronous request can hold that lock while waiting for a previous
        # listener to exit. This lock only orders listener bookkeeping.
        self._listener_state_lock = threading.RLock()
        # True only while __init__ runs the matplotlib/display warm-up.
        # The listener must not start an input-patience model call then.
        self._startup_warmup = False
        # Whether the current request has been submitted and whether its
        # listener has started, for the narrow Ctrl-C window in between.
        self._request_submitted = False
        self._listener_started = False
        # Monotonic diagnostic count of stop() calls. Stops are delivered to
        # a specific request rather than carried across by epoch.
        self._stop_epoch = 0

        # DISABLED because sometimes this bypasses sending it up to us for some reason!
        # Give it our same matplotlib backend
        # backend = matplotlib.get_backend()

        # Use Agg, which bubbles everything up as an image.
        # Not perfect (I want interactive!) but it works.
        backend = "Agg"

        code = f"""
import matplotlib
matplotlib.use('{backend}')
        """.strip()

        # Use Inline actually, it's better I think
        code = """
%matplotlib inline
import matplotlib.pyplot as plt
""".strip()

        self._startup_warmup = True
        try:
            try:
                for _ in self.run(code):
                    pass
            except KeyboardInterrupt:
                # __init__ has not returned, so Terminal cannot clean up this
                # half-constructed instance. Terminate the kernel before the
                # interrupt aborts construction and leaks it.
                self._cleanup_after_interrupted_startup()
                raise
        finally:
            self._startup_warmup = False

        # DISABLED because it doesn't work??
        # Disable color outputs in the terminal, which don't look good in OI and aren't useful
        # code = """
        # from IPython.core.getipython import get_ipython
        # get_ipython().colors = 'NoColor'
        # """
        # self.run(code)

    def terminate(self):
        self.kc.stop_channels()
        self.km.shutdown_kernel()

    def _cleanup_after_interrupted_startup(self):
        """Stop the listener and kernel when Ctrl-C interrupts __init__ warm-up."""
        self.finish_flag = True
        listener = getattr(self, "listener_thread", None)
        if listener is not None and listener.is_alive():
            listener.join(timeout=10)
        self.terminate()

    def run(self, code):
        return self._run(code, None)

    def begin_run(self, code, admission):
        return self._run(code, admission)

    def _run(self, code, admission):
        if admission is not None and not admission.is_current():
            return
        while not self.kc.is_alive():
            if admission is not None and not admission.is_current():
                return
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

        # if self.computer.save_skills and functions:
        #     skill_library_path = self.computer.skills.path

        #     if not os.path.exists(skill_library_path):
        #         os.makedirs(skill_library_path)

        #     for filename, function_code in functions.items():
        #         with open(f"{skill_library_path}/{filename}.py", "w") as file:
        #             file.write(function_code)

        request = {"finished": False, "stopped": False}
        if admission is not None:
            run_token = getattr(admission, "_run_token", None)
            if run_token is not None:
                request["_run_token"] = run_token
        state_lock = self._control_state_lock()
        with state_lock:
            # Keep every live pre-dispatch request so an interrupted successor
            # cannot erase a stop meant for an older request that is still
            # starting. ``_starting_request`` remains the newest entry for
            # callers that only inspect the legacy slot.
            self._starting_request = request
            starting_requests = getattr(self, "_starting_requests", None)
            if starting_requests is None:
                starting_requests = []
                self._starting_requests = starting_requests
            starting_requests.append(request)
            if admission is None:
                self.finish_flag = False
        try:
            try:
                with self._admission_context(admission):
                    try:
                        preprocessed_code = self.preprocess_code(code)
                    except Exception:
                        # Any errors produced here are our fault.
                        # Also, for python, you don't need them! It's just for active_line and stuff. Just looks pretty.
                        # Exception-only: a bare except also catches KeyboardInterrupt,
                        # which would fall through and execute the block the user just
                        # cancelled. The interrupt has to reach the handler below.
                        preprocessed_code = code
                message_queue = queue.Queue()
                if admission is None:
                    executed = self._execute_code(
                        preprocessed_code, message_queue, request=request
                    )
                else:
                    executed = self._execute_code(
                        preprocessed_code,
                        message_queue,
                        admission=admission,
                        request=request,
                    )
                if executed is False:
                    return
                if admission is not None and not admission.is_current():
                    return
                if isinstance(executed, dict):
                    message_queue._oi_request_state = (executed, admission)
                yield from self._capture_output(message_queue)
            finally:
                with self._control_state_lock():
                    starting_requests = getattr(self, "_starting_requests", None)
                    if starting_requests is not None:
                        starting_requests[:] = [
                            item for item in starting_requests if item is not request
                        ]
                    if getattr(self, "_starting_request", None) is request:
                        if starting_requests:
                            self._starting_request = starting_requests[-1]
                        else:
                            self._starting_request = None
        except GeneratorExit:
            raise  # gotta pass this up!
        except KeyboardInterrupt:
            # Ctrl-C is the user stopping this block, not the block failing. The
            # kernel has its own session, so the terminal's SIGINT never reaches
            # it — flag the listener to interrupt it, the way stop() does, then
            # let the interrupt travel up to the terminal's own handler. A run
            # superseded before dispatch (or still pending) must not stop the
            # replacement, so cancellation and the flag checks share one lock
            # with an active-ownership check.
            def cancel_request():
                self.stop(request)
                if getattr(self, "_request_submitted", False) and not getattr(
                    self, "_listener_started", False
                ):
                    # Ctrl-C landed after execute() submitted the block but before
                    # its listener started. stop() only sets finish_flag, so no
                    # listener will send the interrupt; do it here.
                    self.km.interrupt_kernel()

            if admission is None:
                cancel_request()
            else:
                run_if_active = getattr(admission, "run_if_active", None)
                if run_if_active is not None:
                    run_if_active(cancel_request)
                elif admission.is_current():
                    cancel_request()
            raise
        except Exception:
            content = traceback.format_exc()
            yield {"type": "console", "format": "output", "content": content}

    def _execute_code(self, code, message_queue, admission=None, request=None):
        if admission is not None and not admission.is_current():
            return False

        # An earlier run's listener may still be alive if its generator was
        # abandoned before it exited. It reads the same iopub channel, so
        # stop and join the same listener identity first — otherwise it would
        # steal this run's messages and could set finish_flag on its idle
        # status. If another launch replaces the listener during the handoff,
        # repeat against the replacement while admission remains current.
        while True:
            with self._control_state_lock():
                previous_listener = getattr(self, "listener_thread", None)
                if previous_listener is None or not previous_listener.is_alive():
                    break
                signaled = []
                identity_changed = []

                def request_listener_stop():
                    if self.listener_thread is not previous_listener:
                        identity_changed.append(True)
                        return True
                    self.finish_flag = True
                    with self._listener_state_guard():
                        previous_request = getattr(self, "_listener_request", None)
                        if previous_request is not None:
                            previous_request["stopped"] = True
                    signaled.append(True)
                    return True

                if admission is None:
                    request_listener_stop()
                elif not admission.run_if_current(request_listener_stop):
                    return False
                if identity_changed or not signaled:
                    continue

            # Bounded joins stay outside the terminal lock so reset can revoke
            # this request while a stuck listener is winding down.
            previous_listener.join(timeout=5)
            if previous_listener.is_alive():
                for _ in range(5):
                    previous_listener.join(timeout=5)
                    if not previous_listener.is_alive():
                        break
            with self._control_state_lock():
                replacement = getattr(self, "listener_thread", None)
                if (
                    replacement is not None
                    and replacement is not previous_listener
                    and replacement.is_alive()
                ):
                    continue
            break

        # Every request gets a generation number. A listener only consumes
        # the channel while its generation is current; once a newer request
        # starts, a lingering listener exits instead of stealing messages.
        if request is None:
            request = getattr(self, "_starting_request", None)
            if request is None:
                request = {"finished": False, "stopped": False}

        def iopub_message_listener():
            try:
                listen()
            finally:
                with self._listener_state_guard():
                    request["finished"] = True
                    if getattr(self, "_listener_request", None) is request:
                        self._listener_request = None

        def listen():
            # Captured per request so this listener always filters against the
            # request id from its own execute call, even if a later run
            # overwrites self._execution_id.
            execution_id = request["execution_id"]
            generation = request["generation"]
            max_retries = 100
            while True:
                wait_for_submission = False
                with self._listener_state_guard():
                    if generation != self._listener_generation:
                        # A newer request started: stop consuming the channel so
                        # the current listener gets this run's messages.
                        return
                    # If this request was stopped or the active request set the
                    # shared finish flag, interrupt and finish it. A successor
                    # may be submitting its request before publishing a new
                    # generation; do not interrupt the kernel it is submitting.
                    if request.get("stopped") or self.finish_flag == True:
                        if getattr(self, "_submitting_request", None) is not None:
                            wait_for_submission = True
                        else:
                            if DEBUG_MODE:
                                print("interrupting kernel!!!!!")
                            self.km.interrupt_kernel()
                            return
                if wait_for_submission:
                    time.sleep(0.05)
                    continue
                # For async usage
                if (
                    hasattr(self.computer.interpreter, "stop_event")
                    and self.computer.interpreter.stop_event.is_set()
                ):
                    self.km.interrupt_kernel()
                    self.finish_flag = True
                    request["finished"] = True
                    return
                try:
                    input_patience = int(
                        os.environ.get("INTERPRETER_TERMINAL_INPUT_PATIENCE", 15)
                    )
                    if (
                        not getattr(self, "_startup_warmup", False)
                        and time.time() - self.last_output_time > input_patience
                        and time.time() - self.last_output_message_time > input_patience
                    ):
                        self.last_output_message_time = time.time()

                        text = f"{self.computer.interpreter.messages}\n\nThe program above has been running for over 15 seconds. It might require user input. Are there keystrokes that the user should type in, to proceed after the last command?"
                        if time.time() - self.last_output_time > 500:
                            text += f" If you think the program is frozen, or that the user wasn't expect it to run for this long (it has been {time.time() - self.last_output_time} seconds since last output) then say <input>CTRL-C</input>."

                        messages = [
                            {
                                "role": "system",
                                "type": "message",
                                "content": "You are an expert programming assistant. You will help the user determine if they should enter input into the terminal, per the user's requests. If you think the user would want you to type something into stdin, enclose it in <input></input> XML tags, like <input>y</input> to type 'y'.",
                            },
                            {"role": "user", "type": "message", "content": text},
                        ]
                        params = {
                            "messages": messages,
                            "model": self.computer.interpreter.llm.model,
                            "stream": True,
                            "temperature": 0,
                        }
                        if self.computer.interpreter.llm.api_key:
                            params["api_key"] = self.computer.interpreter.llm.api_key

                        response = ""
                        for chunk in litellm.completion(**params):
                            content = chunk.choices[0].delta.content
                            if type(content) == str:
                                response += content

                        # Parse the response for input tags
                        input_match = re.search(r"<input>(.*?)</input>", response)
                        if input_match:
                            user_input = input_match.group(1)
                            # Check if the user input is CTRL-C
                            self.finish_flag = True
                            if user_input.upper() == "CTRL-C":
                                self.finish_flag = True
                            else:
                                self.kc.input(user_input)

                    msg = self.kc.iopub_channel.get_msg(timeout=0.05)
                except queue.Empty:
                    continue
                except Exception as e:
                    max_retries -= 1
                    if max_retries < 0:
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
                    request["finished"] = True
                    return

                content = msg["content"]

                if msg["msg_type"] == "stream":
                    line, active_line = self.detect_active_line(content["text"])
                    if active_line:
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
                    content = "\n".join(content["traceback"])
                    # Remove color codes
                    ansi_escape = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")
                    content = ansi_escape.sub("", content)
                    message_queue.put(
                        {
                            "type": "console",
                            "format": "output",
                            "content": content,
                        }
                    )
                elif msg["msg_type"] in ["display_data", "execute_result"]:
                    message_queue.put(_display_data_chunk(content["data"]))

        def submit_request():
            # Do not replace shared listener state until the kernel accepts the
            # request. Ctrl-C from kc.execute() must leave the predecessor's
            # listener and request bookkeeping untouched.
            generation = getattr(self, "_listener_generation", 0) + 1
            request["generation"] = generation
            # Fence a predecessor listener that wakes while kc.execute() is
            # making this request visible to the kernel. The outer finally clears
            # the marker only if it still identifies this request, preserving a
            # marker published by a later submission.
            try:
                with self._listener_state_guard():
                    self._submitting_request = request
                request["execution_id"] = self.kc.execute(code)
                with self._control_state_lock():
                    with self._listener_state_guard():
                        self._listener_generation = generation
                        self._listener_request = request
                        if getattr(self, "_submitting_request", None) is request:
                            self._submitting_request = None
                    # A fresh flag belongs to this request. Its own preprocessing
                    # stop is preserved; a predecessor's shared flag is discarded.
                    self.finish_flag = bool(request.get("stopped", False))
                    self._execution_id = request["execution_id"]
                    # Once the kernel accepted the request it owns cancellation,
                    # even if Ctrl-C prevents constructing or starting its output
                    # listener next. Record that acceptance before fallible setup.
                    self._request_submitted = True
                    self._listener_started = False
                    activate_locked = getattr(admission, "_activate_locked", None)
                    if activate_locked is not None:
                        activate_locked()
                    self.listener_thread = threading.Thread(
                        target=iopub_message_listener
                    )
                # self.listener_thread.daemon = True
                self.listener_thread.start()
                self._listener_started = True
            finally:
                with self._listener_state_guard():
                    if getattr(self, "_submitting_request", None) is request:
                        self._submitting_request = None

        # Serialize listener-generation allocation and publication with the
        # same terminal launch lock admission.dispatch() uses. A single
        # reentrant lock keeps a synchronization caller already holding
        # _run_lock from waiting for another lock that may itself need
        # _run_lock.
        with self._control_state_lock():
            if admission is None:
                submit_request()
            elif not admission.dispatch(submit_request):
                return False

        if DEBUG_MODE:
            print(
                "thread is on:", self.listener_thread.is_alive(), self.listener_thread
            )
        return request

    def detect_active_line(self, line):
        if "##active_line" in line:
            # Split the line by "##active_line" and grab the last element
            last_active_line = line.split("##active_line")[-1]
            # Split the last active line by "##" and grab the first element
            try:
                active_line = int(last_active_line.split("##")[0])
            except Exception:
                # Not a bare except: Ctrl-C during this parse must propagate.
                active_line = 0
            # Remove all ##active_line{number}##\n
            line = re.sub(r"##active_line\d+##\n", "", line)
            return line, active_line
        return line, None

    def _control_state_lock(self):
        terminal = getattr(getattr(self, "computer", None), "terminal", None)
        lock = getattr(terminal, "_run_lock", None)
        if lock is not None and hasattr(lock, "__enter__"):
            return lock
        lock = getattr(self, "_control_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._control_lock = lock
        return lock

    def _listener_state_guard(self):
        """Serialize listener bookkeeping without taking the terminal lock."""
        lock = getattr(self, "_listener_state_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._listener_state_lock = lock
        return lock

    def _capture_output(self, message_queue):
        state = getattr(message_queue, "_oi_request_state", None)
        request_state, admission = state if state else (None, None)
        while True:
            time.sleep(0.1)
            if admission is not None and not admission.is_current():
                break

            # For async usage
            if (
                hasattr(self.computer.interpreter, "stop_event")
                and self.computer.interpreter.stop_event.is_set()
            ):
                self.finish_flag = True
                if request_state is not None:
                    request_state["finished"] = True
                break

            if self.listener_thread:
                try:
                    output = message_queue.get(timeout=0.1)
                    if admission is not None and not admission.is_current():
                        break
                    if DEBUG_MODE:
                        print(output)
                    yield output

                except queue.Empty:
                    finished = self.finish_flag or bool(
                        request_state is not None
                        and (
                            request_state.get("finished", False)
                            or request_state.get("stopped", False)
                        )
                    )
                    if finished:
                        time.sleep(0.1)

                        try:
                            output = message_queue.get(timeout=0.1)
                            if admission is not None and not admission.is_current():
                                break
                            if DEBUG_MODE:
                                print(output)
                            yield output
                        except queue.Empty:
                            if DEBUG_MODE:
                                print("we're done")
                            break

    def stop(self, request=None, *, run_token=None):
        with self._control_state_lock():
            self._stop_epoch = getattr(self, "_stop_epoch", 0) + 1
            if request is None and run_token is not None:
                candidates = []
                with self._listener_state_guard():
                    listener_request = getattr(self, "_listener_request", None)
                if listener_request is not None:
                    candidates.append(listener_request)
                starting_requests = getattr(self, "_starting_requests", None)
                if starting_requests:
                    candidates.extend(starting_requests)
                legacy_request = getattr(self, "_starting_request", None)
                if legacy_request is not None and not any(
                    candidate is legacy_request for candidate in candidates
                ):
                    candidates.append(legacy_request)
                request = next(
                    (
                        candidate
                        for candidate in candidates
                        if candidate.get("_run_token") is run_token
                    ),
                    None,
                )
                if request is None:
                    return
            if request is None:
                targets = []
                with self._listener_state_guard():
                    listener_request = getattr(self, "_listener_request", None)
                listener = getattr(self, "listener_thread", None)
                if (
                    listener_request is not None
                    and not listener_request.get("finished", False)
                    and (
                        listener is None
                        or listener.is_alive()
                        or not getattr(self, "_listener_started", False)
                    )
                ):
                    targets.append(listener_request)
                starting_requests = getattr(self, "_starting_requests", None)
                if starting_requests:
                    targets.extend(starting_requests)
                legacy_request = getattr(self, "_starting_request", None)
                if legacy_request is not None and not any(
                    target is legacy_request for target in targets
                ):
                    targets.append(legacy_request)
                for target in targets:
                    target["stopped"] = True
            else:
                request["stopped"] = True
            self.finish_flag = True

    def stop_run(self, run_token):
        """Stop only the run request owned by one terminal run token."""
        if run_token is not None:
            self.stop(run_token=run_token)

    def preprocess_code(self, code):
        return preprocess_python(code)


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

    # Remove any whitespace lines, as this will break indented blocks
    # (are we sure about this? test this)
    code_lines = code.split("\n")
    code_lines = [c for c in code_lines if c.strip() != ""]
    code = "\n".join(code_lines)

    return code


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
    except Exception:
        # If you can't parse the processed version, try the unprocessed version before giving up.
        # Exception-only so a KeyboardInterrupt raised while parsing is not
        # swallowed and turned into a normal return.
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
