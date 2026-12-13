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

# How long a run waits for the client channels to come up before giving up.
# A dead client means the kernel never started, so the wait must end rather
# than spin; tests shrink it.
KERNEL_WAIT_SECONDS = 10

# One wording for "the kernel died under us": the listener and the consumer both
# report it, and whichever gets there first is the one the user sees.
_KERNEL_EXIT_NOTICE = "The Python kernel exited. It will restart on the next run."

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
    # True once __init__ has finished wiring the kernel. A manager can be alive
    # while its channels never came up, so liveness alone must not mark it
    # reusable. Class-level defaults keep hand-built instances (tests, custom
    # languages) treated as ready.
    _kernel_ready = True
    _kernel_restart_error = None
    # IOPub messages a drain had to take off the channel to reach this
    # request's output. They belong to another request and must be delivered
    # to its listener, but the live channel reads from a socket and has no
    # queue to put them back on, so they wait here. None until first used so
    # hand-built instances (tests) need no constructor.
    _deferred_iopub = None

    def __init__(self, computer):
        self.computer = computer

        self._kernel_ready = False
        self._deferred_iopub = []
        self.km = KernelManager(kernel_name="python3")
        self.km.start_kernel()
        self.kc = self.km.client()
        self.kc.start_channels()
        # A replacement process can exit before its channels come up. A bare
        # `while not is_alive(): sleep` then waits forever, so the caller never
        # reaches its own timeout and can never report the failure.
        deadline = time.time() + KERNEL_WAIT_SECONDS
        while not self.kc.is_alive() and time.time() < deadline:
            if not self._kernel_is_alive():
                break
            time.sleep(0.1)
        if not self.kc.is_alive():
            # Terminal never receives this instance, so its normal terminate()
            # path cannot reach the channels and process started above. Release
            # each resource independently — a channels failure must not strand
            # the kernel process — but keep the startup error as the one the
            # caller sees.
            self._release_kernel_resources(now=True)
            raise RuntimeError(
                "The Python kernel did not start; its channels never came up."
            )
        self._kernel_ready = True
        time.sleep(0.5)

        self.listener_thread = None
        self.finish_flag = False
        # True only while __init__ runs the matplotlib/display warm-up.
        # The listener must not start an input-patience model call then.
        self._startup_warmup = False
        # Whether the current request has been submitted and whether its
        # listener has started, for the narrow Ctrl-C window in between.
        self._request_submitted = False
        self._listener_started = False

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
        self._release_kernel_resources(now=False)

    def _release_kernel_resources(self, *, now):
        """Stop the channels and shut the kernel down, each independently.

        If one step raises (the channels may already be closed, or the process
        already gone), the other must still be attempted: a leaked kernel
        process keeps consuming resources for the rest of the session, and the
        constructor's failure path has no later chance to release it.
        """
        kc = getattr(self, "kc", None)
        if kc is not None:
            try:
                kc.stop_channels()
            except Exception:
                pass
        # Deferred messages came off the channels being closed; no listener
        # can still consume them, and a replacement kernel must not inherit
        # parent ids from the one that died.
        self._deferred_iopub = []
        km = getattr(self, "km", None)
        if km is not None:
            try:
                km.shutdown_kernel(now=now)
            except Exception:
                pass

    def _cleanup_after_interrupted_startup(self):
        """Stop the listener and kernel when Ctrl-C interrupts __init__ warm-up."""
        self.finish_flag = True
        listener = getattr(self, "listener_thread", None)
        if listener is not None and listener.is_alive():
            listener.join(timeout=10)
        self.terminate()

    def _kernel_is_alive(self):
        """Whether the kernel process is still running.

        Client channels can stay open after the process exits, so checking
        `kc.is_alive()` is not enough: `os._exit(0)` leaves them open and the
        run then waits forever for an idle message that cannot arrive.
        """
        km = getattr(self, "km", None)
        if km is None:
            return True
        try:
            return bool(km.is_alive())
        except Exception as error:
            # Fail open: a spurious restart would discard the user's live
            # session state. Under verbose, surface the failure so a probe that
            # fails consistently is distinguishable from a healthy kernel.
            if getattr(getattr(self, "computer", None), "verbose", False):
                print(f"Kernel liveness check failed: {error}")
            return True

    def _ensure_kernel(self):
        """Recreate the kernel after a hard exit, with OI's setup applied.

        Re-running `__init__` is deliberate: a bare restart would leave the new
        kernel without the matplotlib backend or the display formatter, and the
        model depends on both.
        """
        # `__init__` warms up by calling run(), which asks this method to
        # recover. Recovering there re-enters `__init__` from inside its own
        # warm-up; if the replacement keeps dying after its channels pass, the
        # nesting repeats and each level starts another kernel process. The
        # warm-up run reports the death instead, and later user runs (once the
        # flag is cleared) still recover normally.
        if getattr(self, "_startup_warmup", False):
            return
        # Replaying the framework imports below runs through run(); if the
        # replacement also dies, recovering inside that replay would start a
        # new kernel per level. Let the replay report the death instead.
        if getattr(self, "_restoring_framework_imports", False):
            return
        # Completeness, not liveness: a manager whose channels never came up is
        # alive enough to pass an is_alive() check but cannot serve a run.
        if self._kernel_is_alive() and getattr(self, "_kernel_ready", True):
            return
        # Supersede the old listener before its kernel is replaced. It may be
        # blocked in the input-patience model call, and once it resumes it must
        # not set finish_flag or send input through self.kc, which now belongs
        # to the replacement kernel.
        self._listener_generation = getattr(self, "_listener_generation", 0) + 1
        self.finish_flag = True
        self._release_kernel_resources(now=True)
        try:
            self.__init__(self.computer)
        except Exception as exc:
            # Escaping from here would abort run() before it can say what went
            # wrong, and would leave the half-built manager to be reused.
            self._kernel_restart_error = exc
            self._kernel_ready = False
            return
        self._kernel_restart_error = None
        self._kernel_ready = True
        self._restore_framework_imports()

    def _restore_framework_imports(self):
        """Replay OI's namespace setup into a replacement kernel.

        The computer's initialization flags describe the old namespace, so a
        restart leaves them true: Terminal.run() skips initialization even
        though the replacement kernel has neither ``computer`` nor the imported
        skills. Restore them before the pending block executes; clearing the
        flags would not help because Terminal already consulted them.
        """
        computer = self.computer
        restore_api = getattr(computer, "import_computer_api", False) and getattr(
            computer, "_has_imported_computer_api", False
        )
        restore_skills = getattr(computer, "import_skills", False) and getattr(
            computer, "_has_imported_skills", False
        )
        if not (restore_api or restore_skills):
            return

        self._restoring_framework_imports = True
        try:
            if restore_api:
                # Imported lazily: terminal imports the language modules, so a
                # module-level import here would be circular.
                from interpreter.core.computer.terminal.terminal import (
                    import_computer_api_code,
                )

                for _ in self.run(import_computer_api_code):
                    pass
            if restore_skills:
                computer.skills.import_skills()
        finally:
            self._restoring_framework_imports = False

    def run(self, code):
        self._ensure_kernel()
        restart_error = getattr(self, "_kernel_restart_error", None)
        if restart_error is not None:
            # The liveness check can pass on a manager that never finished
            # setup, so report the recorded failure instead of proceeding.
            self._kernel_restart_error = None
            yield {
                "type": "console",
                "format": "output",
                "content": f"The Python kernel could not be restarted: {restart_error}",
            }
            return
        if not self._kernel_is_alive():
            yield {
                "type": "console",
                "format": "output",
                "content": "The Python kernel could not be restarted.",
            }
            return
        deadline = time.time() + KERNEL_WAIT_SECONDS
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

        # if self.computer.save_skills and functions:
        #     skill_library_path = self.computer.skills.path

        #     if not os.path.exists(skill_library_path):
        #         os.makedirs(skill_library_path)

        #     for filename, function_code in functions.items():
        #         with open(f"{skill_library_path}/{filename}.py", "w") as file:
        #             file.write(function_code)

        self.finish_flag = False
        try:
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
            self._execute_code(preprocessed_code, message_queue)
            yield from self._capture_output(message_queue)
        except GeneratorExit:
            raise  # gotta pass this up!
        except KeyboardInterrupt:
            # Ctrl-C is the user stopping this block, not the block failing. The
            # kernel has its own session, so the terminal's SIGINT never reaches
            # it — flag the listener to interrupt it, the way stop() does, then
            # let the interrupt travel up to the terminal's own handler.
            self.stop()
            if getattr(self, "_request_submitted", False) and not getattr(
                self, "_listener_started", False
            ):
                # Ctrl-C landed after execute() submitted the block but before
                # its listener started. stop() only sets finish_flag, so no
                # listener will send the interrupt; do it here.
                self.km.interrupt_kernel()
            raise
        except Exception:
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
        self._request_submitted = False
        self._listener_started = False

        # Send the request first so its message id is known before anything
        # listens. Every iopub message carries the id of the request that
        # caused it in parent_header, which is the only way to tell this
        # execution's output from an earlier one's.
        execution_id = self.kc.execute(code)
        self._request_submitted = True
        self._execution_id = execution_id

        def iopub_message_listener(execution_id=execution_id, generation=generation):
            # Bound as defaults so this listener always filters against the
            # request id from its own execute call, even if a later run
            # overwrites self._execution_id.
            max_retries = 100
            while True:
                # A hard exit (os._exit, OOM, segfault) leaves the channels
                # open with no idle coming; stop waiting and report it.
                if not self._kernel_is_alive():
                    # A stream message can already be buffered in iopub while
                    # the process is gone. Copy this request's output before
                    # the notice: the next recovery closes these channels, and
                    # capture only drains message_queue.
                    self._drain_buffered_iopub(execution_id, message_queue)
                    message_queue.put(
                        {
                            "type": "console",
                            "format": "output",
                            "content": _KERNEL_EXIT_NOTICE,
                        }
                    )
                    self.finish_flag = True
                    return
                if generation != self._listener_generation:
                    # A newer request started: stop consuming the channel so
                    # the current listener gets this run's messages.
                    return
                # If self.finish_flag = True, and we didn't set it (we do below), we need to stop. That's our "stop"
                if self.finish_flag == True:
                    if DEBUG_MODE:
                        print("interrupting kernel!!!!!")
                    self.km.interrupt_kernel()
                    return
                # For async usage
                if (
                    hasattr(self.computer.interpreter, "stop_event")
                    and self.computer.interpreter.stop_event.is_set()
                ):
                    self.km.interrupt_kernel()
                    self.finish_flag = True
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
                            text += f" If you think the process is frozen, or that the user wasn't expect it to run for this long (it has been {time.time() - self.last_output_time} seconds since last output) then say <input>CTRL-C</input>."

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

                        if generation != self._listener_generation:
                            # Recovery replaced this listener's kernel, or a
                            # newer request superseded it, while the model call
                            # blocked. Its answer must not set finish_flag or
                            # send input to the replacement kernel.
                            return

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

                    msg = self._next_iopub_message(timeout=0.05)
                except queue.Empty:
                    continue
                except Exception as e:
                    max_retries -= 1
                    if max_retries < 0:
                        # Nothing will set it from this thread again, so let
                        # the consumer leave its loop instead of waiting.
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

                self._queue_iopub_output(msg, message_queue)

        self.listener_thread = threading.Thread(target=iopub_message_listener)
        # self.listener_thread.daemon = True
        self.listener_thread.start()
        self._listener_started = True

        if DEBUG_MODE:
            print(
                "thread is on:", self.listener_thread.is_alive(), self.listener_thread
            )

    def _queue_iopub_output(self, msg, message_queue):
        """Translate one non-idle iopub message into capture chunks."""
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

    def _next_iopub_message(self, timeout):
        """Return the next iopub message for the listening request.

        A drain that had to step over another request's output leaves it in
        `_deferred_iopub`; that request's listener must see it before anything
        newer, so the buffer is drained first.
        """
        if self._deferred_iopub is None:
            self._deferred_iopub = []
        if self._deferred_iopub:
            return self._deferred_iopub.pop(0)
        return self.kc.iopub_channel.get_msg(timeout=timeout)

    @staticmethod
    def _iopub_message_is_for(msg, execution_id):
        """Whether an iopub message belongs to this request's execution."""
        parent_id = (msg.get("parent_header") or {}).get("msg_id")
        return not parent_id or parent_id == execution_id

    def _drain_buffered_iopub(self, execution_id, message_queue, limit=100):
        """Copy output already buffered in iopub for this request.

        The liveness check can fire while a stream message sits in the channel
        unread; capture only sees message_queue, so without this the run's last
        output disappears when the next recovery closes the channels. The
        drain is bounded and non-blocking because the process is gone: no
        further output can arrive and waiting for idle would hang.

        Another request's messages have to be taken out of the FIFO before
        this request's can be reached, but they belong to that request's
        listener, so they are deferred to `_deferred_iopub` instead of being
        discarded. An earlier drain can leave output for this request there
        too; it is older than anything still in the channel, so it is copied
        first.
        """
        if self._deferred_iopub:
            still_deferred = []
            for msg in self._deferred_iopub:
                if self._iopub_message_is_for(msg, execution_id):
                    self.last_output_time = time.time()
                    self._queue_iopub_output(msg, message_queue)
                else:
                    still_deferred.append(msg)
            self._deferred_iopub = still_deferred

        deferred = []
        try:
            for _ in range(limit):
                try:
                    msg = self.kc.iopub_channel.get_msg(timeout=0)
                except queue.Empty:
                    return
                except Exception:
                    return
                if not self._iopub_message_is_for(msg, execution_id):
                    deferred.append(msg)
                    continue
                if (
                    msg["header"]["msg_type"] == "status"
                    and msg["content"].get("execution_state") == "idle"
                ):
                    return
                self.last_output_time = time.time()
                self._queue_iopub_output(msg, message_queue)
        finally:
            # The drain read the channel directly, so these messages are
            # already consumed: hand them to the buffer the listener reads
            # from. Bounded like the drain itself; the newest are kept.
            if deferred:
                if self._deferred_iopub is None:
                    self._deferred_iopub = []
                self._deferred_iopub.extend(deferred)
                del self._deferred_iopub[:-limit]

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

    def _capture_output(self, message_queue):
        # Whether the exit notice has reached the caller during this capture.
        # The listener usually queues it, but the dead-kernel fallback can also
        # produce it; tracking the flag here keeps it from being said twice.
        exit_notice_delivered = False
        while True:
            time.sleep(0.1)

            # For async usage
            if (
                hasattr(self.computer.interpreter, "stop_event")
                and self.computer.interpreter.stop_event.is_set()
            ):
                self.finish_flag = True
                break

            if self.listener_thread:
                try:
                    output = message_queue.get(timeout=0.1)
                    if DEBUG_MODE:
                        print(output)
                    if output.get("content") == _KERNEL_EXIT_NOTICE:
                        exit_notice_delivered = True
                    yield output

                except queue.Empty:
                    if not self._kernel_is_alive():
                        # A listener that noticed the exit may still be copying
                        # buffered iopub output. Wait for it briefly so that
                        # output is not dropped, but not indefinitely: it may be
                        # stuck in the input-patience model call.
                        listener = self.listener_thread
                        if listener is not None and listener.is_alive():
                            # One second is not always enough: the listener may
                            # be blocked in the input-patience model call, and
                            # a recovery can supersede it before it ever gets to
                            # its own drain. Copy what is still in the channel
                            # here as a bounded fallback.
                            listener.join(timeout=1)
                        execution_id = getattr(self, "_execution_id", None)
                        if execution_id is not None:
                            self._drain_buffered_iopub(execution_id, message_queue)
                        drained = []
                        while not message_queue.empty():
                            drained.append(message_queue.get())
                        for chunk in drained:
                            if chunk.get("content") == _KERNEL_EXIT_NOTICE:
                                exit_notice_delivered = True
                            yield chunk
                        self.finish_flag = True
                        # The listener may not have enqueued its notice yet, and
                        # waiting for it could block on a thread that already
                        # died. Deliver it here instead — unless it was already
                        # yielded, in which case a second copy would repeat the
                        # same sentence in non-streaming output.
                        if not exit_notice_delivered:
                            exit_notice_delivered = True
                            yield {
                                "type": "console",
                                "format": "output",
                                "content": _KERNEL_EXIT_NOTICE,
                            }
                        break
                    if (
                        self.listener_thread is not None
                        and not self.listener_thread.is_alive()
                        and message_queue.empty()
                    ):
                        # The listener died without setting finish_flag; the
                        # run must not wait forever for output that cannot come.
                        self.finish_flag = True
                        break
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

    def stop(self):
        self.finish_flag = True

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
