import atexit
import inspect
import json
import os
import platform
import time
import subprocess
import getpass
import threading
import weakref

from ..utils import check_in
from ..utils.recipient_utils import parse_for_recipient
from .languages.applescript import AppleScript
from .languages.bash import Bash
from .languages.cmd import Cmd
from .languages.html import HTML
from .languages.java import Java
from .languages.javascript import JavaScript
from .languages.powershell import PowerShell
from .languages.python import Python
from .languages.r import R
from .languages.react import React
from .languages.ruby import Ruby
from .languages.perl import Perl
from .languages.augeas import Augeas

# Languages whose console output is buffered until completion (reduces UI flicker).
_BUFFERED_CONSOLE_LANGUAGES = frozenset({"cmd", "bash"})

# Every live Terminal, so the process can shut their kernels and shells down at
# exit. A WeakSet keeps this registry from extending any Terminal's lifetime.
_LIVE_TERMINALS = weakref.WeakSet()
# A forked child inherits this registry, but the terminals belong to the parent.
# Clear it in the child so its exit hook cannot terminate parent-owned runtimes.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_LIVE_TERMINALS.clear)


def _terminate_live_terminals():
    for terminal in list(_LIVE_TERMINALS):
        try:
            terminal.terminate()
        except Exception:
            pass  # exit must never fail because a runtime was already gone


atexit.register(_terminate_live_terminals)


def _sync_active_line_detection_env(interpreter):
    """
    Keep INTERPRETER_ACTIVE_LINE_DETECTION in sync with interpreter.highlight_active_line.

    highlight_active_line in default.yaml controls both:
      - UI highlighting in code blocks (CodeBlock)
      - Whether preprocessors inject ##active_line## markers into executed code
    """
    enabled = True
    if hasattr(interpreter, "highlight_active_line") and interpreter.highlight_active_line is not None:
        enabled = bool(interpreter.highlight_active_line)
    os.environ["INTERPRETER_ACTIVE_LINE_DETECTION"] = "true" if enabled else "false"


def _default_terminal_languages():
    languages = [
        Ruby,
        Python,
        Bash,
        JavaScript,
        HTML,
        AppleScript,
        R,
        PowerShell,
        React,
        Java,
        Perl,
        Augeas,
    ]
    if platform.system() == "Windows":
        languages.insert(3, Cmd)
    return languages


class Terminal:
    def __init__(self, interpreter):
        _LIVE_TERMINALS.add(self)
        self.interpreter = interpreter
        self.languages = _default_terminal_languages()
        self._active_languages = {}
        self._active_executions = {}
        self._latest_execution_by_language = {}
        self._retained_executions = set()
        self._execution_lock = threading.RLock()

    def sudo_install(self, package):
        try:
            # First, try to install without sudo
            subprocess.run(['apt', 'install', '-y', package], check=True)
        except subprocess.CalledProcessError:
            # If it fails, try with sudo
            print(f"Installation of {package} requires sudo privileges.")
            sudo_password = getpass.getpass("Enter sudo password: ")

            try:
                # Use sudo with password
                subprocess.run(
                    ['sudo', '-S', 'apt', 'install', '-y', package],
                    input=sudo_password.encode(),
                    check=True
                )
                print(f"Successfully installed {package}")
            except subprocess.CalledProcessError as e:
                print(f"Failed to install {package}. Error: {e}")
                return False

        return True

    def _build_import_toolbox_api_code(self):
        """
        Build the snippet that imports the Toolbox API into the kernel.

        The kernel's working directory is the directory the CLI was started
        from, and the kernel puts that directory on its sys.path. If the CLI
        is launched from inside a *different* open-interpreter checkout (for
        example the `main` branch repo, whose `interpreter` package has a
        `computer` object rather than `toolbox` and no `ai2`), the kernel's
        `from interpreter import interpreter, ai2` would import that wrong
        copy and the injection would fail, leaving `toolbox` undefined.

        Prepending the parent process's own interpreter package directory to
        sys.path makes the kernel import the exact same package the CLI is
        running, regardless of what folder it was started from.

        The trailing print is a sentinel: it lets the caller detect whether
        the injection actually succeeded before marking it as done.
        """
        import importlib
        interpreter_module = importlib.import_module("interpreter")
        interpreter_pkg_dir = os.path.dirname(
            os.path.dirname(interpreter_module.__file__)
        )
        # The kernel is a separate process and builds its own `Interpreter`, so
        # it has no idea which conversation this is: its `conversation_filename`
        # is always None. Hand the identity over explicitly, or `toolbox.history`
        # cannot tell which saved file belongs to this chat and would have to
        # guess (silently reading an unrelated conversation). `getattr` keeps
        # this working for interpreters built without `__init__` (tests).
        conversation_history_path = getattr(
            self.interpreter, "conversation_history_path", None
        )
        conversation_filename = getattr(
            self.interpreter, "conversation_filename", None
        )
        return f'''
import os
os.environ["INTERPRETER_TOOLBOX_API"] = "False" # To prevent infinite recurring injection of the toolbox API
import sys
_pkg_dir = {interpreter_pkg_dir!r}
# Always re-insert: the package dir may already be on sys.path (e.g. via an
# editable install's .pth), but the kernel's working directory — or anything
# else — may precede it, and the FIRST matching entry wins for imports.
sys.path.insert(0, _pkg_dir)
import time
import datetime
from interpreter import interpreter, ai2

interpreter.conversation_history_path = {conversation_history_path!r}
interpreter.conversation_filename = {conversation_filename!r}

toolbox = interpreter.toolbox
print("__TOOLBOX_API_IMPORTED__")
'''.strip()

    def get_language(self, language):
        for lang in self.languages:
            if language.lower() == lang.name.lower():
                return lang
        return None

    def get_language_instance(self, language):
        """Return the live language instance for `language`, or None if not created yet.

        Only instances already created by run/_streaming_run are returned.
        Instantiating here could eagerly boot a Python kernel or probe for an
        executable, so callers should only inspect (not create) state. There is
        no tracking state to strip against before a language's first run anyway.
        """
        return self._active_languages.get(language)

    def run(self, language, code, stream=False, display=False, check_in_interval=None):
        # Check if this is an apt install command
        if language == "bash" and code.strip().startswith("apt install"):
            package = code.split()[-1]
            if self.sudo_install(package):
                return [{"type": "console", "format": "output", "content": f"Package {package} installed successfully."}]
            else:
                return [{"type": "console", "format": "output", "content": f"Failed to install package {package}."}]

        if language == "python":
            if (
                self.interpreter.toolbox.import_toolbox_api
                and not self.interpreter.toolbox._has_imported_toolbox_api
                and ("toolbox" in code or "ai2" in code)
                and os.getenv("INTERPRETER_TOOLBOX_API", "True") != "False"
            ):
                # Mark as imported *before* running the injection, so the
                # injection's own recursive `self.run` (its code contains
                # "toolbox") doesn't re-trigger itself. If the injection fails
                # (e.g. the kernel imported the wrong copy of the package),
                # restore the flag so the next toolbox use retries instead of
                # silently leaving `toolbox` undefined, which would surface
                # later as a confusing `NameError: name 'toolbox' is not defined`.
                self.interpreter.toolbox._has_imported_toolbox_api = True
                # Give it access to the toolbox via Python
                time.sleep(0.5)
                results = self.run(
                    language="python",
                    code=self._build_import_toolbox_api_code(),
                    display=self.interpreter.toolbox.verbose,
                )
                if not any(
                    "__TOOLBOX_API_IMPORTED__" in chunk.get("content", "")
                    for chunk in results
                    if chunk.get("format") == "output"
                ):
                    self.interpreter.toolbox._has_imported_toolbox_api = False

            if self.interpreter.toolbox.import_skills and not self.interpreter.toolbox._has_imported_skills:
                self.interpreter.toolbox._has_imported_skills = True
                self.interpreter.toolbox.skills.import_skills()

            # This won't work because truncated code is stored in interpreter.messages :/
            # If the full code was stored, we could do this:
            if False and "get_last_output()" in code:
                if "# We wouldn't want to have maximum recursion depth!" in code:
                    # We just tried to run this, in a moment.
                    pass
                else:
                    code_outputs = [
                        m
                        for m in self.interpreter.messages
                        if m["role"] == "computer"
                        and "content" in m
                        and m["content"] != ""
                    ]
                    if len(code_outputs) > 0:
                        last_output = code_outputs[-1]["content"]
                    else:
                        last_output = ""
                    last_output = json.dumps(last_output)

                    self.run(
                        "python",
                        f"# We wouldn't want to have maximum recursion depth!\nimport json\ndef get_last_output():\n    return '''{last_output}'''",
                    )

        if stream == False:
            # If stream == False, *pull* from _streaming_run.
            output_messages = []
            run_kwargs = {"display": display}
            if check_in_interval is not None:
                run_kwargs["check_in_interval"] = check_in_interval
            for chunk in self._streaming_run(language, code, **run_kwargs):
                if chunk.get("format") != "active_line":
                    # Should we append this to the last message, or make a new one?
                    if (
                        output_messages != []
                        and output_messages[-1].get("type") == chunk["type"]
                        and output_messages[-1].get("format") == chunk["format"]
                    ):
                        output_messages[-1]["content"] += chunk["content"]
                    else:
                        output_messages.append(chunk)
            return output_messages

        elif stream == True:
            # If stream == True, replace this with _streaming_run.
            run_kwargs = {"display": display}
            if check_in_interval is not None:
                run_kwargs["check_in_interval"] = check_in_interval
            return self._streaming_run(language, code, **run_kwargs)

    @staticmethod
    def _accepts_parameter(callable_obj, name):
        try:
            return name in inspect.signature(callable_obj).parameters
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _execution_needs_stop(active, execution_token):
        query = getattr(active, "execution_needs_stop", None)
        if not callable(query):
            return False
        try:
            return bool(query(execution_token))
        except Exception:
            return False

    def _stop_execution(self, active, execution_token):
        stop = getattr(active, "stop", None)
        if not callable(stop):
            return
        if self._accepts_parameter(stop, "run_token"):
            stop(run_token=execution_token)
        else:
            stop()

    @staticmethod
    def _execution_rejected(language_instance, execution_token):
        query = getattr(language_instance, "take_rejected_execution", None)
        if not callable(query):
            return False
        try:
            return bool(query(execution_token))
        except Exception:
            return False

    def _restore_latest_execution(self, language_id, execution_token, previous_latest):
        """Restore previous latest only while the rejected token still owns it."""
        with self._execution_lock:
            if (
                self._latest_execution_by_language.get(language_id)
                is not execution_token
            ):
                return
            if (
                previous_latest is not None
                and previous_latest in self._active_executions
            ):
                self._latest_execution_by_language[language_id] = previous_latest
            else:
                self._latest_execution_by_language.pop(language_id, None)

    def _discard_execution_record(self, execution_token):
        with self._execution_lock:
            active = self._active_executions.pop(execution_token, None)
            if (
                active is not None
                and self._latest_execution_by_language.get(id(active))
                is execution_token
            ):
                self._latest_execution_by_language.pop(id(active), None)
            self._retained_executions.discard(execution_token)

    def _cleanup_retained_executions(self):
        with self._execution_lock:
            for execution_token in list(self._retained_executions):
                active = self._active_executions.get(execution_token)
                if active is None or not self._execution_needs_stop(
                    active, execution_token
                ):
                    self._discard_execution_record(execution_token)

    def _streaming_run(self, language, code, display=False, check_in_interval=None):
        start_time = time.time()
        _sync_active_line_detection_env(self.interpreter)
        language_instance = None
        language_generator = None
        previous_latest = None
        execution_token = object()

        if language not in self._active_languages:
            # Get the language. Pass in self.interpreter *if it takes a single argument>
            # but pass in nothing if not. This makes custom languages easier to add / understand.
            lang_class = self.get_language(language)
            if lang_class is None:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": f"Unknown language: {language!r}. Use cmd, bash, or powershell on Windows; bash on Linux/Mac.",
                }
                return
            if lang_class.__init__.__code__.co_argcount > 1:
                self._active_languages[language] = lang_class(self.interpreter)
            else:
                self._active_languages[language] = lang_class()
            # Subprocess-based languages don't take the interpreter in __init__,
            # but their run-time preprocessing (e.g. the redundant-cd strip)
            # consults interpreter.strip_redundant_code. Give the instance a
            # back-reference so that gate is honored during execution.
            if not hasattr(self._active_languages[language], "interpreter"):
                self._active_languages[language].interpreter = self.interpreter
        try:
            buffered_output = ""
            state_line = None
            language_instance = self._active_languages[language]
            # Omitting check_in_interval keeps direct Terminal.run calls
            # (including the /run endpoint) out of the model loop; chat
            # execution passes the resolved default explicitly. Pass it per
            # call when the runner supports that, so overlapping executions on
            # one cached language instance cannot inherit each other's value.
            resolved_interval = 0 if check_in_interval is None else check_in_interval
            accepts_interval = self._accepts_parameter(
                language_instance.run, "check_in_interval"
            )
            accepts_execution_token = self._accepts_parameter(
                language_instance.run, "execution_token"
            )
            if not accepts_interval:
                try:
                    language_instance.check_in_interval = resolved_interval
                except Exception:
                    pass
            with self._execution_lock:
                self._cleanup_retained_executions()
                self._active_executions[execution_token] = language_instance
                previous_latest = self._latest_execution_by_language.get(
                    id(language_instance)
                )
                self._latest_execution_by_language[id(language_instance)] = (
                    execution_token
                )
            run_kwargs = {}
            if accepts_interval:
                run_kwargs["check_in_interval"] = resolved_interval
            if accepts_execution_token:
                run_kwargs["execution_token"] = execution_token
            language_generator = language_instance.run(code, **run_kwargs)
            checked_first_chunk = False

            for chunk in language_generator:
                if not checked_first_chunk:
                    checked_first_chunk = True
                    if self._execution_rejected(
                        language_instance, execution_token
                    ):
                        self._restore_latest_execution(
                            id(language_instance), execution_token, previous_latest
                        )
                # self.format_to_recipient can format some messages as having a certain recipient.
                # Here we add that to the LMC messages:
                if chunk["type"] == "console" and chunk.get("format") == "output":
                    # Add timing to the end of the output
                    if "end" in chunk:
                        elapsed = round(time.time() - start_time, 2)
                        chunk["content"] = f"{chunk['content'].strip()}\n\n[Elapsed: {elapsed}s]"

                    recipient, content = parse_for_recipient(chunk["content"])
                    if recipient:
                        chunk["recipient"] = recipient
                        chunk["content"] = content

                    # Sometimes, we want to hide the traceback to preserve tokens.
                    # (is this a good idea?)
                    chunk["content"] = check_in.strip_hidden_traceback(content)

                    if language in _BUFFERED_CONSOLE_LANGUAGES:
                        if not buffered_output:
                            yield {
                                "type": "console",
                                "format": "output",
                                "content": "[Note: Shell command output will be shown after completion.]\n\n"
                            }
                        if chunk.get("state_line"):
                            state_line = chunk["content"]
                            continue
                        buffered_output += chunk["content"]
                        continue

                    if chunk.get("state_line"):
                        # Unbuffered shells (PowerShell) emit their status stamp
                        # at the end of the block just like buffered ones; fold
                        # the elapsed time into it there so every shell renders
                        # one stamp instead of PowerShell showing none.
                        elapsed = round(time.time() - start_time, 2)
                        chunk["content"] = (
                            f"{chunk['content'][:-1]} | Elapsed: {elapsed}s]"
                        )
                    yield chunk

                    if (
                        display
                        and chunk.get("format") != "active_line"
                        and chunk.get("content")
                        and language not in _BUFFERED_CONSOLE_LANGUAGES
                    ):
                        print(chunk["content"], end="")

                else:
                    yield chunk

            if buffered_output or state_line:
                elapsed = round(time.time() - start_time, 2)
                elapsed_line = f"Elapsed: {elapsed}s"
                if state_line:
                    metadata_line = f"{state_line[:-1]} | {elapsed_line}]"
                else:
                    metadata_line = f"[{elapsed_line}]"
                body = buffered_output.strip()
                content = f"{body}\n{metadata_line}" if body else metadata_line
                yield {
                    "type": "console",
                    "format": "output",
                    "content": content,
                }
                if display and content:
                    print(content, end="")

        except GeneratorExit:
            # Keep the inner generator open until stop() has signaled the
            # command; closing it first clears the language's active-run flag
            # and turns stop() into a no-op. Only the current run for this
            # language may stop it, not a stale wrapper whose replacement is
            # running.
            with self._execution_lock:
                active = getattr(self, "_active_executions", {}).get(execution_token)
                owns_latest = (
                    active is not None
                    and getattr(
                        self, "_latest_execution_by_language", {}
                    ).get(id(active))
                    is execution_token
                )
            if owns_latest:
                self._stop_execution(active, execution_token)
            raise
        finally:
            if language_generator is not None:
                close = getattr(language_generator, "close", None)
                if callable(close):
                    close()
            rejected = language_instance is not None and self._execution_rejected(
                language_instance, execution_token
            )
            with self._execution_lock:
                active = getattr(self, "_active_executions", {}).get(execution_token)
                if rejected:
                    self._restore_latest_execution(
                        id(language_instance), execution_token, previous_latest
                    )
                if active is not None and self._execution_needs_stop(
                    active, execution_token
                ):
                    self._retained_executions.add(execution_token)
                else:
                    self._discard_execution_record(execution_token)

    def stop(self):
        with self._execution_lock:
            items = list(getattr(self, "_active_executions", {}).items())
        for execution_token, active in items:
            self._stop_execution(active, execution_token)
            with self._execution_lock:
                if execution_token in self._retained_executions:
                    if not self._execution_needs_stop(active, execution_token):
                        self._discard_execution_record(execution_token)

    def terminate(self):
        for language_name in list(self._active_languages.keys()):
            language = self._active_languages[language_name]
            if (
                language
            ):  # Not sure why this is None sometimes. We should look into this
                try:
                    language.terminate()
                except Exception:
                    pass
            del self._active_languages[language_name]
        self._cleanup_retained_executions()
