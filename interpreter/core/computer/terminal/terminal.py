import atexit
import os
import re
import time
import subprocess
import getpass
import threading
import weakref

from ..utils.recipient_utils import parse_for_recipient
from .languages.applescript import AppleScript
from .languages.html import HTML
from .languages.java import Java
from .languages.javascript import JavaScript
from .languages.powershell import PowerShell
from .languages.python import Python
from .languages.r import R
from .languages.react import React
from .languages.ruby import Ruby
from .languages.shell import Shell

# Should this be renamed to OS or System?

import_computer_api_code = """
import os
os.environ["INTERPRETER_COMPUTER_API"] = "False" # To prevent infinite recurring import of the computer API

import time
import datetime
from interpreter import interpreter

computer = interpreter.computer
""".strip()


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


class _RunAdmission:
    """Atomically verify a run still owns its runtime before backend dispatch."""

    def __init__(self, terminal, language, runtime, run_token):
        self._terminal = terminal
        self._language = language
        self._runtime = runtime
        self._run_token = run_token

    def _is_current_locked(self):
        terminal = self._terminal
        return (
            terminal._active_languages.get(self._language) is self._runtime
            and terminal._active_run_tokens.get(self._language) is self._run_token
        )

    def is_current(self):
        with self._terminal._run_lock:
            return self._is_current_locked()

    def dispatch(self, callback):
        """Run callback under the launch lock only while this run still owns it."""
        with self._terminal._run_lock:
            if not self._is_current_locked():
                return False
            callback()
            return True


class _PreparedRun:
    """Iterator wrapper that revokes its pending launch token even if never started."""

    def __init__(self, generator, discard_pending):
        self._generator = generator
        self._discard_pending = discard_pending

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._generator)

    def send(self, value):
        return self._generator.send(value)

    def throw(self, *args):
        try:
            return self._generator.throw(*args)
        finally:
            # An unstarted generator closes without running consume(), so
            # revoke the pending launch token even when throw() never starts it.
            self._discard_pending()

    def close(self):
        try:
            self._generator.close()
        finally:
            self._discard_pending()

    def __del__(self):
        try:
            self._discard_pending()
        except Exception:
            pass


class Terminal:
    def __init__(self, computer):
        _LIVE_TERMINALS.add(self)
        self.computer = computer
        self.languages = [
            Ruby,
            Python,
            Shell,
            JavaScript,
            HTML,
            AppleScript,
            R,
            PowerShell,
            React,
            Java,
        ]
        self._active_languages = {}
        self._active_run_tokens = {}
        # A prepared stream is not allowed to take cancellation ownership from
        # an already-running stream until iteration actually starts.
        self._pending_run_tokens = {}
        self._run_lock = threading.RLock()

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

    def get_language(self, language):
        for lang in self.languages:
            if language.lower() == lang.name.lower() or (
                hasattr(lang, "aliases")
                and language.lower() in (alias.lower() for alias in lang.aliases)
            ):
                return lang
        return None

    def canonical_language(self, language):
        """Resolve an alias to the language's primary name, lowercased.

        "bash" -> "shell", "py" -> "python". Unknown languages pass through
        unchanged so the caller's existing error handling still applies.
        """
        lang_class = self.get_language(language)
        if lang_class is None:
            return language
        return lang_class.name.lower()

    def run(self, language, code, stream=False, display=False):
        # Normalize aliases ("bash" -> "shell", "py" -> "python") so aliased
        # blocks share one persistent process and hit the exact-name checks
        # below (#323).
        language = self.canonical_language(language)
        # Shortcut a bare `apt install <one package>`. A compound or
        # multi-package command must run in the shell: taking the last token
        # would install only one of them and silently skip the rest.
        apt_install = re.fullmatch(
            r"apt(?:-get)?[ \t]+install[ \t]+(?:-y[ \t]+)?"
            r"([A-Za-z0-9][A-Za-z0-9+._:/=~-]*)",
            code.strip(),
        )
        if language == "shell" and apt_install:
            package = apt_install.group(1)
            if self.sudo_install(package):
                return [{"type": "console", "format": "output", "content": f"Package {package} installed successfully."}]
            else:
                return [{"type": "console", "format": "output", "content": f"Failed to install package {package}."}]

        initializations = self._python_initializations(language, code)

        if stream == False:
            for flag_name, _ in initializations:
                setattr(self.computer, flag_name, True)
            for _, initialize in initializations:
                initialize()
            # If stream == False, *pull* from _streaming_run.
            output_messages = []
            for chunk in self._streaming_run(language, code, display=display):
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
            # Automatic Python setup can block (for example a skill import
            # waiting on the kernel), so a streaming launch defers it until
            # consumption can register and recheck the run's reset token.
            if initializations:
                return self._streaming_run(
                    language, code, display=display, initializations=initializations
                )
            return self._streaming_run(language, code, display=display)

    def _python_initializations(self, language, code):
        if language != "python":
            return []
        initializations = []
        if (
            self.computer.import_computer_api
            and not self.computer._has_imported_computer_api
            and "computer" in code
            and os.getenv("INTERPRETER_COMPUTER_API", "True") != "False"
        ):
            def import_computer_api():
                # Give it access to the computer via Python
                time.sleep(0.5)
                self.computer.run(
                    language="python",
                    code=import_computer_api_code,
                    display=self.computer.verbose,
                )

            initializations.append(
                ("_has_imported_computer_api", import_computer_api)
            )
        if self.computer.import_skills and not self.computer._has_imported_skills:
            initializations.append(
                ("_has_imported_skills", self.computer.skills.import_skills)
            )
        return initializations

    def _streaming_run(self, language, code, display=False, initializations=None):
        with self._run_lock:
            if language not in self._active_languages:
                # Get the language. Pass in self.computer *if it takes a single argument*
                # but pass in nothing if not. This makes custom languages easier to add / understand.
                lang_class = self.get_language(language)
                if lang_class.__init__.__code__.co_argcount > 1:
                    self._active_languages[language] = lang_class(self.computer)
                else:
                    self._active_languages[language] = lang_class()
            runtime = self._active_languages[language]
            run_token = object()
            self._pending_run_tokens.setdefault(language, {})[run_token] = runtime

        def discard_pending():
            with self._run_lock:
                pending = self._pending_run_tokens.get(language)
                if pending is not None and pending.get(run_token) is runtime:
                    pending.pop(run_token, None)
                    if not pending:
                        self._pending_run_tokens.pop(language, None)

        def launch_is_prepared():
            with self._run_lock:
                pending = self._pending_run_tokens.get(language)
                return (
                    pending is not None
                    and pending.get(run_token) is runtime
                    and self._active_languages.get(language) is runtime
                )

        def consume():
            claimed = False
            try:
                serialized_initializations = []
                with self._run_lock:
                    if initializations and not launch_is_prepared():
                        return
                    # Mark both automatic initializers before either runs: the
                    # computer-API import calls back into Terminal.run, and
                    # must not recurse into the other initializer.
                    for flag_name, initialize in initializations or ():
                        if getattr(self.computer, flag_name):
                            continue
                        setattr(self.computer, flag_name, True)
                        serialized_initializations.append(initialize)
                for initialize in serialized_initializations:
                    # Initialization can block on the Python runtime. Run it
                    # outside the lock so reset can still terminate the kernel.
                    if not launch_is_prepared():
                        return
                    initialize()

                with self._run_lock:
                    pending = self._pending_run_tokens.get(language)
                    launch_valid = (
                        pending is not None
                        and pending.get(run_token) is runtime
                        and self._active_languages.get(language) is runtime
                    )
                    if pending is not None:
                        pending.pop(run_token, None)
                        if not pending:
                            self._pending_run_tokens.pop(language, None)
                    if launch_valid:
                        self._active_run_tokens[language] = run_token
                        claimed = True
                        admission = _RunAdmission(
                            self, language, runtime, run_token
                        )
                        starter = getattr(runtime, "begin_run", None)
                        if callable(starter):
                            runtime_stream = starter(code, admission)
                        else:
                            runtime_stream = runtime.run(code)
                        runtime_iterator = iter(runtime_stream)
                if not launch_valid:
                    return

                for chunk in runtime_iterator:
                    # self.format_to_recipient can format some messages as having a certain recipient.
                    # Here we add that to the LMC messages:
                    if chunk["type"] == "console" and chunk.get("format") == "output":
                        recipient, content = parse_for_recipient(chunk["content"])
                        if recipient:
                            chunk["recipient"] = recipient
                            chunk["content"] = content

                        # Sometimes, we want to hide the traceback to preserve tokens.
                        # (is this a good idea?)
                        if "@@@HIDE_TRACEBACK@@@" in content:
                            chunk["content"] = (
                                "Stopping execution.\n\n"
                                + content.split("@@@HIDE_TRACEBACK@@@")[-1].strip()
                            )

                    yield chunk

                    # Print it also if display = True
                    if (
                        display
                        and chunk.get("format") != "active_line"
                        and chunk.get("content")
                    ):
                        print(chunk["content"], end="")

            except GeneratorExit:
                # Only stop the runtime this run owns. A stale response stream
                # closing after a replacement started must not interrupt it, and a
                # reset may already have terminated and removed the runtime.
                if claimed:
                    with self._run_lock:
                        if self._active_run_tokens.get(language) is run_token:
                            current_runtime = self._active_languages.get(language)
                            if current_runtime is not None:
                                current_runtime.stop()
            finally:
                if claimed:
                    with self._run_lock:
                        if self._active_run_tokens.get(language) is run_token:
                            self._active_run_tokens.pop(language, None)
                else:
                    discard_pending()

        return _PreparedRun(consume(), discard_pending)

    def stop(self):
        with self._run_lock:
            languages = list(self._active_languages.values())
        for language in languages:
            language.stop()

    def invalidate_pending_runs(self):
        """Revoke prepared launches that belong to a replaced conversation."""
        with self._run_lock:
            self._pending_run_tokens.clear()

    def terminate(self):
        with self._run_lock:
            # Revoke prepared launches before shutdown: if a runtime's
            # terminate() raises, a later consume must not launch it.
            self._pending_run_tokens.clear()
            for language_name in list(self._active_languages.keys()):
                language = self._active_languages[language_name]
                if language is not None:
                    # Keep the run token until shutdown succeeds so an
                    # interrupted terminate leaves the stream able to stop the
                    # still-registered runtime.
                    language.terminate()
                del self._active_languages[language_name]
                self._active_run_tokens.pop(language_name, None)
            self._pending_run_tokens.clear()
