import atexit
import contextlib
import contextvars
import inspect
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


def _stop_claimed_runtime(runtime, run_token):
    """Stop only the request owned by one run token when the runtime supports it."""
    stop_run = getattr(runtime, "stop_run", None)
    if run_token is not None and callable(stop_run):
        stop_run(run_token)
    else:
        runtime.stop()


def _terminate_live_terminals():
    for terminal in list(_LIVE_TERMINALS):
        try:
            terminal.terminate()
        except Exception:
            pass  # exit must never fail because a runtime was already gone


atexit.register(_terminate_live_terminals)


_RUN_LIFECYCLE_UNSET = object()
_SETUP_NOT_SUBMITTED = object()


class _LaunchGuard:
    """Authorization for a pending launch, including nested initialization runs."""

    def __init__(self, terminal, language, runtime, run_token, parent_guard=None):
        self._terminal = terminal
        self._language = language
        self._runtime = runtime
        self._run_token = run_token
        self._parent_guard = parent_guard

    def _is_current_locked(self):
        if (
            self._parent_guard is not None
            and not self._parent_guard._is_current_locked()
        ):
            return False
        terminal = self._terminal
        pending = terminal._pending_run_tokens.get(self._language)
        return (
            pending is not None
            and pending.get(self._run_token) is self._runtime
            and terminal._active_languages.get(self._language) is self._runtime
        )

    def is_current(self):
        with self._terminal._run_lock:
            return self._is_current_locked()


class _RunAdmission:
    """Atomically verify a run still owns its runtime before backend dispatch.

    A prepared run remains revocable until it actually dispatches work. Only
    then does it replace the active cancellation owner; if it never dispatches,
    the predecessor keeps its token.
    """

    def __init__(
        self,
        terminal,
        language,
        runtime,
        run_token,
        parent_guard=None,
        conversation_lifecycle=_RUN_LIFECYCLE_UNSET,
    ):
        self._terminal = terminal
        self._language = language
        self._runtime = runtime
        self._run_token = run_token
        self._parent_guard = parent_guard
        self._conversation_lifecycle = conversation_lifecycle
        self._activated = False
        self._submitted = False
        self._previous_run_token = None
        self._rejected_for_teardown = False

    def _is_current_locked(self):
        if (
            self._parent_guard is not None
            and not self._parent_guard._is_current_locked()
        ):
            return False
        terminal = self._terminal
        if terminal._active_languages.get(self._language) is not self._runtime:
            pending = getattr(terminal, "_pending_run_tokens", {}).get(
                self._language
            )
            if (
                pending is not None
                and pending.get(self._run_token) is self._runtime
                and any(
                    item[1] is self._runtime
                    for item in getattr(terminal, "_detached_languages", ())
                )
            ):
                self._rejected_for_teardown = True
            return False
        active_token = terminal._active_run_tokens.get(self._language)
        if active_token is self._run_token:
            return True
        active_guard = getattr(terminal, "_run_admissions", {}).get(active_token)
        while active_guard is not None:
            if active_guard is self:
                return True
            active_guard = getattr(active_guard, "_parent_guard", None)
        pending = getattr(terminal, "_pending_run_tokens", {}).get(self._language)
        return pending is not None and pending.get(self._run_token) is self._runtime

    def is_current(self):
        with self._terminal._run_lock:
            return self._is_current_locked()

    def rejected_for_teardown(self):
        with self._terminal._run_lock:
            return self._rejected_for_teardown

    def was_dispatched(self):
        """Return whether this launch reached backend dispatch."""
        with self._terminal._run_lock:
            return self._activated

    def _report_submission_locked(self):
        self._submitted = True

    def was_submitted(self):
        """Return whether the backend accepted this launch without activating it."""
        with self._terminal._run_lock:
            return self._activated or self._submitted

    @contextlib.contextmanager
    def nested_run_context(self):
        """Keep preprocessing inside this launch's nested setup scope."""
        tokens = _enter_nested_run_context(self, self._conversation_lifecycle)
        try:
            yield
        finally:
            _reset_nested_run_context(tokens)

    def run_if_current(self, callback):
        """Change shared state only while this run still owns its launch token."""
        with self._terminal._run_lock:
            if not self._is_current_locked():
                return False
            callback()
            return True

    def run_if_active(self, callback):
        """Run cancellation under the lock only if this run owns active dispatch.

        Cancellation targets an already submitted request, so it remains valid
        even if a conversation replacement cleared the parent's pending token.
        """
        with self._terminal._run_lock:
            if (
                self._terminal._active_languages.get(self._language)
                is not self._runtime
            ):
                return False
            if (
                self._terminal._active_run_tokens.get(self._language)
                is not self._run_token
            ):
                return False
            callback()
            return True

    def run_if_inflight_submission(self, callback):
        """Run cancellation for a write that has not activated its admission yet.

        A blocking stdin write keeps the launch pending until bytes reach the
        pipe. Revocation can clear that pending token while the writer still
        owns its runtime, so cancellation is authorized by runtime ownership
        rather than by an active token. Reset claims the mapping before
        terminating the runtime, which makes this check reject a runtime that
        reset has already taken over.
        """
        with self._terminal._run_lock:
            active = self._terminal._active_languages.get(self._language)
            if active is self._runtime:
                callback()
                return True
            if active is not None:
                return False
            if any(
                item[1] is self._runtime
                for item in self._terminal._detached_languages
            ):
                callback()
                return True
            return False

    def _activate_locked(self):
        terminal = self._terminal
        already_active = (
            self._activated
            and terminal._active_run_tokens.get(self._language) is self._run_token
        )
        pending = terminal._pending_run_tokens.get(self._language)
        if pending is not None:
            # A dispatch supersedes other unsubmitted launches on this runtime.
            # Every still-current ancestor stays authorized while its nested
            # initializer runs, so the outer block can resume afterward.
            allowed = {self._run_token}
            guard = self._parent_guard
            while guard is not None:
                allowed.add(guard._run_token)
                guard = guard._parent_guard
            if self._parent_guard is None:
                # Some callers activate after submission and dispatch activates
                # the same admission again. A repeated activation must not
                # revoke newer prepared runs, so only the first dispatch
                # supersedes older launches.
                if not already_active:
                    # A user block supersedes older launches. Keep newer
                    # prepared runs so sequential callers that prepared B after
                    # A can still consume B; an internal initializer dispatch
                    # leaves unrelated Python blocks waiting for setup instead
                    # of revoking them.
                    dispatch_order = terminal._pending_run_order.get(
                        self._run_token
                    )
                    for token in list(pending):
                        if token in allowed:
                            continue
                        token_order = terminal._pending_run_order.get(token)
                        if (
                            dispatch_order is None
                            or token_order is None
                            or token_order < dispatch_order
                        ):
                            pending.pop(token, None)
                            terminal._pending_run_order.pop(token, None)
                            terminal._pending_run_conversations.pop(token, None)
                pending.pop(self._run_token, None)
                terminal._pending_run_order.pop(self._run_token, None)
                terminal._pending_run_conversations.pop(self._run_token, None)
            else:
                pending.pop(self._run_token, None)
                terminal._pending_run_order.pop(self._run_token, None)
                terminal._pending_run_conversations.pop(self._run_token, None)
            if not pending:
                terminal._pending_run_tokens.pop(self._language, None)
        if not self._activated:
            self._previous_run_token = terminal._active_run_tokens.get(
                self._language
            )
            previous_runtime = (
                terminal._run_token_runtimes.get(self._previous_run_token)
                if self._previous_run_token is not None
                else None
            )
            terminal._run_predecessors[self._run_token] = (
                self._previous_run_token,
                previous_runtime,
            )
            self._activated = True
        terminal._active_run_tokens[self._language] = self._run_token

    def dispatch(self, callback):
        """Run callback under the launch lock only while this run still owns it."""
        with self._terminal._run_lock:
            if not self._is_current_locked():
                return False
            callback()
            self._activate_locked()
            return True


class _PreparedRun:
    """Iterator wrapper that revokes its pending launch token even if never started."""

    def __init__(self, generator, discard_pending):
        self._generator = generator
        self._discard_pending = discard_pending
        self._started = False
        self._finished = False

    def __iter__(self):
        return self

    def _generator_finished(self):
        if inspect.isgenerator(self._generator):
            return inspect.getgeneratorstate(self._generator) == inspect.GEN_CLOSED
        return self._finished

    def _discard_pending_if_inactive(self):
        # A close()/throw() rejected because another thread is advancing the
        # generator must leave its live-run metadata in place. The pending
        # token may only be revoked while never started or after the generator
        # has actually ended.
        if not self._started or self._generator_finished():
            self._discard_pending()

    def __next__(self):
        self._started = True
        try:
            return next(self._generator)
        except StopIteration:
            self._finished = True
            raise
        finally:
            self._discard_pending_if_inactive()

    def send(self, value):
        self._started = True
        try:
            return self._generator.send(value)
        except StopIteration:
            self._finished = True
            raise
        finally:
            self._discard_pending_if_inactive()

    def throw(self, *args):
        self._started = True
        try:
            return self._generator.throw(*args)
        except StopIteration:
            self._finished = True
            raise
        finally:
            # An unstarted generator closes without running consume(), so
            # revoke the pending launch token even when throw() never starts it.
            self._discard_pending_if_inactive()

    def close(self):
        try:
            self._generator.close()
        except StopIteration:
            self._finished = True
            raise
        finally:
            self._discard_pending_if_inactive()

    def __del__(self):
        try:
            self._discard_pending_if_inactive()
        except Exception:
            pass


def _uses_admission_starter(runtime):
    """Use begin_run only when a custom language run() override does not own it."""
    begin_run = getattr(runtime, "begin_run", None)
    if not callable(begin_run):
        return False
    instance_attrs = getattr(runtime, "__dict__", None)
    if isinstance(instance_attrs, dict) and callable(instance_attrs.get("run")):
        # An instance-level run() replacement takes the custom hook path too.
        return False
    mro = type(runtime).__mro__

    def owner(name):
        for index, cls in enumerate(mro):
            if name in cls.__dict__:
                return index
        return None

    run_owner = owner("run")
    begin_owner = owner("begin_run")
    if run_owner is not None and (begin_owner is None or run_owner < begin_owner):
        # A subclass replaced run(): routing through an inherited begin_run
        # would silently bypass that override.
        return False
    return True

_NESTED_RUN_GUARD = contextvars.ContextVar(
    "open_interpreter_nested_run_guard", default=None
)
_NESTED_RUN_LIFECYCLE = contextvars.ContextVar(
    "open_interpreter_nested_run_lifecycle", default=_RUN_LIFECYCLE_UNSET
)
_DELEGATED_TERMINATE_TERMINALS = contextvars.ContextVar(
    "open_interpreter_delegated_terminate_terminals", default=frozenset()
)


def _enter_nested_run_context(guard, conversation_lifecycle):
    """Mark a call as setup owned by the outer launch without losing lifecycle."""
    guard_token = _NESTED_RUN_GUARD.set(guard)
    lifecycle_token = None
    if conversation_lifecycle is not _RUN_LIFECYCLE_UNSET:
        lifecycle_token = _NESTED_RUN_LIFECYCLE.set(conversation_lifecycle)
    return guard_token, lifecycle_token


def _reset_nested_run_context(tokens):
    guard_token, lifecycle_token = tokens
    if lifecycle_token is not None:
        _NESTED_RUN_LIFECYCLE.reset(lifecycle_token)
    _NESTED_RUN_GUARD.reset(guard_token)


def _admitted_generator_start(
    generator,
    admission,
    lock,
    conversation_lifecycle=_RUN_LIFECYCLE_UNSET,
    activate=True,
    accept_once_started=False,
):
    """Start a lazy custom run hook before taking over cancellation ownership.

    The first iterator step performs the backend startup, so it runs while the
    launch is still pending and the predecessor keeps cancellation ownership.
    Only once that step yields do we verify this launch is still authorized and
    promote it to active. Both startup and later steps inherit this admission
    as their nested-run guard, so a custom run that calls same-language
    ``computer.run()`` for setup cannot revoke its own launch. ``activate=False``
    keeps a shortcut pending when it must not take ownership of a persistent
    runtime it never dispatches to. ``accept_once_started`` treats a shortcut
    that has begun its side-effecting startup as accepted even if a later
    launch supersedes its pending token while it is blocked.
    """

    def advance():
        context = _enter_nested_run_context(admission, conversation_lifecycle)
        try:
            return next(generator)
        finally:
            _reset_nested_run_context(context)

    def report_submission_locked():
        report = getattr(admission, "_report_submission_locked", None)
        if callable(report):
            report()

    started = False

    def finish_start_locked():
        if admission._is_current_locked():
            if activate:
                admission._activate_locked()
            else:
                report_submission_locked()
            return False
        if accept_once_started and started and not activate:
            report_submission_locked()
            return False
        return True

    with lock:
        if not admission._is_current_locked():
            return
    started = True
    try:
        first = advance()
    except StopIteration:
        # A silent generator has already completed its backend startup; if it
        # is still current, promote the launch just as a yielding start would.
        with lock:
            finish_start_locked()
        return
    with lock:
        revoked = finish_start_locked()
    if revoked:
        close_generator = getattr(generator, "close", None)
        if callable(close_generator):
            try:
                close_generator()
            except Exception:
                pass
        return
    try:
        yield first
        while True:
            try:
                chunk = advance()
            except StopIteration:
                return
            yield chunk
    finally:
        close_generator = getattr(generator, "close", None)
        if callable(close_generator):
            try:
                close_generator()
            except Exception:
                pass


def _guard_chain_tokens(guard):
    """Return run tokens for a guard and all of its still-authorized ancestors."""
    tokens = set()
    while guard is not None:
        tokens.add(guard._run_token)
        guard = guard._parent_guard
    return tokens


class _TerminateClaims(list):
    """Runtimes claimed by one reset, tagged with its generation."""

    def __init__(self, items=(), generation=0):
        super().__init__(items)
        self.generation = generation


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
        # Run tokens whose runtimes are currently claimed for terminate(), and
        # tokens whose streams closed while that teardown owned them. Closing a
        # stream cannot stop a runtime another thread is terminating, but a
        # failed teardown must still honor that close request.
        self._teardown_run_tokens = {}
        self._closed_during_teardown_run_tokens = set()
        # Runtimes detached while their closing stream stops them, tracked until
        # they are restored or terminal teardown can dispose of them.
        self._detached_languages = []
        # A prepared stream is not allowed to take cancellation ownership from
        # an already-running stream until iteration actually starts.
        self._pending_run_tokens = {}
        # Preparation order lets a user dispatch revoke only older prepared
        # runs, and the conversation map marks launches owned by a chat turn so
        # conversation replacement leaves direct Computer callers untouched.
        self._prepared_run_sequence = 0
        self._pending_run_order = {}
        self._pending_run_conversations = {}
        self._run_lock = threading.RLock()
        # Wakes concurrent launches waiting for another launch to finish setup
        # on the runtime they are about to execute in.
        self._initialization_condition = threading.Condition(self._run_lock)
        # Flags currently being initialized, mapped to the runtime that owns
        # each claim. A reset replaces the runtime, so its successor may start
        # setup before the old callback exits without the old callback
        # clearing the new claim.
        self._initializing_flags = {}
        # Active admissions by run token, so an ancestor that yields to a
        # nested launch remains authorized while the descendant owns dispatch.
        self._run_admissions = {}
        # Run tokens whose consuming streams are still open, so a completed
        # successor can restore a still-live predecessor's cancellation owner.
        self._live_run_tokens = set()
        # Predecessor links survive a run finishing so a later successor can
        # walk past a closed run to the nearest still-live cancellation owner
        # for the same runtime rather than an older runtime replaced by reset.
        self._run_predecessors = {}
        self._run_token_runtimes = {}
        # Successful resets advance this serial even when no runtime is mapped,
        # so a failed overlapping teardown cannot republish a pre-reset runtime.
        self._terminate_generation = 0
        # A runtime retained after a failed teardown superseded by a later reset
        # remains stoppable by the stream that owns this token, but cannot be
        # selected as the active language again.
        self._detached_run_tokens = {}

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

    def _streaming_sudo_install(self, package):
        """Defer the blocking installer until a streaming caller iterates."""
        if self.sudo_install(package):
            yield {"type": "console", "format": "output", "content": f"Package {package} installed successfully."}
        else:
            yield {"type": "console", "format": "output", "content": f"Failed to install package {package}."}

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

    def run(
        self,
        language,
        code,
        stream=False,
        display=False,
        conversation_lifecycle=_RUN_LIFECYCLE_UNSET,
        _on_submit=None,
        _launch_is_current=None,
    ):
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
            if not stream:
                if _on_submit is not None:
                    _on_submit()
                if self.sudo_install(package):
                    return [{"type": "console", "format": "output", "content": f"Package {package} installed successfully."}]
                else:
                    return [{"type": "console", "format": "output", "content": f"Failed to install package {package}."}]

        initializations = self._python_initializations(language, code)
        parent_guard = _NESTED_RUN_GUARD.get()
        extra = {}
        if initializations:
            extra["initializations"] = initializations
        if parent_guard is not None:
            extra["parent_guard"] = parent_guard
        if conversation_lifecycle is _RUN_LIFECYCLE_UNSET:
            conversation_lifecycle = _NESTED_RUN_LIFECYCLE.get()
        if conversation_lifecycle is not _RUN_LIFECYCLE_UNSET:
            extra["conversation_lifecycle"] = conversation_lifecycle
        if _on_submit is not None:
            extra["on_submit"] = _on_submit
        if _launch_is_current is not None:
            extra["_launch_is_current"] = _launch_is_current

        if language == "shell" and apt_install and stream:
            return self._streaming_run(
                language,
                code,
                display=display,
                package_install=package,
                **extra,
            )

        if stream == False:
            # Pull from the same prepared launch the streaming path uses, so
            # queued initializers share lifecycle and revocation checks.
            output_messages = []
            for chunk in self._streaming_run(
                language, code, display=display, **extra
            ):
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
            return self._streaming_run(language, code, display=display, **extra)

    def _python_initializations(self, language, code):
        if language != "python":
            return []
        from ...utils.run_capabilities import supports_submission_callback

        initializations = []
        with self._run_lock:
            computer_api_done = self.computer._has_imported_computer_api
            skills_done = self.computer._has_imported_skills
        if (
            self.computer.import_computer_api
            and not computer_api_done
            and "computer" in code
            and os.getenv("INTERPRETER_COMPUTER_API", "True") != "False"
        ):
            def import_computer_api():
                # Give it access to the computer via Python
                if (
                    not self.computer.import_computer_api
                    or "computer" not in code
                    or os.getenv("INTERPRETER_COMPUTER_API", "True") == "False"
                ):
                    return False
                time.sleep(0.5)
                if not supports_submission_callback(self.computer.run):
                    # Legacy run callables have no acceptance signal to wait
                    # for; preserve their normal-return success semantics.
                    self.computer.run(
                        language="python",
                        code=import_computer_api_code,
                        display=self.computer.verbose,
                    )
                    return True
                submitted = []
                self.computer.run(
                    language="python",
                    code=import_computer_api_code,
                    display=self.computer.verbose,
                    _on_submit=lambda: submitted.append(True),
                )
                if not submitted:
                    return _SETUP_NOT_SUBMITTED
                return True

            import_computer_api._oi_builtin_setup = True
            initializations.append(
                ("_has_imported_computer_api", import_computer_api)
            )
        if self.computer.import_skills and not skills_done:
            def import_skills():
                if not self.computer.import_skills:
                    return False
                return self.computer.skills.import_skills()

            import_skills._oi_builtin_setup = True
            initializations.append(("_has_imported_skills", import_skills))
        return initializations

    def _streaming_run(
        self,
        language,
        code,
        display=False,
        initializations=None,
        parent_guard=None,
        conversation_lifecycle=_RUN_LIFECYCLE_UNSET,
        package_install=None,
        on_submit=None,
        _launch_is_current=None,
    ):
        if conversation_lifecycle is _RUN_LIFECYCLE_UNSET:
            conversation_lifecycle = _NESTED_RUN_LIFECYCLE.get()
        with self._run_lock:
            if parent_guard is not None and not parent_guard._is_current_locked():
                # A nested initialization request that outlived a reset must
                # not construct or warm up the runtime the reset just removed.
                return iter(())
            runtime = self._active_languages.get(language)

        newly_constructed = False
        if runtime is None:
            # Construct outside the launch lock: container/kernel startup can
            # block on readiness, and reset() must still acquire this lock to
            # revoke the response and terminate runtimes.
            lang_class = self.get_language(language)
            if lang_class.__init__.__code__.co_argcount > 1:
                runtime = lang_class(self.computer)
            else:
                runtime = lang_class()
            newly_constructed = True

        stale_runtime = None
        with self._run_lock:
            revoked = parent_guard is not None and not parent_guard._is_current_locked()
            if not revoked and _launch_is_current is not None:
                revoked = not _launch_is_current()
            if revoked:
                if newly_constructed:
                    stale_runtime = runtime
                runtime = None
            else:
                existing = self._active_languages.get(language)
                if existing is not None and existing is not runtime:
                    if newly_constructed:
                        stale_runtime = runtime
                    runtime = existing
                elif existing is None:
                    if not newly_constructed:
                        # The cached runtime this launch selected was removed
                        # while waiting for the lock (typically by a concurrent
                        # terminate). It is no longer owned by this launch;
                        # reject rather than republishing a torn-down runtime.
                        runtime = None
                    else:
                        self._active_languages[language] = runtime
                        if language == "python":
                            # A replacement Python runtime has not imported
                            # setup yet; keeping the predecessor's flags would
                            # skip it.
                            self.computer._has_imported_computer_api = False
                            self.computer._has_imported_skills = False
                if runtime is not None:
                    run_token = object()
                    self._prepared_run_sequence += 1
                    self._pending_run_order[run_token] = (
                        self._prepared_run_sequence
                    )
                    if conversation_lifecycle is not _RUN_LIFECYCLE_UNSET:
                        self._pending_run_conversations[run_token] = (
                            conversation_lifecycle
                        )
                    self._pending_run_tokens.setdefault(language, {})[
                        run_token
                    ] = runtime
                    self._run_token_runtimes[run_token] = runtime

        if stale_runtime is not None:
            terminate = getattr(stale_runtime, "terminate", None)
            if not callable(terminate):
                terminate = getattr(stale_runtime, "stop", None)
            if callable(terminate):
                try:
                    terminate()
                except BaseException as exc:
                    with self._run_lock:
                        self._retain_detached_language_locked(
                            language, stale_runtime
                        )
                    if not isinstance(exc, Exception):
                        raise
                else:
                    with self._run_lock:
                        self._forget_detached_language_locked(stale_runtime)
        if runtime is None:
            return iter(())

        launch_guard = _LaunchGuard(
            self, language, runtime, run_token, parent_guard=parent_guard
        )

        def discard_pending():
            with self._run_lock:
                pending = self._pending_run_tokens.get(language)
                if pending is not None and pending.get(run_token) is runtime:
                    pending.pop(run_token, None)
                    if not pending:
                        self._pending_run_tokens.pop(language, None)
                self._pending_run_order.pop(run_token, None)
                self._pending_run_conversations.pop(run_token, None)
                self._run_token_runtimes.pop(run_token, None)

        def launch_is_prepared_locked():
            if (
                parent_guard is not None
                and not parent_guard._is_current_locked()
            ):
                return False
            pending = self._pending_run_tokens.get(language)
            return (
                pending is not None
                and pending.get(run_token) is runtime
                and self._active_languages.get(language) is runtime
            )

        def launch_is_prepared():
            with self._run_lock:
                return launch_is_prepared_locked()

        def detached_for_teardown_locked():
            pending = self._pending_run_tokens.get(language)
            return (
                pending is not None
                and pending.get(run_token) is runtime
                and any(
                    item[1] is runtime for item in self._detached_languages
                )
            )

        def teardown_rejected_chunk():
            return {
                "type": "console",
                "format": "output",
                "content": (
                    "Could not submit code: the runtime was detached for "
                    "teardown before this launch could start."
                ),
            }

        def consume():
            admission = None
            in_progress_flags = []
            claimed_runtime = None
            submission_acknowledged = False

            def acknowledge_submission():
                nonlocal submission_acknowledged
                if on_submit is None or submission_acknowledged:
                    return
                submission_acknowledged = True
                on_submit()
            with self._run_lock:
                self._live_run_tokens.add(run_token)
            try:
                selected = []
                if initializations or language == "python":
                    while True:
                        teardown_rejected = False
                        with self._run_lock:
                            if not launch_is_prepared_locked():
                                teardown_rejected = detached_for_teardown_locked()
                            else:
                                candidates = [
                                    (flag_name, initialize)
                                    for flag_name, initialize in (initializations or [])
                                    if not getattr(
                                        initialize, "_oi_builtin_setup", False
                                    )
                                ]
                                if language == "python":
                                    # Re-select built-in setup from the current
                                    # settings; earlier built-in selections may be
                                    # obsolete. Explicit callbacks stay separate.
                                    candidates.extend(
                                        self._python_initializations(language, code)
                                    )
                                deduplicated = {}
                                for flag_name, initialize in candidates:
                                    deduplicated.setdefault(flag_name, initialize)

                                authorized_chain = _guard_chain_tokens(parent_guard)
                                waiting = False
                                proposed = []
                                for flag_name, initialize in deduplicated.items():
                                    if getattr(self.computer, flag_name, False):
                                        continue
                                    claim = self._initializing_flags.get(flag_name)
                                    if claim is not None:
                                        claim_runtime, claim_token = claim
                                        if claim_runtime is runtime:
                                            if claim_token in authorized_chain:
                                                # Re-entrant import from the same
                                                # initializer launch chain.
                                                continue
                                            # An unrelated block on the same kernel
                                            # must wait rather than run before setup.
                                            waiting = True
                                            break
                                    proposed.append((flag_name, initialize))
                                if waiting:
                                    self._initialization_condition.wait(timeout=0.05)
                                    continue
                                for flag_name, _initialize in proposed:
                                    # Mark in progress before running the callback;
                                    # the completed flag is only set after it returns.
                                    self._initializing_flags[flag_name] = (
                                        runtime,
                                        run_token,
                                    )
                                    in_progress_flags.append(flag_name)
                                if proposed:
                                    self._initialization_condition.notify_all()
                                selected = proposed
                                break
                        if teardown_rejected:
                            yield teardown_rejected_chunk()
                            return
                        if not launch_is_prepared():
                            return
                    for flag_name, initialize in selected:
                        if not launch_is_prepared():
                            with self._run_lock:
                                teardown_rejected = detached_for_teardown_locked()
                            if teardown_rejected:
                                yield teardown_rejected_chunk()
                            return
                        context = _enter_nested_run_context(
                            launch_guard, conversation_lifecycle
                        )
                        try:
                            performed = initialize()
                        finally:
                            _reset_nested_run_context(context)
                        teardown_rejected = False
                        setup_not_submitted = False
                        with self._run_lock:
                            if not launch_is_prepared_locked():
                                teardown_rejected = detached_for_teardown_locked()
                            else:
                                if performed is _SETUP_NOT_SUBMITTED:
                                    setup_not_submitted = True
                                elif performed is not False:
                                    setattr(self.computer, flag_name, True)
                                if self._initializing_flags.get(flag_name) == (
                                    runtime,
                                    run_token,
                                ):
                                    self._initializing_flags.pop(flag_name, None)
                                    self._initialization_condition.notify_all()
                                in_progress_flags.remove(flag_name)
                        if teardown_rejected:
                            yield teardown_rejected_chunk()
                            return
                        if setup_not_submitted:
                            return
                        if not launch_is_prepared():
                            return

                teardown_rejected = False
                with self._run_lock:
                    launch_prepared = launch_is_prepared_locked()
                    if not launch_prepared:
                        teardown_rejected = detached_for_teardown_locked()
                if teardown_rejected:
                    yield teardown_rejected_chunk()
                    return
                if not launch_prepared:
                    return

                admission = _RunAdmission(
                    self,
                    language,
                    runtime,
                    run_token,
                    parent_guard=parent_guard,
                    conversation_lifecycle=conversation_lifecycle,
                )
                with self._run_lock:
                    self._run_admissions[run_token] = admission
                deferred_activation = False
                yielded_output = False
                if package_install is not None:
                    # Defer the blocking installer until iteration while keeping
                    # it revocable as a prepared launch for terminate/reset.
                    runtime_stream = self._streaming_sudo_install(package_install)
                    runtime_iterator = iter(runtime_stream)
                    runtime_iterator = _admitted_generator_start(
                        runtime_iterator,
                        admission,
                        self._run_lock,
                        conversation_lifecycle=conversation_lifecycle,
                        activate=False,
                        accept_once_started=True,
                    )
                elif _uses_admission_starter(runtime):
                    # begin_run dispatches backend work through the admission,
                    # which checks ownership under _run_lock. Calling it outside
                    # the lock keeps reset responsive during kernel waits.
                    runtime_stream = runtime.begin_run(code, admission)
                    runtime_iterator = iter(runtime_stream)
                else:
                    # A custom language overriding run() keeps its own hook.
                    # Call it outside the launch lock: a blocking custom run hook
                    # must not prevent reset/stop from acquiring the lock and
                    # cancelling the runtime. Verify ownership immediately before
                    # and after the call. A generator body does not start on
                    # call, so keep its token revocable until iteration begins.
                    with self._run_lock:
                        current = admission._is_current_locked()
                        teardown_rejected = admission._rejected_for_teardown
                    if not current:
                        if teardown_rejected:
                            yield teardown_rejected_chunk()
                        return
                    # Eager custom hooks can perform same-language setup before
                    # returning their iterator. Keep those nested launches
                    # owned by this pending admission instead of letting them
                    # supersede it, while still leaving the call unlocked.
                    context = _enter_nested_run_context(
                        admission, conversation_lifecycle
                    )
                    try:
                        runtime_stream = runtime.run(code)
                    finally:
                        _reset_nested_run_context(context)
                    if inspect.isgenerator(runtime_stream):
                        deferred_activation = True
                    else:
                        with self._run_lock:
                            if not admission._is_current_locked():
                                revoked = True
                                teardown_rejected = admission._rejected_for_teardown
                            else:
                                revoked = False
                                teardown_rejected = False
                                admission._activate_locked()
                        if revoked:
                            close_stream = getattr(runtime_stream, "close", None)
                            if callable(close_stream):
                                try:
                                    close_stream()
                                except Exception:
                                    pass
                            if teardown_rejected:
                                yield teardown_rejected_chunk()
                            return
                    runtime_iterator = iter(runtime_stream)
                    if deferred_activation:
                        runtime_iterator = _admitted_generator_start(
                            runtime_iterator,
                            admission,
                            self._run_lock,
                            conversation_lifecycle=conversation_lifecycle,
                        )

                for chunk in runtime_iterator:
                    # A backend can reject a revoked launch or fail before
                    # accepting it, and both cases arrive as diagnostic chunks.
                    # Only report submission after the backend actually
                    # accepted this launch.
                    if admission is None or admission.was_submitted():
                        acknowledge_submission()
                    yielded_output = True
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
                if (
                    not submission_acknowledged
                    and admission is not None
                    and admission.was_submitted()
                ):
                    # Accepted code can legitimately produce no chunks.
                    acknowledge_submission()
                if (
                    admission is not None
                    and not yielded_output
                    and admission.rejected_for_teardown()
                ):
                    yield teardown_rejected_chunk()

            except GeneratorExit:
                # Claim and remove the runtime this dispatched run owns before
                # invoking stop(). A stale stream closing after a replacement
                # started must not interrupt it, and a reset may already have
                # removed the runtime. Removing the mapping gives a successor
                # a fresh runtime while this one runs user teardown; calling
                # stop() under _run_lock would deadlock a custom hook whose
                # cleanup worker launches another block.
                with self._run_lock:
                    if self._active_run_tokens.get(language) is run_token:
                        claimed_runtime = self._active_languages.pop(language, None)
                        if claimed_runtime is not None:
                            self._retain_detached_language_locked(
                                language, claimed_runtime, run_token
                            )
                    elif (
                        self._teardown_run_tokens.get(run_token) is runtime
                    ):
                        self._closed_during_teardown_run_tokens.add(run_token)
                    elif self._detached_run_tokens.get(run_token) is runtime:
                        # A runtime restored after a failed teardown that was
                        # superseded by a later reset stays detached. Its own
                        # stream can still stop it, but stop() does not prove
                        # termination; keep it tracked until terminate succeeds.
                        claimed_runtime = runtime
                if claimed_runtime is not None:
                    _stop_claimed_runtime(claimed_runtime, run_token)
            finally:
                with self._run_lock:
                    pending = self._pending_run_tokens.get(language)
                    if (
                        pending is not None
                        and pending.get(run_token) is runtime
                    ):
                        pending.pop(run_token, None)
                        if not pending:
                            self._pending_run_tokens.pop(language, None)
                    self._pending_run_order.pop(run_token, None)
                    self._pending_run_conversations.pop(run_token, None)
                    if self._active_run_tokens.get(language) is run_token:
                        if (
                            claimed_runtime is not None
                            and language not in self._active_languages
                            and any(
                                item[1] is claimed_runtime
                                for item in self._detached_languages
                            )
                        ):
                            # No successor replaced the mapping during stop();
                            # restore the stopped runtime so a still-live
                            # predecessor stream can stop it again when it closes.
                            self._active_languages[language] = claimed_runtime
                            self._detached_languages[:] = [
                                item
                                for item in self._detached_languages
                                if item[1] is not claimed_runtime
                            ]
                        if self._active_languages.get(language) is runtime:
                            previous = self._nearest_live_predecessor_locked(
                                run_token, runtime
                            )
                            if previous is not None:
                                self._active_run_tokens[language] = previous
                            else:
                                self._active_run_tokens.pop(language, None)
                        else:
                            # A successor runtime replaced the mapping while
                            # teardown ran; do not leave our token active.
                            self._active_run_tokens.pop(language, None)
                    if admission is not None:
                        self._run_admissions.pop(run_token, None)
                    removed_claim = False
                    for flag_name in in_progress_flags:
                        if self._initializing_flags.get(flag_name) == (
                            runtime,
                            run_token,
                        ):
                            self._initializing_flags.pop(flag_name, None)
                            removed_claim = True
                    if removed_claim:
                        self._initialization_condition.notify_all()
                    detached_runtime = self._detached_run_tokens.pop(
                        run_token, None
                    )
                    if detached_runtime is runtime and any(
                        item[1] is runtime
                        for item in self._detached_languages
                    ):
                        predecessor = self._nearest_live_predecessor_locked(
                            run_token, runtime
                        )
                        if predecessor is not None:
                            self._detached_run_tokens[predecessor] = runtime
                    self._live_run_tokens.discard(run_token)
                    self._prune_run_token_graph_locked()

        return _PreparedRun(consume(), discard_pending)

    def _prune_run_token_graph_locked(self):
        """Drop run-token links no live or teardown-owned stream can reach."""
        roots = set(self._live_run_tokens)
        roots.update(self._teardown_run_tokens)
        # Splice closed entries out of predecessor chains. Otherwise a long
        # sequence of replacement streams leaves every closed predecessor
        # reachable from the live successor and cleanup scans an ever-growing
        # chain while holding the run lock.
        for token, entry in list(self._run_predecessors.items()):
            previous, previous_runtime = entry
            while previous is not None and previous not in roots:
                previous_entry = self._run_predecessors.get(previous)
                if previous_entry is None:
                    previous = None
                    previous_runtime = None
                    break
                previous, previous_runtime = previous_entry
            self._run_predecessors[token] = (previous, previous_runtime)
        reachable = set()
        pending = list(roots)
        while pending:
            token = pending.pop()
            if token in reachable:
                continue
            reachable.add(token)
            entry = self._run_predecessors.get(token)
            if entry is not None and entry[0] is not None:
                pending.append(entry[0])
        for token in list(self._run_predecessors):
            if token not in reachable:
                self._run_predecessors.pop(token, None)
        pending_tokens = {
            token
            for pending in self._pending_run_tokens.values()
            for token in pending
        }
        for token in list(self._run_token_runtimes):
            if (
                token not in reachable
                and token not in self._live_run_tokens
                and token not in pending_tokens
            ):
                self._run_token_runtimes.pop(token, None)

    def _nearest_live_predecessor_locked(self, run_token, runtime):
        """Return the nearest live predecessor stream on ``runtime``."""
        previous, previous_runtime = self._run_predecessors.get(
            run_token, (None, None)
        )
        while previous is not None:
            if (
                previous in self._live_run_tokens
                and previous_runtime is runtime
            ):
                return previous
            previous, previous_runtime = self._run_predecessors.get(
                previous, (None, None)
            )
        return None

    def _nearest_live_run_token_locked(self, run_token, language):
        """Return ``run_token`` or its nearest live predecessor on ``language``."""
        if run_token in self._live_run_tokens:
            return run_token
        return self._nearest_live_predecessor_locked(run_token, language)

    def _retain_detached_language_locked(
        self, language_name, runtime, run_token=None
    ):
        if not any(item[1] is runtime for item in self._detached_languages):
            self._detached_languages.append((language_name, runtime))
        if run_token is not None:
            self._detached_run_tokens[run_token] = runtime

    def _forget_detached_language_locked(self, runtime):
        self._detached_languages[:] = [
            item for item in self._detached_languages if item[1] is not runtime
        ]
        for token, detached_runtime in list(self._detached_run_tokens.items()):
            if detached_runtime is runtime:
                self._detached_run_tokens.pop(token, None)

    def stop(self):
        with self._run_lock:
            languages = list(self._active_languages.values())
            languages.extend(runtime for _, runtime in self._detached_languages)
        seen = set()
        for language in languages:
            if id(language) in seen:
                continue
            seen.add(id(language))
            language.stop()

    def invalidate_pending_runs(self):
        """Revoke every prepared launch on this terminal."""
        with self._run_lock:
            self._pending_run_tokens.clear()
            self._pending_run_order.clear()
            self._pending_run_conversations.clear()
            self._initialization_condition.notify_all()

    def invalidate_conversation_runs(self):
        """Revoke conversation-owned launches without ending direct callers' prepared work."""
        with self._run_lock:
            for language, pending in list(self._pending_run_tokens.items()):
                for token in list(pending):
                    if token in self._pending_run_conversations:
                        pending.pop(token, None)
                        self._pending_run_order.pop(token, None)
                        self._pending_run_conversations.pop(token, None)
                if not pending:
                    self._pending_run_tokens.pop(language, None)
            self._initialization_condition.notify_all()

    def _claim_runtimes_for_terminate_locked(self):
        """Atomically revoke launches and claim runtimes; hold ``_run_lock``."""
        # Revoke prepared launches before shutdown: if a runtime's
        # terminate() raises, a later consume must not launch it.
        self._pending_run_tokens.clear()
        self._pending_run_order.clear()
        self._pending_run_conversations.clear()
        self._terminate_generation += 1
        claim_generation = self._terminate_generation
        # Claim active runtimes out of the mapping before invoking hooks.
        # A new run therefore constructs a fresh runtime instead of racing
        # a runtime whose teardown is still in progress.
        claims = []
        for language_name in list(self._active_languages.keys()):
            language = self._active_languages.pop(language_name)
            run_token = self._active_run_tokens.pop(language_name, None)
            if language is not None:
                setup_flags = None
                if language_name == "python":
                    setup_flags = (
                        self.computer._has_imported_computer_api,
                        self.computer._has_imported_skills,
                    )
                claims.append(
                    (language_name, language, run_token, False, setup_flags)
                )
        detached = list(self._detached_languages)
        self._detached_languages.clear()
        for language_name, language in detached:
            if all(claim[1] is not language for claim in claims):
                run_token = next(
                    (
                        token
                        for token, detached_runtime in self._detached_run_tokens.items()
                        if detached_runtime is language
                    ),
                    None,
                )
                if run_token is not None:
                    self._detached_run_tokens.pop(run_token, None)
                claims.append((language_name, language, run_token, True, None))
        for _language_name, language, run_token, _detached, _flags in claims:
            if run_token is not None:
                self._teardown_run_tokens[run_token] = language
        self._initialization_condition.notify_all()
        return _TerminateClaims(claims, generation=claim_generation)

    def _finish_teardown_run_tokens_locked(self, claimed_tokens):
        for run_token in claimed_tokens:
            self._teardown_run_tokens.pop(run_token, None)
            self._closed_during_teardown_run_tokens.discard(run_token)
        self._prune_run_token_graph_locked()

    def _terminate_claimed_runtimes(self, claims):
        """Invoke teardown for runtimes claimed under the launch lock."""
        pending = list(claims)
        claim_generation = getattr(claims, "generation", None)
        claimed_tokens = [
            run_token
            for _name, _language, run_token, _detached, _flags in claims
            if run_token is not None
        ]
        try:
            while pending:
                (
                    language_name,
                    language,
                    run_token,
                    detached,
                    setup_flags,
                ) = pending[0]
                # Invoke teardown outside the lock: a custom hook may wait for
                # a cleanup worker that calls computer.run() and needs this
                # terminal's launch lock.
                language.terminate()
                pending.pop(0)
        except BaseException:
            # Keep an interrupted terminate's runtime stoppable by its stream,
            # unless a successor runtime already replaced the mapping. A stream
            # that closed while teardown owned its runtime already made its
            # stop request; honor it before republishing the runtime so a
            # successor cannot dispatch on it and receive that stop.
            deferred_recoveries = []
            try:
                with self._run_lock:
                    superseded = (
                        claim_generation is not None
                        and claim_generation != self._terminate_generation
                    )
                    for (
                        language_name,
                        language,
                        run_token,
                        detached,
                        setup_flags,
                    ) in pending:
                        closed_while_tearing_down = (
                            run_token is not None
                            and run_token
                            in self._closed_during_teardown_run_tokens
                        )
                        deferred_restore = None
                        drop_detached = None
                        if detached or superseded:
                            # A runtime whose teardown failed after a later reset
                            # succeeded must not become selectable again. Keep it
                            # detached and bound to the nearest live stream token
                            # so that stream can still stop it, then drop it.
                            self._retain_detached_language_locked(
                                language_name,
                                language,
                                self._nearest_live_run_token_locked(
                                    run_token, language
                                ),
                            )
                            if closed_while_tearing_down:
                                drop_detached = language_name
                        elif language_name in self._active_languages:
                            # A successor occupied the slot while the hook ran.
                            # Keep that mapping, but retain the displaced runtime
                            # and its live cancellation owner so closing that
                            # stream cannot stop the successor.
                            self._retain_detached_language_locked(
                                language_name,
                                language,
                                self._nearest_live_run_token_locked(
                                    run_token, language
                                ),
                            )
                        elif closed_while_tearing_down:
                            deferred_restore = (
                                language_name,
                                language,
                                run_token,
                                setup_flags,
                                claim_generation,
                            )
                            self._retain_detached_language_locked(
                                language_name, language
                            )
                        else:
                            self._active_languages[language_name] = language
                            if setup_flags is not None:
                                (
                                    self.computer._has_imported_computer_api,
                                    self.computer._has_imported_skills,
                                ) = setup_flags
                            if run_token is not None:
                                restored_token = self._nearest_live_run_token_locked(
                                    run_token, language
                                )
                                if restored_token is not None:
                                    self._active_run_tokens[language_name] = (
                                        restored_token
                                    )
                                else:
                                    self._active_run_tokens.pop(
                                        language_name, None
                                    )
                        if closed_while_tearing_down:
                            deferred_recoveries.append(
                                (
                                    language,
                                    deferred_restore,
                                    drop_detached,
                                    run_token,
                                )
                            )
                    self._initialization_condition.notify_all()
                stop_error = None
                for (
                    language,
                    deferred_restore,
                    drop_detached,
                    deferred_token,
                ) in deferred_recoveries:
                    try:
                        _stop_claimed_runtime(language, deferred_token)
                    except BaseException as exc:
                        if stop_error is None:
                            stop_error = exc
                    finally:
                        if deferred_restore is not None:
                            (
                                language_name,
                                restore_language,
                                run_token,
                                setup_flags,
                                deferred_generation,
                            ) = deferred_restore
                            with self._run_lock:
                                still_detached = any(
                                    item[1] is restore_language
                                    for item in self._detached_languages
                                )
                                if not still_detached:
                                    # A competing terminate claimed the runtime from
                                    # detached_languages while deferred stop ran.
                                    # Do not republish or re-retain it under them.
                                    pass
                                elif (
                                    deferred_generation is not None
                                    and deferred_generation
                                    != self._terminate_generation
                                ):
                                    # A later termination ran while this recovery
                                    # was parked in stop(); its claim generation
                                    # supersedes this restoration, so keep the
                                    # runtime detached for that termination to own.
                                    self._retain_detached_language_locked(
                                        language_name, restore_language
                                    )
                                elif language_name in self._active_languages:
                                    self._retain_detached_language_locked(
                                        language_name, restore_language
                                    )
                                else:
                                    self._forget_detached_language_locked(
                                        restore_language
                                    )
                                    self._active_languages[language_name] = (
                                        restore_language
                                    )
                                    if setup_flags is not None:
                                        (
                                            self.computer._has_imported_computer_api,
                                            self.computer._has_imported_skills,
                                        ) = setup_flags
                                    if run_token is not None:
                                        restored_token = (
                                            self._nearest_live_run_token_locked(
                                                run_token, restore_language
                                            )
                                        )
                                        if restored_token is not None:
                                            self._active_run_tokens[language_name] = (
                                                restored_token
                                            )
                                        else:
                                            self._active_run_tokens.pop(
                                                language_name, None
                                            )
                                    self._initialization_condition.notify_all()
                        elif drop_detached is not None:
                            # stop() is not termination; retain the detached
                            # runtime so a later terminate can still reach it.
                            with self._run_lock:
                                self._initialization_condition.notify_all()
                if stop_error is not None:
                    raise stop_error
                raise
            finally:
                # Keep teardown tokens and predecessor links rooted until
                # deferred stop recovery finishes; pruning earlier would erase
                # the link needed to restore a live cancellation predecessor.
                with self._run_lock:
                    self._finish_teardown_run_tokens_locked(claimed_tokens)
                    self._initialization_condition.notify_all()
        with self._run_lock:
            self._finish_teardown_run_tokens_locked(claimed_tokens)

    @contextlib.contextmanager
    def _delegated_terminate_guard(self):
        """Stop a custom Computer hook's delegation rescinding successor runtimes."""
        terminals = _DELEGATED_TERMINATE_TERMINALS.get()
        token = _DELEGATED_TERMINATE_TERMINALS.set(terminals | {id(self)})
        try:
            yield
        finally:
            _DELEGATED_TERMINATE_TERMINALS.reset(token)

    def terminate(self):
        if id(self) in _DELEGATED_TERMINATE_TERMINALS.get():
            return
        with self._run_lock:
            claims = self._claim_runtimes_for_terminate_locked()
        self._terminate_claimed_runtimes(claims)
