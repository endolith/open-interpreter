"""Tests for JupyterLanguage.run() and the iopub listener's error handling.

Two failure paths that decide what the user sees when things go wrong: the
listener's bounded retry, and `execute`'s conversion of an exception into an
output chunk. Neither is about the happy path, and neither was covered.
"""

import queue
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter.core.computer.terminal.languages.jupyter_language import JupyterLanguage
from tests.helpers import ObservingRLock


def _language(**attrs):
    """A JupyterLanguage with a stub kernel, built without starting a real one."""
    lang = JupyterLanguage.__new__(JupyterLanguage)
    lang.computer = SimpleNamespace(
        interpreter=SimpleNamespace(
            stop_event=SimpleNamespace(is_set=lambda: False),
            save_skills=False,
            messages=[],
            llm=SimpleNamespace(model="m", api_key=None),
        )
    )
    lang.km = SimpleNamespace(interrupt_kernel=mock.Mock())
    lang.kc = SimpleNamespace(
        execute=mock.Mock(),
        input=mock.Mock(),
        is_alive=lambda: True,   # run() spins until the kernel answers
        iopub_channel=SimpleNamespace(),
    )
    lang.finish_flag = False
    lang.last_output_time = time.time()
    lang.last_output_message_time = time.time()
    for key, value in attrs.items():
        setattr(lang, key, value)
    return lang


def test_a_persistent_listener_failure_is_re_raised_after_the_retry_budget(monkeypatch):
    """A kernel that keeps erroring surfaces eventually instead of spinning forever.

    The listener catches every exception, decrements `max_retries` and continues.
    If that never terminated, a broken kernel would hang the listener thread and
    the user would wait on output that could never arrive — a silent hang rather
    than an error.

    The listener runs on its own thread, so `threading.Thread` is replaced with a
    stub whose `start()` runs the target inline. That makes the retry loop
    observable and keeps a real runaway thread out of the suite.
    """
    lang = _language()
    attempts = []
    raised = {}

    def always_fails(timeout=None):
        attempts.append(1)
        raise RuntimeError("kernel is gone")

    lang.kc.iopub_channel.get_msg = always_fails

    class InlineThread:
        def __init__(self, target):
            self._target = target
            self.daemon = False

        def start(self):
            try:
                self._target()
            except BaseException as error:  # noqa: BLE001 - recorded, then re-asserted
                raised["error"] = error

        def is_alive(self):
            return False

        def join(self, timeout=None):
            return None

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        InlineThread,
    )

    lang._execute_code("print(1)", queue.Queue())

    assert len(attempts) == 101, (
        f"expected 100 retries plus the initial attempt, got {len(attempts)}"
    )
    assert isinstance(raised.get("error"), RuntimeError), (
        f"the listener must re-raise once the budget is spent, got {raised.get('error')!r}"
    )
    assert "kernel is gone" in str(raised["error"])


def test_a_preprocessing_failure_falls_back_to_the_raw_code(monkeypatch):
    """Code that cannot be preprocessed still runs, unmodified.

    Preprocessing exists only to inject active-line markers, so a failure there
    is ours and must not stop the user's code from running. The comment in the
    source says as much; this pins it.
    """
    lang = _language()

    def broken_preprocess(_code):
        raise ValueError("preprocessing exploded")

    executed = {}

    def capture_execute(code, message_queue, request=None):
        executed["code"] = code

    monkeypatch.setattr(lang, "preprocess_code", broken_preprocess)
    monkeypatch.setattr(lang, "_execute_code", capture_execute)
    monkeypatch.setattr(lang, "_capture_output", lambda q: iter([]))

    assert list(lang.run("x = 1")) == []
    assert executed["code"] == "x = 1", "the original code should run unchanged"


def test_preprocessed_code_is_used_when_preprocessing_succeeds(monkeypatch):
    """The complement: a successful preprocess is what actually gets executed."""
    lang = _language()
    executed = {}

    monkeypatch.setattr(lang, "preprocess_code", lambda _code: "PROCESSED")
    monkeypatch.setattr(lang, "_execute_code", lambda code, q, request=None: executed.update(code=code))
    monkeypatch.setattr(lang, "_capture_output", lambda q: iter([]))

    list(lang.run("x = 1"))

    assert executed["code"] == "PROCESSED"


def test_an_exception_during_execution_is_reported_as_output(monkeypatch):
    """A failure inside execution becomes an output chunk, not a lost turn.

    The user sees the traceback in the output stream. Without this the generator
    would raise into the caller mid-stream and the turn would end with no
    explanation of what happened.
    """
    lang = _language()
    monkeypatch.setattr(lang, "preprocess_code", lambda _code: "PROCESSED")

    def explode(code, message_queue, request=None):
        raise ValueError("execution exploded")

    monkeypatch.setattr(lang, "_execute_code", explode)

    chunks = list(lang.run("x = 1"))

    assert len(chunks) == 1, f"expected exactly one output chunk, got {chunks}"
    assert chunks[0]["type"] == "console"
    assert chunks[0]["format"] == "output"
    assert "Traceback" in chunks[0]["content"]
    assert "ValueError: execution exploded" in chunks[0]["content"]


def test_generator_exit_is_passed_on_rather_than_swallowed(monkeypatch):
    """Closing the output generator mid-stream propagates instead of yielding a traceback.

    `execute` re-raises GeneratorExit explicitly. A bare `except:` would instead
    try to yield, which Python turns into "generator ignored GeneratorExit" — the
    consumer would get an error chunk for something it did by closing the stream.
    """
    lang = _language()
    monkeypatch.setattr(lang, "preprocess_code", lambda _code: "PROCESSED")
    monkeypatch.setattr(lang, "_execute_code", lambda code, q, request=None: None)
    monkeypatch.setattr(
        lang, "_capture_output", lambda q: (_ for _ in ()).throw(GeneratorExit())
    )

    generator = lang.run("x = 1")
    with pytest.raises(GeneratorExit):
        next(generator)


def test_an_abandoned_listener_is_joined_and_cannot_steal_the_next_run(monkeypatch):
    """A still-alive listener from an abandoned run is stopped before the next request.

    If a caller closes a run() generator early, its listener thread may still be
    blocked on the shared iopub channel. Starting a new request without stopping
    it lets the old listener consume the new run's messages (get_msg removes
    them from the channel) and set finish_flag on the new run's idle status.
    Each listener is therefore bound to its own request id, and _execute_code
    stops and joins a lingering listener before sending the next request.
    """
    lang = _language()
    lang.kc.execute = mock.Mock(side_effect=["id-1", "id-2"])

    parked = {}

    class ParkedThread:
        """A first-run listener that never exits, like an abandoned generator's."""

        def __init__(self, target):
            parked["target"] = target
            parked["joined"] = False

        def start(self):
            pass  # stays blocked on the channel, as an abandoned listener would

        def is_alive(self):
            return True

        def join(self, timeout=None):
            parked["joined"] = True

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        ParkedThread,
    )
    lang._execute_code("print(1)", queue.Queue())

    def message(parent_id, kind, **content):
        return {
            "parent_header": {"msg_id": parent_id},
            "header": {"msg_type": kind},
            "msg_type": kind,
            "content": content,
        }

    script = [
        message("id-1", "stream", text="stale output\n"),
        message("id-2", "stream", text="new output\n"),
        message("id-2", "status", execution_state="idle"),
    ]
    lang.kc.iopub_channel.get_msg = lambda timeout=None: script.pop(0)

    raised = {}

    class InlineThread:
        def __init__(self, target):
            self._target = target

        def start(self):
            try:
                self._target()
            except BaseException as error:  # noqa: BLE001 - recorded, then re-asserted
                raised["error"] = error

        def is_alive(self):
            return False

        def join(self, timeout=None):
            return None

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        InlineThread,
    )
    second_queue = queue.Queue()
    lang._execute_code("print(2)", second_queue)

    assert parked["joined"], "the abandoned listener must be joined first"
    assert "error" not in raised
    assert lang._execution_id == "id-2"
    chunks = []
    while not second_queue.empty():
        chunks.append(second_queue.get())
    assert chunks == [
        {"type": "console", "format": "output", "content": "new output\n"}
    ], f"the stale run's message must be skipped, got {chunks}"


def test_the_extra_joins_stop_as_soon_as_the_stuck_listener_exits(monkeypatch):
    """Once the stuck listener finally exits, the bounded join loop stops early.

    The extra joins exist to give a listener stuck inside a slow model call time
    to notice the stop flag. As soon as it is gone the loop must break rather
    than burn the remaining waits.
    """
    lang = _language()
    lang.kc.execute = mock.Mock(return_value="id-1")

    class EventuallyDead:
        """Alive for the pre-check and the first post-join check, then dead."""

        def __init__(self):
            self.alive_calls = 0
            self.joins = 0

        def is_alive(self):
            self.alive_calls += 1
            return self.alive_calls <= 2

        def join(self, timeout=None):
            self.joins += 1

    stuck = EventuallyDead()
    lang.listener_thread = stuck

    class NoopThread:
        def __init__(self, target):
            pass

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout=None):
            return None

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        NoopThread,
    )

    lang._execute_code("print(1)", queue.Queue())

    # One join before the loop, one inside it that observed the exit and broke.
    assert stuck.joins == 2


def test_a_listener_from_a_superseded_generation_stops_consuming(monkeypatch):
    """A listener whose generation is stale returns without reading the channel.

    The join cannot always stop a stuck listener, so each listener also checks
    its generation: once a newer request starts, the old one exits instead of
    stealing the new run's messages.
    """
    lang = _language()
    lang.kc.execute = mock.Mock(side_effect=["id-1", "id-2"])

    targets = []

    class DeferredThread:
        """Captures the listener target without running it."""

        def __init__(self, target):
            targets.append(target)

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout=None):
            return None

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        DeferredThread,
    )

    lang._execute_code("print(1)", queue.Queue())  # generation 1
    lang._execute_code("print(2)", queue.Queue())  # generation 2 supersedes it

    lang.kc.iopub_channel.get_msg = mock.Mock(
        side_effect=AssertionError("a stale listener must not read the channel")
    )

    # Running the superseded listener returns at the generation check.
    targets[0]()
    lang.kc.iopub_channel.get_msg.assert_not_called()


def test_begin_run_skips_submit_when_admission_is_revoked():
    """A run whose admission is revoked before execute submits nothing to the kernel."""
    lang = _language()

    class RevokedAdmission:
        def is_current(self):
            return True

        def dispatch(self, callback):
            return False

    assert list(lang.begin_run("x = 1", RevokedAdmission())) == []
    lang.kc.execute.assert_not_called()
    assert not getattr(lang, "listener_thread", None)


def test_begin_run_returns_if_admission_is_revoked_before_kernel_ready(monkeypatch):
    """A waiting Jupyter launch abandons the run once reset revokes admission."""
    lang = _language()

    class NeverCurrent:
        def is_current(self):
            return False

        def dispatch(self, callback):
            raise AssertionError("revoked admission must not dispatch")

    assert list(lang.begin_run("x = 1", NeverCurrent())) == []

    lang.kc.is_alive = lambda: False
    states = iter([True, True, False])

    class RevokedWhileWaiting(NeverCurrent):
        def is_current(self):
            return next(states)

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.time.sleep",
        lambda _seconds: None,
    )
    assert list(lang.begin_run("x = 1", RevokedWhileWaiting())) == []


def test_begin_run_rechecks_admission_after_execute_submission(monkeypatch):
    """Reset landing after execute submits prevents output capture from starting."""
    lang = _language()
    lang.preprocess_code = lambda code: code
    lang.kc.execute.return_value = "request-1"
    capture_output = mock.Mock(side_effect=AssertionError("must not capture output"))
    monkeypatch.setattr(lang, "_capture_output", capture_output)

    class DummyThread:
        def __init__(self, target):
            self._target = target

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        DummyThread,
    )

    class RevokeAfterSubmit:
        def __init__(self):
            self.current = True

        def is_current(self):
            return self.current

        def dispatch(self, callback):
            if not self.current:
                return False
            callback()
            self.current = False
            return True

    assert list(lang.begin_run("x = 1", RevokeAfterSubmit())) == []
    lang.kc.execute.assert_called_once()
    assert lang.kc.execute.call_args.args[0].endswith("x = 1")
    capture_output.assert_not_called()


def test_listener_finalizer_exits_while_sync_call_holds_terminal_lock():
    """A completed listener does not wait on the terminal lock held by sync_computer."""
    lang = _language()
    terminal_lock = threading.RLock()
    lang.computer.terminal = SimpleNamespace(_run_lock=terminal_lock)
    lang.kc.execute.return_value = "sync-exec"
    lang.kc.iopub_channel.get_msg = lambda timeout=None: {
        "header": {"msg_type": "status"},
        "content": {"execution_state": "idle"},
        "parent_header": {"msg_id": "sync-exec"},
    }

    with terminal_lock:
        request = lang._execute_code("print(1)", queue.Queue())
        listener = lang.listener_thread
        assert listener is not None
        listener.join(timeout=1)
        assert not listener.is_alive()
        assert request["finished"] is True
        assert lang._listener_request is None


def test_concurrent_admission_free_submissions_serialize_generations(monkeypatch):
    """Custom run hooks cannot allocate the same listener generation concurrently."""
    lang = _language()
    lang._listener_generation = 7
    terminal_lock = ObservingRLock()
    lang.computer.terminal = SimpleNamespace(_run_lock=terminal_lock)
    entered = threading.Event()
    release = threading.Event()
    executed = []

    class InlineListenerThread:
        def __init__(self, target):
            self.target = target

        def start(self):
            return None

        def is_alive(self):
            return False

        def join(self, timeout=None):
            return None

    def execute(code):
        number = len(executed) + 1
        executed.append((number, code))
        if number == 1:
            entered.set()
            assert release.wait(5)
        return f"exec-{number}"

    lang.kc.execute.side_effect = execute
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading",
        SimpleNamespace(Thread=InlineListenerThread, RLock=threading.RLock),
    )
    worker_class = threading.Thread
    results = {}

    def submit(label, code):
        results[label] = lang._execute_code(code, queue.Queue())

    first = worker_class(target=lambda: submit("first", "A"))
    second = worker_class(target=lambda: submit("second", "B"))
    first.start()
    assert entered.wait(2)
    second.start()
    assert terminal_lock.attempted.wait(2)
    assert len(executed) == 1
    release.set()
    first.join(5)
    second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert [code for _number, code in executed] == ["A", "B"]
    assert results["first"]["generation"] == 8
    assert results["second"]["generation"] == 9
    assert lang._listener_generation == 9


def test_sync_terminal_lock_and_admission_submission_do_not_deadlock(monkeypatch):
    """A sync caller can reenter the terminal lock while an admission waits on it."""
    lang = _language()
    terminal_lock = ObservingRLock()
    lang.computer.terminal = SimpleNamespace(_run_lock=terminal_lock)
    executed = []
    results = {}
    errors = []
    admission_outer = threading.Event()
    resume_admission = threading.Event()
    admission_thread = None
    admission_calls = {"count": 0}
    real_control_state_lock = lang._control_state_lock

    def observed_control_state_lock():
        if (
            admission_thread is not None
            and threading.current_thread() is admission_thread
        ):
            admission_calls["count"] += 1
            if admission_calls["count"] == 2:
                admission_outer.set()
                assert resume_admission.wait(5)
        return real_control_state_lock()

    monkeypatch.setattr(lang, "_control_state_lock", observed_control_state_lock)

    class InlineListenerThread:
        def __init__(self, target):
            self.target = target

        def start(self):
            return None

        def is_alive(self):
            return False

        def join(self, timeout=None):
            return None

    class WaitingAdmission:
        def is_current(self):
            return True

        def dispatch(self, callback):
            with terminal_lock:
                callback()
            return True

    def execute(code):
        executed.append(code)
        return f"exec-{len(executed)}"

    lang.kc.execute.side_effect = execute
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading",
        SimpleNamespace(Thread=InlineListenerThread, RLock=threading.RLock),
    )
    holding = threading.Event()
    sync_done = threading.Event()

    def sync_caller():
        try:
            with terminal_lock:
                holding.set()
                resume_admission.set()
                assert terminal_lock.attempted.wait(2)
                results["sync"] = lang._execute_code(
                    "A", queue.Queue(), admission=None
                )
        except BaseException as error:
            errors.append(error)
        finally:
            sync_done.set()

    def admission_caller():
        try:
            results["admission"] = lang._execute_code(
                "B", queue.Queue(), admission=WaitingAdmission()
            )
        except BaseException as error:
            errors.append(error)

    admission_thread = threading.Thread(target=admission_caller, daemon=True)
    admission_thread.start()
    assert admission_outer.wait(2)
    sync_thread = threading.Thread(target=sync_caller, daemon=True)
    sync_thread.start()
    assert holding.wait(2)
    assert sync_done.wait(5), "sync caller waited for the admission's lock"
    sync_thread.join(2)
    admission_thread.join(2)
    assert not errors
    assert executed == ["A", "B"]
    assert results["sync"]["generation"] == 1
    assert results["admission"]["generation"] == 2


def test_rejected_jupyter_request_leaves_current_listener_state_intact():
    """A superseded launch must not stop or invalidate the active listener."""
    lang = _language()
    active_listener = mock.Mock()
    active_listener.is_alive.return_value = True
    lang.listener_thread = active_listener
    lang.finish_flag = False
    lang._listener_generation = 7
    lang._request_submitted = True
    lang._listener_started = True
    lang._execution_id = "current"
    lang.kc.execute.reset_mock()

    class RevokedAdmission:
        def is_current(self):
            return False

        def run_if_current(self, callback):
            raise AssertionError("shared listener state must not change")

        def dispatch(self, callback):
            raise AssertionError("kernel request must not be submitted")

    assert lang._execute_code("print(1)", queue.Queue(), admission=RevokedAdmission()) is False
    lang.kc.execute.assert_not_called()
    active_listener.join.assert_not_called()
    assert lang.listener_thread is active_listener
    assert lang.finish_flag is False
    assert lang._listener_generation == 7
    assert lang._request_submitted is True
    assert lang._listener_started is True
    assert lang._execution_id == "current"


def test_jupyter_rechecks_admission_after_listener_join_before_submitting():
    """A launch revoked while joining the old listener leaves request state intact."""
    lang = _language()
    old_listener = mock.Mock()
    old_listener.is_alive.return_value = True
    lang.listener_thread = old_listener
    lang.finish_flag = False
    lang._listener_generation = 7
    lang._request_submitted = True
    lang._listener_started = True
    lang._execution_id = "current"
    lang.kc.execute.reset_mock()

    class RevokedDuringJoin:
        def __init__(self):
            self.current = True

        def is_current(self):
            return self.current

        def run_if_current(self, callback):
            if not self.current:
                return False
            callback()
            return True

        def dispatch(self, callback):
            if not self.current:
                return False
            callback()
            return True

    admission = RevokedDuringJoin()

    def revoke_on_join(timeout=None):
        admission.current = False

    old_listener.join.side_effect = revoke_on_join
    assert lang._execute_code("print(1)", queue.Queue(), admission=admission) is False
    lang.kc.execute.assert_not_called()
    old_listener.join.assert_called()
    assert lang.listener_thread is old_listener
    assert lang._listener_generation == 7
    assert lang._request_submitted is True
    assert lang._listener_started is True
    assert lang._execution_id == "current"


def test_jupyter_ctrl_c_during_listener_start_interrupts_submitted_request():
    """A submitted request activates cancellation before listener startup."""
    lang = _language()
    lang.kc.execute.return_value = "exec-1"

    class Admission:
        def __init__(self):
            self.active = False

        def _is_current_locked(self):
            return True

        def is_current(self):
            return True

        def _activate_locked(self):
            self.active = True

        def dispatch(self, callback):
            callback()
            self._activate_locked()
            return True

        def run_if_active(self, callback):
            if not self.active:
                return False
            callback()
            return True

    admission = Admission()

    class InterruptingThread:
        def __init__(self, target=None):
            self._target = target

        def start(self):
            raise KeyboardInterrupt

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    with mock.patch(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        InterruptingThread,
    ):
        with pytest.raises(KeyboardInterrupt):
            list(lang.begin_run("x = 1", admission))

    lang.kc.execute.assert_called_once()
    assert lang.kc.execute.call_args.args[0].endswith("x = 1")
    assert admission.active is True
    assert lang._request_submitted is True
    assert lang._listener_started is False
    lang.km.interrupt_kernel.assert_called_once_with()


def test_jupyter_ctrl_c_during_listener_construction_interrupts_accepted_request():
    """Ctrl-C after kc.execute accepts but before Thread constructs still owns it."""
    lang = _language()
    lang.kc.execute.return_value = "exec-1"

    class Admission:
        def __init__(self):
            self.active = False

        def _is_current_locked(self):
            return True

        def is_current(self):
            return True

        def _activate_locked(self):
            self.active = True

        def dispatch(self, callback):
            callback()
            self._activate_locked()
            return True

        def run_if_active(self, callback):
            if not self.active:
                return False
            callback()
            return True

    admission = Admission()

    class InterruptingThread:
        def __init__(self, target=None):
            raise KeyboardInterrupt

    with mock.patch(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        InterruptingThread,
    ):
        with pytest.raises(KeyboardInterrupt):
            list(lang.begin_run("x = 1", admission))

    assert lang.kc.execute.call_count == 1
    assert admission.active is True
    assert lang._request_submitted is True
    assert lang._listener_started is False
    assert lang._execution_id == "exec-1"
    assert lang._submitting_request is None
    lang.km.interrupt_kernel.assert_called_once_with()


def test_jupyter_predecessor_listener_does_not_interrupt_successor_submission(
    monkeypatch,
):
    """A stopped predecessor waits while a successor request is being submitted."""
    lang = _language()
    real_thread = threading.Thread
    captured_targets = []

    class CapturingThread:
        def __init__(self, target=None):
            captured_targets.append(target)

        def start(self):
            return None

        def is_alive(self):
            return True

        def join(self, timeout=None):
            return None

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        CapturingThread,
    )
    lang.kc.execute.return_value = "exec-A"
    lang._execute_code("print('A')", queue.Queue())
    predecessor_target = captured_targets[0]

    in_successor_execute = threading.Event()
    release_successor = threading.Event()

    def execute(code):
        if "B" in code:
            in_successor_execute.set()
            assert release_successor.wait(2)
            return "exec-B"
        return "exec-A"

    lang.kc.execute.side_effect = execute
    errors = []

    def submit_successor():
        try:
            lang._execute_code("print('B')", queue.Queue())
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    successor = real_thread(target=submit_successor, daemon=True)
    predecessor = real_thread(target=predecessor_target, daemon=True)
    successor.start()
    assert in_successor_execute.wait(2)
    assert lang._submitting_request is not None
    wait_for_submission = threading.Event()
    real_sleep = time.sleep

    def observe_wait_sleep(seconds):
        if seconds == 0.05:
            wait_for_submission.set()
        real_sleep(seconds)

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.jupyter_language.time.sleep",
        observe_wait_sleep,
    )
    predecessor.start()
    assert wait_for_submission.wait(2)
    assert lang.km.interrupt_kernel.call_count == 0
    release_successor.set()
    successor.join(2)
    predecessor.join(2)
    assert not successor.is_alive() and not predecessor.is_alive()
    assert errors == []
    assert lang._submitting_request is None
    assert lang._listener_generation == 2
    lang.km.interrupt_kernel.assert_not_called()


def test_jupyter_ctrl_c_before_submission_preserves_predecessor():
    """Interrupt before kernel submission neither activates nor interrupts it."""
    lang = _language()
    old_listener = mock.Mock()
    old_listener.is_alive.return_value = True
    lang.listener_thread = old_listener
    lang._listener_generation = 3
    lang._request_submitted = True
    lang._listener_started = True
    lang._execution_id = "old-request"
    lang.finish_flag = True

    class Admission:
        def __init__(self):
            self.activated = False

        def _is_current_locked(self):
            return True

        def is_current(self):
            return True

        def _activate_locked(self):
            self.activated = True

        def dispatch(self, callback):
            callback()
            self._activate_locked()
            return True

        def run_if_current(self, callback):
            callback()
            return True

        def run_if_active(self, callback):
            if not self.activated:
                return False
            callback()
            return True

    admission = Admission()
    lang.kc.execute.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        list(lang.begin_run("x = 1", admission))
    assert admission.activated is False
    lang.km.interrupt_kernel.assert_not_called()
    assert lang._listener_generation == 3
    assert lang._request_submitted is True
    assert lang._listener_started is True
    assert lang._execution_id == "old-request"
    assert lang.listener_thread is old_listener
    assert lang.finish_flag is True
    assert lang._submitting_request is None


def test_jupyter_ctrl_c_after_marking_submission_clears_marker():
    """Ctrl-C after publication but before execute clears this request's marker."""
    from contextlib import contextmanager

    lang = _language()
    lang.kc.execute.return_value = "exec-1"

    class Admission:
        def __init__(self):
            self.activated = False

        def _is_current_locked(self):
            return True

        def is_current(self):
            return True

        def _activate_locked(self):
            self.activated = True

        def dispatch(self, callback):
            callback()
            self._activate_locked()
            return True

        def run_if_active(self, callback):
            if not self.activated:
                return False
            callback()
            return True

    admission = Admission()
    real_guard = lang._listener_state_guard
    first = [True]

    @contextmanager
    def interrupting_guard():
        with real_guard():
            yield
        if first[0]:
            first[0] = False
            raise KeyboardInterrupt

    lang._listener_state_guard = interrupting_guard

    with pytest.raises(KeyboardInterrupt):
        list(lang.begin_run("x = 1", admission))

    lang.kc.execute.assert_not_called()
    assert lang._submitting_request is None


def test_jupyter_interrupted_successor_preserves_pending_predecessor_stop():
    """A stop during A's preprocess survives B starting and being interrupted."""
    lang = _language()
    started = threading.Event()
    release = threading.Event()

    def preprocess(code):
        if code == "A":
            started.set()
            assert release.wait(5)
            raise KeyboardInterrupt
        raise KeyboardInterrupt

    lang.preprocess_code = preprocess
    gen_a = lang._run("A", None)
    errors = []

    def run_a():
        try:
            next(gen_a)
        except KeyboardInterrupt:
            pass
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    thread_a = threading.Thread(target=run_a)
    thread_a.start()
    assert started.wait(5)
    request_a = lang._starting_request
    assert request_a is not None

    with pytest.raises(KeyboardInterrupt):
        next(lang._run("B", None))
    assert lang._starting_requests == [request_a]
    assert lang._starting_request is request_a

    lang.stop()
    assert request_a["stopped"] is True
    release.set()
    thread_a.join(5)
    assert not thread_a.is_alive()
    assert errors == []
    assert not lang._starting_requests


def test_jupyter_pauses_two_requests_with_equal_Payloads_keeps_both():
    """Distinct live requests with equal dictionaries both stay tracked by identity."""
    lang = _language()
    started = {code: threading.Event() for code in ("A", "B")}
    release = threading.Event()

    def preprocess(code):
        started[code].set()
        assert release.wait(5)
        return code

    lang.preprocess_code = preprocess
    lang._execute_code = mock.Mock(return_value=False)
    errors = []

    def run(code):
        try:
            list(lang._run(code, None))
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    thread_a = threading.Thread(target=run, args=("A",))
    thread_b = threading.Thread(target=run, args=("B",))
    thread_a.start()
    assert started["A"].wait(5)
    request_a = lang._starting_request
    thread_b.start()
    assert started["B"].wait(5)
    assert len(lang._starting_requests) == 2
    request_b = lang._starting_request
    assert request_b is not request_a
    assert [id(item) for item in lang._starting_requests] == [
        id(request_a),
        id(request_b),
    ]

    release.set()
    thread_a.join(5)
    thread_b.join(5)
    assert not thread_a.is_alive()
    assert not thread_b.is_alive()
    assert errors == []
    assert lang._starting_requests == []


def test_jupyter_new_request_clears_previous_stop_flag():
    """A new request owns a fresh finish flag even after a stop of the old listener."""
    lang = _language()
    old_listener = mock.Mock()
    old_listener.is_alive.return_value = True
    lang.listener_thread = old_listener
    lang.finish_flag = True
    lang._listener_generation = 3
    lang._request_submitted = True
    lang._listener_started = True
    lang._execution_id = "old"
    lang.kc.execute.return_value = "new-exec"

    class FakeThread:
        def __init__(self, target=None):
            self._target = target
            self.started = False

        def start(self):
            self.started = True

        def is_alive(self):
            return self.started

        def join(self, timeout=None):
            pass

    with mock.patch(
        "interpreter.core.computer.terminal.languages.jupyter_language.threading.Thread",
        FakeThread,
    ):
        request = lang._execute_code("print(1)", queue.Queue())

    assert isinstance(request, dict)
    assert request["execution_id"] == "new-exec"

    assert lang.finish_flag is False
    assert lang._request_submitted is True
    assert lang._listener_started is True
    assert lang._execution_id == "new-exec"


def test_capture_output_stops_when_admission_is_revoked_before_or_after_get():
    """Revoked request ownership breaks capture before yielding queued output."""
    import queue as queue_module

    class Admission:
        def __init__(self, outcomes):
            self._outcomes = list(outcomes)

        def is_current(self):
            if len(self._outcomes) == 1:
                return self._outcomes[0]
            return self._outcomes.pop(0)

    lang = _language()
    lang.listener_thread = True
    q = queue_module.Queue()
    q._oi_request_state = ({"finished": False}, Admission([False]))
    with mock.patch(
        "interpreter.core.computer.terminal.languages.jupyter_language.time.sleep"
    ):
        assert list(lang._capture_output(q)) == []

    lang.listener_thread = True
    q = queue_module.Queue()
    q.put("queued")
    requested_state = {"finished": False}
    q._oi_request_state = (requested_state, Admission([True, False]))
    with mock.patch(
        "interpreter.core.computer.terminal.languages.jupyter_language.time.sleep"
    ):
        assert list(lang._capture_output(q)) == []


def test_capture_output_marks_request_finished_on_stop_event():
    """Stop_event flags the request-local state and terminates capture."""
    import queue as queue_module

    class Admission:
        def is_current(self):
            return True

    lang = _language()
    lang.listener_thread = True
    lang.computer.interpreter.stop_event = SimpleNamespace(is_set=lambda: True)
    state = {"finished": False}
    q = queue_module.Queue()
    q._oi_request_state = (state, Admission())
    with mock.patch(
        "interpreter.core.computer.terminal.languages.jupyter_language.time.sleep"
    ):
        assert list(lang._capture_output(q)) == []
    assert state["finished"] is True


def test_stop_run_only_stops_matching_request_during_preprocessing():
    """Stopping one terminal stream leaves another stream's preprocessing request alone."""
    lang = _language()
    started = {code: threading.Event() for code in ("A", "B")}
    release = threading.Event()

    def preprocess(code):
        started[code].set()
        assert release.wait(5)
        return code

    class Admission:
        def __init__(self, token):
            self._run_token = token

        def is_current(self):
            return True

        def _activate_locked(self):
            pass

        def dispatch(self, callback):
            callback()
            self._activate_locked()
            return True

        def run_if_current(self, callback):
            callback()
            return True

        def run_if_active(self, callback):
            callback()
            return True

    lang.preprocess_code = preprocess
    lang._execute_code = mock.Mock(return_value=False)
    errors = []

    def run(code, token):
        try:
            list(lang._run(code, Admission(token)))
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    thread_a = threading.Thread(target=run, args=("A", "A-token"))
    thread_b = threading.Thread(target=run, args=("B", "B-token"))
    thread_a.start()
    assert started["A"].wait(5)
    thread_b.start()
    assert started["B"].wait(5)
    request_a = next(
        item for item in lang._starting_requests if item.get("_run_token") == "A-token"
    )
    request_b = next(
        item for item in lang._starting_requests if item.get("_run_token") == "B-token"
    )

    lang.stop(run_token="A-token")
    assert request_a["stopped"] is True
    assert request_b["stopped"] is False

    release.set()
    thread_a.join(5)
    thread_b.join(5)
    assert not thread_a.is_alive()
    assert not thread_b.is_alive()
    assert errors == []
    assert lang._starting_requests == []
