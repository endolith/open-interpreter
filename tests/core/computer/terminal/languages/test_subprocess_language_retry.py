"""Tests for SubprocessLanguage's write-retry-restart loop.

Every non-Python code block runs through this: bash, JavaScript, Java, R, HTML.
When writing to the child process's stdin fails — a broken pipe because the
process exited, a full pipe buffer — the loop restarts the process and retries,
up to a bounded number of times, then gives up with a message rather than hanging
or failing silently.

That recovery is invisible in normal operation and load-bearing when it triggers,
which is why it had no test.
"""

import errno
import os
import queue
import sys
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter.core.computer.terminal.languages.subprocess_language import (
    SubprocessLanguage,
)
from interpreter.core.computer.terminal.terminal import (
    Terminal,
    _LaunchGuard,
    _NESTED_RUN_GUARD,
    _NESTED_RUN_LIFECYCLE,
    _RUN_LIFECYCLE_UNSET,
    _RunAdmission,
)


def _use_os_proxy(monkeypatch, *, name):
    """Install a module-local os proxy so Windows tests never patch global os.name."""
    import os as real_os
    from types import SimpleNamespace

    from interpreter.core.computer.terminal.languages import subprocess_language

    proxy = SimpleNamespace(
        name=name,
        environ=real_os.environ,
        path=real_os.path,
        get_blocking=lambda fd: True,
        set_blocking=lambda fd, blocking: None,
        dup=lambda fd: fd,
        close=lambda fd: None,
        write=lambda fd, data: len(data),
    )
    monkeypatch.setattr(subprocess_language, "os", proxy)
    return subprocess_language, proxy


def _language(start_cmd=("bash",)):
    """A SubprocessLanguage with a fake Popen and no real subprocess."""
    lang = SubprocessLanguage.__new__(SubprocessLanguage)
    lang.start_cmd = list(start_cmd)
    lang.verbose = False
    # Real queue and Event, not mocks. `run`'s collection loop only ends when
    # `output_queue.get(timeout=...)` raises Empty *and* `done` is set; a Mock
    # never raises, so the loop spins forever.
    lang.output_queue = queue.Queue()
    lang.done = threading.Event()
    lang.process = None
    lang.start_process = mock.Mock()
    # The fake child is already finished, so the loop drains and exits.
    lang.done.set()
    return lang


def _with_process(lang, *, write_errors=0):
    """Give the language a child process whose stdin fails `write_errors` times.

    A failing write models a broken pipe: the child is gone, or its stdin cannot
    accept more. `BrokenPipeError` is what CPython raises for that.

    `start_process` is stubbed to install a *working* stdin, which is what the
    real one does. Without that the same failing stdin is reused for every retry
    and the run always exhausts its budget — the restart becomes untestable, and
    it would look like the product never recovers.
    """
    def attach(start_side_effect=None):
        stdin = mock.Mock()
        if start_side_effect:
            stdin.write.side_effect = start_side_effect
        lang.process = SimpleNamespace(stdin=stdin, stdout=None, stderr=None)

    attach([BrokenPipeError("pipe closed")] * write_errors)

    def restart():
        # A restarted child gets a fresh, working stdin; further failures are
        # requested explicitly by the test through `restart_failures`.
        attach(restart_failures.pop(0) if restart_failures else None)
        _finish_when_written(lang)

    def _finish_when_written(lang):
        """Make the run terminate once code is accepted.

        `run` clears `done` before writing, then collects output until
        `output_queue.get(timeout=...)` is empty *and* `done` is set. Nothing sets
        `done` here because the real `handle_stream_output` thread is not running,
        so the loop would block forever. Queueing a marker and setting `done` from
        a watcher thread gives the collection loop something to drain and an exit
        condition — which is what the fake child "producing output then exiting"
        would do.
        """
        def watch():
            for _ in range(200):
                if lang.process is not None and lang.process.stdin.write.call_count:
                    break
                time.sleep(0.005)
            lang.output_queue.put({"type": "console", "format": "output", "content": "done"})
            lang.done.set()

        threading.Thread(target=watch, daemon=True).start()

    restart_failures = []
    lang.start_process = mock.Mock(side_effect=restart)
    lang.restart_failures = restart_failures
    _finish_when_written(lang)
    return lang


def test_a_failing_write_restarts_the_process_and_retries():
    """One failed write is recovered from invisibly — no message, code still runs.

    The first failure is deliberately silent: it happens often in practice (the
    comment in the source blames applescript), and surfacing it would mean every
    bash block reported a spurious error.
    """
    lang = _with_process(_language(), write_errors=1)

    chunks = list(lang.run("echo hi"))

    assert lang.start_process.call_count == 1, "the process should be restarted once"
    assert all("Retrying" not in str(c.get("content", "")) for c in chunks), (
        f"the first failure should be silent, got {chunks}"
    )


def test_the_written_code_is_retried_against_the_new_process():
    """After a restart the code is written again, so the execution still happens.

    Restarting without re-writing would clear the failure but silently drop the
    user's code — the worst outcome, because the transcript would show a block
    that never ran.
    """
    lang = _with_process(_language(), write_errors=1)
    failing_stdin = lang.process.stdin

    list(lang.run("echo hi"))

    assert lang.start_process.call_count == 1
    assert failing_stdin.write.call_count == 1, "the first attempt tries once"
    # The restarted process is the one that receives the code.
    assert lang.process.stdin is not failing_stdin, "a new process should be attached"
    # run() appends a newline before writing, so the payload is "echo hi\n".
    assert lang.process.stdin.write.call_args[0][0] == "echo hi\n", (
        "the code must be re-written to the restarted process"
    )



def test_repeated_failures_report_a_retry_message():
    """A second failure is surfaced, because it is no longer routine."""
    lang = _with_process(_language(), write_errors=1)
    lang.restart_failures.append([BrokenPipeError("pipe closed again")])

    chunks = list(lang.run("echo hi"))

    retry_messages = [c for c in chunks if "Retrying" in str(c.get("content", ""))]
    assert retry_messages, f"expected a retry message, got {chunks}"
    assert "Restarting process." in retry_messages[0]["content"]


def test_exhausting_the_retries_gives_up_with_a_clear_message():
    """Permanent failure ends the run with a message, not a hang or a silent drop.

    The bound is what makes this terminate. Without it a process that can never
    be written to would spin restarting forever and the caller would wait
    indefinitely.
    """
    lang = _with_process(_language(), write_errors=1)
    lang.restart_failures.extend(
        [[BrokenPipeError("still broken")] for _ in range(8)]
    )

    chunks = list(lang.run("echo hi"))

    final = [c for c in chunks if "Maximum retries reached" in str(c.get("content", ""))]
    assert final, f"expected a give-up message, got {chunks}"
    assert final[-1]["type"] == "console"
    assert final[-1]["format"] == "output"


def test_a_preprocessing_failure_is_reported_and_stops_the_run():
    """If preprocessing raises, the traceback is yielded and nothing is executed."""
    lang = _with_process(_language())
    lang.preprocess_code = mock.Mock(side_effect=ValueError("preprocess exploded"))

    chunks = list(lang.run("echo hi"))

    assert len(chunks) == 1
    assert chunks[0]["type"] == "console"
    assert chunks[0]["format"] == "output"
    assert "preprocess exploded" in chunks[0]["content"]
    lang.process.stdin.write.assert_not_called()


def test_begin_run_skips_initial_process_when_admission_is_revoked():
    """A revoked launch never asks SubprocessLanguage to spawn its process."""
    lang = _language()

    class RevokedAdmission:
        def run_if_current(self, callback):
            return False

        def dispatch(self, callback):
            return False

    assert list(lang.begin_run("echo hi", RevokedAdmission())) == []
    lang.start_process.assert_not_called()


def test_begin_run_preprocess_uses_admission_nested_context():
    """Eager preprocessing runs inside the outer launch's nested-run scope."""
    lang = _language()
    lifecycle = object()
    admission = _RunAdmission(
        None, "shell", lang, object(), conversation_lifecycle=lifecycle
    )
    seen = []

    def record_and_preprocess(code):
        seen.append(
            (_NESTED_RUN_GUARD.get(), _NESTED_RUN_LIFECYCLE.get())
        )
        return code

    lang.preprocess_code = record_and_preprocess
    lang._dispatch_admitted = mock.Mock(return_value=False)

    assert list(lang.begin_run("echo hi", admission)) == []
    assert seen == [(admission, lifecycle)]
    assert _NESTED_RUN_GUARD.get() is None
    assert _NESTED_RUN_LIFECYCLE.get() is _RUN_LIFECYCLE_UNSET


def test_begin_run_stops_when_restart_dispatch_is_revoked():
    """A broken pipe stops before restarting when admission has been revoked."""
    lang = _language()
    decisions = iter([True, True, False])
    broken_writes = []

    class RevokeOnRestart:
        def _allow(self, callback):
            if not next(decisions):
                return False
            callback()
            return True

        def run_if_current(self, callback):
            return self._allow(callback)

        def dispatch(self, callback):
            return self._allow(callback)

    def install_broken_process():
        stdin = mock.Mock()

        def broken_write(data):
            broken_writes.append(data)
            raise BrokenPipeError("pipe closed")

        stdin.write.side_effect = broken_write
        lang.process = SimpleNamespace(stdin=stdin, stdout=None, stderr=None)

    lang.start_process = mock.Mock(side_effect=install_broken_process)

    assert list(lang.begin_run("echo hi", RevokeOnRestart())) == []
    assert lang.start_process.call_count == 1
    assert broken_writes == ["echo hi\n"]


class _Stdin:
    """Minimal stdin double exposing optional fileno and write bookkeeping."""

    def __init__(self, fileno_value=7, fileno_error=None):
        self.encoding = "utf-8"
        self.errors = "replace"
        self.fileno_value = fileno_value
        self.fileno_error = fileno_error
        self.writes = []
        self.flush_count = 0

    def write(self, data):
        self.writes.append(data)

    def flush(self):
        self.flush_count += 1

    def fileno(self):
        if self.fileno_error is not None:
            raise self.fileno_error
        return self.fileno_value


def test_dispatch_admitted_uses_dispatch_and_legacy_fallback():
    """Admission helpers activate via dispatch and support minimal legacy objects."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    events = []

    class Admission:
        def dispatch(self, callback):
            events.append("dispatch")
            callback()
            return True

    assert lang._dispatch_admitted(Admission(), lambda: events.append("called"))
    assert events == ["dispatch", "called"]

    class LegacyAdmission:
        def dispatch(self, callback):
            events.append("legacy")
            callback()
            return True

    assert subprocess_language.SubprocessLanguage._dispatch_admitted(
        lang, LegacyAdmission(), lambda: events.append("legacy-called"), activate=False
    )
    assert events[-2:] == ["legacy", "legacy-called"]


def test_write_submission_fails_revocable_launch_without_a_usable_fileno(monkeypatch):
    """Only legacy launches use buffered writes when no pinned descriptor exists."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="posix")
    lang = _language()
    lang.process = SimpleNamespace(stdin=_Stdin())
    assert lang._write_submission("code", None) is True
    assert lang.process.stdin.writes == ["code\n"]
    assert lang.process.stdin.flush_count == 1

    class WithoutFileno:
        def __init__(self):
            self.writes = []
            self.flush_count = 0

        def write(self, data):
            self.writes.append(data)

        def flush(self):
            self.flush_count += 1

    lang.process.stdin = WithoutFileno()
    assert lang._write_submission("code", object()) is True
    assert lang.process.stdin.writes == ["code\n"]

    lang.process.stdin = _Stdin(fileno_error=ValueError("closed"))
    with pytest.raises(OSError, match="stdin is closed"):
        lang._write_submission("code", SimpleNamespace(is_current=lambda: True))
    assert lang.process.stdin.writes == []

    # Missing set_blocking on Windows uses the admitted blocking fallback;
    # on other platforms a revocable launch still cannot safely buffer.
    monkeypatch.delattr(proxy, "set_blocking")
    lang.process.stdin = _Stdin()
    assert lang._write_submission("code", SimpleNamespace(is_current=lambda: True)) is False
    assert lang.process.stdin.writes == []


def test_buffered_fallback_rejects_revocation_between_setup_and_write(monkeypatch):
    """A revocable launch must not buffer after nonblocking setup fails."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    class RevokedAfterSetup:
        checks = 0

        def _is_current_locked(self):
            self.checks += 1
            return self.checks == 1

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    admission = RevokedAfterSetup()
    observed = []

    def observe_get_blocking(fd):
        observed.append(fd)
        raise OSError("not supported")

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", observe_get_blocking, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, blocking: None, raising=False)
    assert lang._write_submission("code", admission) is False
    assert observed == [7]
    assert admission.checks == 1
    assert stdin.writes == []


def test_write_submission_handles_partial_blocked_and_interrupted_writes(monkeypatch):
    """Nonblocking submission polls for room while checking admission ownership."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    payload = "echo hi\n".encode()
    write_outcomes = iter([2, BlockingIOError(), InterruptedError(), len(payload) - 2])
    write_payloads = []
    select_calls = []
    blocking_calls = []

    def fake_write(fd, data):
        assert fd == 7
        write_payloads.append(data)
        outcome = next(write_outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(
        subprocess_language.os,
        "set_blocking",
        lambda fd, blocking: blocking_calls.append((fd, blocking)),
        raising=False,
    )
    monkeypatch.setattr(subprocess_language.os, "write", fake_write)
    monkeypatch.setattr(
        lang,
        "_wait_writable",
        lambda fd, timeout: select_calls.append((fd, timeout)),
    )
    admission = SimpleNamespace(is_current=lambda: True)
    assert lang._write_submission("echo hi", admission) is True
    assert blocking_calls == [(7, False), (7, True)]
    assert select_calls == [(7, 0.05)]
    assert [bytes(data) for data in write_payloads] == [
        payload,
        payload[2:],
        payload[2:],
        payload[2:],
    ]


@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows treats a zero-byte pipe write as backpressure and retries",
)
def test_write_submission_revocation_and_incomplete_write(monkeypatch):
    """Stale admission stops writing; zero-byte progress raises an OS error."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    blocking_calls = []
    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(
        subprocess_language.os,
        "set_blocking",
        lambda fd, blocking: blocking_calls.append((fd, blocking)),
        raising=False,
    )
    monkeypatch.setattr(subprocess_language.os, "write", mock.Mock(return_value=1))
    assert lang._write_submission("code", SimpleNamespace(is_current=lambda: False)) is False
    assert blocking_calls == []
    subprocess_language.os.write.assert_not_called()

    monkeypatch.setattr(subprocess_language.os, "write", mock.Mock(return_value=0))
    with pytest.raises(OSError, match="Incomplete stdin write"):
        lang._write_submission("code", SimpleNamespace(is_current=lambda: True))
    assert blocking_calls == [(7, False), (7, True)]


def test_write_submission_ignores_restore_blocking_failure(monkeypatch):
    """A descriptor restore failure does not discard an accepted submission."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    calls = []

    def set_blocking(fd, blocking):
        calls.append((fd, blocking))
        if blocking:
            raise OSError("descriptor closed")

    monkeypatch.setattr(subprocess_language.os, "set_blocking", set_blocking, raising=False)
    monkeypatch.setattr(subprocess_language.os, "write", lambda fd, data: len(data))
    assert lang._write_submission("code", SimpleNamespace(is_current=lambda: True)) is True
    assert calls == [(7, False), (7, True)]


def test_streaming_admission_revocation_skips_submission_and_logs_verbose(monkeypatch):
    """A revoked dispatch stops before clearing done or writing to stdin."""
    lang = _with_process(_language())
    lang.verbose = True
    events = []

    class Admission:
        def dispatch(self, callback):
            events.append("dispatch")
            return False

    lang.done.set()
    assert list(lang._stream_processed_code("echo hi", Admission())) == []
    assert events == ["dispatch"]
    assert lang.done.is_set()

    class AcceptedAdmission:
        def dispatch(self, callback):
            callback()
            return True

    lang._write_submission = mock.Mock(return_value=False)
    assert list(lang._stream_processed_code("echo hi", AcceptedAdmission())) == []
    assert lang._write_submission.call_count == 1
    assert lang.process.stdin.write.call_count == 0


def test_write_submission_rechecks_admission_while_waiting_for_writer_lock():
    """A revoked submission must exit while another submission holds the writer lock."""
    lang = _language()
    stdin = _Stdin(fileno_value=7)
    lang.process = SimpleNamespace(stdin=stdin)

    class ContendedLock:
        def __init__(self):
            self.timeouts = []

        def acquire(self, timeout=None):
            assert timeout is not None, "writer lock waits must be bounded"
            self.timeouts.append(timeout)
            return False

        def __enter__(self):
            raise AssertionError("writer lock acquisition must be bounded")

        def release(self):
            raise AssertionError("unacquired writer lock was released")

    lock = ContendedLock()
    lang._stdin_write_lock = lock
    checks = iter((True, False))
    admission = SimpleNamespace(_is_current_locked=lambda: next(checks))

    assert lang._write_submission("code", admission) is False
    assert lock.timeouts == [0.05, 0.05]
    assert stdin.writes == []


def test_write_submission_pins_pipe_descriptor_and_closes_own_copy(monkeypatch):
    """Writes use a duplicated descriptor so forgetting/copying cannot hit a reused fd."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    stdin = _Stdin(fileno_value=7)
    lang.process = SimpleNamespace(stdin=stdin)
    calls = {"write": [], "close": [], "blocking": []}

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: 99)
    monkeypatch.setattr(
        subprocess_language.os, "close", lambda fd: calls["close"].append(fd)
    )
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(
        subprocess_language.os,
        "set_blocking",
        lambda fd, blocking: calls["blocking"].append((fd, blocking)),
        raising=False,
    )

    def fake_write(fd, data):
        calls["write"].append((fd, bytes(data)))
        return len(data)

    monkeypatch.setattr(subprocess_language.os, "write", fake_write)
    assert lang._write_submission("echo hi", SimpleNamespace(is_current=lambda: True))
    assert calls["write"] == [(99, b"echo hi\n")]
    assert calls["blocking"] == [(99, False), (99, True)]
    assert calls["close"] == [99]


def _admission():
    """A live admission double that supports direct and dispatch checks."""
    return SimpleNamespace(
        is_current=lambda: True,
        _is_current_locked=lambda: True,
        run_if_current=lambda callback: callback() or True,
        dispatch=lambda callback: callback() or True,
    )


def test_write_submission_cleans_up_descriptor_when_setup_is_interrupted(monkeypatch):
    """Ctrl-C during descriptor mode setup still restores and closes the pinned fd."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.process = SimpleNamespace(stdin=_Stdin(fileno_value=7))
    closed = []
    modes = []

    def interrupted_get_blocking(fd):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: 99)
    monkeypatch.setattr(
        subprocess_language.os, "close", lambda fd: closed.append(fd)
    )
    monkeypatch.setattr(
        subprocess_language.os, "get_blocking", interrupted_get_blocking, raising=False
    )
    monkeypatch.setattr(
        subprocess_language.os,
        "set_blocking",
        lambda fd, blocking: modes.append((fd, blocking)),
        raising=False,
    )
    with pytest.raises(KeyboardInterrupt):
        lang._write_submission("echo hi", _admission())
    assert closed == [99]
    assert modes == []


def test_write_submission_restores_blocking_mode_if_setup_is_interrupted(monkeypatch):
    """Ctrl-C after switching to nonblocking restores the original mode before closing."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.process = SimpleNamespace(stdin=_Stdin(fileno_value=7))
    closed = []
    modes = []

    def set_blocking(fd, blocking):
        modes.append((fd, blocking))
        if not blocking:
            raise KeyboardInterrupt

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: 99)
    monkeypatch.setattr(
        subprocess_language.os, "close", lambda fd: closed.append(fd)
    )
    monkeypatch.setattr(
        subprocess_language.os, "get_blocking", lambda fd: True, raising=False
    )
    monkeypatch.setattr(
        subprocess_language.os, "set_blocking", set_blocking, raising=False
    )
    with pytest.raises(KeyboardInterrupt):
        lang._write_submission("echo hi", _admission())
    assert closed == [99]
    assert modes == [(99, False), (99, True)]


def test_write_submission_cleanup_error_does_not_replace_interrupt(monkeypatch):
    """A partial write interrupted by Ctrl-C discards the process without masking it."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.process = SimpleNamespace(stdin=_Stdin(fileno_value=7))
    lang.start_process = mock.Mock(side_effect=OSError("restart failed"))
    outcomes = iter([2, KeyboardInterrupt()])

    def interrupted_write(fd, data):
        outcome = next(outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: 99)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(
        subprocess_language.os, "get_blocking", lambda fd: True, raising=False
    )
    monkeypatch.setattr(
        subprocess_language.os,
        "set_blocking",
        lambda fd, blocking: None,
        raising=False,
    )
    monkeypatch.setattr(subprocess_language.os, "write", interrupted_write)
    with pytest.raises(KeyboardInterrupt):
        lang._write_submission("echo hi", _admission())
    lang.start_process.assert_called_once_with()


def test_windows_full_pipe_error_reverts_echo_filter_only_once(monkeypatch):
    """A Windows ENOSPC pipe report does not invoke the echo rollback hook twice."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.process = SimpleNamespace(stdin=_Stdin(fileno_value=7))
    payload = b"echo hi\n"
    outcomes = iter([OSError(errno.ENOSPC, "pipe full"), len(payload)])
    waits = []
    aborted = []

    def write(fd, data):
        outcome = next(outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="nt")
    proxy.dup = lambda fd: 99
    proxy.close = lambda fd: None
    proxy.get_blocking = lambda fd: True
    proxy.set_blocking = lambda fd, blocking: None
    proxy.write = write
    monkeypatch.setattr(lang, "_wait_writable", lambda fd, timeout: waits.append(fd))
    assert lang._write_submission(
        "echo hi",
        _admission(),
        on_write_started=lambda: None,
        on_write_aborted=lambda: aborted.append(True),
    ) is True
    assert aborted == [True]
    assert waits == [99]


def test_nonblocking_write_rollback_is_atomic_with_echo_consumption(monkeypatch):
    """A reader cannot consume echo debt before a failed first write rolls it back."""
    from interpreter.core.computer.terminal.languages import subprocess_language
    from tests.helpers import ObservingRLock

    lang = _language()
    echo_lock = ObservingRLock()
    lang._echoed_input_lock = echo_lock
    lang.process = SimpleNamespace(stdin=_Stdin(fileno_value=7))
    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="nt")
    proxy.dup = lambda fd: 99
    proxy.close = lambda fd: None
    proxy.get_blocking = lambda fd: True
    proxy.set_blocking = lambda fd, blocking: None
    results = []
    reader = None

    def write(fd, data):
        nonlocal reader

        def consume():
            results.append(lang._consume_echoed_input_line())

        reader = threading.Thread(target=consume)
        reader.start()
        # Wait until the reader is blocked acquiring the echo guard held by
        # this failed write, so rollback must complete before consumption.
        assert echo_lock.attempted.wait(2)
        raise OSError(errno.EIO, "write failed")

    proxy.write = write
    with pytest.raises(OSError):
        lang._write_submission(
            "echo hi",
            _admission(),
            on_write_started=lambda: lang._queue_echoed_input_lines(2),
            on_write_aborted=lambda: lang._remove_last_queued_echoed_input_lines(2),
            write_guard=echo_lock,
        )
    reader.join(2)
    assert not reader.is_alive()
    assert results == [False]
    assert list(lang._echoed_input_counts) == []


def test_write_submission_activates_only_after_bytes_accepted(monkeypatch):
    """A blocked first write stays revocable and does not activate the launch token."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.done.set()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    events = []
    outcomes = iter([BlockingIOError(), 2, len("code\n") - 2])

    class Admission:
        def _is_current_locked(self):
            return True

        def is_current(self):
            return True

        def _activate_locked(self):
            events.append(("activated", lang.done.is_set()))

    def fake_write(fd, data):
        outcome = next(outcomes)
        events.append(("write", None if lang.done.is_set() else "cleared"))
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: 99)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, b: None, raising=False)
    monkeypatch.setattr(subprocess_language.os, "write", fake_write)
    waits = []
    monkeypatch.setattr(
        lang,
        "_wait_writable",
        lambda fd, timeout: (
            waits.append((fd, timeout)),
            events.append(("wait", lang.done.is_set())),
        ),
    )

    assert lang._write_submission(
        "code", Admission(), clear_done=True
    ) is True
    # The attempted blocked write restores done, so the old completed state is
    # never announced as absent before the new bytes are actually accepted.
    assert waits == [(99, 0.05)]
    assert events == [
        ("write", "cleared"),
        ("wait", True),
        ("write", "cleared"),
        ("activated", False),
        ("write", "cleared"),
    ]
    assert not lang.done.is_set()


@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows waits without select.poll",
)
def test_wait_writable_prefers_poll_for_high_descriptors(monkeypatch):
    """Writable waits use poll() where available instead of fd-limited select()."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    calls = []

    class FakePoller:
        def register(self, fd, events):
            calls.append(("register", fd, events))

        def poll(self, timeout):
            calls.append(("poll", timeout))

    monkeypatch.setattr(subprocess_language.select, "poll", lambda: FakePoller(), raising=False)
    monkeypatch.setattr(subprocess_language.select, "POLLOUT", 17, raising=False)
    monkeypatch.setattr(
        subprocess_language.select,
        "select",
        lambda *args: (_ for _ in ()).throw(AssertionError("select must not run")),
    )
    subprocess_language.SubprocessLanguage._wait_writable(10000, 0.05)
    assert calls == [
        ("register", 10000, 17),
        ("poll", 50),
    ]


def test_windows_zero_byte_write_waits_and_preserves_done(monkeypatch):
    """A full Windows pipe reporting zero bytes waits instead of failing or activating."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.done.set()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    payload = b"code\n"
    writes = []
    events = []

    class Admission:
        def _is_current_locked(self):
            return True

        def _activate_locked(self):
            events.append(("activated", lang.done.is_set()))

    def fake_write(fd, data):
        assert lang.done.is_set() is False
        writes.append((fd, bytes(data), lang.done.is_set()))
        if len(writes) == 1:
            return 0
        return len(payload)

    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="nt")
    proxy.dup = lambda fd: 99
    proxy.write = fake_write
    waits = []

    def fake_wait(fd, timeout):
        waits.append((fd, timeout, lang.done.is_set()))

    monkeypatch.setattr(lang, "_wait_writable", fake_wait)

    assert lang._write_submission("code", Admission(), clear_done=True) is True
    assert writes == [(99, payload, False), (99, payload, False)]
    assert waits == [(99, 0.05, True)]
    assert events == [("activated", False)]


def test_buffered_submission_rechecks_owner_before_clearing_done(monkeypatch):
    """Revocation after admission dispatch prevents buffered writes and done clearing."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.done.set()
    stdin = _Stdin(fileno_error=OSError("no fileno"))
    lang.process = SimpleNamespace(stdin=stdin)

    class RevokedBeforeBuffered:
        checks = 0

        def _is_current_locked(self):
            self.checks += 1
            return self.checks == 1

    admission = RevokedBeforeBuffered()
    monkeypatch.setattr(
        subprocess_language.os,
        "get_blocking",
        lambda fd: (_ for _ in ()).throw(AssertionError("must not probe fd")),
        raising=False,
    )
    assert lang._write_submission("code", admission, clear_done=True) is False
    assert stdin.writes == []
    assert stdin.flush_count == 0
    assert lang.done.is_set()


def test_buffered_submission_never_writes_for_revocable_launch(monkeypatch):
    """Without a pinned descriptor a revocable launch writes no buffered bytes."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, _proxy = _use_os_proxy(monkeypatch, name="posix")
    lang = _language()
    lang.done.set()
    stdin = _Stdin(fileno_error=OSError("no fileno"))
    lang.process = SimpleNamespace(stdin=stdin)

    class RevokedAtActivation:
        checks = 0

        def _is_current_locked(self):
            self.checks += 1
            return self.checks < 3

        def _activate_locked(self):
            raise AssertionError("revoked owner must not activate")

    monkeypatch.setattr(
        subprocess_language.os,
        "get_blocking",
        lambda fd: (_ for _ in ()).throw(AssertionError("must not probe fd")),
        raising=False,
    )
    admission = RevokedAtActivation()
    assert lang._write_submission("code", admission, clear_done=True) is False
    assert admission.checks == 1
    assert stdin.writes == []
    assert stdin.flush_count == 0
    assert lang.done.is_set()


def test_write_submission_interrupt_after_partial_write_discards_process(monkeypatch):
    """Ctrl-C after stdin accepted bytes restarts the partially written process."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    lang.start_process = mock.Mock()
    writes = iter([2, KeyboardInterrupt()])

    def fake_write(fd, data):
        outcome = next(writes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    class Admission:
        def _is_current_locked(self):
            return True

        def is_current(self):
            return True

        def run_if_current(self, callback):
            callback()
            return True

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, b: None, raising=False)
    monkeypatch.setattr(subprocess_language.os, "write", fake_write)

    with pytest.raises(KeyboardInterrupt):
        lang._write_submission("long code\n", Admission())

    lang.start_process.assert_called_once_with()


def test_write_submission_rejects_revocable_launch_without_valid_fileno(monkeypatch):
    """Missing or non-integer filenodes fail safely instead of buffering."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, _proxy = _use_os_proxy(monkeypatch, name="posix")

    class Admission:
        def _is_current_locked(self):
            return True

    stdin = SimpleNamespace(write=mock.Mock(), flush=mock.Mock())
    lang = _language()
    lang.process = SimpleNamespace(stdin=stdin)
    assert lang._write_submission("x", Admission()) is False
    stdin.write.assert_not_called()

    lang = _language()
    stdin = _Stdin(fileno_value="bad")
    lang.process = SimpleNamespace(stdin=stdin)
    assert lang._write_submission("x", Admission()) is False
    assert stdin.writes == []


def test_write_submission_requires_stdin_and_survives_close_failure(monkeypatch):
    """Missing stdin raises, and descriptor cleanup ignores close errors."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    class Admission:
        def _is_current_locked(self):
            return True

    lang = _language()
    lang.process = SimpleNamespace(stdin=None)
    with pytest.raises(OSError, match="stdin is not available"):
        lang._write_submission("x", Admission())

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, flag: None, raising=False)
    monkeypatch.setattr(subprocess_language.os, "write", lambda fd, data: len(data))
    monkeypatch.setattr(
        subprocess_language.os,
        "close",
        mock.Mock(side_effect=OSError("already closed")),
    )
    assert lang._write_submission("x", Admission()) is True
    assert stdin.flush_count == 0


def test_write_submission_zero_write_and_interrupted_retry(monkeypatch):
    """Zero-byte writes fail instead of looping; EINTR retries cleanly."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    class Admission:
        def _is_current_locked(self):
            return True

    lang = _language()
    lang.process = SimpleNamespace(stdin=_Stdin())
    lang.done.set()
    # Exercise the non-Windows incomplete-write branch even on Windows CI;
    # Windows treats zero-byte writes as a full pipe and retries until writable.
    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="posix")
    proxy.write = lambda fd, data: 0
    with pytest.raises(OSError, match="Incomplete stdin write"):
        lang._write_submission("x", Admission(), clear_done=True)
    assert lang.done.is_set()

    outcomes = iter([InterruptedError(), 2])

    def flaky_write(fd, data):
        result = next(outcomes)
        if isinstance(result, BaseException):
            raise result
        return result

    proxy.write = flaky_write
    assert lang._write_submission("x", Admission()) is True


def test_write_submission_returns_false_when_admission_revokes_midwrite(monkeypatch):
    """A revoked partial write discards the process through active-token ownership."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    state = {"current": True, "discarded": False}

    class Admission:
        def _is_current_locked(self):
            return state["current"]

        def run_if_active(self, callback):
            state["discarded"] = True
            callback()
            return True

    stdin = _Stdin()
    lang = _language()
    lang.process = SimpleNamespace(stdin=stdin)
    lang.start_process = mock.Mock()
    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, flag: None, raising=False)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)

    def partial_write(fd, data):
        state["current"] = False
        return 1

    monkeypatch.setattr(subprocess_language.os, "write", partial_write)
    assert lang._write_submission("abc", Admission()) is False
    assert state["discarded"] is True
    lang.start_process.assert_called_once_with()


def test_discard_partially_written_submission_fallback_admissions():
    """Fallback ownership hooks restart once and report unsupported admissions."""
    lang = _language()
    lang.start_process = mock.Mock()
    current = SimpleNamespace(
        run_if_current=lambda callback: (callback(), True)[1]
    )
    dispatch = SimpleNamespace(
        dispatch=lambda callback: (callback(), True)[1]
    )

    assert lang._discard_partially_written_submission(None) is True
    assert lang._discard_partially_written_submission(current) is True
    assert lang._discard_partially_written_submission(dispatch) is True
    assert lang._discard_partially_written_submission(SimpleNamespace()) is False
    assert lang.start_process.call_count == 3


def test_write_submission_ignores_failed_discard_after_revocation(monkeypatch):
    """Cleanup failure during a revoked partial write still returns False."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    state = {"current": True}

    class Admission:
        def _is_current_locked(self):
            return state["current"]

        def run_if_active(self, callback):
            raise RuntimeError("cleanup failed")

    stdin = _Stdin()
    lang = _language()
    lang.process = SimpleNamespace(stdin=stdin)
    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, flag: None, raising=False)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)

    def partial_write(fd, data):
        state["current"] = False
        return 1

    monkeypatch.setattr(subprocess_language.os, "write", partial_write)
    assert lang._write_submission("abc", Admission()) is False


def test_write_submission_discards_partial_run_after_parent_revocation(monkeypatch):
    """An active child still discards stdin after its parent launch is revoked."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    terminal = Terminal(computer=SimpleNamespace())
    runtime = object()
    parent_token = object()
    child_token = object()
    terminal._active_languages["custom"] = runtime
    terminal._pending_run_tokens["custom"] = {
        parent_token: runtime,
        child_token: runtime,
    }
    parent = _LaunchGuard(terminal, "custom", runtime, parent_token)
    child = _RunAdmission(
        terminal,
        "custom",
        runtime,
        child_token,
        parent_guard=parent,
    )
    stdin = _Stdin()
    lang = _language()
    lang.process = SimpleNamespace(stdin=stdin)
    lang.start_process = mock.Mock()
    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, flag: None, raising=False)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)

    def partial_write(fd, data):
        terminal._pending_run_tokens["custom"].pop(parent_token, None)
        return 1

    monkeypatch.setattr(subprocess_language.os, "write", partial_write)
    assert lang._write_submission("abc", child) is False
    lang.start_process.assert_called_once_with()


@pytest.mark.windows_ci
@pytest.mark.timeout(30)
@pytest.mark.skipif(
    not (sys.platform == "win32" and not hasattr(os, "set_blocking")),
    reason="requires Windows Python without os.set_blocking (Python 3.11)",
)
def test_real_windows_python_without_set_blocking_submits_command():
    """A normal terminal submission works on Windows Python 3.11 pipes."""
    from interpreter import OpenInterpreter
    from tests.helpers import console_output_text

    interpreter = OpenInterpreter(conversation_history=False, offline=True)
    try:
        chunks = list(interpreter.computer.run("shell", "echo windows311_probe"))
        output = console_output_text(chunks)
        assert "windows311_probe" in output
        assert "Could not submit code" not in output
    finally:
        interpreter.computer.terminal.terminate()



@pytest.mark.windows_ci
@pytest.mark.timeout(30)
@pytest.mark.skipif(
    not (sys.platform == "win32" and not hasattr(os, "set_blocking")),
    reason="requires Windows Python without os.set_blocking (Python 3.11)",
)
def test_real_windows_blocking_cancel_quarantines_full_pipe_with_inherited_reader(
    tmp_path,
):
    """Cancelling a full Windows pipe retained by a child exits and quarantines."""
    import subprocess

    from interpreter.core.computer.terminal.languages.shell import Shell

    pid_path = tmp_path / "child.pid"
    code = (
        "import os,time;"
        f"open({str(pid_path)!r},'w').write(str(os.getpid()));"
        "time.sleep(30)"
    )
    command = f'"{sys.executable}" -c "{code}"\r\n'
    proc = subprocess.Popen(
        ["cmd.exe"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    lang = Shell()
    child_pid = None
    try:
        proc.stdin.write(command)
        proc.stdin.flush()
        deadline = time.monotonic() + 10
        while not pid_path.exists() or not pid_path.read_text().strip():
            assert time.monotonic() < deadline, "background child did not start"
            time.sleep(0.05)
        child_pid = int(pid_path.read_text().strip())
        proc.kill()
        proc.wait(timeout=5)

        revoked = threading.Event()

        class Admission:
            def _is_current_locked(self):
                return not revoked.is_set()

            def is_current(self):
                return not revoked.is_set()

            def run_if_inflight_submission(self, callback):
                return False

        def revoke_when_writer_is_full():
            time.sleep(0.5)
            revoked.set()

        revoker = threading.Thread(target=revoke_when_writer_is_full, daemon=True)
        revoker.start()
        started = time.monotonic()
        assert (
            lang._write_blocking_submission(
                "x" * 2_000_000 + "\n",
                Admission(),
                proc.stdin,
                clear_done=True,
            )
            is False
        )
        assert time.monotonic() - started < 5
        assert lang._has_unfinished_stdin_writer()
    finally:
        if child_pid is not None:
            subprocess.run(
                ["taskkill", "/F", "/PID", str(child_pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        try:
            proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    deadline = time.monotonic() + 5
    while lang._has_unfinished_stdin_writer() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not lang._has_unfinished_stdin_writer()


def test_windows_python_311_blocking_fallback_writes_admitted_submission(
    monkeypatch,
):
    """Missing os.set_blocking still submits through the admitted blocking path."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    activated = []
    discarded = []

    class Admission:
        def _is_current_locked(self):
            return True

        def is_current(self):
            return True

        def _activate_locked(self):
            activated.append(True)

        def run_if_active(self, callback):
            discarded.append(True)
            return False

    assert lang._write_submission("echo hi", Admission(), clear_done=True) is True
    assert stdin.writes == ["echo hi\n"]
    assert stdin.flush_count == 1
    assert activated == [True]
    assert discarded == []


def test_windows_python_311_blocking_fallback_rolls_back_hook_failure(monkeypatch):
    """A failure while arming the echo filter restores done before any write."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    lang = _language()
    lang.done.set()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)

    class Admission:
        def _is_current_locked(self):
            return True

    def fail_hook():
        raise OSError("filter setup failed")

    with pytest.raises(OSError, match="filter setup failed"):
        lang._write_submission(
            "echo hi",
            Admission(),
            clear_done=True,
            on_write_started=fail_hook,
        )

    assert lang.done.is_set()
    assert stdin.writes == []


def test_windows_python_311_blocking_fallback_revokes_blocked_write(monkeypatch):
    """Revoking a pending real admission cancels its blocked writer before return."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    lang = _language()
    terminal = Terminal(computer=SimpleNamespace())
    token = object()
    predecessor_token = object()
    terminal._active_languages["shell"] = lang
    terminal._active_run_tokens["shell"] = predecessor_token
    terminal._pending_run_tokens["shell"] = {token: lang}
    terminal._pending_run_conversations[token] = object()
    terminal._pending_run_order[token] = 1
    admission = _RunAdmission(terminal, "shell", lang, token)
    started = threading.Event()
    release = threading.Event()
    writer_stopped = threading.Event()

    class BlockingStdin:
        encoding = "utf-8"
        errors = "replace"

        def write(self, data):
            started.set()
            try:
                assert release.wait(2)
            finally:
                writer_stopped.set()

        def flush(self):
            pass

        def fileno(self):
            return 7

    lang.process = SimpleNamespace(stdin=BlockingStdin())

    def discard():
        release.set()

    lang.start_process = mock.Mock(side_effect=discard)
    revoker = threading.Thread(
        target=lambda: (started.wait(2), terminal.invalidate_conversation_runs())
    )
    revoker.start()
    try:
        assert lang._write_submission("echo hi", admission) is False
        assert started.is_set()
        assert writer_stopped.is_set()
        lang.start_process.assert_called_once_with()
        assert terminal._active_run_tokens["shell"] is predecessor_token
        assert not lang._stdin_write_lock.locked()
    finally:
        release.set()
        revoker.join(2)


def test_windows_python_311_blocking_fallback_rechecks_admission_before_write(
    monkeypatch,
):
    """A revocation before the worker starts prevents any stdin bytes from being sent."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    state = {"current": True}

    class Admission:
        def _is_current_locked(self):
            return state["current"]

    start_delayed = threading.Event()
    allow_start = threading.Event()
    real_thread = threading.Thread

    class DelayedThread(real_thread):
        def start(self):
            start_delayed.set()
            assert allow_start.wait(2)
            super().start()

    proxy_threading = SimpleNamespace(
        Thread=DelayedThread, Event=threading.Event, Lock=threading.Lock
    )
    monkeypatch.setattr(subprocess_language, "threading", proxy_threading)
    outcome = []

    def run():
        outcome.append(lang._write_submission("echo hi", Admission()))

    worker = real_thread(target=run)
    worker.start()
    try:
        assert start_delayed.wait(2)
        state["current"] = False
        allow_start.set()
        worker.join(2)
    finally:
        allow_start.set()
        worker.join(2)

    assert outcome == [False]
    assert stdin.writes == []
    assert stdin.flush_count == 0


def test_blocking_writer_revocation_wins_over_later_admission(monkeypatch):
    """A worker that revoked without writing cannot be activated by the final admission check."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    lang.done.set()
    main_thread = threading.current_thread()

    class RevokedInWorker:
        def __init__(self):
            self.activated = False

        def _is_current_locked(self):
            return threading.current_thread() is main_thread

        def _activate_locked(self):
            self.activated = True

    admission = RevokedInWorker()
    assert lang._write_submission("echo hi", admission, clear_done=True) is False
    assert admission.activated is False
    assert stdin.writes == []
    assert stdin.flush_count == 0
    assert lang.done.is_set()


def test_stream_processed_code_reports_unavailable_windows_descriptor_setup(
    monkeypatch,
):
    """Windows reports unsupported descriptor setup instead of silently dropping code."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="nt")
    proxy.dup = mock.Mock(side_effect=OSError("no fds"))
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)

    class Admission:
        def _is_current_locked(self):
            return True

        def is_current(self):
            return True

    chunks = list(lang._stream_processed_code("echo hi", Admission()))
    assert len(chunks) == 1
    assert chunks[0]["type"] == "console"
    assert "Could not submit code" in chunks[0]["content"]
    assert stdin.writes == []


def test_wait_writable_uses_select_without_poll(monkeypatch):
    """Platforms without poll() fall back to select() for writability waits."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, _proxy = _use_os_proxy(monkeypatch, name="posix")
    monkeypatch.setattr(subprocess_language.select, "poll", None, raising=False)
    select = mock.Mock()
    monkeypatch.setattr(subprocess_language.select, "select", select)
    SubprocessLanguage._wait_writable(5, 0.25)
    select.assert_called_once_with([], [5], [], 0.25)


def test_write_submission_without_admission_and_dup_failure(monkeypatch):
    """Unmanaged writes work directly; failed dup fails a revocable launch."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, _proxy = _use_os_proxy(monkeypatch, name="posix")

    class Admission:
        def _is_current_locked(self):
            return True

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    lang.done.set()
    assert lang._write_submission("direct", None, clear_done=True) is True
    assert lang.done.is_set() is False
    assert stdin.writes == ["direct\n"]

    monkeypatch.setattr(
        subprocess_language.os, "dup", mock.Mock(side_effect=OSError("no fds"))
    )
    assert lang._write_submission("fallback", Admission()) is False
    assert stdin.writes == ["direct\n"]


def test_write_submission_fails_when_descriptor_mode_setup_fails(monkeypatch):
    """A revocable launch refuses buffered output if nonblocking setup fails."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, _proxy = _use_os_proxy(monkeypatch, name="posix")

    class Admission:
        def _is_current_locked(self):
            return True

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(
        subprocess_language.os,
        "get_blocking",
        mock.Mock(side_effect=OSError("unsupported")),
        raising=False,
    )
    monkeypatch.setattr(
        subprocess_language.os,
        "close",
        mock.Mock(side_effect=OSError("already closed")),
    )
    assert lang._write_submission("buffered", Admission()) is False
    assert stdin.writes == []


def test_write_submission_retries_full_windows_pipe_without_losing_done(monkeypatch):
    """A full Windows pipe waits outside the lock and resubmits after a retry."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    class Admission:
        def _is_current_locked(self):
            return True

    lang = _language()
    lang.done.set()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    written = []

    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.setattr(subprocess_language.time, "sleep", lambda seconds: None)

    def write(fd, data):
        written.append(bytes(data))
        if len(written) == 1:
            raise OSError(subprocess_language.errno.EAGAIN, "full")
        return len(data)

    proxy.write = write
    assert lang._write_submission("retry", Admission(), clear_done=True) is True
    assert len(written) == 2
    assert lang.done.is_set() is False


def test_write_submission_restores_done_on_interrupt_before_write(monkeypatch):
    """Ctrl-C before any byte is accepted restores the prior done event."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    class Admission:
        def _is_current_locked(self):
            return True

    lang = _language()
    lang.done.set()
    lang.process = SimpleNamespace(stdin=_Stdin())
    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, flag: None, raising=False)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(
        subprocess_language.os,
        "write",
        mock.Mock(side_effect=KeyboardInterrupt),
    )
    with pytest.raises(KeyboardInterrupt):
        lang._write_submission("interrupted", Admission(), clear_done=True)
    assert lang.done.is_set()


def test_echoed_input_queue_lazily_initializes_and_skips_zero_counts():
    """Queued echo accounting initializes state lazily and consumes zero placeholders."""
    lang = _language()
    assert lang.prepare_code("echo hi") == ("echo hi", None)
    lang._remove_last_queued_echoed_input_lines(0)
    lang._remove_last_queued_echoed_input_lines(2)
    assert list(lang._echoed_input_counts) == []
    lang._queue_echoed_input_lines(2)
    assert list(lang._echoed_input_counts) == [2]
    assert lang._consume_echoed_input_line() is True
    assert list(lang._echoed_input_counts) == [1]
    lang._remove_last_queued_echoed_input_lines(1)
    assert list(lang._echoed_input_counts) == []
    lang._echoed_input_counts.append(0)
    assert lang._consume_echoed_input_line() is False
    assert list(lang._echoed_input_counts) == []


def test_process_restart_clears_echo_counts_and_retires_old_readers(monkeypatch):
    """A replacement reader cannot consume successor echo counts from an old process."""
    from interpreter.core.computer.terminal.languages import subprocess_language
    from tests.helpers import ObservingRLock

    lang = _language()
    lang._process_generation = 0
    lang._reader_local = threading.local()
    lang._echoed_input_counts = __import__("collections").deque()
    lang._echoed_input_lock = threading.Lock()
    old_stdout = SimpleNamespace(readline=lambda: "")
    old_stderr = SimpleNamespace(readline=lambda: "")
    new_process = SimpleNamespace(
        stdout=old_stdout, stderr=old_stderr, stdin=mock.Mock()
    )
    threads = []

    class RecordingThread:
        def __init__(self, target=None, args=(), daemon=None):
            self.target = target
            self.args = args
            self.daemon = daemon
            threads.append(self)

        def start(self):
            return None

    monkeypatch.setattr(
        subprocess_language, "threading",
        SimpleNamespace(
            Thread=RecordingThread,
            local=threading.local,
            Lock=lambda: ObservingRLock(),
        ),
    )
    monkeypatch.setattr(
        subprocess_language.subprocess,
        "Popen",
        lambda *args, **kwargs: new_process,
    )
    lang._queue_echoed_input_lines(3)
    assert list(lang._echoed_input_counts) == [3]

    SubprocessLanguage.start_process(lang)

    assert list(lang._echoed_input_counts) == []
    lang._queue_echoed_input_lines(2)
    lang._reader_local.generation = 0
    assert lang._consume_echoed_input_line() is False
    assert list(lang._echoed_input_counts) == [2]
    lang._reader_local.generation = lang._process_generation
    assert lang._consume_echoed_input_line() is True
    assert list(lang._echoed_input_counts) == [1]


def test_retired_reader_discards_echo_and_completion_marker():
    """A retired reader cannot consume successor echo debt or finish its turn."""
    lang = _language()
    lang.done.clear()
    lang._process_generation = 1
    lang._reader_local = threading.local()
    lang._queue_echoed_input_lines(2)
    output_queue = queue.Queue()
    lang.output_queue = output_queue
    lang.line_postprocessor = lambda line: (
        None if lang._consume_echoed_input_line() else line
    )
    lang.detect_end_of_execution = lambda line: "##end_of_execution##" in line
    lines = iter(["echoed input\n", "##end_of_execution##\n"])
    stream = SimpleNamespace(readline=lambda: next(lines, ""))

    lang.handle_stream_output(stream, False, generation=0)

    assert list(lang._echoed_input_counts) == [2]
    assert not lang.done.is_set()
    assert output_queue.empty()


def test_windows_blocking_writer_startup_interrupt_does_not_write(monkeypatch):
    """An interrupt from Thread.start leaves no worker that can submit bytes."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.done.set()
    writes = []
    created = []
    real_thread = threading.Thread

    class InterruptingThread:
        def __init__(self, target=None, args=(), daemon=None):
            self._thread = real_thread(target=target, args=args, daemon=daemon)
            created.append(self)

        def start(self):
            self._thread.start()
            raise KeyboardInterrupt

        def join(self, *args, **kwargs):
            return self._thread.join(*args, **kwargs)

        def is_alive(self):
            return self._thread.is_alive()

    monkeypatch.setattr(
        subprocess_language,
        "threading",
        SimpleNamespace(
            Thread=InterruptingThread,
            Event=threading.Event,
            Lock=threading.Lock,
            RLock=threading.RLock,
            local=threading.local,
        ),
    )

    class BlockingStdin:
        encoding = "utf-8"
        errors = "replace"

        def write(self, data):
            writes.append(data)

        def flush(self):
            pass

        def fileno(self):
            return 7

    started = []
    aborted = []

    class Admission:
        def _is_current_locked(self):
            return True

        def run_if_inflight_submission(self, callback):
            return False

    with pytest.raises(KeyboardInterrupt):
        lang._write_blocking_submission(
            "echo interrupted",
            Admission(),
            BlockingStdin(),
            clear_done=True,
            on_write_started=lambda: started.append(True),
            on_write_aborted=lambda: aborted.append(True),
        )

    assert writes == []
    assert started == []
    assert aborted == []
    assert lang.done.is_set()
    assert len(created) == 1
    created[0].join(2)
    assert not created[0].is_alive()
    assert not lang._has_unfinished_stdin_writer()


def test_terminate_clears_residual_echo_counts_for_partial_submission():
    """Killing a process discards echo counts left by a partially accepted block."""
    lang = _language()
    lang._echoed_input_counts = __import__("collections").deque()
    lang._echoed_input_lock = threading.Lock()
    process = SimpleNamespace(
        terminate=mock.Mock(),
        stdin=mock.Mock(),
        stdout=mock.Mock(),
    )
    lang.process = process
    lang._queue_echoed_input_lines(4)

    lang.terminate()

    assert list(lang._echoed_input_counts) == []
    process.terminate.assert_called_once_with()


def test_windows_blocking_fallback_quarantines_stuck_writer_after_bounded_wait(
    monkeypatch,
):
    """A writer that outlives cancellation blocks later submissions until it exits."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    monkeypatch.setattr(subprocess_language, "_WRITER_CLEANUP_TIMEOUT", 0.05)
    lang = _language()
    started = threading.Event()
    release = threading.Event()
    writer_done = threading.Event()

    class BlockingStdin:
        encoding = "utf-8"
        errors = "replace"

        def write(self, data):
            started.set()
            try:
                assert release.wait(5)
            finally:
                writer_done.set()

        def flush(self):
            pass

        def fileno(self):
            return 7

    lang.process = SimpleNamespace(stdin=BlockingStdin())
    state = {"current": True}

    class Admission:
        def _is_current_locked(self):
            return state["current"]

        def run_if_inflight_submission(self, callback):
            return False

    class CurrentAdmission:
        def _is_current_locked(self):
            return True

        def run_if_inflight_submission(self, callback):
            return False

    outcome = []

    def run():
        outcome.append(lang._write_submission("echo blocked", Admission()))

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert started.wait(2)
        state["current"] = False
        worker.join(2)
        assert not worker.is_alive()
        assert outcome == [False]
        assert lang._has_unfinished_stdin_writer()

        next_stdin = _Stdin()
        lang.process = SimpleNamespace(stdin=next_stdin)
        started_at = time.monotonic()
        assert lang._write_submission("echo next", CurrentAdmission()) is False
        assert time.monotonic() - started_at < 0.2
        assert next_stdin.writes == []
        assert next_stdin.flush_count == 0
    finally:
        release.set()
        writer_done.wait(2)
    deadline = time.monotonic() + 2
    while lang._has_unfinished_stdin_writer() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not lang._has_unfinished_stdin_writer()


@pytest.mark.parametrize(
    "cleanup_error",
    [OSError("restart failed"), KeyboardInterrupt()],
    ids=["oserror", "keyboard-interrupt"],
)
def test_windows_blocking_cancel_propagates_cleanup_error_and_quarantines(
    monkeypatch, cleanup_error
):
    """A failed cleanup reaches the caller while its stuck writer stays fenced."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    monkeypatch.setattr(subprocess_language, "_WRITER_CLEANUP_TIMEOUT", 0.05)
    lang = _language()
    started = threading.Event()
    release = threading.Event()
    writer_done = threading.Event()

    class BlockingStdin:
        encoding = "utf-8"
        errors = "replace"

        def write(self, data):
            started.set()
            try:
                assert release.wait(5)
            finally:
                writer_done.set()

        def flush(self):
            pass

        def fileno(self):
            return 7

    lang.process = SimpleNamespace(stdin=BlockingStdin())
    state = {"current": True}

    class Admission:
        def _is_current_locked(self):
            return state["current"]

        def run_if_inflight_submission(self, callback):
            raise cleanup_error

    outcome = []
    errors = []

    def run():
        try:
            outcome.append(lang._write_submission("echo blocked", Admission()))
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert started.wait(2)
        state["current"] = False
        worker.join(2)
        assert not worker.is_alive()
        assert outcome == []
        assert errors == [cleanup_error]
        assert lang._has_unfinished_stdin_writer()
    finally:
        release.set()
        writer_done.wait(2)
    deadline = time.monotonic() + 2
    while lang._has_unfinished_stdin_writer() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not lang._has_unfinished_stdin_writer()


def test_windows_blocking_writer_cleanup_failure_keeps_original_interrupt(
    monkeypatch,
):
    """Ctrl-C during polling is not replaced by an error from cancelled cleanup."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    monkeypatch.setattr(subprocess_language, "_WRITER_CLEANUP_TIMEOUT", 0.05)
    lang = _language()
    started = threading.Event()
    release = threading.Event()
    writer_done = threading.Event()
    main_thread = threading.current_thread()

    class BlockingStdin:
        encoding = "utf-8"
        errors = "replace"

        def write(self, data):
            started.set()
            try:
                assert release.wait(5)
            finally:
                writer_done.set()

        def flush(self):
            pass

        def fileno(self):
            return 7

    lang.process = SimpleNamespace(stdin=BlockingStdin())

    class Admission:
        def _is_current_locked(self):
            if threading.current_thread() is main_thread and started.is_set():
                raise KeyboardInterrupt
            return True

        def run_if_inflight_submission(self, callback):
            raise OSError("restart failed")

    try:
        with pytest.raises(KeyboardInterrupt):
            lang._write_submission("echo blocked", Admission())
        assert lang._has_unfinished_stdin_writer()
    finally:
        release.set()
        writer_done.wait(2)
    deadline = time.monotonic() + 2
    while lang._has_unfinished_stdin_writer() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not lang._has_unfinished_stdin_writer()
