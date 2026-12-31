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
import shutil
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
    lang.output_queue.put(
        {"type": "console", "format": "output", "content": "cancelled_payload"}
    )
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
    assert lang.output_queue.empty()


@pytest.mark.skipif(shutil.which("bash") is None, reason="requires bash")
@pytest.mark.timeout(30)
def test_cancelled_partial_write_clears_stale_output_before_next_command(monkeypatch):
    """Cancelling a partly written block leaves the next command only its own output."""
    from interpreter.core.computer.terminal.languages import subprocess_language
    from interpreter.core.computer.terminal.languages.shell import Shell

    lang = Shell()
    lang.start_process()
    real_write = subprocess_language.os.write
    write_calls = []

    class Admission:
        def _is_current_locked(self):
            return True

        def is_current(self):
            return True

        def run_if_inflight_submission(self, callback):
            callback()
            return True

        def run_if_active(self, callback):
            callback()
            return True

        def run_if_current(self, callback):
            callback()
            return True

    def partial_then_interrupt(fd, data):
        if not write_calls:
            write_calls.append(True)
            return real_write(fd, bytes(data)[:4])
        raise KeyboardInterrupt

    try:
        lang.output_queue.put(
            {"type": "console", "format": "output", "content": "cancelled_payload"}
        )
        monkeypatch.setattr(
            subprocess_language.os, "write", partial_then_interrupt
        )
        with pytest.raises(KeyboardInterrupt):
            lang._write_submission("echo should_not_run", Admission())
        monkeypatch.setattr(subprocess_language.os, "write", real_write)

        assert lang.output_queue.empty()
        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in lang.run("echo next_payload")
            if chunk.get("type") == "console"
            and chunk.get("format") == "output"
        )
        assert "next_payload" in output
        assert "cancelled_payload" not in output
        assert "should_not_run" not in output
    finally:
        monkeypatch.setattr(subprocess_language.os, "write", real_write)
        lang.terminate()


def test_write_submission_interrupt_during_first_write_discards_inflight(monkeypatch):
    """Ctrl-C around an accepted first write restarts even before offset is recorded."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    lang.start_process = mock.Mock()

    class Admission:
        def _is_current_locked(self):
            return True

        def run_if_inflight_submission(self, callback):
            callback()
            return True

        def run_if_active(self, callback):
            raise AssertionError("pre-activation cleanup must use owner-checked path")

    def accepted_then_interrupt(fd, data):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, blocking: None, raising=False)
    monkeypatch.setattr(subprocess_language.os, "write", accepted_then_interrupt)

    with pytest.raises(KeyboardInterrupt):
        lang._write_submission("long code\n", Admission())

    lang.start_process.assert_called_once_with()


def test_write_submission_interrupt_during_activation_discards_inflight(monkeypatch):
    """Ctrl-C during admission activation permits owner-checked cleanup before active token."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    lang.start_process = mock.Mock()

    class Admission:
        def _is_current_locked(self):
            return True

        def _activate_locked(self):
            raise KeyboardInterrupt

        def run_if_inflight_submission(self, callback):
            callback()
            return True

        def run_if_active(self, callback):
            raise AssertionError("pre-activation cleanup must use owner-checked path")

    monkeypatch.setattr(subprocess_language.os, "dup", lambda fd: fd)
    monkeypatch.setattr(subprocess_language.os, "close", lambda fd: None)
    monkeypatch.setattr(subprocess_language.os, "get_blocking", lambda fd: True, raising=False)
    monkeypatch.setattr(subprocess_language.os, "set_blocking", lambda fd, blocking: None, raising=False)
    monkeypatch.setattr(subprocess_language.os, "write", lambda fd, data: 2)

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
    pid_literal = str(pid_path).replace("\\", "\\\\").replace("'", "\\'")
    code = (
        "import os,time;"
        f"open('{pid_literal}','w').write(str(os.getpid()));"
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


@pytest.mark.timeout(30)
def test_blocking_cancel_keeps_run_lock_free_when_stdin_close_would_block(tmp_path):
    """Cancellation must time out and release the launch lock while a pipe stays held."""
    import signal
    import subprocess

    from interpreter.core.computer.terminal.languages import subprocess_language

    pid_path = tmp_path / "grandchild.pid"
    child_code = (
        "import subprocess, sys, time;"
        "grandchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        f"open({str(pid_path)!r}, 'w').write(str(grandchild.pid));"
        "time.sleep(60)"
    )
    lang = SubprocessLanguage()
    lang.start_cmd = [sys.executable, "-c", child_code]
    terminal = Terminal(computer=SimpleNamespace())
    descendant_pid = None
    try:
        lang.start_process()
        deadline = time.monotonic() + 10
        while not pid_path.exists() or not pid_path.read_text().strip():
            assert time.monotonic() < deadline, "descendant did not start"
            time.sleep(0.05)
        descendant_pid = int(pid_path.read_text().strip())
        # Replacement cleanup restarts start_cmd; avoid spawning another
        # grandchild whose pid would not be the tracked descendant_pid.
        lang.start_cmd = [sys.executable, "-c", "import time; time.sleep(60)"]

        runtime = lang
        run_token = object()
        terminal._active_languages["custom"] = runtime
        terminal._pending_run_tokens["custom"] = {run_token: runtime}
        admission = _RunAdmission(terminal, "custom", runtime, run_token)

        write_started = threading.Event()
        cleanup_started = threading.Event()
        lock_observed = threading.Event()
        lock_acquired_during_cleanup = threading.Event()
        original_discard = lang._discard_partially_written_submission

        def discard_after_observation(*args, **kwargs):
            cleanup_started.set()
            assert lock_observed.wait(5), "observer did not acquire the launch lock"
            return original_discard(*args, **kwargs)

        lang._discard_partially_written_submission = discard_after_observation

        def revoke_submission():
            assert write_started.wait(5)
            # Let the writer fill the pipe and block in stdin.write().
            time.sleep(0.2)
            with terminal._run_lock:
                terminal._pending_run_tokens.pop("custom", None)

        def observe_run_lock():
            assert cleanup_started.wait(5)
            # Cleanup is blocked until this acquisition succeeds, so the test
            # proves _run_lock is available while cancellation waits on the
            # blocked stdin writer rather than relying on a sleep or timeout.
            with terminal._run_lock:
                lock_acquired_during_cleanup.set()
            lock_observed.set()

        revoker = threading.Thread(target=revoke_submission, daemon=True)
        lock_observer = threading.Thread(target=observe_run_lock, daemon=True)
        revoker.start()
        lock_observer.start()

        started_at = time.monotonic()
        assert (
            lang._write_blocking_submission(
                "x" * 2_000_000 + "\n",
                admission,
                lang.process.stdin,
                on_write_started=write_started.set,
            )
            is False
        )
        elapsed = time.monotonic() - started_at
        revoker.join(2)
        lock_observer.join(3)

        assert elapsed < subprocess_language._WRITER_CLEANUP_TIMEOUT + 0.7
        assert lock_acquired_during_cleanup.is_set()
        assert lock_observed.is_set()
        assert lang._has_unfinished_stdin_writer()
    finally:
        if descendant_pid is not None:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/PID", str(descendant_pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
            else:
                try:
                    os.kill(descendant_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            lang.terminate()
        except Exception:
            pass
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

    assert len(created) == 1
    created[0].join(2)
    assert not created[0].is_alive()
    assert writes == []
    assert started == []
    assert aborted == []
    assert lang.done.is_set()
    assert not lang._has_unfinished_stdin_writer()


def test_stdin_writer_registration_release_is_idempotent():
    """A stale writer cleanup token cannot release a successor's pipe registration."""
    lang = _language()
    closed = []

    class Stdin:
        def close(self):
            closed.append("close")

    stdin = Stdin()
    old_token = lang._begin_active_stdin_write(stdin)
    lang._finish_active_stdin_write(stdin, old_token)
    new_token = lang._begin_active_stdin_write(stdin)
    lang._finish_active_stdin_write(stdin, old_token)
    lang._close_stdin_when_writer_idle(stdin)
    assert closed == []
    lang._finish_active_stdin_write(stdin, new_token)
    assert closed == ["close"]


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


def test_terminate_preserves_echo_counts_when_process_termination_fails():
    """Failed termination leaves echoed source filtering active while the process survives."""
    import collections

    lang = _language()
    lang._echoed_input_counts = collections.deque([4])
    lang._echoed_input_lock = threading.Lock()
    process = SimpleNamespace(
        terminate=mock.Mock(side_effect=OSError("termination denied")),
        stdin=mock.Mock(),
        stdout=mock.Mock(),
    )
    lang.process = process

    with pytest.raises(OSError, match="termination denied"):
        lang.terminate()

    assert list(lang._echoed_input_counts) == [4]


def test_windows_blocking_fallback_quarantines_stuck_writer_after_bounded_wait(
    monkeypatch,
):
    """A stuck writer fences its old pipe while a replacement pipe accepts work."""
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

    old_stdin = BlockingStdin()
    lang.process = SimpleNamespace(stdin=old_stdin)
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
        assert lang._has_unfinished_stdin_writer(old_stdin)

        lang.process = SimpleNamespace(stdin=old_stdin)
        started_at = time.monotonic()
        assert lang._write_submission("echo old", CurrentAdmission()) is False
        assert time.monotonic() - started_at < 0.2

        next_stdin = _Stdin()
        assert not lang._has_unfinished_stdin_writer(next_stdin)
        lang.process = SimpleNamespace(stdin=next_stdin)
        started_at = time.monotonic()
        assert lang._write_submission("echo next", CurrentAdmission()) is True
        assert time.monotonic() - started_at < 0.2
        assert next_stdin.writes == ["echo next\n"]
        assert next_stdin.flush_count == 1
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


def test_begin_run_skips_start_when_process_appears_inside_dispatch():
    """A process installed during admission dispatch is not spawned a second time."""
    lang = _language()
    existing = SimpleNamespace(stdin=mock.Mock(), stdout=None, stderr=None)

    class Admission:
        def run_if_current(self, callback):
            lang.process = existing
            callback()
            return True

    lang._stream_processed_code = mock.Mock(return_value=iter(()))

    assert list(lang.begin_run("echo hi", Admission())) == []
    lang.start_process.assert_not_called()
    assert lang.process is existing


def test_discard_inflight_submission_falls_back_to_run_if_active():
    """In-flight revocation without a callable hook falls back to the active-token hook."""
    lang = _language()
    started = []

    class Admission:
        def run_if_active(self, callback):
            callback()
            return True

    assert lang._discard_partially_written_submission(
        Admission(), in_flight=True
    ) is True
    lang.start_process.assert_called_once_with()


def test_blocking_fallback_success_runs_hooks_and_polls_current_admission(monkeypatch):
    """A successful blocking write arms hooks and polls a still-current admission."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    lang = _language()
    lang.done.set()
    started = threading.Event()
    release = threading.Event()
    hooks = {"started": 0, "aborted": 0}

    class BlockingStdin:
        encoding = "utf-8"
        errors = "replace"

        def write(self, data):
            started.set()
            assert release.wait(2)

        def flush(self):
            pass

        def fileno(self):
            return 7

    stdin = BlockingStdin()
    lang.process = SimpleNamespace(stdin=stdin)
    main_thread = threading.current_thread()

    class Admission:
        def __init__(self):
            self.main_checks = 0

        def _is_current_locked(self):
            if threading.current_thread() is main_thread:
                self.main_checks += 1
                release.set()
            return True

    admission = Admission()

    def note_started():
        hooks["started"] += 1
        assert not lang.done.is_set()

    def note_aborted():
        hooks["aborted"] += 1

    assert lang._write_blocking_submission(
        "echo hi",
        admission,
        stdin,
        clear_done=True,
        on_write_started=note_started,
        on_write_aborted=note_aborted,
    ) is True
    assert started.is_set()
    assert hooks == {"started": 1, "aborted": 0}
    assert admission.main_checks >= 1
    assert not lang.done.is_set()


def test_blocking_fallback_hook_failure_skips_done_restore_without_previous_done(
    monkeypatch,
):
    """A hook failure with clear_done disabled propagates without restoring done."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    lang = _language()
    lang.done.clear()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)

    class Admission:
        def _is_current_locked(self):
            return True

    def fail_started():
        raise OSError("hook failed")

    with pytest.raises(OSError, match="hook failed"):
        lang._write_blocking_submission(
            "echo hi",
            Admission(),
            stdin,
            clear_done=False,
            on_write_started=fail_started,
        )

    assert not lang.done.is_set()
    assert stdin.writes == []


def test_blocking_fallback_aborts_filter_and_restores_done_on_write_error(
    monkeypatch,
):
    """A blocking write error rolls back an installed echo filter and restores done."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    lang = _language()
    lang.done.set()
    stdin = _Stdin()
    stdin.write = mock.Mock(side_effect=OSError("stdin boom"))
    lang.process = SimpleNamespace(stdin=stdin)
    started = []
    aborted = []

    class Admission:
        def _is_current_locked(self):
            return True

    def fail_abort():
        aborted.append(True)
        raise RuntimeError("abort failed")

    with pytest.raises(OSError, match="stdin boom"):
        lang._write_blocking_submission(
            "echo hi",
            Admission(),
            stdin,
            clear_done=True,
            on_write_started=lambda: started.append(True),
            on_write_aborted=fail_abort,
        )

    assert started == [True]
    assert aborted == [True]
    assert lang.done.is_set()
    assert stdin.writes == []


def test_blocking_cancel_wait_error_restores_done_and_quarantines_writer(
    monkeypatch,
):
    """A cleanup wait failure propagates after restoring done and fencing the writer."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    monkeypatch.setattr(subprocess_language, "_WRITER_CLEANUP_TIMEOUT", 0.123)

    class RaisingWaitEvent(threading.Event):
        def wait(self, timeout=None):
            if timeout == 0.123:
                raise OSError("cleanup wait failed")
            return super().wait(timeout)

    monkeypatch.setattr(
        subprocess_language,
        "threading",
        SimpleNamespace(
            Event=RaisingWaitEvent,
            Thread=threading.Thread,
            Lock=threading.Lock,
        ),
    )
    lang = _language()
    lang.done.set()
    started = threading.Event()
    release = threading.Event()

    class BlockingStdin:
        encoding = "utf-8"
        errors = "replace"

        def write(self, data):
            started.set()
            assert release.wait(2)

        def flush(self):
            pass

        def fileno(self):
            return 7

    stdin = BlockingStdin()
    lang.process = SimpleNamespace(stdin=stdin)

    class Admission:
        def __init__(self):
            self.revoked = False

        def _is_current_locked(self):
            return not self.revoked

        def run_if_inflight_submission(self, callback):
            return False

    admission = Admission()

    def write_and_revoke(data):
        admission.revoked = True
        started.set()
        assert release.wait(5)

    stdin.write = write_and_revoke
    try:
        with pytest.raises(OSError, match="cleanup wait failed"):
            lang._write_blocking_submission(
                "echo blocked",
                admission,
                stdin,
                clear_done=True,
            )
        assert lang.done.is_set()
        assert lang._has_unfinished_stdin_writer()
    finally:
        release.set()

    deadline = time.monotonic() + 2
    while lang._has_unfinished_stdin_writer() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not lang._has_unfinished_stdin_writer()


def test_blocking_writer_start_failure_restores_done_after_prepare(monkeypatch):
    """A thread start failure after preparing a cleared done event restores it."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")

    class ImmediateEvent(threading.Event):
        def wait(self, timeout=None):
            if timeout is None:
                return True
            return super().wait(timeout)

    class FailingThread:
        def __init__(self, target=None, daemon=None):
            self._target = target

        def start(self):
            self._target()
            raise KeyboardInterrupt

    monkeypatch.setattr(
        subprocess_language,
        "threading",
        SimpleNamespace(
            Event=ImmediateEvent,
            Thread=FailingThread,
            Lock=threading.Lock,
        ),
    )
    lang = _language()
    lang.done.set()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)

    class Admission:
        def _is_current_locked(self):
            return True

    with pytest.raises(KeyboardInterrupt):
        lang._write_blocking_submission(
            "echo hi", Admission(), stdin, clear_done=True
        )

    assert lang.done.is_set()
    assert stdin.writes == ["echo hi"]


@pytest.mark.parametrize(
    "second_result",
    [False, RuntimeError("activation exploded")],
    ids=["revoked", "error"],
)
def test_blocking_activation_failure_cancels_submission(monkeypatch, second_result):
    """Revocation or an error during activation cancels the accepted blocking write."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")

    class ImmediateEvent(threading.Event):
        def wait(self, timeout=None):
            if timeout is None:
                return True
            return super().wait(timeout)

    class SyncThread:
        def __init__(self, target=None, daemon=None):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(
        subprocess_language,
        "threading",
        SimpleNamespace(
            Event=ImmediateEvent,
            Thread=SyncThread,
            Lock=threading.Lock,
        ),
    )
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)

    class Admission:
        def __init__(self):
            self.calls = 0
            self.discard_checks = 0

        def _is_current_locked(self):
            self.calls += 1
            if self.calls == 1:
                return True
            if isinstance(second_result, BaseException):
                raise second_result
            return second_result

        def run_if_inflight_submission(self, callback):
            self.discard_checks += 1
            return False

    admission = Admission()
    if isinstance(second_result, BaseException):
        with pytest.raises(RuntimeError, match="activation exploded"):
            lang._write_blocking_submission("echo hi", admission, stdin)
    else:
        assert lang._write_blocking_submission("echo hi", admission, stdin) is False

    assert stdin.writes == ["echo hi"]
    assert admission.discard_checks == 1


def test_blocking_cancel_during_hook_prevents_state_commit(monkeypatch):
    """Cancellation observed before state commit rejects the write without bytes."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")
    recorded_events = []

    class RecordingEvent(threading.Event):
        def __init__(self):
            super().__init__()
            recorded_events.append(self)

    monkeypatch.setattr(
        subprocess_language,
        "threading",
        SimpleNamespace(
            Event=RecordingEvent,
            Thread=threading.Thread,
            Lock=threading.Lock,
        ),
    )
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)

    class Admission:
        revoked = False

        def _is_current_locked(self):
            return not self.revoked

        def run_if_inflight_submission(self, callback):
            return False

    admission = Admission()
    hook_steps = []

    def on_started():
        hook_steps.append("started")
        admission.revoked = True
        cancel_event = recorded_events[1]
        assert cancel_event.wait(2)
        hook_steps.append("cancelled")

    assert lang._write_blocking_submission(
        "echo hi",
        admission,
        stdin,
        on_write_started=on_started,
    ) is False
    assert hook_steps == ["started", "cancelled"]
    assert stdin.writes == []
    assert recorded_events[1].is_set()


def test_write_submission_unfinished_writer_guards_lock_wait_and_entry():
    """An unfinished writer fences later submissions while waiting for or holding the lock."""
    lang = _language()
    lang.process = SimpleNamespace(stdin=_Stdin())
    admission = SimpleNamespace(is_current=lambda: True)

    lock = mock.Mock()
    lock.acquire.return_value = False
    lang._stdin_write_lock = lock
    checks = iter([False, True])
    lang._has_unfinished_stdin_writer = lambda *_: next(checks)
    assert lang._write_submission("code", admission) is False
    lock.acquire.assert_called_once_with(timeout=0.05)
    lock.release.assert_not_called()

    lock = mock.Mock()
    lock.acquire.return_value = True
    lang._stdin_write_lock = lock
    checks = iter([False, True])
    lang._has_unfinished_stdin_writer = lambda *_: next(checks)
    assert lang._write_submission("code", admission) is False
    lock.acquire.assert_called_once_with(timeout=0.05)
    lock.release.assert_called_once_with()


def test_legacy_buffered_submission_runs_hooks_and_checks_owner(monkeypatch):
    """Legacy buffered admission checks ownership and rolls back installed hooks on error."""
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    monkeypatch.setattr(
        lang, "_admitted_locked", lambda admission, callback: (None, None)
    )
    started = []
    aborted = []

    assert lang._write_submission(
        "code",
        SimpleNamespace(is_current=lambda: False),
        on_write_started=lambda: started.append(True),
        on_write_aborted=lambda: aborted.append(True),
    ) is False
    assert stdin.writes == []
    assert started == []
    assert aborted == []

    assert lang._write_submission(
        "code",
        SimpleNamespace(is_current=lambda: True),
        on_write_started=lambda: started.append(True),
        on_write_aborted=lambda: aborted.append(True),
    ) is True
    assert stdin.writes == ["code\n"]
    assert stdin.flush_count == 1
    assert started == [True]
    assert aborted == []

    failing_stdin = _Stdin()
    failing_stdin.write = mock.Mock(side_effect=OSError("buffered write failed"))
    lang.process = SimpleNamespace(stdin=failing_stdin)
    failed_started = []
    failed_aborted = []
    with pytest.raises(OSError, match="buffered write failed"):
        lang._write_submission(
            "code",
            SimpleNamespace(is_current=lambda: True),
            on_write_started=lambda: failed_started.append(True),
            on_write_aborted=lambda: failed_aborted.append(True),
        )
    assert failed_started == [True]
    assert failed_aborted == [True]


@pytest.mark.parametrize(
    "outcome",
    [KeyboardInterrupt(), 0],
    ids=["interrupt", "zero-progress"],
)
def test_nonblocking_write_failure_invokes_abort_hook_and_restores_done(
    monkeypatch, outcome
):
    """Nonblocking write interruption or zero progress rolls back the echo hook."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="posix")
    lang = _language()
    lang.done.set()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)

    def write(fd, data):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    proxy.write = write
    started = []
    aborted = []

    class Admission:
        def _is_current_locked(self):
            return True

    expected_error = (
        KeyboardInterrupt if isinstance(outcome, BaseException) else OSError
    )
    with pytest.raises(expected_error):
        lang._write_submission(
            "echo hi",
            Admission(),
            clear_done=True,
            on_write_started=lambda: started.append(True),
            on_write_aborted=lambda: aborted.append(True),
        )

    assert started == [True]
    assert aborted == [True]
    assert lang.done.is_set()


def test_windows_zero_byte_write_aborts_only_installed_filter(monkeypatch):
    """A Windows zero-byte write rolls back the installed filter before retrying."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, proxy = _use_os_proxy(monkeypatch, name="nt")
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    payload = b"code\n"
    outcomes = iter([0, len(payload)])
    started = []
    aborted = []
    waits = []

    def write(fd, data):
        return next(outcomes)

    proxy.write = write
    monkeypatch.setattr(
        lang, "_wait_writable", lambda fd, timeout: waits.append((fd, timeout))
    )

    class Admission:
        def _is_current_locked(self):
            return True

    assert lang._write_submission(
        "code",
        Admission(),
        on_write_started=lambda: started.append(True),
        on_write_aborted=lambda: aborted.append(True),
    ) is True
    assert len(started) == 2
    assert aborted == [True]
    assert waits == [(7, 0.05)]


def test_write_submission_revocation_before_first_write_skips_discard(monkeypatch):
    """Revocation before the first write returns false without discarding the process."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    subprocess_language, _proxy = _use_os_proxy(monkeypatch, name="posix")
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    lang.start_process = mock.Mock()

    class Admission:
        def __init__(self):
            self.checks = 0

        def _is_current_locked(self):
            self.checks += 1
            return self.checks == 1

    admission = Admission()
    assert lang._write_submission("echo hi", admission) is False
    assert admission.checks == 2
    lang.start_process.assert_not_called()
    assert stdin.writes == []


@pytest.mark.parametrize(
    "error",
    [ValueError("bad stream"), RuntimeError("stream failure")],
    ids=["value-error", "runtime-error"],
)
@pytest.mark.parametrize("current", [True, False], ids=["current", "retired"])
def test_stream_reader_exceptions_respect_generation(error, current):
    """Reader exceptions abort only when the reader still owns the process generation."""
    lang = _language()
    lang._process_generation = 3
    generation = 3 if current else 2
    lang._abort_stream = mock.Mock()
    stream = SimpleNamespace(readline=mock.Mock(side_effect=error))

    lang.handle_stream_output(stream, False, generation=generation)

    if current:
        lang._abort_stream.assert_called_once_with(error)
    else:
        lang._abort_stream.assert_not_called()


def test_base_subprocess_language_init_hooks_and_echo_counts():
    """Base defaults and echo-count consumption cover the generic runtime hooks."""
    from collections import deque

    lang = SubprocessLanguage()

    assert lang.start_cmd == []
    assert lang.process is None
    assert lang.verbose is False
    assert lang._stream_error is None
    assert lang.stream_threads == []
    assert lang._process_generation == 0
    assert lang.detect_active_line("x") is None
    assert lang.detect_end_of_execution("x") is None
    assert lang.line_postprocessor("x") == "x"
    assert lang.preprocess_code("x") == "x"
    assert lang.echoed_input_line_count("x") is None

    lang._echoed_input_counts = deque([2, 1])
    lang._echoed_input_lock = threading.RLock()
    assert lang._consume_echoed_input_line() is True
    assert list(lang._echoed_input_counts) == [1, 1]
    assert lang._consume_echoed_input_line() is True
    assert list(lang._echoed_input_counts) == [1]
    assert lang._consume_echoed_input_line() is True
    assert list(lang._echoed_input_counts) == []
    assert lang._consume_echoed_input_line() is False

    lang.process = None
    lang.terminate()


def test_prepare_submission_selects_derived_prepare_code_hook():
    """A prepare_code override wins over the base preprocess_code hook."""
    class PrepareSubclass(SubprocessLanguage):
        def prepare_code(self, code):
            return f"prepared:{code}", 4

    class PreprocessSubclass(SubprocessLanguage):
        def preprocess_code(self, code):
            return f"preprocessed:{code}"

    assert PrepareSubclass()._prepare_submission("x") == ("prepared:x", 4)
    assert PreprocessSubclass()._prepare_submission("x") == (
        "preprocessed:x",
        None,
    )


def test_terminate_defers_stdout_close_while_reader_active():
    """Terminating waits to close stdout until its blocked reader releases it."""
    lang = SubprocessLanguage()
    stream = mock.Mock()
    process = SimpleNamespace(
        terminate=mock.Mock(), stdin=mock.Mock(), stdout=stream
    )
    lang.process = process
    lang._begin_active_output_read(stream)

    lang.terminate()

    stream.close.assert_not_called()
    lang._finish_active_output_read(stream)
    stream.close.assert_called_once_with()


def test_handle_stream_output_closes_stream_deferred_by_terminate():
    """A reader that finishes after terminate releases and closes its stream."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = SubprocessLanguage()
    stream = mock.Mock()
    stream.readline.return_value = ""
    lang._begin_active_output_read(stream)
    lang._close_output_stream_when_reader_idle(stream)
    stream.close.assert_not_called()

    lang.handle_stream_output(stream, False, generation=0)

    stream.close.assert_called_once_with()
    assert lang._active_output_reader_streams == []
    assert lang._deferred_output_stream_closes == []


def test_start_process_terminates_existing_process_before_spawning(monkeypatch):
    """Replacing a running process calls terminate on the previous child first."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = SubprocessLanguage()
    lang.start_cmd = ["fake"]
    old_process = SimpleNamespace(
        terminate=mock.Mock(),
        stdin=mock.Mock(),
        stdout=mock.Mock(),
    )
    new_process = SimpleNamespace(
        terminate=mock.Mock(),
        stdin=mock.Mock(),
        stdout=mock.Mock(),
        stderr=mock.Mock(),
    )

    class FakeThread:
        def __init__(self, **kwargs):
            self.started = False

        def start(self):
            self.started = True

    monkeypatch.setattr(
        subprocess_language,
        "subprocess",
        SimpleNamespace(Popen=mock.Mock(return_value=new_process), PIPE=None),
    )
    monkeypatch.setattr(
        subprocess_language, "threading", SimpleNamespace(Thread=FakeThread)
    )
    lang.process = old_process

    lang.start_process()

    old_process.terminate.assert_called_once_with()
    old_process.stdin.close.assert_called_once_with()
    old_process.stdout.close.assert_called_once_with()
    assert lang.process is new_process
    assert len(lang.stream_threads) == 2
    assert all(thread.started for thread in lang.stream_threads)


def test_blocking_activation_failure_ignores_cleanup_failure(monkeypatch):
    """A cleanup failure during activation rollback is swallowed before re-raising."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="nt")
    monkeypatch.delattr(proxy, "set_blocking")

    class ImmediateEvent(threading.Event):
        def wait(self, timeout=None):
            if timeout is None:
                return True
            return super().wait(timeout)

    class SyncThread:
        def __init__(self, target=None, daemon=None):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(
        subprocess_language,
        "threading",
        SimpleNamespace(
            Event=ImmediateEvent,
            Thread=SyncThread,
            Lock=threading.Lock,
        ),
    )
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)

    class Admission:
        def __init__(self):
            self.checks = 0

        def _is_current_locked(self):
            self.checks += 1
            if self.checks == 1:
                return True
            raise RuntimeError("activation failed")

        def run_if_inflight_submission(self, callback):
            raise RuntimeError("cleanup discard failed")

    with pytest.raises(RuntimeError, match="activation failed"):
        lang._write_blocking_submission("echo hi", Admission(), stdin)

    assert stdin.writes == ["echo hi"]


def test_stream_processed_code_yields_after_successful_admitted_write(monkeypatch):
    """A successful admitted write breaks into the output stream without an error."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, proxy = _use_os_proxy(monkeypatch, name="posix")
    lang = _language()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    writes = []

    def write_and_finish(fd, data):
        writes.append((fd, data))
        lang.output_queue.put(
            {"type": "console", "format": "output", "content": "accepted"}
        )
        lang.done.set()
        return len(data)

    proxy.write = write_and_finish

    class Admission:
        def _is_current_locked(self):
            return True

    stream = lang._stream_processed_code("echo hi", Admission())
    assert next(stream) == {
        "type": "console",
        "format": "output",
        "content": "accepted",
    }
    stream.close()
    assert writes == [(7, b"echo hi\n")]


def test_stream_processed_code_drains_output_arriving_after_done(monkeypatch):
    """The post-done drain loop yields output that arrives during the final wait."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    stdin = _Stdin()
    stdin.write = lambda data: lang.done.set()
    lang.process = SimpleNamespace(stdin=stdin)
    monkeypatch.setattr(subprocess_language.time, "sleep", lambda _seconds: None)

    class LateDrainQueue:
        def __init__(self):
            self.empty_calls = 0

        def empty(self):
            self.empty_calls += 1
            return self.empty_calls != 2

        def put(self, item):
            pass

        def get(self, timeout=None):
            if timeout is not None:
                raise queue.Empty
            return {
                "type": "console",
                "format": "output",
                "content": "late output",
            }

    lang.output_queue = LateDrainQueue()
    stream = lang._stream_processed_code("echo hi", None)
    assert next(stream) == {
        "type": "console",
        "format": "output",
        "content": "late output",
    }
    stream.close()


def test_stream_processed_code_reports_process_exit_and_live_reader(monkeypatch):
    """A process that exits before the marker reports missing output and clears itself."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.name = "bash"
    stdin = _Stdin()
    stdin.close = mock.Mock()
    process = SimpleNamespace(
        stdin=stdin,
        stdout=mock.Mock(),
        terminate=mock.Mock(),
        poll=mock.Mock(return_value=1),
    )
    lang.process = process
    lang.output_queue = queue.Queue()
    reader = SimpleNamespace(
        join=mock.Mock(),
        is_alive=mock.Mock(return_value=True),
    )
    lang.stream_threads = [reader]
    monkeypatch.setattr(subprocess_language.time, "sleep", lambda _seconds: None)

    chunks = list(lang._stream_processed_code("echo hi", None))

    process.terminate.assert_called_once_with()
    reader.join.assert_called_once_with(timeout=5)
    assert lang.process is None
    contents = [chunk.get("content", "") for chunk in chunks]
    assert any("output reader was still running" in text for text in contents)
    assert any("exited with code 1" in text for text in contents)


def test_poll_process_handles_missing_and_live_handle():
    """Process polling treats a cleared handle as unresolved and returns real exit codes."""
    lang = _language()
    lang.process = None
    assert lang._poll_process() is None

    lang.process = SimpleNamespace(poll=mock.Mock(return_value=3))
    assert lang._poll_process() == 3


def test_handle_stream_output_processes_all_normal_chunk_variants(capsys):
    """Normal reader output handles discard, active, end, interrupt, and plain lines."""
    lang = _language()
    lang.verbose = True
    lang.line_postprocessor = lambda line: None if "DROP" in line else line

    def detect_active(line):
        if "BADLINE" in line:
            raise ValueError("bad active")
        if "ACTIVE" in line or "active_line" in line:
            return 7
        return None

    lang.detect_active_line = detect_active
    lang.detect_end_of_execution = lambda line: (
        "END" in line or "end_of_execution" in line
    )
    lines = [
        "DROP\n",
        "BADLINE\n",
        "ACTIVE extra\n",
        "##active_line7##",
        "END extra\n",
        "##end_of_execution##",
        "KeyboardInterrupt\n",
        "plain\n",
        "",
    ]
    stream = SimpleNamespace(
        readline=mock.Mock(side_effect=lines)
    )

    lang.handle_stream_output(stream, True, generation=None)

    queued = []
    while not lang.output_queue.empty():
        queued.append(lang.output_queue.get())
    assert lang.done.is_set()
    assert any(
        item.get("format") == "active_line" and item.get("content") == 7
        for item in queued
    )
    contents = [str(item.get("content")) for item in queued]
    assert any("ACTIVE extra" in content for content in contents)
    assert any("END extra" in content for content in contents)
    assert "KeyboardInterrupt" in contents
    assert "plain\n" in contents
    assert "bad active" not in "".join(contents)
    assert "Received output line" in capsys.readouterr().out


def test_handle_stream_output_empty_stream_exits_without_output():
    """An immediate EOF ends the reader without queueing or raising."""
    lang = _language()
    lang.done.clear()
    lang.line_postprocessor = lambda line: line
    lang.detect_active_line = lambda line: None
    lang.detect_end_of_execution = lambda line: False
    stream = SimpleNamespace(readline=mock.Mock(return_value=""))

    lang.handle_stream_output(stream, False, generation=None)

    assert lang.output_queue.empty()
    assert not lang.done.is_set()


def test_handle_stream_output_closed_file_error_is_ignored_verbosely(capsys):
    """A closed-file ValueError is treated as normal shutdown, not a reader failure."""
    lang = _language()
    lang.verbose = True
    stream = SimpleNamespace(
        readline=mock.Mock(side_effect=ValueError("operation on closed file"))
    )

    lang.handle_stream_output(stream, False, generation=None)

    assert lang.output_queue.empty()
    assert "Stream closed while reading." in capsys.readouterr().out

    quiet = _language()
    quiet.verbose = False
    quiet_stream = SimpleNamespace(
        readline=mock.Mock(side_effect=ValueError("operation on closed file"))
    )
    quiet.handle_stream_output(quiet_stream, False, generation=None)
    assert quiet.output_queue.empty()
    assert getattr(quiet, "_stream_error", None) is None
    assert capsys.readouterr().out == ""


def test_abort_stream_reports_error_terminates_process_and_clears_handle():
    """Reader failure reports diagnostics, terminates a process, and clears the handle."""
    lang = _language()
    error = RuntimeError("reader exploded")
    process = SimpleNamespace(terminate=mock.Mock(side_effect=OSError("too late")))
    lang.process = process
    lang.done.clear()

    lang._abort_stream(error)

    assert lang._stream_error is error
    assert lang.process is None
    assert lang.done.is_set()
    chunk = lang.output_queue.get_nowait()
    assert "output stream stopped unexpectedly" in chunk["content"]
    assert "reader exploded" in chunk["content"]
    process.terminate.assert_called_once_with()

    lang._abort_stream(ValueError("second failure"))
    assert lang._stream_error.args == ("second failure",)


def test_handle_stream_output_quiet_plain_line(capsys):
    """Non-verbose reader processing queues plain output without diagnostic prints."""
    lang = _language()
    lang.verbose = False
    lang.line_postprocessor = lambda line: line
    lang.detect_active_line = lambda line: None
    lang.detect_end_of_execution = lambda line: False
    stream = SimpleNamespace(
        readline=mock.Mock(side_effect=["hello\n", ""])
    )

    lang.handle_stream_output(stream, False, generation=None)

    assert lang.output_queue.get_nowait() == {
        "type": "console",
        "format": "output",
        "content": "hello\n",
    }
    assert capsys.readouterr().out == ""


def test_stream_processed_code_polls_live_process_then_exits(monkeypatch):
    """A live poll retries the loop, then a later exit reports and clears the process."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    lang = _language()
    lang.name = "bash"
    stdin = _Stdin()
    stdin.close = mock.Mock()
    process = SimpleNamespace(
        stdin=stdin,
        stdout=mock.Mock(),
        terminate=mock.Mock(),
        poll=mock.Mock(side_effect=[None, 1]),
    )
    lang.process = process
    lang.stream_threads = []
    lang.output_queue = queue.Queue()
    monkeypatch.setattr(subprocess_language.time, "sleep", lambda _seconds: None)

    chunks = list(lang._stream_processed_code("echo hi", None))

    assert process.poll.call_count == 2
    assert process.terminate.call_count == 1
    assert lang.process is None
    assert any("exited with code 1" in chunk.get("content", "") for chunk in chunks)


def test_stream_processed_code_exit_drains_remaining_output_and_skips_warnings(monkeypatch):
    """An exited process drains queued output and suppresses warnings once done is set."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    class ExitQueue:
        def __init__(self, lang):
            self.lang = lang
            self.empty_calls = 0
            self.item = {
                "type": "console",
                "format": "output",
                "content": "late process output",
            }

        def empty(self):
            self.empty_calls += 1
            if self.empty_calls == 1:
                return True
            if self.empty_calls == 2:
                return False
            return True

        def put(self, item):
            pass

        def get(self, timeout=None):
            if timeout is not None:
                raise queue.Empty
            return self.item

    lang = _language()
    lang.name = "bash"
    stdin = _Stdin()
    stdin.close = mock.Mock()
    process = SimpleNamespace(
        stdin=stdin,
        stdout=mock.Mock(),
        terminate=mock.Mock(),
        poll=mock.Mock(return_value=1),
    )
    lang.process = process
    lang.output_queue = ExitQueue(lang)

    class DoneSetOnJoin:
        def join(self, timeout=None):
            lang.done.set()

        def is_alive(self):
            return False

    lang.stream_threads = [DoneSetOnJoin()]
    monkeypatch.setattr(subprocess_language.time, "sleep", lambda _seconds: None)

    chunks = list(lang._stream_processed_code("echo hi", None))

    assert chunks == [
        {
            "type": "console",
            "format": "output",
            "content": "late process output",
        }
    ]
    process.terminate.assert_called_once_with()
    assert lang.process is None


@pytest.mark.parametrize(
    "queued_before_interrupt",
    [True, False],
    ids=["queued", "before-queue"],
)
def test_echo_filter_installation_interrupt_rolls_back_only_queued_record(
    monkeypatch, queued_before_interrupt
):
    """An interrupted echo-filter install removes its own record, not a predecessor's."""
    from interpreter.core.computer.terminal.languages import subprocess_language

    _module, _proxy = _use_os_proxy(monkeypatch, name="posix")
    lang = _language()
    lang.done.set()
    stdin = _Stdin()
    lang.process = SimpleNamespace(stdin=stdin)
    lang._queue_echoed_input_lines(2)
    branch = {"token": None, "aborted": []}

    def install():
        token = object()
        branch["token"] = token
        if queued_before_interrupt:
            lang._queue_echoed_input_lines(3, token=token)
        raise KeyboardInterrupt

    def abort():
        branch["aborted"].append(
            lang._remove_echoed_input_record(branch["token"])
        )

    class Admission:
        def _is_current_locked(self):
            return True

    with pytest.raises(KeyboardInterrupt):
        lang._write_submission(
            "echo hi",
            Admission(),
            clear_done=True,
            on_write_started=install,
            on_write_aborted=abort,
        )

    assert branch["aborted"] == [queued_before_interrupt]
    assert list(lang._echoed_input_counts) == [2]
    assert lang.done.is_set()
    assert stdin.writes == []


def test_inflight_cancel_stops_process_when_successor_owns_language():
    """A cancelled writer stops a detached predecessor when restart is refused."""
    lang = _language()
    lang.process = SimpleNamespace(terminate=mock.Mock(), wait=mock.Mock())

    class DetachedAdmission:
        def run_if_inflight_submission(self, callback):
            return False

    assert (
        lang._discard_partially_written_submission(
            DetachedAdmission(), in_flight=True
        )
        is False
    )
    lang.process.terminate.assert_called_once_with()
    lang.process.wait.assert_called_once_with(timeout=1)


def test_deferred_stream_closes_swallow_close_errors_and_accept_none():
    """Idle lifecycle helpers tolerate missing streams and failing deferred close."""
    from interpreter.core.computer.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )

    lang = SubprocessLanguage()

    class FailingStream:
        def close(self):
            raise RuntimeError("already closed")

    stdin = FailingStream()
    token = lang._begin_active_stdin_write(stdin)
    lang._close_stdin_when_writer_idle(stdin)
    lang._finish_active_stdin_write(stdin, token)

    stream = FailingStream()
    lang._begin_active_output_read(stream)
    lang._close_output_stream_when_reader_idle(stream)
    lang._finish_active_output_read(stream)

    closed = []
    idle = SimpleNamespace(close=lambda: closed.append(True))
    lang._close_stdin_when_writer_idle(idle)
    assert closed == [True]

    lang._close_stdin_when_writer_idle(None)
    lang._begin_active_output_read(None)
    lang._finish_active_output_read(None)
    lang._close_output_stream_when_reader_idle(None)
    assert lang._remove_echoed_input_record(None) is False
