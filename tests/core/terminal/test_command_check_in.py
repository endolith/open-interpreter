"""Tests for model-owned long-running command check-ins (#401)."""

import os
import shlex
import threading
import time
from types import SimpleNamespace

import psutil
import pytest

from interpreter.core.terminal.languages.bash import Bash
from interpreter.core.terminal.languages.resolve_bash import resolve_bash_executable
from interpreter.core.terminal.terminal import Terminal
from interpreter.core.utils import check_in


def _interpreter():
    return SimpleNamespace(
        messages=[{"role": "user", "type": "message", "content": "run it"}],
        llm=SimpleNamespace(model="local/test", sanitize_secrets="auto"),
        toolbox=SimpleNamespace(
            import_toolbox_api=False,
            _has_imported_toolbox_api=False,
            import_skills=False,
            _has_imported_skills=False,
            verbose=False,
        ),
    )


@pytest.fixture
def fast_check_in(monkeypatch):
    """Lower clamping so tests can exercise real intervals in a fraction of a second."""
    monkeypatch.setattr(check_in, "MIN_CHECK_IN_INTERVAL", 0.05)


@pytest.fixture
def live_bash():
    """Skip live-Bash tests when no Bash executable is available."""
    try:
        resolve_bash_executable()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"Bash executable unavailable: {exc}")


def test_normalize_check_in_interval_defaults_disables_and_clamps():
    """Missing/invalid means the 120s default; non-positive disables; extremes clamp."""
    assert check_in.normalize_check_in_interval(None) == 120.0
    assert check_in.normalize_check_in_interval("not-a-number") == 120.0
    assert check_in.normalize_check_in_interval(0) == 0.0
    assert check_in.normalize_check_in_interval(-10) == 0.0
    assert check_in.normalize_check_in_interval("60") == 60.0
    assert check_in.normalize_check_in_interval(1) == check_in.MIN_CHECK_IN_INTERVAL
    assert check_in.normalize_check_in_interval(10**9) == check_in.MAX_CHECK_IN_INTERVAL
    assert check_in.normalize_check_in_interval(10**400) == 120.0


def test_normalize_check_in_override_ignores_non_positive_and_clamps():
    """Finite overrides clamp; non-positive values disable future check-ins."""
    assert check_in.normalize_check_in_override(None) is None
    assert check_in.normalize_check_in_override(True) is None
    assert check_in.normalize_check_in_override("bad") is None
    assert check_in.normalize_check_in_override(0) == 0.0
    assert check_in.normalize_check_in_override(-5) == 0.0
    assert check_in.normalize_check_in_override(1) == check_in.MIN_CHECK_IN_INTERVAL
    assert check_in.normalize_check_in_override(10**9) == check_in.MAX_CHECK_IN_INTERVAL
    assert check_in.normalize_check_in_override(10**400) is None


def test_parse_check_in_response_tags_json_and_malformed_fallback():
    """Tagged wait/kill/interval parse; malformed or unknown input is a safe wait."""
    assert check_in.parse_check_in_response(
        "<check_in><decision>wait</decision><interval>300</interval></check_in>"
    ) == ("wait", 300.0)
    assert check_in.parse_check_in_response("<decision>KILL</decision>") == (
        "kill",
        None,
    )
    assert check_in.parse_check_in_response('{"decision": "wait", "interval": 45}') == (
        "wait",
        45,
    )
    assert check_in.parse_check_in_response("I think it is stuck") == ("wait", None)
    assert check_in.parse_check_in_response("") == ("wait", None)
    assert check_in.parse_check_in_response(
        "prose <decision>kill</decision> more prose"
    ) == ("wait", None)
    assert check_in.parse_check_in_response(
        "<check_in><decision>kill</decision> trailing</check_in>"
    ) == ("wait", None)


def test_terminal_passes_interval_attribute_to_language(fast_check_in):
    """Terminal.run sets check_in_interval on the live language instance."""
    seen = {}

    class FakeLanguage:
        name = "fake"

        def __init__(self):
            pass

        def run(self, code):
            seen["interval"] = self.check_in_interval
            yield {"type": "console", "format": "output", "content": "ok"}

    terminal = Terminal(_interpreter())
    terminal.languages = [FakeLanguage]
    output = terminal.run("fake", "ping", stream=False, check_in_interval=17)

    assert seen["interval"] == 17
    assert output == [{"type": "console", "format": "output", "content": "ok"}]


def test_terminal_run_without_interval_disables_check_ins():
    """Direct Terminal.run callers must opt in explicitly; omission disables check-ins."""
    seen = {}

    class FakeLanguage:
        name = "fake"

        def __init__(self):
            pass

        def run(self, code):
            seen["interval"] = self.check_in_interval
            yield {"type": "console", "format": "output", "content": "ok"}

    terminal = Terminal(_interpreter())
    terminal.languages = [FakeLanguage]
    terminal.run("fake", "ping", stream=False)

    assert seen["interval"] == 0


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_check_in_waits_and_appends_bounded_log(
    fast_check_in, monkeypatch, live_bash
):
    """A wait decision is non-destructive, yields a live chunk, and logs in the result."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>wait</decision><interval>0.2</interval></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15

    try:
        chunks = list(language.run("echo START; sleep 0.5; echo DONE"))
    finally:
        language.terminate()

    assert any(c.get("format") == "check_in" for c in chunks)
    assert any(isinstance(c.get("content"), str) and "DONE" in c.get("content") for c in chunks)
    assert any(isinstance(c.get("content"), str) and "[Check-ins]" in c.get("content") for c in chunks)


def _pid_running(pid):
    """Whether pid exists and is not merely a zombie (reaped or not)."""
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_check_in_kill_terminates_command_and_starts_fresh_session(
    fast_check_in, monkeypatch, tmp_path, live_bash
):
    """A kill decision terminates the shell and its recorded descendant."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15
    pid_file = tmp_path / "descendant.pid"
    command = (
        "echo START; sleep 30 & echo $! > "
        + shlex.quote(str(pid_file))
        + "; wait; echo NEVER"
    )

    descendant_pid = None
    try:
        started = time.monotonic()
        chunks = list(language.run(command))
        elapsed = time.monotonic() - started
        assert elapsed < 5
        assert pid_file.exists()
        descendant_pid = int(pid_file.read_text().strip())
        assert not any(isinstance(c.get("content"), str) and "NEVER" in c.get("content") for c in chunks)
        assert any(
            isinstance(c.get("content"), str) and "Command killed by the model check-in" in c.get("content")
            for c in chunks
        )
        assert any(
            isinstance(c.get("content"), str) and "The next command starts a fresh bash session" in c.get("content")
            for c in chunks
        )
        deadline = time.monotonic() + 2
        while _pid_running(descendant_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_running(descendant_pid), "descendant survived the kill"

        next_chunks = list(language.run("echo AGAIN"))
    finally:
        if descendant_pid is not None:
            try:
                if _pid_running(descendant_pid):
                    psutil.Process(descendant_pid).kill()
            except Exception:
                pass
        language.terminate()

    assert any(isinstance(c.get("content"), str) and "AGAIN" in c.get("content") for c in next_chunks)


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_check_in_side_channel_failure_defaults_to_wait(
    fast_check_in, monkeypatch, live_bash
):
    """A side-channel exception logs the failure and never kills the command."""

    def boom(interpreter, messages):
        raise RuntimeError("provider down")

    monkeypatch.setattr(check_in, "complete_side_channel", boom)
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15

    try:
        chunks = list(language.run("echo START; sleep 0.4; echo DONE"))
    finally:
        language.terminate()

    assert any(isinstance(c.get("content"), str) and "DONE" in c.get("content") for c in chunks)
    assert any(
        isinstance(c.get("content"), str) and "check-in failed (RuntimeError); waiting" in c.get("content")
        for c in chunks
    )
    assert any(
        isinstance(c.get("content"), str) and "failed (RuntimeError), waited" in c.get("content") for c in chunks
    )
    assert not any(
        isinstance(c.get("content"), str) and "Command killed by the model check-in" in c.get("content") for c in chunks
    )


def test_format_check_in_log_keeps_only_bounded_tail():
    """The permanent log omits earlier entries when more than the cap occurred."""
    entries = [f"- at {i}s: wait" for i in range(25)]
    text = check_in.format_check_in_log(entries[-check_in.MAX_CHECK_IN_LOG_ENTRIES :], 25)
    assert "5 earlier check-in(s) omitted" in text
    assert "- at 24s: wait" in text
    assert "- at 0s: wait" not in text


def test_zero_interval_reports_check_ins_disabled():
    """A zero wait interval disables future check-ins instead of promising 0s."""
    values = dict(
        elapsed=10,
        silent=5,
        new_output_chars=0,
        metrics={},
        decision="wait",
    )
    status = check_in.format_check_in_status(**values, next_interval=0)
    entry = check_in.format_check_in_log_entry(**values, next_interval=0)
    assert "further check-ins disabled" in status
    assert "next in 0s" not in status
    assert "further check-ins disabled" in entry
    assert "next 0s" not in entry

    status = check_in.format_check_in_status(**values, next_interval=7)
    entry = check_in.format_check_in_log_entry(**values, next_interval=7)
    assert "next in 7s" in status
    assert "next 7s" in entry


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_stop_leaves_an_idle_persistent_session_alive(
    fast_check_in, live_bash
):
    """Terminal.stop/cancel must not kill an idle shell or lose its state."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0

    try:
        list(language.run("STATE_VALUE=preserved"))
        language.stop()
        chunks = list(language.run("echo $STATE_VALUE"))
    finally:
        language.terminate()

    assert any(
        isinstance(c.get("content"), str) and "preserved" in c.get("content")
        for c in chunks
    )


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_excludes_user_recipient_output_and_history(
    fast_check_in, monkeypatch, live_bash
):
    """Recipient-addressed text must not leave the interpreter via check-in."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.2</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    secret = "user-only-secret"
    escaped = "".join(f"\\x{ord(ch):02x}" for ch in secret)
    command = (
        "printf '@@@RECIPIENT:user@@@CONTENT:'; "
        f"printf '{escaped}'; "
        "printf '@@@END\\n'; sleep 0.35; echo visible"
    )
    interpreter = _interpreter()
    interpreter.messages.append(
        {
            "role": "assistant",
            "type": "message",
            "recipient": "user",
            "content": "history-user-only-secret",
        }
    )
    language = Bash()
    language.interpreter = interpreter
    language.check_in_interval = 0.15

    try:
        list(language.run(command))
    finally:
        language.terminate()

    assert captured
    serialized = repr(captured)
    assert secret not in serialized
    assert "history-user-only-secret" not in serialized
    assert "visible" in serialized


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_redacts_queued_output_before_tail_bound(
    fast_check_in, monkeypatch, live_bash
):
    """A long assignment is classified before the queued-output tail drops its prefix."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.2</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    interpreter = _interpreter()
    interpreter.llm.model = "openai/gpt-4o"
    command = "printf 'API_KEY='; printf 'x%.0s' {1..5000}; echo; sleep 1.5"
    language = Bash()
    language.interpreter = interpreter
    language.check_in_interval = 0.15
    try:
        list(language.run(command))
    finally:
        language.terminate()

    assert captured
    serialized = repr(captured)
    assert "x" * 100 not in serialized
    assert "API_KEY=[REDACTED]" in serialized


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_redacts_split_pending_output_before_tail_bound(
    fast_check_in, monkeypatch, live_bash
):
    """A value split across writes is redacted as one completed line."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.2</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    interpreter = _interpreter()
    interpreter.llm.model = "openai/gpt-4o"
    command = (
        "printf 'API_KEY='; printf 'x%.0s' {1..3000}; sleep 0.25; "
        "printf 'y%.0s' {1..3000}; printf '\\n'; sleep 0.5"
    )
    language = Bash()
    language.interpreter = interpreter
    language.check_in_interval = 0.15
    try:
        list(language.run(command))
    finally:
        language.terminate()

    assert captured
    serialized = repr(captured)
    assert "x" * 100 not in serialized
    assert "y" * 100 not in serialized
    assert "API_KEY=[REDACTED]" in serialized


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_redacts_each_pending_stream_before_joining(
    fast_check_in, monkeypatch, live_bash
):
    """A partial stdout line must not hide a completed stderr assignment from redaction."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.2</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    interpreter = _interpreter()
    interpreter.llm.model = "openai/gpt-4o"
    language = Bash()
    language.interpreter = interpreter
    language.check_in_interval = 0.15
    command = (
        "printf 'progress: '; "
        "printf 'APP_CLIENT_ID=example-' >&2; "
        "printf 'private-client\\n' >&2; "
        "sleep 0.6"
    )
    try:
        list(language.run(command))
    finally:
        language.terminate()

    assert captured
    serialized = repr(captured)
    assert "example-private-client" not in serialized
    assert "APP_CLIENT_ID=[REDACTED]" in serialized


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_redacts_repeated_secret_after_tail_trim(
    fast_check_in, monkeypatch, live_bash
):
    """A secret detected on one line stays masked in later lines after that line is trimmed."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.2</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    interpreter = _interpreter()
    interpreter.llm.model = "openai/gpt-4o"
    command = (
        "printf 'APP_CLIENT_'; printf 'ID=example-'; printf 'private-client\n'; "
        "printf 'x%.0s' {1..4500}; printf '\n'; "
        "printf 'progress example-'; printf 'private-client\n'; "
        "sleep 0.5"
    )
    language = Bash()
    language.interpreter = interpreter
    language.check_in_interval = 0.15
    try:
        list(language.run(command))
    finally:
        language.terminate()

    assert captured
    serialized = repr(captured)
    assert "example-private-client" not in serialized
    assert "progress [REDACTED]" in serialized


def test_check_in_redaction_failure_fails_closed(monkeypatch):
    """A required sanitizer failure produces a wait error, never raw context."""
    def broken_redaction(interpreter, text):
        raise RuntimeError("sanitizer unavailable")

    monkeypatch.setattr(check_in, "_redact_for_interpreter", broken_redaction)
    result = check_in.request_check_in(
        _interpreter(),
        command="echo secret",
        language="bash",
        output_since_last="secret output",
        output_truncated=False,
        elapsed=10,
        silent=5,
        metrics={},
        check_number=1,
    )
    assert result["decision"] == "wait"
    assert result["error"] == "RuntimeError"


def test_terminal_stale_stream_cleanup_does_not_stop_or_clear_replacement():
    """Draining or closing old streams must leave the replacement run tracked."""
    class FakeLanguage:
        name = "fake"

        def __init__(self):
            self.stop_calls = 0

        def run(self, code):
            yield {"type": "console", "format": "output", "content": f"start {code}"}
            yield {"type": "console", "format": "output", "content": f"done {code}"}

        def stop(self):
            self.stop_calls += 1

    terminal = Terminal(_interpreter())
    language = FakeLanguage()
    terminal._active_languages["fake"] = language

    old_gen = terminal._streaming_run("fake", "old")
    next(old_gen)
    new_gen = terminal._streaming_run("fake", "new")
    next(new_gen)

    # Draining the stale stream must not clear ownership of the new run.
    list(old_gen)
    assert language in terminal._active_executions.values()
    assert language.stop_calls == 0
    terminal.stop()
    assert language.stop_calls == 1

    # Closing a stale suspended stream must not call stop at all.
    old_close = terminal._streaming_run("fake", "old2")
    next(old_close)
    new_close = terminal._streaming_run("fake", "new2")
    next(new_close)
    old_close.close()
    assert language in terminal._active_executions.values()
    assert language.stop_calls == 1
    new_close.close()


def test_terminal_stop_only_targets_active_execution():
    """Terminal.stop does not visit and stop unrelated idle language adapters."""
    stopped = []

    class FakeLanguage:
        name = "fake"

        def stop(self):
            stopped.append(self.name)

    terminal = Terminal(_interpreter())
    first = FakeLanguage()
    second = FakeLanguage()
    second.name = "other"
    terminal._active_languages = {"fake": first, "other": second}
    terminal._active_executions = {object(): first}
    terminal.stop()
    assert stopped == ["fake"]


def test_terminal_stop_interrupts_older_stream_after_other_language_finishes():
    """A still-running language remains stoppable after another language finishes."""
    class FakeLanguage:
        def __init__(self, name):
            self.name = name
            self.stop_calls = 0

        def run(self, code):
            yield {"type": "console", "format": "output", "content": f"start {code}"}

        def stop(self):
            self.stop_calls += 1

    terminal = Terminal(_interpreter())
    python = FakeLanguage("python")
    bash = FakeLanguage("bash")
    terminal._active_languages = {"python": python, "bash": bash}

    old_python = terminal._streaming_run("python", "hang")
    next(old_python)
    other = terminal._streaming_run("bash", "quick")
    list(other)

    assert python.stop_calls == 0
    assert bash.stop_calls == 0
    terminal.stop()
    assert python.stop_calls == 1
    old_python.close()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_kill_refused_when_earlier_background_job_would_lose_pipes(
    fast_check_in, monkeypatch, tmp_path, live_bash
):
    """A kill that would close preserved jobs' output pipes is refused."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    pid_file = tmp_path / "background.pid"
    wrote_file = tmp_path / "background.wrote"
    background_pid = None
    try:
        language.check_in_interval = 0
        command = (
            f"(sleep 0.4; echo alive > {shlex.quote(str(wrote_file))}; "
            f"exec sleep 30) & echo $! > {shlex.quote(str(pid_file))}"
        )
        list(language.run(command))
        background_pid = int(pid_file.read_text().strip())
        assert _pid_running(background_pid)

        language.check_in_interval = 0.15
        chunks = list(language.run("echo START; sleep 1.0; echo DONE"))

        assert any(
            isinstance(c.get("content"), str)
            and "kill skipped: preserving earlier background jobs would close "
            "their output pipes" in c.get("content")
            for c in chunks
        )
        assert not any(
            isinstance(c.get("content"), str)
            and "Command killed by the model check-in" in c.get("content")
            for c in chunks
        )
        assert _pid_running(background_pid), "earlier background job was killed"
        assert wrote_file.read_text().strip() == "alive"
    finally:
        if background_pid is not None:
            try:
                if _pid_running(background_pid):
                    psutil.Process(background_pid).kill()
            except Exception:
                pass
        language.terminate()


@pytest.mark.skipif(
    not os.path.isdir("/proc"),
    reason="identifying redirected background pipes requires /proc descriptor inspection",
)
def test_bash_kill_allowed_when_preserved_background_job_has_independent_output(
    fast_check_in, monkeypatch, tmp_path, live_bash
):
    """A redirected background job does not block stopping the current block."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    pid_file = tmp_path / "background.pid"
    wrote_file = tmp_path / "background.wrote"
    background_pid = None
    try:
        language.check_in_interval = 0
        command = (
            f"((sleep 0.4; echo alive > {shlex.quote(str(wrote_file))}); "
            f"exec sleep 30) >/dev/null 2>&1 & echo $! > {shlex.quote(str(pid_file))}"
        )
        list(language.run(command))
        background_pid = int(pid_file.read_text().strip())
        assert _pid_running(background_pid)

        language.check_in_interval = 0.15
        chunks = list(language.run("echo START; sleep 1.0; echo DONE"))

        assert any(
            isinstance(c.get("content"), str)
            and "Command killed by the model check-in" in c.get("content")
            for c in chunks
        )
        assert not any(
            isinstance(c.get("content"), str) and "kill skipped" in c.get("content")
            for c in chunks
        )
        assert _pid_running(background_pid), "redirected background job was killed"
        deadline = time.monotonic() + 2
        while not wrote_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert wrote_file.read_text().strip() == "alive"
    finally:
        if background_pid is not None:
            try:
                if _pid_running(background_pid):
                    psutil.Process(background_pid).kill()
            except Exception:
                pass
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_stop_preserves_earlier_background_job_and_shell_state(
    tmp_path, live_bash
):
    """Stopping the active block must not kill earlier jobs or terminate state."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    pid_file = tmp_path / "background.pid"
    background_pid = None
    try:
        command = (
            f"(sleep 30) >/dev/null 2>&1 & echo $! > {shlex.quote(str(pid_file))}"
        )
        list(language.run(command))
        background_pid = int(pid_file.read_text().strip())
        assert _pid_running(background_pid)

        generator = language.run("STATE_KEEP=kept; echo START; sleep 30")
        deadline = time.monotonic() + 5
        while True:
            chunk = next(generator)
            if isinstance(chunk.get("content"), str) and "START" in chunk["content"]:
                break
            assert time.monotonic() < deadline, "block did not start"
        old_process = language.process
        generator.close()

        assert old_process.poll() is None, "stop terminated the persistent shell"
        assert _pid_running(background_pid), "stop killed an earlier background job"
        chunks = list(language.run("echo $STATE_KEEP"))
        assert any(
            isinstance(c.get("content"), str) and "kept" in c.get("content")
            for c in chunks
        )
    finally:
        if background_pid is not None:
            try:
                if _pid_running(background_pid):
                    psutil.Process(background_pid).kill()
            except Exception:
                pass
        language.terminate()


def test_stale_stop_does_not_touch_a_successor_session():
    """A stop captured for an old run must recheck ownership before signaling."""
    from interpreter.core.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )

    language = SubprocessLanguage()
    old_process = SimpleNamespace(pid=1001, poll=lambda: None)
    new_process = SimpleNamespace(pid=1002, poll=lambda: None)
    language.process = old_process
    language._active_run = True
    old_token = object()
    successor_token = object()
    language._active_run_token = old_token
    language._active_block_baseline = {}
    original_interrupt = language._interrupt_block

    def start_successor(proc, run_token, preserve_pids, done):
        language.process = new_process
        language._active_run_token = successor_token
        return original_interrupt(proc, run_token, preserve_pids, done)

    language._interrupt_block = start_successor

    assert language.stop() is False
    assert language.process is new_process
    assert language._active_run_token is successor_token
    assert language._stop_failed is False


def test_failed_stop_reserves_the_session_until_the_block_completes():
    """An unsuccessful cancellation must not let the next run reuse the shell."""
    from interpreter.core.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )

    language = SubprocessLanguage()
    language.process = SimpleNamespace(pid=1001, poll=lambda: None)
    language._active_run = True
    old_token = object()
    language._active_run_token = old_token
    language._active_block_baseline = {}
    language._interrupt_block = lambda *args: False

    assert language.stop() is False

    generator = language.run("echo replacement")
    try:
        chunk = next(generator)
    finally:
        generator.close()
    assert "could not be stopped" in chunk["content"].lower()
    assert language._active_run_token is old_token
    assert language._active_run is True


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_stop_interrupts_a_builtin_loop_inside_the_shell(live_bash):
    """Stopping a shell-owned loop must return ownership and keep shell state."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        generator = language.run("STATE_KEEP=kept; echo START; while :; do :; done")
        deadline = time.monotonic() + 5
        while True:
            chunk = next(generator)
            assert time.monotonic() < deadline, "loop block did not start"
            if isinstance(chunk.get("content"), str) and "START" in chunk["content"]:
                break
        old_process = language.process
        generator.close()

        assert old_process.poll() is None, "stop terminated the persistent shell"
        assert language._stop_failed is False
        chunks = list(language.run("echo $STATE_KEEP"))
        assert any(
            isinstance(c.get("content"), str) and "kept" in c.get("content")
            for c in chunks
        )
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_stop_skips_commands_after_a_killed_child(live_bash, tmp_path):
    """Stopping a child must also abort the rest of the shell-owned block."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    marker = tmp_path / "after-stop"
    try:
        generator = language.run(
            f"STATE_KEEP=kept; echo START; sleep 30; echo ran > {shlex.quote(str(marker))}"
        )
        deadline = time.monotonic() + 5
        while True:
            chunk = next(generator)
            assert time.monotonic() < deadline, "block did not start"
            if isinstance(chunk.get("content"), str) and "START" in chunk["content"]:
                break
        old_process = language.process
        generator.close()
        time.sleep(0.2)

        assert old_process.poll() is None, "stop terminated the persistent shell"
        assert not marker.exists(), "commands after the killed child still ran"
        chunks = list(language.run("echo $STATE_KEEP"))
        assert any(
            isinstance(c.get("content"), str) and "kept" in c.get("content")
            for c in chunks
        )
    finally:
        language.terminate()


@pytest.mark.skipif(
    not os.path.isdir("/proc"),
    reason="identifying original output pipes requires /proc descriptor inspection",
)
def test_bash_kill_refused_after_shell_redirects_its_output_pipes(
    fast_check_in, monkeypatch, tmp_path, live_bash
):
    """A shell redirect must not hide a preserved job still holding old pipes."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    pid_file = tmp_path / "background.pid"
    wrote_file = tmp_path / "background.wrote"
    background_pid = None
    try:
        language.check_in_interval = 0
        command = (
            f"exec 3>&1; (sleep 0.4; echo alive > {shlex.quote(str(wrote_file))}; "
            f"exec sleep 30) & echo $! > {shlex.quote(str(pid_file))}; "
            "exec >/dev/null 2>&1"
        )
        list(language.run(command))
        background_pid = int(pid_file.read_text().strip())
        assert _pid_running(background_pid)

        language.check_in_interval = 0.15
        chunks = list(language.run("echo START >&3; sleep 1.0; echo DONE >&3"))

        assert any(
            isinstance(c.get("content"), str)
            and "kill skipped: preserving earlier background jobs would close "
            "their output pipes" in c.get("content")
            for c in chunks
        )
        assert not any(
            isinstance(c.get("content"), str)
            and "Command killed by the model check-in" in c.get("content")
            for c in chunks
        )
        assert _pid_running(background_pid), "earlier background job was killed"
        assert wrote_file.read_text().strip() == "alive"
    finally:
        if background_pid is not None:
            try:
                if _pid_running(background_pid):
                    psutil.Process(background_pid).kill()
            except Exception:
                pass
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_keyboard_interrupt_stops_running_command(live_bash):
    """Ctrl+C halts the active block while preserving persistent shell state."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        generator = language.run("STATE_KEEP=kept; echo START; sleep 30")
        next(generator)
        old_process = language.process
        with pytest.raises(KeyboardInterrupt):
            generator.throw(KeyboardInterrupt)
        assert old_process.poll() is None, "interrupt must not terminate the shell"
        chunks = list(language.run("echo $STATE_KEEP"))
        assert any(
            isinstance(c.get("content"), str) and "kept" in c.get("content")
            for c in chunks
        )
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_generator_close_stops_running_command(live_bash):
    """Closing a language generator halts its block without losing shell state."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        generator = language.run("STATE_KEEP=kept; echo START; sleep 30")
        next(generator)
        old_process = language.process
        generator.close()
        assert old_process.poll() is None, "closing a generator must not kill the shell"
        assert language._active_run is False
        chunks = list(language.run("echo $STATE_KEEP"))
        assert any(
            isinstance(c.get("content"), str) and "kept" in c.get("content")
            for c in chunks
        )
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_generator_close_after_block_completion_preserves_session(live_bash):
    """Closing a stream that still has completed output must keep shell state."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        generator = language.run(
            "STATE_VALUE=kept; echo FIRST; echo SECOND; echo THIRD"
        )
        next(generator)
        deadline = time.monotonic() + 5
        while not language.done.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert language.done.is_set(), "command did not complete before close"
        old_process = language.process
        generator.close()
        assert language.process is old_process
        assert old_process.poll() is None, "closing completed stream killed the shell"
        chunks = list(language.run("echo $STATE_VALUE"))
        assert any(
            isinstance(c.get("content"), str) and "kept" in c.get("content")
            for c in chunks
        )
    finally:
        language.terminate()


def test_terminal_stream_close_stops_language_before_closing_generator():
    """The display wrapper must stop the command while its generator is still open."""
    from interpreter.core.terminal.terminal import Terminal

    class FakeLanguage:
        name = "fake"

        def __init__(self):
            self.active = False
            self.stopped_while_active = None

        def run(self, code):
            self.active = True
            try:
                yield {"type": "console", "format": "output", "content": "working"}
                yield {"type": "console", "format": "output", "content": "done"}
            finally:
                self.active = False

        def stop(self):
            self.stopped_while_active = self.active

    terminal = Terminal(_interpreter())
    language = FakeLanguage()
    terminal._active_languages["fake"] = language
    generator = terminal._streaming_run("fake", "code")
    next(generator)
    generator.close()

    assert language.stopped_while_active is True


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_excludes_long_recipient_frame_before_pending_truncation(
    fast_check_in, monkeypatch, live_bash
):
    """A newline-less user frame longer than the pending tail must not leak its tail."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.2</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    command = (
        "printf '@@@RECIPIENT:user@@@CONTENT:'; "
        "printf 'S%.0s' {1..5000}; "
        "printf '@@@END\\n'; sleep 0.4"
    )
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15
    try:
        list(language.run(command))
    finally:
        language.terminate()

    assert captured
    assert "S" * 100 not in repr(captured)


def test_side_channel_total_deadline_expires_during_blocking_read(monkeypatch):
    """A stalled provider iterator raises TimeoutError at the total deadline."""
    import litellm

    seen_params = {}

    def fake_completion(**kwargs):
        seen_params.update(kwargs)

        def slow_stream():
            time.sleep(2)
            yield {"model": "local/test", "choices": [{"delta": {"content": "late"}}]}

        return slow_stream()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        check_in.complete_side_channel(_interpreter(), [], timeout=0.1)
    elapsed = time.monotonic() - started

    assert elapsed < 1.0
    assert seen_params["timeout"] == 0.1
    assert seen_params["max_retries"] == 0


def test_side_channel_timeout_closes_underlying_transport(monkeypatch):
    """A timed-out check-in closes the provider iterator, not just the wrapper."""
    import litellm

    class BlockingStream:
        def __init__(self):
            self.started = threading.Event()
            self.closed = threading.Event()
            self.close_calls = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.started.set()
            if self.closed.wait(2):
                raise StopIteration
            time.sleep(2)
            raise StopIteration

        def close(self):
            self.close_calls += 1
            self.closed.set()

    class StreamWrapper:
        def __init__(self, stream):
            self.completion_stream = stream

        def __iter__(self):
            return iter(self.completion_stream)

    stream = BlockingStream()

    def fake_completion(**kwargs):
        return StreamWrapper(stream)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    with pytest.raises(TimeoutError):
        check_in.complete_side_channel(_interpreter(), [], timeout=0.05)

    assert stream.started.wait(1)
    assert stream.close_calls >= 1


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_kill_containment_false_when_enumeration_fails(monkeypatch, live_bash):
    """An unreadable process tree must not report confirmed containment."""
    import interpreter.core.terminal.languages.subprocess_language as subprocess_language

    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run("echo READY"))
        language._active_run = True

        def broken_process(*args, **kwargs):
            raise RuntimeError("no psutil process data")

        monkeypatch.setattr(psutil, "Process", broken_process)
        assert language._kill_process_group(preserve_pids={}) is False
    finally:
        monkeypatch.undo()
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_kill_skips_when_block_baseline_unavailable(
    fast_check_in, monkeypatch, live_bash
):
    """An unavailable baseline must not fall back to killing earlier background jobs."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15
    monkeypatch.setattr(language, "_snapshot_descendants", lambda: None)
    try:
        chunks = list(language.run("echo START; sleep 0.4; echo DONE"))
    finally:
        language.terminate()

    assert any(isinstance(c.get("content"), str) and "DONE" in c.get("content") for c in chunks)
    assert any(
        isinstance(c.get("content"), str) and "kill skipped" in c.get("content")
        for c in chunks
    )
    assert not any(
        isinstance(c.get("content"), str) and "Command killed by the model check-in" in c.get("content")
        for c in chunks
    )


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_kill_waits_when_pipe_bytes_are_pending(
    fast_check_in, monkeypatch, live_bash
):
    """Unread bytes in OS pipes count as activity and prevent a kill."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15
    monkeypatch.setattr(language, "_has_pending_pipe_output", lambda: True)
    try:
        chunks = list(language.run("echo START; sleep 0.4; echo DONE"))
    finally:
        language.terminate()

    assert any(isinstance(c.get("content"), str) and "DONE" in c.get("content") for c in chunks)
    assert not any(
        isinstance(c.get("content"), str) and "Command killed by the model check-in" in c.get("content")
        for c in chunks
    )


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_closing_stale_killed_stream_does_not_stop_replacement_shell(
    fast_check_in, monkeypatch, live_bash
):
    """Closing a post-kill stale generator leaves the replacement Bash running."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15
    old_gen = language.run("echo START; sleep 30")
    try:
        while True:
            chunk = next(old_gen)
            if chunk.get("format") == "check_in":
                break
        assert language.process is None

        language.check_in_interval = 0
        new_gen = language.run("echo NEWSTART; sleep 0.6; echo NEWDONE")
        while True:
            chunk = next(new_gen)
            if isinstance(chunk.get("content"), str) and "NEWSTART" in chunk.get("content"):
                break
        new_process = language.process
        assert new_process is not None

        old_gen.close()
        assert language.process is new_process
        assert language._active_run is True
        assert new_process.poll() is None
        new_chunks = list(new_gen)
        assert any(
            isinstance(c.get("content"), str) and "NEWDONE" in c.get("content")
            for c in new_chunks
        )
    finally:
        try:
            old_gen.close()
        except Exception:
            pass
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_completion_record_and_kill_guard_are_serialized(
    fast_check_in, monkeypatch, live_bash
):
    """A silent block completing while a kill decision is pending must not be killed."""
    record_seen = threading.Event()
    allow_record = threading.Event()
    original_read = os.read
    intercepted = False

    def slow_control_read(fd, size):
        nonlocal intercepted
        data = original_read(fd, size)
        if (
            not intercepted
            and fd == getattr(language, "_control_read_fd", None)
            and b"end\t" in data
        ):
            intercepted = True
            record_seen.set()
            threading.Timer(0.2, allow_record.set).start()
            allow_record.wait(2)
        return data

    kill_decisions = []

    def fake_side_channel(interpreter, messages):
        assert record_seen.wait(2)
        kill_decisions.append("kill")
        return "<check_in><decision>kill</decision></check_in>"

    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15
    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    monkeypatch.setattr(os, "read", slow_control_read)
    try:
        chunks = list(language.run("sleep 0.4"))
    finally:
        allow_record.set()
        monkeypatch.undo()
        language.terminate()

    assert record_seen.is_set()
    assert kill_decisions == ["kill"]
    assert not any(
        isinstance(c.get("content"), str)
        and "Command killed by the model check-in" in c.get("content")
        for c in chunks
    )


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_no_newline_chunks_keep_line_redaction_and_bounds(
    fast_check_in, monkeypatch, live_bash
):
    """A line postprocessor that strips newlines must not merge secret lines."""
    class NoNewlineBash(Bash):
        def line_postprocessor(self, line):
            return line.rstrip("\r\n") if line else line

    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.2</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    interpreter = _interpreter()
    interpreter.llm.model = "openai/gpt-4o"
    language = NoNewlineBash()
    language.interpreter = interpreter
    language.check_in_interval = 0.15
    command = (
        "printf 'API_KEY='; printf 'x%.0s' {1..5000}; echo; "
        "echo NEXT; sleep 1.5"
    )
    try:
        list(language.run(command))
    finally:
        language.terminate()

    assert captured
    serialized = repr(captured)
    assert "API_KEY=[REDACTED]" in serialized
    assert "NEXT" in serialized
    assert "x" * 100 not in serialized


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_disabled_skips_output_capture(monkeypatch, live_bash):
    """Disabled check-ins must not classify or retain queued output."""
    def fail_redaction(interpreter, text):
        raise AssertionError("redaction called while check-ins were disabled")

    monkeypatch.setattr(check_in, "redact_check_in_text", fail_redaction)
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        chunks = list(language.run("printf 'API_KEY='; printf 'x%.0s' {1..5000}; echo"))
    finally:
        language.terminate()

    assert any(
        isinstance(c.get("content"), str) and "API_KEY=" in c.get("content")
        for c in chunks
    )


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_model_kill_teardown_does_not_touch_replacement_shell(
    fast_check_in, monkeypatch, live_bash
):
    """Old kill stream cleanup must not affect a replacement session started while suspended."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15
    old_gen = language.run("echo START; sleep 30")
    try:
        while True:
            chunk = next(old_gen)
            if chunk.get("format") == "check_in":
                break
        assert language.process is None, "old shell should be torn down before yielding"

        language.check_in_interval = 0
        new_gen = language.run("echo NEWSTART; sleep 0.6; echo NEWDONE")
        new_start_chunks = []
        while True:
            chunk = next(new_gen)
            new_start_chunks.append(chunk)
            if any(
                isinstance(c.get("content"), str) and "NEWSTART" in c.get("content")
                for c in [chunk]
            ):
                break
        new_process = language.process
        assert new_process is not None

        remainder = list(old_gen)
        assert not any(
            isinstance(c.get("content"), str) and "NEWDONE" in c.get("content")
            for c in remainder
        )
        assert not any(c.get("state_line") for c in remainder)
        assert language.process is new_process
        assert language._active_run is True, "old cleanup cleared the new run's active state"
        assert new_process.poll() is None, "old cleanup killed the replacement shell"
        new_chunks = list(new_gen)
        assert any(
            isinstance(c.get("content"), str) and "NEWDONE" in c.get("content")
            for c in new_chunks
        )
    finally:
        try:
            list(old_gen)
        except Exception:
            pass
        language.terminate()


def test_ruby_selective_kill_does_not_taskkill_protected_jobs(monkeypatch):
    """Model kills on cmd-wrapped Ruby use scoped per-PID signaling, not /T."""
    import interpreter.core.terminal.languages.ruby as ruby_module
    from interpreter.core.terminal.languages.subprocess_language import SubprocessLanguage

    calls = []
    monkeypatch.setattr(ruby_module.os, "name", "nt")
    monkeypatch.setattr(
        SubprocessLanguage,
        "_kill_process_group",
        lambda self, preserve_pids=None, abort_if=None: calls.append(
            (preserve_pids, abort_if)
        )
        or True,
    )
    monkeypatch.setattr(
        ruby_module.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("taskkill")),
    )
    ruby = ruby_module.Ruby()
    ruby._launched_through_cmd = True
    ruby.process = SimpleNamespace(pid=1234, poll=lambda: None)

    assert ruby._kill_process_group(preserve_pids={99: 1.0}) is True
    assert calls == [({99: 1.0}, None)]

def test_windows_whole_session_kill_signals_root_explicitly(monkeypatch):
    """The Windows non-selective path must kill the root, not only its descendants."""
    import interpreter.core.terminal.languages.subprocess_language as sl

    class FakeChild:
        pid = 202

        def __init__(self):
            self.killed = False

        def kill(self):
            self.killed = True

    class FakeRoot:
        pid = 201

        def __init__(self):
            self.polled = False
            self.killed = False

        def poll(self):
            return 0 if self.polled else None

        def kill(self):
            self.killed = True
            self.polled = True

        def wait(self, timeout=None):
            self.polled = True
            return 0

    child = FakeChild()
    root = FakeRoot()

    class FakeProcess:
        def __init__(self, pid):
            self.pid = pid

        def children(self, recursive=True):
            return [child]

    monkeypatch.setattr(psutil, "Process", FakeProcess)
    monkeypatch.setattr(
        psutil,
        "wait_procs",
        lambda procs, timeout=None: ([], [p for p in procs if not p.killed]),
    )
    monkeypatch.setattr(sl.os, "name", "nt")

    language = sl.SubprocessLanguage.__new__(sl.SubprocessLanguage)
    language.process = root
    assert language._kill_process_group() is True
    assert root.killed, "root process survived the Windows whole-session kill"
    assert child.killed


def test_shared_stream_reader_publishes_partial_line_activity_under_lock():
    """A newline-less partial line updates activity only while serialized with the guard."""
    import queue
    from interpreter.core.terminal.languages.subprocess_language import SubprocessLanguage

    read_fd, write_fd = os.pipe()
    stream = os.fdopen(read_fd, "r", encoding="utf-8")
    outq = queue.Queue()
    done = threading.Event()
    language = SubprocessLanguage()
    thread = threading.Thread(
        target=language.handle_stream_output,
        args=(stream, False, outq, done),
        daemon=True,
    )
    thread.start()
    try:
        with language._state_lock:
            os.write(write_fd, b"partial-without-newline")
            time.sleep(0.05)
            assert language._last_output_activity is None
        deadline = time.monotonic() + 2
        while language._last_output_activity is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert language._last_output_activity is not None
        assert outq.empty(), "partial line must stay buffered until EOF/newline"
        os.close(write_fd)
        write_fd = None
        thread.join(2)
        assert not thread.is_alive()
        assert done.is_set()
        chunk = outq.get_nowait()
        assert chunk["content"] == "partial-without-newline"
    finally:
        if write_fd is not None:
            os.close(write_fd)
        try:
            stream.close()
        except Exception:
            pass


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_shared_stream_reader_reassembles_chunks_split_inside_line():
    """Chunks read after the first fragment must complete the same buffered line."""
    import queue
    from interpreter.core.terminal.languages.subprocess_language import SubprocessLanguage

    read_fd, write_fd = os.pipe()
    stream = os.fdopen(read_fd, "r", encoding="utf-8")
    outq = queue.Queue()
    done = threading.Event()
    language = SubprocessLanguage()
    thread = threading.Thread(
        target=language.handle_stream_output,
        args=(stream, False, outq, done),
        daemon=True,
    )
    thread.start()
    try:
        os.write(write_fd, b"first-")
        deadline = time.monotonic() + 2
        while language._last_output_activity is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert language._last_output_activity is not None
        assert outq.empty()
        os.write(write_fd, b"second\nthird")
        contents = [outq.get(timeout=2)["content"]]
        assert "first-second\n" in contents
        assert "third" not in contents, "partial final line must wait for EOF"
        os.close(write_fd)
        write_fd = None
        thread.join(2)
        assert not thread.is_alive()
        assert done.is_set()
        while not outq.empty():
            contents.append(outq.get_nowait()["content"])
        assert "third" in contents
    finally:
        if write_fd is not None:
            os.close(write_fd)
        try:
            stream.close()
        except Exception:
            pass


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_stopped_stream_drain_does_not_read_replacement_queue(live_bash):
    """A suspended old generator must use its own queue/done after explicit stop."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    old_gen = language.run("echo OLDSTART; sleep 30")
    try:
        while True:
            chunk = next(old_gen)
            if isinstance(chunk.get("content"), str) and "OLDSTART" in chunk["content"]:
                break
        language.stop()
        language.start_process()
        language.output_queue.put(
            {"type": "console", "format": "output", "content": "NEWSTART"}
        )
        language.done.set()
        remainder = list(old_gen)
        assert not any(
            isinstance(c.get("content"), str) and "NEWSTART" in c.get("content")
            for c in remainder
        )
    finally:
        try:
            old_gen.close()
        except Exception:
            pass
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_strips_hidden_traceback_before_provider_capture(
    fast_check_in, monkeypatch, live_bash
):
    """Suppressed traceback text must not leak through a check-in."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.2</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    interpreter = _interpreter()
    interpreter.llm.model = "openai/gpt-4o"
    language = Bash()
    language.interpreter = interpreter
    language.check_in_interval = 0.12
    command = (
        "printf 'SECRET_%s@@@HIDE_TRACEBACK@@@User visible error\\n' PREFIX; "
        "sleep 0.4"
    )
    try:
        list(language.run(command))
    finally:
        language.terminate()

    assert captured
    serialized = repr(captured)
    assert "SECRET_PREFIX" not in serialized
    output_sections = [
        message["content"].split("New output since the previous check-in:\n", 1)[1]
        for message in captured[0]
        if message["role"] == "user"
    ]
    assert output_sections
    assert "Stopping execution.\n\nUser visible error" in output_sections[0]


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_withholds_pending_prefix_until_traceback_line_completes(
    fast_check_in, monkeypatch, live_bash
):
    """A pending prefix that later precedes a hide marker is never sent to the provider."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.12</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    interpreter = _interpreter()
    interpreter.llm.model = "openai/gpt-4o"
    language = Bash()
    language.interpreter = interpreter
    language.check_in_interval = 0.12
    command = (
        "printf 'SECRET_%s'; sleep 0.25; "
        "printf '@@@HIDE_TRACEBACK@@@User visible error\\n'; sleep 0.4"
    )
    try:
        list(language.run(command))
    finally:
        language.terminate()

    assert captured
    serialized = repr(captured)
    assert "SECRET_PREFIX" not in serialized
    sections = [
        messages[1]["content"].split("New output since the previous check-in:\n", 1)[1]
        for messages in captured
    ]
    assert any(
        "Stopping execution.\n\nUser visible error" in section
        for section in sections
    )


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_does_not_repeat_unchanged_pending_output(
    fast_check_in, monkeypatch, live_bash
):
    """An incomplete pending fragment is withheld and not reported to check-ins."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0.12</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    interpreter = _interpreter()
    interpreter.llm.model = "openai/gpt-4o"
    language = Bash()
    language.interpreter = interpreter
    language.check_in_interval = 0.12
    try:
        list(language.run("printf 'UNIQUE_PENDING'; sleep 0.65"))
    finally:
        language.terminate()

    assert len(captured) >= 2
    sections = [
        messages[1]["content"].split("New output since the previous check-in:\n", 1)[1]
        for messages in captured
    ]
    assert all("UNIQUE_PENDING" not in section for section in sections)


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_check_in_wait_interval_zero_disables_future_check_ins(
    fast_check_in, monkeypatch, live_bash
):
    """A wait response requesting interval 0 stops later side-channel calls."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.12
    try:
        list(language.run("sleep 0.55"))
    finally:
        language.terminate()

    assert len(captured) == 1


def test_check_in_uses_one_route_snapshot_for_redaction_and_request(monkeypatch):
    """A model change after prompt building must not redirect the request route."""
    import litellm

    seen = {}

    def fake_completion(**params):
        seen.update(params)
        return [{"choices": [{"delta": {"content": "wait"}}]}]

    llm = SimpleNamespace(
        model="local/test",
        sanitize_secrets="auto",
        _is_loaded=True,
        api_key=None,
        api_base=None,
        wire_model_name=lambda: "local/test",
        wire_provider=lambda: None,
    )
    interpreter = SimpleNamespace(
        messages=[
            {
                "role": "user",
                "type": "message",
                "content": "APP_CLIENT_ID=example-private-client",
            }
        ],
        llm=llm,
    )
    original_build = check_in.build_check_in_messages

    def build_then_switch_model(*args, **kwargs):
        messages = original_build(*args, **kwargs)
        llm.model = "openai/gpt-4"
        llm.wire_model_name = lambda: "openai/gpt-4"
        return messages

    monkeypatch.setattr(check_in, "build_check_in_messages", build_then_switch_model)
    monkeypatch.setattr(litellm, "completion", fake_completion)
    result = check_in.request_check_in(
        interpreter,
        command="echo hi",
        language="bash",
        output_since_last="APP_CLIENT_ID=example-private-client",
        output_truncated=False,
        elapsed=10,
        silent=5,
        metrics={},
        check_number=1,
    )
    assert result["decision"] == "wait"
    assert seen["model"] == "local/test"
    assert "example-private-client" in seen["messages"][1]["content"]


def test_side_channel_retries_with_dummy_key_before_streaming(monkeypatch):
    """An unauthenticated local route retries once with a dummy key before output."""
    import litellm
    from interpreter.core.llm.utils import side_channel

    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise litellm.exceptions.AuthenticationError(
                "API key required", model="local/test", llm_provider="openai"
            )
        return iter(
            [{"model": "local/test", "choices": [{"delta": {"content": "wait"}}]}]
        )

    monkeypatch.setattr(
        side_channel,
        "build_side_channel_params",
        lambda *args, **kwargs: {"model": "local/test", "messages": []},
    )
    monkeypatch.setattr(litellm, "completion", fake_completion)

    result = check_in.complete_side_channel(_interpreter(), [], timeout=1)

    assert result == "wait"
    assert len(calls) == 2
    assert "api_key" not in calls[0]
    assert calls[1]["api_key"] == "x"


def test_side_channel_loads_unloaded_route_before_building_request(monkeypatch):
    """A direct Terminal check-in must initialize route fields before sending."""
    import litellm

    seen = {}

    def fake_completion(**params):
        seen.update(params)
        return [{"choices": [{"delta": {"content": "wait"}}]}]

    llm = SimpleNamespace(
        model="dashscope-intl/qwen-plus",
        _is_loaded=False,
        api_base=None,
        api_key=None,
        sanitize_secrets="auto",
    )

    def load():
        seen["load_called"] = True
        llm._is_loaded = True
        llm.model = "dashscope/qwen-plus"
        llm.api_base = "https://dashscope-intl.example/v1"
        llm.api_key = "route-key"

    llm.load = load
    monkeypatch.setattr(litellm, "completion", fake_completion)
    interpreter = SimpleNamespace(messages=[], llm=llm)

    response = check_in.complete_side_channel(interpreter, [], timeout=1)

    assert response == "wait"
    assert seen["load_called"] is True
    assert seen["model"] == "dashscope/qwen-plus"
    assert seen["api_base"] == "https://dashscope-intl.example/v1"
    assert seen["api_key"] == "route-key"


def test_side_channel_sanitizes_surrogates_before_provider(monkeypatch):
    """An unpaired surrogate in check-in context must be repaired before LiteLLM serializes it."""
    import litellm
    from interpreter.core.llm.utils import side_channel

    seen = {}

    def fake_completion(**params):
        seen.update(params)
        return iter(
            [{"model": "local/test", "choices": [{"delta": {"content": "wait"}}]}]
        )

    monkeypatch.setattr(
        side_channel,
        "build_side_channel_params",
        lambda *args, **kwargs: {
            "model": "local/test",
            "messages": [{"role": "user", "content": "bad \ud800 text"}],
        },
    )
    monkeypatch.setattr(litellm, "completion", fake_completion)

    assert check_in.complete_side_channel(_interpreter(), [], timeout=1) == "wait"
    content = seen["messages"][0]["content"]
    assert "\ud800" not in content
    assert content == "bad \ufffd text"


def test_terminal_passes_check_in_interval_per_supported_execution():
    """A direct execution that omits the interval cannot inherit another's value."""
    seen = []

    class FakeLanguage:
        name = "fake"

        def __init__(self):
            self.check_in_interval = 99

        def run(self, code, check_in_interval=None):
            seen.append((check_in_interval, self.check_in_interval))
            yield {"type": "console", "format": "output", "content": "ok"}

    terminal = Terminal(_interpreter())
    terminal.languages = [FakeLanguage]
    terminal.run("fake", "a", stream=False, check_in_interval=17)
    terminal.run("fake", "b", stream=False)

    assert seen == [(17, 99), (0, 99)]


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_dead_process_cleanup_does_not_terminate_replacement_session(live_bash):
    """Old dead-session cleanup must not tear down a replacement shell started at its yield."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    old_gen = language.run("exit")
    try:
        diagnostic_seen = False
        for chunk in old_gen:
            content = chunk.get("content")
            if isinstance(content, str) and "process exited" in content:
                diagnostic_seen = True
                break
        assert diagnostic_seen

        language.start_process()
        replacement = language.process
        assert replacement is not None
        remainder = list(old_gen)
        assert language.process is replacement
        assert replacement.poll() is None
        chunks = list(language.run("echo STILL_ALIVE"))
        assert any(
            "STILL_ALIVE" in str(chunk.get("content", "")) for chunk in chunks
        )
    finally:
        try:
            old_gen.close()
        except Exception:
            pass
        language.terminate()


def test_kill_process_group_rechecks_activity_after_target_resolution(monkeypatch):
    """Kill must abort when output resumes after its idle guard but before signaling."""
    import psutil
    from interpreter.core.terminal.languages import subprocess_language as sl

    events = []

    class FakeProcess:
        pid = 123

        def children(self, recursive=True):
            events.append("children")
            return [SimpleNamespace(pid=456, create_time=lambda: 0, kill=lambda: events.append("child-kill"))]

        def poll(self):
            return None

        def kill(self):
            events.append("root-kill")

        def wait(self, timeout=None):
            return 0

    language = sl.SubprocessLanguage.__new__(sl.SubprocessLanguage)
    language.process = FakeProcess()
    monkeypatch.setattr(psutil, "Process", lambda pid: language.process)

    result = language._kill_process_group(
        preserve_pids={},
        abort_if=lambda: (events.append("abort_if") or True),
    )

    assert result is None
    assert events == ["children", "abort_if"]


def _probe_language(monkeypatch, side_channel):
    from interpreter.core.terminal.languages import subprocess_language as sl

    class ProbeLanguage(sl.SubprocessLanguage):
        name = "probe"
        check_in_supported = True

        def __init__(self):
            super().__init__()
            self.process = SimpleNamespace(pid=999999, poll=lambda: None)
            self.interpreter = _interpreter()
            self.kill_calls = []
            self.check_in_interval = 0.06

        def write_block_to_stdin(self, code):
            return None

        def _snapshot_descendants(self):
            return {}

        def _process_is_dead(self):
            return False

        def _kill_process_group(self, preserve_pids=None, abort_if=None):
            self.kill_calls.append(abort_if)
            if abort_if is not None and abort_if():
                return None
            return True

    monkeypatch.setattr(check_in, "complete_side_channel", side_channel)
    return ProbeLanguage()


def test_check_in_kill_rejected_after_another_run_owns_session(
    fast_check_in, monkeypatch
):
    """A kill decision from a superseded run must not stop the newer command."""
    from interpreter.core.terminal.languages import subprocess_language as sl

    token = object()

    def side_channel(interpreter, messages):
        language._active_run_token = object()
        return "<check_in><decision>kill</decision></check_in>"

    language = _probe_language(monkeypatch, side_channel)
    language._active_run_token = token
    language._active_run = True
    gen = language._run("noop")
    chunks = list(gen)
    assert chunks == []
    assert language.kill_calls == []


def test_check_in_kill_aborts_when_command_resumes_before_signal(
    fast_check_in, monkeypatch
):
    """Output arriving during target selection turns the kill into a wait."""
    language = _probe_language(
        monkeypatch,
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )

    def kill_with_progress(preserve_pids=None, abort_if=None):
        language.kill_calls.append(abort_if)
        # Keep the simulated activity strictly after the check-in request even
        # on platforms with a coarse monotonic clock.
        language._last_output_activity = time.monotonic() + 1.0
        if abort_if is not None and abort_if():
            return None
        return True

    language._kill_process_group = kill_with_progress
    language._active_run_token = object()
    language._active_run = True
    gen = language._run("noop")
    try:
        chunk = next(gen)
    finally:
        gen.close()
    assert chunk["format"] == "check_in"
    assert "kill skipped: command resumed output before the signal" in chunk["content"]
    assert len(language.kill_calls) == 1
    assert callable(language.kill_calls[0])


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_control_blocks_keep_global_declare_and_positional_scope(live_bash):
    """Sourced control blocks preserve global shell state across blocks."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(
            language.run(
                "declare -a DATA=(value); typeset NAME=saved; "
                "set -- alpha beta; echo ready"
            )
        )
        chunks = list(language.run("echo ${DATA[0]}; echo $NAME; echo $1 $2"))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "value" in output
        assert "saved" in output
        assert "alpha beta" in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_stop_unwinds_a_nested_function_loop(live_bash, tmp_path):
    """Stopping from inside a nested function must skip the rest of the block."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    marker = tmp_path / "nested-after-stop"
    try:
        generator = language.run(
            "worker() { while :; do :; done; }\n"
            "echo START\n"
            "worker\n"
            f"echo ran > {shlex.quote(str(marker))}"
        )
        deadline = time.monotonic() + 5
        while True:
            chunk = next(generator)
            assert time.monotonic() < deadline, "nested loop block did not start"
            if isinstance(chunk.get("content"), str) and "START" in chunk["content"]:
                break
        old_process = language.process
        generator.close()
        time.sleep(0.2)

        assert old_process.poll() is None, "stop terminated the persistent shell"
        assert not marker.exists(), "continuation after the nested loop still ran"
    finally:
        language.terminate()


def test_terminal_retains_failed_stop_until_later_cancel_succeeds():
    """A failed stop keeps its Terminal record so a later stop can retry it."""

    class FakeLanguage:
        name = "fake"

        def __init__(self):
            self.needs_stop = True
            self.stop_calls = 0

        def run(self, code, execution_token=None):
            yield {"type": "console", "format": "output", "content": "working"}

        def stop(self, run_token=None):
            self.stop_calls += 1
            if self.stop_calls == 1:
                return False
            self.needs_stop = False
            return True

        def execution_needs_stop(self, execution_token=None):
            return self.needs_stop

    terminal = Terminal(_interpreter())
    language = FakeLanguage()
    terminal._active_languages["fake"] = language
    generator = terminal._streaming_run("fake", "work")
    next(generator)
    generator.close()

    assert len(terminal._active_executions) == 1
    terminal.stop()
    assert language.stop_calls == 2
    assert not terminal._active_executions


def test_terminal_rejected_wrapper_cannot_stop_the_owning_execution():
    """A wrapper that never acquired the session must not cancel its owner."""
    stopped_tokens = []

    class FakeLanguage:
        name = "fake"

        def __init__(self):
            self.owner = None

        def run(self, code, execution_token=None):
            if self.owner is not None and self.owner is not execution_token:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "refused",
                }
                return
            self.owner = execution_token
            try:
                yield {"type": "console", "format": "output", "content": "working"}
                yield {"type": "console", "format": "output", "content": "done"}
            finally:
                if self.owner is execution_token:
                    self.owner = None

        def stop(self, run_token=None):
            stopped_tokens.append(run_token)
            if self.owner is run_token:
                self.owner = None
            return True

    terminal = Terminal(_interpreter())
    language = FakeLanguage()
    terminal._active_languages["fake"] = language
    owner = terminal._streaming_run("fake", "work")
    next(owner)
    owner_token = language.owner
    assert owner_token is not None

    rejected = terminal._streaming_run("fake", "again")
    next(rejected)
    rejected.close()

    assert language.owner is owner_token
    assert owner_token not in stopped_tokens
    owner.close()


def test_claim_run_waits_for_model_teardown_to_finish():
    """A concurrent claim waits while a model kill is tearing down the shell."""
    from interpreter.core.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )

    language = SubprocessLanguage()
    event = threading.Event()
    language._termination_event = event
    claimed = []
    token = object()
    waiting = threading.Event()
    original_wait = event.wait

    def wait(*args, **kwargs):
        waiting.set()
        return original_wait(*args, **kwargs)

    event.wait = wait
    thread = threading.Thread(
        target=lambda: claimed.append(language._claim_run_ownership(token))
    )
    thread.start()
    assert waiting.wait(2), "claimant never reached the teardown wait"
    assert claimed == []
    with language._state_lock:
        language._termination_event = None
    event.set()
    thread.join(2)
    assert claimed == [True]
    assert language._active_run_token is token


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_internal_blocks_work_after_path_is_broken(live_bash, tmp_path):
    """Writing and sourcing a block must not depend on the persisted PATH."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run("PATH=/nonexistent; echo first-block-ran"))
        chunks = list(language.run("echo second-block-ran"))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "second-block-ran" in output
        assert not list(tmp_path.glob("oi-block.*"))
    finally:
        language.terminate()


def test_build_check_in_messages_bounds_command_after_redaction():
    """Oversized scripts are bounded in every check-in prompt with a marker."""
    command = "# payload\n" * 2000 + "sleep 600"
    messages = check_in.build_check_in_messages(
        _interpreter(),
        command=command,
        language="bash",
        output_since_last="",
        output_truncated=False,
        elapsed=120,
        silent=120,
        metrics={"available": False},
        check_number=1,
    )
    prompt = messages[1]["content"]
    marker = "\n[bounded: command truncated]"
    assert marker in prompt
    command_section = prompt.split("```bash\n", 1)[1].split("\n```", 1)[0]
    assert command_section.endswith(marker)
    assert len(command_section[: -len(marker)]) == check_in.MAX_CHECK_IN_COMMAND_CHARS


def test_subprocess_refuses_second_claim_while_work_is_active():
    """An active block keeps session ownership even after a mere done marker."""
    from interpreter.core.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )

    language = SubprocessLanguage()
    first = object()
    second = object()
    assert language._claim_run_ownership(first) is True
    assert language._claim_run_ownership(second) is False
    language.done.set()
    assert language._claim_run_ownership(second) is True


def test_terminal_rejected_wrapper_restores_previous_latest_token():
    """Rejection must restore the owner so closing its stream still cancels."""

    class FakeLanguage:
        name = "fake"

        def __init__(self):
            self.owner = None
            self.rejected = set()
            self.stopped = []

        def run(self, code, execution_token=None):
            if self.owner is not None and self.owner is not execution_token:
                self.rejected.add(execution_token)
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "refused",
                }
                return
            self.owner = execution_token
            try:
                yield {"type": "console", "format": "output", "content": "work"}
            finally:
                if self.owner is execution_token:
                    self.owner = None

        def take_rejected_execution(self, run_token=None):
            matched = run_token in self.rejected
            self.rejected.discard(run_token)
            return matched

        def stop(self, run_token=None):
            self.stopped.append(run_token)
            if self.owner is run_token:
                self.owner = None
            return True

    terminal = Terminal(_interpreter())
    language = FakeLanguage()
    terminal._active_languages["fake"] = language
    owner = terminal._streaming_run("fake", "work")
    next(owner)
    owner_token = language.owner
    rejected = terminal._streaming_run("fake", "again")
    assert next(rejected)["content"] == "refused"
    rejected.close()
    owner.close()
    assert owner_token in language.stopped


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_refuses_second_active_run_before_closing_old_stream(live_bash):
    """A rejected second stream must leave the original owner intact."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        owner = language.run("echo OWNER; sleep 30")
        deadline = time.monotonic() + 5
        while True:
            chunk = next(owner)
            assert time.monotonic() < deadline
            if isinstance(chunk.get("content"), str) and "OWNER" in chunk["content"]:
                break
        rejected = list(language.run("echo SECOND"))
        assert any(
            "still running" in str(chunk.get("content", ""))
            for chunk in rejected
        )
        assert language._active_run is True
        owner.close()
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_control_blocks_keep_associative_array_scope(live_bash):
    """Bash 4+ associative arrays survive across sourced control blocks."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        version_chunks = list(language.run("echo ${BASH_VERSINFO[0]}"))
        version = next(
            (
                int(str(chunk.get("content")).strip())
                for chunk in version_chunks
                if chunk.get("format") == "output"
                and str(chunk.get("content", "")).strip().isdigit()
            ),
            0,
        )
        if version < 4:
            pytest.skip("associative arrays require Bash 4 or newer")
        list(language.run("declare -A DATA=([key]=value); echo ready"))
        chunks = list(language.run("echo ${DATA[key]}"))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "value" in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_control_blocks_preserve_bang_and_usr1_trap(live_bash, tmp_path):
    """Sourcing must keep `$!` across blocks and not overwrite a caller USR1 trap."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    pid_file = tmp_path / "bg.pid"
    try:
        list(language.run(f"sleep 0.4 & echo $! > {shlex.quote(str(pid_file))}"))
        pid = int(pid_file.read_text().strip())
        chunks = list(
            language.run(
                'echo BANG=$!; trap \'echo GOT_USR1\' USR1; '
                'kill -USR1 $$; wait "$!"; echo waited'
            )
        )
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert f"BANG={pid}" in output
        assert pid == int(pid_file.read_text().strip())
        assert "GOT_USR1" in output
        assert "waited" in output
    finally:
        language.terminate()


def test_terminal_rejected_suspended_stream_keeps_owner_cancellable():
    """A rejection suspended after its diagnostic must not hide the owner token."""
    from interpreter.core.terminal.terminal import Terminal

    class FakeLanguage:
        name = "fake"

        def __init__(self):
            self.owner = None
            self.rejected = set()
            self.stopped = []

        def run(self, code, execution_token=None):
            if self.owner is not None and self.owner is not execution_token:
                self.rejected.add(execution_token)
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "refused",
                }
                return
            self.owner = execution_token
            try:
                yield {"type": "console", "format": "output", "content": "work"}
            finally:
                if self.owner is execution_token:
                    self.owner = None

        def take_rejected_execution(self, run_token=None):
            matched = run_token in self.rejected
            self.rejected.discard(run_token)
            return matched

        def stop(self, run_token=None):
            self.stopped.append(run_token)
            if self.owner is run_token:
                self.owner = None
            return True

    terminal = Terminal(_interpreter())
    language = FakeLanguage()
    terminal._active_languages["fake"] = language
    owner = terminal._streaming_run("fake", "work")
    next(owner)
    owner_token = language.owner
    rejected = terminal._streaming_run("fake", "again")
    next(rejected)  # suspended after the rejection diagnostic
    owner.close()  # must still request cancellation for the original owner
    assert owner_token in language.stopped
    rejected.close()


def test_side_channel_deadline_includes_route_initialization(monkeypatch):
    """A stalled route load must time out within the side-channel deadline."""
    import time as _time

    def slow_params(*args, **kwargs):
        _time.sleep(1.0)
        raise AssertionError("timed out before route parameters returned")

    from interpreter.core.llm.utils import side_channel

    monkeypatch.setattr(side_channel, "build_side_channel_params", slow_params)
    started = _time.monotonic()
    with pytest.raises(TimeoutError):
        check_in.complete_side_channel(_interpreter(), [], timeout=0.1)
    assert _time.monotonic() - started < 0.8


def test_request_check_in_deadline_covers_blocking_route_load(monkeypatch):
    """A blocking route load during request_check_in returns wait within the deadline."""
    blocking = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def load():
        blocking.set()
        release.wait(2)
        finished.set()

    lock = threading.Lock()
    llm = SimpleNamespace(
        model="openai/gpt-4o-mini",
        sanitize_secrets="auto",
        _is_loaded=False,
        load=load,
        _route_lock=lock,
    )
    interpreter = SimpleNamespace(messages=[], llm=llm)
    monkeypatch.setattr(check_in, "SIDE_CHANNEL_TOTAL_TIMEOUT_SECONDS", 0.1)
    started = time.monotonic()
    try:
        result = check_in.request_check_in(
            interpreter,
            command="echo hi",
            language="bash",
            output_since_last="",
            output_truncated=False,
            elapsed=1.0,
            silent=1.0,
            metrics={},
            check_number=1,
        )
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert blocking.wait(2), "route load never started"
    assert elapsed < 0.8
    assert result == {"decision": "wait", "interval": None, "error": "TimeoutError"}
    assert finished.wait(2), "route load never finished after release"
    assert lock.acquire(timeout=1), "route lock stayed held after load returned"
    lock.release()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_wrapper_hides_xtrace_without_changing_block_setting(live_bash):
    """A block that enables xtrace must not trace the control wrapper on any run."""
    interpreter = _interpreter()
    interpreter.llm.model = "local/test"
    language = Bash()
    language.interpreter = interpreter
    language.check_in_interval = 0

    def run(code):
        return "".join(
            str(chunk.get("content", "")) for chunk in language.run(code)
        )

    try:
        first = run("set -x\necho visible\n")
        second = run("echo next\n")
        third = run("set +x\necho quiet\n")
        fourth = run("echo still_quiet\n")
        fifth = run("set -x\nreturn 5\n")
        sixth = run("echo after_return\n")
    finally:
        language.terminate()

    for output in (first, second, third, fourth, fifth, sixth):
        assert "__oi_" not in output
        assert "##active_line" not in output
    assert "+ echo visible" in first
    assert "+ echo next" in second
    assert "+ echo quiet" not in third
    assert "+ echo still_quiet" not in fourth
    assert "+ return 5" in fifth
    assert "+ echo after_return" in sixth


def test_jupyter_preflight_exception_marks_token_rejected(monkeypatch):
    """A parser RecursionError before kernel work must release ownership."""
    from interpreter.core.terminal.languages import jupyter_language

    def boom(code):
        raise RecursionError("parser depth")

    monkeypatch.setattr(jupyter_language, "_blocking_input_call", boom)
    language = jupyter_language.JupyterLanguage.__new__(
        jupyter_language.JupyterLanguage
    )
    token = object()
    with pytest.raises(RecursionError):
        next(language.run("1+1", execution_token=token))
    assert language.take_rejected_execution(token) is True


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_check_in_prompt_redacts_secret_in_original_command(
    fast_check_in, monkeypatch, live_bash
):
    """The model sees the original command, not the wrapper, so secrets redact."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    language = Bash()
    language.interpreter = _interpreter()
    language.interpreter.llm.model = "openai/gpt-4o-mini"
    language.check_in_interval = 0.1
    try:
        list(
            language.run(
                "APP_CLIENT_ID=example-private-client; echo READY; sleep 0.35"
            )
        )
    finally:
        language.terminate()
    prompt = "\n".join(
        str(message.get("content", ""))
        for messages in captured
        for message in messages
    )
    assert captured
    assert "example-private-client" not in prompt


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_completed_stream_does_not_drain_successor_output(fast_check_in, live_bash):
    """An old stream suspended after completion must not read the next block."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        old = language.run("echo OLD-LINE")
        while True:
            chunk = next(old)
            if isinstance(chunk.get("content"), str) and "OLD-LINE" in chunk["content"]:
                break
        assert language.done.wait(2)
        new_chunks = list(language.run("echo NEW-LINE"))
        old_chunks = list(old)
        assert any(
            "NEW-LINE" in str(chunk.get("content", "")) for chunk in new_chunks
        )
        assert not any(
            "NEW-LINE" in str(chunk.get("content", "")) for chunk in old_chunks
        )
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_stop_restores_caller_debug_hook_and_function_tracing(live_bash):
    """Stopping a block must not disable a previously installed DEBUG/tracing."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run("trap ':' DEBUG; set -T; echo READY"))
        generator = language.run("echo START; while :; do :; done")
        deadline = time.monotonic() + 5
        while True:
            chunk = next(generator)
            assert time.monotonic() < deadline
            if isinstance(chunk.get("content"), str) and "START" in chunk["content"]:
                break
        generator.close()
        time.sleep(0.2)
        chunks = list(language.run("echo FLAGS=$-; trap -p DEBUG"))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        flags_line = next(
            (line for line in output.splitlines() if line.startswith("FLAGS=")), ""
        )
        assert "T" in flags_line
        assert "trap -- ':' DEBUG" in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_source_wrapper_does_not_run_return_hook_at_block_boundary(live_bash):
    """An internal source must not fire a caller's RETURN trap after each block."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run("set -T; trap 'echo RETURN_HOOK' RETURN; echo READY"))
        chunks = list(language.run("f(){ :; }; f; echo BODY"))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert output.count("RETURN_HOOK") == 1
        assert "BODY" in output
        clean = list(language.run("echo CLEAN"))
        clean_output = "\n".join(
            str(chunk.get("content"))
            for chunk in clean
            if chunk.get("format") == "output"
        )
        assert "RETURN_HOOK" not in clean_output
        assert "CLEAN" in clean_output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_source_wrapper_preserves_debug_hook_for_payload(live_bash):
    """An inherited DEBUG trap must still fire on payload commands."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(
            language.run(
                "trap 'case \"$BASH_COMMAND\" in \"echo PAYLOAD_A\") echo HOOK_A;; esac' DEBUG"
            )
        )
        chunks = list(language.run("echo PAYLOAD_A"))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "HOOK_A" in output
        assert output.index("HOOK_A") < output.index("PAYLOAD_A")
        tracing = list(
            language.run(
                "case $- in *T*) echo TRACE_ON;; *) echo TRACE_OFF;; esac"
            )
        )
        tracing_output = "\n".join(
            str(chunk.get("content"))
            for chunk in tracing
            if chunk.get("format") == "output"
        )
        assert "TRACE_OFF" in tracing_output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_without_control_channel_does_not_signal_root(monkeypatch):
    """Marker-fallback Bash must not receive the abort signal used by the control channel."""
    import interpreter.core.terminal.languages.bash as bash_module

    language = Bash()
    language._control_channel_active = False
    token = object()
    proc = SimpleNamespace(pid=12345, poll=lambda: None)
    language.process = proc
    language._active_run = True
    language._active_run_token = token
    done = threading.Event()
    done.set()
    kills = []
    monkeypatch.setattr(bash_module.os, "kill", lambda *args: kills.append(args))
    monkeypatch.setattr(
        language,
        "_signal_block_descendants_once",
        lambda *args, **kwargs: (True, []),
    )
    assert language._interrupt_block(proc, token, {}, done) is True
    assert kills == []
    assert proc.poll() is None


@pytest.mark.skipif(os.name != "posix", reason="Bash startup test uses a POSIX Bash instance")
def test_bash_stop_during_startup_does_not_dereference_none(live_bash):
    """Stopping before start_process assigns a handle must cancel without raising."""
    language = Bash()
    started = threading.Event()
    release = threading.Event()

    def slow_start():
        started.set()
        assert release.wait(5)
        raise RuntimeError("released")

    language.start_process = slow_start
    errors = []

    def consume():
        try:
            list(language.run("echo hi", check_in_interval=0))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=consume)
    thread.start()
    try:
        assert started.wait(2)
        assert language.process is None
        assert language.stop() is False
    finally:
        release.set()
        thread.join(5)
    assert errors == []


def test_ruby_stop_during_startup_does_not_dereference_none():
    """Ruby's stop override must handle a process handle that is still unset."""
    from interpreter.core.terminal.languages.ruby import Ruby

    language = Ruby()
    started = threading.Event()
    release = threading.Event()

    def slow_start():
        started.set()
        assert release.wait(5)
        raise RuntimeError("released")

    language.start_process = slow_start
    errors = []

    def consume():
        try:
            list(language.run("1", check_in_interval=0))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=consume)
    thread.start()
    try:
        assert started.wait(2)
        assert language.process is None
        assert language.stop() is False
    finally:
        release.set()
        thread.join(5)
    assert errors == []


def test_startup_failure_releases_stop_failed_reservation():
    """A failed startup that was never submitted must release its run reservation."""
    from interpreter.core.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )

    language = SubprocessLanguage()
    started = threading.Event()
    release = threading.Event()
    errors = []
    chunks = []

    def slow_start():
        started.set()
        assert release.wait(5)
        raise RuntimeError("startup failed")

    language.start_process = slow_start

    def consume():
        try:
            chunks.extend(language.run("echo hi", check_in_interval=0))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=consume)
    thread.start()
    try:
        assert started.wait(2)
        assert language.stop() is False
        assert language._stop_failed is True
    finally:
        release.set()
        thread.join(5)

    assert errors == []
    assert "startup failed" in "\n".join(
        str(chunk.get("content", "")) for chunk in chunks
    )
    assert language._active_run is False
    assert language._active_run_token is None
    assert language._stop_failed is False
    assert language.execution_needs_stop() is False


def test_windows_console_root_interrupt_refuses_preserved_jobs(monkeypatch):
    """Windows root interrupt must not send a group signal when earlier jobs exist."""
    import interpreter.core.terminal.languages.subprocess_language as sl
    from interpreter.core.terminal.languages.cmd import Cmd
    from interpreter.core.terminal.languages.powershell import PowerShell

    monkeypatch.setattr(sl.os, "name", "nt")
    proc = SimpleNamespace(pid=12345, poll=lambda: None)
    done = threading.Event()
    for language in (object.__new__(Cmd), object.__new__(PowerShell)):
        language._has_any_preserved_descendant = lambda proc, preserve: True
        assert language._interrupt_root_block(proc, object(), {99: 1.0}, done) is False


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_preserves_caller_urg_handler_changes(live_bash):
    """Setting a URG handler in one block survives into later blocks."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run("trap 'echo URG_HANDLER_RAN' URG; echo READY"))
        chunks = list(language.run("kill -URG $$; echo AFTER"))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "URG_HANDLER_RAN" in output
        assert "AFTER" in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="root interrupt test uses POSIX SIGINT")
@pytest.mark.parametrize(
    "language_name,binary,code,after,expected",
    [
        (
            "javascript",
            "node",
            'console.log("READY"); while(true){}',
            'console.log("AFTER_ROOT")',
            "AFTER_ROOT",
        ),
        (
            "perl",
            "perl",
            '$saved = 42; print "READY\\n"; while(1){}',
            'print "$saved AFTER_ROOT\\n"',
            "42 AFTER_ROOT",
        ),
        (
            "r",
            "R",
            'saved <- 42; cat("READY\\n"); while(TRUE){}',
            'cat(saved, "AFTER_ROOT\\n")',
            "42 AFTER_ROOT",
        ),
    ],
)
def test_stop_interrupts_root_owned_repl_loop(
    language_name, binary, code, after, expected
):
    """Stopping a tight loop evaluated in the REPL root must complete."""
    import importlib
    import shutil

    if shutil.which(binary) is None:
        pytest.skip(f"{binary} not installed")
    module = importlib.import_module(
        f"interpreter.core.terminal.languages.{language_name}"
    )
    language = getattr(module, {"javascript": "JavaScript", "perl": "Perl", "r": "R"}[language_name])()
    language.start_process()
    try:
        ready = threading.Event()
        errors = []

        def consume():
            try:
                for chunk in language.run(code, check_in_interval=0):
                    if "READY" in str(chunk.get("content", "")):
                        ready.set()
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=consume)
        thread.start()
        assert ready.wait(5), "root loop never reported readiness"
        assert language.stop() is True
        thread.join(3)
        assert not thread.is_alive()
        assert errors == []
        assert language.done.is_set()

        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in language.run(after, check_in_interval=0)
            if chunk.get("format") == "output"
        )
        assert expected in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="root interrupt test uses POSIX SIGINT")
def test_javascript_stop_with_delayed_reader_preserves_bindings(monkeypatch):
    """A delayed completion reader must not let stop send Node a second SIGINT."""
    import shutil

    if shutil.which("node") is None:
        pytest.skip("node not installed")

    from interpreter.core.terminal.languages.javascript import JavaScript

    language = JavaScript()
    language.start_process()
    try:
        list(language.run('saved = 42; console.log("SAVED")', check_in_interval=0))
        ready = threading.Event()
        delay_active = threading.Event()
        reader_delayed = threading.Event()
        delayed = False
        errors = []
        original_ready = language._stream_ready_for_read

        def delayed_ready(fd, timeout=0.1):
            nonlocal delayed
            if delay_active.is_set() and not delayed:
                delayed = True
                reader_delayed.set()
                time.sleep(0.5)
            return original_ready(fd, timeout=timeout)

        monkeypatch.setattr(language, "_stream_ready_for_read", delayed_ready)

        def consume():
            try:
                for chunk in language.run(
                    'console.log("READY"); while(true){}', check_in_interval=0
                ):
                    if "READY" in str(chunk.get("content", "")):
                        ready.set()
                        delay_active.set()
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=consume)
        thread.start()
        assert ready.wait(5), "Node loop never reported readiness"
        assert reader_delayed.wait(2), "reader never entered delayed read"
        assert language.stop() is True
        thread.join(3)
        assert not thread.is_alive()
        assert errors == []
        assert language.done.is_set()

        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in language.run('console.log("AFTER", saved)', check_in_interval=0)
            if chunk.get("format") == "output"
        )
        assert "AFTER 42" in output
    finally:
        language.terminate()


def test_side_channel_cancelled_initialization_never_calls_provider(monkeypatch):
    """A route load that completes after the deadline starts no provider call."""
    import litellm
    from interpreter.core.llm.utils import side_channel

    calls = []
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_params(*args, **kwargs):
        started.set()
        assert release.wait(2)
        finished.set()
        return {"model": "local/test", "messages": []}

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return iter(())

    monkeypatch.setattr(side_channel, "build_side_channel_params", slow_params)
    monkeypatch.setattr(litellm, "completion", fake_completion)
    with pytest.raises(TimeoutError):
        side_channel.complete_side_channel(_interpreter(), [], timeout=0.05)
    assert started.wait(2), "route initialization never started"
    release.set()
    assert finished.wait(2), "route initialization never completed"
    assert calls == []


def test_check_in_route_system_exit_becomes_wait(monkeypatch):
    """Provider setup calling exit() must not kill the check-in worker."""
    monkeypatch.setattr(
        check_in, "build_check_in_messages", lambda *args, **kwargs: []
    )
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda *args, **kwargs: (_ for _ in ()).throw(SystemExit(1)),
    )
    result = check_in.request_check_in(
        _interpreter(),
        command="echo hi",
        language="bash",
        output_since_last="",
        output_truncated=False,
        elapsed=1.0,
        silent=1.0,
        metrics={},
        check_number=1,
    )
    assert result == {"decision": "wait", "interval": None, "error": "SystemExit"}


def test_completed_run_clears_failed_stop_flag():
    """Confirmed completion releases the session reservation from a failed stop."""
    from interpreter.core.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )
    import threading

    language = SubprocessLanguage()
    language.process = SimpleNamespace(pid=1001, poll=lambda: None)
    language._active_run = True
    token = object()
    language._active_run_token = token
    language._active_block_baseline = {}
    language._interrupt_block = lambda *args: False
    language.done = threading.Event()

    assert language.stop() is False
    assert language._stop_failed is True
    language.done.set()

    assert language.stop() is True
    assert language._stop_failed is False
    assert language.execution_needs_stop(token) is False


def test_successful_stop_retry_clears_failed_stop_flag():
    """A later stop that confirms completion clears the stale failure flag."""
    from interpreter.core.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )
    import threading

    language = SubprocessLanguage()
    language.process = SimpleNamespace(pid=1002, poll=lambda: None)
    language._active_run = True
    token = object()
    language._active_run_token = token
    language._active_block_baseline = {}
    language.done = threading.Event()
    attempts = []

    def interrupt(*args):
        attempts.append(True)
        if len(attempts) == 1:
            return False
        language.done.set()
        return True

    language._interrupt_block = interrupt
    assert language.stop() is False
    assert language._stop_failed is True
    assert language.stop() is True
    assert language._stop_failed is False


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_errexit_failed_condition_keeps_session(live_bash):
    """A failing condition at the end of a block must still emit completion."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run("set -e; false && echo SKIPPED"))
        chunks = list(language.run("echo STILL_ALIVE"))
        assert any(
            isinstance(chunk.get("content"), str)
            and "STILL_ALIVE" in chunk["content"]
            for chunk in chunks
        )
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_successor_check_in_does_not_include_earlier_unread_backlog(
    fast_check_in, monkeypatch, live_bash
):
    """A new opted-in block must not send a replaced block's queued output."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision><interval>0</interval></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        old = language.run("printf 'OLD_BACKLOG\\n%.0s' {1..8}")
        next(old)
        assert language.done.wait(2)
        language.check_in_interval = 0.1
        list(language.run("echo NEW_BLOCK; sleep 0.35"))
        old_chunks = list(old)
    finally:
        language.terminate()
    assert captured, "successor check-in was never requested"
    marker = "New output since the previous check-in:\n"
    new_outputs = []
    for messages in captured:
        prompt = "\n".join(
            str(message.get("content", "")) for message in messages
        )
        assert marker in prompt
        new_outputs.append(prompt.split(marker, 1)[1])
    assert any("NEW_BLOCK" in section for section in new_outputs)
    assert not any("OLD_BACKLOG" in section for section in new_outputs)
    assert not any(
        "NEW_BLOCK" in str(chunk.get("content", "")) for chunk in old_chunks
    )


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_successor_check_in_excludes_earlier_background_job_output(
    fast_check_in, monkeypatch, live_bash
):
    """A previous opted-out job's late output must not leak into a successor check-in."""
    captured = []

    def fake_side_channel(interpreter, messages):
        captured.append(messages)
        return "<check_in><decision>wait</decision></check_in>"

    monkeypatch.setattr(check_in, "complete_side_channel", fake_side_channel)
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(
            language.run(
                "(sleep 1.0; echo EARLIER_JOB_OUTPUT) & echo FIRST_READY"
            )
        )
        language.check_in_interval = 0.1
        chunks = list(language.run("echo CURRENT_OUTPUT; sleep 1.6"))
    finally:
        language.terminate()
    prompt = "\n".join(
        str(message.get("content", ""))
        for messages in captured
        for message in messages
    )
    output = "\n".join(
        str(chunk.get("content", ""))
        for chunk in chunks
        if chunk.get("format") == "output"
    )
    assert captured
    assert "EARLIER_JOB_OUTPUT" in output
    assert "EARLIER_JOB_OUTPUT" not in prompt


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_early_return_still_emits_completion(live_bash):
    """A sourced payload that returns before its suffix still completes once."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        chunks = list(
            language.run("saved=KEEP\necho BEFORE\nreturn 7\necho SKIPPED")
        )
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "BEFORE" in output
        assert "SKIPPED" not in output
        assert language._last_exit_status == 7
        following = list(language.run("echo $saved"))
        following_output = "\n".join(
            str(chunk.get("content"))
            for chunk in following
            if chunk.get("format") == "output"
        )
        assert "KEEP" in following_output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_completed_block_ignores_late_abort_signal(live_bash):
    """A stop signal after completion must not run a restored default disposition."""
    import interpreter.core.terminal.languages.bash as bash_module

    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run("saved=ALIVE; echo READY"))
        os.kill(language.process.pid, bash_module._ABORT_SIGNAL)
        time.sleep(0.1)
        assert language.process.poll() is None
        chunks = list(language.run("echo $saved"))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "ALIVE" in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_interrupt_waits_for_wrapper_handler_ready(monkeypatch):
    """A stop during wrapper startup must wait until the new abort trap is installed."""
    import interpreter.core.terminal.languages.bash as bash_module

    language = Bash()
    language._control_channel_active = True
    token = object()
    proc = SimpleNamespace(pid=12345, poll=lambda: None)
    language.process = proc
    language._active_run = True
    language._active_run_token = token
    language._control_handler_ready_token = token
    language._control_handler_ready.clear()
    done = threading.Event()
    waiting = threading.Event()
    original_wait = done.wait

    def wait(*args, **kwargs):
        waiting.set()
        return original_wait(*args, **kwargs)

    done.wait = wait
    kills = []

    def fake_kill(pid, sig):
        kills.append((pid, sig))
        done.set()

    monkeypatch.setattr(bash_module.os, "kill", fake_kill)
    results = []
    stopper = threading.Thread(
        target=lambda: results.append(
            language._interrupt_block(proc, token, {}, done)
        )
    )
    stopper.start()
    try:
        assert waiting.wait(2), "stopper never reached the readiness wait"
        assert kills == []
        assert language._handle_control_record(b"ready") is False
        stopper.join(2)
    finally:
        language._control_handler_ready.set()
        stopper.join(2)

    assert results == [True]
    assert kills == [(12345, bash_module._ABORT_SIGNAL)]


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_interrupt_rechecks_completion_under_state_lock(monkeypatch):
    """Completion published while stop waits for the lock must suppress the signal."""
    import interpreter.core.terminal.languages.bash as bash_module

    language = Bash()
    token = object()
    proc = SimpleNamespace(pid=12345, poll=lambda: None)
    language.process = proc
    language._active_run = True
    language._active_run_token = token
    language._control_channel_active = True
    language._control_handler_ready_token = token
    language._control_handler_ready.set()
    done = threading.Event()
    lock_held = threading.Event()
    attempted = threading.Event()
    release = threading.Event()
    kills = []
    monkeypatch.setattr(bash_module.os, "kill", lambda *args: kills.append(args))

    def hold_lock():
        with language._state_lock:
            lock_held.set()
            assert release.wait(2)
            done.set()

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert lock_held.wait(2)

    real_lock = language._state_lock

    class TrackingLock:
        def __enter__(self):
            attempted.set()
            real_lock.__enter__()
            return self

        def __exit__(self, *args):
            return real_lock.__exit__(*args)

    language._state_lock = TrackingLock()
    results = []
    stopper = threading.Thread(
        target=lambda: results.append(
            language._interrupt_block(proc, token, {}, done)
        )
    )
    stopper.start()
    try:
        assert attempted.wait(2), "stopper never attempted the state lock"
        release.set()
        holder.join(2)
        stopper.join(2)
    finally:
        language._state_lock = real_lock

    assert results == [True]
    assert kills == []


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_interrupt_skips_descendant_cleanup_after_completion(
    monkeypatch,
):
    """Completion published after the shell signal must prevent killing leftover jobs."""
    import interpreter.core.terminal.languages.bash as bash_module

    language = Bash()
    language._control_channel_active = True
    token = object()
    language._control_handler_ready_token = token
    language._control_handler_ready.set()
    proc = SimpleNamespace(pid=12345, poll=lambda: None)
    language.process = proc
    language._active_run = True
    language._active_run_token = token
    done = threading.Event()
    monkeypatch.setattr(
        bash_module.os,
        "kill",
        lambda pid, sig: done.set(),
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("completed block's descendants must not be signaled")

    monkeypatch.setattr(psutil, "Process", fail_if_called)
    assert language._interrupt_block(proc, token, {}, done) is True


def test_stale_run_does_not_clear_completion_or_write_after_transfer():
    """A displaced run must not clear the successor's done event or write code."""
    from interpreter.core.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )

    language = SubprocessLanguage()
    language.process = SimpleNamespace(poll=lambda: None, pid=12345)
    language.preprocess_code = lambda code: code
    writes = []
    language.write_block_to_stdin = writes.append
    first = object()
    second = object()
    assert language._claim_run_ownership(first) is True

    def transfer_after_owner_captured():
        language.done.set()
        assert language._claim_run_ownership(second) is True
        return {}

    language._snapshot_descendants = transfer_after_owner_captured
    stale = language._run("old code")

    chunks = list(stale)

    assert chunks == []
    assert language.done.is_set()
    assert writes == []


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_completed_stream_keeps_its_queued_results(live_bash):
    """A suspended completed stream still delivers its own queued output."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        old = language.run("printf 'OLD-FIRST\\nOLD-SECOND\\n'")
        while True:
            chunk = next(old)
            if (
                isinstance(chunk.get("content"), str)
                and "OLD-FIRST" in chunk["content"]
            ):
                break
        assert language.done.wait(2)
        new_chunks = list(language.run("echo NEW-LINE"))
        old_chunks = list(old)
        old_output = "\n".join(
            str(chunk.get("content", "")) for chunk in old_chunks
        )
        new_output = "\n".join(
            str(chunk.get("content", "")) for chunk in new_chunks
        )
        assert "OLD-SECOND" in old_output
        assert "NEW-LINE" in new_output
        assert "NEW-LINE" not in old_output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_completed_stream_keeps_status_line_after_successor_claims(
    live_bash, tmp_path
):
    """A displaced stream still reports its own exit code and working directory."""
    old_dir = tmp_path / "old-dir"
    new_dir = tmp_path / "new-dir"
    old_dir.mkdir()
    new_dir.mkdir()
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        old = language.run(
            f"cd {shlex.quote(str(old_dir))}; echo OLD-LINE; (exit 7)"
        )
        next(old)
        assert language.done.wait(2)
        new_chunks = list(
            language.run(f"cd {shlex.quote(str(new_dir))}; echo NEW-LINE")
        )
        old_chunks = list(old)
    finally:
        language.terminate()
    old_state = "\n".join(
        str(chunk.get("content", ""))
        for chunk in old_chunks
        if chunk.get("state_line")
    )
    new_state = "\n".join(
        str(chunk.get("content", ""))
        for chunk in new_chunks
        if chunk.get("state_line")
    )
    assert "Exit code: 7" in old_state
    assert str(old_dir) in old_state
    assert str(new_dir) not in old_state
    assert str(new_dir) in new_state


def test_dequeued_output_survives_ownership_transfer():
    """A chunk removed before a successor claims the session is still delivered."""
    from interpreter.core.terminal.languages.subprocess_language import (
        SubprocessLanguage,
    )

    language = SubprocessLanguage()
    language.process = SimpleNamespace(poll=lambda: None, pid=12345)
    language.preprocess_code = lambda code: code
    language.write_block_to_stdin = lambda code: None
    language._snapshot_descendants = lambda: {}
    first = object()
    second = object()
    assert language._claim_run_ownership(first) is True
    language.done.clear()
    language.output_queue.put(
        {"type": "console", "format": "output", "content": "FIRST"}
    )
    language.output_queue.put(
        {"type": "console", "format": "output", "content": "SECOND"}
    )
    original_get_nowait = language.output_queue.get_nowait
    transferred = []

    def transfer_after_dequeue():
        item = original_get_nowait()
        if item is not None and not transferred:
            transferred.append(item)
            language.done.set()
            assert language._claim_run_ownership(second) is True
            language.output_queue.put(
                {"type": "console", "format": "output", "content": "NEW-RUN"}
            )
        return item

    language.output_queue.get_nowait = transfer_after_dequeue

    chunks = list(language._run("old code"))
    contents = [chunk.get("content") for chunk in chunks]

    assert contents == ["FIRST", "SECOND"]
    assert "NEW-RUN" not in contents


class _MetricProcess:
    """Minimal psutil.Process stand-in for process-tree metric tests."""

    def __init__(
        self,
        pid,
        create_time,
        cpu_seconds,
        *,
        rss=0,
        read_bytes=0,
        write_bytes=0,
        ppid=None,
        children=(),
    ):
        self.pid = pid
        self._create_time = create_time
        self._cpu_seconds = cpu_seconds
        self._rss = rss
        self._read_bytes = read_bytes
        self._write_bytes = write_bytes
        self._ppid = ppid
        self._children = list(children)

    def create_time(self):
        return self._create_time

    def cpu_times(self):
        return SimpleNamespace(user=self._cpu_seconds, system=0.0)

    def memory_info(self):
        return SimpleNamespace(rss=self._rss)

    def io_counters(self):
        return SimpleNamespace(
            read_bytes=self._read_bytes, write_bytes=self._write_bytes
        )

    def children(self, recursive=True):
        result = list(self._children)
        if recursive:
            for child in self._children:
                result.extend(child.children(recursive=True))
        return result

    def ppid(self):
        return self._ppid

    def parent(self):
        return None


def test_process_metrics_exclude_protected_baseline_subtrees(monkeypatch):
    """Earlier background jobs and their descendants do not skew metrics."""
    root = _MetricProcess(
        100, 1.0, 0.1, rss=100, read_bytes=1, write_bytes=2
    )
    background = _MetricProcess(
        10, 50.0, 4.0, rss=10, read_bytes=5, write_bytes=5, ppid=100
    )
    background_child = _MetricProcess(
        11, 51.0, 2.0, rss=20, read_bytes=6, write_bytes=6, ppid=10
    )
    current = _MetricProcess(
        20, 100.0, 1.0, rss=30, read_bytes=7, write_bytes=8, ppid=100
    )
    current_child = _MetricProcess(
        21, 101.0, 0.5, rss=40, read_bytes=9, write_bytes=10, ppid=20
    )
    background._children = [background_child]
    current._children = [current_child]
    root._children = [background, current]
    monkeypatch.setattr(psutil, "Process", lambda pid: root)

    metrics, state = check_in.collect_process_tree_metrics(
        100, protected={10: 50.0}
    )

    assert metrics["process_count"] == 3
    assert metrics["rss_bytes"] == 170
    assert metrics["io_read_bytes"] == 17
    assert metrics["io_write_bytes"] == 20
    assert state["total_cpu"] == pytest.approx(1.6)
    assert set(state["cpu_by_process"]) == {
        (100, 1.0),
        (20, 100.0),
        (21, 101.0),
    }


def test_process_metrics_keep_exited_cpu_across_pid_reuse(monkeypatch):
    """A reused PID adds a new identity instead of masking its CPU work."""
    times = iter([100.0, 101.0])
    monkeypatch.setattr(check_in.time, "monotonic", lambda: next(times))

    first_child = _MetricProcess(20, 100.0, 5.0, ppid=100)
    first_root = _MetricProcess(100, 1.0, 0.0)
    first_root._children = [first_child]
    monkeypatch.setattr(psutil, "Process", lambda pid: first_root)
    _metrics, first_state = check_in.collect_process_tree_metrics(100)

    second_child = _MetricProcess(20, 200.0, 1.0, ppid=100)
    second_root = _MetricProcess(100, 1.0, 0.0)
    second_root._children = [second_child]
    monkeypatch.setattr(psutil, "Process", lambda pid: second_root)
    metrics, second_state = check_in.collect_process_tree_metrics(
        100, first_state
    )

    assert second_state["total_cpu"] == pytest.approx(6.0)
    assert metrics["cpu_percent"] == pytest.approx(100.0)
    assert set(second_state["cpu_by_process"]) == {
        (100, 1.0),
        (20, 100.0),
        (20, 200.0),
    }


@pytest.mark.parametrize("failure_mode", ["import", "enumeration"])
def test_process_metrics_preserve_sampling_window_on_failure(
    monkeypatch, failure_mode
):
    """Failed metric samples keep the last successful baseline and timestamp."""
    import sys

    times = iter([10.0, 20.0, 30.0])
    monkeypatch.setattr(check_in.time, "monotonic", lambda: next(times))
    first = _MetricProcess(100, 1.0, 5.0)
    monkeypatch.setattr(psutil, "Process", lambda pid: first)
    _metrics, state = check_in.collect_process_tree_metrics(100)
    assert state["time"] == 10.0
    assert state["total_cpu"] == pytest.approx(5.0)

    with monkeypatch.context() as context:
        if failure_mode == "import":
            context.setitem(sys.modules, "psutil", None)
        else:
            context.setattr(
                psutil,
                "Process",
                lambda pid: (_ for _ in ()).throw(RuntimeError("failed")),
            )
        metrics, failed_state = check_in.collect_process_tree_metrics(100, state)

    assert metrics["available"] is False
    assert failed_state["time"] == 10.0
    assert failed_state["total_cpu"] == pytest.approx(5.0)

    final = _MetricProcess(100, 1.0, 15.0)
    monkeypatch.setattr(psutil, "Process", lambda pid: final)
    metrics, final_state = check_in.collect_process_tree_metrics(100, failed_state)
    assert metrics["cpu_percent"] == pytest.approx(50.0)
    assert final_state["time"] == 30.0


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_custom_abort_trap_is_restored_between_blocks(live_bash):
    """A caller's own abort-signal handler applies while the shell is idle."""
    import interpreter.core.terminal.languages.bash as bash_module

    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(
            language.run(
                f"trap 'echo GOT_ABORT' {bash_module._ABORT_SIGNAL_NAME}; echo READY"
            )
        )
        os.kill(language.process.pid, bash_module._ABORT_SIGNAL)
        time.sleep(0.2)
        assert language.process.poll() is None
        chunks = list(language.run("echo AFTER"))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "GOT_ABORT" in output
        assert "AFTER" in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_allexport_does_not_export_internal_payload(live_bash):
    """A caller's set -a must not turn the large wrapper payload into child env."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run("set -a"))
        huge_comment = "#" * 140000
        chunks = list(
            language.run(
                huge_comment
                + "\nenv | grep -q '^__oi_payload=' && echo LEAKED || echo CLEAN\n"
                + "/bin/true\necho AFTER\n"
                + "case $- in *a*) echo ALLEXPORT_ON;; *) echo ALLEXPORT_OFF;; esac"
            )
        )
    finally:
        language.terminate()
    output = "\n".join(
        str(chunk.get("content", ""))
        for chunk in chunks
        if chunk.get("format") == "output"
    )
    assert "LEAKED" not in output
    assert "Argument list too long" not in output
    assert "CLEAN" in output
    assert "AFTER" in output
    assert "ALLEXPORT_ON" in output


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_trap_snapshot_ignores_inherited_debug_hook_output(live_bash):
    """Function tracing must not let DEBUG output corrupt saved trap definitions."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(
            language.run(
                "set -eT; saved=KEEP; trap 'echo TRACE' DEBUG; echo READY"
            )
        )
        chunks = list(language.run("echo VALUE=$saved"))
        assert language.process.poll() is None
        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "VALUE=KEEP" in output
        following = list(language.run("echo STILL_ALIVE"))
        following_output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in following
            if chunk.get("format") == "output"
        )
        assert "STILL_ALIVE" in following_output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_completed_block_with_errexit_survives_late_abort_signal(live_bash):
    """A late abort at top level must not fail a return builtin under set -e."""
    import interpreter.core.terminal.languages.bash as bash_module

    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run("set -e; saved=ALIVE; echo READY"))
        os.kill(language.process.pid, bash_module._ABORT_SIGNAL)
        time.sleep(0.1)
        assert language.process.poll() is None
        chunks = list(language.run("echo $saved"))
        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "ALIVE" in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_payload_uses_unused_descriptor(live_bash, tmp_path):
    """The internal payload descriptor must not overwrite a caller descriptor."""
    destination = tmp_path / "fd199.txt"
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run(f"exec 199>{shlex.quote(str(destination))}"))
        chunks = list(language.run("echo OK >&199"))
        assert destination.read_text() == "OK\n"
        assert all(
            "Bad file descriptor" not in str(chunk.get("content", ""))
            for chunk in chunks
        )
    finally:
        language.terminate()


def test_route_snapshot_uses_one_settings_state_during_update(monkeypatch):
    """An update cannot change route fields while the settings snapshot is built."""
    from interpreter.core.llm.utils import side_channel

    llm = SimpleNamespace(
        model="local/test",
        sanitize_secrets="auto",
        _is_loaded=True,
        api_key=None,
        api_base=None,
        _route_lock=threading.RLock(),
    )
    interpreter = SimpleNamespace(
        messages=[], llm=llm, conversation_id="conversation-1"
    )
    entered = threading.Event()
    release = threading.Event()
    updated = threading.Event()
    original_copy = side_channel._copy_llm_settings

    def slow_copy(obj):
        entered.set()
        assert release.wait(2)
        return original_copy(obj)

    monkeypatch.setattr(side_channel, "_copy_llm_settings", slow_copy)
    route = {}

    def take_snapshot():
        route.update(side_channel.snapshot_side_channel_route(interpreter))

    def update_settings():
        with llm._route_lock:
            llm.model = "openai/gpt-4"
            llm.sanitize_secrets = "auto"
        updated.set()

    snapshot_thread = threading.Thread(target=take_snapshot)
    update_thread = threading.Thread(target=update_settings)
    snapshot_thread.start()
    try:
        assert entered.wait(2)
        update_thread.start()
        time.sleep(0.05)
        assert not updated.is_set(), "settings update escaped the route snapshot lock"
        release.set()
        snapshot_thread.join(2)
        update_thread.join(2)
    finally:
        release.set()
        snapshot_thread.join(2)
        update_thread.join(2)
    assert route["model"] == "local/test"
    assert route["sanitize_model"] == "local/test"


@pytest.mark.parametrize(
    "send_model,sanitize_setting,expected_present",
    [
        ("local/test", "auto", True),
        ("openai/gpt-4o", "off", True),
        ("openai/gpt-4o", "auto", False),
    ],
)
def test_check_in_filters_output_not_classified_under_sanitizing_route(
    monkeypatch, send_model, sanitize_setting, expected_present
):
    """A route switch to sanitization omits raw local lines whose prefix may be gone."""
    import litellm

    seen = {}

    def fake_completion(**params):
        seen.update(params)
        return [{"choices": [{"delta": {"content": "wait"}}]}]

    secret_line = "APP_CLIENT_ID=example-private-client\n"
    llm = SimpleNamespace(
        model="local/test",
        sanitize_secrets="auto",
        _is_loaded=True,
        api_key=None,
        api_base=None,
        api_version=None,
        extra_headers=None,
        _dashscope_wire_model=None,
        _is_opencode_go=False,
    )
    interpreter = SimpleNamespace(
        messages=[], llm=llm, conversation_id="conversation-2"
    )
    captured, classified_sanitizing = check_in.redact_check_in_output(
        interpreter, secret_line
    )
    assert captured == secret_line
    assert classified_sanitizing is False
    llm.model = send_model
    llm.sanitize_secrets = sanitize_setting
    monkeypatch.setattr(litellm, "completion", fake_completion)
    result = check_in.request_check_in(
        interpreter,
        command="echo hi",
        language="bash",
        output_since_last=captured,
        output_since_last_classifications=[(captured, classified_sanitizing)],
        output_truncated=False,
        elapsed=10,
        silent=5,
        metrics={},
        check_number=1,
    )
    assert result["decision"] == "wait"
    content = seen["messages"][1]["content"]
    assert ("example-private-client" in content) is expected_present


def test_route_snapshot_preserves_public_model_from_real_llm():
    """A real Llm stores model in _model; the route snapshot must expose model."""
    from interpreter.core.llm.llm import Llm
    from interpreter.core.llm.utils import side_channel

    llm = Llm(
        SimpleNamespace(
            toolbox=SimpleNamespace(vision=SimpleNamespace(query=None))
        )
    )
    llm._is_loaded = True
    llm.model = "openai/gpt-4o-mini"
    interpreter = SimpleNamespace(messages=[], llm=llm, conversation_id="conv")
    route = side_channel.snapshot_side_channel_route(interpreter)
    assert route["model"] == "openai/gpt-4o-mini"
    assert route["sanitize_model"] == "openai/gpt-4o-mini"

    llm.model = "opencode_go/glm-5"
    llm._is_opencode_go = True
    llm._is_loaded = True
    route = side_channel.snapshot_side_channel_route(interpreter)
    assert route["model"] == "glm-5"
    assert route["sanitize_model"] == "opencode_go/glm-5"


def test_terminal_delayed_rejection_does_not_override_newer_execution():
    """A rejected stream must not restore an older token over a newer command."""

    class FakeLanguage:
        name = "fake"

        def __init__(self):
            self.owner = None
            self.tokens = {}
            self.rejection_calls = {}
            self.stopped = []

        def run(self, code, execution_token=None):
            self.tokens[code] = execution_token
            if code == "B":
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "refused",
                }
                return
            self.owner = execution_token
            try:
                yield {"type": "console", "format": "output", "content": code}
            finally:
                if self.owner is execution_token:
                    self.owner = None

        def take_rejected_execution(self, run_token=None):
            count = self.rejection_calls.get(run_token, 0) + 1
            self.rejection_calls[run_token] = count
            return run_token is self.tokens.get("B") and count >= 2

        def stop(self, run_token=None):
            self.stopped.append(run_token)

    terminal = Terminal(_interpreter())
    language = FakeLanguage()
    terminal._active_languages["fake"] = language
    owner = terminal._streaming_run("fake", "A")
    next(owner)
    rejected = terminal._streaming_run("fake", "B")
    next(rejected)
    newer = terminal._streaming_run("fake", "C")
    next(newer)
    newer_token = language.tokens["C"]

    rejected.close()
    newer.close()

    assert newer_token in language.stopped


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_source_builtin_survives_caller_source_function_and_alias(live_bash):
    """The wrapper must resolve source without callers' functions or aliases."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        chunks = list(
            language.run(
                "source() { echo FUNCTION_HIJACK; }; echo DEFINED_FUNCTION"
            )
        )
        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "DEFINED_FUNCTION" in output

        chunks = list(language.run("echo AFTER_FUNCTION=kept"))
        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "AFTER_FUNCTION=kept" in output
        assert "FUNCTION_HIJACK" not in output

        chunks = list(
            language.run(
                "shopt -s expand_aliases\n"
                "alias source='echo ALIAS_HIJACK'\n"
                "echo DEFINED_ALIAS"
            )
        )
        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "DEFINED_ALIAS" in output

        chunks = list(language.run("echo AFTER_ALIAS=kept"))
        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "AFTER_ALIAS=kept" in output
        assert "ALIAS_HIJACK" not in output
    finally:
        language.terminate()


def test_bash_control_wrapper_uses_portable_payload_descriptor():
    """The wrapper must not require Bash 4.1-only {name} fd allocation."""
    script = Bash()._control_block_script("echo OK\n")
    assert "{__oi_payload_fd}" not in script
    assert "__oi_payload_fd" in script
    assert "command source /dev/fd/" in script


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
@pytest.mark.parametrize(
    "setup,after,expected",
    [
        ("set +B", "echo BRACE_OFF_OK", "BRACE_OFF_OK"),
        ("set -o posix", "echo POSIX_OK", "POSIX_OK"),
        ("enable -n builtin", "echo BUILTIN_DISABLED_OK", "BUILTIN_DISABLED_OK"),
    ],
)
def test_bash_control_wrapper_survives_caller_shell_modes(
    live_bash, setup, after, expected
):
    """The wrapper must keep working after brace expansion, POSIX, or builtin settings change."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run(f"{setup}; echo PREPARED"))
        chunks = list(language.run(after))
        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert expected in output
        assert "no free payload descriptor" not in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_direct_malformed_recipient_output_does_not_abort(live_bash):
    """Malformed recipient frames are plain output for direct language callers."""
    language = Bash()
    language.check_in_interval = 0
    try:
        chunks = list(
            language.run(
                "printf '@@@RECIPIENT:user@@@END\\n'; echo AFTER",
                check_in_interval=0,
            )
        )
        output = "\n".join(
            str(chunk.get("content", ""))
            for chunk in chunks
            if chunk.get("format") == "output"
        )
        assert "AFTER" in output
    finally:
        language.terminate()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_payload_descriptor_can_be_reused_by_user_code(live_bash, tmp_path):
    """The wrapper must close its internal descriptor before user code reuses it."""
    destination = tmp_path / "fd11.txt"
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(
            language.run(
                f"exec 11>{shlex.quote(str(destination))}; echo FIRST >&11"
            )
        )
        list(language.run("echo SECOND >&11"))
        assert destination.read_text() == "FIRST\nSECOND\n"
    finally:
        language.terminate()


def test_bash_payload_preserves_low_caller_descriptor(live_bash, tmp_path):
    """The free-fd scan must not overwrite a caller-opened low descriptor."""
    destination = tmp_path / "fd20.txt"
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    try:
        list(language.run(f"exec 20>{shlex.quote(str(destination))}"))
        chunks = list(language.run("echo LOW >&20"))
        assert destination.read_text() == "LOW\n"
        assert all(
            "Bad file descriptor" not in str(chunk.get("content", ""))
            for chunk in chunks
        )
    finally:
        language.terminate()


def test_bash_terminate_joins_monitor_without_holding_state_lock():
    """Bash.terminate must release _state_lock before joining the monitor."""
    language = Bash()
    stop_event = threading.Event()
    monitor_done = threading.Event()
    monitor_acquired_lock = threading.Event()

    def monitor():
        stop_event.wait(1)
        with language._state_lock:
            monitor_done.set()

    thread = threading.Thread(target=monitor, daemon=True)
    language._control_channel_active = True
    language._monitor_stop = stop_event
    language.stream_threads = [thread]
    thread.start()

    def probe_lock():
        if language._state_lock.acquire(timeout=0.2):
            language._state_lock.release()
            monitor_acquired_lock.set()

    caller = threading.Thread(
        target=lambda: (language.terminate(), probe_lock()), daemon=True
    )
    caller.start()
    caller.join(1)
    assert not caller.is_alive()
    assert monitor_done.is_set()
    assert monitor_acquired_lock.is_set()
    thread.join(1)
    assert not thread.is_alive()


@pytest.mark.skipif(os.name != "posix", reason="Bash check-ins require the POSIX control channel")
def test_bash_dead_process_cleanup_releases_state_lock_before_terminate(live_bash):
    """Dead-process cleanup must not hold _state_lock while joining monitor."""
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0
    original_terminate = language.terminate
    lock_available = []

    def probing_terminate(*args, **kwargs):
        acquired = []

        def probe():
            ok = language._state_lock.acquire(timeout=0.2)
            acquired.append(ok)
            if ok:
                language._state_lock.release()

        thread = threading.Thread(target=probe, daemon=True)
        thread.start()
        thread.join()
        lock_available.append(acquired[0] if acquired else False)
        return original_terminate(*args, **kwargs)

    language.terminate = probing_terminate
    try:
        list(language.run("echo BYE; exit 7"))
        assert lock_available
        assert all(lock_available)
    finally:
        language.terminate = original_terminate
        original_terminate()



@pytest.mark.parametrize("cygwin_signaled", [True, False])
def test_perl_root_interrupt_uses_cygwin_signal_when_present(
    monkeypatch, cygwin_signaled
):
    """Windows Perl interrupts Cygwin processes via Cygwin signals, not console events."""
    import interpreter.core.terminal.languages.perl as perl_module
    import interpreter.core.terminal.languages.subprocess_language as sl
    from interpreter.core.terminal.languages.perl import Perl

    monkeypatch.setattr(perl_module.os, "name", "nt")
    monkeypatch.setattr(sl.signal, "CTRL_BREAK_EVENT", 9999, raising=False)
    calls = []

    def fake_cygwin_signal(winpid, signal_name):
        calls.append(("cygwin", winpid, signal_name))
        return cygwin_signaled

    def fake_console_signal(sig):
        calls.append(("console", sig))

    monkeypatch.setattr(
        Perl,
        "_signal_cygwin_process",
        staticmethod(fake_cygwin_signal),
    )
    proc = SimpleNamespace(pid=4321, send_signal=fake_console_signal)
    object.__new__(Perl)._send_root_interrupt(proc)
    if cygwin_signaled:
        assert calls == [("cygwin", 4321, "INT")]
    else:
        assert calls == [("cygwin", 4321, "INT"), ("console", 9999)]
