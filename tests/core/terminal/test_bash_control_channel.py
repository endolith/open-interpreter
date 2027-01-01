"""Tests for Bash's out-of-band block-status channel (#279).

Bash reports block completion, exit status, and cwd over an inherited descriptor
instead of echoing sentinel strings into stdout. These tests drive a live Bash:
they pin that the live path really uses the channel, that marker-like command
output is never interpreted as protocol, and that the separate pipes still do
not lose or split output at the block boundary.
"""

import os
import shlex
import sys
import time

import pytest

from interpreter.core.terminal.languages.bash import Bash
from tests.helpers import require_bash_compatible_shell


@pytest.fixture
def bash():
    """A live bash REPL, terminated even if a test fails."""
    require_bash_compatible_shell()
    if os.name != "posix":
        pytest.skip("Bash control descriptor is POSIX-only")
    language = Bash()
    language.start_process()
    try:
        yield language
    finally:
        language.terminate()


def _output(chunks):
    """Command output only, excluding OI's state line and active-line events."""
    return "".join(
        chunk["content"]
        for chunk in chunks
        if chunk.get("format") == "output"
        and not chunk.get("content", "").startswith(("[Shell state:", "[Exit code:"))
    )


def test_live_preprocess_uses_the_control_descriptor_without_markers(bash):
    """A started POSIX Bash injects no block-end, cwd, or exit marker strings."""
    assert bash._control_channel_active is True
    code = bash.preprocess_code("printf hi")
    assert "##end_of_execution##" not in code
    assert "##oi_cwd##" not in code
    assert "##oi_exit" not in code
    assert f">&{bash._control_fd}" in code


def test_marker_like_output_passes_through_untouched(bash):
    """Program output containing the old sentinels is ordinary output on this path."""
    chunks = list(
        bash.run(
            "printf '##oi_cwd##/fake\\n##oi_exit:7##\\n##end_of_execution##\\n'"
        )
    )

    out = _output(chunks)
    assert "##oi_cwd##/fake" in out
    assert "##oi_exit:7##" in out
    assert "##end_of_execution##" in out
    assert bash._last_exit_status == 0


def test_control_channel_preserves_a_partial_marker_like_line(bash):
    """A newline-less final line is flushed intact instead of being parsed as a marker."""
    out = _output(list(bash.run("printf 'no newline ##oi_cwd##'")))

    assert out == "no newline ##oi_cwd##"


def test_large_newline_less_output_drains_before_the_block_ends(bash):
    """The control event cannot race ahead of bytes still sitting in stdout."""
    chunks = list(bash.run("printf 'x%.0s' {1..100000}"))

    assert _output(chunks) == "x" * 100000
    assert bash._last_exit_status == 0


def test_stderr_without_a_newline_is_flushed_at_block_end(bash):
    """The control channel also handles a partial final line on stderr."""
    out = _output(list(bash.run("printf 'err' >&2")))

    assert out == "err"


def test_control_record_updates_cwd_and_exit_status(bash, tmp_path):
    """The descriptor carries the real working directory and status after a block."""
    target = tmp_path.as_posix()
    list(bash.run(f'cd "{target}" && false'))

    assert os.path.realpath(bash.cwd) == os.path.realpath(target)
    assert bash._last_exit_status == 1


def test_exit_still_reports_death_before_a_control_record(bash):
    """`exit` closes the descriptor, so run() still reports the dead shell."""
    out = _output(list(bash.run("echo before\nexit 3\necho after")))

    assert "before" in out
    assert "exited with code 3" in out
    assert "after\n" not in out


def test_non_posix_prepare_keeps_the_marker_fallback(monkeypatch):
    """Off POSIX there is no pass_fds channel, so preprocess keeps the old markers."""
    import interpreter.core.terminal.languages.bash as bash_module

    monkeypatch.setattr(bash_module.os, "name", "nt")
    language = Bash()
    popen_kwargs = {}
    language._prepare_popen({}, popen_kwargs)

    assert language._control_channel_active is False
    assert "pass_fds" not in popen_kwargs
    assert "##end_of_execution##" in language.preprocess_code("echo hi")


def test_control_descriptor_avoids_low_application_descriptors(bash):
    """A script using fd 4 cannot overwrite Bash's reserved control writer."""
    assert bash._control_fd >= 200
    out = _output(list(bash.run("exec 4>/dev/null; echo still-completes")))
    assert out == "still-completes\n"


def test_builtin_printf_survives_a_user_printf_function(bash):
    """A user-defined printf function cannot suppress the completion record."""
    out = _output(list(bash.run("printf() { :; }\necho after-function")))
    assert out == "after-function\n"
    assert bash._last_exit_status == 0


def test_descriptor_is_rebound_when_a_process_restart_changes_it(bash):
    """Retry preprocessing uses the replacement shell's current control fd."""
    language = Bash()
    language._control_channel_active = True
    language._control_fd = 123
    code = language.preprocess_code("echo retry")
    assert f">&{language._control_fd}" in code
    popen_kwargs = {}
    language._prepare_popen({}, popen_kwargs)
    try:
        language._finish_popen_setup()
        replacement_fd = language._control_fd
        assert replacement_fd != 123
        rebound = language._rebind_processed_code(code)
    finally:
        language._cleanup_popen_setup()
    assert f">&{replacement_fd}" in rebound
    assert f">&123" not in rebound


def test_prepare_falls_back_to_marker_channel_when_fd_reservation_fails(
    monkeypatch, bash
):
    """A low descriptor limit uses the marker channel instead of failing to start."""
    import fcntl

    import interpreter.core.terminal.languages.bash as bash_module

    def fail(*args, **kwargs):
        raise OSError("descriptor limit")

    monkeypatch.setattr(fcntl, "fcntl", fail)
    language = Bash()
    popen_kwargs = {}
    language._prepare_popen({}, popen_kwargs)

    assert language._control_channel_active is False
    assert language.binary_stdio is False
    assert "pass_fds" not in popen_kwargs
    assert "##end_of_execution##" in language.preprocess_code("echo hi")


def test_terminate_marker_fallback_does_not_join_live_readers(monkeypatch):
    """Terminating a marker-fallback shell must not wait on blocking readers.

    The control monitor polls its stop event, but the marker fallback uses the
    base reader threads, which only exit after the process is killed. Joining
    them before super().terminate() deadlocks on Windows and on descriptor-
    limited POSIX starts.
    """
    require_bash_compatible_shell()
    if os.name != "posix":
        pytest.skip("Bash control descriptor is POSIX-only")

    import fcntl
    import threading

    def fail(*args, **kwargs):
        raise OSError("descriptor limit")

    monkeypatch.setattr(fcntl, "fcntl", fail)
    language = Bash()
    language.start_process()
    try:
        assert language._control_channel_active is False
        list(language.run("echo fallback"))
        finished = threading.Event()

        def stop():
            language.terminate()
            finished.set()

        thread = threading.Thread(target=stop, daemon=True)
        thread.start()
        terminated = finished.wait(3)
        if not terminated:
            try:
                language.process.kill()
            except Exception:
                pass
        assert terminated, "terminate() hung joining marker-fallback readers"
        thread.join(3)
    finally:
        if language.process is not None:
            try:
                language.process.kill()
            except Exception:
                pass


def test_completion_record_survives_disabled_printf_and_builtin(bash):
    """Disabling Bash's printf and builtin builtins cannot suppress completion."""
    out = _output(
        list(
            bash.run(
                "enable -n printf\nenable -n builtin\necho after-disabled"
            )
        )
    )

    assert out == "after-disabled\n"
    assert bash._last_exit_status == 0


def test_posix_output_normalizes_crlf_and_lone_cr(bash):
    """POSIX Bash output translates CRLF and lone CR like universal newlines."""
    out = _output(list(bash.run("printf 'a\\r\\nb\\rc\\n'")))

    assert out == "a\nb\nc\n"


def test_trailing_cr_waits_for_the_next_chunk(bash):
    """A trailing CR held across reads combines with the following LF."""
    out = _output(list(bash.run("printf 'a\\r'; sleep 0.3; printf '\\nb\\r'")))

    assert out == "a\nb\n"


def test_selector_setup_failure_ends_the_block(monkeypatch, bash):
    """A selector setup failure reports the error and releases the waiting run."""
    import interpreter.core.terminal.languages.bash as bash_module

    class BrokenSelector:
        def __init__(self):
            raise RuntimeError("selector setup failed")

    monkeypatch.setattr(
        bash_module.selectors, "DefaultSelector", BrokenSelector
    )
    language = Bash()
    language.start_process()
    try:
        started = time.monotonic()
        chunks = list(language.run("echo hi"))
        elapsed = time.monotonic() - started
    finally:
        language.terminate()
    text = "".join(
        chunk.get("content", "") for chunk in chunks if isinstance(chunk.get("content"), str)
    )
    assert elapsed < 3
    assert "selector setup failed" in text


def test_selector_failure_before_run_does_not_hang(monkeypatch, bash):
    """A monitor failure that lands before run() clears done still releases it."""
    import interpreter.core.terminal.languages.bash as bash_module

    class BrokenSelector:
        def __init__(self):
            raise RuntimeError("selector setup failed")

    monkeypatch.setattr(
        bash_module.selectors, "DefaultSelector", BrokenSelector
    )
    language = Bash()
    language.start_process()
    try:
        assert language.done.wait(2), "monitor did not report the selector failure"
        started = time.monotonic()
        chunks = list(language.run("echo hi"))
        elapsed = time.monotonic() - started
    finally:
        language.terminate()
    text = "".join(
        chunk.get("content", "") for chunk in chunks if isinstance(chunk.get("content"), str)
    )
    assert elapsed < 3
    assert "selector setup failed" in text


def test_background_writer_does_not_block_block_completion(bash):
    """Completion is acknowledged at the boundary, not when background output stops."""
    started = time.monotonic()
    out = _output(
        list(bash.run("(while :; do printf '%4096s' x; done) & echo foreground"))
    )
    elapsed = time.monotonic() - started
    assert elapsed < 5
    assert out.startswith("foreground")


def test_partial_utf8_is_finalized_at_block_boundary(bash):
    """An incomplete UTF-8 sequence is flushed before the next block's output."""
    first = _output(list(bash.run("printf '\\303'")))
    second = _output(list(bash.run("printf '\\251\\n'")))
    assert first == "\ufffd"
    assert second == "\ufffd\n"


def test_shell_exit_stops_monitor_even_when_child_holds_control_writer(bash):
    """A descendant retaining the control fd cannot keep the old monitor alive."""
    started = time.monotonic()
    out = _output(list(bash.run("(sleep 5) &\nexit 3")))
    elapsed = time.monotonic() - started
    assert elapsed < 3
    assert "exited with code 3" in out


def test_premature_control_eof_stops_waiting_and_reports_it(bash):
    """Closing the control descriptor while Bash lives reports an error."""
    started = time.monotonic()
    chunks = list(bash.run("exec 200>&-; echo before-close; sleep 5"))
    elapsed = time.monotonic() - started
    text = "".join(
        chunk.get("content", "") for chunk in chunks if isinstance(chunk.get("content"), str)
    )
    assert elapsed < 3
    assert "before-close" in text
    assert "control descriptor closed" in text.lower() or "output stream stopped unexpectedly" in text.lower()


def test_exec_replacement_closing_control_descriptor_is_not_killed(bash):
    """An `exec` replacement may close inherited fds and still finish its work."""
    executable = shlex.quote(sys.executable)
    started = time.monotonic()
    chunks = list(
        bash.run(
            f"exec {executable} -c "
            "'import os,time;os.closerange(3,256);time.sleep(0.3);"
            "print(\"finished\")'"
        )
    )
    elapsed = time.monotonic() - started
    text = "".join(
        chunk.get("content", "") for chunk in chunks if isinstance(chunk.get("content"), str)
    )
    assert elapsed < 3
    assert "finished" in text


def test_restarted_shell_resets_tracked_cwd_before_preprocessing(bash, tmp_path):
    """A replacement Bash must not inherit the dead shell's tracked directory."""
    bash.cwd = tmp_path.as_posix()
    bash.start_process()

    assert os.path.realpath(bash.cwd) == os.path.realpath(os.getcwd())
    processed = bash.preprocess_code(f'cd "{tmp_path.as_posix()}" && pwd')
    assert "cd " in processed
