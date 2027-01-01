"""Per-OS tests for real subprocess / path behavior not covered by mocks.

Linux CI runs the full unit suite (see test_language_subprocess.py for language
e2e). The Windows and macOS jobs also run the full suite, and the ``windows_ci``
and ``darwin_ci`` marks below pick out the handful of tests that are meaningful
only on that OS — cmd.exe, PowerShell, AppleScript, and related quirks from
cross-platform test development.

That breadth is deliberate and was not free. A test that passes on Linux says
nothing about whether it passes on Windows: before 2026-10-03 the Windows and
macOS jobs ran only their own marked tests, 9 and 10 of ~890, so a test that
broke only on another platform was never executed there and could not fail
anything. That is how ``test_display_output_cli_base64_without_dot_defaults_to_png``
reached ``main`` while removing a temp file that was still open — Windows raises
``PermissionError`` for that, Linux does not. The first run of the full selection
surfaced five such failures, all fixed in #381.
"""

import os
import re
import threading
import time

import psutil
import pytest

from interpreter import OpenInterpreter
from interpreter.core.terminal.languages.bash import Bash
from interpreter.core.terminal.languages.cmd import Cmd
from interpreter.core.terminal.languages.powershell import PowerShell
from interpreter.core.terminal.languages.resolve_bash import resolve_bash_executable
from tests.helpers import console_output_text, run_bash_nested_loop_quoting_smoke


@pytest.fixture
def interpreter():
    oi = OpenInterpreter()
    oi.conversation_history = False
    return oi


# --- Windows (cmd.exe, PowerShell, USERPROFILE paths, test package imports) ---


@pytest.mark.windows_ci
def test_windows_imports_tests_package():
    """Regression: ``from tests.helpers import ...`` must work (pyproject pythonpath)."""

    from tests.helpers import TEST_LLM_MODEL

    assert TEST_LLM_MODEL


@pytest.mark.windows_ci
def test_cmd_start_cmd_uses_cmd_exe():
    """On Windows, Cmd.start_cmd is cmd.exe, not a Unix shell."""
    shell = Cmd()
    assert shell.start_cmd[:1] == ["cmd.exe"]


@pytest.mark.windows_ci
@pytest.mark.timeout(30)
def test_shell_cmd_echo_smoke(interpreter):
    """cmd.exe can run a basic echo command end-to-end through computer.run."""
    chunks = list(interpreter.toolbox.run("cmd", "echo shell_ok"))
    assert "shell_ok" in console_output_text(chunks)


@pytest.mark.windows_ci
@pytest.mark.timeout(30)
def test_shell_cmd_nested_loop_quoting(interpreter):
    """cmd.exe nested ``for`` loops — distinct quoting from bash (Linux CI)."""

    code = "for %i in (a b) do for %j in (1 2) do echo %i_%j"
    chunks = list(interpreter.toolbox.run("cmd", code))
    output = console_output_text(chunks)
    assert "a_1" in output
    assert "b_2" in output


@pytest.mark.windows_ci
@pytest.mark.timeout(30)
def test_shell_cmd_stop_interrupts_builtin_loop(interpreter):
    """Stopping a cmd builtin loop must interrupt it while keeping the session usable."""
    shell = Cmd()
    shell.interpreter = interpreter
    shell.start_process()
    chunks = []
    errors = []
    ready = threading.Event()

    def consume():
        try:
            for chunk in shell.run(
                "for /L %i in (1,1,100000000) do @if %i==1 echo READY",
                check_in_interval=0,
            ):
                chunks.append(chunk)
                if "READY" in str(chunk.get("content", "")):
                    ready.set()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=consume)
    try:
        thread.start()
        assert ready.wait(10), "cmd loop never emitted its readiness marker"
        assert shell.stop() is True
        thread.join(10)
        assert not thread.is_alive(), "stop left the cmd loop running"
        assert errors == []
        follow = list(shell.run("echo AFTER_LOOP", check_in_interval=0))
        assert "AFTER_LOOP" in console_output_text(follow)
    finally:
        shell.terminate()
        thread.join(10)


@pytest.mark.windows_ci
@pytest.mark.timeout(30)
def test_powershell_stop_preserves_earlier_same_console_job(interpreter):
    """A Windows group interrupt must be refused when it would hit an earlier job."""
    shell = PowerShell()
    shell.interpreter = interpreter
    shell.start_process()
    child_pid = None
    thread = None
    try:
        chunks = list(
            shell.run(
                "$global:earlier = Start-Process -NoNewWindow -PassThru "
                "cmd.exe -ArgumentList '/c','ping -n 30 127.0.0.1 >nul'; "
                "Write-Output ('CHILD=' + $global:earlier.Id)",
                check_in_interval=0,
            )
        )
        match = re.search(r"CHILD=(\d+)", console_output_text(chunks))
        assert match, "earlier child PID was not reported"
        child_pid = int(match.group(1))

        errors = []

        def consume():
            try:
                list(
                    shell.run(
                        "while ($true) { Start-Sleep -Milliseconds 100 }",
                        check_in_interval=0,
                    )
                )
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=consume)
        thread.start()
        deadline = time.monotonic() + 10
        while shell.done.is_set():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        time.sleep(0.5)
        assert shell.stop() is False
        assert psutil.pid_exists(child_pid), "the earlier console job was interrupted"
        assert thread.is_alive(), "stop reported failure while the block was interrupted"
    finally:
        if thread is not None:
            shell.terminate()
            thread.join(10)
        else:
            shell.terminate()
        if child_pid is not None:
            try:
                psutil.Process(child_pid).kill()
            except psutil.Error:
                pass


@pytest.mark.windows_ci
@pytest.mark.timeout(30)
def test_shell_perl_stop_interrupts_loop_and_preserves_binding(interpreter):
    """Stopping a Perl loop on Windows must preserve the persistent session."""
    import shutil

    if shutil.which("perl") is None:
        pytest.skip("perl not installed")

    from interpreter.core.terminal.languages.perl import Perl

    shell = Perl()
    shell.interpreter = interpreter
    shell.start_process()
    errors = []
    first = []
    ready = threading.Event()

    def consume():
        try:
            for chunk in shell.run(
                '$saved = 42; print "READY $^O\\n"; while (1) {}',
                check_in_interval=0,
            ):
                first.append(chunk)
                if "READY" in str(chunk.get("content", "")):
                    ready.set()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=consume)
    try:
        thread.start()
        assert ready.wait(10), "Perl loop never reported readiness"
        assert shell.stop() is True
        thread.join(10)
        assert not thread.is_alive(), "stop left the Perl loop running"
        assert errors == []
        follow = list(shell.run('print "$saved AFTER\\n";', check_in_interval=0))
        assert "42 AFTER" in console_output_text(follow), (
            f"first={console_output_text(first)!r} "
            f"follow={console_output_text(follow)!r}"
        )
    finally:
        shell.terminate()
        thread.join(10)


@pytest.mark.windows_ci
@pytest.mark.timeout(30)
def test_powershell_subprocess_smoke(interpreter):
    """PowerShell runs in powershell.exe and Write-Output reaches the output queue."""
    chunks = list(interpreter.toolbox.run("powershell", 'Write-Output "ps_ok"'))
    assert "ps_ok" in console_output_text(chunks)


# --- macOS (osascript, Unix $SHELL) ---


@pytest.mark.darwin_ci
def test_bash_start_cmd_resolves_gnu_bash():
    """On macOS/Linux, Bash resolves a GNU bash executable, not $SHELL."""
    shell = Bash()
    assert shell.start_cmd == [resolve_bash_executable()]


@pytest.mark.darwin_ci
@pytest.mark.timeout(30)
def test_shell_bash_nested_loop_quoting(interpreter):
    """Same bash nested-loop snippet as linux_ci in test_language_subprocess.py."""
    run_bash_nested_loop_quoting_smoke(interpreter)


@pytest.mark.darwin_ci
@pytest.mark.timeout(30)
def test_applescript_subprocess_smoke(interpreter):
    """AppleScript runs via osascript through the shell; return value is captured."""
    chunks = list(interpreter.toolbox.run("applescript", 'return "as_ok"'))
    assert "as_ok" in console_output_text(chunks)
