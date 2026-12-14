import subprocess
from unittest import mock

import pytest

from interpreter.core.computer.terminal.languages.ruby import Ruby


def test_ruby_preprocess_code_wraps_in_begin_rescue():
    """Ruby code is wrapped in begin/rescue with active-line and end-of-execution markers."""
    ruby = Ruby()
    result = ruby.preprocess_code("puts 1")
    assert "begin" in result
    assert "##end_of_execution##" in result
    assert "##active_line1##" in result


def test_ruby_line_postprocessor_skips_echoed_code():
    """Ruby line_postprocessor returns None while still within the submitted code line count."""
    ruby = Ruby()
    ruby.preprocess_code("puts 1")
    assert ruby.line_postprocessor("ignored") is None


def test_ruby_line_postprocessor_filters_nil():
    """Ruby line_postprocessor drops => nil result lines from output."""
    ruby = Ruby()
    ruby.code_line_count = 0
    assert ruby.line_postprocessor("=> nil") is None


def test_ruby_detect_active_line():
    """Ruby detect_active_line() parses ##active_lineN## markers and ignores plain text."""
    ruby = Ruby()
    assert ruby.detect_active_line("##active_line3##") == 3
    assert ruby.detect_active_line("hello") is None


def test_ruby_detect_end_of_execution():
    """Ruby detect_end_of_execution() recognizes end and error markers but not normal output."""
    ruby = Ruby()
    assert ruby.detect_end_of_execution("##end_of_execution##") is True
    assert ruby.detect_end_of_execution("##execution_error##") is True
    assert ruby.detect_end_of_execution("running") is False


def test_ruby_start_cmd_is_irb(monkeypatch):
    """With no resolvable launcher, Ruby keeps the bare ["irb"] name."""
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.shutil.which",
        lambda _name: None,
    )
    assert Ruby().start_cmd == ["irb"]


def test_ruby_start_cmd_keeps_a_direct_launcher_on_posix(monkeypatch):
    """A launcher POSIX can execute itself must not be routed through cmd.exe."""
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.shutil.which",
        lambda _name: "/usr/bin/irb",
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.os.name", "posix"
    )
    assert Ruby().start_cmd == ["irb"]


def test_ruby_start_cmd_wraps_a_batch_launcher_on_windows(monkeypatch):
    """Windows cannot run a .bat/.cmd launcher directly; cmd.exe must run it.

    Popen(["irb"]) fails with WinError 2 there because CreateProcess only
    loads .exe images, so the resolved launcher is handed to cmd.exe. The
    command line is one string with the launcher in doubled quotes: cmd strips
    exactly one pair, so the launcher reaches it fully quoted.
    """
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.shutil.which",
        lambda _name: r"C:\Ruby\bin\irb.BAT",
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.os.name", "nt"
    )
    monkeypatch.delenv("COMSPEC", raising=False)
    assert Ruby().start_cmd == r'"cmd.exe" /d /c ""C:\Ruby\bin\irb.BAT""'


def test_ruby_start_cmd_quotes_a_launcher_with_spaces_and_metacharacters(monkeypatch):
    """A launcher path with spaces or & stays one quoted argument for cmd.

    Passing argv cannot express this: subprocess.list2cmdline leaves a path
    without spaces unquoted, so & splits the command, and a spaced path gets
    one quote pair that cmd /c strips, which unquotes it again. Building the
    line with doubled quotes means cmd strips one layer and runs the launcher
    as a single path whether or not it contains spaces.
    """
    launcher = r"C:\Users\example (Work)\Ruby&Tools\bin\irb.cmd"
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.shutil.which",
        lambda _name: launcher,
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.os.name", "nt"
    )
    monkeypatch.delenv("COMSPEC", raising=False)
    assert Ruby().start_cmd == f'"cmd.exe" /d /c ""{launcher}""'


def test_ruby_start_cmd_honors_comspec(monkeypatch):
    """The Windows command processor comes from COMSPEC when it is set."""
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.shutil.which",
        lambda _name: r"C:\Ruby\bin\irb.cmd",
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.os.name", "nt"
    )
    monkeypatch.setenv("COMSPEC", r"D:\Windows\system32\cmd.exe")
    assert Ruby().start_cmd == (
        r'"D:\Windows\system32\cmd.exe" /d /c ""C:\Ruby\bin\irb.cmd""'
    )


def test_ruby_terminate_kills_the_cmd_wrapper_tree_on_windows(monkeypatch):
    """Killing cmd.exe alone leaves the batch-launched irb running.

    cmd.exe does not terminate the program it launched, so teardown must
    taskkill the tree, then still terminate the wrapper and close its streams.
    """
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return mock.Mock(returncode=0)

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.subprocess.run", fake_run
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.os.name", "nt"
    )
    monkeypatch.setenv("SystemRoot", r"D:\Windows")
    ruby = Ruby()
    ruby.start_cmd = r'"cmd.exe" /d /c ""C:\Ruby\bin\irb.cmd""'
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321)

    ruby.terminate()

    assert calls[0] == [
        r"D:\Windows\System32\taskkill.exe",
        "/T",
        "/F",
        "/PID",
        "4321",
    ]
    ruby.process.terminate.assert_called_once()
    ruby.process.stdin.close.assert_called_once()
    ruby.process.stdout.close.assert_called_once()


def test_ruby_terminate_survives_a_failing_taskkill(monkeypatch):
    """A failing taskkill must not skip the base cleanup.

    taskkill can fail (missing binary, locked process, timeout); teardown still
    has to reap the wrapper and close the streams, so the error is swallowed
    and the base implementation always runs.
    """

    def failing_run(argv, **kwargs):
        raise OSError("taskkill not found")

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.subprocess.run",
        failing_run,
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.os.name", "nt"
    )
    ruby = Ruby()
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321)

    ruby.terminate()

    ruby.process.terminate.assert_called_once()
    ruby.process.stdin.close.assert_called_once()
    ruby.process.stdout.close.assert_called_once()


@pytest.mark.parametrize(
    "launched_through_cmd, os_name",
    [(False, "nt"), (True, "posix")],
    ids=["direct-launcher", "posix"],
)
def test_ruby_terminate_skips_taskkill_when_it_is_not_needed(
    monkeypatch, launched_through_cmd, os_name
):
    """taskkill runs only for a cmd.exe wrapper, and only on Windows.

    A directly launched irb is the process itself, and POSIX has no taskkill;
    in both cases terminate() already stops the process, so shelling out would
    add a failure mode for no benefit.
    """
    run = mock.Mock()
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.subprocess.run", run
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.os.name", os_name
    )
    ruby = Ruby()
    ruby._launched_through_cmd = launched_through_cmd
    ruby.process = mock.Mock(pid=4321)

    ruby.terminate()

    run.assert_not_called()
    ruby.process.terminate.assert_called_once()


def test_ruby_abort_stream_kills_the_cmd_wrapper_tree_on_windows(monkeypatch):
    """A dead stdout reader must still take down the cmd.exe wrapper's tree.

    _abort_stream clears self.process before cleanup, so the tree kill cannot
    read the pid from the instance; it has to act on the detached process it is
    given, or the batch-launched irb outlives the turn holding the pipes.
    """
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return mock.Mock(returncode=0)

    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.subprocess.run", fake_run
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.os.name", "nt"
    )
    monkeypatch.setenv("SystemRoot", r"D:\Windows")
    ruby = Ruby()
    ruby._launched_through_cmd = True
    process = mock.Mock(pid=4321)
    ruby.process = process

    ruby._abort_stream(OSError("bad file descriptor"))

    assert calls[0] == [
        r"D:\Windows\System32\taskkill.exe",
        "/T",
        "/F",
        "/PID",
        "4321",
    ]
    process.terminate.assert_called_once()
    assert ruby.process is None
    assert ruby.done.is_set()


@pytest.mark.windows_ci
@pytest.mark.parametrize(
    "subdir",
    ["plain", "spaced path", "amp&ersand", "spaced & path"],
    ids=["plain", "spaces", "ampersand", "spaces-and-ampersand"],
)
def test_ruby_start_cmd_runs_a_batch_launcher_through_cmd(
    monkeypatch, tmp_path, subdir
):
    """cmd.exe actually runs the launcher the built command line names.

    The unit tests pin the quoting string; this proves cmd accepts it for the
    four path shapes that break the argv form: no space (left unquoted by
    list2cmdline, so & split the command), a space (one quote pair, stripped by
    cmd), and both together. A temp .cmd stands in for a real Ruby install.
    """
    launcher_dir = tmp_path / subdir
    launcher_dir.mkdir()
    launcher = launcher_dir / "irb.cmd"
    launcher.write_text("@echo off\r\necho launcher-ran\r\n", encoding="ascii")
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.shutil.which",
        lambda _name: str(launcher),
    )

    start_cmd = Ruby().start_cmd
    assert isinstance(start_cmd, str)

    result = subprocess.run(
        start_cmd, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert "launcher-ran" in result.stdout


def test_ruby_detect_end_of_execution_covers_error_marker():
    """The Ruby end detector treats both the end and error markers as completion.

    The rescue path emits ##execution_error## instead of ##end_of_execution##;
    the detector must accept either or errored scripts would never complete.
    """
    ruby = Ruby()
    assert ruby.detect_end_of_execution("##execution_error##") is True
    assert ruby.detect_end_of_execution("##end_of_execution##") is True


def test_ruby_line_postprocessor_consumes_exactly_the_code_line_count():
    """Each postprocess call decrements code_line_count by exactly one.

    The counter is set from the wrapped code and consumed one line per call; a
    -= 2 mutation would skip real output lines after the echoed code.
    """
    ruby = Ruby()
    ruby.preprocess_code("puts 1")
    start = ruby.code_line_count

    ruby.line_postprocessor("first")
    assert ruby.code_line_count == start - 1

    ruby.line_postprocessor("second")
    assert ruby.code_line_count == start - 2
