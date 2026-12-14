from unittest import mock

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

    cmd.exe does not terminate the program it launched, so terminate() must
    taskkill the tree before the base implementation reaps the wrapper.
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
    ruby.start_cmd = ["cmd.exe", "/d", "/c", r"C:\Ruby\bin\irb.cmd"]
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


def test_ruby_terminate_survives_a_failing_taskkill(monkeypatch):
    """A failing taskkill must not skip the base cleanup.

    taskkill can fail (missing binary, locked process, timeout); teardown still
    has to reap the wrapper and close the streams, so terminate() swallows the
    error and always calls the base implementation.
    """

    def failing_run(argv, **kwargs):
        raise OSError("taskkill not found")

    base_terminate = mock.Mock()
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.subprocess.run",
        failing_run,
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.ruby.os.name", "nt"
    )
    monkeypatch.setattr(
        "interpreter.core.computer.terminal.languages.subprocess_language.SubprocessLanguage.terminate",
        base_terminate,
    )
    ruby = Ruby()
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321)

    ruby.terminate()

    base_terminate.assert_called_once()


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
