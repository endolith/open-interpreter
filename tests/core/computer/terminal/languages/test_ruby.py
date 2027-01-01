import os
import shutil
from types import SimpleNamespace
from unittest import mock

import psutil
import pytest

from interpreter.core.terminal.languages.ruby import Ruby
from interpreter.core.terminal.languages.subprocess_language import SubprocessLanguage


def test_ruby_preprocess_code_wraps_in_begin_rescue():
    """Ruby code is wrapped in begin/rescue with active-line and end-of-execution markers."""
    ruby = Ruby()
    result = ruby.preprocess_code("puts 1")
    assert "begin" in result
    assert "##end_of_execution##" in result
    assert "##active_line1##" in result
    assert "rescue Exception" in result, "non-StandardError exceptions must not kill the run"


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
    assert ruby.detect_end_of_execution("(SyntaxError)") is True
    assert ruby.detect_end_of_execution("syntax error, unexpected end") is False
    assert ruby.detect_end_of_execution("running") is False


def test_ruby_start_cmd_is_irb(monkeypatch):
    """With no resolvable launcher, Ruby keeps the bare ["irb"] name."""
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.shutil.which",
        lambda _name: None,
    )
    assert Ruby().start_cmd == ["irb"]


def test_ruby_start_cmd_keeps_a_direct_launcher_on_posix(monkeypatch):
    """A launcher POSIX can execute itself must not be routed through cmd.exe."""
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.shutil.which",
        lambda _name: "/usr/bin/irb",
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "posix")
    assert Ruby().start_cmd == ["irb"]


def test_ruby_start_cmd_wraps_a_batch_launcher_on_windows(monkeypatch):
    """Windows cannot run a .bat/.cmd launcher directly; cmd.exe must run it.

    Popen(["irb"]) fails with WinError 2 there because CreateProcess only
    loads .exe images, so the resolved launcher is handed to cmd.exe.
    """
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.shutil.which",
        lambda _name: r"C:\Ruby\bin\irb.BAT",
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    monkeypatch.delenv("COMSPEC", raising=False)
    assert Ruby().start_cmd == [
        "cmd.exe",
        "/d",
        "/c",
        r"C:\Ruby\bin\irb.BAT",
    ]


def test_ruby_start_cmd_keeps_a_spaced_launcher_as_one_argument(monkeypatch):
    """A launcher path stays one argv entry so Popen's Windows quoting applies.

    Hand-building a quoted cmd string made cmd strip the wrong layer and the
    launcher exited immediately. Passing the path as its own argument lets
    subprocess.list2cmdline quote whitespace, and metacharacters inside that
    quoted path, without a second quoting layer.
    """
    launcher = r"C:\Users\example (Work)\Ruby&Tools\bin\irb.cmd"
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.shutil.which",
        lambda _name: launcher,
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    monkeypatch.delenv("COMSPEC", raising=False)
    assert Ruby().start_cmd == ["cmd.exe", "/d", "/c", launcher]


def test_ruby_start_cmd_honors_comspec(monkeypatch):
    """The Windows command processor comes from COMSPEC when it is set."""
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.shutil.which",
        lambda _name: r"C:\Ruby\bin\irb.cmd",
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    monkeypatch.setenv("COMSPEC", r"D:\Windows\system32\cmd.exe")
    assert Ruby().start_cmd[0] == r"D:\Windows\system32\cmd.exe"


def test_ruby_terminate_kills_the_cmd_wrapper_tree_on_windows(monkeypatch):
    """Killing cmd.exe alone leaves the batch-launched irb running.

    cmd.exe does not terminate the program it launched, so terminate() must
    taskkill the tree and verify both the wrapper and its tracked descendants
    are gone before reporting success.
    """
    calls = []
    exited = False

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return mock.Mock(returncode=0)

    def fake_poll():
        return 0 if exited else None

    def fake_wait(*args, **kwargs):
        nonlocal exited
        exited = True
        return 0

    child = SimpleNamespace(pid=555, create_time=lambda: 1.0)
    monkeypatch.setattr(
        psutil,
        "Process",
        lambda pid: SimpleNamespace(children=lambda recursive=False: [child]),
    )
    monkeypatch.setattr(psutil, "wait_procs", lambda procs, timeout=2: ([], []))
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.subprocess.run", fake_run
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    monkeypatch.setenv("SystemRoot", r"D:\Windows")
    ruby = Ruby()
    ruby.start_cmd = ["cmd.exe", "/d", "/c", r"C:\Ruby\bin\irb.cmd"]
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321)
    ruby.process.poll.side_effect = fake_poll
    ruby.process.wait.side_effect = fake_wait

    ruby.terminate()

    assert calls[0] == [
        r"D:\Windows\System32\taskkill.exe",
        "/T",
        "/F",
        "/PID",
        "4321",
    ]


def test_ruby_taskkill_requires_success_and_descendants_exited(monkeypatch):
    """taskkill cannot report success from wrapper exit alone."""
    child = SimpleNamespace(pid=555, create_time=lambda: 1.0)
    monkeypatch.setattr(
        psutil,
        "Process",
        lambda pid: SimpleNamespace(children=lambda recursive=False: [child]),
    )
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.subprocess.run",
        lambda *args, **kwargs: mock.Mock(returncode=1),
    )
    ruby = Ruby()
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321)
    ruby.process.poll.return_value = None

    assert ruby._taskkill_windows_tree() is False


def test_ruby_taskkill_is_attempted_when_descendant_inspection_fails(monkeypatch):
    """Explicit teardown still attempts the whole tree if psutil enumeration fails."""
    calls = []
    exited = False

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return mock.Mock(returncode=0)

    def fake_wait(*args, **kwargs):
        nonlocal exited
        exited = True
        return 0

    monkeypatch.setattr(psutil, "Process", lambda _pid: (_ for _ in ()).throw(RuntimeError("inspect failed")))
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.subprocess.run", fake_run
    )
    ruby = Ruby()
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321, poll=lambda: 0 if exited else None)
    ruby.process.wait.side_effect = fake_wait

    assert ruby._taskkill_windows_tree() is False
    assert calls and calls[0][1:3] == ["/T", "/F"]


def test_ruby_snapshot_keeps_earlier_background_jobs(monkeypatch):
    """The cmd-wrapped baseline protects earlier jobs but not the irb chain."""
    class FakeChild:
        def __init__(self, pid, cmdline, create_time=1.0):
            self.pid = pid
            self._cmdline = cmdline
            self._create_time = create_time

        def cmdline(self):
            return self._cmdline

        def create_time(self):
            return self._create_time

    irb = FakeChild(10, ["cmd.exe", "/c", "irb.cmd"])
    actual_irb = FakeChild(11, ["ruby.exe", r"C:\Ruby\bin\irb"], create_time=1.5)
    job = FakeChild(20, ["sleep", "600"], create_time=2.0)
    job_with_irb_arg = FakeChild(
        30, ["ruby", "-e", "puts 'irb'; sleep 600"], create_time=3.0
    )
    job_with_irb_path = FakeChild(
        40, ["ruby", "/tmp/irb_job.rb"], create_time=4.0
    )
    job_with_irb_filename_arg = FakeChild(
        50, ["ruby", "job.rb", "/tmp/irb"], create_time=5.0
    )
    monkeypatch.setattr(
        psutil,
        "Process",
        lambda pid: SimpleNamespace(
            children=lambda recursive=False: [irb]
            if not recursive
            else [
                irb,
                actual_irb,
                job,
                job_with_irb_arg,
                job_with_irb_path,
                job_with_irb_filename_arg,
            ]
        ),
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    ruby = Ruby()
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321)

    assert ruby._snapshot_descendants() == {20: 2.0, 30: 3.0, 40: 4.0, 50: 5.0}


def test_ruby_irb_process_matching_checks_argument_position():
    """Only the loaded script position can identify irb, not a trailing argument."""
    class FakeChild:
        def __init__(self, cmdline):
            self._cmdline = cmdline

        def cmdline(self):
            return self._cmdline

    assert Ruby._is_irb_process(FakeChild(["ruby.exe", r"C:\Ruby\bin\irb"]))
    assert Ruby._is_irb_process(FakeChild(["cmd.exe", "/c", "irb.cmd"]))
    assert not Ruby._is_irb_process(FakeChild(["ruby", "job.rb", "/tmp/irb"]))
    assert not Ruby._is_irb_process(
        FakeChild(["ruby", "-e", "sleep 600", "/tmp/irb"])
    )


def test_ruby_selective_kill_honors_preserve_pids(monkeypatch):
    """A model kill must not invoke taskkill /T over protected background jobs."""
    calls = []

    def guard():
        return False

    monkeypatch.setattr(
        SubprocessLanguage,
        "_kill_process_group",
        lambda self, preserve_pids=None, abort_if=None: calls.append(
            (preserve_pids, abort_if)
        )
        or "base",
    )
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("taskkill")),
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    ruby = Ruby()
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321)

    result = ruby._kill_process_group(preserve_pids={20: 2.0}, abort_if=guard)

    assert result == "base"
    assert calls == [({20: 2.0}, guard)]


def test_ruby_windows_wrapper_kill_honors_abort_if(monkeypatch):
    """An aborted model kill must not invoke taskkill over the wrapper tree."""
    calls = []
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.subprocess.run",
        lambda *args, **kwargs: calls.append(args) or mock.Mock(returncode=0),
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    ruby = Ruby()
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321)

    result = ruby._kill_process_group(preserve_pids=None, abort_if=lambda: True)

    assert result is None
    assert calls == []


def test_ruby_terminate_skips_taskkill_off_windows(monkeypatch):
    """POSIX has no cmd.exe wrapper, so terminate() must not shell out."""
    calls = []
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.subprocess.run",
        lambda *args, **kwargs: calls.append(args),
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "posix")
    ruby = Ruby()
    ruby.start_cmd = ["cmd.exe", "/d", "/c", "x"]
    ruby._launched_through_cmd = True
    ruby.process = mock.Mock(pid=4321)

    ruby.terminate()

    assert calls == []


def test_ruby_terminate_skips_taskkill_for_the_bare_irb_form(monkeypatch):
    """The plain ["irb"] process is irb itself; there is no wrapper to kill."""
    calls = []
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.shutil.which", lambda _name: None
    )
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.subprocess.run",
        lambda *args, **kwargs: calls.append(args),
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    ruby = Ruby()
    ruby.process = mock.Mock(pid=4321)

    ruby.terminate()

    assert calls == []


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


def test_ruby_end_marker_survives_a_drifted_echo_window():
    """An exact end marker is passed and closes the skip window even mid-count.

    irb echoes more lines than the wrapped block contains, so the line counter
    is still positive when the real marker arrives on later calls. Skipping it
    would leave the run waiting forever; the marker is control channel, not
    echoed source, so the postprocessor must let it through and stop counting.
    """
    ruby = Ruby()
    ruby.preprocess_code("1+1")
    assert ruby.code_line_count > 0

    line = ruby.line_postprocessor("##end_of_execution##\n")

    assert line == "##end_of_execution##\n"
    assert ruby.code_line_count == 0


def test_ruby_active_line_marker_survives_a_drifted_echo_window():
    """An exact active-line marker also bypasses the skip window.

    The same drift that swallowed the end marker dropped the highlight marker,
    so later calls showed no active line even though execution succeeded.
    """
    ruby = Ruby()
    ruby.preprocess_code("1+1")
    assert ruby.code_line_count > 0

    line = ruby.line_postprocessor("##active_line1##\n")

    assert line == "##active_line1##\n"
    assert ruby.code_line_count == 0


def test_ruby_echoed_marker_source_is_still_skipped():
    """The echoed `puts "##end_of_execution##"` line is not treated as the marker.

    If the exemption matched echoed source, irb would end the block while it is
    still reading the input, long before the program runs.
    """
    ruby = Ruby()
    ruby.preprocess_code("1+1")
    assert ruby.code_line_count > 0

    assert ruby.line_postprocessor('    puts "##end_of_execution##\\n"\n') is None


def test_ruby_nil_substring_is_real_output():
    """Only a bare nil result is filtered, not values that contain `nil`."""
    ruby = Ruby()
    ruby.code_line_count = 0

    assert ruby.line_postprocessor("vanilla\n") == "vanilla\n"
    assert ruby.line_postprocessor("nilpotent\n") == "nilpotent\n"
    assert ruby.line_postprocessor("nil\n") is None


def test_ruby_echo_window_counts_echoed_lines_not_split_segments(monkeypatch):
    """The window spans exactly the lines irb echoes, not the final newline too.

    split("\n") returns a phantom trailing element for the wrapper's terminating
    newline, so the window stayed open one line past the echo. The first block's
    session banner happened to spend that extra line; every later block spent it
    on real output.
    """
    monkeypatch.setenv("INTERPRETER_ACTIVE_LINE_DETECTION", "false")
    ruby = Ruby()
    processed = ruby.preprocess_code('puts "C"; puts "D"')
    assert ruby.code_line_count == len(processed.rstrip("\n").split("\n"))


def test_ruby_session_banner_does_not_consume_a_source_line():
    """irb's one-time banner is consumed without decrementing the window.

    If it counted as an echoed line, the window would close before the last
    echoed source line and leak that line into the output.
    """
    ruby = Ruby()
    ruby.preprocess_code("1+1")
    start = ruby.code_line_count
    assert ruby.line_postprocessor("Switch to inspect mode.\n") is None
    assert ruby.code_line_count == start


def test_ruby_echo_window_closes_before_the_first_output_line(monkeypatch):
    """After the echoed block, the first real output line survives.

    Feeds the echoed block lines only (no banner, as on later blocks), then the
    first output line; the window must already be closed.
    """
    monkeypatch.setenv("INTERPRETER_ACTIVE_LINE_DETECTION", "false")
    ruby = Ruby()
    processed = ruby.preprocess_code('puts "C"; puts "D"')
    for raw in processed.splitlines():
        assert ruby.line_postprocessor(raw + "\n") is None
    assert ruby.code_line_count == 0
    assert ruby.line_postprocessor("C\n") == "C\n"


def test_ruby_later_blocks_keep_their_first_output_line(monkeypatch):
    """Live irb: the second block in a session still prints both its lines.

    The bug only appeared after the one-time banner was gone, so a single-block
    test cannot catch it.
    """
    if shutil.which("irb") is None:
        pytest.skip("irb not installed; Ruby REPL coverage needs it")
    monkeypatch.setenv("INTERPRETER_ACTIVE_LINE_DETECTION", "false")
    ruby = Ruby()
    ruby.start_process()
    try:
        output = []
        for code in ('puts "A"; puts "B"', 'puts "C"; puts "D"'):
            output.append(
                "".join(
                    str(chunk["content"])
                    for chunk in ruby.run(code)
                    if chunk.get("format") == "output"
                )
            )
    finally:
        ruby.terminate()
    assert "A" in output[0] and "B" in output[0]
    assert "C" in output[1] and "D" in output[1]


@pytest.mark.skipif(
    os.name != "posix",
    reason="Windows stop preserves the cmd-wrapped irb and cannot interrupt a root loop",
)
def test_ruby_stop_interrupts_root_loop_and_keeps_session(monkeypatch):
    """Stopping a Ruby loop inside irb must complete without reserving forever."""
    import threading
    import time

    if shutil.which("irb") is None:
        pytest.skip("irb not installed; Ruby REPL coverage needs it")
    monkeypatch.setenv("INTERPRETER_ACTIVE_LINE_DETECTION", "false")
    ruby = Ruby()
    ruby.start_process()
    list(ruby.run("saved_value = 42", check_in_interval=0))
    chunks = []
    errors = []
    ready = threading.Event()

    def consume():
        try:
            for chunk in ruby.run('puts "RUBY_READY"\nloop {}', check_in_interval=0):
                chunks.append(chunk)
                if "RUBY_READY" in str(chunk.get("content", "")):
                    ready.set()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=consume)
    thread.start()
    try:
        assert ready.wait(3), "the Ruby loop never reported readiness"
        assert ruby.stop() is True
        thread.join(3)
        assert not thread.is_alive()
        assert errors == []
        assert ruby.done.is_set()

        following = list(ruby.run("puts saved_value", check_in_interval=0))
        output = "\n".join(
            str(chunk.get("content"))
            for chunk in following
            if chunk.get("format") == "output"
        )
        assert "42" in output
    finally:
        ruby.terminate()


def test_ruby_session_banner_before_first_block_is_discarded():
    """A startup banner arriving before the first run must not crash the reader."""
    ruby = Ruby()
    assert ruby.line_postprocessor("Switch to inspect mode.\n") is None


def test_ruby_command_output_matching_session_banner_survives(monkeypatch):
    """Command output equal to the startup banner must remain visible."""
    if shutil.which("irb") is None:
        pytest.skip("irb not installed; Ruby REPL coverage needs it")
    monkeypatch.setenv("INTERPRETER_ACTIVE_LINE_DETECTION", "false")
    ruby = Ruby()
    ruby.start_process()
    try:
        output = "".join(
            str(chunk.get("content"))
            for chunk in ruby.run('puts "Switch to inspect mode."')
        )
    finally:
        ruby.terminate()
    assert "Switch to inspect mode." in output


def test_ruby_windows_stop_protects_irb_chain_and_kills_current_children(monkeypatch):
    """Windows stop kills current children under irb while sparing its chain."""
    class FakeChild:
        def __init__(self, pid, cmdline, create_time=1.0, children=()):
            self.pid = pid
            self._cmdline = cmdline
            self._create_time = create_time
            self._children = list(children)
            self.killed = False

        def cmdline(self):
            return self._cmdline

        def name(self):
            return self._cmdline[0]

        def create_time(self):
            return self._create_time

        def kill(self):
            self.killed = True

        def children(self, recursive=True):
            return self._children if recursive else list(self._children)

    earlier_nested = FakeChild(21, ["tail", "-f"], create_time=2.0)
    earlier = FakeChild(
        20, ["sleep", "600"], create_time=2.0, children=[earlier_nested]
    )
    current = FakeChild(30, ["sleep", "600"], create_time=3.0)
    ruby_child = FakeChild(
        11,
        ["ruby.exe", r"C:\Ruby\bin\irb"],
        children=[earlier, current],
    )
    irb = FakeChild(10, ["cmd.exe", "/c", "irb.cmd"], children=[ruby_child])
    descendants = [irb, ruby_child, earlier, earlier_nested, current]
    monkeypatch.setattr(
        psutil,
        "Process",
        lambda pid: SimpleNamespace(children=lambda recursive=True: descendants),
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    ruby = Ruby()
    ruby._launched_through_cmd = True
    ruby.process = SimpleNamespace(pid=4321, poll=lambda: None)
    token = object()
    ruby._active_run = True
    ruby._active_run_token = token

    ok, targets = ruby._signal_block_descendants_once(
        {20: 2.0}, ruby.process, token
    )

    assert ok is True
    assert [target.pid for target in targets] == [30]
    assert current.killed is True
    assert irb.killed is False
    assert ruby_child.killed is False
    assert earlier.killed is False
    assert earlier_nested.killed is False


def test_ruby_windows_signal_skips_completed_block(monkeypatch):
    """A completed block must not have remaining Windows children killed."""
    import threading

    killed = []

    class FakeChild:
        pid = 30

        def kill(self):
            killed.append(self.pid)

    monkeypatch.setattr(
        psutil,
        "Process",
        lambda pid: SimpleNamespace(
            children=lambda recursive=True: [FakeChild()]
        ),
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "nt")
    ruby = Ruby()
    ruby._launched_through_cmd = True
    ruby.process = SimpleNamespace(pid=4321, poll=lambda: None)
    token = object()
    ruby._active_run = True
    ruby._active_run_token = token
    done = threading.Event()
    done.set()

    ok, targets = ruby._signal_block_descendants_once(
        {20: 2.0}, ruby.process, token, done=done
    )

    assert ok is True
    assert targets == []
    assert killed == []


def test_ruby_posix_interrupt_passes_completion_event_to_descendant_signal(
    monkeypatch,
):
    """Ruby's POSIX interrupt must let the descendant helper see completion."""
    import threading

    captured = []
    done = threading.Event()

    def fake_signal(preserve_pids, proc, run_token, done=None):
        captured.append(done)
        done.set()
        return True, []

    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "posix")
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.os.kill", lambda pid, sig: None
    )
    ruby = Ruby()
    proc = SimpleNamespace(pid=4321, poll=lambda: None)
    token = object()
    ruby.process = proc
    ruby._active_run = True
    ruby._active_run_token = token
    monkeypatch.setattr(ruby, "_signal_block_descendants_once", fake_signal)

    assert ruby._interrupt_block(proc, token, None, done) is True
    assert captured == [done]


def test_ruby_posix_interrupt_cleans_child_when_completion_wins(monkeypatch):
    """Captured block children are killed even if SIGINT publishes completion first."""
    import threading

    done = threading.Event()
    killed = []

    class FakeChild:
        pid = 30

        def create_time(self):
            return 3.0

        def kill(self):
            killed.append(self.pid)

    child = FakeChild()

    def fake_process(pid):
        if pid == 4321:
            return SimpleNamespace(children=lambda recursive=True: [child])
        return child

    def fake_signal(preserve_pids, proc, run_token, done=None):
        done.set()
        return True, []

    monkeypatch.setattr(psutil, "Process", fake_process)
    monkeypatch.setattr(
        psutil, "wait_procs", lambda procs, timeout=2: ([], [])
    )
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "posix")
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.os.kill", lambda pid, sig: None
    )
    ruby = Ruby()
    proc = SimpleNamespace(pid=4321, poll=lambda: None)
    token = object()
    ruby.process = proc
    ruby._active_run = True
    ruby._active_run_token = token
    monkeypatch.setattr(ruby, "_signal_block_descendants_once", fake_signal)

    assert ruby._interrupt_block(proc, token, {20: 2.0}, done) is True
    assert 30 in killed


def test_ruby_posix_interrupt_stops_before_sigint_when_capture_fails(monkeypatch):
    """A failed child capture must not send SIGINT without known cleanup targets."""
    import threading

    def denied(pid):
        raise psutil.AccessDenied(pid)

    monkeypatch.setattr(psutil, "Process", denied)
    monkeypatch.setattr("interpreter.core.terminal.languages.ruby.os.name", "posix")
    kills = []
    monkeypatch.setattr(
        "interpreter.core.terminal.languages.ruby.os.kill",
        lambda pid, sig: kills.append((pid, sig)),
    )
    ruby = Ruby()
    proc = SimpleNamespace(pid=4321, poll=lambda: None)
    token = object()
    ruby.process = proc
    ruby._active_run = True
    ruby._active_run_token = token
    done = threading.Event()

    assert ruby._capture_block_targets(proc, {20: 2.0}) is None
    assert ruby._interrupt_block(proc, token, {20: 2.0}, done) is False
    assert kills == []


def test_ruby_kill_captured_targets_treats_missing_child_as_exited(monkeypatch):
    """A captured child that no longer exists counts as successfully cleaned."""
    def missing(pid):
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(psutil, "Process", missing)
    ruby = Ruby()

    assert ruby._kill_captured_targets([(123, 1.0)]) is True


def test_ruby_kill_captured_targets_reports_inspection_failure(monkeypatch):
    """AccessDenied while inspecting a captured child must not imply cleanup."""
    def denied(pid):
        raise psutil.AccessDenied(pid)

    monkeypatch.setattr(psutil, "Process", denied)
    ruby = Ruby()

    assert ruby._kill_captured_targets([(123, 1.0)]) is False
