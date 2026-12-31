import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter.core.computer.terminal.terminal import (
    Terminal,
    _SETUP_NOT_SUBMITTED,
    _admitted_generator_start,
    _LaunchGuard,
    _PreparedRun,
    _RunAdmission,
)


def test_get_language_by_name():
    """Terminal.get_language() resolves known language names and returns None for unknown ones."""
    terminal = Terminal(computer=SimpleNamespace())
    assert terminal.get_language("python").name == "Python"
    assert terminal.get_language("bash").name == "Shell"
    assert terminal.get_language("unknown_xyz") is None


def test_get_language_by_alias():
    """Terminal.get_language() resolves shell aliases such as 'sh' to Shell."""
    terminal = Terminal(computer=SimpleNamespace())
    assert terminal.get_language("sh").name == "Shell"


class _FakeShell:
    """Minimal language stub with an alias, for process-sharing tests."""

    name = "Shell"
    aliases = ["bash", "sh"]

    def __init__(self, computer):
        self.computer = computer

    def run(self, code):
        yield {"type": "console", "format": "output", "content": code}


def _bare_computer():
    return SimpleNamespace(
        import_computer_api=False,
        import_skills=False,
        _has_imported_computer_api=False,
        _has_imported_skills=False,
        verbose=False,
        skills=SimpleNamespace(import_skills=mock.Mock()),
    )


def _start_captured_thread(target):
    """Start target in a worker and retain its outcome for the test thread."""
    outcome = Future()

    def run():
        try:
            outcome.set_result(target())
        except BaseException as exc:
            outcome.set_exception(exc)

    worker = threading.Thread(target=run)
    worker.start()
    return worker, outcome


def _join_captured_thread(worker, outcome):
    """Join a captured worker and fail the test with its real exception."""
    worker.join(2)
    assert not worker.is_alive()
    return outcome.result(timeout=2)


def test_canonical_language_resolves_aliases_and_passes_unknown_through():
    """canonical_language() maps aliases to the primary name, lowercased (issue #323)."""
    terminal = Terminal(computer=SimpleNamespace())
    terminal.languages = [_FakeShell]
    assert terminal.canonical_language("bash") == "shell"
    assert terminal.canonical_language("Shell") == "shell"
    assert terminal.canonical_language("unknown_xyz") == "unknown_xyz"


def test_run_alias_shares_process_with_canonical_name():
    """'bash' and 'shell' blocks share one persistent process (issue #323)."""
    terminal = Terminal(computer=_bare_computer())
    terminal.languages = [_FakeShell]
    list(terminal.run("bash", "cd /tmp", stream=True))
    list(terminal.run("shell", "pwd", stream=True))
    assert list(terminal._active_languages) == ["shell"]


def test_run_non_streaming_merges_output_chunks():
    """Terminal.run(stream=False) concatenates consecutive console output chunks."""
    computer = SimpleNamespace(
        import_computer_api=False,
        import_skills=False,
        _has_imported_computer_api=False,
        _has_imported_skills=False,
        verbose=False,
        skills=SimpleNamespace(import_skills=mock.Mock()),
    )
    terminal = Terminal(computer=computer)

    def fake_streaming_run(language, code, display=False):
        yield {"type": "console", "format": "output", "content": "part1"}
        yield {"type": "console", "format": "output", "content": "part2"}

    with mock.patch.object(terminal, "_streaming_run", side_effect=fake_streaming_run):
        output = terminal.run("fake", "code", stream=False)
    assert output == [
        {"type": "console", "format": "output", "content": "part1part2"}
    ]


def test_apt_install_delegates_to_sudo_install():
    """Shell 'apt install' commands route through sudo_install with the package name."""
    computer = SimpleNamespace(
        import_computer_api=False,
        import_skills=False,
        _has_imported_computer_api=False,
        _has_imported_skills=False,
        verbose=False,
        skills=SimpleNamespace(import_skills=mock.Mock()),
    )
    terminal = Terminal(computer=computer)
    with mock.patch.object(terminal, "sudo_install", return_value=True) as sudo_install:
        output = terminal.run("shell", "apt install cowsay", stream=False)
    sudo_install.assert_called_once_with("cowsay")
    assert "installed successfully" in output[0]["content"]


def test_streaming_apt_install_defers_blocking_work_outside_lock():
    """A streaming apt shortcut defers the blocking installer until iteration."""
    terminal = Terminal(computer=_bare_computer())
    entered = threading.Event()
    release = threading.Event()
    results = []

    def sudo_install(package):
        assert package == "cowsay"
        entered.set()
        assert release.wait(2)
        return True

    with mock.patch.object(
        terminal, "sudo_install", side_effect=sudo_install
    ) as installer:
        stream = terminal.run("shell", "apt install cowsay", stream=True)
        installer.assert_not_called()
        worker, worker_outcome = _start_captured_thread(
            lambda: results.extend(stream)
        )
        assert entered.wait(2)
        lock_acquired = threading.Event()

        def acquire_lock():
            with terminal._run_lock:
                lock_acquired.set()

        acquire_thread, acquire_outcome = _start_captured_thread(acquire_lock)
        try:
            assert lock_acquired.wait(2)
        finally:
            release.set()
            worker.join(2)
            acquire_thread.join(2)

        assert _join_captured_thread(worker, worker_outcome) is None
        assert _join_captured_thread(acquire_thread, acquire_outcome) is None
        installer.assert_called_once_with("cowsay")
        assert results[0]["content"] == "Package cowsay installed successfully."


def test_closing_apt_stream_after_first_result_preserves_shell_runtime():
    """The package shortcut never takes cancellation ownership of the shell."""
    terminal = Terminal(computer=_bare_computer())
    runtime = SimpleNamespace(stop=mock.Mock(), terminate=mock.Mock())
    predecessor_token = object()
    terminal._active_languages["shell"] = runtime
    terminal._active_run_tokens["shell"] = predecessor_token
    terminal._live_run_tokens.add(predecessor_token)
    with mock.patch.object(terminal, "sudo_install", return_value=True):
        stream = terminal.run("shell", "apt install cowsay", stream=True)
        first = next(stream)
        stream.close()

    assert "installed successfully" in first["content"]
    assert terminal._active_languages["shell"] is runtime
    assert terminal._active_run_tokens["shell"] is predecessor_token
    runtime.stop.assert_not_called()


def test_streaming_run_parses_recipient_markers():
    """_streaming_run() splits @@@RECIPIENT/CONTENT markers into chunk fields."""
    computer = SimpleNamespace(
        import_computer_api=False,
        import_skills=False,
        _has_imported_computer_api=False,
        _has_imported_skills=False,
        verbose=False,
        skills=SimpleNamespace(import_skills=mock.Mock()),
    )
    terminal = Terminal(computer=computer)
    terminal._active_languages["fake"] = SimpleNamespace(
        run=lambda code: iter(
            [
                {
                    "type": "console",
                    "format": "output",
                    "content": "@@@RECIPIENT:user@@@CONTENT:hello@@@END",
                }
            ]
        )
    )
    chunks = list(terminal._streaming_run("fake", "x", display=False))
    assert chunks[0]["recipient"] == "user"
    assert chunks[0]["content"] == "hello"


def test_streaming_run_strips_hide_traceback_marker():
    """_streaming_run() removes traceback text before the @@@HIDE_TRACEBACK@@@ marker."""
    computer = SimpleNamespace(
        import_computer_api=False,
        import_skills=False,
        _has_imported_computer_api=False,
        _has_imported_skills=False,
        verbose=False,
        skills=SimpleNamespace(import_skills=mock.Mock()),
    )
    terminal = Terminal(computer=computer)
    terminal._active_languages["fake"] = SimpleNamespace(
        run=lambda code: iter(
            [
                {
                    "type": "console",
                    "format": "output",
                    "content": "Traceback...\n@@@HIDE_TRACEBACK@@@User-facing error",
                }
            ]
        )
    )
    chunks = list(terminal._streaming_run("fake", "x", display=False))
    assert "Traceback" not in chunks[0]["content"]
    assert "User-facing error" in chunks[0]["content"]


def _bare_computer(**overrides):
    """A computer stand-in with the flags Terminal.run() consults."""
    defaults = dict(
        import_computer_api=False,
        import_skills=False,
        _has_imported_computer_api=False,
        _has_imported_skills=False,
        verbose=False,
        skills=SimpleNamespace(import_skills=mock.Mock()),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_sudo_install_without_sudo_when_apt_succeeds():
    """sudo_install() returns True without prompting when plain apt works."""
    import subprocess

    terminal = Terminal(computer=SimpleNamespace())
    with mock.patch(
        "interpreter.core.computer.terminal.terminal.subprocess.run"
    ) as run:
        assert terminal.sudo_install("cowsay") is True
    run.assert_called_once_with(["apt", "install", "-y", "cowsay"], check=True)


def test_sudo_install_falls_back_to_sudo_password(capsys):
    """sudo_install() retries with sudo -S on CalledProcessError, feeding the password."""
    import subprocess

    terminal = Terminal(computer=SimpleNamespace())
    with mock.patch(
        "interpreter.core.computer.terminal.terminal.subprocess.run",
        side_effect=[
            subprocess.CalledProcessError(1, "apt"),
            mock.Mock(),
        ],
    ) as run, mock.patch(
        "interpreter.core.computer.terminal.terminal.getpass.getpass",
        return_value="pw",
    ):
        assert terminal.sudo_install("cowsay") is True
    assert run.call_args[0][0][:2] == ["sudo", "-S"]
    assert run.call_args[1]["input"] == b"pw"
    assert "Successfully installed cowsay" in capsys.readouterr().out


def test_sudo_install_returns_false_when_sudo_fails(capsys):
    """sudo_install() returns False and reports when both attempts fail."""
    import subprocess

    terminal = Terminal(computer=SimpleNamespace())
    with mock.patch(
        "interpreter.core.computer.terminal.terminal.subprocess.run",
        side_effect=subprocess.CalledProcessError(1, "apt"),
    ), mock.patch(
        "interpreter.core.computer.terminal.terminal.getpass.getpass",
        return_value="pw",
    ):
        assert terminal.sudo_install("cowsay") is False
    assert "Failed to install cowsay" in capsys.readouterr().out


def test_run_reports_failed_apt_install():
    """Terminal.run() reports failure when sudo_install() returns False."""
    terminal = Terminal(computer=_bare_computer())
    with mock.patch.object(terminal, "sudo_install", return_value=False):
        output = terminal.run("shell", "apt install cowsay", stream=False)
    assert "Failed to install package cowsay." in output[0]["content"]


def test_run_imports_computer_api_for_python_once(monkeypatch):
    """Python code mentioning computer triggers one computer-API import run."""
    run = mock.Mock()
    computer = _bare_computer(
        import_computer_api=True,
        run=run,
    )
    terminal = Terminal(computer=computer)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    # Terminal.run() skips the computer-API import when this variable is
    # "False" (the import payload itself sets it to stop recursive imports),
    # so a leaked value would skip the run() this test asserts on. Pin it
    # away to exercise the import path regardless of the environment.
    monkeypatch.delenv("INTERPRETER_COMPUTER_API", raising=False)

    def fake_streaming_run(language, code, display=False, initializations=None):
        for flag_name, initialize in initializations or ():
            initialize()
            setattr(computer, flag_name, True)
        yield {"type": "console", "format": "output", "content": "done"}

    with mock.patch.object(terminal, "_streaming_run", side_effect=fake_streaming_run):
        output = terminal.run("python", "computer.display.view()", stream=False)
    assert computer._has_imported_computer_api is True
    import_code = run.call_args[0][1] if run.call_args[0] else run.call_args[1]["code"]
    assert "INTERPRETER_COMPUTER_API" in import_code
    assert output[0]["content"] == "done"


def test_rejected_computer_api_setup_aborts_before_user_block(monkeypatch):
    """A nested setup run that never submits does not mark setup complete."""
    computer = _bare_computer()
    computer.import_computer_api = True
    computer.run = mock.Mock(return_value=[])
    terminal = Terminal(computer=computer)
    started = []

    def user_run(code):
        started.append(code)
        yield {"type": "console", "format": "output", "content": "user"}

    terminal._active_languages["python"] = SimpleNamespace(
        run=user_run, stop=mock.Mock(), terminate=mock.Mock()
    )
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    monkeypatch.delenv("INTERPRETER_COMPUTER_API", raising=False)

    chunks = list(
        terminal._streaming_run("python", "computer.display.view()", display=False)
    )

    assert chunks == []
    assert started == []
    assert computer._has_imported_computer_api is False
    assert terminal._initializing_flags == {}


def test_run_imports_skills_once_before_python():
    """Python runs import skills exactly once when enabled but not imported."""
    computer = _bare_computer(import_skills=True)
    terminal = Terminal(computer=computer)

    def fake_streaming_run(language, code, display=False, initializations=None):
        for flag_name, initialize in initializations or ():
            initialize()
            setattr(computer, flag_name, True)
        yield {"type": "console", "format": "output", "content": "done"}

    with mock.patch.object(terminal, "_streaming_run", side_effect=fake_streaming_run):
        terminal.run("python", "print(1)", stream=False)
        terminal.run("python", "print(2)", stream=False)
    assert computer._has_imported_skills is True
    computer.skills.import_skills.assert_called_once_with()


def test_run_stream_true_returns_the_generator():
    """Terminal.run(stream=True) hands back _streaming_run's generator unconsumed."""
    terminal = Terminal(computer=_bare_computer())
    with mock.patch.object(
        terminal, "_streaming_run", return_value=iter([{"a": 1}])
    ) as streaming:
        result = terminal.run("python", "print(1)", stream=True)
    streaming.assert_called_once_with("python", "print(1)", display=False)
    assert list(result) == [{"a": 1}]


def test_streaming_run_close_stops_languages():
    """Closing a _streaming_run generator routes GeneratorExit into stop()."""
    terminal = Terminal(computer=_bare_computer())

    def hanging_run(code):
        yield {"type": "console", "format": "output", "content": "x"}
        yield {"type": "console", "format": "output", "content": "y"}

    language = SimpleNamespace(run=hanging_run, stop=mock.Mock())
    terminal._active_languages["fake"] = language
    stream = terminal._streaming_run("fake", "x", display=False)
    assert next(stream)["content"] == "x"
    stream.close()
    language.stop.assert_called_once_with()


def test_stale_streaming_run_close_does_not_stop_replacement_run():
    """A superseded run closing must not interrupt the newer run of the language."""
    terminal = Terminal(computer=_bare_computer())

    def hanging_run(code):
        yield {"type": "console", "format": "output", "content": "x"}
        yield {"type": "console", "format": "output", "content": "y"}

    language = SimpleNamespace(run=hanging_run, stop=mock.Mock())
    terminal._active_languages["fake"] = language
    stream_a = terminal._streaming_run("fake", "a", display=False)
    assert next(stream_a)["content"] == "x"
    stream_b = terminal._streaming_run("fake", "b", display=False)
    assert next(stream_b)["content"] == "x"

    stream_a.close()
    language.stop.assert_not_called()

    stream_b.close()
    language.stop.assert_called_once_with()


def test_stream_close_after_terminate_tolerates_removed_runtime():
    """A stream closed after terminate() neither KeyErrors nor stops a removed language."""
    terminal = Terminal(computer=_bare_computer())

    def hanging_run(code):
        yield {"type": "console", "format": "output", "content": "x"}
        yield {"type": "console", "format": "output", "content": "y"}

    language = SimpleNamespace(
        run=hanging_run, stop=mock.Mock(), terminate=mock.Mock()
    )
    terminal._active_languages["fake"] = language
    stream = terminal._streaming_run("fake", "x", display=False)
    assert next(stream)["content"] == "x"

    terminal.terminate()
    assert "fake" not in terminal._active_run_tokens
    stream.close()
    language.stop.assert_not_called()
    language.terminate.assert_called_once_with()


def test_stream_close_tolerates_runtime_removed_without_token_cleanup():
    """Even a stale token is harmless if the runtime disappeared from the mapping."""
    terminal = Terminal(computer=_bare_computer())

    def hanging_run(code):
        yield {"type": "console", "format": "output", "content": "x"}
        yield {"type": "console", "format": "output", "content": "y"}

    language = SimpleNamespace(run=hanging_run, stop=mock.Mock())
    terminal._active_languages["fake"] = language
    stream = terminal._streaming_run("fake", "x", display=False)
    assert next(stream)["content"] == "x"

    terminal._active_languages.pop("fake")
    stream.close()
    language.stop.assert_not_called()


@pytest.mark.parametrize(
    "close_during_teardown",
    [False, True],
    ids=["stream-open", "stream-closed"],
)
def test_terminate_failure_honors_stream_close_and_skips_closed_token(
    close_during_teardown,
):
    """Failed teardown restores open streams and stops streams closed during it."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    stops = []

    class Runtime:
        def run(self, code):
            yield {"type": "console", "format": "output", "content": "x"}
            yield {"type": "console", "format": "output", "content": "y"}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("teardown interrupted")

        def stop(self):
            acquired = []
            checker = threading.Thread(
                target=lambda: (
                    terminal._run_lock.acquire(),
                    terminal._run_lock.release(),
                    acquired.append(True),
                )
            )
            checker.start()
            checker.join(1)
            assert acquired == [True], "stop() ran while _run_lock was held"
            stops.append("stop")

    runtime = Runtime()
    terminal._active_languages["fake"] = runtime
    stream = terminal._streaming_run("fake", "x", display=False)
    assert next(stream)["content"] == "x"
    token = terminal._active_run_tokens["fake"]
    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)
    if close_during_teardown:
        stream.close()

    allow_terminate.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(worker, outcome)

    if close_during_teardown:
        assert stops == ["stop"]
        assert terminal._active_run_tokens.get("fake") is None
        assert token not in terminal._active_run_tokens.values()
    else:
        assert stops == []
        assert terminal._active_run_tokens["fake"] is token
        stream.close()
        assert stops == ["stop"]
    assert terminal._active_languages.get("fake") is runtime


def test_terminate_failure_restores_live_cancellation_predecessor():
    """A successor finishing during failed teardown leaves the live owner stoppable."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    stops = []

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("teardown interrupted")

        def stop(self):
            stops.append("stop")

    terminal.get_language = lambda language: Runtime
    stream_a = terminal._streaming_run("custom", "a", display=False)
    assert next(stream_a)["content"] == "a"
    token_a = terminal._active_run_tokens["custom"]
    stream_b = terminal._streaming_run("custom", "b", display=False)
    assert next(stream_b)["content"] == "b"
    token_b = terminal._active_run_tokens["custom"]
    assert token_b is not token_a

    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)
    with pytest.raises(StopIteration):
        next(stream_b)

    allow_terminate.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(worker, outcome)

    assert terminal._active_run_tokens["custom"] is token_a
    stream_a.close()
    assert stops == ["stop"]


def test_detached_cleanup_transfers_cancellation_owner_to_live_predecessor():
    """A finishing stream hands detached cancellation ownership to its predecessor."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    stops = []

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("teardown interrupted")

        def stop(self):
            stops.append("stop")

    terminal.get_language = lambda language: Runtime
    stream_a = terminal._streaming_run("custom", "a", display=False)
    assert next(stream_a)["content"] == "a"
    token_a = terminal._active_run_tokens["custom"]
    stream_b = terminal._streaming_run("custom", "b", display=False)
    assert next(stream_b)["content"] == "b"
    token_b = terminal._active_run_tokens["custom"]
    assert token_b is not token_a

    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)
    terminal.terminate()
    allow_terminate.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(worker, outcome)

    runtime = terminal._detached_languages[0][1]
    assert terminal._detached_run_tokens.get(token_b) is runtime
    with pytest.raises(StopIteration):
        next(stream_b)
    assert token_b not in terminal._detached_run_tokens
    assert terminal._detached_run_tokens.get(token_a) is runtime
    assert any(item[1] is runtime for item in terminal._detached_languages)

    stream_a.close()
    assert stops == ["stop"]


def test_failed_teardown_after_owner_closed_transfers_to_live_predecessor():
    """A stream that closed before recovery leaves detached ownership with a live predecessor."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    stops = []

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("teardown interrupted")

        def stop(self):
            stops.append("stop")

    terminal.get_language = lambda language: Runtime
    stream_a = terminal._streaming_run("custom", "a", display=False)
    assert next(stream_a)["content"] == "a"
    token_a = terminal._active_run_tokens["custom"]
    stream_b = terminal._streaming_run("custom", "b", display=False)
    assert next(stream_b)["content"] == "b"
    token_b = terminal._active_run_tokens["custom"]
    assert token_b is not token_a

    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)
    terminal.terminate()
    stream_b.close()
    allow_terminate.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(worker, outcome)

    runtime = terminal._detached_languages[0][1]
    assert terminal._detached_run_tokens.get(token_a) is runtime
    assert token_b not in terminal._detached_run_tokens
    assert stops == ["stop"]

    stream_a.close()
    assert stops == ["stop", "stop"]


def test_terminate_failure_retains_cancellation_for_displaced_runtime():
    """A failed teardown keeps the displaced runtime stoppable by its own stream."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    instances = []

    class Runtime:
        def __init__(self):
            self.label = f"runtime{len(instances) + 1}"
            self.stops = []
            instances.append(self)

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("teardown interrupted")

        def stop(self):
            self.stops.append("stop")

    terminal.get_language = lambda language: Runtime
    stream_a = terminal._streaming_run("custom", "a", display=False)
    assert next(stream_a)["content"] == "a"
    runtime_a = terminal._active_languages["custom"]
    token_a = terminal._active_run_tokens["custom"]
    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)
    stream_b = terminal._streaming_run("custom", "b", display=False)
    assert next(stream_b)["content"] == "b"
    runtime_b = terminal._active_languages["custom"]
    token_b = terminal._active_run_tokens["custom"]
    assert runtime_b is not runtime_a
    allow_terminate.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(worker, outcome)

    assert terminal._active_languages["custom"] is runtime_b
    assert terminal._active_run_tokens["custom"] is token_b
    assert terminal._detached_run_tokens.get(token_a) is runtime_a
    stream_a.close()
    assert runtime_a.stops == ["stop"]
    assert runtime_b.stops == []
    stream_b.close()
    assert runtime_b.stops == ["stop"]


def test_deferred_terminate_recovery_keeps_token_and_predecessor_links():
    """Teardown tokens stay rooted until deferred stop restores the live predecessor."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    stop_seen = []
    stops = []

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("teardown interrupted")

        def stop(self):
            with terminal._run_lock:
                token_b = terminal._active_run_tokens.get("custom")
                stop_seen.append(
                    (
                        token_b,
                        dict(terminal._teardown_run_tokens),
                        dict(terminal._run_predecessors),
                        dict(terminal._active_run_tokens),
                    )
                )
            stops.append("stop")

    terminal.get_language = lambda language: Runtime
    stream_a = terminal._streaming_run("custom", "a", display=False)
    assert next(stream_a)["content"] == "a"
    token_a = terminal._active_run_tokens["custom"]
    stream_b = terminal._streaming_run("custom", "b", display=False)
    assert next(stream_b)["content"] == "b"
    token_b = terminal._active_run_tokens["custom"]

    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)
    stream_b.close()

    allow_terminate.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(worker, outcome)

    assert len(stop_seen) == 1
    _active_before_stop, teardown_tokens, predecessors, _active_tokens = stop_seen[0]
    assert any(token is token_b for token in teardown_tokens)
    assert predecessors.get(token_b) == (token_a, terminal._active_languages["custom"])
    assert terminal._active_run_tokens["custom"] is token_a
    stream_a.close()
    assert stops == ["stop", "stop"]

def test_terminate_failure_stops_closed_stream_before_republishing_runtime():
    """A stream that closes during failed teardown stops before its runtime returns."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    republished_during_stop = []

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("teardown interrupted")

        def stop(self):
            republished_during_stop.append(
                (
                    terminal._active_languages.get("custom") is self,
                    any(
                        item[1] is self
                        for item in terminal._detached_languages
                    ),
                )
            )

    terminal.get_language = lambda language: Runtime
    stream = terminal._streaming_run("custom", "a", display=False)
    assert next(stream)["content"] == "a"
    runtime = terminal._active_languages["custom"]
    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)
    stream.close()
    allow_terminate.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(worker, outcome)

    assert republished_during_stop == [(False, True)]
    assert terminal._active_languages["custom"] is runtime
    assert not any(
        item[1] is runtime for item in terminal._detached_languages
    )


def test_terminate_failure_restores_runtime_when_deferred_stop_raises():
    """A failing deferred stop still restores the runtime for later cleanup."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("teardown interrupted")

        def stop(self):
            raise RuntimeError("stop failed")

    terminal.get_language = lambda language: Runtime
    stream = terminal._streaming_run("custom", "a", display=False)
    assert next(stream)["content"] == "a"
    runtime = terminal._active_languages["custom"]
    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)
    stream.close()
    allow_terminate.set()
    with pytest.raises(RuntimeError, match="stop failed"):
        _join_captured_thread(worker, outcome)

    assert terminal._active_languages["custom"] is runtime


def test_terminate_failure_keeps_successor_created_during_deferred_stop():
    """A successor published while the deferred stop runs remains the active runtime."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    successor = SimpleNamespace(stop=mock.Mock())

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("teardown interrupted")

        def stop(self):
            terminal._active_languages["custom"] = successor
            terminal._active_run_tokens["custom"] = "successor-token"

    terminal.get_language = lambda language: Runtime
    stream = terminal._streaming_run("custom", "a", display=False)
    assert next(stream)["content"] == "a"
    runtime = terminal._active_languages["custom"]
    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)
    stream.close()
    allow_terminate.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(worker, outcome)

    assert terminal._active_languages["custom"] is successor
    assert terminal._active_run_tokens["custom"] == "successor-token"
    assert any(item[1] is runtime for item in terminal._detached_languages)


def test_terminate_failure_does_not_republish_runtime_claimed_by_competing_terminate():
    """Deferred-stop recovery leaves a runtime owned by a competing terminate detached."""
    terminal = Terminal(computer=_bare_computer())
    first_terminate_started = threading.Event()
    allow_first_terminate = threading.Event()
    second_terminate_done = threading.Event()
    stop_started = threading.Event()
    allow_stop = threading.Event()
    terminate_calls = []
    stop_calls = []

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_calls.append(self)
            if len(terminate_calls) == 1:
                first_terminate_started.set()
                assert allow_first_terminate.wait(2)
                raise RuntimeError("teardown interrupted")
            second_terminate_done.set()

        def stop(self):
            stop_calls.append(self)
            stop_started.set()
            assert allow_stop.wait(2)

    terminal.get_language = lambda language: Runtime
    stream = terminal._streaming_run("custom", "a", display=False)
    assert next(stream)["content"] == "a"
    runtime = terminal._active_languages["custom"]
    worker, outcome = _start_captured_thread(terminal.terminate)
    assert first_terminate_started.wait(2)
    stream.close()
    allow_first_terminate.set()
    assert stop_started.wait(2)

    competing_worker, competing_outcome = _start_captured_thread(terminal.terminate)
    assert second_terminate_done.wait(2)
    _join_captured_thread(competing_worker, competing_outcome)

    allow_stop.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(worker, outcome)

    assert terminate_calls == [runtime, runtime]
    assert stop_calls == [runtime]
    assert terminal._active_languages.get("custom") is not runtime
    assert not any(
        item[1] is runtime for item in terminal._detached_languages
    )


def test_deferred_terminate_generation_recheck_keeps_superseded_runtime_detached():
    """A parked recovery from T1 cannot restore a runtime after T2 and T3 terminated."""
    terminal = Terminal(computer=_bare_computer())
    first_terminate_started = threading.Event()
    allow_first_terminate = threading.Event()
    first_stop_started = threading.Event()
    allow_first_stop = threading.Event()
    second_terminate_started = threading.Event()
    allow_second_terminate = threading.Event()
    terminate_calls = []
    stop_calls = []

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_calls.append(self)
            if len(terminate_calls) == 1:
                first_terminate_started.set()
                assert allow_first_terminate.wait(2)
                raise RuntimeError("first teardown failed")
            second_terminate_started.set()
            assert allow_second_terminate.wait(2)
            raise RuntimeError("second teardown failed")

        def stop(self):
            stop_calls.append(self)
            first_stop_started.set()
            assert allow_first_stop.wait(2)

    terminal.get_language = lambda language: Runtime
    stream = terminal._streaming_run("custom", "a", display=False)
    assert next(stream)["content"] == "a"
    runtime = terminal._active_languages["custom"]

    first_worker, first_outcome = _start_captured_thread(terminal.terminate)
    assert first_terminate_started.wait(2)
    stream.close()
    allow_first_terminate.set()
    assert first_stop_started.wait(2)

    second_worker, second_outcome = _start_captured_thread(terminal.terminate)
    assert second_terminate_started.wait(2)
    terminal.terminate()
    allow_second_terminate.set()
    with pytest.raises(RuntimeError, match="second teardown failed"):
        _join_captured_thread(second_worker, second_outcome)

    allow_first_stop.set()
    with pytest.raises(RuntimeError, match="first teardown failed"):
        _join_captured_thread(first_worker, first_outcome)

    assert len(terminate_calls) == 2
    assert stop_calls == [runtime]
    assert terminal._active_languages.get("custom") is None
    assert any(item[1] is runtime for item in terminal._detached_languages)


def test_terminate_skips_none_languages_and_clears():
    """terminate() tolerates None entries and drops every active language."""
    terminal = Terminal(computer=_bare_computer())
    language = mock.Mock()
    terminal._active_languages["real"] = language
    terminal._active_languages["ghost"] = None
    terminal.terminate()
    language.terminate.assert_called_once_with()
    assert terminal._active_languages == {}


@pytest.mark.parametrize(
    "code",
    [
        "apt install git curl",
        "apt install git && echo done",
        "apt install git\npip install requests",
        "apt-get install -y $PACKAGE",
        "apt install -y ${PKG}",
        "apt-get\ninstall git",
    ],
)
def test_apt_install_shortcut_ignores_compound_commands(code):
    """Only a bare one-package `apt install` uses the sudo_install shortcut."""
    terminal = Terminal(computer=_bare_computer())
    seen = []

    def fake_streaming_run(language, sent_code, display=False):
        seen.append((language, sent_code))
        return iter([])

    with mock.patch.object(terminal, "sudo_install") as sudo_install, \
            mock.patch.object(
                terminal, "_streaming_run", side_effect=fake_streaming_run
            ):
        terminal.run("bash", code, stream=False)

    sudo_install.assert_not_called()
    assert seen == [("shell", code)]


def test_terminate_interrupt_preserves_runtime_and_run_token():
    """An interrupted terminate leaves the runtime stoppable by its own stream."""
    terminal = Terminal(computer=_bare_computer())

    def hanging_run(code):
        yield {"type": "console", "format": "output", "content": "x"}
        yield {"type": "console", "format": "output", "content": "y"}

    language = SimpleNamespace(
        run=hanging_run,
        stop=mock.Mock(),
        terminate=mock.Mock(side_effect=KeyboardInterrupt),
    )
    terminal._active_languages["fake"] = language
    stream = terminal._streaming_run("fake", "x", display=False)
    assert next(stream)["content"] == "x"

    with pytest.raises(KeyboardInterrupt):
        terminal.terminate()

    assert terminal._active_languages["fake"] is language
    assert "fake" in terminal._active_run_tokens
    stream.close()
    language.stop.assert_called_once_with()
    assert terminal._active_run_tokens == {}


def test_unstarted_stream_close_revokes_pending_token_and_keeps_active_run():
    """Preparing then closing a successor must not disturb an active run's ownership."""
    terminal = Terminal(computer=_bare_computer())

    def hanging_run(code):
        yield {"type": "console", "format": "output", "content": "x"}
        yield {"type": "console", "format": "output", "content": "y"}

    language = SimpleNamespace(run=hanging_run, stop=mock.Mock())
    terminal._active_languages["fake"] = language
    stream_a = terminal._streaming_run("fake", "a", display=False)
    assert next(stream_a)["content"] == "x"
    stream_b = terminal._streaming_run("fake", "b", display=False)
    assert terminal._pending_run_tokens
    stream_b.close()
    assert terminal._pending_run_tokens == {}
    stream_a.close()
    language.stop.assert_called_once_with()


def test_reset_invalidates_prepared_stream_before_consumption():
    """A stream prepared before reset must not launch a runtime afterward."""
    terminal = Terminal(computer=_bare_computer())
    called = []

    def ever_run(code):
        called.append(code)
        yield {"type": "console", "format": "output", "content": "x"}

    language = SimpleNamespace(run=ever_run, stop=mock.Mock(), terminate=mock.Mock())
    terminal._active_languages["fake"] = language
    stream = terminal._streaming_run("fake", "x", display=False)

    terminal.terminate()

    assert list(stream) == []
    assert called == []
    assert terminal._pending_run_tokens == {}
    assert terminal._active_run_tokens == {}


def test_prepared_stream_invalidated_when_runtime_identity_is_replaced():
    """Consumption checks runtime identity, so a different runtime cannot be launched."""
    terminal = Terminal(computer=_bare_computer())
    old_called = []
    new_called = []

    def old_run(code):
        old_called.append(code)
        yield {"type": "console", "format": "output", "content": "old"}

    def new_run(code):
        new_called.append(code)
        yield {"type": "console", "format": "output", "content": "new"}

    old_runtime = SimpleNamespace(run=old_run, stop=mock.Mock())
    new_runtime = SimpleNamespace(run=new_run, stop=mock.Mock())
    terminal._active_languages["fake"] = old_runtime
    stream = terminal._streaming_run("fake", "x", display=False)
    terminal._active_languages["fake"] = new_runtime

    assert list(stream) == []
    assert old_called == []
    assert new_called == []
    assert terminal._pending_run_tokens == {}


def test_prepared_stream_wrapper_forwards_send_throw_and_close():
    """The prepared-stream wrapper exposes iterator protocol operations and cleanup."""
    terminal = Terminal(computer=_bare_computer())
    stopped = []

    def streaming(code):
        yield {"type": "console", "format": "output", "content": "a"}
        yield {"type": "console", "format": "output", "content": "b"}

    language = SimpleNamespace(
        run=streaming, stop=lambda: stopped.append(True)
    )
    terminal._active_languages["fake"] = language
    stream = terminal._streaming_run("fake", "x", display=False)

    assert stream.send(None)["content"] == "a"
    with pytest.raises(ValueError, match="boom"):
        stream.throw(ValueError("boom"))
    stream.close()


def test_stop_stops_every_registered_language():
    """Terminal.stop() explicitly stops each active runtime."""
    terminal = Terminal(computer=_bare_computer())
    stops = []
    first = SimpleNamespace(stop=lambda: stops.append("first"))
    second = SimpleNamespace(stop=lambda: stops.append("second"))
    terminal._active_languages["first"] = first
    terminal._active_languages["second"] = second

    terminal.stop()

    assert stops == ["first", "second"]


def test_unstarted_stream_throw_revokes_pending_token():
    """Throwing into an unstarted prepared stream must revoke its pending launch token."""
    terminal = Terminal(computer=_bare_computer())

    def ever_run(code):
        yield {"type": "console", "format": "output", "content": "x"}

    language = SimpleNamespace(run=ever_run, stop=mock.Mock())
    terminal._active_languages["fake"] = language
    stream = terminal._streaming_run("fake", "x", display=False)
    assert terminal._pending_run_tokens

    with pytest.raises(ValueError, match="boom"):
        stream.throw(ValueError("boom"))

    assert terminal._pending_run_tokens == {}


@pytest.mark.parametrize("operation", ["close", "throw"])
def test_rejected_prepared_run_operation_preserves_live_runtime_metadata(operation):
    """A concurrent close/throw rejection must not discard a live run's cancellation metadata."""
    terminal = Terminal(computer=_bare_computer())
    entered = threading.Event()
    release = threading.Event()
    chunk = {"type": "console", "format": "output", "content": "done"}

    def blocking_run(code):
        entered.set()
        assert release.wait(5)
        yield chunk

    language = SimpleNamespace(run=blocking_run, stop=mock.Mock())
    terminal._active_languages["fake"] = language
    stream = terminal._streaming_run("fake", "x", display=False)
    results = []
    errors = []

    def advance():
        try:
            results.append(next(stream))
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=advance)
    worker.start()
    try:
        assert entered.wait(5)
        if operation == "close":
            with pytest.raises(ValueError, match="already executing"):
                stream.close()
        else:
            with pytest.raises(ValueError, match="already executing"):
                stream.throw(RuntimeError("interrupt"))
        assert terminal._run_token_runtimes
        assert not language.stop.called
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert errors == []
    assert results == [chunk]
    stream.close()
    language.stop.assert_called_once_with()


def test_begin_run_dispatch_is_acknowledged_before_reset_lock_released():
    """Reset waits for backend dispatch on a claimed run instead of racing it."""
    from tests.helpers import ObservingRLock

    class ConditionAwareObservingRLock(ObservingRLock):
        def _is_owned(self):
            return self._owner == threading.get_ident()

        def locked(self):
            return self._owner is not None

    terminal = Terminal(computer=_bare_computer())
    observing_lock = ConditionAwareObservingRLock()
    terminal._run_lock = observing_lock
    terminal._initialization_condition = threading.Condition(observing_lock)
    dispatch_started = threading.Event()
    allow_dispatch = threading.Event()
    reset_done = threading.Event()
    events = []

    class SlowRuntime:
        def begin_run(self, code, admission):
            def start_backend():
                events.append("start")
                dispatch_started.set()
                assert allow_dispatch.wait(2)
                events.append("started")

            assert admission.dispatch(start_backend)
            return iter(())

        def stop(self):
            pass

        def terminate(self):
            events.append("terminate")

    terminal._active_languages["fake"] = SlowRuntime()
    stream = terminal._streaming_run("fake", "x", display=False)
    worker, worker_outcome = _start_captured_thread(lambda: list(stream))
    assert dispatch_started.wait(2)

    def reset():
        terminal.terminate()
        reset_done.set()

    reset_thread, reset_outcome = _start_captured_thread(reset)
    assert observing_lock.attempted.wait(2)
    assert not reset_done.wait(0.1)
    assert "terminate" not in events
    allow_dispatch.set()
    assert reset_done.wait(2)
    assert _join_captured_thread(worker, worker_outcome) == []
    assert _join_captured_thread(reset_thread, reset_outcome) is None

    assert events == ["start", "started", "terminate"]


def test_streaming_python_initialization_runs_outside_lock_and_reset_revokes_run():
    """A blocked skill import cannot hold the reset lock or submit its main run."""
    computer = _bare_computer(import_skills=True)
    import_started = threading.Event()
    allow_import = threading.Event()

    def import_skills():
        import_started.set()
        assert allow_import.wait(2)

    computer.skills.import_skills = import_skills
    terminal = Terminal(computer=computer)
    submitted = []

    def run(code):
        submitted.append(code)
        yield {"type": "console", "format": "output", "content": "ran"}

    runtime = SimpleNamespace(
        run=run, stop=mock.Mock(), terminate=mock.Mock()
    )
    terminal._active_languages["python"] = runtime
    stream = terminal.run("python", "1+1", stream=True)
    worker_result = Future()

    def consume_stream():
        try:
            worker_result.set_result(list(stream))
        except BaseException as exc:
            worker_result.set_exception(exc)

    worker = threading.Thread(target=consume_stream)
    worker.start()
    assert import_started.wait(2)

    reset_thread, reset_outcome = _start_captured_thread(terminal.terminate)
    assert _join_captured_thread(reset_thread, reset_outcome) is None
    assert terminal._pending_run_tokens == {}
    allow_import.set()
    worker.join(2)

    assert worker_result.result(timeout=2) == []
    assert not worker.is_alive()
    assert submitted == []
    runtime.terminate.assert_called_once_with()


def test_dispatch_returns_false_after_reset_revokes_run():
    """A claimed run admission rejects backend dispatch once reset removes it."""
    terminal = Terminal(computer=_bare_computer())
    admissions = []

    class CapturingRuntime:
        def begin_run(self, code, admission):
            admissions.append(admission)
            return iter(
                [{"type": "console", "format": "output", "content": "held"}]
            )

        def stop(self):
            pass

        def terminate(self):
            pass

    terminal._active_languages["fake"] = CapturingRuntime()
    stream = terminal._streaming_run("fake", "x", display=False)
    assert stream.send(None)["content"] == "held"
    admission = admissions[0]
    called = []
    terminal.terminate()

    assert admission.dispatch(lambda: called.append(True)) is False
    assert called == []
    stream.close()


def test_consume_skips_initializations_when_launch_was_discarded():
    """An abandoned prepared launch never runs its pending initializers."""
    terminal = Terminal(computer=_bare_computer())
    initialized = []
    runtime = SimpleNamespace(
        run=lambda code: iter(()), stop=mock.Mock(), terminate=mock.Mock()
    )
    terminal._active_languages["python"] = runtime
    stream = terminal._streaming_run(
        "python",
        "x",
        display=False,
        initializations=[("_has_imported_skills", lambda: initialized.append(True))],
    )
    terminal.terminate()
    assert list(stream) == []
    assert initialized == []


def test_consume_skips_initialization_already_marked_but_runs_main_code():
    """A flag already set by a racing launch is not initialized twice."""
    computer = _bare_computer()
    computer._has_imported_skills = True
    terminal = Terminal(computer=computer)
    initialized = []

    def run(code):
        yield {"type": "console", "format": "output", "content": "ran"}

    terminal._active_languages["python"] = SimpleNamespace(run=run)
    stream = terminal._streaming_run(
        "python",
        "x",
        display=False,
        initializations=[("_has_imported_skills", lambda: initialized.append(True))],
    )
    assert list(stream) == [{"type": "console", "format": "output", "content": "ran"}]
    assert initialized == []


def test_consume_stops_between_initializations_after_reset():
    """Reset during one initializer prevents later setup and main dispatch."""
    computer = _bare_computer()
    terminal = Terminal(computer=computer)
    calls = []

    def revoke():
        calls.append("first")
        terminal.terminate()

    def second():
        calls.append("second")

    terminal._active_languages["python"] = SimpleNamespace(
        run=lambda code: iter(()), stop=mock.Mock(), terminate=mock.Mock()
    )
    stream = terminal._streaming_run(
        "python",
        "x",
        display=False,
        initializations=[
            ("_has_imported_computer_api", revoke),
            ("_has_imported_skills", second),
        ],
    )
    assert list(stream) == []
    assert calls == ["first"]


def test_custom_language_run_override_is_not_bypassed_by_inherited_begin_run():
    """A subclass overriding run() keeps that hook instead of inherited begin_run."""
    events = []

    class BaseRuntime:
        def begin_run(self, code, admission):
            events.append("begin_run")
            yield {"type": "console", "format": "output", "content": "base"}

        def run(self, code):
            events.append("base_run")
            yield {"type": "console", "format": "output", "content": "base"}

    class CustomRuntime(BaseRuntime):
        def run(self, code):
            events.append("custom_run")
            yield {"type": "console", "format": "output", "content": "custom"}

    terminal = Terminal(computer=_bare_computer())
    terminal._active_languages["custom"] = CustomRuntime()
    chunks = list(terminal._streaming_run("custom", "x", display=False))
    assert chunks[0]["content"] == "custom"
    assert events == ["custom_run"]


def test_instance_run_override_is_not_bypassed_by_inherited_begin_run():
    """An instance-level run() replacement wins over an inherited begin_run hook."""
    events = []

    class Runtime:
        def begin_run(self, code, admission):
            events.append("begin_run")
            yield {"type": "console", "format": "output", "content": "base"}

    runtime = Runtime()

    def instance_run(code):
        events.append("instance_run")
        yield {"type": "console", "format": "output", "content": "instance"}

    runtime.run = instance_run
    terminal = Terminal(computer=_bare_computer())
    terminal._active_languages["custom"] = runtime

    chunks = list(terminal._streaming_run("custom", "x", display=False))

    assert chunks[0]["content"] == "instance"
    assert events == ["instance_run"]


def test_streaming_apt_install_revoked_before_iteration_does_not_start():
    """Resetting pending launches prevents a prepared apt shortcut from installing."""
    terminal = Terminal(computer=_bare_computer())
    with mock.patch.object(terminal, "sudo_install") as installer:
        stream = terminal.run("shell", "apt install cowsay", stream=True)
        terminal.invalidate_pending_runs()
        installer.assert_not_called()
        assert list(stream) == []
    installer.assert_not_called()


def test_streaming_apt_install_retains_result_after_later_dispatch_revokes_it():
    """An installer already blocked in apt reports completion despite later cancellation."""
    terminal = Terminal(computer=_bare_computer())
    entered = threading.Event()
    release = threading.Event()
    submitted = []
    first_chunks = []
    errors = []

    def sudo_install(package):
        entered.set()
        assert release.wait(5)
        return True

    class Runtime:
        name = "Shell"

        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

    terminal.get_language = lambda language: Runtime
    terminal.sudo_install = sudo_install

    def consume_install():
        try:
            first_chunks.extend(
                terminal.run(
                    "shell",
                    "apt install cowsay",
                    stream=True,
                    _on_submit=lambda: submitted.append(True),
                )
            )
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=consume_install)
    worker.start()
    assert entered.wait(5)
    later_chunks = list(terminal.run("shell", "echo later", stream=True))
    release.set()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert errors == []
    assert first_chunks[0]["content"] == "Package cowsay installed successfully."
    assert submitted == [True]
    assert later_chunks[0]["content"] == "echo later"


def test_streaming_apt_install_conversation_reset_revokes_it():
    """Conversation invalidation revokes a prepared apt shortcut owned by that reset."""
    terminal = Terminal(computer=_bare_computer())
    lifecycle = object()
    with mock.patch.object(terminal, "sudo_install") as installer:
        stream = terminal.run(
            "shell",
            "apt install cowsay",
            stream=True,
            conversation_lifecycle=lifecycle,
        )
        terminal.invalidate_conversation_runs()
        assert list(stream) == []
    installer.assert_not_called()


def test_streaming_apt_install_terminate_revokes_it():
    """Terminating the terminal prevents a prepared apt shortcut from installing."""
    terminal = Terminal(computer=_bare_computer())
    with mock.patch.object(terminal, "sudo_install") as installer:
        stream = terminal.run("shell", "apt install cowsay", stream=True)
        terminal.terminate()
        assert list(stream) == []
    installer.assert_not_called()


def test_custom_language_nested_setup_preserves_outer_launch():
    """Nested same-language setup from a custom run does not revoke its outer stream."""
    computer = _bare_computer()
    terminal = Terminal(computer=computer)
    computer.terminal = terminal
    computer.run = terminal.run
    events = []

    class Runtime:
        def __init__(self):
            self.stop = mock.Mock()

        def run(self, code):
            if code == "outer":
                setup = list(computer.run("custom", "setup", stream=False))
                events.append(("setup", setup[0]["content"]))
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "outer output",
                }
            else:
                events.append(("setup_run", code))
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "setup output",
                }

    terminal._active_languages["custom"] = Runtime()
    chunks = list(terminal.run("custom", "outer", stream=True))
    assert events == [("setup_run", "setup"), ("setup", "setup output")]
    assert [chunk["content"] for chunk in chunks] == ["outer output"]


def test_eager_custom_language_nested_setup_preserves_outer_launch():
    """A custom run returning setup after nested calls does not revoke its outer launch."""
    computer = _bare_computer()
    terminal = Terminal(computer=computer)
    computer.terminal = terminal
    computer.run = terminal.run
    events = []

    class Runtime:
        def __init__(self):
            self.stop = mock.Mock()

        def run(self, code):
            if code == "outer":
                setup = list(computer.run("custom", "setup", stream=False))
                events.append(("setup", setup[0]["content"]))
                return iter(
                    [
                        {
                            "type": "console",
                            "format": "output",
                            "content": "outer output",
                        }
                    ]
                )
            events.append(("setup_run", code))
            return iter(
                [
                    {
                        "type": "console",
                        "format": "output",
                        "content": "setup output",
                    }
                ]
            )

    terminal._active_languages["custom"] = Runtime()
    chunks = list(terminal.run("custom", "outer", stream=True))
    assert events == [("setup_run", "setup"), ("setup", "setup output")]
    assert [chunk["content"] for chunk in chunks] == ["outer output"]


def test_active_outer_ancestor_authorizes_nested_grandchild_after_child_yields():
    """A grandchild launched from an active child keeps its other active ancestor."""
    computer = _bare_computer()
    terminal = Terminal(computer=computer)
    computer.run = terminal.run
    events = []

    class Runtime:
        def __init__(self):
            self.stop = mock.Mock()

        def run(self, code):
            if code == "outer":
                child = computer.run("custom", "child", stream=True)
                events.append(("child-first", next(child)["content"]))
                events.append(("child-second", next(child)["content"]))
                try:
                    next(child)
                except StopIteration:
                    pass
                else:
                    raise AssertionError("child stream should finish")
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "outer output",
                }
            elif code == "child":
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "child one",
                }
                grand = computer.run("custom", "grand", stream=False)
                events.append(("grand", [chunk["content"] for chunk in grand]))
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "child two",
                }
            else:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "grand output",
                }

    terminal._active_languages["custom"] = Runtime()
    chunks = list(terminal.run("custom", "outer", stream=True))
    assert events == [
        ("child-first", "child one"),
        ("grand", ["grand output"]),
        ("child-second", "child two"),
    ]
    assert [chunk["content"] for chunk in chunks] == ["outer output"]


def test_unsubmitted_successor_keeps_predecessor_active_token():
    """A superseded unsubmitted stream cannot steal cancellation ownership."""
    terminal = Terminal(computer=_bare_computer())
    entered_second = threading.Event()
    second_ready = threading.Event()
    events = []

    class Runtime:
        def __init__(self):
            self.stop = mock.Mock()

        def begin_run(self, code, admission):
            def stream():
                if code == "first":
                    if admission.dispatch(lambda: events.append("first")):
                        yield {"type": "console", "format": "output", "content": "a"}
                else:
                    entered_second.set()
                    assert second_ready.wait(2)
                    if admission.dispatch(lambda: events.append("second")):
                        yield {"type": "console", "format": "output", "content": "b"}

            return stream()

    runtime = Runtime()
    terminal._active_languages["fake"] = runtime
    stream_a = terminal._streaming_run("fake", "first", display=False)
    assert next(stream_a)["content"] == "a"
    active_token = terminal._active_run_tokens["fake"]
    assert terminal._live_run_tokens == {active_token}

    stream_b = terminal._streaming_run("fake", "second", display=False)
    worker, worker_outcome = _start_captured_thread(lambda: list(stream_b))
    assert entered_second.wait(2)
    terminal.invalidate_pending_runs()
    second_ready.set()
    assert _join_captured_thread(worker, worker_outcome) == []
    assert events == ["first"]
    assert terminal._active_run_tokens["fake"] is active_token
    runtime.stop.assert_not_called()

    stream_a.close()
    runtime.stop.assert_called_once_with()


def test_predecessor_token_survives_successor_interrupt_before_dispatch():
    """Interrupting a successor before backend dispatch preserves the predecessor."""
    terminal = Terminal(computer=_bare_computer())
    events = []

    class Runtime:
        def __init__(self):
            self.stop = mock.Mock()

        def begin_run(self, code, admission):
            def stream():
                if code == "first":
                    if admission.dispatch(lambda: events.append("first")):
                        yield {"type": "console", "format": "output", "content": "a"}
                else:
                    raise KeyboardInterrupt
                    yield  # pragma: no cover

            return stream()

    runtime = Runtime()
    terminal._active_languages["fake"] = runtime
    stream_a = terminal._streaming_run("fake", "first", display=False)
    assert next(stream_a)["content"] == "a"
    active_token = terminal._active_run_tokens["fake"]

    try:
        next(terminal._streaming_run("fake", "second", display=False))
    except KeyboardInterrupt:
        pass
    else:  # pragma: no cover
        raise AssertionError("successor interrupt did not propagate")

    assert terminal._active_run_tokens["fake"] is active_token
    stream_a.close()
    runtime.stop.assert_called_once_with()


def test_completed_middle_run_restores_nearest_live_predecessor():
    """Closing C after B already closed still restores A's cancellation owner."""
    terminal = Terminal(computer=_bare_computer())

    class Runtime:
        def __init__(self):
            self.stop = mock.Mock()

        def begin_run(self, code, admission):
            def stream():
                admission.dispatch(lambda: None)
                yield {"type": "console", "format": "output", "content": code}

            return stream()

    runtime = Runtime()
    terminal._active_languages["fake"] = runtime
    stream_a = terminal._streaming_run("fake", "a", display=False)
    assert next(stream_a)["content"] == "a"
    token_a = terminal._active_run_tokens["fake"]
    stream_b = terminal._streaming_run("fake", "b", display=False)
    assert next(stream_b)["content"] == "b"
    token_b = terminal._active_run_tokens["fake"]
    stream_c = terminal._streaming_run("fake", "c", display=False)
    assert next(stream_c)["content"] == "c"
    token_c = terminal._active_run_tokens["fake"]
    assert len({token_a, token_b, token_c}) == 3

    stream_b.close()
    assert terminal._active_run_tokens["fake"] is token_c
    stream_c.close()
    assert terminal._active_run_tokens["fake"] is token_a
    stream_a.close()
    assert "fake" not in terminal._active_run_tokens
    # Closing C stops C while A is still live, then closing the restored A
    # stops it too; losing the predecessor would skip the second stop.
    assert runtime.stop.call_count == 2


def test_closed_predecessor_chain_is_compacted_during_pruning():
    """Repeated stream handoffs do not retain an unbounded closed predecessor chain."""
    terminal = Terminal(computer=_bare_computer())

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def stop(self):
            pass

    terminal.get_language = lambda language: Runtime
    streams = []
    try:
        for index in range(25):
            stream = terminal._streaming_run("custom", str(index), display=False)
            assert next(stream)["content"] == str(index)
            if streams:
                streams[-1].close()
            streams.append(stream)
        assert len(terminal._run_predecessors) <= 1
    finally:
        if streams:
            streams[-1].close()
    assert terminal._run_predecessors == {}


def test_initializer_flag_marks_completion_only_after_callback_returns():
    """The completed flag stays false and in-progress until the initializer finishes."""
    computer = _bare_computer(import_skills=True)
    started = threading.Event()
    allow = threading.Event()

    def import_skills():
        started.set()
        assert allow.wait(2)

    computer.skills.import_skills = import_skills
    terminal = Terminal(computer=computer)
    runtime = SimpleNamespace(run=lambda code: iter(()), stop=mock.Mock())
    terminal._active_languages["python"] = runtime
    stream = terminal.run("python", "print(1)", stream=True)
    worker, worker_outcome = _start_captured_thread(lambda: list(stream))
    assert started.wait(2)
    with terminal._run_lock:
        assert computer._has_imported_skills is False
        assert "_has_imported_skills" in terminal._initializing_flags

    allow.set()
    assert _join_captured_thread(worker, worker_outcome) == []
    assert computer._has_imported_skills is True
    assert terminal._initializing_flags == {}


def test_rejected_skills_initializer_stays_retryable():
    """A rejected skills setup leaves its completed flag false for the next run."""
    computer = _bare_computer(import_skills=True)
    terminal = Terminal(computer=computer)
    runtime = SimpleNamespace(run=mock.Mock(return_value=iter(())), stop=mock.Mock())
    terminal._active_languages["python"] = runtime
    computer.skills.import_skills.return_value = _SETUP_NOT_SUBMITTED

    assert list(terminal.run("python", "print(1)", stream=True)) == []
    assert computer._has_imported_skills is False
    runtime.run.assert_not_called()

    computer.skills.import_skills.return_value = True
    assert list(terminal.run("python", "print(2)", stream=True)) == []
    assert computer._has_imported_skills is True
    runtime.run.assert_called_once_with("print(2)")


def test_revoked_initializer_clears_claim_and_successor_retries():
    """Reset during an initializer permits the next run to retry that setup."""
    computer = _bare_computer(import_skills=True)
    started = threading.Event()
    allow = threading.Event()
    calls = []

    def import_skills():
        calls.append("start")
        if len(calls) == 1:
            started.set()
            assert allow.wait(2)

    computer.skills.import_skills = import_skills
    terminal = Terminal(computer=computer)
    old_runtime = SimpleNamespace(run=lambda code: iter(()), stop=mock.Mock(), terminate=mock.Mock())
    terminal._active_languages["python"] = old_runtime
    stream = terminal.run("python", "print(1)", stream=True)
    worker, worker_outcome = _start_captured_thread(lambda: list(stream))
    assert started.wait(2)
    terminal.terminate()
    allow.set()
    assert _join_captured_thread(worker, worker_outcome) == []
    assert computer._has_imported_skills is False
    assert terminal._initializing_flags == {}

    new_runtime = SimpleNamespace(run=lambda code: iter(()), stop=mock.Mock(), terminate=mock.Mock())
    terminal._active_languages["python"] = new_runtime
    list(terminal.run("python", "print(2)", stream=True))
    assert len(calls) == 2
    assert computer._has_imported_skills is True
    old_runtime.terminate.assert_called_once_with()


def test_nested_initializer_request_does_not_recreate_terminated_runtime():
    """A nested computer.run after reset is rejected before runtime creation."""
    computer = _bare_computer(import_skills=True)
    terminal = Terminal(computer=computer)
    computer.run = terminal.run
    started = threading.Event()
    allow = threading.Event()

    def import_skills():
        started.set()
        assert allow.wait(2)
        computer.run("python", "print('nested')", stream=False)

    computer.skills.import_skills = import_skills
    old_runtime = SimpleNamespace(run=lambda code: iter(()), stop=mock.Mock(), terminate=mock.Mock())
    terminal._active_languages["python"] = old_runtime
    stream = terminal.run("python", "print('outer')", stream=True)
    worker, worker_outcome = _start_captured_thread(lambda: list(stream))
    assert started.wait(2)
    terminal.terminate()
    allow.set()
    assert _join_captured_thread(worker, worker_outcome) == []
    assert terminal._active_languages == {}
    assert computer._has_imported_skills is False
    old_runtime.terminate.assert_called_once_with()


def test_launch_guard_requires_parent_pending_token_and_active_runtime():
    """Launch authorization fails for a stale parent or mismatched token/runtime."""
    terminal = Terminal(computer=_bare_computer())
    runtime = object()
    token = object()
    parent = _LaunchGuard(terminal, "x", runtime, "parent-token")
    guard = _LaunchGuard(
        terminal, "x", runtime, token, parent_guard=parent
    )

    assert not guard.is_current()

    terminal._pending_run_tokens["x"] = {
        token: runtime,
        "parent-token": runtime,
    }
    terminal._active_languages["x"] = runtime
    assert guard.is_current()

    terminal._pending_run_tokens["x"].pop("parent-token")
    assert not guard.is_current()

    terminal._pending_run_tokens["x"] = {
        token: runtime,
        "parent-token": runtime,
    }
    terminal._pending_run_tokens["x"][token] = object()
    assert not guard.is_current()
    terminal._pending_run_tokens["x"][token] = runtime
    terminal._active_languages["x"] = object()
    assert not guard.is_current()


def test_run_admission_guards_callbacks_until_active_dispatch():
    """Prepared callbacks require pending ownership; active callbacks also require the token."""
    terminal = Terminal(computer=_bare_computer())
    runtime = object()
    token = object()
    admission = _RunAdmission(terminal, "x", runtime, token)
    called = []

    assert not admission.run_if_current(lambda: called.append("current"))
    assert not admission.run_if_active(lambda: called.append("active"))
    terminal._active_languages["x"] = runtime
    terminal._pending_run_tokens["x"] = {token: runtime}
    assert admission.run_if_current(lambda: called.append("current"))
    assert not admission.run_if_active(lambda: called.append("active"))
    terminal._active_run_tokens["x"] = token
    assert admission.run_if_active(lambda: called.append("active"))
    assert called == ["current", "active"]


def test_active_run_admission_survives_parent_token_revocation_after_dispatch():
    """A dispatched child can still cancel after its predecessor token is revoked."""
    terminal = Terminal(computer=_bare_computer())
    runtime = object()
    token = object()
    parent_token = object()
    parent = _LaunchGuard(terminal, "x", runtime, parent_token)
    admission = _RunAdmission(
        terminal, "x", runtime, token, parent_guard=parent
    )
    terminal._pending_run_tokens["x"] = {
        token: runtime,
        parent_token: runtime,
    }
    terminal._active_languages["x"] = runtime

    admission._activate_locked()
    assert terminal._active_run_tokens["x"] is token
    assert admission.is_current()

    # Conversation replacement may revoke the predecessor after the child has
    # already dispatched. Active cancellation must still target the child.
    terminal._pending_run_tokens["x"].pop(parent_token, None)
    assert not admission.is_current()
    cancelled = []
    assert admission.run_if_active(lambda: cancelled.append(True))
    assert cancelled == [True]


def test_run_admission_repeated_activation_preserves_newer_pending_launch():
    """Repeated activation of the same run must not revoke a newer prepared run."""
    terminal = Terminal(computer=_bare_computer())
    runtime = object()
    first_token = object()
    second_token = object()
    terminal._pending_run_tokens["x"] = {
        first_token: runtime,
        second_token: runtime,
    }
    terminal._pending_run_order = {first_token: 1, second_token: 2}
    admission = _RunAdmission(terminal, "x", runtime, first_token)

    admission._activate_locked()
    assert terminal._pending_run_tokens["x"] == {second_token: runtime}
    assert terminal._pending_run_order == {second_token: 2}

    admission._activate_locked()
    assert terminal._pending_run_tokens["x"] == {second_token: runtime}
    assert terminal._pending_run_order == {second_token: 2}
    assert terminal._active_run_tokens["x"] is first_token


def test_run_admission_activation_preserves_waiting_launches_for_setup():
    """Setup dispatch keeps waiting blocks; user dispatch supersedes them."""
    terminal = Terminal(computer=_bare_computer())
    runtime = object()
    parent_runtime = object()
    other_runtime = object()
    token = object()
    parent_token = object()
    other_token = object()
    parent = _LaunchGuard(terminal, "x", parent_runtime, parent_token)
    admission = _RunAdmission(
        terminal, "x", runtime, token, parent_guard=parent
    )
    terminal._pending_run_tokens["x"] = {
        token: runtime,
        parent_token: parent_runtime,
        other_token: other_runtime,
    }

    admission._activate_locked()

    assert terminal._pending_run_tokens["x"] == {
        parent_token: parent_runtime,
        other_token: other_runtime,
    }
    assert terminal._active_run_tokens["x"] is token
    assert admission._previous_run_token is None

    terminal._pending_run_tokens["x"] = {token: runtime}
    admission._activate_locked()
    assert "x" not in terminal._pending_run_tokens
    assert terminal._active_run_tokens["x"] is token

    user_token = object()
    terminal._pending_run_tokens["x"] = {
        user_token: runtime,
        other_token: other_runtime,
    }
    user_admission = _RunAdmission(terminal, "x", runtime, user_token)
    user_admission._activate_locked()
    assert "x" not in terminal._pending_run_tokens
    assert terminal._active_run_tokens["x"] is user_token


def test_admitted_generator_activates_silent_current_start():
    """An empty first step still activates a current admitted generator launch."""
    terminal = Terminal(computer=_bare_computer())
    terminal._run_lock = threading.RLock()
    events = []

    class Admission:
        current = True

        def _is_current_locked(self):
            return self.current

        def _activate_locked(self):
            events.append("activated")

    admission = Admission()
    assert (
        list(
            _admitted_generator_start(
                iter(()), admission, terminal._run_lock
            )
        )
        == []
    )
    assert events == ["activated"]

    revoked = Admission()
    revoked.current = False
    assert (
        list(
            _admitted_generator_start(iter(()), revoked, terminal._run_lock)
        )
        == []
    )
    assert events == ["activated"]

    passive = Admission()
    assert (
        list(
            _admitted_generator_start(
                iter(()), passive, terminal._run_lock, activate=False
            )
        )
        == []
    )
    assert events == ["activated"]


def test_admitted_generator_skips_stale_start_and_activates_current_start():
    """The lazy custom-run wrapper activates only a still-current first iteration."""
    terminal = Terminal(computer=_bare_computer())
    terminal._run_lock = threading.RLock()
    events = []

    class Admission:
        current = False

        def _is_current_locked(self):
            return self.current

        def _activate_locked(self):
            events.append("activated")

    generator = _admitted_generator_start(
        (x for x in [1]), Admission(), terminal._run_lock
    )
    assert list(generator) == []

    current = Admission()
    current.current = True
    generator = _admitted_generator_start((x for x in [1]), current, terminal._run_lock)
    assert list(generator) == [1]
    assert events == ["activated"]


def test_prepared_run_discards_pending_token_on_destructor_failure():
    """Destructor cleanup swallows revocation errors and close always cleans up."""
    discarded = []
    prepared = _PreparedRun((x for x in ()), lambda: discarded.append("discard"))
    prepared.close()
    assert discarded == ["discard"]

    def fail():
        raise RuntimeError("cleanup failed")

    prepared = _PreparedRun((x for x in ()), fail)
    prepared.__del__()
    assert prepared._discard_pending is fail


def test_pending_run_runtime_metadata_survives_other_stream_cleanup():
    """A prepared stream's runtime metadata is retained until cancellation ownership returns."""
    terminal = Terminal(computer=_bare_computer())

    class Runtime:
        def __init__(self):
            self.stop = mock.Mock()

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

    runtime = Runtime()
    terminal._active_languages["fake"] = runtime
    stream_a = terminal._streaming_run("fake", "a", display=False)
    stream_b = terminal._streaming_run("fake", "b", display=False)
    assert list(stream_a) == [
        {"type": "console", "format": "output", "content": "a"}
    ]

    iterator_b = iter(stream_b)
    assert next(iterator_b)["content"] == "b"
    assert list(
        terminal._streaming_run("fake", "c", display=False)
    ) == [{"type": "console", "format": "output", "content": "c"}]
    iterator_b.close()
    runtime.stop.assert_called_once_with()


def test_custom_run_generator_keeps_predecessor_until_first_chunk():
    """Reset during a lazy custom run's first step leaves the predecessor active."""
    terminal = Terminal(computer=_bare_computer())
    second_entered = threading.Event()
    second_release = threading.Event()
    stop = mock.Mock()

    class Runtime:
        def __init__(self):
            self.stop = stop

        def run(self, code):
            if code == "first":
                yield {"type": "console", "format": "output", "content": "first"}
                yield {"type": "console", "format": "output", "content": "more"}
            else:
                second_entered.set()
                assert second_release.wait(2)
                yield {"type": "console", "format": "output", "content": "second"}

    runtime = Runtime()
    terminal._active_languages["custom"] = runtime
    stream_a = terminal._streaming_run("custom", "first", display=False)
    assert next(stream_a)["content"] == "first"
    active_token = terminal._active_run_tokens["custom"]

    results = []
    worker, worker_outcome = _start_captured_thread(
        lambda: results.append(
            list(terminal._streaming_run("custom", "second", display=False))
        )
    )
    assert second_entered.wait(2)
    assert terminal._active_run_tokens["custom"] is active_token

    terminal.invalidate_pending_runs()
    second_release.set()
    assert _join_captured_thread(worker, worker_outcome) is None
    assert results == [[]]
    assert terminal._active_run_tokens["custom"] is active_token
    stop.assert_not_called()

    stream_a.close()
    stop.assert_called_once_with()


def test_custom_run_blocks_outside_launch_lock_and_reset_revokes_it():
    """A blocking eager custom run hook cannot hold the lock reset needs."""
    terminal = Terminal(computer=_bare_computer())
    entered = threading.Event()
    release = threading.Event()
    stop = mock.Mock()
    terminate = mock.Mock()

    class Runtime:
        def __init__(self):
            self.stop = stop
            self.terminate = terminate

        def run(self, code):
            entered.set()
            assert release.wait(2)
            return iter(
                [{"type": "console", "format": "output", "content": "late"}]
            )

    terminal._active_languages["custom"] = Runtime()
    results = []
    worker, worker_outcome = _start_captured_thread(
        lambda: results.append(
            list(terminal._streaming_run("custom", "x", display=False))
        )
    )
    assert entered.wait(2)

    reset_thread, reset_outcome = _start_captured_thread(terminal.terminate)
    assert _join_captured_thread(reset_thread, reset_outcome) is None
    terminate.assert_called_once_with()

    release.set()
    assert _join_captured_thread(worker, worker_outcome) is None
    assert results == [[]]
    stop.assert_not_called()


def test_blocking_language_construction_runs_outside_lock_and_reset_revokes_it():
    """A blocked runtime constructor cannot hold reset or survive a revoked launch."""
    terminal = Terminal(computer=_bare_computer())
    constructor_started = threading.Event()
    allow_constructor = threading.Event()
    terminate = mock.Mock()
    stop = mock.Mock()
    initial_generation = terminal._terminate_generation

    class SlowLanguage:
        name = "Slow"

        def __init__(self, computer):
            constructor_started.set()
            assert allow_constructor.wait(2)
            self.stop = stop
            self.terminate = terminate

        def run(self, code):
            yield {"type": "console", "format": "output", "content": "late"}

    terminal.languages = [SlowLanguage]
    results = []
    worker, worker_outcome = _start_captured_thread(
        lambda: results.append(
            list(
                terminal._streaming_run(
                    "slow",
                    "x",
                    display=False,
                    _launch_is_current=lambda: terminal._terminate_generation
                    == initial_generation,
                )
            )
        )
    )
    assert constructor_started.wait(2)
    reset_thread, reset_outcome = _start_captured_thread(terminal.terminate)
    assert _join_captured_thread(reset_thread, reset_outcome) is None
    assert terminal._terminate_generation != initial_generation
    allow_constructor.set()
    assert _join_captured_thread(worker, worker_outcome) is None
    assert results == [[]]
    terminate.assert_called_once_with()
    stop.assert_not_called()
    assert terminal._active_languages == {}
    assert terminal._pending_run_tokens == {}


def test_python_setup_is_reselected_when_flags_clear_before_consumption():
    """Setup cleared after run() returns is reselected for the consuming runtime."""
    computer = _bare_computer()
    computer.import_skills = True
    computer._has_imported_skills = True
    imported = []
    computer.skills.import_skills = lambda: imported.append(True)
    terminal = Terminal(computer=computer)
    runtime = SimpleNamespace(
        run=lambda code: iter(
            [{"type": "console", "format": "output", "content": "ran"}]
        ),
        stop=mock.Mock(),
        terminate=mock.Mock(),
    )
    terminal._active_languages["python"] = runtime
    stream = terminal.run("python", "print(1)", stream=True)
    # Reset can clear these flags after run() selected its initializers and
    # before the prepared stream starts consuming.
    computer._has_imported_skills = False

    assert list(stream) == [
        {"type": "console", "format": "output", "content": "ran"}
    ]
    assert imported == [True]
    assert computer._has_imported_skills is True


def test_replacement_python_runtime_resets_setup_flags_for_new_kernel():
    """Installing a replacement Python runtime reruns setup while reuse preserves it."""
    computer = _bare_computer()
    computer.import_skills = True
    computer._has_imported_computer_api = True
    computer._has_imported_skills = True
    imported = []
    computer.skills.import_skills = lambda: imported.append(True)
    terminal = Terminal(computer=computer)

    class Runtime:
        name = "Python"

        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": "ran"}

    terminal.get_language = lambda language: Runtime
    stream = terminal.run("python", "print(1)", stream=True)
    assert computer._has_imported_computer_api is False
    assert computer._has_imported_skills is False
    assert list(stream) == [
        {"type": "console", "format": "output", "content": "ran"}
    ]
    assert imported == [True]
    assert computer._has_imported_skills is True

    reused_stream = terminal.run("python", "print(2)", stream=True)
    assert computer._has_imported_skills is True
    assert list(reused_stream) == [
        {"type": "console", "format": "output", "content": "ran"}
    ]
    assert imported == [True]


def test_concurrent_python_run_waits_for_initializer_on_same_runtime(monkeypatch):
    """A second launch cannot dispatch before another launch finishes setup."""
    computer = _bare_computer()
    computer.import_skills = True
    initialized = threading.Event()
    release_initializer = threading.Event()

    def import_skills():
        initialized.set()
        assert release_initializer.wait(2)

    computer.skills.import_skills = import_skills
    terminal = Terminal(computer=computer)
    runs = []

    def run(code):
        runs.append((code, computer._has_imported_skills))
        yield {"type": "console", "format": "output", "content": code}

    runtime = SimpleNamespace(
        run=run, stop=mock.Mock(), terminate=mock.Mock()
    )
    terminal._active_languages["python"] = runtime
    first, first_outcome = _start_captured_thread(
        lambda: list(terminal.run("python", "a", stream=True))
    )
    assert initialized.wait(2)

    second_waiting = threading.Event()
    real_wait = terminal._initialization_condition.wait

    def observed_wait(*args, **kwargs):
        second_waiting.set()
        return real_wait(*args, **kwargs)

    monkeypatch.setattr(
        terminal._initialization_condition, "wait", observed_wait
    )
    second, second_outcome = _start_captured_thread(
        lambda: list(terminal.run("python", "b", stream=True))
    )
    assert second_waiting.wait(2)
    assert runs == []

    release_initializer.set()
    _join_captured_thread(first, first_outcome)
    _join_captured_thread(second, second_outcome)
    assert computer._has_imported_skills is True
    assert runs
    assert all(setup_done for _code, setup_done in runs)


def test_nested_run_rechecks_parent_guard_under_run_lock():
    """A parent that lost ownership before lock acquisition cannot build a runtime."""
    terminal = Terminal(computer=_bare_computer())
    terminal.get_language = mock.Mock(
        side_effect=AssertionError("revoked nested run must not create a runtime")
    )
    parent = SimpleNamespace(
        is_current=lambda: True,
        _is_current_locked=lambda: False,
    )

    assert list(
        terminal._streaming_run("new-language", "code", parent_guard=parent)
    ) == []
    assert terminal._active_languages == {}
    terminal.get_language.assert_not_called()


def test_conversation_invalidation_spares_direct_pending_run():
    """Conversation adoption revokes owned launches but leaves direct callers prepared."""
    computer = _bare_computer()
    interpreter = SimpleNamespace(
        responding=False,
        _conversation_owner=None,
        _conversation_lifecycle=object(),
    )
    computer.interpreter = interpreter
    terminal = Terminal(computer=computer)
    terminal.languages = [_FakeShell]

    direct = terminal._streaming_run("shell", "direct", display=False)
    interpreter.responding = True
    conversation = terminal._streaming_run(
        "shell",
        "conversation",
        display=False,
        conversation_lifecycle=interpreter._conversation_lifecycle,
    )
    assert len(terminal._pending_run_tokens["shell"]) == 2

    terminal.invalidate_conversation_runs()
    assert len(terminal._pending_run_tokens["shell"]) == 1
    assert set(terminal._pending_run_conversations) == set()
    direct.close()
    conversation.close()


def test_conversation_invalidation_drops_empty_language_bucket():
    """Revoking the only conversation launch removes its language bucket."""
    from interpreter.core.computer.terminal.terminal import _guard_chain_tokens

    computer = _bare_computer()
    interpreter = SimpleNamespace(
        responding=False,
        _conversation_owner=None,
        _conversation_lifecycle=object(),
    )
    computer.interpreter = interpreter
    terminal = Terminal(computer=computer)
    terminal.languages = [_FakeShell]
    interpreter.responding = True
    conversation = terminal._streaming_run(
        "shell",
        "conversation",
        display=False,
        conversation_lifecycle=interpreter._conversation_lifecycle,
    )
    assert "shell" in terminal._pending_run_tokens
    terminal.invalidate_conversation_runs()
    assert "shell" not in terminal._pending_run_tokens
    conversation.close()

    root = SimpleNamespace(_run_token="root", _parent_guard=None)
    child = SimpleNamespace(_run_token="child", _parent_guard=root)
    assert _guard_chain_tokens(child) == {"root", "child"}


def test_admitted_generator_stops_empty_and_closes_revoked_generator():
    """The lazy wrapper handles StopIteration and closes generators revoked mid-start."""
    from interpreter.core.computer.terminal.terminal import _admitted_generator_start

    terminal = Terminal(computer=_bare_computer())
    terminal._run_lock = threading.RLock()

    class Admission:
        current = True

        def _is_current_locked(self):
            return self.current

        def _activate_locked(self):
            pass

    assert list(_admitted_generator_start(iter(()), Admission(), terminal._run_lock)) == []

    class RevokingIterator:
        def __init__(self, admission):
            self.admission = admission
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            self.admission.current = False
            return "value"

        def close(self):
            self.closed = True
            raise RuntimeError("close failed")

    class FlippingAdmission(Admission):
        current = True

    admission = FlippingAdmission()
    iterator = RevokingIterator(admission)
    assert list(_admitted_generator_start(iterator, admission, terminal._run_lock)) == []
    assert iterator.closed is True


def test_revoked_generator_close_runs_outside_launch_lock():
    """Revoked generator cleanup does not re-enter the launch lock under the lock."""
    from interpreter.core.computer.terminal.terminal import _admitted_generator_start

    class TrackingLock:
        def __init__(self):
            self._lock = threading.RLock()
            self.depth = 0

        def __enter__(self):
            self._lock.acquire()
            self.depth += 1
            return self

        def __exit__(self, *exc_info):
            self.depth -= 1
            self._lock.release()
            return False

    class Admission:
        current = True

        def _is_current_locked(self):
            return self.current

        def _activate_locked(self):
            pass

    lock = TrackingLock()
    admission = Admission()
    close_depths = []

    class RevokingIterator:
        def __iter__(self):
            return self

        def __next__(self):
            admission.current = False
            return "value"

        def close(self):
            close_depths.append(lock.depth)

    result = list(_admitted_generator_start(RevokingIterator(), admission, lock))
    assert result == []
    assert close_depths == [0]


def test_revoked_custom_stream_close_runs_outside_launch_lock():
    """Closing a revoked non-generator custom stream happens after unlocking."""
    terminal = Terminal(computer=_bare_computer())

    class TrackingLock:
        def __init__(self):
            self._lock = threading.RLock()
            self.depth = 0

        def __enter__(self):
            self._lock.acquire()
            self.depth += 1
            return self

        def __exit__(self, *exc_info):
            self.depth -= 1
            self._lock.release()
            return False

    lock = TrackingLock()
    terminal._run_lock = lock
    close_depths = []

    class Stream:
        def __iter__(self):
            return iter(())

        def close(self):
            close_depths.append(lock.depth)

    class Runtime:
        def run(self, code):
            terminal._pending_run_tokens.pop("custom", None)
            return Stream()

    terminal._active_languages["custom"] = Runtime()

    assert list(terminal._streaming_run("custom", "x", display=False)) == []
    assert close_depths == [0]


def test_stream_close_runs_runtime_stop_outside_launch_lock():
    """A cleanup worker launched by stop() can acquire the terminal lock."""
    terminal = Terminal(computer=_bare_computer())
    shell_runtime = SimpleNamespace(
        run=lambda code: iter(
            [{"type": "console", "format": "output", "content": "cleaned"}]
        )
    )
    terminal._active_languages["shell"] = shell_runtime
    worker_done = threading.Event()
    cleanup_output = []

    class Runtime:
        def run(self, code):
            yield {"type": "console", "format": "output", "content": "x"}

        def stop(self):
            def cleanup():
                cleanup_output.extend(
                    list(terminal.run("shell", "cleanup", stream=False))
                )
                worker_done.set()

            worker = threading.Thread(target=cleanup, daemon=True)
            worker.start()
            worker.join(1)
            assert worker_done.is_set(), "stop() held the launch lock"

    terminal._active_languages["custom"] = Runtime()
    stream = terminal._streaming_run("custom", "x", display=False)
    assert next(stream)["content"] == "x"

    stream.close()
    assert worker_done.is_set()
    assert cleanup_output == [
        {"type": "console", "format": "output", "content": "cleaned"}
    ]


def test_stream_close_gives_successor_a_fresh_runtime_while_stopping():
    """Closing a stream claims its runtime so a successor is never stopped."""
    terminal = Terminal(computer=_bare_computer())
    stop_started = threading.Event()
    allow_stop = threading.Event()
    stopped = []

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def stop(self):
            stopped.append(self)
            stop_started.set()
            assert allow_stop.wait(2)

    terminal.get_language = lambda language: Runtime
    stream = terminal._streaming_run("custom", "old", display=False)
    assert next(stream)["content"] == "old"
    closer, closer_outcome = _start_captured_thread(stream.close)
    assert stop_started.wait(2)
    old_runtime = stopped[0]

    successor = terminal._streaming_run("custom", "new", display=False)
    assert next(successor)["content"] == "new"
    successor_runtime = terminal._active_languages["custom"]
    assert successor_runtime is not old_runtime

    allow_stop.set()
    assert _join_captured_thread(closer, closer_outcome) is None
    successor.close()
    assert old_runtime in stopped
    assert successor_runtime in stopped
    assert stopped.count(old_runtime) == 1


def test_successor_close_does_not_restore_predecessor_token_from_old_runtime():
    """A successor runtime never inherits an old runtime's predecessor token."""
    terminal = Terminal(computer=_bare_computer())
    stop_started = threading.Event()
    allow_stop = threading.Event()

    class Runtime:
        def __init__(self, label="new"):
            self.label = label

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def stop(self):
            if self.label == "old":
                stop_started.set()
                assert allow_stop.wait(2)

    terminal.get_language = lambda language: Runtime
    old_runtime = Runtime("old")
    terminal._active_languages["custom"] = old_runtime
    old_stream = terminal._streaming_run("custom", "old", display=False)
    assert next(old_stream)["content"] == "old"
    closer, closer_outcome = _start_captured_thread(old_stream.close)
    assert stop_started.wait(2)

    successor = terminal._streaming_run("custom", "new", display=False)
    assert next(successor)["content"] == "new"
    successor_runtime = terminal._active_languages["custom"]
    assert successor_runtime is not old_runtime
    assert terminal._active_run_tokens["custom"] is not None

    successor.close()
    assert terminal._active_languages["custom"] is successor_runtime
    assert terminal._active_run_tokens.get("custom") is None

    allow_stop.set()
    assert _join_captured_thread(closer, closer_outcome) is None


def test_inflight_submission_cancellation_keeps_detached_runtime_only():
    """A blocked writer can cancel its detached runtime but not a successor."""
    terminal = Terminal(computer=_bare_computer())
    runtime = object()
    admission = _RunAdmission(terminal, "custom", runtime, object())
    calls = []
    terminal._active_languages["custom"] = runtime
    terminal._detached_languages.append(("custom", runtime))
    terminal._active_languages.pop("custom")

    assert admission.run_if_inflight_submission(lambda: calls.append("run"))
    assert calls == ["run"]

    terminal._active_languages["custom"] = object()
    assert not admission.run_if_inflight_submission(lambda: calls.append("wrong"))
    terminal._active_languages.pop("custom")
    terminal._detached_languages.clear()
    assert not admission.run_if_inflight_submission(lambda: calls.append("wrong"))
    assert calls == ["run"]


def test_detached_runtime_is_terminated_after_successor_replaces_mapping():
    """A superseded stream runtime stays reachable for later terminal teardown."""
    terminal = Terminal(computer=_bare_computer())
    stop_started = threading.Event()
    allow_stop = threading.Event()
    terminated = []

    class Runtime:
        name = "Custom"

        def __init__(self):
            self.label = "new"

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def stop(self):
            if self.label == "old":
                stop_started.set()
                assert allow_stop.wait(2)

        def terminate(self):
            terminated.append(self.label)

    terminal.get_language = lambda language: Runtime
    old_runtime = Runtime()
    old_runtime.label = "old"
    terminal._active_languages["custom"] = old_runtime
    old_stream = terminal._streaming_run("custom", "old", display=False)
    assert next(old_stream)["content"] == "old"
    closer, closer_outcome = _start_captured_thread(old_stream.close)
    assert stop_started.wait(2)

    successor = terminal._streaming_run("custom", "new", display=False)
    assert next(successor)["content"] == "new"
    successor_runtime = terminal._active_languages["custom"]
    assert successor_runtime is not old_runtime

    allow_stop.set()
    assert _join_captured_thread(closer, closer_outcome) is None
    assert any(runtime is old_runtime for _, runtime in terminal._detached_languages)
    terminal.terminate()

    assert sorted(terminated) == ["new", "old"]
    assert terminal._detached_languages == []
    successor.close()


def test_terminate_during_stream_close_does_not_restore_claimed_runtime():
    """A closing stream must not restore a runtime that terminate already claimed."""
    terminal = Terminal(computer=_bare_computer())
    stop_started = threading.Event()
    allow_stop = threading.Event()
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    created = []

    class Runtime:
        name = "Custom"

        def __init__(self):
            self.labels = []
            created.append(self)

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def stop(self):
            stop_started.set()
            assert allow_stop.wait(2)

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)

    terminal.get_language = lambda language: Runtime
    old_runtime = Runtime()
    terminal._active_languages["custom"] = old_runtime
    old_stream = terminal._streaming_run("custom", "old", display=False)
    assert next(old_stream)["content"] == "old"

    closer, closer_outcome = _start_captured_thread(old_stream.close)
    assert stop_started.wait(2)
    resetter, resetter_outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)

    allow_stop.set()
    assert _join_captured_thread(closer, closer_outcome) is None
    allow_terminate.set()
    assert _join_captured_thread(resetter, resetter_outcome) is None

    assert "custom" not in terminal._active_languages
    assert terminal._active_run_tokens.get("custom") is None
    successor = terminal._streaming_run("custom", "new", display=False)
    assert next(successor)["content"] == "new"
    assert terminal._active_languages["custom"] is not old_runtime
    assert len(created) == 2
    successor.close()


def test_prepared_launch_detached_for_teardown_reports_clear_error():
    """A launch consumed while its runtime is detached announces rejection instead of [].

    Block B is prepared while block A owns the runtime. A's close detaches the
    runtime for stop(), and consuming B during that teardown window must emit
    an explicit console error without waiting for the custom stop hook.
    """
    terminal = Terminal(computer=_bare_computer())
    stop_started = threading.Event()
    allow_stop = threading.Event()
    ran = []

    class Runtime:
        name = "Custom"

        def __init__(self):
            pass

        def run(self, code):
            ran.append(code)
            yield {"type": "console", "format": "output", "content": code}

        def stop(self):
            stop_started.set()
            assert allow_stop.wait(2)

    terminal.get_language = lambda language: Runtime
    block_a = terminal._streaming_run("custom", "A", display=False)
    assert next(block_a)["content"] == "A"
    block_b = terminal._streaming_run("custom", "B", display=False)

    closer, closer_outcome = _start_captured_thread(block_a.close)
    assert stop_started.wait(2)

    result = list(block_b)
    allow_stop.set()
    assert _join_captured_thread(closer, closer_outcome) is None

    assert result == [
        {
            "type": "console",
            "format": "output",
            "content": (
                "Could not submit code: the runtime was detached for teardown "
                "before this launch could start."
            ),
        }
    ]
    assert ran == ["A"]


def test_terminate_retains_pending_runtime_when_successor_occupies_slot():
    """A teardown failure keeps a displaced runtime reachable for later cleanup."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    terminated = []
    created = []

    class SuccessorRuntime:
        def __init__(self):
            created.append(self)

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminated.append("successor")

    class OldRuntime:
        failed = False

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            if not OldRuntime.failed:
                OldRuntime.failed = True
                raise RuntimeError("teardown interrupted")
            terminated.append("old")

    old_runtime = OldRuntime()
    terminal.get_language = lambda language: SuccessorRuntime
    terminal._active_languages["custom"] = old_runtime
    resetter, resetter_outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)

    successor = terminal._streaming_run("custom", "new", display=False)
    assert next(successor)["content"] == "new"
    successor_runtime = created[-1]
    successor_token = terminal._active_run_tokens["custom"]

    allow_terminate.set()
    with pytest.raises(RuntimeError, match="teardown interrupted"):
        _join_captured_thread(resetter, resetter_outcome)
    assert terminal._active_languages["custom"] is successor_runtime
    assert terminal._active_run_tokens["custom"] is successor_token
    assert any(runtime is old_runtime for _, runtime in terminal._detached_languages)

    terminal.terminate()
    assert sorted(terminated) == ["old", "successor"]
    assert terminal._detached_languages == []
    successor.close()


def test_terminate_runs_hooks_outside_launch_lock():
    """A runtime terminate hook can wait on a cleanup run without deadlocking."""
    terminal = Terminal(computer=_bare_computer())

    class CleanupRuntime:
        name = "other"

        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": "cleaned"}

        def stop(self):
            pass

    worker_done = threading.Event()
    cleanup_output = []

    class Runtime:
        def run(self, code):
            yield {"type": "console", "format": "output", "content": "x"}

        def terminate(self):
            def cleanup():
                cleanup_output.extend(
                    list(terminal.run("other", "cleanup", stream=False))
                )
                worker_done.set()

            worker = threading.Thread(target=cleanup, daemon=True)
            worker.start()
            worker.join(1)
            assert worker_done.is_set(), "terminate() held the launch lock"

    terminal.get_language = lambda language: CleanupRuntime
    terminal._active_languages["custom"] = Runtime()
    terminal.terminate()
    assert worker_done.is_set()
    assert cleanup_output == [
        {"type": "console", "format": "output", "content": "cleaned"}
    ]


def test_terminate_does_not_remove_successor_runtime_started_during_hook():
    """A runtime installed during teardown keeps its mapping and active token."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    created = []

    class SuccessorRuntime:
        def __init__(self):
            created.append(self)

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def stop(self):
            pass

    class OldRuntime:
        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)

    terminal.get_language = lambda language: SuccessorRuntime
    terminal._active_languages["custom"] = OldRuntime()
    resetter, resetter_outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)

    successor = terminal._streaming_run("custom", "new", display=False)
    assert next(successor)["content"] == "new"
    successor_runtime = created[-1]
    successor_token = terminal._active_run_tokens["custom"]

    allow_terminate.set()
    assert _join_captured_thread(resetter, resetter_outcome) is None
    assert terminal._active_languages["custom"] is successor_runtime
    assert terminal._active_run_tokens["custom"] is successor_token
    successor.close()


def test_streaming_sudo_install_yields_failure_when_installer_fails():
    """A failed streaming sudo_install reports a failure chunk instead of success."""
    terminal = Terminal(computer=_bare_computer())
    with mock.patch.object(terminal, "sudo_install", return_value=False) as installer:
        chunks = list(terminal._streaming_sudo_install("cowsay"))
    installer.assert_called_once_with("cowsay")
    assert chunks == [
        {
            "type": "console",
            "format": "output",
            "content": "Failed to install package cowsay.",
        }
    ]


def test_run_forwards_on_submit_callback_and_invokes_it():
    """A run's _on_submit callback is forwarded to _streaming_run and fired once."""
    terminal = Terminal(computer=_bare_computer())
    chunk = {"type": "console", "format": "output", "content": "done"}
    runtime = SimpleNamespace(run=lambda code: iter([chunk]), stop=mock.Mock())
    terminal._active_languages["custom"] = runtime
    submitted = []

    stream = terminal.run(
        "custom",
        "x",
        stream=True,
        _on_submit=lambda: submitted.append(True),
    )
    assert list(stream) == [chunk]
    assert submitted == [True]


def test_computer_api_initializer_aborts_when_settings_change_before_run(monkeypatch):
    """A queued computer-API initializer returns False if its setting is disabled."""
    monkeypatch.delenv("INTERPRETER_COMPUTER_API", raising=False)
    computer = _bare_computer(import_computer_api=True)
    terminal = Terminal(computer=computer)
    initializations = dict(
        terminal._python_initializations("python", "computer.display.view()")
    )
    computer.import_computer_api = False
    assert initializations["_has_imported_computer_api"]() is False


def test_skills_initializer_aborts_when_skills_disabled_before_run():
    """A queued skills initializer returns False if import_skills was turned off."""
    computer = _bare_computer(import_skills=True)
    terminal = Terminal(computer=computer)
    initializations = dict(
        terminal._python_initializations("python", "print(1)")
    )
    computer.import_skills = False
    assert initializations["_has_imported_skills"]() is False


def test_computer_api_initializer_returns_true_when_nested_run_submits(monkeypatch):
    """A computer-API initializer succeeds once its nested run invokes _on_submit."""
    monkeypatch.delenv("INTERPRETER_COMPUTER_API", raising=False)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    computer = _bare_computer(import_computer_api=True)

    def fake_run(language, code, display=False, _on_submit=None):
        assert language == "python" and code and display is False
        _on_submit()

    computer.run = fake_run
    terminal = Terminal(computer=computer)
    initializations = dict(
        terminal._python_initializations("python", "computer.display.view()")
    )
    assert initializations["_has_imported_computer_api"]() is True


def test_computer_api_initializer_succeeds_for_silent_custom_run_generator(
    monkeypatch,
):
    """A silent custom run generator reports the computer-API initializer as submitted."""
    monkeypatch.delenv("INTERPRETER_COMPUTER_API", raising=False)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    computer = _bare_computer(import_computer_api=True)
    terminal = Terminal(computer=computer)
    custom_terminal = Terminal(computer=_bare_computer())

    class Runtime:
        def run(self, code):
            if False:
                yield None

        def stop(self):
            pass

    custom_terminal._active_languages["custom"] = Runtime()

    def fake_run(language, code, display=False, _on_submit=None):
        assert language == "python" and display is False
        list(
            custom_terminal._streaming_run(
                "custom",
                code,
                display=display,
                on_submit=_on_submit,
            )
        )

    computer.run = fake_run
    initializations = dict(
        terminal._python_initializations("python", "computer.display.view()")
    )
    assert initializations["_has_imported_computer_api"]() is True


def test_streaming_run_parent_guard_revoked_between_prepare_and_consume():
    """A parent revoked before consumption prevents dispatch without running code."""
    terminal = Terminal(computer=_bare_computer())
    ran = []
    runtime = SimpleNamespace(
        run=lambda code: ran.append(code) or iter(()), stop=mock.Mock()
    )
    terminal._active_languages["custom"] = runtime

    class Parent:
        current = True

        def _is_current_locked(self):
            return self.current

    parent = Parent()
    stream = terminal._streaming_run(
        "custom", "x", display=False, parent_guard=parent
    )
    parent.current = False
    assert list(stream) == []
    assert ran == []


def test_reentrant_initializer_claim_skips_setup_in_same_launch_chain():
    """A nested run from an initializer reuses the active claim instead of waiting."""
    computer = _bare_computer(import_skills=True)
    terminal = Terminal(computer=computer)
    runtime = SimpleNamespace(
        run=lambda code: iter(
            [{"type": "console", "format": "output", "content": code}]
        ),
        stop=mock.Mock(),
        terminate=mock.Mock(),
    )
    terminal._active_languages["python"] = runtime
    nested = []

    def import_skills():
        nested.extend(terminal.run("python", "nested", stream=False))

    computer.skills.import_skills = import_skills
    result = terminal.run("python", "outer", stream=False)
    assert nested == [{"type": "console", "format": "output", "content": "nested"}]
    assert result == [{"type": "console", "format": "output", "content": "outer"}]
    assert computer._has_imported_skills is True


def test_prepared_python_launch_rejected_when_runtime_detached_for_teardown():
    """A python launch whose runtime is detached during teardown reports the rejection."""
    terminal = Terminal(computer=_bare_computer())
    runtime = SimpleNamespace(run=lambda code: iter(()), stop=mock.Mock())
    terminal._active_languages["python"] = runtime
    stream = terminal._streaming_run("python", "x", display=False)
    with terminal._run_lock:
        terminal._active_languages.pop("python")
        terminal._detached_languages.append(("python", runtime))

    assert list(stream) == [
        {
            "type": "console",
            "format": "output",
            "content": (
                "Could not submit code: the runtime was detached for teardown "
                "before this launch could start."
            ),
        }
    ]


def test_initializer_run_rejected_when_launch_detached_before_callback():
    """Detaching the runtime after initializer selection rejects the launch before running it."""
    terminal = Terminal(computer=_bare_computer())
    runtime = SimpleNamespace(run=lambda code: iter(()), stop=mock.Mock())
    terminal._active_languages["custom"] = runtime
    initialized = []

    class DetachingParent:
        calls = 0
        _run_token = object()
        _parent_guard = None

        def _is_current_locked(self):
            self.calls += 1
            if self.calls >= 3:
                with terminal._run_lock:
                    terminal._active_languages.pop("custom", None)
                    terminal._detached_languages.append(("custom", runtime))
                return False
            return True

    def initializer():
        initialized.append(True)

    stream = terminal._streaming_run(
        "custom",
        "x",
        display=False,
        initializations=[("_has_imported_computer_api", initializer)],
        parent_guard=DetachingParent(),
    )
    chunks = list(stream)
    assert initialized == []
    assert chunks[0]["content"].startswith("Could not submit code:")


def test_initializer_completion_rejected_when_detached_during_callback():
    """Detaching the runtime while an initializer runs rejects the launch after it returns."""
    computer = _bare_computer()
    terminal = Terminal(computer=computer)
    runtime = SimpleNamespace(run=lambda code: iter(()), stop=mock.Mock())
    terminal._active_languages["custom"] = runtime

    def initializer():
        with terminal._run_lock:
            terminal._active_languages.pop("custom", None)
            terminal._detached_languages.append(("custom", runtime))
        return False

    stream = terminal._streaming_run(
        "custom",
        "x",
        display=False,
        initializations=[("_has_imported_computer_api", initializer)],
    )
    chunks = list(stream)
    assert chunks[0]["content"].startswith("Could not submit code:")
    assert computer._has_imported_computer_api is False
    assert terminal._initializing_flags == {}


def test_custom_runtime_revoked_before_invocation_reports_teardown():
    """A custom runtime detached after admission creation yields the teardown error."""
    terminal = Terminal(computer=_bare_computer())
    ran = []

    class Runtime:
        @property
        def begin_run(self):
            with terminal._run_lock:
                terminal._active_languages.pop("custom", None)
                terminal._detached_languages.append(("custom", self))
            return None

        def run(self, code):
            ran.append(code)
            return iter(())

    runtime = Runtime()
    terminal._active_languages["custom"] = runtime
    chunks = list(terminal._streaming_run("custom", "x", display=False))
    assert ran == []
    assert chunks[0]["content"].startswith("Could not submit code:")


def test_eager_custom_stream_revoked_and_teardown_close_error_swallowed():
    """An eager stream closed after revocation swallows close errors and reports teardown."""
    terminal = Terminal(computer=_bare_computer())

    class EagerStream:
        def __iter__(self):
            return iter(())

        def close(self):
            raise RuntimeError("close failed")

    def run(code):
        with terminal._run_lock:
            terminal._active_languages.pop("custom", None)
            terminal._detached_languages.append(("custom", runtime))
        return EagerStream()

    runtime = SimpleNamespace(run=run, stop=mock.Mock())
    terminal._active_languages["custom"] = runtime
    chunks = list(terminal._streaming_run("custom", "x", display=False))
    assert chunks[0]["content"].startswith("Could not submit code:")


def test_streaming_run_emits_teardown_error_after_empty_rejected_iterator():
    """An empty iterator whose teardown rejection is observed still yields an explicit error."""
    terminal = Terminal(computer=_bare_computer())

    class Runtime:
        def begin_run(self, code, admission):
            runtime = self

            class EmptyIterator:
                def __iter__(self):
                    return self

                def __next__(self):
                    with terminal._run_lock:
                        terminal._active_languages.pop("custom", None)
                        terminal._detached_languages.append(("custom", runtime))
                    admission._is_current_locked()
                    raise StopIteration

            return EmptyIterator()

        def stop(self):
            pass

    terminal._active_languages["custom"] = Runtime()
    chunks = list(terminal._streaming_run("custom", "x", display=False))
    assert chunks == [
        {
            "type": "console",
            "format": "output",
            "content": (
                "Could not submit code: the runtime was detached for teardown "
                "before this launch could start."
            ),
        }
    ]


def test_initializer_exception_releases_claim_in_finally():
    """An initializer exception clears its in-progress claim and notifies waiters."""
    computer = _bare_computer()
    terminal = Terminal(computer=computer)
    runtime = SimpleNamespace(run=lambda code: iter(()), stop=mock.Mock())
    terminal._active_languages["custom"] = runtime

    def failing_initializer():
        raise RuntimeError("setup failed")

    stream = terminal._streaming_run(
        "custom",
        "x",
        display=False,
        initializations=[("_has_imported_computer_api", failing_initializer)],
    )
    with pytest.raises(RuntimeError, match="setup failed"):
        list(stream)
    assert terminal._initializing_flags == {}
    assert terminal._pending_run_tokens == {}


def test_stop_skips_duplicate_runtime_active_and_detached():
    """stop() stops a runtime once even when it is both active and detached."""
    terminal = Terminal(computer=_bare_computer())
    runtime = SimpleNamespace(stop=mock.Mock())
    terminal._active_languages["a"] = runtime
    terminal._detached_languages.append(("a", runtime))

    terminal.stop()

    runtime.stop.assert_called_once_with()


def test_terminate_claims_detached_runtime_only_once():
    """terminate() does not duplicate a runtime that is both active and detached."""
    terminal = Terminal(computer=_bare_computer())
    runtime = SimpleNamespace(terminate=mock.Mock())
    terminal._active_languages["a"] = runtime
    terminal._detached_languages.append(("a", runtime))

    terminal.terminate()

    runtime.terminate.assert_called_once_with()
    assert terminal._active_languages == {}
    assert terminal._detached_languages == []


def test_terminate_interrupt_retains_detached_runtime():
    """An interrupted terminate keeps failed detached claims reachable for later cleanup."""
    terminal = Terminal(computer=_bare_computer())
    runtime = SimpleNamespace(
        terminate=mock.Mock(side_effect=RuntimeError("teardown interrupted"))
    )
    terminal._detached_languages.append(("detached", runtime))

    with pytest.raises(RuntimeError, match="teardown interrupted"):
        terminal.terminate()
    assert terminal._detached_languages == [("detached", runtime)]


def test_run_rejects_cached_runtime_removed_before_registration():
    """A cached runtime removed by concurrent terminate is not republished."""
    terminal = Terminal(computer=_bare_computer())
    runtime = SimpleNamespace(
        run=mock.Mock(return_value=iter(())),
        terminate=mock.Mock(),
    )

    class RacingActive(dict):
        def get(self, key, default=None):
            value = super().get(key, default)
            if key == "custom" and value is runtime:
                super().pop(key, None)
            return value

    terminal._active_languages = RacingActive({"custom": runtime})
    terminal.get_language = mock.Mock(
        side_effect=AssertionError("must not construct a replacement runtime")
    )

    stream = terminal._streaming_run("custom", "x", display=False)

    assert list(stream) == []
    assert "custom" not in terminal._active_languages
    terminal.get_language.assert_not_called()
    runtime.run.assert_not_called()
    runtime.terminate.assert_not_called()


def test_rejected_runtime_cleanup_failure_stays_detached_until_retry():
    """A rejected runtime whose cleanup fails remains reachable for later teardown."""
    terminal = Terminal(computer=_bare_computer())

    class Runtime:
        def __init__(self):
            self.terminations = 0

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            self.terminations += 1
            if self.terminations == 1:
                raise RuntimeError("cleanup failed")

    terminal.get_language = lambda language: Runtime

    stream = terminal._streaming_run(
        "custom",
        "x",
        display=False,
        _launch_is_current=lambda: False,
    )

    assert list(stream) == []
    assert len(terminal._detached_languages) == 1
    _, runtime = terminal._detached_languages[0]
    assert runtime.terminations == 1

    terminal.terminate()

    assert runtime.terminations == 2
    assert terminal._detached_languages == []


def test_interrupted_rejected_runtime_cleanup_stays_detached():
    """An interrupted rejected-runtime cleanup stays tracked for a later terminate."""
    terminal = Terminal(computer=_bare_computer())

    class Runtime:
        def __init__(self):
            self.terminations = 0

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            self.terminations += 1
            if self.terminations == 1:
                raise KeyboardInterrupt

    terminal.get_language = lambda language: Runtime

    with pytest.raises(KeyboardInterrupt):
        terminal._streaming_run(
            "custom",
            "x",
            display=False,
            _launch_is_current=lambda: False,
        )

    assert len(terminal._detached_languages) == 1
    _, runtime = terminal._detached_languages[0]
    assert runtime.terminations == 1

    terminal.terminate()

    assert runtime.terminations == 2
    assert terminal._detached_languages == []


def test_run_admission_detached_runtime_marks_rejected_for_teardown():
    """An admission whose runtime is detached records the teardown rejection."""
    terminal = Terminal(computer=_bare_computer())
    runtime = object()
    token = object()
    terminal._pending_run_tokens["x"] = {token: runtime}
    terminal._detached_languages.append(("x", runtime))
    admission = _RunAdmission(terminal, "x", runtime, token)

    assert admission.is_current() is False
    assert admission.rejected_for_teardown() is True


def test_admitted_generator_swallows_close_error_in_finally():
    """Closing a generator in the wrapper's finally swallows close exceptions."""
    terminal = Terminal(computer=_bare_computer())

    class Admission:
        def _is_current_locked(self):
            return True

        def _activate_locked(self):
            pass

    class Iterator:
        def __init__(self):
            self.count = 0
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            if self.count == 0:
                self.count += 1
                return "value"
            raise StopIteration

        def close(self):
            self.closed = True
            raise RuntimeError("close failed")

    iterator = Iterator()
    chunks = list(
        _admitted_generator_start(iterator, Admission(), terminal._run_lock)
    )
    assert chunks == ["value"]
    assert iterator.closed is True


def test_streaming_run_display_prints_chunk_content(capsys):
    """display=True prints each non-empty, non-active-line chunk to stdout."""
    terminal = Terminal(computer=_bare_computer())
    runtime = SimpleNamespace(
        run=lambda code: iter(
            [
                {"type": "console", "format": "output", "content": "shown"},
                {"type": "console", "format": "active_line", "content": "hidden"},
            ]
        ),
        stop=mock.Mock(),
    )
    terminal._active_languages["fake"] = runtime
    chunks = list(terminal._streaming_run("fake", "x", display=True))
    assert len(chunks) == 2
    assert capsys.readouterr().out == "shown"


def test_on_submit_waits_for_backend_acceptance():
    """A revoked backend launch that yields nothing does not report submission."""
    terminal = Terminal(computer=_bare_computer())
    submitted = []

    class Runtime:
        def begin_run(self, code, admission):
            runtime = self

            class EmptyIterator:
                def __iter__(self):
                    return self

                def __next__(self):
                    with terminal._run_lock:
                        terminal._active_languages.pop("custom", None)
                        terminal._detached_languages.append(("custom", runtime))
                    admission._is_current_locked()
                    raise StopIteration

            return EmptyIterator()

        def stop(self):
            pass

    terminal._active_languages["custom"] = Runtime()
    chunks = list(
        terminal._streaming_run(
            "custom",
            "x",
            display=False,
            on_submit=lambda: submitted.append(True),
        )
    )

    assert submitted == []
    assert chunks[0]["content"].startswith("Could not submit code:")


def test_on_submit_ignores_failure_diagnostic_before_backend_acceptance():
    """A diagnostic chunk from an unaccepted launch does not report submission."""
    terminal = Terminal(computer=_bare_computer())
    submitted = []

    class Runtime:
        def begin_run(self, code, admission):
            yield {
                "role": "computer",
                "type": "console",
                "format": "output",
                "content": "backend rejected launch",
            }

        def stop(self):
            pass

    terminal._active_languages["custom"] = Runtime()
    chunks = list(
        terminal._streaming_run(
            "custom",
            "x",
            display=False,
            on_submit=lambda: submitted.append(True),
        )
    )

    assert submitted == []
    assert chunks == [
        {
            "role": "computer",
            "type": "console",
            "format": "output",
            "content": "backend rejected launch",
        }
    ]


def test_on_submit_acknowledges_silent_custom_run_generator():
    """A silent custom run() generator still reports submission once."""
    terminal = Terminal(computer=_bare_computer())
    submitted = []

    class Runtime:
        def run(self, code):
            if False:
                yield None

        def stop(self):
            pass

    terminal._active_languages["custom"] = Runtime()
    chunks = list(
        terminal._streaming_run(
            "custom",
            "x",
            display=False,
            on_submit=lambda: submitted.append(True),
        )
    )

    assert chunks == []
    assert submitted == [True]


def test_on_submit_acknowledges_accepted_empty_backend_start():
    """An accepted backend launch with no output still reports submission once."""
    terminal = Terminal(computer=_bare_computer())
    submitted = []

    class Runtime:
        def begin_run(self, code, admission):
            admission.dispatch(lambda: None)
            if False:
                yield None

        def stop(self):
            pass

    terminal._active_languages["custom"] = Runtime()
    chunks = list(
        terminal._streaming_run(
            "custom",
            "x",
            display=False,
            on_submit=lambda: submitted.append(True),
        )
    )

    assert chunks == []
    assert submitted == [True]


def test_terminate_interrupt_restores_python_runtime_setup_flags():
    """Interrupted terminate restores the old Python runtime's imported setup flags."""
    computer = _bare_computer()
    computer._has_imported_computer_api = True
    computer._has_imported_skills = True
    terminal = Terminal(computer=computer)
    runtime = SimpleNamespace(
        terminate=mock.Mock(side_effect=KeyboardInterrupt)
    )
    terminal._active_languages["python"] = runtime

    with pytest.raises(KeyboardInterrupt):
        terminal.terminate()

    assert terminal._active_languages["python"] is runtime
    assert computer._has_imported_computer_api is True
    assert computer._has_imported_skills is True


def test_terminate_interrupt_keeps_replacement_python_setup_flags():
    """Restoring an interrupted claim cannot overwrite a newer runtime's flags."""
    computer = _bare_computer()
    computer._has_imported_computer_api = True
    computer._has_imported_skills = True
    terminal = Terminal(computer=computer)
    replacement = SimpleNamespace(terminate=mock.Mock())

    def replace_during_teardown():
        terminal._active_languages["python"] = replacement
        computer._has_imported_computer_api = False
        computer._has_imported_skills = False
        raise KeyboardInterrupt

    runtime = SimpleNamespace(
        terminate=mock.Mock(side_effect=replace_during_teardown)
    )
    terminal._active_languages["python"] = runtime

    with pytest.raises(KeyboardInterrupt):
        terminal.terminate()

    assert terminal._active_languages["python"] is replacement
    assert computer._has_imported_computer_api is False
    assert computer._has_imported_skills is False


def test_sudo_install_streaming_reports_submission_without_activating_runtime():
    """Installer streaming acknowledges its callback while preserving shell activation."""
    terminal = Terminal(computer=_bare_computer())
    submitted = []
    with mock.patch.object(terminal, "sudo_install", return_value=True):
        chunks = list(
            terminal.run(
                "shell",
                "apt install cowsay",
                stream=True,
                _on_submit=lambda: submitted.append(True),
            )
        )
    assert submitted == [True]
    assert chunks[0]["content"] == "Package cowsay installed successfully."


def test_sudo_install_non_streaming_invokes_submission_callback_once():
    """The eager installer shortcut reports its accepted submission callback."""
    terminal = Terminal(computer=_bare_computer())
    submitted = []
    with mock.patch.object(terminal, "sudo_install", return_value=True):
        chunks = terminal.run(
            "shell",
            "apt install cowsay",
            stream=False,
            _on_submit=lambda: submitted.append(True),
        )
    assert submitted == [True]
    assert chunks[0]["content"] == "Package cowsay installed successfully."


def test_superseded_failed_teardown_keeps_old_runtime_detached_and_stoppable():
    """A later reset prevents a failed teardown from restoring the old runtime active."""
    terminal = Terminal(computer=_bare_computer())
    terminate_started = threading.Event()
    allow_terminate = threading.Event()
    stops = []

    class Runtime:
        def __init__(self):
            pass

        def run(self, code):
            yield {"type": "console", "format": "output", "content": code}

        def terminate(self):
            terminate_started.set()
            assert allow_terminate.wait(2)
            raise RuntimeError("first teardown failed")

        def stop(self):
            stops.append("stop")

    terminal.get_language = lambda language: Runtime
    stream = terminal._streaming_run("custom", "a", display=False)
    assert next(stream)["content"] == "a"
    runtime = terminal._active_languages["custom"]
    worker, outcome = _start_captured_thread(terminal.terminate)
    assert terminate_started.wait(2)

    # This later reset succeeds while the first teardown is still failing.
    terminal.terminate()
    allow_terminate.set()
    with pytest.raises(RuntimeError, match="first teardown failed"):
        _join_captured_thread(worker, outcome)

    assert terminal._active_languages.get("custom") is None
    assert any(item[1] is runtime for item in terminal._detached_languages)
    stream.close()
    assert stops == ["stop"]
    assert any(item[1] is runtime for item in terminal._detached_languages)


def test_prepared_run_tracks_non_generator_completion_paths():
    """Non-generator iterators mark finished when next/send/throw/close stop iteration."""

    class StoppingIterator:
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def send(self, _value):
            raise StopIteration

        def throw(self, *_args):
            raise StopIteration

        def close(self):
            raise StopIteration

    for action in (
        lambda prepared: next(prepared),
        lambda prepared: prepared.send(None),
        lambda prepared: prepared.throw(ValueError("stop")),
        lambda prepared: prepared.close(),
    ):
        discarded = []
        prepared = _PreparedRun(
            StoppingIterator(), lambda bucket=discarded: bucket.append(True)
        )
        with pytest.raises(StopIteration):
            action(prepared)
        assert prepared._finished is True
        assert discarded == [True]


def test_computer_api_initializer_supports_legacy_run_callable(monkeypatch):
    """A legacy run callable without _on_submit still reports a successful import."""
    monkeypatch.delenv("INTERPRETER_COMPUTER_API", raising=False)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    computer = _bare_computer(import_computer_api=True)
    calls = []

    def legacy_run(language, code, display=False):
        calls.append((language, code, display))

    computer.run = legacy_run
    terminal = Terminal(computer=computer)
    initializations = dict(
        terminal._python_initializations("python", "computer.display.view()")
    )

    assert initializations["_has_imported_computer_api"]() is True
    assert calls and calls[0][0] == "python"
