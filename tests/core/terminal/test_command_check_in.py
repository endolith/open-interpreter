"""Tests for model-owned long-running command check-ins (#401)."""

import time
from types import SimpleNamespace

import pytest

from interpreter.core.terminal.languages.bash import Bash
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


def test_normalize_check_in_interval_defaults_disables_and_clamps():
    """Missing/invalid means the 120s default; non-positive disables; extremes clamp."""
    assert check_in.normalize_check_in_interval(None) == 120.0
    assert check_in.normalize_check_in_interval("not-a-number") == 120.0
    assert check_in.normalize_check_in_interval(0) == 0.0
    assert check_in.normalize_check_in_interval(-10) == 0.0
    assert check_in.normalize_check_in_interval("60") == 60.0
    assert check_in.normalize_check_in_interval(1) == check_in.MIN_CHECK_IN_INTERVAL
    assert check_in.normalize_check_in_interval(10**9) == check_in.MAX_CHECK_IN_INTERVAL


def test_normalize_check_in_override_ignores_non_positive_and_clamps():
    """Model overrides only take effect when finite and positive."""
    assert check_in.normalize_check_in_override(None) is None
    assert check_in.normalize_check_in_override(True) is None
    assert check_in.normalize_check_in_override("bad") is None
    assert check_in.normalize_check_in_override(0) is None
    assert check_in.normalize_check_in_override(-5) is None
    assert check_in.normalize_check_in_override(1) == check_in.MIN_CHECK_IN_INTERVAL
    assert check_in.normalize_check_in_override(10**9) == check_in.MAX_CHECK_IN_INTERVAL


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


def test_bash_check_in_waits_and_appends_bounded_log(fast_check_in, monkeypatch):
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


def test_bash_check_in_kill_terminates_command_and_starts_fresh_session(fast_check_in, monkeypatch):
    """A kill decision ends a stuck command by killing its process group."""
    monkeypatch.setattr(
        check_in,
        "complete_side_channel",
        lambda interpreter, messages: "<check_in><decision>kill</decision></check_in>",
    )
    language = Bash()
    language.interpreter = _interpreter()
    language.check_in_interval = 0.15

    try:
        started = time.monotonic()
        chunks = list(language.run("echo START; sleep 30; echo NEVER"))
        elapsed = time.monotonic() - started
        assert elapsed < 5
        assert not any(isinstance(c.get("content"), str) and "NEVER" in c.get("content") for c in chunks)
        assert any(
            isinstance(c.get("content"), str) and "Command killed by the model check-in" in c.get("content")
            for c in chunks
        )
        assert any(
            isinstance(c.get("content"), str) and "The next command starts a fresh bash session" in c.get("content")
            for c in chunks
        )

        next_chunks = list(language.run("echo AGAIN"))
    finally:
        language.terminate()

    assert any(isinstance(c.get("content"), str) and "AGAIN" in c.get("content") for c in next_chunks)


def test_bash_check_in_side_channel_failure_defaults_to_wait(fast_check_in, monkeypatch):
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
