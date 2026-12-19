import io
import sys
from unittest import mock

import pytest

from interpreter.core.utils.terminal_input import make_stdin_tolerant, read_input_line


def _strict_stdin(data):
    """Build a strict UTF-8 stdin wrapper over the given bytes."""
    return io.TextIOWrapper(
        io.BytesIO(data), encoding="utf-8", errors="strict"
    )


def test_read_input_line_replaces_invalid_utf8_without_losing_next_line(monkeypatch):
    """Malformed stdin bytes become U+FFFD and queued following lines survive."""
    stdin = _strict_stdin(b"hello \xed\xff world\nnext\n")
    monkeypatch.setattr(sys, "stdin", stdin)

    assert read_input_line("> ") == "hello \ufffd\ufffd world"
    assert stdin.errors == "replace"
    assert read_input_line("> ") == "next"


def test_read_input_line_forwards_prompt(monkeypatch):
    """read_input_line passes the prompt straight through to input()."""

    class _Stream:
        errors = "strict"

    monkeypatch.setattr(sys, "stdin", _Stream())
    with mock.patch("builtins.input", return_value="ok") as inp:
        assert read_input_line("Enter something: ") == "ok"

    assert inp.call_args.args == ("Enter something: ",)


def test_make_stdin_tolerant_skips_streams_without_reconfigure(monkeypatch):
    """Streams that cannot be reconfigured are left alone without raising."""

    class _Stream:
        errors = "strict"

    monkeypatch.setattr(sys, "stdin", _Stream())

    assert make_stdin_tolerant() is None


@pytest.mark.parametrize(
    "error", [AttributeError, OSError, TypeError, ValueError]
)
def test_make_stdin_tolerant_ignores_reconfigure_failures(monkeypatch, error):
    """Detached, closed, or incompatible streams do not break input setup."""

    class _Stream:
        errors = "strict"

        def reconfigure(self, **kwargs):
            raise error("cannot reconfigure")

    monkeypatch.setattr(sys, "stdin", _Stream())

    assert make_stdin_tolerant() is None


def test_make_stdin_tolerant_skips_streams_already_replacing(monkeypatch):
    """An already tolerant stream is not reconfigured again."""
    calls = []

    class _Stream:
        errors = "replace"

        def reconfigure(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(sys, "stdin", _Stream())

    assert make_stdin_tolerant() is None
    assert calls == []
