"""Tests for Bash's out-of-band block-status channel (#279).

Bash reports block completion, exit status, and cwd over an inherited descriptor
instead of echoing sentinel strings into stdout. These tests drive a live Bash:
they pin that the live path really uses the channel, that marker-like command
output is never interpreted as protocol, and that the separate pipes still do
not lose or split output at the block boundary.
"""

import os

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
