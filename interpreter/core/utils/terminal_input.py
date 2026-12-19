"""Tolerant decoding for interactive terminal input.

A pasted or piped byte sequence that is not valid UTF-8 can make a strict
stdin wrapper raise UnicodeDecodeError inside input(), before callers can
sanitize the returned text. Reconfiguring stdin to replace invalid bytes lets
the rest of the input through instead of aborting the session. This must
happen before reading: input() can consume buffered lines before raising, so
catching the decode error afterwards would discard them.
"""

import sys


def make_stdin_tolerant():
    """Make stdin replace undecodable bytes when the stream supports it."""
    stdin = sys.stdin
    if stdin is None or getattr(stdin, "errors", None) == "replace":
        return
    reconfigure = getattr(stdin, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(errors="replace")
    except (AttributeError, OSError, TypeError, ValueError):
        # Detached, closed, or custom streams cannot be reconfigured; leave
        # them alone rather than turning an input prompt into a startup error.
        pass


def read_input_line(prompt: str = "") -> str:
    """Read one line with tolerant stdin decoding."""
    make_stdin_tolerant()
    return input(prompt)
