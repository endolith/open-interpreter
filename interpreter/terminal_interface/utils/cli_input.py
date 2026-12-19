from ...core.utils.sanitize_terminal_input import sanitize_terminal_input
from ...core.utils.terminal_input import read_input_line


def cli_input(prompt: str = "") -> str:
    start_marker = '"""'
    end_marker = '"""'
    try:
        # Pasted tabs are otherwise eaten by readline's Tab-completion binding
        # (notably when pasting spreadsheet TSV data). GNU Readline's bracketed
        # paste makes the terminal deliver pastes literally, preserving tabs.
        # libedit (often the macOS backend) ignores this GNU setting; its pasted
        # tabs are tracked in #535.
        import readline

        readline.parse_and_bind("set enable-bracketed-paste on")
    except ImportError:
        # No readline on this platform (e.g. Windows) — nothing to configure.
        pass
    # A poisoned conversation log can arm app-side mouse tracking on replay,
    # after which movements and terminal query replies arrive on stdin as
    # escape sequences that readline returns literally. Strip them so they
    # never reach history or the log.
    message = sanitize_terminal_input(read_input_line(prompt))

    # Multi-line input mode
    if start_marker in message:
        # The whole quoted block may already be here: with bracketed paste
        # the terminal delivers a multi-line paste (embedded newlines) in a
        # single input() call, and a one-line '"""..."""' was previously left
        # hanging forever waiting for another closing line.
        if message.count(start_marker) >= 2:
            return message
        lines = [message]
        while True:
            line = sanitize_terminal_input(read_input_line())
            lines.append(line)
            if end_marker in line:
                break
        return "\n".join(lines)

    # Single-line input mode
    return message
