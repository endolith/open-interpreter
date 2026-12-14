import re

# Everything a terminal may interpret as a command rather than as text: C0 and
# C1 control bytes, a lone DEL, and the ECMA-48 escape sequences that carry
# them. Newline and tab are deliberate text layout, so they are preserved.
#
# Order matters: the specific sequence patterns come first so a complete
# sequence is consumed as a unit, and the generic patterns then remove the
# introducer of a truncated sequence instead of leaving the terminal waiting
# for the rest of it.
_CONTROL_SEQUENCE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC ... BEL or ST
    r"|\x1b\[[0-?]*[ -/]*[@-~]"  # CSI
    r"|\x1b[P^_X][^\x1b]*(?:\x1b\\)?"  # DCS/APC/PM/SOS ... ST
    r"|\x1b[ -/]+[0-~]"  # ESC with intermediate bytes, e.g. charset "(B"
    r"|\x1b[0-~]"  # other two-byte ESC sequences (Fe/Fs/Fp)
    r"|\x1b"  # unterminated escape introducer
    r"|[\x00-\x08\x0b-\x1f\x7f-\x9f]"  # C0 (except \t, \n), DEL, C1
)


def strip_control_sequences(text):
    """Return ``text`` with terminal control sequences and raw control bytes removed.

    Conversation content is untrusted: tool output, pasted text and resumed
    history all flow into Rich renderers, which pass control bytes through to
    the terminal. A stored mouse-reporting sequence can therefore reconfigure
    the user's terminal every time the conversation is displayed. Strip the
    sequences at the display boundary so the stored message stays intact for
    the API and for exports.

    Newline and tab survive because they are ordinary text layout; everything
    else in the control ranges is removed, leaving the surrounding printable
    text in place.
    """
    if not isinstance(text, str):
        return text
    return _CONTROL_SEQUENCE.sub("", text)


def _is_control_byte(character):
    """Return True for bytes the one-shot regex treats as bare controls."""
    code = ord(character)
    return (code < 0x20 and character not in "\t\n") or 0x7F <= code <= 0x9F


def _scan_escape(text, start):
    """Classify the escape sequence that begins at ``text[start]``.

    ``text[start]`` is always ``\\x1b``. Returns ``(consumed, False)`` when a
    complete sequence of ``consumed`` characters starts there, or
    ``(None, True)`` when the sequence runs past the end of ``text`` and must
    be carried into the next chunk. The classification mirrors the one-shot
    ``_CONTROL_SEQUENCE`` regex, except that a string control (DCS/APC/PM/SOS)
    needs its ST terminator before it can be considered complete: a streamed
    payload has no other way to tell where it ends.
    """
    length = len(text)
    nxt = start + 1
    if nxt >= length:
        return None, True
    introducer = text[nxt]

    if introducer == "]":  # OSC: payload runs to BEL or ST
        position = nxt + 1
        while position < length:
            if text[position] == "\x07":
                return position + 1 - start, False
            if text[position] == "\x1b":
                if position + 1 >= length:
                    return None, True
                if text[position + 1] == "\\":
                    return position + 2 - start, False
                # A lone ESC in the payload is malformed; the one-shot regex
                # consumes only the two-byte introducer and rescans the rest.
                return 2, False
            position += 1
        return None, True

    if introducer == "[":  # CSI: parameter bytes, intermediates, one final byte
        position = nxt + 1
        while position < length and 0x30 <= ord(text[position]) <= 0x3F:
            position += 1
        while position < length and 0x20 <= ord(text[position]) <= 0x2F:
            position += 1
        if position >= length:
            return None, True
        if 0x40 <= ord(text[position]) <= 0x7E:
            return position + 1 - start, False
        return 2, False

    if introducer in "P^_X":  # DCS/APC/PM/SOS: only ST can end the payload
        terminator = text.find("\x1b\\", nxt + 1)
        if terminator == -1:
            return None, True
        return terminator + 2 - start, False

    if 0x20 <= ord(introducer) <= 0x2F:  # ESC with intermediate bytes
        position = nxt
        while position < length and 0x20 <= ord(text[position]) <= 0x2F:
            position += 1
        if position >= length:
            return None, True
        if 0x30 <= ord(text[position]) <= 0x7E:
            return position + 1 - start, False
        return 2, False

    if 0x30 <= ord(introducer) <= 0x7E:  # two-byte ESC sequence
        return 2, False

    # ESC followed by a control byte: only the introducer belongs to the
    # sequence; the loop strips the control byte on its own.
    return 1, False


class ControlSequenceStripper:
    """Strip control sequences from text that arrives in streamed pieces.

    ``strip_control_sequences`` sees a whole message at once, so it can remove a
    sequence as a unit. Streaming output arrives in arbitrary deltas, and a
    naive per-delta call splits sequences across the boundary: the introducer
    lands in one delta and its parameters in the next, so the parameters are
    printed as ordinary text (e.g. ``before\\x1b[?10`` + ``00hafter`` renders
    ``before?1000hafter`` and re-arms the terminal's mouse reporting).

    ``feed`` carries an incomplete trailing sequence into the next call, so a
    sequence is only removed once it is whole. ``flush`` discards a sequence
    left truncated by the end of the stream; its remaining bytes are control
    data, never text, so dropping them is safe.
    """

    def __init__(self):
        self._pending = ""

    def feed(self, text, end=False):
        """Return the printable part of ``text``, holding any trailing fragment.

        ``end`` marks the last piece of a logical block. A sequence left
        incomplete there has no continuation: the next block starts new text,
        so the fragment is dropped rather than allowed to consume the first
        character of that block (a message ending in ``ESC[?10`` followed by a
        code block starting with ``print(1)`` would otherwise hide the ``p``).
        """
        if not isinstance(text, str):
            return ""
        data = self._pending + text
        self._pending = ""
        printable = []
        position = 0
        length = len(data)
        while position < length:
            character = data[position]
            if character == "\x1b":
                consumed, incomplete = _scan_escape(data, position)
                if incomplete:
                    self._pending = data[position:]
                    break
                position += consumed
                continue
            if _is_control_byte(character):
                position += 1
                continue
            printable.append(character)
            position += 1
        if end:
            self._pending = ""
        return "".join(printable)

    def flush(self):
        """Drop a sequence left truncated by the end of the stream."""
        self._pending = ""
        return ""
