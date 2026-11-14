import pytest

from interpreter.terminal_interface.utils.strip_control_sequences import (
    ControlSequenceStripper,
    strip_control_sequences,
)


def test_strips_csi_mouse_reporting_sequences():
    """A stored mouse-enable sequence must not reach the terminal (#169)."""
    payload = "before \x1b[?1000h\x1b[?1003h\x1b[?1006h after"
    assert strip_control_sequences(payload) == "before  after"
    assert "\x1b" not in strip_control_sequences(payload)


@pytest.mark.parametrize(
    "payload, expected",
    [
        ("title\x1b]0;poison\x07rest", "titlerest"),  # OSC terminated by BEL
        ("title\x1b]0;poison\x1b\\rest", "titlerest"),  # OSC terminated by ST
        ("colour\x1b[31mred\x1b[0m", "colourred"),  # SGR colour changes
        ("cursor\x1b[2J\x1b[H", "cursor"),  # clear screen and home cursor
        ("keys\x1b[=5u", "keys"),  # modify key reporting
        ("dcs\x1bP$qm\x1b\\after", "dcsafter"),  # DCS payload through ST
        ("apc\x1b_payload\x1b\\after", "apcafter"),  # APC payload through ST
        ("pm\x1b^payload\x1b\\after", "pmafter"),  # PM payload through ST
        ("sos\x1bXpayload\x1b\\after", "sosafter"),  # SOS payload through ST
        ("dcs\x1bPunterminated", "dcs"),  # a truncated string control is dropped
        ("before\x1b(Bafter", "beforeafter"),  # charset designation ESC ( B
        ("decaln\x1b#8after", "decalnafter"),  # ESC with an intermediate byte
        ("utf8\x1b%Gafter", "utf8after"),  # another intermediate-byte sequence
        ("save\x1b7cursor\x1b8", "savecursor"),  # two-byte ESC 7 / ESC 8
    ],
)
def test_strips_terminal_sequences_of_each_family(payload, expected):
    """CSI, OSC, string controls and other ESC sequences are removed as whole units."""
    assert strip_control_sequences(payload) == expected


def test_strips_raw_c0_del_and_c1_controls_but_keeps_layout():
    """Control bytes outside the escape syntax are removed; newline and tab stay."""
    payload = "a\x00b\x07c\r\x7fd\x9be\nf\tg"
    assert strip_control_sequences(payload) == "abcde\nf\tg"


def test_unterminated_escape_introducer_is_removed():
    """A truncated sequence loses its introducer and leaves only parameter text."""
    assert strip_control_sequences("x\x1b[?1000") == "x?1000"


def test_keeps_printable_unicode_and_plain_text():
    """Ordinary text, including non-ASCII, passes through byte-for-byte."""
    plain = "hello world"
    assert strip_control_sequences(plain) == plain
    assert strip_control_sequences("héllo 🙂 世界") == "héllo 🙂 世界"


def test_non_string_values_pass_through():
    """The helper is a no-op for values that are not strings."""
    assert strip_control_sequences(None) is None


def test_stripper_reassembles_a_csi_sequence_split_across_chunks():
    """A CSI sequence split between deltas is removed whole, not half-printed."""
    stripper = ControlSequenceStripper()
    assert stripper.feed("before\x1b[?10") == "before"
    assert stripper.feed("00hafter") == "after"


def test_stripper_reassembles_an_osc_sequence_split_across_chunks():
    """An OSC payload split before its terminator must not be printed as text."""
    stripper = ControlSequenceStripper()
    assert stripper.feed("title\x1b]0;poi") == "title"
    assert stripper.feed("son\x07rest") == "rest"


def test_stripper_reassembles_a_dcs_sequence_split_across_chunks():
    """A string control split before its ST terminator is held until it closes."""
    stripper = ControlSequenceStripper()
    assert stripper.feed("dcs\x1bP$q") == "dcs"
    assert stripper.feed("m\x1b\\after") == "after"


def test_stripper_does_not_leak_a_split_csi_payload_as_text():
    """The reported probe: a split mouse-enable sequence must not render its bytes."""
    stripper = ControlSequenceStripper()
    rendered = stripper.feed("before\x1b[?10") + stripper.feed("00hafter")
    assert rendered == "beforeafter"
    assert "?1000" not in rendered


def test_stripper_flush_drops_an_unterminated_sequence():
    """A sequence cut off by the end of the stream is discarded, not printed."""
    stripper = ControlSequenceStripper()
    assert stripper.feed("text\x1b[?1000") == "text"
    stripper.flush()
    assert stripper.feed("more") == "more"


def test_stripper_drops_a_pending_fragment_at_a_block_boundary():
    """A truncated sequence must not consume the first character of the next block.

    A streamed message and the code block that follows are separate logical
    blocks, so a message ending in `ESC[?10` is truncated rather than
    continued. Without the `end` flag the held fragment would swallow the `p`
    of the next block's `print(1)` (#169 review).
    """
    stripper = ControlSequenceStripper()
    assert stripper.feed("\x1b[?10", end=True) == ""
    assert stripper.feed("print(1)") == "print(1)"


def test_stripper_completes_a_sequence_inside_the_end_chunk():
    """A sequence that closes in the final chunk of a block is still removed whole."""
    stripper = ControlSequenceStripper()
    assert stripper.feed("\x1b[?10") == ""
    assert stripper.feed("00h", end=True) == ""


def test_stripper_holds_a_lone_escape_at_the_end_of_a_chunk():
    """An escape byte at a chunk boundary waits for the rest of its sequence."""
    stripper = ControlSequenceStripper()
    assert stripper.feed("a\x1b") == "a"
    assert stripper.feed("[31m") == ""


def test_stripper_holds_an_osc_payload_ending_with_escape():
    """An OSC payload ending in a bare ESC waits for a possible ST terminator."""
    stripper = ControlSequenceStripper()
    assert stripper.feed("a\x1b]0;t\x1b") == "a"
    assert stripper.feed("\\b") == "b"


def test_stripper_flush_drops_a_truncated_escape_intermediate():
    """An incomplete ESC-with-intermediate sequence is discarded by flush."""
    stripper = ControlSequenceStripper()
    assert stripper.feed("a\x1b(") == "a"
    stripper.flush()
    assert stripper.feed("b") == "b"


def test_stripper_feed_ignores_non_string_input():
    """A non-string delta (e.g. a null content field) renders nothing."""
    stripper = ControlSequenceStripper()
    assert stripper.feed(None) == ""


@pytest.mark.parametrize(
    "payload, expected",
    [
        ("a\x1b]0;t\x1bXb", "a0;t"),  # ESC inside an OSC payload ends the OSC
        ("a\x1b]0;t\x1b\\b", "ab"),  # OSC terminated by ST
        ("a\x1b[31\x01b", "a31b"),  # malformed CSI final byte
        ("a\x1b(\x01b", "ab"),  # malformed ESC-intermediate sequence
        ("a\x1b\x01b", "ab"),  # ESC followed by a control byte
        ("a\x1b[1 qb", "ab"),  # CSI with an intermediate byte
        ("a\x01b", "ab"),  # bare control byte between printable text
    ],
)
def test_stripper_drops_malformed_and_truncated_sequences(payload, expected):
    """Malformed sequences lose their control bytes without leaking parameters.

    The streamer deliberately differs from the one-shot regex for
    `ESC ( <control>`: the regex keeps the intermediate `(` as text, while the
    streamer consumes it with the introducer. Both leave only printable text,
    which is the contract that matters here.
    """
    stripper = ControlSequenceStripper()
    assert stripper.feed(payload) + stripper.flush() == expected


@pytest.mark.parametrize(
    "payload, expected",
    [
        ("colour\x1b[31mred\x1b[0m", "colourred"),
        ("title\x1b]0;poison\x07rest", "titlerest"),
        ("dcs\x1bP$qm\x1b\\after", "dcsafter"),
        ("before\x1b(Bafter", "beforeafter"),
        ("save\x1b7cursor\x1b8", "savecursor"),
    ],
)
def test_stripper_matches_one_shot_stripping_for_complete_sequences(payload, expected):
    """Whole sequences in a single delta are stripped exactly like the one-shot helper."""
    stripper = ControlSequenceStripper()
    assert stripper.feed(payload) + stripper.flush() == expected
