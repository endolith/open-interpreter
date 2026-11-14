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
