import errno
import hashlib
import json
import logging
import os
import socket
import stat
import tempfile
import threading
from collections import deque
from types import SimpleNamespace
from datetime import datetime
from pathlib import Path
from unittest import mock

import psutil
from concurrent.futures import Future
import pytest

from interpreter.core.llm.llm import (
    _AUXILIARY_REQUEST,
    _auxiliary_title_request_context,
)

from interpreter import OpenInterpreter
from interpreter.core.core import _PENDING_CHAT_COMPLETED_OUTCOMES
from interpreter.terminal_interface.conversation_navigator import (
    conversation_navigator,
)
from tests.helpers import ObservingRLock


@pytest.fixture
def interpreter_with_conversation_file(tmp_path):
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "untitled__January_01_2025_12-00-00.json"
    path.write_text(json.dumps({"messages": []}), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.display_message = lambda _message: None
    return oi


def test_sanitize_conversation_title_slug():
    """Slug sanitization strips unsafe filename characters and collapses whitespace."""
    oi = OpenInterpreter()
    assert oi._sanitize_conversation_title_slug("Some title here!") == "Some_title_here"
    assert oi._sanitize_conversation_title_slug("Git repo: packaging/branches") == (
        "Git_repo_packagingbranches"
    )


def test_conversation_auto_title_transcript_skips_terminal_alerts():
    """Title transcript includes user/assistant turns but not terminal system alerts."""
    oi = OpenInterpreter()
    oi.messages = [
        {"role": "user", "type": "message", "content": "Hello"},
        {"role": "assistant", "type": "message", "content": "Hi there"},
        {
            "role": "user",
            "type": "message",
            "content": "ignored",
            "format": "system_alert",
        },
        {"role": "user", "type": "message", "content": "ignored", "source": "terminal"},
    ]

    transcript = oi._conversation_auto_title_transcript()

    assert "User: Hello" in transcript
    assert "Assistant: Hi there" in transcript
    assert "ignored" not in transcript


def test_rename_with_manual_title(interpreter_with_conversation_file):
    """Manual %rename titles rename the on-disk JSON atomically."""
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)

    assert oi.rename_conversation_file_from_llm_title(manual_title="Some title here!")

    assert oi.conversation_filename == "Some_title_here__January_01_2025_12-00-00.json"
    assert not os.path.isfile(old_path)
    assert os.path.isfile(
        os.path.join(oi.conversation_history_path, oi.conversation_filename)
    )


def test_rename_rejected_when_no_title_fits_component_limit(tmp_path):
    """A valid manual title still fails when the fixed suffix leaves no bytes."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    messages = []
    oi.display_message = messages.append
    date = "January_01_2025"
    old_name = f"a__{date}.json"
    old_path = tmp_path / old_name
    old_path.write_text(json.dumps({"messages": []}), encoding="utf-8")
    oi.conversation_filename = old_name
    # Make the fixed suffix and its .reserve companion consume the whole budget.
    exhausted_budget = len(f"__{date}.json") + len(".reserve")

    with mock.patch.object(
        oi, "_conversation_filename_byte_budget", return_value=exhausted_budget
    ):
        assert (
            oi.rename_conversation_file_from_llm_title(manual_title="Notes") is False
        )

    assert oi.conversation_filename == old_name
    assert old_path.exists()
    assert any("component limit" in message for message in messages)


def test_rename_with_empty_manual_title_rejected(interpreter_with_conversation_file):
    """Invalid manual titles must not rename the conversation file."""
    oi = interpreter_with_conversation_file

    assert not oi.rename_conversation_file_from_llm_title(manual_title="<>:")

    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"


def test_rename_rejected_when_history_disabled():
    """rename_conversation_file_from_llm_title is a no-op without conversation_history."""
    oi = OpenInterpreter(conversation_history=False)
    oi.display_message = lambda _message: None

    assert not oi.rename_conversation_file_from_llm_title(manual_title="Title")


def test_rename_rejected_when_no_conversation_file_set():
    """rename requires an existing conversation_filename from a prior save."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_filename = None
    oi.display_message = lambda _message: None

    assert not oi.rename_conversation_file_from_llm_title(manual_title="Title")


def test_rename_rejected_when_file_missing_on_disk(interpreter_with_conversation_file):
    """rename must fail if the JSON path was never written."""
    oi = interpreter_with_conversation_file
    os.remove(
        os.path.join(oi.conversation_history_path, oi.conversation_filename)
    )

    assert not oi.rename_conversation_file_from_llm_title(manual_title="Title")


def test_rename_rejected_when_slug_unchanged(interpreter_with_conversation_file):
    """Sanitized manual title matching the current prefix must not rename."""
    oi = interpreter_with_conversation_file
    oi.conversation_filename = "untitled__January_01_2025_12-00-00.json"

    assert not oi.rename_conversation_file_from_llm_title(manual_title="untitled")


def test_rename_with_llm_title(interpreter_with_conversation_file):
    """LLM rename path uses the transcript and _run_llm_for_conversation_title_slug."""
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [
        {"role": "user", "type": "message", "content": "Plan a trip"},
        {"role": "assistant", "type": "message", "content": "Sure"},
    ]

    with mock.patch.object(
        oi, "_run_llm_for_conversation_title_slug", return_value="Trip_planning"
    ):
        assert oi.rename_conversation_file_from_llm_title()

    assert oi.conversation_filename == "Trip_planning__January_01_2025_12-00-00.json"


def test_rename_with_llm_title_rejected_offline(interpreter_with_conversation_file):
    """LLM rename is unavailable in offline mode."""
    oi = interpreter_with_conversation_file
    oi.messages = [{"role": "user", "type": "message", "content": "Hi"}]

    assert not oi.rename_conversation_file_from_llm_title()


def test_manual_rename_does_not_overwrite_another_conversation(
    interpreter_with_conversation_file,
):
    """A manual title colliding with another saved conversation is rejected."""
    oi = interpreter_with_conversation_file
    collision = os.path.join(
        oi.conversation_history_path,
        "Same_title__January_01_2025_12-00-00.json",
    )
    with open(collision, "w", encoding="utf-8") as f:
        f.write('{"messages": ["keep me"]}')

    assert not oi.rename_conversation_file_from_llm_title(manual_title="Same title")
    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"
    with open(collision, encoding="utf-8") as f:
        assert "keep me" in f.read()


def test_manual_rename_allows_case_only_title_change_on_case_insensitive_fs(
    interpreter_with_conversation_file,
):
    """A case-only rename reuses the source reservation and changes the spelling."""
    oi = interpreter_with_conversation_file
    source_filename = oi.conversation_filename
    target_filename = "Untitled" + source_filename[len("untitled"):]
    old_path = os.path.join(oi.conversation_history_path, source_filename)
    new_path = os.path.join(oi.conversation_history_path, target_filename)
    real_lstat = os.lstat
    real_lexists = os.path.lexists
    real_replace = os.replace
    reserved = []
    real_reserve = oi._reserve_conversation_path

    def tracked_reserve(path):
        reservation = real_reserve(path)
        reserved.append(path)
        return reservation

    def exists_without_alias(path):
        try:
            real_lstat(path)
        except OSError:
            return False
        return True

    def aliased_path(path):
        path = os.fspath(path)
        if (
            os.path.abspath(path) == os.path.abspath(new_path)
            and not exists_without_alias(new_path)
            and exists_without_alias(old_path)
        ):
            return old_path
        return path

    def fake_lexists(path):
        return exists_without_alias(aliased_path(path))

    def fake_lstat(path, *args, **kwargs):
        return real_lstat(aliased_path(path), *args, **kwargs)

    def case_only_replace(source, destination):
        if (
            os.path.abspath(os.fspath(source)) == os.path.abspath(old_path)
            and os.path.abspath(os.fspath(destination))
            == os.path.abspath(new_path)
        ):
            intermediate = old_path + ".case-only-rename"
            os.rename(source, intermediate)
            os.rename(intermediate, destination)
            return
        return real_replace(source, destination)

    with mock.patch.object(
        oi, "_reserve_conversation_path", side_effect=tracked_reserve
    ), mock.patch("os.path.lexists", side_effect=fake_lexists), mock.patch(
        "os.lstat", side_effect=fake_lstat
    ), mock.patch(
        "interpreter.core.core.os.replace", side_effect=case_only_replace
    ):
        assert oi.rename_conversation_file_from_llm_title(manual_title="Untitled")

    assert reserved == [old_path]
    assert oi.conversation_filename == target_filename
    assert os.path.isfile(new_path)
    # A case-insensitive filesystem still resolves old_path to the renamed
    # entry, so inspect exact directory entries instead of exists(old_path).
    entries = os.listdir(oi.conversation_history_path)
    assert target_filename in entries
    assert source_filename not in entries


def test_case_only_alias_allows_source_with_another_hardlink(tmp_path):
    """A case-only alias identifies the same directory entry even when the file has other hardlinks."""
    old_path = tmp_path / "Topic__2025.json"
    new_path = tmp_path / "topic__2025.json"
    old_path.write_text("[]", encoding="utf-8")
    try:
        os.link(old_path, tmp_path / "archive.json")
    except OSError as exc:
        pytest.skip(f"hardlinks unavailable on this platform: {exc}")
    real_lstat = os.lstat
    source_stat = real_lstat(old_path)
    source_identity = (source_stat.st_dev, source_stat.st_ino)

    def aliased_lstat(path, *args, **kwargs):
        if os.path.abspath(os.fspath(path)) == os.path.abspath(new_path):
            return real_lstat(old_path, *args, **kwargs)
        return real_lstat(path, *args, **kwargs)

    with mock.patch("os.lstat", side_effect=aliased_lstat):
        assert OpenInterpreter._rename_destination_aliases_source(
            new_path, old_path, source_identity
        )


def test_case_only_check_rejects_distinct_hardlink_entry(tmp_path):
    """Two differently cased hardlink entries remain a collision, not a case-only alias."""
    old_path = tmp_path / "Topic__2025.json"
    new_path = tmp_path / "topic__2025.json"
    old_path.write_text("[]", encoding="utf-8")
    try:
        os.link(old_path, new_path)
    except OSError as exc:
        pytest.skip(f"hardlinks unavailable on this platform: {exc}")
    stat_result = os.lstat(old_path)
    source_identity = (stat_result.st_dev, stat_result.st_ino)

    assert not OpenInterpreter._rename_destination_aliases_source(
        new_path, old_path, source_identity
    )


def test_manual_rename_rejects_a_reserved_destination(
    interpreter_with_conversation_file,
):
    """%rename must not take a path another stream is already reserving."""
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)
    reserved_filename = "Same_title__January_01_2025_12-00-00.json"
    sentinel = os.path.join(
        oi.conversation_history_path, reserved_filename + ".reserve"
    )
    with open(sentinel, "w", encoding="utf-8") as f:
        f.write("")

    assert not oi.rename_conversation_file_from_llm_title(manual_title="Same title")
    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"
    assert os.path.isfile(old_path)
    assert os.path.isfile(sentinel)
    assert not os.path.exists(
        os.path.join(oi.conversation_history_path, reserved_filename)
    )


def test_manual_rename_rechecks_the_destination_after_reserving(
    interpreter_with_conversation_file,
):
    """A destination that appears after reservation is rejected, not clobbered."""
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)
    raced_filename = "Same_title__January_01_2025_12-00-00.json"
    raced_path = os.path.join(oi.conversation_history_path, raced_filename)
    real_reserve = oi._reserve_conversation_path
    sentinels = []

    def racing_reserve(path):
        sentinel = real_reserve(path)
        sentinels.append(sentinel)
        if sentinel:
            with open(path, "w", encoding="utf-8") as f:
                f.write("raced")
        return sentinel

    with mock.patch.object(
        oi, "_reserve_conversation_path", side_effect=racing_reserve
    ):
        assert not oi.rename_conversation_file_from_llm_title(
            manual_title="Same title"
        )

    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"
    assert os.path.isfile(old_path)
    with open(raced_path, encoding="utf-8") as f:
        assert f.read() == "raced"
    assert sentinels == [os.path.join(oi.conversation_history_path, raced_filename) + ".reserve"]
    assert not os.path.exists(sentinels[0])


def test_run_llm_title_uses_plain_stream_and_skips_reasoning(
    interpreter_with_conversation_file,
):
    """Title generation ignores reasoning chunks and sanitizes the returned text."""
    oi = interpreter_with_conversation_file
    oi.messages = [{"role": "user", "type": "message", "content": "Hello"}]
    oi.llm = mock.Mock()
    seen_context = []

    def run(messages):
        seen_context.append(_AUXILIARY_REQUEST.get())
        return [
            {"format": "reasoning", "content": "think"},
            {"content": "My title"},
        ]

    oi.llm.run.side_effect = run

    assert oi._run_llm_for_conversation_title_slug("User: Hello") == "My_title"
    oi.llm.run.assert_called_once()
    assert oi.llm.run.call_args.kwargs == {}
    assert seen_context == [{"announce": False}]


def test_run_llm_title_returns_empty_on_provider_error(
    interpreter_with_conversation_file,
):
    """A provider failure yields no title instead of escaping the rename path."""
    oi = interpreter_with_conversation_file
    oi.llm = mock.Mock()
    oi.llm.run.side_effect = RuntimeError("provider down")

    assert oi._run_llm_for_conversation_title_slug("User: Hello") == ""


def test_run_llm_title_returns_empty_for_reasoning_only_output(
    interpreter_with_conversation_file,
):
    """A title completion with no content yields no title."""
    oi = interpreter_with_conversation_file
    oi.llm = mock.Mock()
    oi.llm.run.return_value = [{"format": "reasoning", "content": "thinking"}]

    assert oi._run_llm_for_conversation_title_slug("User: Hello") == ""


def test_rename_with_llm_title_rejects_empty_transcript(
    interpreter_with_conversation_file,
):
    """The LLM rename path requires something titleable in the transcript."""
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = []

    assert not oi.rename_conversation_file_from_llm_title()
    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"


def test_rename_with_llm_title_rejects_empty_model_output(
    interpreter_with_conversation_file,
):
    """An empty model title leaves the conversation filename unchanged."""
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [{"role": "user", "type": "message", "content": "Hi"}]

    with mock.patch.object(oi, "_run_llm_for_conversation_title_slug", return_value=""):
        assert not oi.rename_conversation_file_from_llm_title()


def test_rename_legacy_filename_gets_a_timestamp(
    interpreter_with_conversation_file,
):
    """A filename without a timestamp segment gains one during rename."""
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, "untitled.json")
    with open(old_path, "w", encoding="utf-8") as f:
        f.write("{}")
    oi.conversation_filename = "untitled.json"

    with mock.patch.object(
        oi, "_sanitize_conversation_title_slug", return_value="Title"
    ):
        assert oi.rename_conversation_file_from_llm_title(manual_title="Title")

    assert oi.conversation_filename.startswith("Title__")
    assert oi.conversation_filename.endswith(".json")


def test_streaming_chat_cleans_up_temp_file_when_save_fails(tmp_path):
    """Serialization failure before os.replace still removes the temporary file."""
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "untitled__January_01_2025_12-00-00.json"

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    with mock.patch(
        "interpreter.core.core.json.dump", side_effect=OSError("disk full")
    ):
        with pytest.raises(OSError, match="disk full"):
            list(oi._streaming_chat(message="hi", display=False))

    assert not list(tmp_path.glob("*.tmp"))


def test_streaming_chat_releases_the_reservation_when_temp_creation_fails(tmp_path):
    """An ENOSPC from mkstemp must not orphan the .reserve sentinel.

    The sentinel is created before streaming, and the cleanup used to run only
    after mkstemp succeeded. If temporary-file creation fails, the name stays
    reserved forever and later renames to it are refused.
    """
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    with mock.patch(
        "tempfile.mkstemp", side_effect=OSError(errno.ENOSPC, "no space")
    ):
        with pytest.raises(OSError):
            list(oi._streaming_chat(message="Hello there world", display=False))

    assert list(tmp_path.glob("*.reserve")) == []
    assert oi.conversation_filename is None


def test_streaming_chat_forgets_a_new_name_when_the_first_save_fails(tmp_path):
    """A failed first save must not leave a name a retry could overwrite with.

    The reservation is released in the cleanup. Keeping the allocated name
    would let the next call skip allocation and replace whichever conversation
    takes the freed name in the meantime.
    """
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    with mock.patch(
        "interpreter.core.core.json.dump", side_effect=OSError("disk full")
    ):
        with pytest.raises(OSError, match="disk full"):
            list(oi._streaming_chat(message="Hello there world", display=False))

    assert oi.conversation_filename is None
    assert list(tmp_path.glob("*.reserve")) == []
    assert list(tmp_path.glob("*.json")) == []


def test_streaming_chat_keeps_an_established_name_when_a_later_save_fails(tmp_path):
    """A save failure keeps the name of a conversation already on disk.

    Only a name allocated by the failing call is uncommitted. An established
    conversation still owns its file, so retrying must reuse the same name.
    """
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text("{}", encoding="utf-8")
    oi.conversation_filename = name
    assert oi._conversation_file_identity is not None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    with mock.patch(
        "interpreter.core.core.json.dump", side_effect=OSError("disk full")
    ):
        with pytest.raises(OSError, match="disk full"):
            list(oi._streaming_chat(message="hi", display=False))

    assert oi.conversation_filename == name
    assert path.read_text(encoding="utf-8") == "{}"


def test_streaming_chat_uses_a_short_temp_prefix(tmp_path):
    """Atomic saves use a fixed short prefix even for a near-NAME_MAX name.

    Deriving the temporary prefix from the final filename pushes a valid
    244-byte conversation name past NAME_MAX, so every later save fails.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = f"{'中' * 71}__January_01_2025_12-00-00.json"
    assert len(oi.conversation_filename.encode("utf-8")) == 244

    prefixes = []
    real_mkstemp = tempfile.mkstemp

    def recording_mkstemp(*args, **kwargs):
        prefixes.append(kwargs.get("prefix"))
        return real_mkstemp(*args, **kwargs)

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    with mock.patch("tempfile.mkstemp", side_effect=recording_mkstemp):
        list(oi._streaming_chat(message="hi", display=False))

    assert prefixes == [".tmp-"]
    assert (tmp_path / oi.conversation_filename).is_file()


def test_streaming_chat_without_a_message_needs_display():
    """The private stream generator refuses a no-message call without display."""
    oi = OpenInterpreter(conversation_history=False)

    with pytest.raises(Exception, match="requires a display"):
        list(oi._streaming_chat(display=False))


def test_streaming_chat_derives_a_filename_from_a_single_word(tmp_path):
    """The one-word branch creates a safe name and the history directory."""
    history = tmp_path / "nested" / "conversations"
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(history)
    oi.conversation_filename = None
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    list(oi._streaming_chat(message="Hello", display=False))

    assert oi.conversation_filename.startswith("Hello__")
    assert (history / oi.conversation_filename).is_file()


def test_streaming_chat_sanitizes_invalid_filename_characters(tmp_path):
    """The filename generator strips unsafe characters before saving."""
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = None
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    list(oi._streaming_chat(message='a<>:"/\\|?*!\n b', display=False))

    assert oi.conversation_filename.startswith("a__")
    assert (tmp_path / oi.conversation_filename).is_file()


def test_run_llm_title_ignores_chunks_without_content(
    interpreter_with_conversation_file,
):
    """A title stream may contain metadata chunks; they are skipped."""
    oi = interpreter_with_conversation_file
    oi.llm = mock.Mock()
    oi.llm.run.return_value = [{"foo": "bar"}, {"content": "Title"}]

    assert oi._run_llm_for_conversation_title_slug("User: Hello") == "Title"


def test_streaming_chat_without_history_skips_save(tmp_path):
    """Disabling conversation history bypasses disk persistence."""
    oi = OpenInterpreter(conversation_history=False, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    list(oi._streaming_chat(message="hi", display=False))

    assert list(tmp_path.iterdir()) == []


def test_title_transcript_trim_keeps_both_ends():
    """Long transcripts keep the start, an omission marker, and the end."""
    body = "start " + ("x" * 500) + " end"
    from interpreter.core.core import _conversation_title_transcript_trim_to_cap

    result = _conversation_title_transcript_trim_to_cap(body, 200)
    assert result.startswith("start")
    assert result.endswith("end")
    assert "middle of conversation omitted" in result
    assert len(result) <= 200


def test_title_transcript_trim_handles_tiny_cap():
    """A cap too small for the omission marker falls back to the tail."""
    from interpreter.core.core import _conversation_title_transcript_trim_to_cap

    body = "a" * 50 + "tail"
    assert _conversation_title_transcript_trim_to_cap(body, 20) == body[-20:]


def test_title_transcript_trim_handles_nonpositive_cap():
    """A zero or negative cap yields nothing instead of the whole transcript.

    `body[-0:]` is the entire string, and a negative cap is likewise not a
    request for text. Sending a full transcript to the title model when the
    configured budget is exhausted defeats the cap.
    """
    from interpreter.core.core import _conversation_title_transcript_trim_to_cap

    body = "a" * 50 + "tail"
    assert _conversation_title_transcript_trim_to_cap(body, 0) == ""
    assert _conversation_title_transcript_trim_to_cap(body, -5) == ""


def test_title_transcript_clips_individual_messages():
    """Per-message clipping caps long code/tool dumps."""
    oi = OpenInterpreter()
    text = "x" * 3000
    clipped = oi._clip_conversation_title_text(text)
    assert clipped.startswith("x" * 2500)
    assert clipped.endswith("[…truncated…]")
    assert len(clipped) < len(text)


def test_auto_title_transcript_applies_total_cap():
    """The transcript builder honors an explicit total cap."""
    oi = OpenInterpreter()
    oi.messages = [
        {"role": "user", "type": "message", "content": "u" * 1000},
        {"role": "assistant", "type": "message", "content": "a" * 1000},
    ]

    transcript = oi._conversation_auto_title_transcript(total_char_cap=100)

    assert len(transcript) <= 100


def test_manual_rename_reports_os_error(interpreter_with_conversation_file):
    """A filesystem failure during %rename is reported, not raised."""
    oi = interpreter_with_conversation_file
    with mock.patch(
        "interpreter.core.core.os.replace", side_effect=OSError("locked")
    ):
        assert not oi.rename_conversation_file_from_llm_title(manual_title="Title")
    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"


def test_manual_rename_reports_an_unusable_destination_name(
    interpreter_with_conversation_file,
):
    """A destination the filesystem cannot name is reported, not raised.

    The reservation sentinel is created beside the destination, so an
    over-long UTF-8 title (a slug of 80 CJK characters already exceeds the
    255-byte per-component limit once the date segment is appended) fails
    while reserving. %rename must say so and keep the old file, rather than
    letting an OSError escape into the REPL.
    """
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)
    messages = []
    oi.display_message = messages.append
    reserve = mock.patch.object(
        oi,
        "_reserve_conversation_path",
        side_effect=OSError(errno.ENAMETOOLONG, "File name too long"),
    )
    with reserve as reserve_mock:
        assert not oi.rename_conversation_file_from_llm_title(
            manual_title="A title that is too long"
        )

    assert reserve_mock.call_count == 1
    assert any("Could not rename conversation file" in m for m in messages)
    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"
    assert os.path.isfile(old_path)


def test_image_user_messages_are_not_title_eligible():
    """Image turns never enter the title transcript or leak base64 into the prompt."""
    oi = OpenInterpreter()
    oi.messages = [
        {"role": "user", "type": "message", "content": "What is this?"},
        {
            "role": "user",
            "type": "image",
            "format": "base64.png",
            "content": "BASE64BLOB",
        },
    ]

    assert oi._is_user_message_for_conversation_title(oi.messages[0]) is True
    assert oi._is_user_message_for_conversation_title(oi.messages[1]) is False

    transcript = oi._conversation_auto_title_transcript()
    assert "What is this?" in transcript
    assert "BASE64BLOB" not in transcript


def test_non_string_user_content_is_not_title_eligible():
    """Dict/list/None content is excluded before the transcript calls .strip()."""
    oi = OpenInterpreter()
    oi.messages = [
        {"role": "user", "type": "message", "content": ["not", "a", "string"]},
        {"role": "user", "type": "message", "content": None},
        {"role": "user", "type": "message", "content": "ok"},
    ]

    assert oi._is_user_message_for_conversation_title(oi.messages[0]) is False
    assert oi._is_user_message_for_conversation_title(oi.messages[1]) is False
    assert oi._is_user_message_for_conversation_title(oi.messages[2]) is True

    transcript = oi._conversation_auto_title_transcript()
    assert "ok" in transcript


def test_manual_rename_announces_title_generation(
    interpreter_with_conversation_file,
):
    """%rename shows the title-generation progress note during the LLM call."""
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [
        {"role": "user", "type": "message", "content": "First"},
        {"role": "assistant", "type": "message", "content": "One"},
        {"role": "user", "type": "message", "content": "Second"},
    ]
    shown = []
    oi.display_message = shown.append
    oi.llm = mock.Mock()
    oi.llm.run.return_value = [{"content": "A title"}]

    assert oi.rename_conversation_file_from_llm_title()

    assert any("Generating" in message for message in shown)


def test_initial_filename_reserves_an_existing_name(tmp_path):
    """A colliding conversation name is skipped instead of being replaced."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    expected = "Hello_there__January_01_2025_12-00-00.json"
    occupied = tmp_path / expected
    occupied.write_text("someone else's conversation", encoding="utf-8")

    with mock.patch("interpreter.core.core.datetime") as frozen:
        frozen.now.return_value = datetime(2025, 1, 1, 12, 0, 0)
        with mock.patch.object(oi, "_respond_and_store", return_value=iter([])):
            list(oi._streaming_chat(message="Hello there world", display=False))

    assert oi.conversation_filename == (
        "Hello_there_2__January_01_2025_12-00-00.json"
    )
    assert occupied.read_text(encoding="utf-8") == "someone else's conversation"
    assert (tmp_path / oi.conversation_filename).exists()


def test_live_conversation_is_not_visible_to_the_navigator(tmp_path):
    """The reservation is a .reserve sentinel, so --conversations never loads it.

    An empty .json created before streaming would be listed by the navigator and
    fail json.load() if the user selected the in-progress conversation.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def stream():
        yield {"role": "assistant", "type": "message", "content": "hi"}

    with mock.patch.object(oi, "_respond_and_store", side_effect=stream):
        generator = oi._streaming_chat(message="Hello there world", display=False)
        next(generator)

        assert list(tmp_path.glob("*.json")) == []
        assert list(tmp_path.glob("*.reserve"))

        list(generator)

    assert list(tmp_path.glob("*.reserve")) == []
    assert (tmp_path / oi.conversation_filename).exists()
    json.loads((tmp_path / oi.conversation_filename).read_text(encoding="utf-8"))


def test_a_stale_reservation_sentinel_moves_to_the_next_name(tmp_path):
    """A name another stream is already reserving is skipped, not stolen.

    The sentinel is created with O_EXCL, so a second reservation of the same
    name raises FileExistsError and the loop takes the next candidate
    (FileExistsError branch of the naming loop).
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    base = "Hello_there__January_01_2025_12-00-00"
    stale = tmp_path / f"{base}.json.reserve"
    stale.write_text("", encoding="utf-8")

    with mock.patch("interpreter.core.core.datetime") as frozen:
        frozen.now.return_value = datetime(2025, 1, 1, 12, 0, 0)
        with mock.patch.object(oi, "_respond_and_store", return_value=iter([])):
            list(oi._streaming_chat(message="Hello there world", display=False))

    assert (
        oi.conversation_filename
        == "Hello_there_2__January_01_2025_12-00-00.json"
    )
    # The other stream's sentinel is left alone; ours is cleaned up.
    assert stale.exists()
    assert list(tmp_path.glob("*.reserve")) == [stale]


def test_a_file_appearing_after_the_reservation_is_raced_to_the_next_name(tmp_path):
    """A candidate that appears between reservation and check is preserved.

    The stream releases only its own sentinel before continuing to a sibling;
    the competing JSON that appeared at the original candidate must survive.
    """
    import os as _os
    from pathlib import Path

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    real_open = _os.open
    raced = {"done": False}

    def racing_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if not raced["done"] and str(path).endswith(".json.reserve"):
            raced["done"] = True
            Path(str(path)[: -len(".reserve")]).write_text("raced", encoding="utf-8")
        return fd

    with mock.patch("interpreter.core.core.datetime") as frozen:
        frozen.now.return_value = datetime(2025, 1, 1, 12, 0, 0)
        with mock.patch.object(oi, "_respond_and_store", return_value=iter([])):
            with mock.patch("interpreter.core.core.os.open", racing_open):
                list(oi._streaming_chat(message="Hello there world", display=False))

    assert (
        oi.conversation_filename
        == "Hello_there_2__January_01_2025_12-00-00.json"
    )
    assert (
        tmp_path / "Hello_there__January_01_2025_12-00-00.json"
    ).read_text(encoding="utf-8") == "raced"
    assert list(tmp_path.glob("*.reserve")) == []


def test_naming_falls_back_to_a_temp_name_when_every_candidate_is_reserved(tmp_path):
    """After 100 refused reservations the name comes from mkstemp, unguessable.

    The sentinel path cannot collide there, so the fallback is what runs when
    a hostile or pathological directory pins every readable candidate.
    """
    import tempfile as _tempfile
    from pathlib import Path

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    words = "Hello_there"
    date = "January_01_2025_12-00-00"
    for attempt in range(1, 101):
        name = words if attempt == 1 else f"{words}_{attempt}"
        (tmp_path / f"{name}__{date}.json.reserve").write_text("", encoding="utf-8")

    real_mkstemp = _tempfile.mkstemp
    raced = {"done": False, "path": None}

    def racing_mkstemp(*args, **kwargs):
        if raced["done"]:
            # Force a random component containing "__" before the date.
            path = os.path.join(
                kwargs["dir"],
                kwargs["prefix"] + "ab__cd12" + kwargs["suffix"],
            )
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            return fd, path
        fd, path = real_mkstemp(*args, **kwargs)
        raced["done"] = True
        # Another process claims the name between mkstemp and the recheck.
        raced["path"] = str(path)[: -len(".reserve")]
        Path(raced["path"]).write_text("raced", encoding="utf-8")
        return fd, path

    with mock.patch("interpreter.core.core.datetime") as frozen:
        frozen.now.return_value = datetime(2025, 1, 1, 12, 0, 0)
        with mock.patch.object(oi, "_respond_and_store", return_value=iter([])):
            with mock.patch("tempfile.mkstemp", racing_mkstemp):
                list(oi._streaming_chat(message="Hello there world", display=False))

    assert oi.conversation_filename.endswith(".json")
    assert oi.conversation_filename not in {
        f"{(words if a == 1 else f'{words}_{a}')}__{date}.json" for a in range(1, 101)
    }
    assert (tmp_path / oi.conversation_filename).exists()
    # The competing file survived and is not the one this conversation saved
    # under: the recheck after mkstemp is what keeps both conversations.
    assert raced["path"] is not None
    assert Path(raced["path"]).read_text(encoding="utf-8") == "raced"
    assert oi.conversation_filename != os.path.basename(raced["path"])
    # The fallback keeps the fixed date suffix before .json even when the
    # random component contains "__".
    assert oi.conversation_filename.endswith(f"__{date}.json")
    assert "ab__cd12" in oi.conversation_filename
    assert (
        oi._conversation_filename_date_segment(oi.conversation_filename)
        == date
    )
    # Only the 100 stale sentinels remain: the raced mkstemp reservation was
    # unlinked when it lost, and ours is unlinked once the stream finishes.
    assert len(list(tmp_path.glob("*.reserve"))) == 100


def test_title_helpers_filter_injected_messages_and_normalise_the_slug():
    """The transcript keeps only real turns, and the slug is filename-safe.

    Terminal-injected user alerts and review chunks are not conversation
    text, non-string content cannot be rendered, and model output needs its
    whitespace, underscores, and length normalised before it becomes a
    filename segment.
    """
    oi = OpenInterpreter()

    assert (
        oi._is_user_message_for_conversation_title(
            {"role": "user", "type": "message", "content": "hi", "alert_kind": "notice"}
        )
        is False
    )
    assert (
        oi._is_assistant_message_for_conversation_title(
            {"role": "assistant", "type": "review", "content": "safe"}
        )
        is False
    )
    assert (
        oi._is_assistant_message_for_conversation_title(
            {"role": "assistant", "type": "message", "content": ["not", "text"]}
        )
        is False
    )
    assert (
        oi._is_assistant_message_for_conversation_title(
            {"role": "assistant", "type": "message", "content": "   "}
        )
        is False
    )

    # Double spaces and doubled underscores collapse; punctuation becomes
    # separators; only the first line survives.
    assert (
        oi._sanitize_conversation_title_slug("Trip  planning!! __ 2025\nNext line")
        == "Trip_planning_2025"
    )
    long_slug = oi._sanitize_conversation_title_slug("x" * 100)
    assert len(long_slug) == 80


def test_conversation_filename_budget_falls_back_without_pathconf(tmp_path):
    """Windows has no os.pathconf, so the budget falls back to 255 units.

    `os.pathconf` is Unix-only. Without the fallback, conversation history
    would crash on Windows instead of writing a file.
    """
    oi = OpenInterpreter()
    oi.conversation_history_path = str(tmp_path)

    with mock.patch(
        "interpreter.core.core.os.pathconf",
        side_effect=AttributeError,
        create=True,
    ):
        assert oi._conversation_filename_byte_budget() == 255


def test_conversation_title_filename_fits_the_reserve_sentinel(tmp_path):
    """Generated names leave room for the `.reserve` sentinel beside them.

    The character cap alone is not enough: 80 CJK characters encode to 240
    UTF-8 bytes, and the date segment plus `.json.reserve` push the sentinel
    past the 255-byte per-component limit, so the rename fails even though
    the JSON name itself fits. The builder must trim the slug by encoded
    length so both the JSON name and its sentinel can be created.
    """
    oi = OpenInterpreter()
    oi.conversation_history_path = str(tmp_path)
    date_segment = "September_30_2026_23-59-59"

    filename = oi._conversation_title_filename("中" * 80, date_segment)

    name_max = oi._conversation_filename_byte_budget()
    assert len((filename + ".reserve").encode("utf-8")) <= name_max
    assert filename.startswith("中")
    assert filename.endswith(f"__{date_segment}.json")


def test_conversation_title_filename_budgets_collision_suffixes(tmp_path):
    """A collision suffix is budgeted against the same filename limit.

    Collision handling appends `_{n}` when the name is taken. A slug that
    already consumes the byte budget must shrink further to leave room for
    that suffix and the sentinel.
    """
    oi = OpenInterpreter()
    oi.conversation_history_path = str(tmp_path)
    date_segment = "September_30_2026_23-59-59"

    filename = oi._conversation_title_filename(
        "中" * 80, date_segment, collision_index=100
    )

    name_max = oi._conversation_filename_byte_budget()
    assert filename.endswith(f"__{date_segment}_100.json")
    assert len((filename + ".reserve").encode("utf-8")) <= name_max


def test_replacement_name_falls_back_when_numbering_exceeds_the_budget(tmp_path):
    """A near-limit stem must not make the replacement save raise ENAMETOOLONG.

    Replacement names are built by appending `_{n}` to the existing stem. When
    the stem already fills the per-component budget, every numbered sibling is
    uncreatable, so the save has to use the short mkstemp name instead.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)

    stem = "x" * 50 + "__January_01_2025_12-00-00"
    final_path = str(tmp_path / f"{stem}.json")
    with mock.patch.object(oi, "_conversation_filename_byte_budget", return_value=60):
        replacement = oi._reserve_replacement_conversation(final_path)

    assert replacement is not None
    destination, reservation = replacement
    filename = os.path.basename(destination)
    try:
        assert filename.startswith(".conversation")
        assert len((filename + ".reserve").encode("utf-8")) <= 60
        assert os.path.basename(reservation) == filename + ".reserve"
    finally:
        oi._release_conversation_reservation(reservation)


def test_replacement_name_falls_back_when_reserving_raises(tmp_path):
    """An OSError while reserving a sibling name must not abort the save.

    The replacement runs from the save's cleanup, so an exception there would
    mask the outcome of a save that has not happened yet.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    final_path = str(tmp_path / "untitled__January_01_2025_12-00-00.json")

    with mock.patch.object(
        oi,
        "_reserve_conversation_path",
        side_effect=OSError(errno.ENAMETOOLONG, "name too long"),
    ):
        replacement = oi._reserve_replacement_conversation(final_path)

    assert replacement is not None
    destination, reservation = replacement
    filename = os.path.basename(destination)
    try:
        assert filename.startswith(".conversation")
    finally:
        oi._release_conversation_reservation(reservation)


def test_rename_fits_an_over_long_utf8_title(tmp_path):
    """%rename succeeds for a CJK title that overflows the sentinel name.

    A slug of 80 CJK characters passes the character cap, but the `.reserve`
    sentinel beside its JSON name exceeds NAME_MAX. The rename must fit the
    name instead of reporting `ENAMETOOLONG`, and the saved file must be the
    only JSON left in the directory.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "untitled__September_30_2026_23-59-59.json"
    path.write_text(json.dumps({"messages": []}), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.display_message = lambda _message: None

    assert oi.rename_conversation_file_from_llm_title(manual_title="中" * 80)

    written = [p.name for p in tmp_path.glob("*.json")]
    assert written == [oi.conversation_filename]
    assert oi.conversation_filename != "untitled__September_30_2026_23-59-59.json"
    assert len(oi.conversation_filename.encode("utf-8")) <= 255
    assert list(tmp_path.glob("*.reserve")) == []


def test_messages_addressed_to_another_recipient_are_not_title_eligible():
    """Output for a terminal or computer is not what the user or model said.

    The normal provider request drops messages whose recipient is not the
    assistant. Title generation must apply the same rule, or a Python caller's
    history sends terminal and tool output to the provider inside the title
    prompt.
    """
    oi = OpenInterpreter()
    terminal_output = {
        "role": "user",
        "type": "message",
        "content": "output for the terminal",
        "recipient": "terminal",
    }
    computer_output = {
        "role": "assistant",
        "type": "message",
        "content": "tool finished",
        "recipient": "computer",
    }

    assert oi._is_user_message_for_conversation_title(terminal_output) is False
    assert oi._is_assistant_message_for_conversation_title(computer_output) is False
    assert (
        oi._is_user_message_for_conversation_title(
            {"role": "user", "type": "message", "content": "typed"}
        )
        is True
    )
    assert (
        oi._is_assistant_message_for_conversation_title(
            {"role": "assistant", "type": "message", "content": "spoken"}
        )
        is True
    )


def test_generated_rename_checks_the_file_before_asking_the_model(
    interpreter_with_conversation_file,
):
    """An unsaved conversation is rejected without sending its transcript.

    A stream can reserve a filename and hold messages before its first save.
    Checking the source file only after the title request wastes a provider
    call and exposes the transcript for a rename that cannot run.
    """
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [{"role": "user", "type": "message", "content": "Unsaved message"}]
    os.remove(os.path.join(oi.conversation_history_path, oi.conversation_filename))
    oi.llm = mock.Mock()
    shown = []
    oi.display_message = shown.append

    assert oi.rename_conversation_file_from_llm_title() is False

    oi.llm.run.assert_not_called()
    assert any("has not been saved" in message for message in shown)


def test_rename_captures_the_source_before_another_stream_replaces_it(
    interpreter_with_conversation_file,
):
    """A reset and new stream during the source check make a rename stale.

    The source filename, path, identity, messages, and title input must be
    captured together under the conversation lock. Otherwise a reset can
    replace the name while the rename still holds the old path, letting the
    move hand the old file to the new conversation and overwrite it on save.
    """
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [
        {"role": "user", "type": "message", "content": "First conversation about apples"},
        {"role": "assistant", "type": "message", "content": "Sure"},
    ]
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)
    with open(old_path, "rb") as f:
        old_bytes = f.read()

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond
    started = {}
    real_isfile = os.path.isfile

    def isfile_then_replace_source(path):
        result = real_isfile(path)
        if (
            result
            and "stream" not in started
            and os.path.abspath(str(path)) == os.path.abspath(old_path)
        ):
            oi.reset()
            stream = oi._streaming_chat(
                message="Second conversation about pears", display=False
            )
            next(stream)
            started["stream"] = stream
            started["filename"] = oi.conversation_filename
        return result

    with mock.patch(
        "interpreter.core.core.os.path.isfile", side_effect=isfile_then_replace_source
    ), mock.patch.object(
        oi, "_run_llm_for_conversation_title_slug", return_value="Trip_planning"
    ):
        try:
            assert not oi.rename_conversation_file_from_llm_title()
            assert oi.conversation_filename == started["filename"]
            with open(old_path, "rb") as f:
                assert f.read() == old_bytes
            assert not any(
                name.startswith("Trip_planning__")
                for name in os.listdir(oi.conversation_history_path)
            )
        finally:
            started["stream"].close()

    assert oi._conversation_owner is None
    assert not any(
        name.endswith(".reserve")
        for name in os.listdir(oi.conversation_history_path)
    )


def test_rename_reports_a_sentinel_that_cannot_be_removed(
    interpreter_with_conversation_file,
):
    """A rename that moved the file stays committed when cleanup fails.

    Raising from the cleanup block would leave `conversation_filename` on the
    vacated name, so the next save could recreate the old path behind the
    renamed conversation.
    """
    oi = interpreter_with_conversation_file
    shown = []
    oi.display_message = shown.append
    real_unlink = os.unlink

    def failing_unlink(path, *args, **kwargs):
        if str(path).endswith(".reserve"):
            raise PermissionError("read-only directory")
        return real_unlink(path, *args, **kwargs)

    with mock.patch("interpreter.core.core.os.unlink", side_effect=failing_unlink):
        assert oi.rename_conversation_file_from_llm_title(manual_title="Some title")

    new_filename = "Some_title__January_01_2025_12-00-00.json"
    assert oi.conversation_filename == new_filename
    assert os.path.isfile(os.path.join(oi.conversation_history_path, new_filename))
    assert any("reservation could not be removed" in message for message in shown)


def test_reset_mid_stream_releases_the_reservation(tmp_path):
    """A reset between chunks must not strand the stream's sentinel.

    Closing a stream whose conversation was reset skips the save, but the
    reservation was created before streaming and must still be removed, or the
    name stays refused for the rest of the session.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi.computer = mock.Mock()

    def respond():
        yield {"type": "message", "content": "first"}
        yield {"type": "message", "content": "second"}

    oi._respond_and_store = respond

    stream = oi._streaming_chat(message="Hello there world", display=False)
    next(stream)
    oi.reset()
    stream.close()

    assert oi.conversation_filename is None
    assert list(tmp_path.glob("*.reserve")) == []
    assert list(tmp_path.glob("*.json")) == []


def test_streaming_chat_forgets_a_new_name_on_keyboard_interrupt(tmp_path):
    """Ctrl-C during the first save must not leave an unowned filename.

    `json.dump` raises KeyboardInterrupt, which is a BaseException, so an
    `except Exception` cleanup never cleared the allocated name. The name was
    already released, and a later turn could reuse it without reserving.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    with mock.patch("interpreter.core.core.json.dump", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            list(oi._streaming_chat(message="Hello there world", display=False))

    assert oi.conversation_filename is None
    assert list(tmp_path.glob("*.reserve")) == []


def test_streaming_chat_keeps_a_committed_name_when_temp_cleanup_fails(tmp_path):
    """A temp-file unlink failure after `os.replace` must keep the name.

    The JSON is already committed at that point; clearing the filename would
    make a later turn allocate a new name while the saved file stays orphaned
    under the old one.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond
    real_exists = os.path.exists
    real_unlink = os.unlink

    def still_exists(path):
        if str(path).endswith(".tmp"):
            return True
        return real_exists(path)

    def failing_unlink(path, *args, **kwargs):
        if str(path).endswith(".tmp"):
            raise OSError("temporary file busy")
        return real_unlink(path, *args, **kwargs)

    with mock.patch("interpreter.core.core.os.path.exists", side_effect=still_exists):
        with mock.patch("interpreter.core.core.os.unlink", side_effect=failing_unlink):
            with pytest.raises(OSError, match="temporary file busy"):
                list(oi._streaming_chat(message="Hello there world", display=False))

    assert oi.conversation_filename is not None
    assert (tmp_path / oi.conversation_filename).is_file()


def test_streaming_chat_writes_under_a_new_name_when_the_file_was_replaced(tmp_path):
    """A save must not overwrite a file another process replaced while open.

    The session recorded the inode of its conversation. If the path now names a
    different file, continuing under a sibling name keeps both conversations.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    original = tmp_path / "untitled__January_01_2025_12-00-00.json"
    original.write_text(json.dumps({"messages": ["ours"]}), encoding="utf-8")
    oi.conversation_filename = original.name

    replacement = tmp_path / "replacement.tmp"
    replacement.write_text(json.dumps({"messages": ["theirs"]}), encoding="utf-8")
    os.replace(replacement, original)

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond
    list(oi._streaming_chat(message="hi", display=False))

    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00_2.json"
    assert json.loads(original.read_text(encoding="utf-8")) == {"messages": ["theirs"]}
    saved = tmp_path / oi.conversation_filename
    assert json.loads(saved.read_text(encoding="utf-8")) != {"messages": ["theirs"]}


def test_streaming_chat_keeps_its_name_when_the_replacement_save_fails(tmp_path):
    """A failed save must not adopt the sibling name it reserved.

    The takeover is detected before writing, so the sibling name is reserved
    first. If the JSON write then fails, the conversation still owns the
    original path: keeping that name lets the next save detect the takeover
    again instead of silently continuing under a sibling file that was never
    written.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    original = tmp_path / "untitled__January_01_2025_12-00-00.json"
    original.write_text(json.dumps({"messages": ["ours"]}), encoding="utf-8")
    oi.conversation_filename = original.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))

    # Another process takes over the path while this session holds it.
    theirs = tmp_path / "replacement.tmp"
    theirs.write_text(json.dumps({"messages": ["theirs"]}), encoding="utf-8")
    os.replace(theirs, original)

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    # Fail at the rename that commits the file, not at json.dump: only a
    # failure at or after the commit point proves the name is adopted last.
    with mock.patch(
        "interpreter.core.core.os.replace", side_effect=OSError("disk full")
    ):
        with pytest.raises(OSError, match="disk full"):
            list(oi._streaming_chat(message="hi", display=False))

    assert oi.conversation_filename == original.name
    assert json.loads(original.read_text(encoding="utf-8")) == {"messages": ["theirs"]}
    assert not (tmp_path / "untitled__January_01_2025_12-00-00_2.json").exists()
    assert list(tmp_path.glob("*.reserve")) == []

    # A later save detects the takeover again and lands on a sibling.
    list(oi._streaming_chat(message="again", display=False))

    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00_2.json"
    assert json.loads(original.read_text(encoding="utf-8")) == {"messages": ["theirs"]}


def test_streaming_chat_forgets_a_name_when_history_is_disabled_mid_stream(tmp_path):
    """Disabling history mid-stream must not leave an unwritten name attached.

    The name is reserved before streaming so an interrupted stream can still
    save. If a callback turns conversation_history off, nothing is saved, and
    keeping the name would make a later session write a brand-new file under a
    name this one never used.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def respond():
        oi.conversation_history = False
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    list(oi._streaming_chat(message="Hello there world", display=False))

    assert oi.conversation_filename is None
    assert list(tmp_path.glob("*.json")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_rename_rejected_when_the_file_is_replaced_during_the_title_request(
    interpreter_with_conversation_file,
):
    """A title request must not rename a file another process took over.

    The model call runs without the lock. If the path is replaced while the
    model runs, moving it would rename the other conversation's log and leave
    this one pointing at a name it does not own.
    """
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [
        {"role": "user", "type": "message", "content": "Plan a trip"},
        {"role": "assistant", "type": "message", "content": "Sure"},
    ]
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)

    def replace_then_title(transcript, announce=False):
        decoy = os.path.join(oi.conversation_history_path, "decoy.tmp")
        with open(decoy, "w", encoding="utf-8") as f:
            json.dump({"messages": ["theirs"]}, f)
        os.replace(decoy, old_path)
        return "Trip_planning"

    with mock.patch.object(
        oi, "_run_llm_for_conversation_title_slug", side_effect=replace_then_title
    ):
        assert not oi.rename_conversation_file_from_llm_title()

    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"
    with open(old_path, encoding="utf-8") as f:
        assert json.load(f) == {"messages": ["theirs"]}
    assert not os.path.exists(
        os.path.join(
            oi.conversation_history_path,
            "Trip_planning__January_01_2025_12-00-00.json",
        )
    )
    assert not any(
        name.endswith(".reserve") for name in os.listdir(oi.conversation_history_path)
    )


def test_rename_rejected_when_another_conversation_is_loaded_during_the_title_request(
    interpreter_with_conversation_file,
):
    """A load that wins the race makes the pending rename stale.

    The file still belongs to the old conversation, but the interpreter now
    points at the loaded one; renaming the old file would claim it for a
    conversation the user is no longer in.
    """
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [
        {"role": "user", "type": "message", "content": "Plan a trip"},
        {"role": "assistant", "type": "message", "content": "Sure"},
    ]
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)

    def load_then_title(transcript, announce=False):
        oi.conversation_filename = "loaded__January_01_2025_12-00-00.json"
        return "Trip_planning"

    with mock.patch.object(
        oi, "_run_llm_for_conversation_title_slug", side_effect=load_then_title
    ):
        assert not oi.rename_conversation_file_from_llm_title()

    assert oi.conversation_filename == "loaded__January_01_2025_12-00-00.json"
    assert os.path.isfile(old_path)
    assert not os.path.exists(
        os.path.join(
            oi.conversation_history_path,
            "Trip_planning__January_01_2025_12-00-00.json",
        )
    )


def _decoy_replacement_for(should_intercept):
    """Swap a decoy file over the destination right after a committing replace.

    Simulates another process replacing the destination between the atomic
    replace and any later stat of the path, so tests can prove the identity
    recorded is that of the file this operation committed.
    """
    real_replace = os.replace
    captured = {}

    def replace(src, dst):
        if not should_intercept(dst):
            return real_replace(src, dst)
        committed = os.stat(src)
        real_replace(src, dst)
        decoy = str(dst) + ".decoy"
        with open(decoy, "w", encoding="utf-8") as f:
            json.dump({"messages": ["decoy"]}, f)
        real_replace(decoy, dst)
        decoy_stat = os.stat(dst)
        captured["committed"] = (committed.st_dev, committed.st_ino)
        captured["decoy"] = (decoy_stat.st_dev, decoy_stat.st_ino)

    return replace, captured


def test_replacement_name_measures_only_the_basename(tmp_path):
    """A replacement name must be bounded by its component, not its full path.

    PC_NAME_MAX limits the basename; counting the history directory would
    reject a sibling that fits and force the undated mkstemp fallback.
    """
    history_dir = tmp_path / ("d" * 100)
    history_dir.mkdir()
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(history_dir)
    stem = "Chat__January_01_2025_12-00-00"
    expected = f"{stem}_2.json"
    budget = len((expected + ".reserve").encode("utf-8"))
    assert len((str(history_dir / expected) + ".reserve").encode("utf-8")) > budget

    with mock.patch.object(
        oi, "_conversation_filename_byte_budget", return_value=budget
    ):
        replacement = oi._reserve_replacement_conversation(
            os.path.join(str(history_dir), f"{stem}.json")
        )

    assert replacement is not None
    destination, reservation = replacement
    filename = os.path.basename(destination)
    try:
        assert filename == expected
        assert os.path.basename(reservation) == expected + ".reserve"
        assert os.path.isfile(reservation)
    finally:
        oi._release_conversation_reservation(reservation)


def test_streaming_save_records_the_identity_it_committed(tmp_path):
    """A save must record the inode it placed at the path, not a later stat.

    If another process replaces the destination right after os.replace, a
    post-write stat records the other file's inode, and the next save then
    believes it owns that file and can overwrite it.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond
    replace, captured = _decoy_replacement_for(lambda dst: dst.endswith(".json"))
    with mock.patch("interpreter.core.core.os.replace", side_effect=replace):
        list(oi._streaming_chat(message="Hello there world", display=False))

    saved_name = oi.conversation_filename
    assert captured["committed"] != captured["decoy"]
    assert oi._conversation_file_identity == captured["committed"]
    saved_path = tmp_path / saved_name
    assert json.loads(saved_path.read_text(encoding="utf-8")) == {
        "messages": ["decoy"]
    }

    list(oi._streaming_chat(message="again", display=False))

    assert oi.conversation_filename == saved_name[:-5] + "_2.json"
    sibling = tmp_path / oi.conversation_filename
    assert json.loads(sibling.read_text(encoding="utf-8"))[-1]["content"] == "again"
    assert json.loads(saved_path.read_text(encoding="utf-8")) == {
        "messages": ["decoy"]
    }
    assert list(tmp_path.glob("*.reserve")) == []


def test_manual_rename_records_the_identity_of_the_moved_file(
    interpreter_with_conversation_file,
):
    """An explicit rename must record the inode it moved, not re-stat the name.

    A process replacing the destination between os.replace and the state
    update would otherwise make this conversation adopt the other file's
    identity and overwrite it on the next save.
    """
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)
    new_name = "Some_title_here__January_01_2025_12-00-00.json"
    replace, captured = _decoy_replacement_for(
        lambda dst: os.path.basename(dst) == new_name
    )

    with mock.patch("interpreter.core.core.os.replace", side_effect=replace):
        renamed = oi.rename_conversation_file_from_llm_title(
            manual_title="Some title here!"
        )

    assert renamed is True
    assert oi.conversation_filename == new_name
    assert captured["committed"] != captured["decoy"]
    assert oi._conversation_file_identity == captured["committed"]
    assert not os.path.exists(old_path)
    new_path = os.path.join(oi.conversation_history_path, new_name)
    with open(new_path, encoding="utf-8") as f:
        assert json.load(f) == {"messages": ["decoy"]}
    assert not [
        name
        for name in os.listdir(oi.conversation_history_path)
        if name.endswith(".reserve")
    ]


def test_streaming_chat_rejects_an_overlapping_stream(tmp_path):
    """A second stream cannot take over the active stream's conversation.

    The first stream may have reserved a filename without writing its JSON
    yet. A second stream must be rejected before it changes messages or file
    ownership, or closing the first stream could free the name while the
    second stream later overwrites another conversation under it.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi.computer = mock.Mock()

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    stream_a = oi._streaming_chat(
        message="First conversation about apples", display=False
    )
    next(stream_a)
    first_name = oi.conversation_filename
    messages_before = list(oi.messages)
    stream_b = oi._streaming_chat(
        message="Second conversation about pears", display=False
    )
    try:
        with pytest.raises(RuntimeError, match="already streaming"):
            next(stream_b)
        assert oi.conversation_filename == first_name
        assert oi.messages == messages_before
        assert oi._conversation_owner is not None
        assert list(tmp_path.glob("*.reserve")) == [
            tmp_path / (first_name + ".reserve")
        ]
    finally:
        stream_b.close()
        stream_a.close()

    assert oi._conversation_owner is None
    assert list(tmp_path.glob("*.reserve")) == []


def test_streaming_chat_handles_concurrent_history_directory_creation(tmp_path):
    """Another session may create the history directory before this stream.

    First chats from separate sessions can both see the directory missing;
    makedirs must use exist_ok=True so the loser does not fail before
    exclusive filename allocation.
    """
    conv_dir = tmp_path / "conversations"
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(conv_dir)
    oi.display_message = lambda _message: None
    oi.computer = mock.Mock()

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond
    real_makedirs = os.makedirs

    def racing_makedirs(path, mode=0o777, exist_ok=False):
        real_makedirs(path, mode=mode, exist_ok=True)
        return real_makedirs(path, mode=mode, exist_ok=exist_ok)

    with mock.patch(
        "interpreter.core.core.os.makedirs", side_effect=racing_makedirs
    ):
        list(oi._streaming_chat(message="Hello there world", display=False))

    assert conv_dir.is_dir()
    assert list(conv_dir.glob("*.json"))


def test_streaming_chat_rejects_regular_file_history_path(tmp_path):
    """A regular file at conversation_history_path still fails directory setup."""
    history_path = tmp_path / "conversations"
    history_path.write_text("not a directory", encoding="utf-8")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(history_path)
    oi.display_message = lambda _message: None

    with pytest.raises(FileExistsError):
        next(oi._streaming_chat(message="Hello there world", display=False))

    assert oi._conversation_owner is None


def test_closing_a_discarded_stream_does_not_save_the_replacement_stream(tmp_path):
    """Closing a stream after reset() must not persist the next stream's chat.

    reset() clears the current conversation; a new stream can then allocate a
    name and start before the old stream's generator is closed. The old
    finally must release only its own reservation.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi.computer = mock.Mock()

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    stream_a = oi._streaming_chat(
        message="First conversation about apples", display=False
    )
    next(stream_a)
    first_name = oi.conversation_filename
    oi.reset()

    stream_b = oi._streaming_chat(
        message="Second conversation about pears", display=False
    )
    next(stream_b)
    second_name = oi.conversation_filename
    assert first_name != second_name

    stream_a.close()

    assert oi.conversation_filename == second_name
    assert list(tmp_path.glob("*.json")) == []
    assert list(tmp_path.glob("*.reserve")) == [tmp_path / (second_name + ".reserve")]

    list(stream_b)

    assert oi.conversation_filename == second_name
    assert list(tmp_path.glob("*.reserve")) == []
    saved = json.loads((tmp_path / second_name).read_text(encoding="utf-8"))
    assert saved[-1]["content"] == "Second conversation about pears"


def test_closing_a_discarded_stream_does_not_overwrite_a_loaded_conversation(tmp_path):
    """Closing a stream after loading must leave the loaded conversation alone.

    Loading replaces the current conversation and releases stream ownership;
    the old stream's finally must not write over the file just loaded.
    """
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    loaded_messages = [{"role": "user", "type": "message", "content": "loaded talk"}]
    loaded_path = conv_dir / "test_chat__2024.json"
    loaded_path.write_text(json.dumps(loaded_messages, indent=2) + "\n", encoding="utf-8")
    before_stat = os.stat(loaded_path)
    before_bytes = loaded_path.read_bytes()

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(conv_dir)
    oi.display_message = lambda _message: None
    oi.computer = mock.Mock()

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond

    stream_a = oi._streaming_chat(
        message="First conversation about apples", display=False
    )
    next(stream_a)

    seen = {}

    def capture_chat():
        seen["owner"] = oi._conversation_owner
        seen["filename"] = oi.conversation_filename
        seen["identity"] = oi._conversation_file_identity
        seen["messages"] = list(oi.messages)

    oi.chat = mock.Mock(side_effect=capture_chat)
    with mock.patch(
        "interpreter.terminal_interface.conversation_navigator.get_storage_path",
        return_value=str(conv_dir),
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.inquirer.prompt",
        return_value={"name": "test chat... (2024)"},
    ), mock.patch(
        "interpreter.terminal_interface.conversation_navigator.render_past_conversation"
    ):
        conversation_navigator(oi)

    assert seen["owner"] is None
    assert seen["filename"] == "test_chat__2024.json"
    assert seen["identity"] == (before_stat.st_dev, before_stat.st_ino)
    assert seen["messages"] == loaded_messages

    stream_a.close()

    after_stat = os.stat(loaded_path)
    assert (after_stat.st_dev, after_stat.st_ino) == (
        before_stat.st_dev,
        before_stat.st_ino,
    )
    assert loaded_path.read_bytes() == before_bytes
    assert oi.conversation_filename == "test_chat__2024.json"
    assert oi.messages == loaded_messages
    assert sorted(p.name for p in conv_dir.glob("*.json")) == ["test_chat__2024.json"]
    assert list(conv_dir.glob("*.reserve")) == []


def test_rejected_overlapping_chat_leaves_responding_for_owner(
    interpreter_with_conversation_file,
):
    """A rejected second chat must not clear the active owner's responding flag."""
    oi = interpreter_with_conversation_file
    owner = object()
    oi._conversation_owner = owner
    oi.responding = True

    with pytest.raises(RuntimeError, match="already streaming"):
        oi.chat(message="second", display=False)

    assert oi.responding is True
    assert oi._conversation_owner is owner


def test_streaming_filename_skips_non_text_opener(tmp_path):
    """A console item without content does not break filename allocation."""
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = None
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond
    messages = [
        {"role": "computer", "type": "console", "format": "output"},
        {"role": "user", "type": "message", "content": "Plan trip"},
    ]
    list(oi._streaming_chat(message=messages, display=False))

    assert oi.conversation_filename.startswith("Plan__")
    assert oi.messages[0] == {
        "role": "computer",
        "type": "console",
        "format": "output",
    }


def test_streaming_filename_uses_generic_prefix_without_text(tmp_path):
    """A history with no usable text gets a generic dated filename."""
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = None
    oi.display_message = lambda _message: None

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond
    messages = [{"role": "computer", "type": "console", "format": "output"}]
    list(oi._streaming_chat(message=messages, display=False))

    assert oi.conversation_filename.startswith("untitled__")
    assert oi.messages[0] == {
        "role": "computer",
        "type": "console",
        "format": "output",
    }


def test_streaming_retarget_to_moved_file_uses_sibling_instead_of_recreating_it(tmp_path):
    """Retargeting to an existing conversation that moved away keeps it as history."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    established_name = "established__January_01_2025_12-00-00.json"
    established = tmp_path / established_name
    established.write_text(json.dumps({"messages": ["old"]}), encoding="utf-8")
    moved = tmp_path / "moved-away.json"

    first_reply = threading.Event()
    continue_reply = threading.Event()

    def respond():
        first_reply.set()
        yield {"role": "assistant", "type": "message", "content": "first"}
        assert continue_reply.wait(5)
        yield {"role": "assistant", "type": "message", "content": "second"}

    oi._respond_and_store = respond
    stream = oi._streaming_chat(message="hello", display=False)
    first_chunk = next(stream)
    assert first_chunk["content"] == "first"
    assert first_reply.wait(5)

    oi.conversation_filename = established_name
    os.replace(established, moved)
    continue_reply.set()
    remaining = list(stream)

    assert remaining[-1]["content"] == "second"
    assert oi.conversation_filename == "established__January_01_2025_12-00-00_2.json"
    assert json.loads(moved.read_text(encoding="utf-8")) == {"messages": ["old"]}
    assert not established.exists()
    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    saved = json.loads(sibling.read_text(encoding="utf-8"))
    assert saved == oi.messages
    assert saved[0]["content"] == "hello"
    assert list(tmp_path.glob("*.reserve")) == []


def test_streaming_retarget_to_moved_file_keeps_selector_when_save_fails(tmp_path):
    """A failed save at a retargeted moved destination must not clear its selector."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    established_name = "established__January_01_2025_12-00-00.json"
    established = tmp_path / established_name
    established.write_text(json.dumps({"messages": ["old"]}), encoding="utf-8")
    moved = tmp_path / "moved-away.json"
    continue_reply = threading.Event()

    def respond():
        yield {"role": "assistant", "type": "message", "content": "first"}
        assert continue_reply.wait(5)
        yield {"role": "assistant", "type": "message", "content": "second"}

    oi._respond_and_store = respond
    stream = oi._streaming_chat(message="hello", display=False)
    next(stream)
    oi.conversation_filename = established_name
    os.replace(established, moved)
    continue_reply.set()
    with mock.patch(
        "interpreter.core.core.os.replace", side_effect=OSError("disk full")
    ):
        with pytest.raises(OSError, match="disk full"):
            list(stream)

    assert oi.conversation_filename == established_name
    assert json.loads(moved.read_text(encoding="utf-8")) == {"messages": ["old"]}
    assert not established.exists()
    assert not (tmp_path / "established__January_01_2025_12-00-00_2.json").exists()
    assert list(tmp_path.glob("*.reserve")) == []


def test_streaming_chat_saves_resumed_missing_file_as_sibling(tmp_path):
    """A missing file with a recorded identity must not overwrite a new reservation."""
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    original_name = "same__January_01_2025_12-00-00.json"
    original_path = tmp_path / original_name
    original_path.write_text("{}", encoding="utf-8")
    oi.conversation_filename = original_name
    original_path.unlink()
    reservation = tmp_path / (original_name + ".reserve")
    reservation.write_text("", encoding="utf-8")

    def respond():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond
    list(oi._streaming_chat(message="same", display=False))

    assert oi.conversation_filename == "same__January_01_2025_12-00-00_2.json"
    assert (tmp_path / oi.conversation_filename).is_file()
    assert reservation.is_file()
    assert not original_path.exists()


def test_streaming_filename_strips_nul(tmp_path):
    """A NUL in the first message cannot reach the reservation filename."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = None
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter([{"type": "message", "content": "ok"}])
    list(oi._streaming_chat(message="a\x00b", display=False))
    assert "\x00" not in oi.conversation_filename
    assert (tmp_path / oi.conversation_filename).is_file()


def test_streaming_filename_strips_all_control_characters(tmp_path):
    """Tabs and other Windows-invalid control characters never enter the first filename."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter([{"type": "message", "content": "ok"}])

    list(oi._streaming_chat(message="hello\tworld\x1f", display=False))

    filename = oi.conversation_filename
    assert filename is not None
    assert all(ord(char) >= 32 and ord(char) != 127 for char in filename)
    assert (tmp_path / filename).is_file()


def test_streaming_save_moves_reservation_when_cwd_changes(tmp_path, monkeypatch):
    """A relative history path reserves and releases the exact directory it selected."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    (dir_b / "history").mkdir(parents=True)
    monkeypatch.chdir(dir_a)
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = "history"
    oi.display_message = lambda _message: None

    def reply():
        yield {"role": "assistant", "type": "message", "content": "reply"}

    oi._respond_and_store = reply
    stream = oi._streaming_chat(message="hello", display=False)
    assert next(stream)["content"] == "reply"
    name = oi.conversation_filename
    assert (dir_a / "history" / (name + ".reserve")).is_file()

    monkeypatch.chdir(dir_b)
    list(stream)

    assert (dir_b / "history" / name).is_file()
    assert not (dir_a / "history" / name).exists()
    assert list((dir_a / "history").glob("*.reserve")) == []
    assert list((dir_b / "history").glob("*.reserve")) == []
    assert Path(oi.conversation_history_path) == dir_b / "history"


def test_streaming_chat_cancelled_turn_skips_save(tmp_path):
    """A quota cancellation from respond leaves no saved conversation for that turn."""
    import litellm

    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "untitled__January_01_2025_12-00-00.json"
    oi.display_message = lambda _message: None
    oi.messages = [
        {"role": "user", "type": "message", "content": "first"},
        {"role": "assistant", "type": "message", "content": "reply"},
    ]

    def quota_error(messages):
        raise litellm.exceptions.RateLimitError(
            "You exceeded your current quota", "openai", "gpt-4o"
        )

    oi.llm.run = quota_error
    with mock.patch(
        "interpreter.core.respond.display_markdown_message"
    ):
        list(oi._streaming_chat(message="second", display=False))
    assert not (tmp_path / oi.conversation_filename).exists()
    assert oi.responding is False


def test_streaming_chat_rejected_list_keeps_saved_snapshot(tmp_path):
    """A list that fails validation before output must not overwrite history."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    original = [{"role": "user", "type": "message", "content": "saved"}]
    path.write_text(json.dumps(original), encoding="utf-8")
    inode = path.stat().st_ino
    oi.conversation_filename = name
    assert oi._conversation_file_identity is not None
    oi.messages = original

    def fail():
        raise ValueError("unsupported message")
        yield

    oi._respond_and_store = fail
    with pytest.raises(ValueError, match="unsupported"):
        list(oi._streaming_chat(message=[{"role": "bad"}], display=False))
    assert json.loads(path.read_text(encoding="utf-8")) == original
    assert oi.messages == original
    assert oi.conversation_filename == name
    assert path.stat().st_ino == inode
    assert list(tmp_path.glob("*.json")) == [path]


def test_rename_rejects_unknown_file_identity(
    interpreter_with_conversation_file,
):
    """A configured name with no recorded file identity cannot be renamed."""
    oi = interpreter_with_conversation_file
    oi._conversation_file_identity = None
    with mock.patch.object(oi, "_run_llm_for_conversation_title_slug") as generate:
        assert not oi.rename_conversation_file_from_llm_title(
            manual_title="Some title"
        )
    generate.assert_not_called()


def test_configured_filename_conflict_saves_sibling(tmp_path):
    """An unrecorded configured name now occupied is not overwritten."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "configured__January_01_2025_12-00-00.json"
    oi.conversation_filename = name
    assert oi._conversation_file_identity is None
    occupied = tmp_path / name
    occupied.write_text('{"other": true}', encoding="utf-8")
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter([{"type": "message", "content": "ok"}])
    list(oi._streaming_chat(message="hi", display=False))
    assert oi.conversation_filename != name
    assert json.loads(occupied.read_text(encoding="utf-8")) == {"other": True}
    assert (tmp_path / oi.conversation_filename).is_file()


def test_streaming_chat_setup_failure_restores_replacement_history(tmp_path):
    """A failed history-directory setup leaves the previous conversation intact.

    Submitting replacement list B must not leave B installed under A's saved
    filename when setup raises before the responder runs.
    """
    history_path = tmp_path / "conversations"
    history_path.write_text("not a directory", encoding="utf-8")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(history_path)
    oi.conversation_filename = "untitled__January_01_2025_12-00-00.json"
    original = [{"role": "user", "type": "message", "content": "saved"}]
    oi.messages = original
    oi.last_messages_count = 1
    replacement = [{"role": "user", "type": "message", "content": "new"}]

    with pytest.raises(OSError):
        next(oi._streaming_chat(message=replacement, display=False))

    assert oi.messages is original
    assert oi.last_messages_count == 1
    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"
    assert oi._conversation_owner is None


def test_streaming_chat_setup_failure_removes_appended_string(tmp_path):
    """A string submitted during failed setup is removed from the history."""
    history_path = tmp_path / "conversations"
    history_path.write_text("not a directory", encoding="utf-8")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(history_path)
    original = [{"role": "user", "type": "message", "content": "saved"}]
    oi.messages = original
    oi.last_messages_count = 1

    with pytest.raises(OSError):
        next(oi._streaming_chat(message="new", display=False))

    assert oi.messages is original
    assert oi.messages == [{"role": "user", "type": "message", "content": "saved"}]
    assert oi.last_messages_count == 1
    assert oi.conversation_filename is None
    assert oi._conversation_owner is None


def test_streaming_chat_setup_failure_removes_appended_dict(tmp_path):
    """A dict submitted during failed setup is removed and keeps its keys."""
    history_path = tmp_path / "conversations"
    history_path.write_text("not a directory", encoding="utf-8")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(history_path)
    original = [{"role": "user", "type": "message", "content": "saved"}]
    oi.messages = original
    oi.last_messages_count = 1
    submitted = {"type": "message", "content": "new"}

    with pytest.raises(OSError):
        next(oi._streaming_chat(message=submitted, display=False))

    assert oi.messages is original
    assert oi.messages == [
        {"role": "user", "type": "message", "content": "saved"}
    ]
    assert "role" not in submitted
    assert oi.last_messages_count == 1
    assert oi.conversation_filename is None
    assert oi._conversation_owner is None


def test_streaming_chat_reservation_setup_failure_rolls_back(tmp_path):
    """A configured-name reservation failure leaves the turn unsubmitted."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "configured__January_01_2025_12-00-00.json"
    oi.conversation_filename = name
    original = [{"role": "user", "type": "message", "content": "saved"}]
    oi.messages = original
    oi.last_messages_count = 1

    with mock.patch.object(
        oi, "_reserve_conversation_path", side_effect=OSError("no")
    ):
        with pytest.raises(OSError, match="no"):
            next(oi._streaming_chat(message="hi", display=False))

    assert oi.messages is original
    assert oi.messages == [
        {"role": "user", "type": "message", "content": "saved"}
    ]
    assert oi.last_messages_count == 1
    assert oi.conversation_filename == name
    assert oi._conversation_owner is None


def test_streaming_chat_saves_turn_when_history_enabled_mid_stream(tmp_path):
    """Enabling history mid-stream still saves the current turn."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter):
        oi.conversation_history = True
        yield {"role": "assistant", "type": "message", "content": "reply"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="Hello there world", display=False))

    assert oi.conversation_filename is not None
    saved = json.loads(
        (tmp_path / oi.conversation_filename).read_text(encoding="utf-8")
    )
    assert saved[-1] == {"role": "assistant", "type": "message", "content": "reply"}
    assert list(tmp_path.glob("*.reserve")) == []


def test_early_close_saves_truncated_console_output(tmp_path):
    """Closing a stream after an oversized console chunk persists truncated text.

    The streamed delta keeps the full output, but the stored copy must be
    truncated before control is yielded to the consumer so the early-close
    save matches a completed snapshot.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True, max_output=100)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter):
        yield {
            "role": "computer",
            "type": "console",
            "format": "output",
            "content": "x" * 500,
        }

    chunks = []
    with mock.patch("interpreter.core.core.respond", fake_respond):
        stream = oi._streaming_chat(message="hi", display=False)
        try:
            for chunk in stream:
                chunks.append(chunk)
                if chunk.get("content"):
                    break
        finally:
            stream.close()

    streamed = "".join(
        chunk.get("content", "")
        for chunk in chunks
        if chunk.get("type") == "console" and chunk.get("format") == "output"
    )
    assert streamed == "x" * 500
    saved = json.loads(
        (tmp_path / oi.conversation_filename).read_text(encoding="utf-8")
    )
    assert "Output truncated" in saved[-1]["content"]
    assert len(saved[-1]["content"]) < 500


def test_failed_string_turn_is_rolled_back_and_not_saved(tmp_path):
    """A provider failure before output must not persist a string user turn.

    Dict and list messages already suppress the save and roll back the
    appended user message when the response fails before yielding anything;
    string input takes the same path so a failed turn leaves no JSON file and
    releases its reservation.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def fail():
        raise RuntimeError("provider unavailable")
        yield

    oi._respond_and_store = fail
    with pytest.raises(RuntimeError, match="provider unavailable"):
        list(oi._streaming_chat(message="hello", display=False))

    assert oi.messages == []
    assert oi.conversation_filename is None
    assert oi._conversation_owner is None
    assert list(tmp_path.iterdir()) == []


def test_explicit_new_filename_respects_existing_reservation(tmp_path):
    """A selected new filename whose reservation exists must not be written.

    Another writer (for example a rename targeting that name) holds the
    sentinel. Starting the stream must fail before the response runs rather
    than overwriting that writer's reservation or file.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chosen__January_01_2025_12-00-00.json"
    sentinel = tmp_path / (name + ".reserve")
    sentinel.write_text("", encoding="utf-8")
    oi.conversation_filename = name
    oi.messages = []
    oi._respond_and_store = lambda: iter([{"type": "message", "content": "reply"}])

    with pytest.raises(RuntimeError, match="reserved"):
        list(oi._streaming_chat(message="hello", display=False))

    assert oi.messages == []
    assert oi.conversation_filename == name
    assert oi._conversation_owner is None
    assert sentinel.is_file()
    assert not (tmp_path / name).exists()


def test_explicit_near_limit_filename_saves_with_hashed_reservation(
    tmp_path, monkeypatch
):
    """A valid filename that leaves no room for `.reserve` still saves.

    The reservation uses a fixed-length hashed sentinel beside the file instead
    of failing with ENAMETOOLONG, and the sentinel is removed after the save.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name_max = oi._conversation_filename_byte_budget()
    name = "x" * (name_max - len(".json")) + ".json"
    assert len(name.encode("utf-8")) == name_max
    assert len((name + ".reserve").encode("utf-8")) > name_max
    probe_path = tmp_path / name
    try:
        with open(probe_path, "wb"):
            pass
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) in (2, 3, 206):
            pytest.skip(
                "temporary directory does not support the maximum filename "
                "when full Windows paths are disabled"
            )
        raise
    else:
        probe_path.unlink()
    oi.conversation_filename = name
    oi.messages = []
    oi._respond_and_store = lambda: iter([{"type": "message", "content": "reply"}])
    real_replace = os.replace
    published_sentinels = []

    def observe_publication(source, destination):
        if os.path.basename(os.fspath(destination)) == name:
            published_sentinels.extend(
                path.name
                for path in tmp_path.iterdir()
                if path.name.endswith(".reserve")
            )
        return real_replace(source, destination)

    monkeypatch.setattr(
        "interpreter.core.core.os.replace", observe_publication
    )
    list(oi._streaming_chat(message="hello", display=False))

    saved_path = tmp_path / name
    assert published_sentinels
    assert all(len(sentinel.encode("utf-8")) <= name_max for sentinel in published_sentinels)
    assert saved_path.is_file()
    assert oi.conversation_filename == name
    assert not [path for path in tmp_path.iterdir() if path.name.endswith(".reserve")]
    assert json.loads(saved_path.read_text(encoding="utf-8"))[0]["content"] == "hello"


def test_save_respects_source_reservation_and_uses_sibling(tmp_path):
    """A save must not overwrite a path another writer has reserved.

    When the source sentinel is already held (for example by a rename), the
    conversation saves under a free sibling so neither committed version is
    lost.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    original = tmp_path / "untitled__January_01_2025_12-00-00.json"
    original.write_text(json.dumps({"messages": ["ours"]}), encoding="utf-8")
    oi.conversation_filename = original.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    sentinel = tmp_path / (original.name + ".reserve")
    sentinel.write_text("", encoding="utf-8")
    oi._respond_and_store = lambda: iter([{"type": "message", "content": "reply"}])

    list(oi._streaming_chat(message="hi", display=False))

    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00_2.json"
    assert json.loads(original.read_text(encoding="utf-8")) == {"messages": ["ours"]}
    assert sentinel.is_file()
    assert (tmp_path / oi.conversation_filename).is_file()
    assert not (tmp_path / (oi.conversation_filename + ".reserve")).exists()


def test_rename_aborts_when_source_is_reserved(interpreter_with_conversation_file):
    """A rename must not move a source whose reservation another writer holds."""
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)
    source_sentinel = old_path + ".reserve"
    Path(source_sentinel).write_text("", encoding="utf-8")

    assert not oi.rename_conversation_file_from_llm_title(manual_title="New title")

    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"
    assert os.path.isfile(old_path)
    assert os.path.isfile(source_sentinel)
    assert [
        path
        for path in Path(oi.conversation_history_path).iterdir()
        if path.name.endswith(".reserve")
        and path.name != os.path.basename(source_sentinel)
    ] == []


def test_rename_holds_source_reservation_during_replace(
    interpreter_with_conversation_file,
):
    """Manual rename reserves both source and destination across os.replace."""
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)
    real_replace = os.replace
    observed = {}

    def checking_replace(source, destination):
        observed["source"] = os.path.isfile(str(source) + ".reserve")
        observed["destination"] = os.path.isfile(str(destination) + ".reserve")
        real_replace(source, destination)

    with mock.patch(
        "interpreter.core.core.os.replace", side_effect=checking_replace
    ):
        assert oi.rename_conversation_file_from_llm_title(manual_title="New title")

    assert observed == {"source": True, "destination": True}
    assert not os.path.exists(old_path)
    assert [
        path
        for path in Path(oi.conversation_history_path).iterdir()
        if path.name.endswith(".reserve")
    ] == []


def test_tiny_name_budget_uses_bounded_hashed_reservation(tmp_path):
    """When even the hashed suffix cannot fit, return a stable full-digest sentinel."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = str(tmp_path / "x.json")

    with mock.patch.object(oi, "_conversation_filename_byte_budget", return_value=10):
        reservation = oi._conversation_reservation_path(path)

    expected = tmp_path / (
        ".oi-reserve-" + hashlib.sha256(b"x.json").hexdigest() + ".reserve"
    )
    assert reservation == str(expected)


def test_reservation_close_failure_cleans_up_sentinel(tmp_path):
    """A close failure after creating the sentinel removes it before re-raising."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = str(tmp_path / "x.json")
    real_close = os.close

    def close_then_fail(fd):
        real_close(fd)
        raise OSError("close failed")

    with mock.patch(
        "interpreter.core.core.os.close", side_effect=close_then_fail
    ):
        with pytest.raises(OSError, match="close failed"):
            oi._reserve_conversation_path(path)

    assert not (tmp_path / "x.json.reserve").exists()


def test_reservation_close_and_unlink_failures_still_raise_close_error(tmp_path):
    """A failed sentinel cleanup must not hide why the reservation failed."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = str(tmp_path / "x.json")
    real_close = os.close

    def close_then_fail(fd):
        real_close(fd)
        raise OSError("close failed")

    with mock.patch(
        "interpreter.core.core.os.close", side_effect=close_then_fail
    ), mock.patch(
        "interpreter.core.core.os.unlink", side_effect=OSError("unlink failed")
    ):
        with pytest.raises(OSError, match="close failed"):
            oi._reserve_conversation_path(path)

    sentinel = tmp_path / "x.json.reserve"
    assert sentinel.exists()
    sentinel.unlink()


def test_manual_rename_reports_source_reservation_error(
    interpreter_with_conversation_file,
):
    """A source sentinel that cannot be created aborts the rename safely."""
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)
    real_reserve = oi._reserve_conversation_path

    def reserve(path):
        if path == old_path:
            raise OSError(errno.EROFS, "read-only directory")
        return real_reserve(path)

    with mock.patch.object(oi, "_reserve_conversation_path", side_effect=reserve):
        assert not oi.rename_conversation_file_from_llm_title(manual_title="New title")

    assert os.path.isfile(old_path)
    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00.json"
    assert [
        path
        for path in Path(oi.conversation_history_path).iterdir()
        if path.name.endswith(".reserve")
    ] == []


def test_manual_rename_rechecks_destination_after_source_reservation(
    interpreter_with_conversation_file,
):
    """A destination appearing after the source reservation is still rejected."""
    oi = interpreter_with_conversation_file
    old_path = os.path.join(oi.conversation_history_path, oi.conversation_filename)
    raced_path = os.path.join(
        oi.conversation_history_path,
        "New_title__January_01_2025_12-00-00.json",
    )
    real_reserve = oi._reserve_conversation_path

    def reserve(path):
        reserved = real_reserve(path)
        if path == old_path:
            Path(raced_path).write_text("raced", encoding="utf-8")
        return reserved

    with mock.patch.object(oi, "_reserve_conversation_path", side_effect=reserve):
        assert not oi.rename_conversation_file_from_llm_title(manual_title="New title")

    assert Path(raced_path).read_text(encoding="utf-8") == "raced"
    assert os.path.isfile(old_path)
    assert [
        path
        for path in Path(oi.conversation_history_path).iterdir()
        if path.name.endswith(".reserve")
    ] == []


def test_failed_dict_turn_without_role_restores_role_and_skips_save(tmp_path):
    """A failed dict turn restores the caller's dict and saves nothing."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    message = {"type": "message", "content": "hello"}

    def fail():
        raise RuntimeError("provider unavailable")
        yield

    oi._respond_and_store = fail
    with pytest.raises(RuntimeError, match="provider unavailable"):
        list(oi._streaming_chat(message=message, display=False))

    assert message == {"type": "message", "content": "hello"}
    assert oi.messages == []
    assert oi.conversation_filename is None
    assert oi._conversation_owner is None
    assert list(tmp_path.iterdir()) == []


def test_streaming_retarget_to_reserved_destination_uses_sibling(tmp_path):
    """Retargeting an active stream must not publish over a reserved destination.

    The initial reservation belongs to the old name. If a Python caller changes
    `conversation_filename` mid-stream to a path another writer has reserved,
    finalization must release the old sentinel and save under a fresh sibling
    instead of overwriting the reserved path.
    """
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "initial__January_01_2025_12-00-00.json"
    oi.display_message = lambda _message: None
    initial_path = tmp_path / oi.conversation_filename
    target_name = "target__January_01_2025_12-00-00.json"
    target_path = tmp_path / target_name
    target_sentinel = tmp_path / (target_name + ".reserve")
    target_sentinel.write_text("", encoding="utf-8")

    def reply():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = reply
    stream = oi._streaming_chat(message="hello", display=False)
    next(stream)
    oi.conversation_filename = target_name
    list(stream)

    assert not target_path.exists()
    assert target_sentinel.is_file()
    assert oi.conversation_filename == "target__January_01_2025_12-00-00_2.json"
    assert (tmp_path / oi.conversation_filename).is_file()
    assert not initial_path.exists()
    assert list(tmp_path.glob("*.reserve")) == [target_sentinel]


def test_streaming_retarget_to_free_destination_reserves_new_path(tmp_path):
    """Retargeting to a free destination reserves that path and cleans both sentinels."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "initial__January_01_2025_12-00-00.json"
    oi.display_message = lambda _message: None
    first_name = oi.conversation_filename
    target_name = "target__January_01_2025_12-00-00.json"

    def reply():
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = reply
    stream = oi._streaming_chat(message="hello", display=False)
    next(stream)
    oi.conversation_filename = target_name
    list(stream)

    assert (tmp_path / target_name).is_file()
    assert not (tmp_path / first_name).exists()
    assert oi.conversation_filename == target_name
    assert list(tmp_path.glob("*.reserve")) == []


def test_stale_stream_cannot_append_to_replacement_conversation(tmp_path):
    """A stream resumed after reset must not write its pending chunk into the successor."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter):
        yield {"role": "assistant", "type": "message", "content": "from A"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        stream_a = oi._streaming_chat(message="first", display=False)
        first_a = next(stream_a)
        assert first_a["role"] == "assistant" and first_a.get("start") is True

        oi.reset()
        stream_b = oi._streaming_chat(message="second", display=False)
        next(stream_b)
        assert oi.messages == [
            {"role": "user", "type": "message", "content": "second"}
        ]

        with pytest.raises(StopIteration):
            next(stream_a)
        assert oi.messages == [
            {"role": "user", "type": "message", "content": "second"}
        ]
        stream_b.close()

    assert oi.conversation_filename is not None
    saved = json.loads(
        (tmp_path / oi.conversation_filename).read_text(encoding="utf-8")
    )
    assert all("from A" not in m.get("content", "") for m in saved)


def test_streaming_chat_responding_tracks_claimed_stream_lifecycle():
    """responding turns on only when a stream claims ownership and clears on close."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.display_message = lambda _message: None
    seen = []

    def respond():
        seen.append(oi.responding)
        yield {"type": "message", "content": "reply"}

    oi._respond_and_store = respond
    stream = oi.chat(stream=True, message="hi", display=False)
    assert oi.responding is False
    next(stream)
    assert seen == [True]
    assert oi.responding is True
    stream.close()
    assert oi.responding is False

    other = oi.chat(stream=True, message="bye", display=False)
    other.close()
    assert oi.responding is False


def test_streaming_budget_failure_then_next_turn_saves(tmp_path):
    """A budget-failed turn saves nothing; a later successful turn saves normally."""
    import litellm

    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi.llm.max_budget = 5
    first_turn = [
        {"role": "user", "type": "message", "content": "First"},
        {"role": "user", "type": "message", "content": "Second"},
    ]
    oi.llm.run = mock.Mock(
        side_effect=litellm.exceptions.BudgetExceededError(
            current_cost=0, max_budget=5
        )
    )
    list(oi._streaming_chat(message=first_turn, display=False))
    assert oi.conversation_filename is None
    assert list(tmp_path.glob("*.json")) == []

    oi.llm.run = lambda messages: iter(
        [{"type": "message", "content": "finished"}]
    )
    list(oi._streaming_chat(message="Third", display=False))
    assert oi.conversation_filename is not None
    assert (tmp_path / oi.conversation_filename).is_file()


def test_reservation_replaces_a_dead_process_sentinel(tmp_path):
    """A sentinel left by a dead local process is cleared and reacquired safely."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat.json"
    sentinel = Path(oi._conversation_reservation_path(str(path)))
    sentinel.write_text(
        json.dumps(
            {
                "pid": 999_999_999,
                "host": socket.gethostname(),
                "created": 0,
            }
        ),
        encoding="utf-8",
    )

    reserved = oi._reserve_conversation_path(str(path))
    try:
        assert reserved == str(sentinel)
        metadata = json.loads(sentinel.read_text(encoding="utf-8"))
        assert metadata["pid"] == os.getpid()
    finally:
        oi._release_conversation_reservation(reserved)
    assert not sentinel.exists()


def test_stale_reservation_reaper_defers_to_an_existing_takeover_lock(tmp_path):
    """A held process-lifetime reaper lock keeps a second reaper from unlinking."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    path = tmp_path / "chat.json"
    sentinel = Path(oi._conversation_reservation_path(str(path)))
    sentinel.write_text(
        json.dumps(
            {
                "pid": 999_999_999,
                "host": socket.gethostname(),
                "created": 0,
            }
        ),
        encoding="utf-8",
    )
    reap_path = Path(oi._stale_reservation_reap_path(str(sentinel)))

    with mock.patch.object(
        oi,
        "_acquire_stale_reservation_lock",
        side_effect=PermissionError(errno.EACCES, "lock held"),
    ):
        assert oi._reserve_conversation_path(str(path)) is None
    assert sentinel.is_file()
    assert not reap_path.exists()


def test_reservation_owner_metadata_handles_missing_unreadable_and_invalid(tmp_path):
    """Sentinel ownership checks fail safe for missing, unreadable, and malformed data."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    assert oi._reservation_owner_is_dead(str(tmp_path / "missing.reserve")) is False
    directory = tmp_path / "dir.reserve"
    directory.mkdir()
    assert oi._reservation_owner_is_dead(str(directory)) is False
    invalid = tmp_path / "invalid.reserve"
    invalid.write_text("not json", encoding="utf-8")
    assert oi._reservation_owner_is_dead(str(invalid)) is False
    non_object = tmp_path / "non-object.reserve"
    for content in ("[]", "null"):
        non_object.write_text(content, encoding="utf-8")
        assert oi._reservation_owner_is_dead(str(non_object)) is False
    foreign = tmp_path / "foreign.reserve"
    foreign.write_text(
        json.dumps(
            {
                "pid": 123,
                "host": socket.gethostname() + "-foreign",
                "created": 0,
            }
        ),
        encoding="utf-8",
    )
    assert oi._reservation_owner_is_dead(str(foreign)) is False


def test_reservation_owner_metadata_checks_process_identity(tmp_path):
    """Reused PIDs, zombies, and permission errors are classified safely."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    sentinel = tmp_path / "owner.reserve"
    sentinel.write_text(
        json.dumps(
            {
                "pid": 123,
                "host": socket.gethostname(),
                "created": 100.0,
            }
        ),
        encoding="utf-8",
    )
    with mock.patch("interpreter.core.core.psutil.Process") as process_cls:
        process = process_cls.return_value
        process.create_time.return_value = 200.0
        assert oi._reservation_owner_is_dead(str(sentinel)) is True
        process.create_time.return_value = 100.0
        process.status.return_value = psutil.STATUS_ZOMBIE
        assert oi._reservation_owner_is_dead(str(sentinel)) is True
        process.status.return_value = psutil.STATUS_RUNNING
        assert oi._reservation_owner_is_dead(str(sentinel)) is False
        process_cls.side_effect = psutil.AccessDenied(123)
        assert oi._reservation_owner_is_dead(str(sentinel)) is False
        process_cls.side_effect = RuntimeError("unexpected")
        assert oi._reservation_owner_is_dead(str(sentinel)) is False


def test_stale_reservation_reaper_handles_recheck_and_unlink_errors(tmp_path):
    """Reaper rechecks ownership and tolerates unlink races or cleanup errors."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    sentinel = tmp_path / "chat.reserve"
    sentinel.write_text("{}", encoding="utf-8")

    with mock.patch.object(
        oi, "_reservation_owner_is_dead", side_effect=[True, False]
    ):
        assert oi._clear_stale_reservation(str(sentinel)) is False
    assert sentinel.is_file()
    assert Path(oi._stale_reservation_reap_path(str(sentinel))).is_file()

    real_unlink = os.unlink

    def missing_on_target(path):
        if path == str(sentinel):
            raise FileNotFoundError(path)
        return real_unlink(path)

    with mock.patch.object(
        oi, "_reservation_owner_is_dead", return_value=True
    ), mock.patch(
        "interpreter.core.core.os.unlink", side_effect=missing_on_target
    ):
        assert oi._clear_stale_reservation(str(sentinel)) is True
    assert sentinel.is_file()

    with mock.patch.object(
        oi, "_reservation_owner_is_dead", return_value=True
    ), mock.patch(
        "interpreter.core.core.os.unlink",
        side_effect=PermissionError(errno.EACCES, "denied"),
    ):
        assert oi._clear_stale_reservation(str(sentinel)) is False
    assert sentinel.is_file()


def test_chat_swallows_generator_exit():
    """Non-streaming chat treats an early GeneratorExit as a clean stop."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.messages = []
    with mock.patch.object(oi, "_streaming_chat", side_effect=GeneratorExit):
        assert oi.chat(message="hi", display=False) is None


def test_respond_and_store_discards_chunk_after_ownership_loss():
    """A chunk yielded after the owner changed is not appended to messages."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    original = [{"role": "user", "type": "message", "content": "hi"}]
    oi.messages = original
    owner_a = object()
    owner_b = object()
    oi._conversation_owner = owner_a

    def fake_respond(_interpreter):
        oi._conversation_owner = owner_b
        yield {"role": "assistant", "type": "message", "content": "late"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        assert list(oi._respond_and_store()) == []
    assert oi.messages == original


def test_reservation_metadata_completes_short_writes(tmp_path):
    """Reservation metadata is written in full across short os.write returns."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat.json"
    real_write = os.write

    def short_write(fd, data):
        return real_write(fd, data[:4])

    with mock.patch("interpreter.core.core.os.write", side_effect=short_write):
        reserved = oi._reserve_conversation_path(str(path))
    try:
        metadata = json.loads(Path(reserved).read_text(encoding="utf-8"))
        assert metadata["pid"] == os.getpid()
    finally:
        oi._release_conversation_reservation(reserved)


def test_reservation_metadata_zero_write_removes_sentinel(tmp_path):
    """An incomplete metadata write raises and cleans up the sentinel."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat.json"
    sentinel = Path(oi._conversation_reservation_path(str(path)))
    with mock.patch("interpreter.core.core.os.write", return_value=0):
        with pytest.raises(OSError, match="Incomplete reservation metadata"):
            oi._reserve_conversation_path(str(path))
    assert not sentinel.exists()


def test_mkstemp_fallback_reservations_record_owner_metadata(tmp_path):
    """Both pathological mkstemp reservation fallbacks write reclaimable metadata."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    final_path = tmp_path / "conversation__January_01_2025_12-00-00.json"

    with mock.patch.object(oi, "_conversation_filename_byte_budget", return_value=10):
        _name, reserved = oi._reserve_replacement_conversation(str(final_path))
    try:
        metadata = json.loads(Path(reserved).read_text(encoding="utf-8"))
        assert metadata["pid"] == os.getpid()
    finally:
        oi._release_conversation_reservation(reserved)

    with mock.patch.object(oi, "_reserve_conversation_path", return_value=None):
        (
            reserved,
            _reservation_content,
            reserved_path,
            allocated,
            candidate,
        ) = oi._allocate_conversation_filename()
    try:
        assert allocated is True and candidate.endswith(".json")
        assert reserved_path == str(tmp_path / candidate)
        metadata = json.loads(Path(reserved).read_text(encoding="utf-8"))
        assert metadata["pid"] == os.getpid()
    finally:
        oi._release_conversation_reservation(reserved)


def test_stale_reservation_reaper_recovers_abandoned_takeover_lock(tmp_path):
    """An abandoned lock file does not block reaping because no process holds it."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat.json"
    sentinel = Path(oi._conversation_reservation_path(str(path)))
    dead_metadata = json.dumps(
        {"pid": 999_999_999, "host": socket.gethostname(), "created": 0}
    )
    sentinel.write_text(dead_metadata, encoding="utf-8")
    reap_path = Path(oi._stale_reservation_reap_path(str(sentinel)))
    reap_path.write_text(dead_metadata, encoding="utf-8")

    assert oi._clear_stale_reservation(str(sentinel)) is True
    assert not sentinel.exists()
    assert reap_path.is_file()


def test_rename_generated_title_rejects_unknown_file_identity(
    interpreter_with_conversation_file,
):
    """A generated rename does not query the model when the file identity is unknown."""
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [
        {"role": "user", "type": "message", "content": "Make a title for this"}
    ]
    name = "missing__January_01_2025_12-00-00.json"
    oi.conversation_filename = name
    assert oi._conversation_file_identity is None
    path = Path(oi.conversation_history_path) / name
    original = [{"role": "user", "type": "message", "content": "saved"}]
    path.write_text(json.dumps(original), encoding="utf-8")

    with mock.patch.object(oi, "_run_llm_for_conversation_title_slug") as generate:
        assert not oi.rename_conversation_file_from_llm_title()

    generate.assert_not_called()
    assert json.loads(path.read_text(encoding="utf-8")) == original


def test_rename_rejects_directory_change_while_generating_title(
    interpreter_with_conversation_file, tmp_path
):
    """A pending rename must not move a transcript into a newly selected directory."""
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [
        {"role": "user", "type": "message", "content": "Give this chat a title"}
    ]
    old_path = Path(oi.conversation_history_path) / oi.conversation_filename
    other_directory = tmp_path / "other"
    other_directory.mkdir()

    def switch_directory(_transcript, **_kwargs):
        oi.conversation_history_path = str(other_directory)
        return "New_title"

    with mock.patch.object(
        oi, "_run_llm_for_conversation_title_slug", side_effect=switch_directory
    ):
        assert not oi.rename_conversation_file_from_llm_title()

    assert old_path.is_file()
    assert oi.conversation_filename == old_path.name
    assert list(other_directory.iterdir()) == []
    assert list(old_path.parent.glob("*.reserve")) == []


def test_rename_reconciles_interrupt_after_file_move(
    interpreter_with_conversation_file,
):
    """A KeyboardInterrupt after os.replace still updates the in-memory filename."""
    oi = interpreter_with_conversation_file
    old_path = Path(oi.conversation_history_path) / oi.conversation_filename
    real_replace = os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    from interpreter.terminal_interface import magic_commands

    state = {"committed": False}
    token = magic_commands._conversation_rename_state.set(state)
    try:
        with mock.patch(
            "interpreter.core.core.os.replace", side_effect=replace_then_interrupt
        ):
            with pytest.raises(KeyboardInterrupt):
                oi.rename_conversation_file_from_llm_title(manual_title="New title")
    finally:
        magic_commands._conversation_rename_state.reset(token)

    assert state["committed"] is True
    assert oi.conversation_filename.startswith("New_title__")
    assert not old_path.exists()
    assert (Path(oi.conversation_history_path) / oi.conversation_filename).is_file()
    assert list(Path(oi.conversation_history_path).glob("*.reserve")) == []


def test_respond_and_store_checks_accepted_token_before_starting(tmp_path):
    """An explicit stale stream token must not adopt the live owner before respond()."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    owner_a = object()
    owner_b = object()
    oi._conversation_owner = owner_b
    oi.messages = [{"role": "user", "type": "message", "content": "live"}]

    with mock.patch("interpreter.core.core.respond", return_value=iter([])) as respond:
        assert list(oi._respond_and_store(stream_owner=owner_a)) == []

    respond.assert_not_called()
    assert oi.messages == [{"role": "user", "type": "message", "content": "live"}]


def test_established_save_failure_leaves_previous_snapshot_intact(tmp_path):
    """A refused reservation fails the save without truncating the existing snapshot."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    original = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(original), encoding="utf-8")
    oi.conversation_filename = name
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch(
        "interpreter.core.core.respond", fake_respond
    ), mock.patch.object(
        oi,
        "_reserve_conversation_path",
        side_effect=PermissionError(errno.EACCES, "no directory writes"),
    ):
        with pytest.raises(PermissionError):
            list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == original
    assert oi.conversation_filename == name


def test_established_save_requires_write_access_to_existing_file(tmp_path):
    """Replacing an existing file must not bypass the file's own write permission."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    original = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(original), encoding="utf-8")
    oi.conversation_filename = name
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    real_open = os.open

    def deny_file_write(target, flags, *args, **kwargs):
        if target == str(path) and flags == os.O_WRONLY:
            raise PermissionError(errno.EACCES, "read-only conversation file")
        return real_open(target, flags, *args, **kwargs)

    with mock.patch(
        "interpreter.core.core.respond", fake_respond
    ), mock.patch(
        "interpreter.core.core.os.open", side_effect=deny_file_write
    ):
        with pytest.raises(PermissionError):
            list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == original
    assert list(tmp_path.glob("*.reserve")) == []


def test_respond_and_store_serializes_ownership_check_with_reset():
    """A reset waits for a suspended store check so old output cannot enter successor."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi._conversation_lock = ObservingRLock()
    owner_a = object()
    oi._conversation_owner = owner_a
    oi.messages = [{"role": "user", "type": "message", "content": "A"}]

    entered = threading.Event()

    def fake_respond(_interpreter, stream_owner=None):
        entered.set()
        return iter(
            [{"role": "assistant", "type": "message", "content": "late"}]
        )

    finished = threading.Event()
    result = []
    future = Future()

    def consume():
        try:
            result.extend(oi._respond_and_store(stream_owner=owner_a))
            future.set_result(None)
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            finished.set()

    with mock.patch("interpreter.core.core.respond", fake_respond):
        with oi._conversation_lock:
            worker = threading.Thread(target=consume)
            worker.start()
            assert oi._conversation_lock.attempted.wait(1)
            assert not finished.wait(0.1)
            oi.messages = [{"role": "user", "type": "message", "content": "B"}]
            oi._conversation_owner = None
        worker.join(1)
        future.result(timeout=1)

    assert not worker.is_alive()
    assert result == []
    assert not entered.is_set()
    assert oi.messages == [{"role": "user", "type": "message", "content": "B"}]


def test_stale_respond_and_store_close_does_not_stop_current_terminal_run():
    """Closing a stale response must only clean up its own terminal iterator."""
    oi = OpenInterpreter(conversation_history=False, offline=True)

    def hanging_run(code):
        yield {"type": "console", "format": "output", "content": "x"}
        yield {"type": "console", "format": "output", "content": "y"}

    language = SimpleNamespace(run=hanging_run, stop=mock.Mock())
    oi.computer.terminal._active_languages["fake"] = language
    owner_a = object()
    oi._conversation_owner = owner_a
    oi.messages = [{"role": "user", "type": "message", "content": "A"}]

    def fake_respond(interpreter, stream_owner=None):
        for line in interpreter.computer.terminal._streaming_run(
            "fake", "a", display=False
        ):
            yield {"role": "computer", **line}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        stream_a = oi._respond_and_store(stream_owner=owner_a)
        next(stream_a)
        stream_b = oi.computer.terminal._streaming_run("fake", "b", display=False)
        assert next(stream_b)["content"] == "x"
        stream_a.close()
        language.stop.assert_not_called()
        stream_b.close()
        language.stop.assert_called_once_with()


def test_streaming_chat_preserves_existing_file_mode(tmp_path):
    """Atomic replacement carries the established conversation file's mode to the new inode."""
    if os.name == "nt":
        pytest.skip("POSIX mode bits are not meaningful on Windows")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}]),
        encoding="utf-8",
    )
    os.chmod(path, 0o660)
    oi.conversation_filename = name
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    assert (path.stat().st_mode & 0o7777) == 0o660


def test_streaming_chat_rereads_destination_identity_under_reservation(tmp_path):
    """A destination replaced before reservation is detected and saved to a sibling."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}]),
        encoding="utf-8",
    )
    oi.conversation_filename = name
    oi.display_message = lambda _message: None
    real_reserve = oi._reserve_conversation_path
    raced = {"done": False}
    occupant = [{"role": "user", "type": "message", "content": "other"}]

    def race_before_reservation(target):
        if not raced["done"] and os.path.abspath(target) == os.path.abspath(
            str(path)
        ):
            raced["done"] = True
            replacement = tmp_path / "other.json"
            replacement.write_text(json.dumps(occupant), encoding="utf-8")
            os.replace(replacement, path)
        return real_reserve(target)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond), mock.patch.object(
        oi, "_reserve_conversation_path", side_effect=race_before_reservation
    ):
        list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == occupant
    assert oi.conversation_filename != name
    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    saved = json.loads(sibling.read_text(encoding="utf-8"))
    assert any(m.get("content") == "new" for m in saved)


def test_sibling_recovery_does_not_inherit_replacement_permissions(tmp_path):
    """A foreign replacement's permissions are not copied onto our sibling save."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "private__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(json.dumps([]), encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o600)
    oi.conversation_filename = name
    oi.display_message = lambda _message: None
    real_reserve = oi._reserve_conversation_path
    raced = {"done": False}
    occupant = [{"role": "user", "type": "message", "content": "foreign"}]

    def race_before_reservation(target):
        if not raced["done"] and os.path.abspath(target) == os.path.abspath(
            str(path)
        ):
            raced["done"] = True
            replacement = tmp_path / "replacement.json"
            replacement.write_text(json.dumps(occupant), encoding="utf-8")
            if os.name != "nt":
                os.chmod(replacement, 0o644)
            os.replace(replacement, path)
        return real_reserve(target)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "private reply"}

    dacl_sources = []
    with mock.patch(
        "interpreter.core.core._copy_windows_export_dacl",
        side_effect=lambda source, _temp: dacl_sources.append(source),
    ), mock.patch("interpreter.core.core.respond", fake_respond), mock.patch.object(
        oi, "_reserve_conversation_path", side_effect=race_before_reservation
    ):
        list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == occupant
    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    assert "private reply" in sibling.read_text(encoding="utf-8")
    assert dacl_sources == []
    if os.name != "nt":
        assert stat.S_IMODE(sibling.stat().st_mode) == 0o600


def test_streaming_chat_reconciles_interrupt_after_atomic_replace(tmp_path):
    """Ctrl-C after os.replace records the committed file identity before propagating."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}]),
        encoding="utf-8",
    )
    oi.conversation_filename = name
    oi.display_message = lambda _message: None
    real_replace = os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond), mock.patch(
        "interpreter.core.core.os.replace", side_effect=replace_then_interrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            list(oi._streaming_chat(message="hi", display=False))

    assert oi.conversation_filename == name
    assert oi._conversation_file_identity == (path.stat().st_dev, path.stat().st_ino)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert any(m.get("content") == "new" for m in saved)
    assert not list(tmp_path.glob("*.tmp"))


def test_streaming_chat_recovers_after_failed_restore_retry(tmp_path):
    """A recovered restore failure lets streaming chat finish without raising."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}]),
        encoding="utf-8",
    )
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.display_message = lambda _message: None
    restored = []

    def restore(target, protected, baseline=None, handle=None):
        restored.append((target, protected, baseline))
        if len(restored) == 1:
            raise OSError("restore failed")

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond), mock.patch(
        "interpreter.core.core._restore_windows_export_dacl_inheritance",
        side_effect=restore,
    ):
        responses = list(oi._streaming_chat(message="hi", display=False))

    assert any(item.get("content") == "new" for item in responses)
    assert len(restored) == 2
    assert restored[0] == restored[1]
    assert restored[0][0] == str(path)
    assert oi._conversation_file_identity == (
        path.stat().st_dev,
        path.stat().st_ino,
    )
    assert any(
        message.get("content") == "new"
        for message in json.loads(path.read_text(encoding="utf-8"))
    )


def test_deferred_replay_reapplies_dacl_after_failed_restore(tmp_path):
    """Deferred-save reconciliation retries a failed Windows DACL restore."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}]),
        encoding="utf-8",
    )
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = [{"role": "user", "type": "message", "content": "queued"}]
    key = _queue_deferred_save(oi, path, completed=True)
    restored = []

    def restore(target, protected, baseline=None, handle=None):
        restored.append((target, protected, baseline))
        if len(restored) == 1:
            raise OSError("restore failed")

    with mock.patch(
        "interpreter.core.core._restore_windows_export_dacl_inheritance",
        side_effect=restore,
    ):
        oi._flush_deferred_conversation_save(key)

    assert len(restored) == 2
    assert restored[0] == restored[1]
    assert restored[0][0] == str(path)
    assert oi.conversation_filename == name
    assert oi._conversation_file_identity == (
        path.stat().st_dev,
        path.stat().st_ino,
    )
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages


def test_deferred_replay_preserves_restore_error_and_reports_retry_failure(tmp_path):
    """A failed retry keeps the original restore error and reports the second failure."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    notices = []
    oi.display_message = notices.append
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}]),
        encoding="utf-8",
    )
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = [{"role": "user", "type": "message", "content": "queued"}]
    key = _queue_deferred_save(oi, path, completed=True)
    restored = []

    def restore(target, protected, baseline=None, handle=None):
        restored.append((target, protected, baseline))
        raise OSError(f"restore failed {len(restored)}")

    with mock.patch(
        "interpreter.core.core._restore_windows_export_dacl_inheritance",
        side_effect=restore,
    ):
        oi._flush_deferred_conversation_save(key)

    assert len(restored) == 2
    assert any("restore failed 1" in notice for notice in notices)
    assert any("restore failed 2" in notice for notice in notices)
    assert oi.conversation_filename == name
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages


def test_deferred_replay_uses_and_closes_windows_dacl_retainer(tmp_path, monkeypatch):
    """Deferred saves pass the retained WRITE_DAC handle and close it after publish."""
    from interpreter.core import core as core_module

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}]),
        encoding="utf-8",
    )
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = [{"role": "user", "type": "message", "content": "queued"}]
    key = _queue_deferred_save(oi, path, completed=True)
    real_os = core_module.os

    class FakeOS:
        name = "nt"

        def __getattr__(self, name):
            return getattr(real_os, name)

    opened = []
    closed = []
    restored = []

    def open_retainer(target):
        opened.append(target)
        return 777

    def close_retainer(handle):
        closed.append(handle)

    def restore(target, protected, baseline=None, handle=None):
        restored.append((target, protected, baseline, handle))

    monkeypatch.setattr(
        core_module,
        "_windows_dacl_from_security_snapshot",
        lambda _snapshot: "baseline",
    )
    monkeypatch.setattr(core_module, "os", FakeOS())
    monkeypatch.setattr(
        core_module, "_open_windows_export_dacl_retainer", open_retainer
    )
    monkeypatch.setattr(
        core_module, "_close_windows_export_dacl_retainer", close_retainer
    )
    monkeypatch.setattr(
        core_module, "_restore_windows_export_dacl_inheritance", restore
    )

    oi._flush_deferred_conversation_save(key)

    assert len(opened) == 1
    assert closed == [777]
    assert len(restored) == 1
    target, _protected, baseline, handle = restored[0]
    assert target == str(path)
    assert baseline == "baseline"
    assert handle == 777
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages


def test_stale_reservation_reaper_lock_serializes_concurrent_reapers(tmp_path):
    """A live process-lifetime lock makes a second reaper wait, even after a dead owner."""
    if os.name == "nt":
        pytest.skip("POSIX flock serialization test")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat.json"
    sentinel = Path(oi._conversation_reservation_path(str(path)))
    sentinel.write_text(
        json.dumps(
            {"pid": 999_999_999, "host": socket.gethostname(), "created": 0}
        ),
        encoding="utf-8",
    )
    lock_path = oi._stale_reservation_reap_path(str(sentinel))
    holder_fd = oi._acquire_stale_reservation_lock(lock_path)
    finished = threading.Event()
    outcome = []

    def reap():
        outcome.append(oi._clear_stale_reservation(str(sentinel)))
        finished.set()

    worker = threading.Thread(target=reap)
    worker.start()
    try:
        assert not finished.wait(0.2)
        assert sentinel.is_file()
    finally:
        oi._release_stale_reservation_lock(holder_fd)
    worker.join(2)
    assert finished.is_set()
    assert outcome == [True]
    assert not sentinel.exists()


def test_streaming_chat_separates_opening_words_from_title_date(tmp_path):
    """Repeated underscores in opening words never create a second title separator."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda *args, **kwargs: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )

    list(oi._streaming_chat(message="alpha__beta", display=False))

    assert oi.conversation_filename.startswith("alpha_beta__")
    assert oi.conversation_filename.count("__") == 1
    assert (tmp_path / oi.conversation_filename).is_file()


def test_manual_rename_preserves_legacy_date_suffix(tmp_path):
    """A legacy filename with a doubled separator keeps its actual trailing date."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    old_name = "alpha__beta__January_01_2025_12-00-00.json"
    (tmp_path / old_name).write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = old_name
    oi.display_message = lambda _message: None

    assert oi.rename_conversation_file_from_llm_title(manual_title="New title")

    assert oi.conversation_filename == "New_title__January_01_2025_12-00-00.json"
    assert (tmp_path / oi.conversation_filename).is_file()
    assert not (tmp_path / old_name).exists()


def test_retarget_between_begin_and_save_releases_original_reservation(tmp_path):
    """The reservation recorded by setup is the actual path it reserved, not a live selector."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    initial_name = "initial__January_01_2025_12-00-00.json"
    target_name = "target__January_01_2025_12-00-00.json"
    oi.conversation_filename = initial_name
    real_begin = oi._begin_conversation_stream

    def raced_begin(message, stream_owner):
        result = real_begin(message, stream_owner)
        oi.conversation_filename = target_name
        return result

    with mock.patch.object(
        oi, "_begin_conversation_stream", side_effect=raced_begin
    ), mock.patch(
        "interpreter.core.core.respond",
        lambda *args, **kwargs: iter(
            [{"role": "assistant", "type": "message", "content": "reply"}]
        ),
    ):
        list(oi._streaming_chat(message="hello", display=False))

    assert not (tmp_path / initial_name).exists()
    assert (tmp_path / target_name).is_file()
    assert not list(tmp_path.glob("*.reserve"))


def test_retarget_during_allocation_respects_other_writers_reservation(tmp_path):
    """A selector change during allocation does not make another writer's path look reserved."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    target_name = "target__January_01_2025_12-00-00.json"
    target_path = tmp_path / target_name
    old_snapshot = [{"role": "user", "type": "message", "content": "old"}]
    target_path.write_text(json.dumps({"messages": old_snapshot}), encoding="utf-8")
    other_reservation = oi._reserve_conversation_path(str(target_path))
    assert other_reservation is not None
    real_allocate = oi._allocate_conversation_filename

    def raced_allocate():
        result = real_allocate()
        oi.conversation_filename = target_name
        return result

    try:
        with mock.patch.object(
            oi, "_allocate_conversation_filename", side_effect=raced_allocate
        ), mock.patch(
            "interpreter.core.core.respond",
            lambda *args, **kwargs: iter(
                [{"role": "assistant", "type": "message", "content": "new"}]
            ),
        ):
            list(oi._streaming_chat(message="hello", display=False))

        assert json.loads(target_path.read_text(encoding="utf-8")) == {
            "messages": old_snapshot
        }
        saved = sorted(tmp_path.glob("*.json"))
        assert saved == sorted([target_path, tmp_path / oi.conversation_filename])
        assert oi.conversation_filename.endswith("_2.json")
        replacement = json.loads(
            (tmp_path / oi.conversation_filename).read_text(encoding="utf-8")
        )
        assert replacement[-1]["content"] == "new"
        assert Path(other_reservation).exists()
    finally:
        oi._release_conversation_reservation(other_reservation)


def test_streaming_chat_refuses_to_replace_symlinked_history(tmp_path):
    """Saving through a symlink to another file is rejected without touching the target."""
    target = tmp_path / "target.json"
    old_snapshot = [{"role": "user", "type": "message", "content": "old"}]
    target.write_text(json.dumps({"messages": old_snapshot}), encoding="utf-8")
    link = tmp_path / "linked__January_01_2025_12-00-00.json"
    try:
        os.symlink(target.name, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = link.name
    oi.display_message = lambda _message: None

    with mock.patch(
        "interpreter.core.core.respond",
        lambda *args, **kwargs: iter(
            [{"role": "assistant", "type": "message", "content": "new"}]
        ),
    ):
        with pytest.raises(OSError, match="symlink"):
            list(oi._streaming_chat(message="hello", display=False))

    assert link.is_symlink()
    assert json.loads(target.read_text(encoding="utf-8")) == {"messages": old_snapshot}
    assert not list(tmp_path.glob("*.reserve"))
    assert not list(tmp_path.glob("*.tmp"))
    assert oi.responding is False
    assert oi._conversation_owner is None


@pytest.mark.parametrize("failure", ["budget", "quota"])
def test_streaming_failed_reply_after_assistant_chunk_is_not_persisted(tmp_path, failure):
    """Budget or quota errors after streamed content leave the committed snapshot untouched."""
    import litellm

    name = "existing__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_snapshot = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps({"messages": old_snapshot}), encoding="utf-8")
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = name
    oi.messages = list(old_snapshot)
    oi.display_message = lambda _message: None

    def run(messages):
        yield {"type": "message", "content": "partial reply"}
        if failure == "budget":
            raise litellm.exceptions.BudgetExceededError(current_cost=0, max_budget=5)
        raise litellm.exceptions.RateLimitError(
            "You exceeded your current quota", "openai", "gpt-4o"
        )

    oi.llm.run = run
    with mock.patch("interpreter.core.respond.display_markdown_message"):
        chunks = list(oi._streaming_chat(message="second", display=False))

    assert any(chunk.get("content") == "partial reply" for chunk in chunks)
    assert json.loads(path.read_text(encoding="utf-8")) == {"messages": old_snapshot}
    assert oi.responding is False


def test_respond_and_store_checks_ownership_before_pending_confirmation():
    """Ownership lost while an end flag is suspended must suppress a pending confirmation."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.auto_run = False
    owner = object()
    oi._conversation_owner = owner

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "hi"}
        yield {"role": "computer", "type": "confirmation", "content": {}}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        stream = oi._respond_and_store(stream_owner=owner)
        seen = []
        for chunk in stream:
            seen.append(chunk)
            if chunk.get("end"):
                break
        oi._conversation_owner = None
        assert list(stream) == []

    assert any(chunk.get("end") for chunk in seen)
    assert not any(chunk.get("type") == "confirmation" for chunk in seen)


def test_respond_and_store_checks_ownership_before_next_start_event():
    """Ownership lost while an end flag is suspended must suppress the next start marker."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    owner = object()
    oi._conversation_owner = owner

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "hi"}
        yield {"role": "computer", "type": "console", "format": "output", "content": "out"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        stream = oi._respond_and_store(stream_owner=owner)
        seen = []
        for chunk in stream:
            seen.append(chunk)
            if chunk.get("end"):
                break
        oi._conversation_owner = None
        assert list(stream) == []

    assert any(chunk.get("end") for chunk in seen)
    assert not any(chunk.get("start") and chunk.get("role") == "computer" for chunk in seen)


def test_reset_clears_conversation_owner_before_terminating_computer():
    """reset() revokes conversation ownership before terminating language runtimes."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi._conversation_owner = object()
    oi.messages = [{"role": "user", "type": "message", "content": "A"}]
    seen = {}

    def terminate():
        seen["owner"] = oi._conversation_owner
        seen["messages"] = list(oi.messages)

    oi.computer.terminate = terminate
    oi.reset()

    assert seen == {"owner": None, "messages": []}


def test_manual_rename_rejects_symlink_source_before_model_call(
    interpreter_with_conversation_file, tmp_path
):
    """A symlinked conversation path is refused before generating a title."""
    oi = interpreter_with_conversation_file
    oi.offline = False
    oi.messages = [
        {"role": "user", "type": "message", "content": "Give this chat a title"}
    ]
    messages = []
    oi.display_message = messages.append
    path = Path(oi.conversation_history_path) / oi.conversation_filename
    target = tmp_path / "target.json"
    target.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    path.unlink()
    try:
        path.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")
    oi.llm.run = mock.Mock(side_effect=AssertionError("model must not be called"))

    assert oi.rename_conversation_file_from_llm_title() is False
    oi.llm.run.assert_not_called()
    assert any("symlink" in message.lower() for message in messages)
    assert path.is_symlink()
    assert json.loads(target.read_text(encoding="utf-8")) == {"messages": []}


def test_manual_rename_rejects_symlink_inserted_during_title(tmp_path):
    """A source replaced by a symlink to its old inode is not renamed."""
    name = "chat__January_01_2025_12-00-00.json"
    original = tmp_path / name
    target = tmp_path / "target.json"
    original.write_text(json.dumps({"messages": []}), encoding="utf-8")
    try:
        os.link(original, target)
    except OSError as error:
        if error.errno in {
            errno.EPERM,
            errno.EACCES,
            errno.ENOTSUP,
            errno.EOPNOTSUPP,
            errno.EXDEV,
        }:
            pytest.skip("hard links unavailable on this filesystem")
        raise
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = name
    oi.messages = [
        {"role": "user", "type": "message", "content": "Give this chat a title"}
    ]
    oi.display_message = lambda _message: None
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))

    def replace_with_symlink(_transcript, **_kwargs):
        original.unlink()
        try:
            original.symlink_to(target.name)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable on this platform")
        return "Fresh_title"

    with mock.patch.object(
        oi,
        "_run_llm_for_conversation_title_slug",
        side_effect=replace_with_symlink,
    ):
        assert oi.rename_conversation_file_from_llm_title() is False

    assert original.is_symlink()
    assert target.is_file()
    assert oi.conversation_filename == name
    assert not (tmp_path / "Fresh_title__January_01_2025_12-00-00.json").exists()
    assert list(tmp_path.glob("*.reserve")) == []


@pytest.mark.parametrize("failure", ["budget", "quota"])
def test_failed_reply_partial_is_discarded_before_next_save(
    tmp_path, failure
):
    """A budget/quota failure keeps the user turn but drops the partial model reply."""
    import litellm

    name = "existing__January_01_2025_12-00-00.json"
    path = tmp_path / name
    initial = [
        {"role": "user", "type": "message", "content": "seed"},
        {"role": "assistant", "type": "message", "content": "seed reply"},
    ]
    path.write_text(json.dumps({"messages": initial}), encoding="utf-8")
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = name
    oi.messages = list(initial)
    oi.display_message = lambda _message: None

    def failed_run(messages):
        yield {"type": "message", "content": "partial bad reply"}
        if failure == "budget":
            raise litellm.exceptions.BudgetExceededError(current_cost=0, max_budget=5)
        raise litellm.exceptions.RateLimitError(
            "You exceeded your current quota", "openai", "gpt-4o"
        )

    oi.llm.run = failed_run
    with mock.patch("interpreter.core.respond.display_markdown_message"):
        list(oi._streaming_chat(message="failed turn", display=False))

    assert all("partial bad reply" not in m.get("content", "") for m in oi.messages)
    assert any(m.get("content") == "failed turn" for m in oi.messages)
    assert json.loads(path.read_text(encoding="utf-8")) == {"messages": initial}

    oi.llm.run = lambda messages: iter(
        [{"type": "message", "content": "successful reply"}]
    )
    list(oi._streaming_chat(message="successful turn", display=False))

    saved = json.loads(
        (tmp_path / oi.conversation_filename).read_text(encoding="utf-8")
    )
    assert all("partial bad reply" not in m.get("content", "") for m in saved)
    assert any(m.get("content") == "successful reply" for m in saved)


def test_streaming_interrupted_turn_saves_partial_reply(tmp_path):
    """A user interrupt persists the partial turn."""
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "untitled__January_01_2025_12-00-00.json"
    oi.display_message = lambda _message: None

    def interrupted(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "partial"}
        if stream_owner is not None:
            stream_owner.response_cancelled = True

    with mock.patch("interpreter.core.core.respond", interrupted):
        list(oi._streaming_chat(message="user text", display=False))

    path = tmp_path / oi.conversation_filename
    assert path.is_file()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [m["content"] for m in saved] == ["user text", "partial"]


def test_early_close_save_excludes_other_response_provisional_output(tmp_path):
    """An early-close save keeps its own partial reply but not another response's."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "shared__January_01_2025_12-00-00.json"
    oi.display_message = lambda _message: None
    oi.messages = [{"role": "user", "type": "message", "content": "prior"}]

    def fake_respond(_interpreter, stream_owner=None, **_kwargs):
        if stream_owner is None:
            yield {"role": "assistant", "type": "message", "content": "async partial"}
        else:
            yield {"role": "assistant", "type": "message", "content": "chat partial"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        async_stream = oi._respond_and_store(stream_owner=None)
        assert next(
            chunk for chunk in async_stream if chunk.get("content")
        )["content"] == "async partial"
        assert any(m.get("content") == "async partial" for m in oi.messages)

        stream = oi._streaming_chat(message="chat user", display=False)
        assert next(
            chunk for chunk in stream if chunk.get("content")
        )["content"] == "chat partial"
        stream.close()

        assert any(m.get("content") == "async partial" for m in oi.messages)
        async_stream.close()

    path = tmp_path / oi.conversation_filename
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [m["content"] for m in saved] == [
        "prior",
        "chat user",
        "chat partial",
    ]


def test_early_close_closes_responder_before_saving(tmp_path):
    """Closing a stream early closes the responder iterator before the save finalizer."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "early__January_01_2025_12-00-00.json"
    oi.display_message = lambda _message: None
    closed = threading.Event()
    saved_after_close = []

    def reply():
        try:
            yield {"type": "message", "content": "one"}
            yield {"type": "message", "content": "two"}
        finally:
            closed.set()

    oi._respond_and_store = reply
    real_replace = os.replace

    def record_replace(source, destination):
        saved_after_close.append(closed.is_set())
        return real_replace(source, destination)

    with mock.patch("interpreter.core.core.os.replace", side_effect=record_replace):
        stream = oi._streaming_chat(message="hello", display=False)
        next(stream)
        stream.close()

    assert closed.is_set()
    assert saved_after_close and all(saved_after_close)
    assert (tmp_path / oi.conversation_filename).is_file()


def test_responder_cleanup_failure_still_saves_and_cleans_stream_state(tmp_path):
    """A responder close error must not skip saving or strand the reservation."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "cleanup__January_01_2025_12-00-00.json"
    oi.display_message = lambda _message: None

    def reply():
        try:
            yield {"type": "message", "content": "one"}
            yield {"type": "message", "content": "two"}
        finally:
            raise RuntimeError("responder cleanup failed")

    oi._respond_and_store = reply
    stream = oi._streaming_chat(message="hello", display=False)
    next(stream)
    with pytest.raises(RuntimeError, match="responder cleanup failed"):
        stream.close()

    assert (tmp_path / oi.conversation_filename).is_file()
    assert list(tmp_path.glob("*.reserve")) == []
    assert oi._conversation_owner is None
    assert oi.responding is False


def test_replacement_recovery_uses_captured_destination_after_retarget(tmp_path):
    """A sibling reserved in directory A is saved there even if the live path changes."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(dir_a)
    oi.display_message = lambda _message: None
    name = "taken__January_01_2025_12-00-00.json"
    old_path = dir_a / name
    old_path.write_text(json.dumps([{"role": "user", "content": "original"}]))
    oi.conversation_filename = name
    outside = [{"role": "user", "content": "another writer"}]
    replacement = tmp_path / "replacement.tmp"
    replacement.write_text(json.dumps(outside), encoding="utf-8")
    os.replace(replacement, old_path)

    original_reserve = oi._reserve_replacement_conversation

    def reserve_then_retarget(final_path):
        replacement = original_reserve(final_path)
        oi.conversation_history_path = str(dir_b)
        return replacement

    def reply(_interpreter, stream_owner=None):
        return iter(
            [{"role": "assistant", "type": "message", "content": "new reply"}]
        )

    with mock.patch(
        "interpreter.core.core.respond", reply
    ), mock.patch.object(
        oi, "_reserve_replacement_conversation", side_effect=reserve_then_retarget
    ):
        list(oi._streaming_chat(message="hello", display=False))

    sibling = dir_a / oi.conversation_filename
    assert sibling.is_file()
    assert oi.conversation_filename.endswith("_2.json")
    assert oi.conversation_history_path == str(dir_a)
    assert json.loads(sibling.read_text(encoding="utf-8")) == [
        {"role": "user", "type": "message", "content": "hello"},
        {"role": "assistant", "type": "message", "content": "new reply"},
    ]
    assert json.loads(old_path.read_text(encoding="utf-8")) == outside
    assert not (dir_b / oi.conversation_filename).exists()
    assert list(dir_a.glob("*.reserve")) == []

    assert oi.rename_conversation_file_from_llm_title(manual_title="Recovered title")
    renamed = dir_a / oi.conversation_filename
    assert renamed.name.startswith("Recovered_title__")
    assert renamed.is_file()
    assert not sibling.exists()
    assert json.loads(renamed.read_text(encoding="utf-8")) == [
        {"role": "user", "type": "message", "content": "hello"},
        {"role": "assistant", "type": "message", "content": "new reply"},
    ]


def test_allocation_fallback_keeps_reservation_beside_captured_sentinel(tmp_path):
    """Fallback allocation derives its candidate from the created sentinel, not a live retarget."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(dir_a)
    oi.display_message = lambda _message: None
    real_mkstemp = tempfile.mkstemp
    held = {}

    def retarget_after_sentinel(*args, **kwargs):
        fd, sentinel = real_mkstemp(*args, **kwargs)
        if (
            not held
            and str(sentinel).startswith(str(dir_a))
            and sentinel.endswith(".json.reserve")
        ):
            candidate = os.path.basename(sentinel)[: -len(".reserve")]
            held["candidate"] = candidate
            oi.conversation_history_path = str(dir_b)
            held["sentinel"] = dir_b / (candidate + ".reserve")
            held["sentinel"].write_text("", encoding="utf-8")
        return fd, sentinel

    with mock.patch.object(
        oi, "_reserve_conversation_path", return_value=None
    ), mock.patch(
        "interpreter.core.core.tempfile.mkstemp",
        side_effect=retarget_after_sentinel,
    ):
        with mock.patch.object(
            oi,
            "_respond_and_store",
            lambda: iter(
                [{"role": "assistant", "type": "message", "content": "reply"}]
            ),
        ):
            list(oi._streaming_chat(message="hello", display=False))

    candidate = held["candidate"]
    assert not (dir_b / candidate).exists()
    assert held["sentinel"].is_file()
    assert oi.conversation_filename != candidate
    assert (dir_b / oi.conversation_filename).is_file()
    assert not (dir_a / candidate).exists()


def test_replacement_mode_masks_group_and_other_when_ownership_differs():
    """Restoring permissions across different owners keeps only owner bits."""
    from interpreter.core.core import _conversation_replacement_mode

    existing = SimpleNamespace(st_mode=0o100640, st_uid=1000, st_gid=2000)
    same_owner = SimpleNamespace(st_mode=0o100600, st_uid=1000, st_gid=2000)
    other_group = SimpleNamespace(st_mode=0o100600, st_uid=1000, st_gid=3000)
    other_user = SimpleNamespace(st_mode=0o100600, st_uid=1001, st_gid=2000)

    assert _conversation_replacement_mode(existing, same_owner) == 0o640
    assert _conversation_replacement_mode(existing, other_group) == 0o600
    assert _conversation_replacement_mode(existing, other_user) == 0o600


def test_pending_chunk_store_waits_for_reset_and_stays_out_of_successor():
    """After the start marker, reset under the lock prevents the pending reply append."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi._conversation_lock = ObservingRLock()
    owner_a = object()
    oi._conversation_owner = owner_a
    oi.messages = [{"role": "user", "type": "message", "content": "A"}]

    def fake_respond(_interpreter, stream_owner=None):
        return iter(
            [{"role": "assistant", "type": "message", "content": "late from A"}]
        )

    stream = None
    with mock.patch("interpreter.core.core.respond", fake_respond):
        stream = oi._respond_and_store(stream_owner=owner_a)
        start = next(stream)
        assert start.get("start") is True
        assert start.get("role") == "assistant"
        assert oi.messages == [{"role": "user", "type": "message", "content": "A"}]

        future = Future()
        finished = threading.Event()

        def consume():
            try:
                future.set_result(list(stream))
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                finished.set()

        with oi._conversation_lock:
            worker = threading.Thread(target=consume)
            worker.start()
            assert oi._conversation_lock.attempted.wait(2)
            assert not finished.wait(0.1)
            oi.reset()
        worker.join(2)

    assert finished.is_set()
    assert future.result(timeout=2) == []
    assert oi.messages == []


def test_opening_words_skips_non_dict_and_non_string_messages():
    """Filename opening words ignore unusable history entries and use the next text."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.messages = [
        None,
        {"role": "user", "type": "message", "content": 123},
        {"role": "user", "type": "message", "content": "hello world"},
    ]

    assert oi._conversation_filename_opening_words() == "hello"


def test_release_missing_conversation_reservation_is_a_noop(tmp_path):
    """Cleaning up an already-missing reservation path returns without error."""
    missing = str(tmp_path / "gone.json.reserve")

    assert OpenInterpreter._release_conversation_reservation(missing) is None


def test_streaming_chat_ignores_chmod_failure_when_saving(tmp_path):
    """A filesystem that rejects chmod still receives the replacement snapshot."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "old"}]),
        encoding="utf-8",
    )
    oi.conversation_filename = name
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch(
        "interpreter.core.core._apply_staged_mode",
        side_effect=OSError("unsupported"),
    ) as apply_staged_mode, mock.patch(
        "interpreter.core.core.respond", fake_respond
    ):
        list(oi._streaming_chat(message="hi", display=False))

    apply_staged_mode.assert_called_once()
    assert json.loads(path.read_text(encoding="utf-8"))[-1]["content"] == "new"


def test_streaming_save_transfers_acl_before_mode_and_windows_dacl(tmp_path):
    """Replacing a transcript stages privately, then preserves ACLs after serializing."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = name
    oi.display_message = lambda _message: None
    events = []

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    real_chmod = os.chmod
    real_fchmod = getattr(os, "fchmod", None)
    real_dump = json.dump

    def record_chmod(target, mode):
        events.append(("chmod", os.fspath(target), mode))
        return real_chmod(target, mode)

    saw_dump = [False]

    def record_fchmod(fd, mode):
        if saw_dump[0]:
            events.append(("fchmod", fd, mode))
        return real_fchmod(fd, mode)

    def record_dump(value, file, *args, **kwargs):
        saw_dump[0] = True
        events.append(("dump", None, None))
        return real_dump(value, file, *args, **kwargs)

    mode_patch = (
        mock.patch(
            "interpreter.core.core.os.fchmod", side_effect=record_fchmod
        )
        if os.name != "nt" and real_fchmod is not None
        else mock.patch(
            "interpreter.core.core.os.chmod", side_effect=record_chmod
        )
    )
    mode_event = "fchmod" if os.name != "nt" and real_fchmod is not None else "chmod"

    with mock.patch(
        "interpreter.core.core._export_acl_names",
        return_value=["system.posix_acl_access"],
    ), mock.patch(
        "interpreter.core.core._copy_export_acl",
        side_effect=lambda existing, temp: events.append(
            ("posix_acl", existing, temp)
        ),
    ), mock.patch(
        "interpreter.core.core._copy_macos_export_acl",
        side_effect=lambda existing, temp, *args, **kwargs: events.append(
            ("macos_acl", existing, temp)
        ),
    ), mock.patch(
        "interpreter.core.core._copy_windows_export_dacl",
        side_effect=lambda existing, temp: events.append(
            ("windows_dacl", existing, temp)
        ),
    ), mock.patch(
        "interpreter.core.core._restrict_windows_export_dacl",
        side_effect=lambda temp: events.append(("windows_restrict", temp)),
    ), mock.patch(
        "interpreter.core.core._copy_windows_export_integrity_label",
        side_effect=lambda existing, temp: events.append(
            ("windows_label", existing, temp)
        ),
    ), mock.patch(
        "interpreter.core.core.json.dump", side_effect=record_dump
    ), mode_patch, mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    names = [event[0] for event in events]
    assert names == [
        "windows_restrict",
        "windows_label",
        "dump",
        "posix_acl",
        "macos_acl",
        mode_event,
        "windows_dacl",
    ]
    staged = events[0][1]
    assert events[1] == ("windows_label", str(path), staged)
    assert events[3][2] == staged
    assert events[6] == ("windows_dacl", str(path), staged)
    if mode_event == "chmod":
        assert events[5][1] == staged
    else:
        assert isinstance(events[5][1], int)


def test_deferred_snapshot_deep_copies_queued_messages(tmp_path):
    """Later transcript mutations cannot rewrite a queued deferred snapshot."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat__2025.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    messages = [
        {"role": "user", "type": "message", "content": "first"},
        {"role": "assistant", "type": "message", "content": "reply A"},
    ]
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        messages,
        completed=True,
        lifecycle=getattr(oi, "_conversation_lifecycle", None),
    )
    messages[0]["content"] += "\nsecond"
    messages[1]["content"] = "mutated"

    queued = oi._deferred_conversation_saves[key][2]
    assert queued == [
        {"role": "user", "type": "message", "content": "first"},
        {"role": "assistant", "type": "message", "content": "reply A"},
    ]


def test_deferred_replay_restricts_windows_dacl_before_serializing(tmp_path):
    """Deferred staging restricts before serializing and copies the live DACL after."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = _queue_deferred_save(oi, path)
    events = []
    real_dump = json.dump

    def record_dump(value, file, *args, **kwargs):
        events.append("dump")
        return real_dump(value, file, *args, **kwargs)

    with mock.patch(
        "interpreter.core.core._copy_windows_export_dacl",
        side_effect=lambda existing, temp: events.append("windows_dacl"),
    ), mock.patch(
        "interpreter.core.core._restrict_windows_export_dacl",
        side_effect=lambda temp: events.append("windows_restrict"),
    ), mock.patch(
        "interpreter.core.core._copy_windows_export_integrity_label",
        side_effect=lambda existing, temp: events.append("windows_label"),
    ), mock.patch(
        "interpreter.core.core.json.dump", side_effect=record_dump
    ):
        oi._flush_deferred_conversation_save(key)

    assert events[:4] == [
        "windows_restrict",
        "windows_label",
        "dump",
        "windows_dacl",
    ]
    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages


@pytest.mark.parametrize("mode", ["autosave", "deferred"])
def test_save_refuses_publication_when_windows_label_copy_fails(tmp_path, mode):
    """A failed Windows integrity-label copy aborts staging before serializing."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    original = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(original), encoding="utf-8")
    oi.conversation_filename = path.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    key = None
    if mode == "deferred":
        oi.messages = [{"role": "assistant", "type": "message", "content": "new"}]
        key = _queue_deferred_save(oi, path)
    with mock.patch(
        "interpreter.core.core._copy_windows_export_integrity_label",
        side_effect=OSError("label denied"),
    ), mock.patch("interpreter.core.core.json.dump") as dump, mock.patch(
        "interpreter.core.core.respond", fake_respond
    ):
        if mode == "deferred":
            oi._flush_deferred_conversation_save(key)
        else:
            with pytest.raises(OSError, match="label denied"):
                list(oi._streaming_chat(message="hi", display=False))

    dump.assert_not_called()
    assert json.loads(path.read_text(encoding="utf-8")) == original
    if mode == "deferred":
        assert key in oi._deferred_conversation_saves


def test_streaming_save_clears_inherited_acl_when_target_has_none(tmp_path):
    """A new temp inode does not keep an ACL when the transcript has none."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = name
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch(
        "interpreter.core.core._export_acl_names", return_value=[]
    ), mock.patch(
        "interpreter.core.core._remove_export_acl"
    ) as remove_acl, mock.patch(
        "interpreter.core.core._copy_export_acl"
    ) as copy_acl, mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    remove_acl.assert_called_once()
    copy_acl.assert_not_called()


def test_streaming_save_aborts_before_replace_when_acl_transfer_fails(tmp_path):
    """An untransferable ACL fails before the existing transcript is replaced."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = list(old_messages)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch(
        "interpreter.core.core._export_acl_names", return_value=["system.posix_acl_access"]
    ), mock.patch(
        "interpreter.core.core._copy_export_acl",
        side_effect=OSError("ACL copy denied"),
    ), mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="ACL copy denied"):
            list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_streaming_save_aborts_when_acl_policy_changes_during_save(tmp_path):
    """A concurrent ACL revocation is not undone by publishing the staged mode/ACL."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = list(old_messages)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    snapshots = iter([("reader-granted",), ("reader-revoked",)])
    with mock.patch(
        "interpreter.core.core._export_security_snapshot",
        side_effect=lambda _path: next(snapshots),
    ), mock.patch(
        "interpreter.core.core._preserve_conversation_permissions"
    ) as preserve, mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="permissions changed during save"):
            list(oi._streaming_chat(message="hi", display=False))

    preserve.assert_not_called()
    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob("*.reserve")) == []


@pytest.mark.skipif(
    os.name == "nt", reason="POSIX mode bits are not meaningful on Windows"
)
def test_streaming_save_rejects_mode_revoked_during_preserve(tmp_path):
    """A mode change during permission preservation aborts instead of republishing old access."""
    from interpreter.core import core as core_module

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    os.chmod(path, 0o644)
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = list(old_messages)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    original = core_module._preserve_conversation_permissions

    def revoke_inside(*args, **kwargs):
        result = original(*args, **kwargs)
        os.chmod(path, 0o600)
        return result

    with mock.patch(
        "interpreter.core.core._preserve_conversation_permissions",
        side_effect=revoke_inside,
    ), mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="permissions changed during save"):
            list(oi._streaming_chat(message="hi", display=False))

    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_streaming_chat_reraises_unrelated_type_error_from_responder():
    """TypeError unrelated to the stream_owner compatibility probe is not retried."""
    oi = OpenInterpreter(conversation_history=False, offline=True)

    with mock.patch.object(
        oi, "_respond_and_store", side_effect=TypeError("unrelated failure")
    ):
        with pytest.raises(TypeError, match="unrelated failure"):
            list(oi._streaming_chat(message="hi", display=False))


def test_respond_and_store_reraises_unrelated_type_error_from_respond():
    """The direct response wrapper only retries the stream_owner signature probe."""
    oi = OpenInterpreter(conversation_history=False, offline=True)

    with mock.patch(
        "interpreter.core.core.respond", side_effect=TypeError("unrelated failure")
    ):
        with pytest.raises(TypeError, match="unrelated failure"):
            list(oi._respond_and_store())


def test_streaming_chat_does_not_publish_reply_after_provider_exception(tmp_path):
    """A provider that streams then raises must not replace history with its partial reply."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None

    def reply():
        yield {"type": "message", "content": "partial"}
        raise RuntimeError("provider connection lost")

    oi._respond_and_store = reply
    stream = oi._streaming_chat(message="hello", display=False)
    with pytest.raises(RuntimeError, match="provider connection lost"):
        list(stream)

    assert list(tmp_path.glob("*.json")) == []


def test_conversation_filename_setter_waits_for_conversation_lock(tmp_path):
    """Filename and identity updates cannot interleave with another retarget."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi._conversation_lock = ObservingRLock()
    holding = threading.Event()
    release = threading.Event()

    def hold():
        with oi._conversation_lock:
            holding.set()
            assert release.wait(2)

    holder = threading.Thread(target=hold)
    holder.start()
    assert holding.wait(2)
    setter = threading.Thread(
        target=lambda: setattr(oi, "conversation_filename", "B.json")
    )
    setter.start()
    try:
        assert oi._conversation_lock.attempted.wait(2)
        assert oi.conversation_filename is None
    finally:
        release.set()
    holder.join(2)
    setter.join(2)
    assert oi.conversation_filename == "B.json"


def test_streaming_save_logs_reservation_cleanup_failure(tmp_path, caplog):
    """A sentinel that cannot be unlinked after saving is logged and left for recovery."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )
    real_unlink = os.unlink

    def fail_reserve_unlink(path, *args, **kwargs):
        if str(path).endswith(".reserve"):
            raise PermissionError("read-only directory")
        return real_unlink(path, *args, **kwargs)

    with mock.patch(
        "interpreter.core.core.os.unlink", side_effect=fail_reserve_unlink
    ), caplog.at_level(logging.WARNING, logger="interpreter.core.core"):
        list(oi._streaming_chat(message="hello", display=False))

    assert any(
        record.levelno == logging.WARNING
        and "left its reservation in place" in record.getMessage()
        for record in caplog.records
    )
    sentinels = list(tmp_path.glob("*.reserve"))
    assert len(sentinels) == 1
    sentinels[0].unlink()


def test_interrupted_reservation_cleanup_clears_stream_state(tmp_path):
    """Ctrl-C during reservation cleanup cannot strand the stream owner."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "interrupt__January_01_2025_12-00-00.json"
    oi.display_message = lambda _message: None

    def reply():
        yield {"type": "message", "content": "one"}

    oi._respond_and_store = reply
    oi._release_conversation_reservation = mock.Mock(
        side_effect=KeyboardInterrupt
    )
    stream = oi._streaming_chat(message="hello", display=False)
    next(stream)

    with pytest.raises(KeyboardInterrupt):
        stream.close()

    assert oi._conversation_owner is None
    assert oi.responding is False


def test_interrupted_reservation_cleanup_preserves_successor_owner(tmp_path):
    """Cleanup after an interrupt must not clear a successor stream's ownership."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "interrupt__January_01_2025_12-00-00.json"
    oi.display_message = lambda _message: None

    def reply():
        yield {"type": "message", "content": "one"}

    oi._respond_and_store = reply
    oi._release_conversation_reservation = mock.Mock(
        side_effect=KeyboardInterrupt
    )
    stream = oi._streaming_chat(message="hello", display=False)
    next(stream)
    successor = object()
    oi._conversation_owner = successor

    with pytest.raises(KeyboardInterrupt):
        stream.close()

    assert oi._conversation_owner is successor


def test_generic_provider_failure_rolls_back_partial_reply_before_next_turn(tmp_path):
    """A later successful turn must not save the generic provider failure's partial reply."""
    name = "existing__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_snapshot = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps({"messages": old_snapshot}), encoding="utf-8")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = name
    oi.messages = list(old_snapshot)
    oi.display_message = lambda _message: None

    def failed_run(_messages):
        yield {"type": "message", "content": "partial reply"}
        raise RuntimeError("provider connection lost")

    oi.llm.run = failed_run
    with pytest.raises(RuntimeError, match="provider connection lost"):
        list(oi._streaming_chat(message="first failed", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == {"messages": old_snapshot}
    assert not any(
        message.get("content") == "partial reply" for message in oi.messages
    )

    oi.llm.run = lambda _messages: iter(
        [{"type": "message", "content": "successful reply"}]
    )
    list(oi._streaming_chat(message="second", display=False))

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [m["content"] for m in saved] == [
        "old",
        "first failed",
        "second",
        "successful reply",
    ]


def test_respond_and_store_passes_captured_lifecycle_to_respond():
    """A reset after stream ownership is checked cannot rebind the responder."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    lifecycle = object()
    oi._conversation_lifecycle = lifecycle
    seen = {}

    def responder(_interpreter, stream_owner=None, conversation_lifecycle=None):
        seen["lifecycle"] = conversation_lifecycle
        if False:  # pragma: no cover - keeps this a generator
            yield {}

    with mock.patch("interpreter.core.core.respond", responder):
        assert list(oi._respond_and_store()) == []

    assert seen["lifecycle"] is lifecycle


def test_provider_failure_before_output_removes_submitted_message_dict():
    """A failed first turn removes the caller's submitted dict instead of its copy."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.display_message = lambda _message: None
    submitted = {"type": "message", "content": "hello"}

    def fail(_messages):
        raise RuntimeError("provider failed before output")
        yield

    oi.llm.run = fail
    with pytest.raises(RuntimeError, match="provider failed before output"):
        list(oi._streaming_chat(message=submitted, display=False))

    assert oi.messages == []
    assert "role" not in submitted


def test_provider_failure_before_output_restores_previous_last_count():
    """A rejected submission must not leave last_messages_count at the new turn."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    original = [{"role": "user", "type": "message", "content": "old"}]
    oi.messages = list(original)
    oi.last_messages_count = 1
    oi.display_message = lambda _message: None

    def fail():
        raise RuntimeError("provider failed before output")
        yield  # pragma: no cover

    oi._respond_and_store = fail
    with pytest.raises(RuntimeError, match="provider failed before output"):
        list(oi._streaming_chat(message="new", display=False))

    assert oi.messages == original
    assert oi.last_messages_count == 1


@pytest.mark.parametrize(
    "reply",
    [
        "```text\nGit branch cleanup\n```",
        "```\nGit branch cleanup\n```",
        "```text\n\nGit branch cleanup\n```",
        "```Git branch cleanup```",
    ],
)
def test_run_llm_title_unwraps_fenced_model_reply(
    interpreter_with_conversation_file, reply
):
    """A fenced title reply yields its heading, not the fence language or an empty title."""
    oi = interpreter_with_conversation_file
    oi.llm = mock.Mock()
    oi.llm.run.return_value = [{"content": reply}]

    assert oi._run_llm_for_conversation_title_slug("User: Hello") == "Git_branch_cleanup"


@pytest.mark.parametrize(
    "reply",
    ["User: Hello", "Assistant: Hello", " user: Hello"],
)
def test_model_title_echoing_transcript_is_rejected(
    interpreter_with_conversation_file, reply
):
    """A model that echoes a User:/Assistant: line must not become the title."""
    oi = interpreter_with_conversation_file
    oi.llm = mock.Mock()
    oi.llm.run.return_value = [{"content": reply}]

    assert oi._run_llm_for_conversation_title_slug("User: Hello\n\nAssistant: Hi") == ""


def test_rename_captures_relative_source_directory_across_cwd_change(
    tmp_path, monkeypatch
):
    """Changing cwd during title generation must not rename another directory's hardlink."""
    original_dir = tmp_path / "original"
    other_dir = tmp_path / "other"
    original_dir.mkdir()
    other_dir.mkdir()
    monkeypatch.chdir(original_dir)
    name = "untitled__January_01_2025_12-00-00.json"
    original_path = original_dir / name
    original_path.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "saved"}]),
        encoding="utf-8",
    )
    try:
        os.link(original_path, other_dir / name)
    except OSError as error:
        if error.errno in {
            errno.EPERM,
            errno.EACCES,
            errno.ENOTSUP,
            errno.EOPNOTSUPP,
            errno.EXDEV,
        }:
            pytest.skip("hard links unavailable on this filesystem")
        raise
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = "."
    oi.display_message = lambda _message: None
    oi.conversation_filename = name
    oi.messages = [{"role": "user", "type": "message", "content": "Give a title"}]

    def change_cwd(_transcript, **_kwargs):
        monkeypatch.chdir(other_dir)
        return "New_title"

    with mock.patch.object(
        oi, "_run_llm_for_conversation_title_slug", side_effect=change_cwd
    ):
        assert not oi.rename_conversation_file_from_llm_title()

    assert original_path.is_file()
    assert (other_dir / name).is_file()
    assert oi.conversation_filename == name
    assert list(original_dir.glob("*.reserve")) == []
    assert list(other_dir.glob("*.reserve")) == []


def test_recovery_reservation_is_cleaned_when_original_release_is_interrupted(
    tmp_path,
):
    """Ctrl-C while releasing the old sentinel must clean up both reservations."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    original = tmp_path / "untitled__January_01_2025_12-00-00.json"
    original.write_text(json.dumps([{"role": "user", "content": "ours"}]), encoding="utf-8")
    oi.conversation_filename = original.name
    theirs = tmp_path / "replacement.tmp"
    theirs.write_text(json.dumps([{"role": "user", "content": "theirs"}]), encoding="utf-8")
    os.replace(theirs, original)

    original_reserve = oi._reserve_replacement_conversation
    captured = {}

    def capture_reservation(final_path):
        replacement = original_reserve(final_path)
        captured["reservation"] = replacement[1]
        return replacement

    real_release = oi._release_conversation_reservation
    release_calls = {"count": 0}

    def interrupt_first_release(path):
        release_calls["count"] += 1
        if release_calls["count"] == 1:
            raise KeyboardInterrupt
        return real_release(path)

    def reply(_interpreter, stream_owner=None):
        return iter(
            [{"role": "assistant", "type": "message", "content": "reply"}]
        )

    with mock.patch("interpreter.core.core.respond", reply), mock.patch.object(
        oi, "_reserve_replacement_conversation", side_effect=capture_reservation
    ), mock.patch.object(
        oi, "_release_conversation_reservation", side_effect=interrupt_first_release
    ):
        with pytest.raises(KeyboardInterrupt):
            list(oi._streaming_chat(message="hello", display=False))

    assert captured["reservation"] is not None
    assert not os.path.exists(captured["reservation"])
    assert list(tmp_path.glob("*.reserve")) == []
    assert oi.conversation_filename == original.name
    assert json.loads(original.read_text(encoding="utf-8")) == [
        {"role": "user", "content": "theirs"}
    ]


def test_interrupted_release_after_unlink_keeps_new_writer_sentinel(tmp_path):
    """Retrying cleanup after an unlink interrupt must not remove a new sentinel."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    original = tmp_path / "untitled__January_01_2025_12-00-00.json"
    original.write_text(json.dumps([{"role": "user", "content": "ours"}]), encoding="utf-8")
    original_sentinel = oi._conversation_reservation_path(str(original))
    oi.conversation_filename = original.name
    theirs = tmp_path / "replacement.tmp"
    theirs.write_text(json.dumps([{"role": "user", "content": "theirs"}]), encoding="utf-8")
    os.replace(theirs, original)

    original_reserve = oi._reserve_replacement_conversation
    captured = {}

    def capture_reservation(final_path):
        replacement = original_reserve(final_path)
        captured["reservation"] = replacement[1]
        return replacement

    real_release = oi._release_conversation_reservation
    release_calls = {"count": 0}

    def release_then_recreate(path):
        release_calls["count"] += 1
        if release_calls["count"] == 1:
            real_release(path)
            with open(original_sentinel, "w", encoding="utf-8") as f:
                f.write("new writer")
            raise KeyboardInterrupt
        return real_release(path)

    def reply(_interpreter, stream_owner=None):
        return iter(
            [{"role": "assistant", "type": "message", "content": "reply"}]
        )

    with mock.patch("interpreter.core.core.respond", reply), mock.patch.object(
        oi, "_reserve_replacement_conversation", side_effect=capture_reservation
    ), mock.patch.object(
        oi, "_release_conversation_reservation", side_effect=release_then_recreate
    ):
        with pytest.raises(KeyboardInterrupt):
            list(oi._streaming_chat(message="hello", display=False))

    assert captured["reservation"] is not None
    assert not os.path.exists(captured["reservation"])
    assert os.path.exists(original_sentinel)
    assert Path(original_sentinel).read_text(encoding="utf-8") == "new writer"
    assert oi.conversation_filename == original.name


def test_interrupted_retarget_release_keeps_record_and_successor_sentinel(tmp_path):
    """Cleanup retries an interrupted release without deleting a new writer."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )
    real_release = oi._release_owned_conversation_reservation
    calls = {"n": 0}
    captured = {}

    def release_then_recreate(path, content):
        calls["n"] += 1
        if calls["n"] == 1:
            captured["path"] = path
            real_release(path, content)
            Path(path).write_text("new writer", encoding="utf-8")
            raise KeyboardInterrupt
        return real_release(path, content)

    with mock.patch.object(
        oi, "_release_owned_conversation_reservation", side_effect=release_then_recreate
    ):
        stream = oi._streaming_chat(message="hello", display=False)
        next(stream)
        oi.conversation_filename = "other__January_01_2025_12-00-00.json"
        with pytest.raises(KeyboardInterrupt):
            list(stream)

    assert calls["n"] == 2
    assert Path(captured["path"]).read_text(encoding="utf-8") == "new writer"
    assert oi._conversation_owner is None
    assert oi.responding is False


def test_unconfirmed_retarget_release_keeps_record_and_new_sentinel(tmp_path):
    """Cleanup must not forget an unconfirmed release or unlink a replacement sentinel."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )
    real_release = oi._release_owned_conversation_reservation
    captured = {"path": None, "calls": 0}

    def replacement_before_release(path, content):
        captured["calls"] += 1
        if captured["path"] is None:
            captured["path"] = Path(path)
            Path(path).write_text("new writer", encoding="utf-8")
        return real_release(path, content)

    with mock.patch.object(
        oi, "_release_owned_conversation_reservation", side_effect=replacement_before_release
    ):
        stream = oi._streaming_chat(message="hello", display=False)
        next(stream)
        oi.conversation_filename = "other__January_01_2025_12-00-00.json"
        list(stream)

    assert captured["calls"] >= 2
    assert captured["path"].read_text(encoding="utf-8") == "new writer"
    assert list(tmp_path.glob("*.reserve")) == [captured["path"]]
    assert (tmp_path / oi.conversation_filename).is_file()


def test_nested_conversation_filename_saves_repeatedly_without_duplication(tmp_path):
    """A filename containing a subdirectory keeps resolving to the same saved path."""
    history = tmp_path / "history"
    (history / "sub").mkdir(parents=True)
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(history)
    oi.conversation_filename = os.path.join("sub", "chat.json")
    oi.display_message = lambda _message: None

    def reply(_interpreter, stream_owner=None):
        return iter([{"role": "assistant", "type": "message", "content": "reply"}])

    with mock.patch("interpreter.core.core.respond", reply):
        list(oi._streaming_chat(message="first", display=False))
        list(oi._streaming_chat(message="second", display=False))

    saved = history / "sub" / "chat.json"
    assert saved.is_file()
    assert not (history / "sub" / "sub").exists()
    assert oi.conversation_history_path == str(history)
    assert oi.conversation_filename == os.path.join("sub", "chat.json")
    contents = json.loads(saved.read_text(encoding="utf-8"))
    assert [m["content"] for m in contents if m.get("type") == "message"] == [
        "first",
        "reply",
        "second",
        "reply",
    ]


def test_save_preserves_link_dotdot_filesystem_resolution(tmp_path):
    """POSIX link/../history resolves through the symlink target, not lexically."""
    if os.name == "nt":
        pytest.skip("Windows resolves .. before following symlinks")
    real = tmp_path / "real"
    (real / "child").mkdir(parents=True)
    (real / "history").mkdir()
    try:
        os.symlink(real / "child", tmp_path / "link")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")
    configured = os.path.join(str(tmp_path), "link", "..", "history")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = configured
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )

    list(oi._streaming_chat(message="hello", display=False))

    saved = real / "history" / oi.conversation_filename
    assert saved.is_file()
    assert not (tmp_path / "history").exists()


@pytest.mark.parametrize(
    ("original_name", "expected_date"),
    [
        (
            "Chat__March_04_2024_05-06-07.json",
            "March_04_2024_05-06-07",
        ),
        (
            "Chat.json",
            "January_01_2025_12-00-00",
        ),
    ],
)
def test_replacement_fallback_keeps_title_date_segment(
    tmp_path, original_name, expected_date
):
    """The mkstemp replacement fallback keeps or derives a title-eligible date segment."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    final_path = str(tmp_path / original_name)
    clock = mock.Mock()
    clock.now.return_value = datetime(2025, 1, 1, 12, 0, 0)

    with mock.patch.object(
        oi, "_conversation_filename_byte_budget", return_value=10
    ), mock.patch("interpreter.core.core.datetime", clock):
        destination, reservation = oi._reserve_replacement_conversation(final_path)

    try:
        basename = os.path.basename(destination)
        assert basename.startswith(".conversation")
        assert oi._conversation_filename_date_segment(basename) == expected_date
        assert os.path.exists(reservation)
    finally:
        oi._release_conversation_reservation(reservation)


def test_reservation_release_uses_canonical_path_after_history_repoint(tmp_path):
    """A reservation created through a symlink is released in its original directory."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    link = tmp_path / "history"
    try:
        os.symlink(first, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable on this platform")

    oi = OpenInterpreter(conversation_history=True, offline=True)
    reservation = oi._reserve_conversation_path(str(link / "chat.json"))
    assert reservation is not None
    original_sentinel = first / "chat.json.reserve"
    assert os.path.lexists(original_sentinel)

    link.unlink()
    os.symlink(second, link, target_is_directory=True)
    new_writer_sentinel = second / "chat.json.reserve"
    new_writer_sentinel.write_text("new writer", encoding="utf-8")

    oi._release_conversation_reservation(reservation)

    assert not os.path.lexists(original_sentinel)
    assert new_writer_sentinel.read_text(encoding="utf-8") == "new writer"


def test_retarget_release_interrupted_after_unlink_keeps_new_writer_sentinel(
    tmp_path,
):
    """Ctrl-C after retarget cleanup unlinks the old sentinel must not remove its replacement."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    initial_name = "initial__January_01_2025_12-00-00.json"
    target_name = "target__January_01_2025_12-00-00.json"
    oi.conversation_filename = initial_name
    real_begin = oi._begin_conversation_stream

    def raced_begin(message, stream_owner):
        result = real_begin(message, stream_owner)
        oi.conversation_filename = target_name
        return result

    real_release = oi._release_conversation_reservation
    calls = {"n": 0}

    def interrupt_after_unlink(path):
        calls["n"] += 1
        if calls["n"] == 1:
            Path(path).unlink()
            Path(path).write_text("new writer", encoding="utf-8")
            raise KeyboardInterrupt
        return real_release(path)

    with mock.patch.object(
        oi, "_begin_conversation_stream", side_effect=raced_begin
    ), mock.patch.object(
        oi,
        "_release_conversation_reservation",
        side_effect=interrupt_after_unlink,
    ), mock.patch(
        "interpreter.core.core.respond",
        lambda *args, **kwargs: iter(
            [{"role": "assistant", "type": "message", "content": "reply"}]
        ),
    ):
        with pytest.raises(KeyboardInterrupt):
            list(oi._streaming_chat(message="hello", display=False))

    initial_sentinel = tmp_path / "initial__January_01_2025_12-00-00.json.reserve"
    assert initial_sentinel.read_text(encoding="utf-8") == "new writer"
    assert not (tmp_path / target_name).exists()


def test_hosted_model_recovery_loop_turn_is_saved(tmp_path):
    """A loop-mode turn saved after a successful hosted-model retry is not marked failed."""
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi.loop = True
    oi.loop_message = "continue"
    oi.loop_breakers = ["Recovered done"]
    earlier = {"role": "assistant", "type": "message", "content": "working"}
    oi.messages = [earlier]
    calls = {"n": 0}

    def run(_messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("You do not have access to this model")
        assert oi.llm.model == "i"
        yield {"type": "message", "content": "Recovered done"}

    oi.llm.run = run
    with mock.patch("builtins.input", return_value="y"):
        list(oi._streaming_chat(message=[earlier], display=False))

    assert calls["n"] == 2
    assert oi.conversation_filename is not None
    saved = json.loads(
        (tmp_path / oi.conversation_filename).read_text(encoding="utf-8")
    )
    saved_contents = [
        message.get("content", "")
        for message in saved
        if message.get("content", "").strip()
    ]
    assert any("working" in content for content in saved_contents)
    assert any("Recovered done" in content for content in saved_contents)


def test_streaming_save_re_reserves_when_symlinked_history_retargets(
    tmp_path, monkeypatch
):
    """A symlink repoint during a suspended stream claims the new destination."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    link = tmp_path / "history"
    try:
        os.symlink(dir_a, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable on this platform")

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(link)
    oi.display_message = lambda _message: None

    def reply():
        yield {"role": "assistant", "type": "message", "content": "reply"}

    oi._respond_and_store = reply
    stream = oi._streaming_chat(message="hello", display=False)
    assert next(stream)["content"] == "reply"
    name = oi.conversation_filename
    assert name is not None
    original_sentinel = dir_a / (name + ".reserve")
    assert original_sentinel.is_file()

    link.unlink()
    os.symlink(dir_b, link, target_is_directory=True)
    seen = {}
    real_replace = os.replace

    def replace_then_check(source, destination):
        if os.path.basename(source).startswith(".tmp-"):
            seen["a_sentinel"] = os.path.lexists(original_sentinel)
            seen["b_sentinel"] = os.path.lexists(dir_b / (name + ".reserve"))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", replace_then_check)
    list(stream)

    assert (dir_b / name).is_file()
    assert not (dir_a / name).exists()
    assert seen == {"a_sentinel": False, "b_sentinel": True}
    assert list(dir_a.glob("*.reserve")) == []
    assert list(dir_b.glob("*.reserve")) == []


def test_streaming_save_pins_symlinked_history_during_json_dump(tmp_path):
    """Repointing the history symlink while dumping cannot publish into the new target."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    link = tmp_path / "history"
    try:
        os.symlink(dir_a, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable on this platform")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(link)
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )
    stream = oi._streaming_chat(message="hello", display=False)
    assert next(stream)["content"] == "reply"
    name = oi.conversation_filename
    assert name is not None
    assert (dir_a / (name + ".reserve")).is_file()
    real_dump = json.dump

    def retarget_during_dump(value, handle, *args, **kwargs):
        link.unlink()
        os.symlink(dir_b, link, target_is_directory=True)
        return real_dump(value, handle, *args, **kwargs)

    with mock.patch(
        "interpreter.core.core.json.dump", side_effect=retarget_during_dump
    ):
        list(stream)

    assert (dir_a / name).is_file()
    assert not (dir_b / name).exists()
    assert list(dir_a.glob("*.reserve")) == []
    assert list(dir_b.glob("*.reserve")) == []
    assert Path(oi.conversation_history_path) == dir_a


def test_title_transcript_honors_template_without_content_placeholder():
    """Title text respects user templates that withhold raw content."""
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.messages = [
        {"role": "user", "type": "message", "content": "private first"},
        {"role": "assistant", "type": "message", "content": "reply"},
        {"role": "user", "type": "message", "content": "private second"},
    ]
    oi.user_message_template = "[message withheld]"

    oi.always_apply_user_message_template = True
    assert oi._conversation_auto_title_transcript() == (
        "User: [message withheld]\n\n"
        "Assistant: reply\n\n"
        "User: [message withheld]"
    )

    oi.always_apply_user_message_template = False
    assert oi._conversation_auto_title_transcript() == (
        "User: private first\n\n"
        "Assistant: reply\n\n"
        "User: [message withheld]"
    )

    oi.user_message_template = "Title prompt wrapper: {content}"
    assert oi._conversation_auto_title_transcript() == (
        "User: private first\n\n"
        "Assistant: reply\n\n"
        "User: private second"
    )


def test_date_segment_returns_none_for_undated_basename():
    """A filename without a __date suffix does not fabricate a date segment."""
    assert OpenInterpreter._conversation_filename_date_segment("chat.json") is None
    assert OpenInterpreter._conversation_filename_date_segment("chat__") is None


def test_date_segment_uses_basename_for_nested_selector():
    """A directory containing ``__`` must not mask the filename's date suffix."""
    assert (
        OpenInterpreter._conversation_filename_date_segment(
            "team__notes/Chat__March_04_2024_05-06-07.json"
        )
        == "March_04_2024_05-06-07"
    )
    assert (
        OpenInterpreter._conversation_filename_date_segment(
            "team__notes/Chat.json"
        )
        is None
    )


def test_replacement_fallback_shortens_overlong_date_suffix(tmp_path):
    """An overlong legacy date suffix is replaced before building the fallback name."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    long_date = "A" * 45
    final_path = str(tmp_path / f"x__{long_date}.json")
    clock = mock.Mock()
    clock.now.return_value = datetime(2025, 1, 1, 12, 0, 0)

    with mock.patch.object(
        oi, "_conversation_filename_byte_budget", return_value=60
    ), mock.patch("interpreter.core.core.datetime", clock):
        destination, reservation = oi._reserve_replacement_conversation(final_path)

    try:
        basename = os.path.basename(destination)
        assert len((basename + ".reserve").encode("utf-8")) <= 60
        assert oi._conversation_filename_date_segment(basename) == (
            "January_01_2025_12-00-00"
        )
        assert os.path.exists(reservation)
    finally:
        oi._release_conversation_reservation(reservation)


def test_manual_rename_pins_directory_across_history_symlink_repoint(tmp_path):
    """Retargeting the history symlink during title generation must not move another file."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    name = "chat__January_01_2025_12-00-00.json"
    first_file = first / name
    first_file.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "saved"}]),
        encoding="utf-8",
    )
    try:
        os.link(first_file, second / name)
        link = tmp_path / "history"
        link.symlink_to(first, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks/hardlinks unavailable on this platform: {exc}")
    oi = OpenInterpreter(conversation_history=True, offline=False)
    oi.conversation_history_path = str(link)
    oi.conversation_filename = name
    oi.messages = [{"role": "user", "type": "message", "content": "title me"}]
    oi.display_message = lambda _message: None
    stat_result = first_file.stat()
    oi._conversation_file_identity = (stat_result.st_dev, stat_result.st_ino)

    def title_then_repoint(_transcript, **_kwargs):
        link.unlink()
        link.symlink_to(second, target_is_directory=True)
        return "Fresh_title"

    with mock.patch.object(
        oi, "_run_llm_for_conversation_title_slug", side_effect=title_then_repoint
    ):
        assert oi.rename_conversation_file_from_llm_title() is False

    assert first_file.is_file()
    assert (second / name).is_file()
    assert oi.conversation_filename == name
    assert list(first.glob("*.reserve")) == []
    assert list(second.glob("*.reserve")) == []


def test_autosave_rejects_untraversable_parent_before_normalizing(tmp_path):
    """A missing selector component cannot collapse away during autosave."""
    selector = os.path.join("missing", "..", "chat.json")
    selector_parent = os.path.dirname(os.path.join(str(tmp_path), selector))
    try:
        os.stat(selector_parent)
    except FileNotFoundError:
        pass
    except OSError as exc:
        pytest.skip(f"native traversal failure unavailable on this platform: {exc}")
    else:
        pytest.skip("platform resolves .. before traversing the missing component")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = selector
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )

    with pytest.raises(FileNotFoundError):
        list(oi._streaming_chat(message="hello", display=False))

    assert not (tmp_path / "chat.json").exists()
    assert not (tmp_path / "missing").exists()
    assert list(tmp_path.iterdir()) == []


def test_reservation_is_owner_readable_even_with_restrictive_umask(tmp_path):
    """A sentinel that cleanup cannot read must not be returned as acquired."""
    if os.name == "nt":
        pytest.skip("POSIX umask controls owner read permission on Windows differently")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat__January_01_2025_12-00-00.json"
    previous_umask = os.umask(0o477)
    try:
        reserved = oi._reserve_conversation_path(str(path))
        assert reserved is not None
        content = oi._reservation_file_content(str(reserved))
        assert content is not None
        assert json.loads(content.decode("utf-8"))["pid"] == os.getpid()
    finally:
        os.umask(previous_umask)
        if "reserved" in locals() and reserved is not None:
            oi._release_conversation_reservation(str(reserved))

    assert not os.path.exists(str(reserved))


def test_reservation_metadata_write_interrupt_leaves_stream_clean(tmp_path):
    """Ctrl-C while writing reservation metadata leaves neither sentinel nor owner."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )

    with mock.patch.object(
        oi, "_write_reservation_metadata", side_effect=KeyboardInterrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            list(oi._streaming_chat(message="hello", display=False))

    assert list(tmp_path.glob("*.reserve")) == []
    assert not list(tmp_path.glob("*.json"))
    assert oi._conversation_owner is None
    assert oi.responding is False


def test_autosave_defers_to_export_reservation_without_retargeting(tmp_path):
    """A transient export reservation pauses autosave instead of switching files."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    previous_messages = [
        {"role": "user", "type": "message", "content": "before"},
        {"role": "assistant", "type": "message", "content": "old reply"},
    ]
    path.write_text(json.dumps({"messages": previous_messages}), encoding="utf-8")
    oi.conversation_filename = name
    oi.messages = list(previous_messages)
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )

    export_reservation = oi._reserve_export_path(str(path))
    assert export_reservation is not None
    try:
        list(oi._streaming_chat(message="during export", display=False))

        assert oi.conversation_filename == name
        assert json.loads(path.read_text(encoding="utf-8")) == {
            "messages": previous_messages
        }
        stem = Path(name).stem
        assert list(tmp_path.glob(f"{stem}_*.json")) == []
    finally:
        content = getattr(export_reservation, "content", None)
        if content is not None:
            oi._release_owned_conversation_reservation(
                export_reservation, content
            )
        else:
            oi._release_conversation_reservation(export_reservation)

    # The deferred turn is replayed as soon as the export releases the path,
    # without requiring another chat call.
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages
    assert list(tmp_path.glob("*.reserve")) == []

    list(oi._streaming_chat(message="after export", display=False))

    assert oi.conversation_filename == name
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(
        json.dumps(oi.messages)
    )
    assert list(tmp_path.glob(f"{stem}_*.json")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_fallback_reservation_secures_and_verifies_owner_readable_sentinel(tmp_path):
    """mkstemp fallback strengthens mode and returns the verified metadata bytes."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    fd, reservation_path = tempfile.mkstemp(dir=tmp_path, suffix=".reserve")
    os.chmod(reservation_path, 0o644)

    content = oi._finish_fallback_reservation(fd, reservation_path)

    if os.name != "nt":
        assert stat.S_IMODE(os.stat(reservation_path).st_mode) == 0o600
    assert Path(reservation_path).read_bytes() == content
    assert json.loads(content.decode("utf-8"))["pid"] == os.getpid()
    with pytest.raises(OSError):
        os.fstat(fd)

    os.unlink(reservation_path)


def test_fallback_reservation_removes_sentinel_when_readback_fails(tmp_path):
    """A sentinel whose metadata cannot be read back is unlinked, not returned."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    fd, reservation_path = tempfile.mkstemp(dir=tmp_path, suffix=".reserve")

    with mock.patch.object(
        oi, "_write_reservation_metadata", return_value=b'{"pid": 0}'
    ):
        with pytest.raises(OSError, match="not readable after creation"):
            oi._finish_fallback_reservation(fd, reservation_path)

    assert not os.path.exists(reservation_path)
    with pytest.raises(OSError):
        os.fstat(fd)


def test_deferred_save_generation_discards_older_snapshot(tmp_path):
    """A newer committed turn supersedes a deferred snapshot for the same path."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps({"messages": old_messages}), encoding="utf-8")
    oi.conversation_filename = name
    oi.messages = list(old_messages)
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = oi._deferred_conversation_save_key(str(path))
    oi._queue_deferred_conversation_save(
        str(path),
        name,
        [{"role": "user", "type": "message", "content": "stale"}],
        completed=True,
        lifecycle=oi._conversation_lifecycle,
    )

    oi._advance_conversation_save_generation(str(path))
    oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "messages": old_messages
    }


def test_deferred_save_read_only_replay_is_dropped_with_notice(tmp_path):
    """A deferred replay that cannot open its target fails forward, not on every release."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps({"messages": old_messages}), encoding="utf-8")
    oi.conversation_filename = name
    oi.messages = list(old_messages)
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = oi._deferred_conversation_save_key(str(path))
    oi._queue_deferred_conversation_save(
        str(path),
        name,
        [{"role": "user", "type": "message", "content": "new"}],
        completed=True,
        lifecycle=oi._conversation_lifecycle,
    )
    real_open = os.open

    def deny_target(target, *args, **kwargs):
        if os.fspath(target) == os.fspath(path):
            raise PermissionError("read-only target")
        return real_open(target, *args, **kwargs)

    with mock.patch.object(os, "open", side_effect=deny_target):
        oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "messages": old_messages
    }
    assert any(
        "Could not save the latest conversation turn" in call.args[0]
        for call in oi.display_message.call_args_list
    )


def test_foreign_export_reservation_saves_to_sibling_without_deferring(tmp_path):
    """A reservation this interpreter cannot release is not treated as its own export."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps({"messages": old_messages}), encoding="utf-8")
    oi.conversation_filename = name
    oi.messages = list(old_messages)
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )
    exporter = OpenInterpreter(conversation_history=True, offline=True)
    reservation = exporter._reserve_export_path(str(path))
    assert reservation is not None
    try:
        list(oi._streaming_chat(message="new", display=False))

        assert oi.conversation_filename != name
        assert getattr(oi, "_deferred_conversation_saves", {}) == {}
        assert json.loads(path.read_text(encoding="utf-8")) == {
            "messages": old_messages
        }
        saved = tmp_path / oi.conversation_filename
        assert saved.exists()
        assert json.loads(saved.read_text(encoding="utf-8")) == oi.messages
    finally:
        content = getattr(reservation, "content", None)
        if content is not None:
            exporter._release_owned_conversation_reservation(reservation, content)
        else:
            exporter._release_conversation_reservation(reservation)


def test_deferred_save_tracks_local_export_identity_for_absent_path(tmp_path):
    """A queued absent-path save adopts its own export inode and rejects a foreign replacement."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    notices = []
    oi.display_message = notices.append
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    oi.conversation_filename = name
    oi._conversation_file_identity = None
    reservation = oi._reserve_export_path(str(path))
    assert reservation is not None
    try:
        key = oi._deferred_conversation_save_key(str(path))
        oi._queue_deferred_conversation_save(
            str(path),
            name,
            [{"role": "user", "type": "message", "content": "turn"}],
            completed=True,
            lifecycle=oi._conversation_lifecycle,
        )
        assert oi._deferred_conversation_saves[key][6] is None

        staged = tmp_path / ".staged-local-export.tmp"
        staged.write_text(
            json.dumps(
                [{"role": "assistant", "type": "message", "content": "local export"}]
            ),
            encoding="utf-8",
        )
        staged_stat = staged.stat()
        local_identity = (staged_stat.st_dev, staged_stat.st_ino)
        os.replace(staged, path)
        oi._adopt_exported_conversation_identity(str(path), None, local_identity)
        assert oi._deferred_conversation_saves[key][6] == local_identity

        oi._release_conversation_reservation(reservation)
        foreign = [{"role": "assistant", "type": "message", "content": "foreign"}]
        staged_foreign = tmp_path / ".staged-foreign-export.tmp"
        staged_foreign.write_text(json.dumps(foreign), encoding="utf-8")
        os.replace(staged_foreign, path)

        oi._flush_deferred_conversation_save(key)

        assert key not in oi._deferred_conversation_saves
        assert json.loads(path.read_text(encoding="utf-8")) == foreign
        assert any("changed on disk" in notice for notice in notices)
    finally:
        oi._release_conversation_reservation(reservation)


def test_deferred_save_tracks_local_export_identity_after_reset_clears_active_path(
    tmp_path,
):
    """A queued absent-path snapshot adopts its local export inode even after reset."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    notices = []
    oi.display_message = notices.append
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    oi.conversation_filename = name
    oi._conversation_file_identity = None
    reservation = oi._reserve_export_path(str(path))
    assert reservation is not None
    try:
        key = oi._deferred_conversation_save_key(str(path))
        oi._queue_deferred_conversation_save(
            str(path),
            name,
            [{"role": "user", "type": "message", "content": "turn"}],
            completed=True,
            lifecycle=oi._conversation_lifecycle,
        )
        assert oi._deferred_conversation_saves[key][6] is None

        # A reset clears the live filename and identity while the export is
        # still publishing; queued snapshots must still adopt that export.
        oi.conversation_filename = None
        oi._conversation_file_identity = None
        assert oi._active_conversation_path() is None

        staged = tmp_path / ".staged-local-export.tmp"
        staged.write_text(
            json.dumps(
                [{"role": "assistant", "type": "message", "content": "local export"}]
            ),
            encoding="utf-8",
        )
        staged_stat = staged.stat()
        local_identity = (staged_stat.st_dev, staged_stat.st_ino)
        os.replace(staged, path)
        oi._adopt_exported_conversation_identity(str(path), None, local_identity)
        assert oi._deferred_conversation_saves[key][6] == local_identity

        oi._release_conversation_reservation(reservation)
        foreign = [{"role": "assistant", "type": "message", "content": "foreign"}]
        staged_foreign = tmp_path / ".staged-foreign-export.tmp"
        staged_foreign.write_text(json.dumps(foreign), encoding="utf-8")
        os.replace(staged_foreign, path)

        oi._flush_deferred_conversation_save(key)

        assert key not in oi._deferred_conversation_saves
        assert json.loads(path.read_text(encoding="utf-8")) == foreign
        assert any("changed on disk" in notice for notice in notices)
    finally:
        oi._release_conversation_reservation(reservation)


def test_deferred_autosave_replays_when_export_replaces_file(tmp_path):
    """A completed paused turn survives this interpreter's own replacing export."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    previous_messages = [
        {"role": "user", "type": "message", "content": "before"},
    ]
    path.write_text(json.dumps({"messages": previous_messages}), encoding="utf-8")
    oi.conversation_filename = name
    oi.messages = list(previous_messages)
    old_identity = oi._conversation_file_identity_at(str(path))
    oi._conversation_file_identity = old_identity
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )
    reservation = oi._reserve_export_path(str(path))
    assert reservation is not None
    key = oi._deferred_conversation_save_key(str(path))

    list(oi._streaming_chat(message="during export", display=False))
    assert key in oi._deferred_conversation_saves

    exported = [{"role": "assistant", "type": "message", "content": "exported"}]
    staged = tmp_path / ".staged-export.tmp"
    staged.write_text(json.dumps(exported), encoding="utf-8")
    staged_stat = staged.stat()
    new_identity = (staged_stat.st_dev, staged_stat.st_ino)
    os.replace(staged, path)
    oi._adopt_exported_conversation_identity(str(path), old_identity, new_identity)

    notices = []
    oi.display_message = notices.append
    assert oi._release_owned_conversation_reservation(
        reservation, reservation.content
    ) is True

    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages
    assert key not in oi._deferred_conversation_saves
    assert not any("changed on disk" in notice for notice in notices)


@pytest.mark.parametrize("completed", [True, False], ids=["completed", "partial"])
def test_other_lifecycle_cannot_overwrite_pending_completed_snapshot(
    tmp_path, completed
):
    """A successor conversation cannot replace another lifecycle's deferred turn."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_lifecycle = oi._conversation_lifecycle
    accepted = [{"role": "user", "type": "message", "content": "accepted"}]
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path), name, accepted, completed=True, lifecycle=old_lifecycle
    )
    oi._conversation_lifecycle = object()
    successor = [{"role": "user", "type": "message", "content": "successor"}]
    assert not oi._queue_deferred_conversation_save(
        str(path),
        name,
        successor,
        completed=completed,
        lifecycle=oi._conversation_lifecycle,
    )
    retained = oi._deferred_conversation_saves[key]
    assert retained[2] == accepted
    assert retained[4] is old_lifecycle


def test_successor_generation_does_not_supersede_other_lifecycle_snapshot(tmp_path):
    """A newer turn in another lifecycle must leave the deferred generation alone."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    accepted = [{"role": "user", "type": "message", "content": "accepted"}]
    key = oi._deferred_conversation_save_key(str(path))
    old_lifecycle = oi._conversation_lifecycle
    assert oi._queue_deferred_conversation_save(
        str(path), name, accepted, completed=True, lifecycle=old_lifecycle
    )
    oi._conversation_lifecycle = object()
    oi._advance_conversation_save_generation(str(path))
    assert oi._conversation_save_generation(key) == 0
    oi._flush_deferred_conversation_save(key)
    assert json.loads(path.read_text(encoding="utf-8")) == accepted


def test_successor_export_identity_does_not_rebind_older_snapshot(tmp_path):
    """A successor export cannot advance another lifecycle's deferred identity."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_identity = (11, 22)
    new_identity = (33, 44)
    oi._conversation_file_identity = old_identity
    old_lifecycle = oi._conversation_lifecycle
    accepted = [{"role": "user", "type": "message", "content": "accepted"}]
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path), name, accepted, completed=True, lifecycle=old_lifecycle
    )
    oi._conversation_lifecycle = object()
    oi._update_deferred_export_identity(
        None,
        str(path),
        new_identity,
        content_version=(5, 6, 7),
        previous_identity=old_identity,
        expected_lifecycle=oi._conversation_lifecycle,
    )
    retained = oi._deferred_conversation_saves[key]
    assert retained[6] == old_identity
    assert retained[8] is None


def test_streaming_successor_retarget_saves_sibling_without_losing_deferred_turn(
    tmp_path,
):
    """Retargeting a successor to an export-held path preserves the prior turn."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    target_name = "target__January_01_2025_12-00-00.json"
    target_path = tmp_path / target_name
    export_reservation = oi._reserve_export_path(str(target_path))
    assert export_reservation is not None
    old_lifecycle = oi._conversation_lifecycle
    accepted_messages = [
        {"role": "user", "type": "message", "content": "first"},
    ]
    key = oi._deferred_conversation_save_key(str(target_path))
    try:
        oi.conversation_filename = "initial__January_01_2025_12-00-00.json"
        oi._conversation_file_identity = None
        oi._respond_and_store = lambda: iter(
            [{"role": "assistant", "type": "message", "content": "from A"}]
        )
        stream_a = oi._streaming_chat(message="first", display=False)
        next(stream_a)
        oi.conversation_filename = target_name
        list(stream_a)
        retained = oi._deferred_conversation_saves[key]
        assert retained[2] == accepted_messages
        assert retained[4] is old_lifecycle

        oi.reset()
        oi._respond_and_store = lambda: iter(
            [{"role": "assistant", "type": "message", "content": "from B"}]
        )
        stream_b = oi._streaming_chat(message="second", display=False)
        next(stream_b)
        oi.conversation_filename = target_name
        list(stream_b)

        assert oi._deferred_conversation_saves[key][4] is old_lifecycle
        assert oi._deferred_conversation_saves[key][2] == accepted_messages
        assert not target_path.exists()
        assert oi.conversation_filename != target_name
        saved_b = json.loads(
            (tmp_path / oi.conversation_filename).read_text(encoding="utf-8")
        )
        assert saved_b[-1]["content"] == "second"
    finally:
        content = getattr(export_reservation, "content", None)
        if content is not None:
            oi._release_owned_conversation_reservation(
                export_reservation, content
            )
        else:
            oi._release_conversation_reservation(export_reservation)

    assert json.loads(target_path.read_text(encoding="utf-8")) == accepted_messages
    assert key not in oi._deferred_conversation_saves


def test_deferred_partial_overwrite_keeps_completed_checkpoint_after_reset(tmp_path):
    """A partial replacement must not discard the completed snapshot behind it."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    completed_messages = [
        {"role": "user", "type": "message", "content": "accepted question"},
        {"role": "assistant", "type": "message", "content": "accepted answer"},
    ]
    partial_messages = completed_messages + [
        {"role": "user", "type": "message", "content": "next question"},
        {"role": "assistant", "type": "message", "content": "partial reply"},
    ]
    older_messages = [{"role": "user", "type": "message", "content": "before"}]
    path.write_text(json.dumps(older_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi.messages = list(older_messages)
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    lifecycle = oi._conversation_lifecycle
    key = oi._deferred_conversation_save_key(str(path))
    oi._queue_deferred_conversation_save(
        str(path), name, completed_messages, completed=True, lifecycle=lifecycle
    )
    oi._queue_deferred_conversation_save(
        str(path), name, partial_messages, completed=False, lifecycle=lifecycle
    )
    oi._conversation_lifecycle = object()

    oi._flush_deferred_conversation_save(key)

    assert json.loads(path.read_text(encoding="utf-8")) == completed_messages
    assert key not in oi._deferred_conversation_saves


def test_deferred_partial_overwrite_preserves_changed_completed_checkpoint(
    tmp_path,
):
    """A replaced file moves the retained checkpoint to a sibling instead of losing it."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    notices = []
    oi.display_message = notices.append
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    completed_messages = [
        {"role": "user", "type": "message", "content": "accepted"},
    ]
    path.write_text(json.dumps(completed_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi.messages = list(completed_messages)
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    lifecycle = oi._conversation_lifecycle
    key = oi._deferred_conversation_save_key(str(path))
    oi._queue_deferred_conversation_save(
        str(path), name, completed_messages, completed=True, lifecycle=lifecycle
    )
    oi._queue_deferred_conversation_save(
        str(path), name, completed_messages + [{"role": "user", "content": "partial"}],
        completed=False, lifecycle=lifecycle
    )
    newer_export = [{"role": "user", "type": "message", "content": "exported"}]
    staged = tmp_path / ".staged-export.tmp"
    staged.write_text(json.dumps(newer_export), encoding="utf-8")
    os.replace(staged, path)
    oi._conversation_lifecycle = object()

    oi._flush_deferred_conversation_save(key)

    assert json.loads(path.read_text(encoding="utf-8")) == newer_export
    assert key not in oi._deferred_conversation_saves
    sibling = tmp_path / "chat__January_01_2025_12-00-00_2.json"
    assert json.loads(sibling.read_text(encoding="utf-8")) == completed_messages
    assert not any("changed on disk" in notice for notice in notices)


def test_promoted_checkpoint_keeps_version_after_failed_replay_and_retry(tmp_path):
    """A promoted checkpoint remains retryable after reservation acquisition fails."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    completed_messages = [
        {"role": "user", "type": "message", "content": "accepted"},
        {"role": "assistant", "type": "message", "content": "answer"},
    ]
    older_messages = [{"role": "user", "type": "message", "content": "before"}]
    path.write_text(json.dumps(older_messages), encoding="utf-8")
    expected_version = oi._conversation_file_version_at(str(path))
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    lifecycle = oi._conversation_lifecycle
    key = oi._deferred_conversation_save_key(str(path))
    oi._queue_deferred_conversation_save(
        str(path), name, completed_messages, completed=True, lifecycle=lifecycle
    )
    oi._queue_deferred_conversation_save(
        str(path),
        name,
        completed_messages + [{"role": "user", "type": "message", "content": "partial"}],
        completed=False,
        lifecycle=lifecycle,
    )
    oi._conversation_lifecycle = object()

    with mock.patch.object(oi, "_reserve_conversation_path", return_value=None):
        oi._flush_deferred_conversation_save(key)

    promoted = oi._deferred_conversation_saves[key]
    assert len(promoted) == 14
    assert promoted[7] is None
    assert promoted[8] == expected_version
    assert promoted[9] is False
    assert promoted[11] in (None, "")
    assert promoted[12] is False
    assert promoted[13] is None
    assert json.loads(path.read_text(encoding="utf-8")) == older_messages

    oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == completed_messages


def test_deferred_replay_rechecks_content_version_before_replacement(
    tmp_path, monkeypatch
):
    """A same-inode update during staging is not overwritten by deferred replay."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    notices = []
    oi.display_message = notices.append
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = oi._deferred_conversation_save_key(str(path))
    queued_messages = [{"role": "assistant", "type": "message", "content": "queued"}]
    oi._queue_deferred_conversation_save(
        str(path),
        name,
        queued_messages,
        completed=True,
        lifecycle=oi._conversation_lifecycle,
    )
    newer = [{"role": "assistant", "type": "message", "content": "newer"}]

    def update_in_place(*_args, **_kwargs):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(newer, handle)

    monkeypatch.setattr(
        "interpreter.core.core._preserve_conversation_permissions", update_in_place
    )
    oi._flush_deferred_conversation_save(key)

    assert json.loads(path.read_text(encoding="utf-8")) == newer
    assert key in oi._deferred_conversation_saves
    assert any("contents changed during save" in notice for notice in notices)

    oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == newer
    assert any("changed on disk" in notice for notice in notices)


def test_sibling_save_preserves_established_windows_dacl_before_dump(tmp_path):
    """A sibling diversion stages privately, then copies the established DACL."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "untitled__January_01_2025_12-00-00.json"
    original = tmp_path / name
    original.write_text(json.dumps({"messages": ["ours"]}), encoding="utf-8")
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    sentinel = tmp_path / (name + ".reserve")
    sentinel.write_text("", encoding="utf-8")
    events = []
    real_dump = json.dump

    def record_dacl(existing, temp):
        events.append(("windows_dacl", existing, temp))
        return False

    def record_restore(path, protected, baseline=None, handle=None):
        events.append(
            ("windows_restore", path, protected, os.path.exists(path), baseline)
        )

    def record_dump(value, handle, *args, **kwargs):
        events.append(("dump", None, None))
        return real_dump(value, handle, *args, **kwargs)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    def record_restrict(temp):
        events.append(("windows_restrict", temp))

    with mock.patch(
        "interpreter.core.core._copy_windows_export_dacl", side_effect=record_dacl
    ), mock.patch(
        "interpreter.core.core._restrict_windows_export_dacl",
        side_effect=record_restrict,
    ), mock.patch(
        "interpreter.core.core._restore_windows_export_dacl_inheritance",
        side_effect=record_restore,
    ), mock.patch(
        "interpreter.core.core.json.dump", side_effect=record_dump
    ), mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    assert oi.conversation_filename == "untitled__January_01_2025_12-00-00_2.json"
    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    assert json.loads(sibling.read_text(encoding="utf-8")) == oi.messages
    assert events[0][0] == "windows_restrict"
    assert events[1][0] == "dump"
    windows_events = [event for event in events if event[0] == "windows_dacl"]
    assert windows_events
    assert all(event[1] == str(original) for event in windows_events)
    assert events.index(windows_events[0]) > 1
    assert events[0][1] == windows_events[0][2]
    assert events[-1][:4] == ("windows_restore", str(sibling), False, True)


def test_renamed_transcript_sibling_skips_captured_windows_dacl(
    tmp_path, monkeypatch
):
    """A stale session's recovery sibling does not replay a possibly revoked DACL."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    if os.name == "nt":
        import subprocess

        subprocess.run(
            ["icacls", str(tmp_path), "/grant", "*S-1-5-32-546:(OI)(CI)(R)"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    name = "untitled__January_01_2025_12-00-00.json"
    original = tmp_path / name
    original.write_text(json.dumps({"messages": ["ours"]}), encoding="utf-8")
    captured_dacl = "O:BAG:SYD:PAI(A;;FA;;;OW)"
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot",
        lambda candidate: (
            captured_dacl
            if os.path.abspath(os.fspath(candidate)) == str(original)
            else ""
        ),
    )
    oi.conversation_filename = name
    assert oi._conversation_source_windows_dacl == captured_dacl
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    oi.messages = [{"role": "user", "type": "message", "content": "ours"}]
    moved = tmp_path / "renamed.json"
    os.replace(original, moved)
    events = []
    real_dump = json.dump

    def record_apply(snapshot, temp):
        events.append(("apply", snapshot, temp))

    def record_dump(value, handle, *args, **kwargs):
        events.append(("dump", None, os.fstat(handle.fileno()).st_ino))
        return real_dump(value, handle, *args, **kwargs)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    monkeypatch.setattr(
        "interpreter.core.core._apply_windows_export_dacl_snapshot",
        record_apply,
    )
    from interpreter.core import core as core_module

    real_restrict = core_module._restrict_windows_export_dacl

    def record_restrict(temp):
        real_restrict(temp)
        events.append(("restrict", None, os.stat(temp).st_ino))

    monkeypatch.setattr(
        "interpreter.core.core._restrict_windows_export_dacl",
        record_restrict,
    )
    with mock.patch(
        "interpreter.core.core.json.dump", side_effect=record_dump
    ), mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    assert sibling != moved
    assert json.loads(sibling.read_text(encoding="utf-8")) == oi.messages
    assert [event[0] for event in events] == ["restrict", "dump"]
    assert events[0][2] == events[1][2]
    if os.name == "nt":
        from interpreter.terminal_interface.magic_commands import (
            _windows_export_dacl_snapshot as real_dacl_snapshot,
        )

        sibling_dacl = real_dacl_snapshot(str(sibling))
        assert sibling_dacl == _windows_restricted_dacl_snapshot(tmp_path)
        assert "S-1-5-32-546" not in str(sibling_dacl)


def test_deferred_replay_after_reset_keeps_staged_owner_only_windows_dacl(
    tmp_path, monkeypatch
):
    """A detached replay after reset keeps the staged owner-only DACL."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    captured = "O:BAG:SYD:PAI(A;;FA;;;OW)"
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot",
        lambda candidate: (
            captured
            if os.path.abspath(os.fspath(candidate)) == str(path)
            else ""
        ),
    )
    lifecycle = oi._conversation_lifecycle
    oi.conversation_filename = path.name
    assert oi._conversation_source_windows_dacl == captured
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    messages = [{"role": "user", "type": "message", "content": "queued"}]
    oi.messages = messages
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        list(messages),
        completed=True,
        lifecycle=lifecycle,
    )
    assert oi._deferred_conversation_saves[key][10] == captured
    moved = tmp_path / "moved.json"
    os.replace(path, moved)
    # Simulate reset: revoke the live conversation and forget its live DACL.
    oi._conversation_lifecycle = object()
    oi._conversation_source_windows_dacl = None
    oi.conversation_filename = None
    events = []
    real_dump = json.dump

    restored = []

    def record_apply(snapshot, temp):
        events.append(("dacl", snapshot, temp))
        return False

    def record_restrict(temp):
        events.append(("restrict", None, temp))

    def record_restore(path, protected, baseline=None, handle=None):
        restored.append((path, protected, os.path.exists(path), baseline))

    def record_dump(value, handle, *args, **kwargs):
        events.append(("dump", None, os.fstat(handle.fileno()).st_ino))
        return real_dump(value, handle, *args, **kwargs)

    monkeypatch.setattr(
        "interpreter.core.core._apply_windows_export_dacl_snapshot",
        record_apply,
    )
    monkeypatch.setattr(
        "interpreter.core.core._restrict_windows_export_dacl",
        record_restrict,
    )
    monkeypatch.setattr(
        "interpreter.core.core._restore_windows_export_dacl_inheritance",
        record_restore,
    )
    with mock.patch("interpreter.core.core.json.dump", side_effect=record_dump):
        oi._flush_deferred_conversation_save(key)

    assert [event[0] for event in events] == ["restrict", "dump"]
    saved = list(tmp_path.glob("chat*.json"))
    assert len(saved) == 1
    assert restored == [(str(saved[0]), None, True, None)]
    assert json.loads(saved[0].read_text(encoding="utf-8")) == messages
    assert oi._conversation_source_windows_dacl is None


def test_deferred_replay_keeps_live_windows_dacl_untouched_when_detached(
    tmp_path, monkeypatch
):
    """A detached replay must not replace the active conversation's DACL."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot",
        lambda candidate: "queued-dacl",
    )
    lifecycle = oi._conversation_lifecycle
    oi.conversation_filename = path.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    messages = [{"role": "user", "type": "message", "content": "queued"}]
    oi.messages = messages
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        list(messages),
        completed=True,
        lifecycle=lifecycle,
    )
    oi._conversation_lifecycle = object()
    oi._conversation_source_windows_dacl = "live-dacl"
    monkeypatch.setattr(
        "interpreter.core.core._export_security_snapshot",
        lambda candidate: (("windows", "destination-dacl"),),
    )
    monkeypatch.setattr(
        "interpreter.core.core._copy_windows_export_dacl", mock.Mock()
    )
    oi._flush_deferred_conversation_save(key)

    assert json.loads(path.read_text(encoding="utf-8")) == messages
    assert oi._conversation_source_windows_dacl == "live-dacl"


def test_deferred_migration_preserves_checkpoint_windows_dacl(
    tmp_path, monkeypatch
):
    """Rename migration keeps the completed checkpoint's captured DACL."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    old_path = tmp_path / "old.json"
    new_path = tmp_path / "new.json"
    old_path.write_text(json.dumps([]), encoding="utf-8")
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot",
        lambda candidate: "queued-dacl",
    )
    lifecycle = oi._conversation_lifecycle
    completed = [{"role": "user", "type": "message", "content": "completed"}]
    partial = completed + [{"role": "assistant", "type": "message", "content": "partial"}]
    oi._queue_deferred_conversation_save(
        str(old_path), old_path.name, completed, completed=True, lifecycle=lifecycle
    )
    oi._queue_deferred_conversation_save(
        str(old_path), old_path.name, partial, completed=False, lifecycle=lifecycle
    )
    oi._migrate_deferred_conversation_save(
        str(old_path), str(new_path), new_path.name
    )

    migrated = oi._deferred_conversation_saves[
        oi._deferred_conversation_save_key(str(new_path))
    ]
    assert migrated[7][9] == "queued-dacl"
    assert migrated[10] == "queued-dacl"


def _windows_restricted_dacl_snapshot(tmp_path):
    from interpreter.terminal_interface.magic_commands import (
        _restrict_windows_export_dacl,
        _windows_export_dacl_snapshot,
    )

    reference = tmp_path / "restricted-policy.json"
    reference.write_text("[]", encoding="utf-8")
    _restrict_windows_export_dacl(str(reference))
    return _windows_export_dacl_snapshot(str(reference))


@pytest.mark.windows_ci
@pytest.mark.skipif(os.name != "nt", reason="Windows ACL APIs required")
def test_windows_renamed_transcript_sibling_does_not_reapply_captured_dacl(tmp_path):
    """A renamed Windows transcript sibling uses current directory policy, not stale cache."""
    import subprocess
    from interpreter.terminal_interface.magic_commands import (
        _windows_export_dacl_snapshot,
    )

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "untitled__January_01_2025_12-00-00.json"
    original = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "ours"}]
    original.write_text(json.dumps(old_messages), encoding="utf-8")
    username = os.environ.get("USERNAME")
    if not username:
        pytest.skip("USERNAME unavailable for Windows ACL test")
    subprocess.run(
        [
            "icacls",
            str(original),
            "/inheritance:r",
            "/grant:r",
            f"{username}:(F)",
            "*S-1-5-18:(F)",
            "*S-1-5-32-544:(F)",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    captured_dacl = _windows_export_dacl_snapshot(str(original))
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    oi.messages = list(old_messages)
    moved = tmp_path / "renamed.json"
    os.replace(original, moved)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    assert sibling != moved
    assert _windows_export_dacl_snapshot(str(sibling)) == (
        _windows_restricted_dacl_snapshot(tmp_path)
    )


@pytest.mark.windows_ci
@pytest.mark.skipif(os.name != "nt", reason="Windows ACL APIs required")
def test_windows_renamed_transcript_sibling_does_not_restore_revoked_grant(tmp_path):
    """A Windows sibling save does not restore a grant revoked after it was cached."""
    import subprocess
    from interpreter.terminal_interface.magic_commands import (
        _windows_export_dacl_snapshot,
    )

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "untitled__January_01_2025_12-00-00.json"
    original = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "ours"}]
    original.write_text(json.dumps(old_messages), encoding="utf-8")
    subprocess.run(
        ["icacls", str(original), "/grant:r", "*S-1-5-32-546:(R)"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    oi.messages = list(old_messages)
    subprocess.run(
        ["icacls", str(original), "/remove:g", "*S-1-5-32-546"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    moved = tmp_path / "renamed.json"
    os.replace(original, moved)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    assert sibling != moved
    assert _windows_export_dacl_snapshot(str(sibling)) == (
        _windows_restricted_dacl_snapshot(tmp_path)
    )


@pytest.mark.windows_ci
@pytest.mark.skipif(os.name != "nt", reason="Windows ACL APIs required")
def test_windows_revoked_grant_stays_removed_after_export_and_recovery(tmp_path):
    """An export followed by recovery does not restore a revoked Windows grant."""
    import subprocess
    from interpreter.terminal_interface import magic_commands
    from interpreter.terminal_interface.magic_commands import (
        _windows_export_dacl_snapshot,
    )

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "untitled__January_01_2025_12-00-00.json"
    original = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "ours"}]
    original.write_text(json.dumps(old_messages), encoding="utf-8")
    subprocess.run(
        ["icacls", str(original), "/grant:r", "*S-1-5-32-546:(R)"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    oi.conversation_filename = name
    oi.messages = list(old_messages)
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    subprocess.run(
        ["icacls", str(original), "/remove:g", "*S-1-5-32-546"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    magic_commands.handle_save_message(oi, str(original))
    assert json.loads(original.read_text(encoding="utf-8")) == old_messages
    moved = tmp_path / "renamed.json"
    os.replace(original, moved)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    assert sibling != moved
    assert _windows_export_dacl_snapshot(str(sibling)) == (
        _windows_restricted_dacl_snapshot(tmp_path)
    )


@pytest.mark.windows_ci
@pytest.mark.skipif(os.name != "nt", reason="Windows ACL APIs required")
def test_windows_renamed_transcript_sibling_is_owner_only_despite_parent_dacl(
    tmp_path,
):
    """A recovery sibling is owner-only even when its directory grants Everyone."""
    import subprocess
    from interpreter.terminal_interface.magic_commands import (
        _windows_export_dacl_snapshot,
    )

    share = tmp_path / "share"
    share.mkdir()
    subprocess.run(
        ["icacls", str(share), "/grant:r", "*S-1-1-0:(OI)(CI)(RX)"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(share)
    oi.display_message = lambda _message: None
    name = "untitled__January_01_2025_12-00-00.json"
    original = share / name
    old_messages = [{"role": "user", "type": "message", "content": "ours"}]
    original.write_text(json.dumps(old_messages), encoding="utf-8")
    assert "WD" in _windows_export_dacl_snapshot(str(original))
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    oi.messages = list(old_messages)
    moved = share / "renamed.json"
    os.replace(original, moved)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    sibling = share / oi.conversation_filename
    assert sibling.is_file()
    assert sibling != moved
    assert "WD" not in _windows_export_dacl_snapshot(str(sibling))
    fresh = share / "fresh.json"
    fresh.write_text("[]", encoding="utf-8")
    assert "WD" in _windows_export_dacl_snapshot(str(fresh))


@pytest.mark.windows_ci
@pytest.mark.skipif(os.name != "nt", reason="Windows ACL APIs required")
def test_windows_interrupted_streaming_save_tracks_parent_dacl_changes(tmp_path):
    """An interrupted streaming save restores inheritance before adopting it."""
    import subprocess
    from interpreter.terminal_interface.magic_commands import (
        _windows_export_dacl_snapshot,
    )

    share = tmp_path / "share"
    share.mkdir()
    subprocess.run(
        ["icacls", str(share), "/grant:r", "*S-1-1-0:(OI)(CI)(RX)"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(share)
    oi.display_message = lambda _message: None
    name = "untitled__January_01_2025_12-00-00.json"
    path = share / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    assert "WD" in _windows_export_dacl_snapshot(str(path))
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = list(old_messages)
    real_replace = os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "first"}

    with mock.patch("interpreter.core.core.respond", fake_respond), mock.patch(
        "interpreter.core.core.os.replace", side_effect=replace_then_interrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            list(oi._streaming_chat(message="hi", display=False))

    def second_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "second"}

    with mock.patch("interpreter.core.core.respond", second_respond):
        list(oi._streaming_chat(message="again", display=False))
    saved = share / oi.conversation_filename
    assert saved.is_file()
    subprocess.run(
        ["icacls", str(share), "/remove:g", "*S-1-1-0"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "WD" not in _windows_export_dacl_snapshot(str(saved))


@pytest.mark.windows_ci
@pytest.mark.skipif(os.name != "nt", reason="Windows ACL APIs required")
def test_windows_interrupted_deferred_save_tracks_parent_dacl_changes(tmp_path):
    """Interrupted deferred-save reconciliation restores inherited DACL rights."""
    import subprocess
    from interpreter.terminal_interface.magic_commands import (
        _windows_export_dacl_snapshot,
    )

    share = tmp_path / "share"
    share.mkdir()
    subprocess.run(
        ["icacls", str(share), "/grant:r", "*S-1-1-0:(OI)(CI)(RX)"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(share)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    path = share / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    assert "WD" in _windows_export_dacl_snapshot(str(path))
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = [{"role": "user", "type": "message", "content": "queued"}]
    key = _queue_deferred_save(oi, path, completed=True)
    real_replace = os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    with mock.patch(
        "interpreter.core.core.os.replace", side_effect=replace_then_interrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            oi._flush_deferred_conversation_save(key)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "ordinary"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="again", display=False))
    saved = share / oi.conversation_filename
    assert saved.is_file()
    subprocess.run(
        ["icacls", str(share), "/remove:g", "*S-1-1-0"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "WD" not in _windows_export_dacl_snapshot(str(saved))


def test_nested_relative_history_path_survives_chdir_after_save(tmp_path, monkeypatch):
    """A nested save under a relative history base pins its committed directory."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    (first / "nested").mkdir(parents=True)
    (second / "nested").mkdir(parents=True)
    monkeypatch.chdir(first)
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = "."
    oi.conversation_filename = os.path.join("nested", "chat.json")
    oi.display_message = lambda _message: None
    oi.messages = [{"role": "user", "type": "message", "content": "before"}]
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "first reply"}]
    )

    list(oi._streaming_chat(message="first", display=False))
    saved = first / "nested" / "chat.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == oi.messages
    assert oi.conversation_history_path == str(first / "nested")
    assert oi.conversation_filename == "chat.json"

    monkeypatch.chdir(second)
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "second reply"}]
    )
    list(oi._streaming_chat(message="second", display=False))

    assert json.loads(saved.read_text(encoding="utf-8")) == oi.messages
    assert not (second / "nested" / "chat.json").exists()
    assert oi.conversation_history_path == str(first / "nested")
    assert oi.conversation_filename == "chat.json"


def _queue_deferred_save(oi, path, *, completed=True):
    key = oi._deferred_conversation_save_key(str(path))
    oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        list(oi.messages),
        completed=completed,
        lifecycle=getattr(oi, "_conversation_lifecycle", None),
    )
    return key


def test_deferred_replay_rejects_in_place_update_after_local_export(tmp_path):
    """Replay cannot overwrite a same-inode update made after a local export."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    notices = []
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    oi.conversation_filename = name
    oi._conversation_file_identity = None
    reservation = oi._reserve_export_path(str(path))
    assert reservation is not None
    try:
        key = oi._deferred_conversation_save_key(str(path))
        oi._queue_deferred_conversation_save(
            str(path),
            name,
            [{"role": "user", "type": "message", "content": "queued turn"}],
            completed=True,
            lifecycle=oi._conversation_lifecycle,
        )
        exported = [{"role": "assistant", "type": "message", "content": "export"}]
        staged = tmp_path / ".staged-local-export.tmp"
        staged.write_text(json.dumps(exported), encoding="utf-8")
        staged_stat = staged.stat()
        local_identity = (staged_stat.st_dev, staged_stat.st_ino)
        os.replace(staged, path)
        oi._adopt_exported_conversation_identity(str(path), None, local_identity)

        newer = [{"role": "assistant", "type": "message", "content": "newer"}]
        with open(path, "w", encoding="utf-8") as file:
            json.dump(newer, file)
        assert oi._conversation_file_identity_at(str(path)) == local_identity

        oi.display_message = notices.append
        oi._release_owned_conversation_reservation(reservation, reservation.content)
    finally:
        if path.exists() and reservation is not None:
            oi._release_conversation_reservation(reservation)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == newer
    assert any("changed on disk" in notice for notice in notices)


def test_deferred_replay_rejects_in_place_update_on_existing_transcript(tmp_path):
    """Replay rejects an existing transcript whose contents changed in place."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    notices = []
    oi.display_message = notices.append
    path = tmp_path / "chat__2025.json"
    older = [{"role": "user", "type": "message", "content": "older"}]
    path.write_text(json.dumps(older), encoding="utf-8")
    oi.conversation_filename = path.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = _queue_deferred_save(oi, path)
    assert key in oi._deferred_conversation_saves

    newer = [{"role": "assistant", "type": "message", "content": "newer in place"}]
    with open(path, "w", encoding="utf-8") as file:
        json.dump(newer, file)
    oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == newer
    assert any("changed on disk" in notice for notice in notices)


def test_deferred_export_identity_adopts_checkpoint_content_version(tmp_path):
    """A completed checkpoint receives the exported inode and content version."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    export_path = tmp_path / "chat.json"
    export_path.write_text(json.dumps([]), encoding="utf-8")
    key = oi._deferred_conversation_save_key(str(export_path))
    checkpoint = (
        str(export_path),
        export_path.name,
        [{"role": "user", "type": "message", "content": "completed"}],
        True,
        None,
        1,
        None,
        "old-version",
    )
    pending = {
        key: (
            str(export_path),
            export_path.name,
            [{"role": "assistant", "type": "message", "content": "partial"}],
            True,
            None,
            1,
            None,
            checkpoint,
            "queued-version",
        )
    }
    oi._deferred_conversation_saves = pending

    identity = oi._conversation_file_identity_at(str(export_path))
    version = oi._conversation_file_version_at(str(export_path))
    oi._update_deferred_export_identity(None, str(export_path), identity)

    item = pending[key]
    assert item[6] == identity
    assert item[8] == version
    assert item[7][6] == identity
    assert item[7][7] == version


def test_export_adoption_refreshes_cached_security_policy(tmp_path, monkeypatch):
    """Export adoption stores the published inode's DACL and labels with its identity."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = name
    old_identity = oi._conversation_file_identity_at(str(path))
    oi._conversation_file_identity = old_identity
    oi._conversation_source_windows_dacl = "revoked-grant"
    oi._conversation_source_windows_label = "old-label"
    oi._conversation_source_selinux_label = b"old-selinux"
    staged = tmp_path / ".staged-export.tmp"
    staged.write_text(
        json.dumps([{"role": "assistant", "type": "message", "content": "exported"}]),
        encoding="utf-8",
    )
    staged_stat = staged.stat()
    new_identity = (staged_stat.st_dev, staged_stat.st_ino)
    os.replace(staged, path)
    captured_paths = []

    def capture_policy(candidate):
        captured_paths.append(candidate)
        return (False, "fresh-dacl", "fresh-label", b"fresh-selinux", False)

    monkeypatch.setattr(
        "interpreter.core.core._capture_conversation_security_policy", capture_policy
    )

    oi._adopt_exported_conversation_identity(str(path), old_identity, new_identity)

    assert captured_paths == [str(path)]
    assert oi._conversation_file_identity == new_identity
    assert oi._conversation_source_windows_dacl == "fresh-dacl"
    assert oi._conversation_source_windows_label == "fresh-label"
    assert oi._conversation_source_selinux_label == b"fresh-selinux"
    assert oi._conversation_source_windows_policy_unknown is False


def test_case_only_rename_excludes_its_own_completed_deferred_snapshot(tmp_path):
    """A case-only alias ignores the source's own completed queued turn."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    old_path = tmp_path / "Topic__2025.json"
    new_path = tmp_path / "topic__2025.json"
    old_path.write_text(json.dumps([]), encoding="utf-8")
    oi._deferred_conversation_save_key = (
        lambda path: os.path.abspath(path).casefold()
    )
    key = oi._deferred_conversation_save_key(str(old_path))
    messages = [{"role": "user", "type": "message", "content": "queued"}]
    oi._deferred_conversation_saves = {
        key: (str(old_path), old_path.name, messages, True)
    }

    assert not oi._deferred_conversation_save_has_completed(
        str(new_path), exclude_path=str(old_path)
    )
    oi._deferred_conversation_saves[key] = (
        str(new_path),
        new_path.name,
        messages,
        True,
    )
    assert oi._deferred_conversation_save_has_completed(
        str(new_path), exclude_path=str(old_path)
    )


@pytest.mark.skipif(os.name == "nt", reason="POSIX umask semantics required")
def test_default_history_directory_is_private_under_group_writable_umask(
    tmp_path, monkeypatch
):
    """The user-owned default history directory is tightened to 0700 before saving."""
    import interpreter.core.core as core_module

    default_directory = tmp_path / "conversations"
    real_get_storage_path = core_module.get_storage_path

    def storage_path(name):
        if name == "conversations":
            return str(default_directory)
        return real_get_storage_path(name)

    monkeypatch.setattr(core_module, "get_storage_path", storage_path)
    previous_umask = os.umask(0o0002)
    try:
        default_directory.mkdir(mode=0o777)
        assert stat.S_IMODE(default_directory.stat().st_mode) == 0o775
        oi = OpenInterpreter(conversation_history=True, offline=True)
        oi.conversation_history_path = str(default_directory)
        oi.display_message = lambda _message: None
        oi.messages = []

        def fake_respond(_interpreter, stream_owner=None):
            yield {"role": "assistant", "type": "message", "content": "new"}

        with mock.patch("interpreter.core.core.respond", fake_respond):
            list(oi._streaming_chat(message="hi", display=False))
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(default_directory.stat().st_mode) == 0o700
    assert list(default_directory.glob("*.json"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX umask semantics required")
def test_default_history_directory_ignores_failed_tightening_chmod(
    tmp_path, monkeypatch
):
    """A rejected chmod leaves a protected sticky default directory usable."""
    import interpreter.core.core as core_module

    default_directory = tmp_path / "conversations"
    default_directory.mkdir()
    os.chmod(default_directory, 0o1777)
    real_get_storage_path = core_module.get_storage_path

    def storage_path(name):
        if name == "conversations":
            return str(default_directory)
        return real_get_storage_path(name)

    monkeypatch.setattr(core_module, "get_storage_path", storage_path)
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(default_directory)

    with mock.patch.object(
        core_module.os, "chmod", side_effect=OSError("denied")
    ):
        oi._prepare_conversation_history_directory()

    assert stat.S_IMODE(default_directory.stat().st_mode) == 0o1777


def test_deferred_export_identity_uses_captured_content_version(tmp_path):
    """Adoption records the caller's staged version rather than rereading the destination."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    export_path = tmp_path / "chat.json"
    export_path.write_text(json.dumps([]), encoding="utf-8")
    key = oi._deferred_conversation_save_key(str(export_path))
    checkpoint = (
        str(export_path),
        export_path.name,
        [{"role": "user", "type": "message", "content": "completed"}],
        True,
        None,
        1,
        None,
        "old-version",
    )
    pending = {
        key: (
            str(export_path),
            export_path.name,
            [{"role": "assistant", "type": "message", "content": "partial"}],
            True,
            None,
            1,
            None,
            checkpoint,
            "queued-version",
        )
    }
    oi._deferred_conversation_saves = pending
    identity = oi._conversation_file_identity_at(str(export_path))
    captured_version = ("staged", 1, "digest")

    oi._adopt_exported_conversation_identity(
        str(export_path), None, identity, captured_version
    )

    item = pending[key]
    assert item[6] == identity
    assert item[8] == captured_version
    assert item[7][6] == identity
    assert item[7][7] == captured_version


def test_export_adoption_requires_captured_conversation_lifecycle(tmp_path):
    """An export snapshot cannot adopt identity after reset replaces the conversation."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = name
    old_identity = oi._conversation_file_identity_at(str(path))
    oi._conversation_file_identity = old_identity
    lifecycle = oi._conversation_lifecycle
    staged = tmp_path / ".staged-export.tmp"
    staged.write_text(
        json.dumps([{"role": "assistant", "type": "message", "content": "exported"}]),
        encoding="utf-8",
    )
    staged_stat = staged.stat()
    new_identity = (staged_stat.st_dev, staged_stat.st_ino)
    os.replace(staged, path)
    oi._conversation_lifecycle = object()

    oi._adopt_exported_conversation_identity(
        str(path), old_identity, new_identity, expected_lifecycle=lifecycle
    )

    assert oi._conversation_file_identity == old_identity


def test_export_adoption_updates_identity_for_captured_lifecycle(tmp_path):
    """A matching lifecycle still advances the active conversation file identity."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = name
    old_identity = oi._conversation_file_identity_at(str(path))
    oi._conversation_file_identity = old_identity
    staged = tmp_path / ".staged-export.tmp"
    staged.write_text(
        json.dumps([{"role": "assistant", "type": "message", "content": "exported"}]),
        encoding="utf-8",
    )
    staged_stat = staged.stat()
    new_identity = (staged_stat.st_dev, staged_stat.st_ino)
    os.replace(staged, path)

    oi._adopt_exported_conversation_identity(
        str(path),
        old_identity,
        new_identity,
        expected_lifecycle=oi._conversation_lifecycle,
    )

    assert oi._conversation_file_identity == new_identity


def test_conversation_file_version_tolerates_unreadable_contents(
    tmp_path, monkeypatch
):
    """An unreadable existing file still yields stat identity without a digest."""
    path = tmp_path / "chat.json"
    path.write_text("[]", encoding="utf-8")
    expected_stat = path.stat()

    def deny_open(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr("builtins.open", deny_open)
    version = OpenInterpreter._conversation_file_version_at(str(path))

    assert version == (
        expected_stat.st_size,
        getattr(expected_stat, "st_mtime_ns", None),
        None,
    )


def test_deferred_migration_preserves_checkpoint_content_version(tmp_path):
    """Rename migration keeps the completed checkpoint's captured version."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    old_path = tmp_path / "old.json"
    new_path = tmp_path / "new.json"
    lifecycle = oi._conversation_lifecycle
    completed = [{"role": "user", "type": "message", "content": "completed"}]
    partial = completed + [{"role": "assistant", "type": "message", "content": "partial"}]
    oi._queue_deferred_conversation_save(
        str(old_path), old_path.name, completed, completed=True, lifecycle=lifecycle
    )
    oi._queue_deferred_conversation_save(
        str(old_path), old_path.name, partial, completed=False, lifecycle=lifecycle
    )
    old_key = oi._deferred_conversation_save_key(str(old_path))

    oi._migrate_deferred_conversation_save(
        str(old_path), str(new_path), new_path.name
    )

    new_key = oi._deferred_conversation_save_key(str(new_path))
    migrated = oi._deferred_conversation_saves[new_key]
    old_checkpoint = oi._deferred_conversation_saves.get(old_key)
    assert old_checkpoint is None
    assert migrated[7] is not None
    assert len(migrated[7]) == 13
    assert migrated[7][6] is None
    assert migrated[7][7] == migrated[8]
    assert migrated[7][8] is False
    assert migrated[7][9] is None
    assert migrated[7][10] in (None, "")
    assert migrated[7][11] is False
    assert migrated[7][12] is None
    assert migrated[9] is False
    assert migrated[10] is None
    assert migrated[11] in (None, "")
    assert migrated[12] is False
    assert migrated[13] is None


def test_deferred_flush_reconciles_interrupt_after_replace(tmp_path):
    """Ctrl-C after os.replace adopts selectors and retires the queued snapshot."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat__2025.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi.display_message = mock.Mock()
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = _queue_deferred_save(oi, path)
    real_replace = os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    with mock.patch("interpreter.core.core.os.replace", replace_then_interrupt):
        with pytest.raises(KeyboardInterrupt):
            oi._flush_deferred_conversation_save(key)

    assert oi.conversation_filename == path.name
    assert oi._conversation_file_identity == (
        path.stat().st_dev,
        path.stat().st_ino,
    )
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages
    assert key not in oi._deferred_conversation_saves
    newer_export = [{"role": "user", "type": "message", "content": "newer export"}]
    path.write_text(json.dumps(newer_export), encoding="utf-8")
    oi._flush_deferred_conversation_save(key)
    assert json.loads(path.read_text(encoding="utf-8")) == newer_export
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob("*.reserve"))


def test_deferred_flush_discards_stale_lifecycle_and_path(tmp_path):
    """Partial deferred snapshots are dropped when their lifecycle or path changed."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat__2025.json"
    saved = [{"role": "assistant", "type": "message", "content": "saved"}]
    path.write_text(json.dumps(saved), encoding="utf-8")
    original_inode = path.stat().st_ino
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "pending"}]

    oi._conversation_lifecycle = object()
    key = _queue_deferred_save(oi, path, completed=False)
    oi._conversation_lifecycle = object()
    oi._flush_deferred_conversation_save(key)
    assert not oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == saved
    assert path.stat().st_ino == original_inode

    oi._conversation_lifecycle = object()
    key = _queue_deferred_save(oi, path, completed=False)
    oi.conversation_filename = "other.json"
    oi._flush_deferred_conversation_save(key)
    assert not oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == saved
    assert path.stat().st_ino == original_inode


def test_deferred_flush_consumes_completed_checkpoint_after_lifecycle_change(tmp_path):
    """A completed deferred checkpoint still writes to its captured path."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat__2025.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    queued = [{"role": "assistant", "type": "message", "content": "checkpoint"}]
    oi.messages = queued

    oi._conversation_lifecycle = object()
    key = _queue_deferred_save(oi, path, completed=True)
    oi._conversation_lifecycle = object()
    oi._flush_deferred_conversation_save(key)

    assert not oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == queued


def test_deferred_flush_discards_untraversable_and_symlink_destinations(tmp_path):
    """Deferred replay drops destinations whose parent or final path is unsafe."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat__2025.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.display_message = mock.Mock()

    key = _queue_deferred_save(oi, path)
    with mock.patch(
        "interpreter.core.core.require_traversable_directory",
        side_effect=OSError("denied"),
    ):
        oi._flush_deferred_conversation_save(key)
    assert not oi._deferred_conversation_saves
    assert any("Could not save" in call.args[0] for call in oi.display_message.call_args_list)

    target = tmp_path / "target.json"
    target.write_text(json.dumps([]), encoding="utf-8")
    link = tmp_path / "link.json"
    probe = tmp_path / "probe-link.json"
    try:
        probe.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")
    else:
        probe.unlink()
    link.symlink_to(target)
    oi.conversation_filename = link.name
    key = _queue_deferred_save(oi, link)
    oi._flush_deferred_conversation_save(key)
    assert not oi._deferred_conversation_saves
    assert any("became a symlink" in call.args[0] for call in oi.display_message.call_args_list)


def test_deferred_flush_treats_missing_established_file_as_conflict(tmp_path):
    """A vanished established conversation is not silently recreated by replay."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat__2025.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.display_message = mock.Mock()
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = _queue_deferred_save(oi, path)
    path.unlink()

    oi._flush_deferred_conversation_save(key)

    assert not oi._deferred_conversation_saves
    assert not path.exists()
    assert any(
        "changed on disk" in call.args[0]
        for call in oi.display_message.call_args_list
    )


def test_deferred_flush_rejects_foreign_file_when_expected_absent(tmp_path):
    """A queued snapshot for an absent path does not overwrite a foreign publication."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    oi.conversation_filename = path.name
    oi._conversation_file_identity = None
    key = _queue_deferred_save(oi, path)
    foreign = [{"role": "assistant", "type": "message", "content": "foreign"}]
    path.write_text(json.dumps(foreign), encoding="utf-8")

    oi._flush_deferred_conversation_save(key)

    assert not oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == foreign
    assert any(
        "changed on disk" in call.args[0]
        for call in oi.display_message.call_args_list
    )


def test_unrelated_export_does_not_bind_active_path_deferred_snapshot(tmp_path):
    """Exporting another path updates its own deferred saves, not the active path's."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.messages = [{"role": "user", "type": "message", "content": "turn"}]
    active_path = tmp_path / "active.json"
    export_path = tmp_path / "export.json"
    oi.conversation_filename = active_path.name
    oi._conversation_file_identity = None

    active_key = _queue_deferred_save(oi, active_path)
    export_key = _queue_deferred_save(oi, export_path)
    export_path.write_text(json.dumps([]), encoding="utf-8")
    export_identity = oi._conversation_file_identity_at(str(export_path))

    oi._adopt_exported_conversation_identity(
        str(export_path), None, export_identity
    )

    assert oi._deferred_conversation_saves[export_key][6] == export_identity
    assert oi._deferred_conversation_saves[active_key][6] is None


def test_conversation_generation_helpers_handle_absent_maps_and_discard():
    """Generation helpers tolerate missing maps and discard clears both maps."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi._discard_deferred_conversation_save("missing")
    assert oi._conversation_save_generation("missing") == 0

    key = oi._deferred_conversation_save_key("key")
    oi._deferred_conversation_saves = {key: ("payload",)}
    oi._advance_conversation_save_generation("key")
    assert oi._conversation_save_generation(key) == 1
    oi._discard_deferred_conversation_save(key)
    assert key not in oi._deferred_conversation_saves
    assert oi._conversation_save_generation(key) == 0


def test_response_message_is_current_checks_tail_then_scans():
    """Identity checks accept the tail immediately and older stored objects on scan."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    assert oi._response_message_is_current(None) is False
    first = {"role": "assistant", "type": "message", "content": "first"}
    second = {"role": "assistant", "type": "message", "content": "second"}
    oi.messages = [first, second]
    assert oi._response_message_is_current(second) is True
    assert oi._response_message_is_current(first) is True
    assert oi._response_message_is_current({"content": "copy"}) is False


def test_conversation_title_heading_handles_empty_fenced_and_plain_lines():
    """Model-heading extraction returns empty for a blank fenced reply."""
    from interpreter.core.core import _conversation_title_model_heading

    assert _conversation_title_model_heading("```\n\n```") == ""
    assert _conversation_title_model_heading("```\n\nMy title\n```") == "My title"
    assert _conversation_title_model_heading("  plain title  ") == "plain title"


def test_reservation_purpose_and_local_export_helpers_validate_metadata(tmp_path):
    """Reservation metadata helpers reject missing, invalid, and malformed bytes."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    path = tmp_path / "chat.json"
    reservation = oi._conversation_reservation_path(str(path))
    oi._reservation_file_content = lambda _path: None
    assert oi._reservation_purpose_at(str(path)) is None
    assert oi._export_reservation_is_local(str(path)) is False

    oi._reservation_file_content = lambda _path: b"\xff"
    assert oi._reservation_purpose_at(str(path)) is None
    assert oi._export_reservation_is_local(str(path)) is False

    oi._reservation_file_content = lambda _path: b"{broken"
    assert oi._reservation_purpose_at(str(path)) is None
    assert oi._export_reservation_is_local(str(path)) is False

    oi._reservation_file_content = lambda _path: b"[]"
    assert oi._reservation_purpose_at(str(path)) is None
    assert oi._export_reservation_is_local(str(path)) is False

    oi._reservation_file_content = lambda _path: b"null"
    assert oi._reservation_purpose_at(str(path)) is None
    assert oi._export_reservation_is_local(str(path)) is False

    import json as json_module

    oi._reservation_file_content = lambda _path: json_module.dumps(
        {"purpose": "export", "owner_id": oi._conversation_writer_id}
    ).encode()
    assert oi._reservation_purpose_at(str(path)) == "export"
    assert oi._export_reservation_is_local(str(path)) is True
    assert reservation.endswith(".reserve")


def test_deferred_flush_early_returns_for_missing_none_and_owned(tmp_path):
    """Deferred replay ignores absent, cleared, and owned snapshots."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([]))
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = path.name
    oi._flush_deferred_conversation_save("missing-key")

    key = _queue_deferred_save(oi, path)
    oi._deferred_conversation_saves[key] = None
    oi._flush_deferred_conversation_save(key)

    oi._deferred_conversation_saves[key] = (
        str(path),
        path.name,
        list(oi.messages),
        True,
        getattr(oi, "_conversation_lifecycle", None),
        0,
    )
    oi._conversation_owner = object()
    oi._flush_deferred_conversation_save(key)
    assert key in oi._deferred_conversation_saves


def test_reservation_content_helper_and_generation_initialization():
    """Reservation content helpers accept None/content, and generation maps initialize lazily."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    assert oi._reservation_content_after_acquire(None) is None
    holder = SimpleNamespace(content="owned-bytes")
    assert oi._reservation_content_after_acquire(holder) == "owned-bytes"

    key = oi._deferred_conversation_save_key("virtual")
    oi._deferred_conversation_saves = {key: ("payload",)}
    oi._conversation_save_generations = None
    oi._advance_conversation_save_generation("virtual")
    assert oi._conversation_save_generation(key) == 1


def test_conversation_title_llm_handles_system_exit_and_keyboard_interrupt():
    """Title generation disables the loaded model on exit and propagates Ctrl-C."""
    oi = OpenInterpreter(conversation_history=True, offline=True)

    def exit_run(_messages):
        raise SystemExit(1)

    oi.llm = SimpleNamespace(run=exit_run, _is_loaded=True)
    assert oi._run_llm_for_conversation_title_slug("user: hi") == ""
    assert oi.llm._is_loaded is False

    def interrupt_run(_messages):
        raise KeyboardInterrupt

    oi.llm = SimpleNamespace(run=interrupt_run, _is_loaded=True)
    with pytest.raises(KeyboardInterrupt):
        oi._run_llm_for_conversation_title_slug("user: hi")


def test_manual_rename_retries_interrupted_cleanup_and_preserves_successor(tmp_path):
    """Ctrl-C after destination unlink retries with ownership and keeps a new sentinel."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    original = tmp_path / "untitled__January_01_2025_12-00-00.json"
    original.write_text(json.dumps({"messages": []}), encoding="utf-8")
    oi.conversation_filename = original.name
    oi.display_message = lambda _message: None

    real_release = oi._release_conversation_reservation
    calls = {"n": 0}
    replacement_sentinel = {}

    def release_destination_then_raise(path):
        calls["n"] += 1
        if calls["n"] == 2:
            real_release(path)
            Path(path).write_text("new writer", encoding="utf-8")
            replacement_sentinel["path"] = Path(path)
            raise KeyboardInterrupt
        return real_release(path)

    with mock.patch.object(
        oi,
        "_release_conversation_reservation",
        side_effect=release_destination_then_raise,
    ):
        with pytest.raises(KeyboardInterrupt) as exc_info:
            oi.rename_conversation_file_from_llm_title(manual_title="Cleanup Title")

    renamed = tmp_path / oi.conversation_filename
    assert renamed.is_file()
    assert not original.exists()
    assert exc_info.value.rename_committed is True
    assert replacement_sentinel["path"].read_text(encoding="utf-8") == "new writer"
    assert list(tmp_path.glob("*.reserve")) == [replacement_sentinel["path"]]


def test_release_reservation_helpers_handle_missing_ownership_and_deferred_flush(tmp_path):
    """Reservation helpers reject missing or foreign sentinels and notify deferred saves."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    sentinel = tmp_path / "conversation.reserve"
    sentinel.write_bytes(b"owner")

    assert oi._release_conversation_reservation(None) is None
    assert oi._reservation_content_after_acquire(None) is None
    assert oi._reservation_content_after_acquire(SimpleNamespace(content=b"token")) == b"token"
    assert oi._reservation_content_after_acquire(str(sentinel)) == b"owner"
    assert oi._reservation_file_content(tmp_path / "missing") is None
    assert oi._release_owned_conversation_reservation(None, b"owner") is False
    assert oi._release_owned_conversation_reservation(str(sentinel), None) is False
    assert oi._release_owned_conversation_reservation(str(sentinel), b"other") is False

    with mock.patch.object(
        oi, "_release_conversation_reservation", return_value=OSError("busy")
    ):
        assert oi._release_owned_conversation_reservation(str(sentinel), b"owner") is False

    flushed = []
    oi._deferred_conversation_saves = {"pending": object()}
    with mock.patch.object(
        oi, "_release_conversation_reservation", return_value=None
    ), mock.patch.object(
        oi,
        "_flush_deferred_conversation_saves",
        side_effect=lambda **kwargs: flushed.append(kwargs),
    ):
        assert oi._release_owned_conversation_reservation(str(sentinel), b"owner") is True
    assert flushed == [{"reservation_released": True, "released_path": None}]
    oi._deferred_conversation_saves = None


def test_owned_reservation_release_retries_after_keyboard_interrupt(tmp_path):
    """An interrupted owned release retries then propagates the interrupt."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    sentinel = tmp_path / "conversation.reserve"
    sentinel.write_bytes(b"owner")
    real_release = oi._release_conversation_reservation
    calls = []

    def release_then_interrupt(path):
        calls.append(path)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real_release(path)

    with mock.patch.object(
        oi,
        "_release_conversation_reservation",
        side_effect=release_then_interrupt,
    ):
        with pytest.raises(KeyboardInterrupt):
            oi._release_owned_conversation_reservation_retrying(
                str(sentinel), b"owner"
            )

    assert calls == [str(sentinel), str(sentinel)]
    assert not sentinel.exists()


def test_owned_reservation_release_preserves_successor_after_interrupt(tmp_path):
    """A retry after an interrupted unlink never removes a successor's sentinel."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    sentinel = tmp_path / "conversation.reserve"
    sentinel.write_bytes(b"owner")
    real_release = oi._release_conversation_reservation
    calls = []

    def replace_then_interrupt(path):
        calls.append(path)
        real_release(path)
        sentinel.write_bytes(b"successor")
        raise KeyboardInterrupt

    with mock.patch.object(
        oi,
        "_release_conversation_reservation",
        side_effect=replace_then_interrupt,
    ):
        with pytest.raises(KeyboardInterrupt):
            oi._release_owned_conversation_reservation_retrying(
                str(sentinel), b"owner"
            )

    assert calls == [str(sentinel)]
    assert sentinel.read_bytes() == b"successor"


def test_release_rename_reservation_handles_legacy_errors_and_double_interrupt(tmp_path):
    """Rename sentinel cleanup distinguishes legacy errors from owned retries and interrupts."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    legacy = tmp_path / "legacy.reserve"
    legacy.write_bytes(b"legacy")
    assert oi._release_rename_reservation(None) == (None, None)

    with mock.patch.object(
        oi, "_release_conversation_reservation", return_value=None
    ):
        assert oi._release_rename_reservation(str(legacy)) == (None, None)
    error = OSError("legacy cleanup failed")
    with mock.patch.object(
        oi, "_release_conversation_reservation", return_value=error
    ):
        assert oi._release_rename_reservation(str(legacy)) == (error, None)

    owned = SimpleNamespace(content=b"owned")
    with mock.patch.object(
        oi,
        "_release_owned_conversation_reservation",
        side_effect=[KeyboardInterrupt, KeyboardInterrupt],
    ), mock.patch.object(
        oi, "_reservation_file_content", return_value=b"owned"
    ):
        cleanup_error, interrupt = oi._release_rename_reservation(owned)
    assert isinstance(cleanup_error, OSError)
    assert isinstance(interrupt, KeyboardInterrupt)

    with mock.patch.object(
        oi,
        "_release_owned_conversation_reservation",
        side_effect=[KeyboardInterrupt, False],
    ), mock.patch.object(
        oi, "_reservation_file_content", return_value=b"replacement"
    ):
        cleanup_error, interrupt = oi._release_rename_reservation(
            SimpleNamespace(content=b"owned")
        )
    assert cleanup_error is None
    assert isinstance(interrupt, KeyboardInterrupt)


def test_reservation_uses_export_directory_filename_limit(tmp_path):
    """An export sentinel honors its destination directory's NAME_MAX, not history's."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    history = tmp_path / "history"
    export_dir = tmp_path / "export"
    history.mkdir()
    export_dir.mkdir()
    oi.conversation_history_path = str(history)
    path = export_dir / "long_conversation_name_123456.json"
    limits = {str(history): 255, str(export_dir): 30}

    with mock.patch.object(
        oi,
        "_filename_byte_budget_for_directory",
        side_effect=lambda directory: limits[os.fspath(directory)],
    ):
        reservation = oi._conversation_reservation_path(str(path))

    basename = os.path.basename(reservation)
    assert basename != path.name + ".reserve"
    assert basename.startswith(".oi-reserve-")
    assert len(basename.encode("utf-8")) <= 30


def test_reservation_matches_destination_distinguishes_hardlinks(tmp_path):
    """A held reservation for another hardlink does not authorize this destination."""
    try:
        import os as real_os
        first = tmp_path / "first.json"
        second = tmp_path / "second.json"
        first.write_text("{}", encoding="utf-8")
        real_os.link(first, second)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"hard links unavailable on this filesystem: {exc}")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    assert oi._reservation_matches_destination(None, None, str(first)) is False
    assert oi._reservation_matches_destination(
        str(tmp_path / "held.reserve"), str(first), str(second)
    ) is False
    alias_dir = tmp_path / "alias"
    try:
        alias_dir.symlink_to(tmp_path, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    assert oi._reservation_matches_destination(
        str(tmp_path / "held.reserve"), str(first), str(alias_dir / "first.json")
    ) is True


def test_stale_reservation_lock_failure_closes_fd_and_cleanup_error_is_tolerated(tmp_path):
    """Reaper lock failures close their descriptor while release errors stay advisory."""
    if os.name == "nt":
        pytest.skip("fcntl is unavailable on Windows")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    lock_path = str(tmp_path / "lock")
    with mock.patch(
        "fcntl.flock", side_effect=OSError("locking unavailable")
    ) as flock:
        with pytest.raises(OSError, match="locking unavailable"):
            oi._acquire_stale_reservation_lock(lock_path)
    assert flock.call_args is not None
    with pytest.raises(OSError):
        os.fstat(flock.call_args.args[0])

    sentinel = tmp_path / "chat.reserve"
    sentinel.write_text("{}", encoding="utf-8")
    with mock.patch.object(
        oi, "_reservation_owner_is_dead", return_value=True
    ), mock.patch.object(
        oi,
        "_release_stale_reservation_lock",
        side_effect=OSError("close failed"),
    ):
        assert oi._clear_stale_reservation(str(sentinel)) is True


def test_reserve_path_retries_vanished_and_keeps_live_reservations(tmp_path):
    """Reservation retries a vanished collision and refuses a still-existing sentinel."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat.json"
    sentinel = Path(oi._conversation_reservation_path(str(path)))
    sentinel.write_text("{}", encoding="utf-8")
    real_open = os.open
    first = True

    def open_after_vanish(candidate, flags, mode=0o777):
        nonlocal first
        if candidate == str(sentinel) and first:
            first = False
            os.unlink(candidate)
            raise FileExistsError(candidate)
        return real_open(candidate, flags, mode)

    with mock.patch("interpreter.core.core.os.open", side_effect=open_after_vanish):
        reserved = oi._reserve_conversation_path(str(path))
    assert reserved == str(sentinel)
    oi._release_conversation_reservation(reserved)

    sentinel.write_text("{}", encoding="utf-8")
    with mock.patch.object(oi, "_clear_stale_reservation", return_value=False):
        assert oi._reserve_conversation_path(str(path)) is None

    def vanish_during_reap(candidate):
        os.unlink(candidate)
        return False

    sentinel.write_text("{}", encoding="utf-8")
    with mock.patch.object(
        oi, "_clear_stale_reservation", side_effect=vanish_during_reap
    ):
        reserved = oi._reserve_conversation_path(str(path))
    assert reserved == str(sentinel)
    oi._release_conversation_reservation(reserved)


def test_reserve_path_reports_unreadable_metadata_and_cleans_sentinel(tmp_path):
    """Metadata mismatch is rejected and the unusable reservation is unlinked."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat.json"
    with mock.patch.object(
        oi, "_write_reservation_metadata", return_value=b"expected"
    ):
        with pytest.raises(OSError, match="not readable after creation"):
            oi._reserve_conversation_path(str(path))
    assert list(tmp_path.glob("*.reserve")) == []


def test_reservation_write_rejects_zero_progress_and_selectors_tolerate_removed_parent(
    tmp_path,
):
    """Short metadata writes fail and selector adoption falls back after parent loss."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    with mock.patch("interpreter.core.core.os.write", return_value=0):
        with pytest.raises(OSError, match="Incomplete reservation metadata"):
            oi._write_reservation_metadata(1)

    oi._deferred_conversation_saves = {"key": object()}
    oi._conversation_save_generations = {"key": 2}
    oi._discard_deferred_conversation_save("key")
    assert oi._deferred_conversation_saves == {}
    assert oi._conversation_save_generations == {}

    committed = tmp_path / "chat.json"
    with mock.patch(
        "interpreter.core.core.require_traversable_directory",
        side_effect=OSError("parent gone"),
    ):
        assert oi._conversation_commit_selectors("chat.json", str(committed)) == (
            "chat.json",
            str(tmp_path),
        )


def test_wait_skips_current_thread_and_polls_without_pending_outcome(monkeypatch):
    """wait ignores a worker entry for the current thread and polls responding state."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    entry = {
        "sequence": 1,
        "accepted": False,
        "thread": threading.current_thread(),
        "record": {},
    }
    oi._pending_chat_sequence = 1
    oi._pending_chat_workers = [entry]
    oi.responding = True
    oi.messages = [{"role": "user", "type": "message", "content": "kept"}]
    oi.last_messages_count = 0
    sleeps = []

    def stop_responding(delay):
        sleeps.append(delay)
        oi.responding = False

    monkeypatch.setattr("interpreter.core.core.time.sleep", stop_responding)
    assert oi.wait() == oi.messages
    assert sleeps == [0.2]
    assert oi._pending_chat_workers == [entry]


def test_wait_returns_empty_for_retired_outcome_without_result():
    """A rejected outcome carrying no result resolves as an empty turn."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.responding = False
    outcome = {
        "sequence": 1,
        "accepted": False,
        "thread": object(),
        "record": {},
    }
    oi._pending_chat_sequence = 1
    oi._pending_chat_rejected_outcomes = deque(
        [outcome], maxlen=_PENDING_CHAT_COMPLETED_OUTCOMES
    )
    assert oi.wait() == []


def test_wait_restores_claimed_outcomes_when_first_lock_exits_with_interrupt():
    """An interrupt leaving the initial queue snapshot restores claimed outcomes."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.responding = False
    reply = [{"role": "assistant", "type": "message", "content": "kept"}]
    done = {
        "sequence": 1,
        "accepted": True,
        "thread": object(),
        "record": {"result": reply},
    }

    class InterruptExit:
        def __init__(self, real_lock):
            self.real_lock = real_lock

        def __enter__(self):
            return self.real_lock.__enter__()

        def __exit__(self, *args):
            self.real_lock.__exit__(*args)
            raise KeyboardInterrupt

    oi._pending_chat_sequence = 1
    oi._pending_chat_accepted_outcomes = deque(
        [done], maxlen=_PENDING_CHAT_COMPLETED_OUTCOMES
    )
    oi._pending_chat_lock = InterruptExit(oi._pending_chat_lock)
    with pytest.raises(KeyboardInterrupt):
        oi.wait()
    assert list(oi._pending_chat_accepted_outcomes) == [done]


def test_same_directory_helper_delegates_to_path_comparison(tmp_path):
    """The legacy same-directory helper recognizes equivalent paths."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    assert OpenInterpreter._same_directory(str(first), str(first)) is True
    assert OpenInterpreter._same_directory(str(first), str(second)) is False


def test_finish_fallback_reservation_tolerates_cleanup_failure(tmp_path):
    """A failed fallback readback still raises even if unlinking also fails."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    fd, reservation_path = tempfile.mkstemp(dir=tmp_path, suffix=".reserve")
    with mock.patch.object(
        oi, "_write_reservation_metadata", return_value=b"expected"
    ), mock.patch(
        "interpreter.core.core.os.unlink", side_effect=OSError("busy")
    ):
        with pytest.raises(OSError, match="not readable after creation"):
            oi._finish_fallback_reservation(fd, reservation_path)


def test_deferred_replay_preserves_old_turn_when_successor_exports_same_path(
    tmp_path,
):
    """A completed old-lifecycle turn moves to a sibling instead of being discarded."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    name = "chat__2025.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old turn"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi.messages = list(old_messages)
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    old_lifecycle = oi._conversation_lifecycle
    key = _queue_deferred_save(oi, path)

    successor_messages = [
        {"role": "user", "type": "message", "content": "successor turn"}
    ]
    replacement = tmp_path / "successor.tmp"
    replacement.write_text(json.dumps(successor_messages), encoding="utf-8")
    os.replace(replacement, path)
    successor_identity = oi._conversation_file_identity_at(str(path))
    assert successor_identity != oi._conversation_file_identity
    oi._conversation_lifecycle = object()
    assert oi._conversation_lifecycle is not old_lifecycle
    oi._conversation_file_identity = successor_identity
    oi.messages = list(successor_messages)

    oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == successor_messages
    assert oi._conversation_file_identity == successor_identity
    sibling = tmp_path / "chat__2025_2.json"
    assert json.loads(sibling.read_text(encoding="utf-8")) == old_messages
    assert not any(
        "changed on disk" in call.args[0]
        for call in oi.display_message.call_args_list
    )


def test_reserve_replacement_skips_existing_and_raced_candidates(tmp_path):
    """Replacement reservations skip existing names and names taken after reservation."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    final = tmp_path / "chat__2025.json"
    final.write_text("{}", encoding="utf-8")
    occupied = tmp_path / "chat__2025_2.json"
    occupied.write_text("{}", encoding="utf-8")
    real_reserve = oi._reserve_conversation_path
    raced = []

    def reserve_then_create(candidate):
        reserved = real_reserve(candidate)
        if not raced:
            raced.append(candidate)
            Path(candidate).write_text("{}", encoding="utf-8")
        return reserved

    with mock.patch.object(
        oi, "_reserve_conversation_path", side_effect=reserve_then_create
    ):
        destination, reservation = oi._reserve_replacement_conversation(str(final))
    try:
        assert destination.endswith("_4.json")
        assert raced and raced[0].endswith("_3.json")
    finally:
        oi._release_owned_conversation_reservation(
            reservation, oi._reservation_file_content(reservation)
        )


def test_reserve_replacement_fallback_truncates_generated_date(tmp_path):
    """The short fallback date is truncated to the remaining filename budget."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    final = tmp_path / (("a" * 50) + ".json")
    final.write_text("{}", encoding="utf-8")
    with mock.patch.object(oi, "_conversation_filename_byte_budget", return_value=45):
        destination, reservation = oi._reserve_replacement_conversation(str(final))
    try:
        assert os.path.basename(destination).startswith(".conversation")
    finally:
        oi._release_owned_conversation_reservation(
            reservation, oi._reservation_file_content(reservation)
        )


def test_deferred_flush_reports_lost_reservation_and_legacy_release(tmp_path):
    """Replay reports a lost reservation and supports legacy path-only reservations."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = _queue_deferred_save(oi, path)
    with mock.patch.object(oi, "_reserve_conversation_path", return_value=None):
        oi._flush_deferred_conversation_save(
            key, reservation_released=True, released_path=str(path)
        )
    assert key in oi._deferred_conversation_saves
    assert any(
        "another writer" in call.args[0] for call in oi.display_message.call_args_list
    )
    # Once the competing writer releases, a later replay delivers the turn.
    oi._flush_deferred_conversation_save(key)
    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages

    oi.display_message = mock.Mock()
    key = _queue_deferred_save(oi, path)
    oi._reservation_content_after_acquire = lambda _reservation: None
    released = []
    real_release = oi._release_conversation_reservation
    with mock.patch.object(
        oi,
        "_release_conversation_reservation",
        side_effect=lambda p: (released.append(p), real_release(p))[1],
    ):
        oi._flush_deferred_conversation_save(key)
    assert released


def test_deferred_flush_keeps_snapshot_when_replace_fails(tmp_path):
    """A replacement error reports the failed replay and retains the queued turn."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = _queue_deferred_save(oi, path)
    with mock.patch(
        "interpreter.core.core._apply_staged_mode", side_effect=OSError("denied")
    ) as apply_staged_mode:
        oi._flush_deferred_conversation_save(key)
    apply_staged_mode.assert_called_once()
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages
    assert key not in oi._deferred_conversation_saves

    key = _queue_deferred_save(oi, path)
    with mock.patch(
        "interpreter.core.core.os.replace", side_effect=OSError("replace failed")
    ), mock.patch(
        "interpreter.core.core.os.unlink", side_effect=OSError("unlink failed")
    ):
        oi._flush_deferred_conversation_save(key)
    assert key in oi._deferred_conversation_saves
    assert any(
        "replace failed" in call.args[0]
        for call in oi.display_message.call_args_list
    )


def test_deferred_replay_preserves_acl_and_keeps_snapshot_on_acl_failure(tmp_path):
    """ACL transfer runs in deferred replay and a failure leaves the turn queued."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))

    key = _queue_deferred_save(oi, path)
    with mock.patch(
        "interpreter.core.core._export_acl_names",
        return_value=["system.posix_acl_access"],
    ), mock.patch(
        "interpreter.core.core._copy_export_acl",
        side_effect=OSError("ACL copy denied"),
    ):
        oi._flush_deferred_conversation_save(key)

    assert key in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert any(
        "ACL copy denied" in call.args[0]
        for call in oi.display_message.call_args_list
    )

    with mock.patch(
        "interpreter.core.core._export_acl_names",
        return_value=["system.posix_acl_access"],
    ), mock.patch(
        "interpreter.core.core._copy_export_acl"
    ) as copy_acl:
        oi._flush_deferred_conversation_save(key)

    copy_acl.assert_called_once()
    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages


def test_deferred_replay_keeps_snapshot_when_acl_policy_changes(tmp_path):
    """Deferred replay rejects a changed source ACL and can retry once stable."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))

    key = _queue_deferred_save(oi, path)
    snapshots = iter([("reader-granted",), ("reader-revoked",)])
    with mock.patch(
        "interpreter.core.core._export_security_snapshot",
        side_effect=lambda _path: next(snapshots),
    ), mock.patch(
        "interpreter.core.core._preserve_conversation_permissions"
    ) as preserve:
        oi._flush_deferred_conversation_save(key)

    preserve.assert_not_called()
    assert key in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert any(
        "permissions changed during save" in call.args[0]
        for call in oi.display_message.call_args_list
    )

    with mock.patch(
        "interpreter.core.core._export_security_snapshot",
        return_value=("reader-revoked",),
    ):
        oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages


@pytest.mark.skipif(
    os.name == "nt", reason="POSIX mode bits are not meaningful on Windows"
)
def test_deferred_replay_rejects_mode_revoked_during_preserve(tmp_path):
    """A deferred save also aborts when source permissions change during preservation."""
    from interpreter.core import core as core_module

    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    os.chmod(path, 0o644)
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))

    key = _queue_deferred_save(oi, path)
    original = core_module._preserve_conversation_permissions

    def revoke_inside(*args, **kwargs):
        result = original(*args, **kwargs)
        os.chmod(path, 0o600)
        return result

    with mock.patch(
        "interpreter.core.core._preserve_conversation_permissions",
        side_effect=revoke_inside,
    ):
        oi._flush_deferred_conversation_save(key)

    assert key in oi._deferred_conversation_saves
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert any(
        "permissions changed during save" in call.args[0]
        for call in oi.display_message.call_args_list
    )


def test_deferred_replay_keeps_snapshot_when_temp_creation_fails(tmp_path):
    """A mkstemp error leaves a queued turn for retry instead of dropping it."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = _queue_deferred_save(oi, path)

    with mock.patch(
        "interpreter.core.core.tempfile.mkstemp",
        side_effect=OSError("no space left"),
    ):
        oi._flush_deferred_conversation_save(key)

    assert key in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == []
    assert any(
        "no space left" in call.args[0]
        for call in oi.display_message.call_args_list
    )

    oi._flush_deferred_conversation_save(key)
    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages


def test_releasing_unrelated_export_preserves_active_deferred_snapshot(tmp_path):
    """Releasing another path's export does not discard a deferred turn."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    active_name = "chat__2025.json"
    active_path = tmp_path / active_name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    active_path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = active_name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(
        str(active_path)
    )
    other_path = tmp_path / "other.json"
    other_path.write_text(json.dumps([]), encoding="utf-8")
    active_reservation = oi._reserve_export_path(str(active_path))
    other_reservation = oi._reserve_export_path(str(other_path))
    assert active_reservation is not None and other_reservation is not None
    key = _queue_deferred_save(oi, active_path)

    assert oi._release_owned_conversation_reservation(
        other_reservation, other_reservation.content
    ) is True
    assert key in oi._deferred_conversation_saves
    assert json.loads(active_path.read_text(encoding="utf-8")) == old_messages

    assert oi._release_owned_conversation_reservation(
        active_reservation, active_reservation.content
    ) is True
    assert key not in oi._deferred_conversation_saves
    assert json.loads(active_path.read_text(encoding="utf-8")) == oi.messages


def test_export_release_reports_cleanup_success_when_replay_fails(tmp_path):
    """A replay I/O error is reported separately from successful sentinel cleanup."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    reservation = oi._reserve_export_path(str(path))
    assert reservation is not None
    key = _queue_deferred_save(oi, path)

    with mock.patch(
        "interpreter.core.core.tempfile.mkstemp",
        side_effect=OSError("disk full"),
    ):
        assert oi._release_owned_conversation_reservation(
            reservation, reservation.content
        ) is True

    assert not os.path.exists(str(reservation))
    assert key in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert any(
        "disk full" in call.args[0]
        for call in oi.display_message.call_args_list
    )

    oi._flush_deferred_conversation_save(key)
    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == oi.messages


def test_manual_rename_reports_unsearchable_history_directory(tmp_path):
    """Manual rename reports an inaccessible source directory instead of crashing."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.conversation_filename = "chat.json"
    messages = []
    oi.display_message = messages.append
    with mock.patch(
        "interpreter.core.core.require_traversable_directory",
        side_effect=OSError("denied"),
    ):
        assert (
            oi.rename_conversation_file_from_llm_title(manual_title="New title")
            is False
        )
    assert any("Could not rename conversation file" in message for message in messages)


def test_deferred_flush_guard_serializes_with_conversation_lock(tmp_path):
    """The flushing guard stays under the lock until the replay finishes."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    key = oi._deferred_conversation_save_key(str(tmp_path / "chat.json"))
    oi._deferred_conversation_saves = {key: None}
    entered = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    calls = []

    def blocked_locked(K, **kwargs):
        calls.append(K)
        entered.set()
        assert release.wait(5)

    with mock.patch.object(
        oi, "_flush_deferred_conversation_save_locked", side_effect=blocked_locked
    ):
        first = threading.Thread(target=lambda: oi._flush_deferred_conversation_save(key))
        first.start()
        assert entered.wait(5)

        def run_second():
            second_started.set()
            oi._flush_deferred_conversation_save(key)

        second = threading.Thread(target=run_second)
        second.start()
        assert second_started.wait(5)
        second.join(0.2)
        assert second.is_alive()
        release.set()
        first.join(5)
        second.join(5)
    assert calls == [key, key]


def test_conversation_setup_rejects_shared_selected_directory_before_responder(
    tmp_path,
):
    """A shared custom history directory fails setup before any response starts."""
    if os.name == "nt":
        pytest.skip("POSIX directory mode policy applies on Unix hosts")
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o775)
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(shared)
    oi.conversation_filename = "chat__2025.json"
    target = shared / oi.conversation_filename
    target.write_text(json.dumps([]), encoding="utf-8")
    responder_called = []
    oi.display_message = lambda _message: None

    def respond():
        responder_called.append(True)
        yield {"role": "assistant", "type": "message", "content": "reply"}

    oi._respond_and_store = respond
    try:
        with pytest.raises(OSError, match="writable by other users"):
            list(oi._streaming_chat(message="hello", display=False))
    finally:
        shared.chmod(0o700)
    assert responder_called == []
    assert json.loads(target.read_text(encoding="utf-8")) == []


def test_conversation_setup_rejects_shared_nested_filename_parent(tmp_path):
    """A nested conversation filename validates its own shared parent during setup."""
    if os.name == "nt":
        pytest.skip("POSIX directory mode policy applies on Unix hosts")
    root = tmp_path / "history"
    nested = root / "nested"
    nested.mkdir(parents=True)
    nested.chmod(0o775)
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(root)
    oi.conversation_filename = os.path.join("nested", "chat.json")
    target = nested / "chat.json"
    target.write_text(json.dumps([]), encoding="utf-8")
    responder_called = []
    oi.display_message = lambda _message: None

    def respond():
        responder_called.append(True)
        yield {"role": "assistant", "type": "message", "content": "reply"}

    oi._respond_and_store = respond
    try:
        with pytest.raises(OSError, match="writable by other users"):
            list(oi._streaming_chat(message="hello", display=False))
    finally:
        nested.chmod(0o700)
    assert responder_called == []
    assert json.loads(target.read_text(encoding="utf-8")) == []


def test_streaming_save_refuses_unprotected_writable_directory(tmp_path):
    """Streaming autosave refuses publication in a non-sticky shared directory."""
    if os.name == "nt":
        pytest.skip("POSIX directory mode policy applies on Unix hosts")
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(shared)
    oi.conversation_filename = "chat__2025.json"
    path = shared / oi.conversation_filename
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.display_message = lambda _message: None
    oi._respond_and_store = lambda: iter(
        [{"role": "assistant", "type": "message", "content": "reply"}]
    )
    try:
        with pytest.raises(OSError, match="writable by other users"):
            list(oi._streaming_chat(message="hello", display=False))
    finally:
        shared.chmod(0o700)

    assert json.loads(path.read_text(encoding="utf-8")) == []
    assert list(shared.glob(".tmp-*")) == []
    assert list(shared.glob("*.reserve")) == []


def test_deferred_replay_refuses_unprotected_writable_directory(tmp_path):
    """Deferred replay keeps the snapshot queued when its directory is shared."""
    if os.name == "nt":
        pytest.skip("POSIX directory mode policy applies on Unix hosts")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    shared = tmp_path / "shared"
    shared.mkdir()
    oi.conversation_history_path = str(shared)
    oi.conversation_filename = "chat__2025.json"
    path = shared / oi.conversation_filename
    path.write_text("[]", encoding="utf-8")
    oi.display_message = lambda _message: None
    messages = [{"role": "user", "type": "message", "content": "latest"}]
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        messages,
        completed=True,
        lifecycle=getattr(oi, "_conversation_lifecycle", None),
    )
    shared.chmod(0o777)
    try:
        oi._flush_deferred_conversation_save(key)
    finally:
        shared.chmod(0o700)

    assert json.loads(path.read_text(encoding="utf-8")) == []
    assert key in oi._deferred_conversation_saves
    assert list(shared.glob(".tmp-*")) == []
    assert list(shared.glob("*.reserve")) == []


def test_autosave_writes_private_staged_bytes_before_copying_permissions(
    interpreter_with_conversation_file,
):
    """Existing transcript grants are applied only after the JSON is staged privately."""
    from interpreter.core import core as core_module

    oi = interpreter_with_conversation_file
    path = Path(oi.conversation_history_path) / oi.conversation_filename
    observed = []
    original = core_module._preserve_conversation_permissions

    def observe(existing, temp, existing_stat, replacement_stat, temp_fd=None):
        observed.append(Path(temp).read_bytes())
        if os.name != "nt":
            assert stat.S_IMODE(os.stat(temp).st_mode) & 0o077 == 0
        return original(
            existing, temp, existing_stat, replacement_stat, temp_fd=temp_fd
        )

    oi._respond_and_store = lambda: iter(
        [{"type": "message", "content": "reply"}]
    )
    with mock.patch.object(
        core_module, "_preserve_conversation_permissions", side_effect=observe
    ):
        list(oi._streaming_chat(message="hello", display=False))
    assert len(observed) == 1
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert any(message.get("content") == "hello" for message in saved)
    assert json.loads(observed[0]) == saved


def test_deferred_replay_writes_private_staged_bytes_before_copying_permissions(
    interpreter_with_conversation_file,
):
    """Deferred replay serializes privately before applying existing permissions."""
    from interpreter.core import core as core_module

    oi = interpreter_with_conversation_file
    path = Path(oi.conversation_history_path) / oi.conversation_filename
    messages = [{"role": "user", "type": "message", "content": "latest"}]
    observed = []
    original = core_module._preserve_conversation_permissions

    def observe(existing, temp, existing_stat, replacement_stat, temp_fd=None):
        observed.append(Path(temp).read_bytes())
        if os.name != "nt":
            assert stat.S_IMODE(os.stat(temp).st_mode) & 0o077 == 0
        return original(
            existing, temp, existing_stat, replacement_stat, temp_fd=temp_fd
        )

    key = oi._deferred_conversation_save_key(str(path))
    oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        messages,
        completed=True,
        lifecycle=getattr(oi, "_conversation_lifecycle", None),
    )
    with mock.patch.object(
        core_module, "_preserve_conversation_permissions", side_effect=observe
    ):
        oi._flush_deferred_conversation_save(key)
    assert observed and json.loads(observed[0]) == messages
    assert json.loads(path.read_text(encoding="utf-8")) == messages


def test_manual_rename_rekeys_deferred_snapshot_to_new_path(
    interpreter_with_conversation_file,
):
    """A renamed transcript replays its queued completed turn under the new path."""
    oi = interpreter_with_conversation_file
    old_path = Path(oi.conversation_history_path) / oi.conversation_filename
    new_name = "Some_title_here__January_01_2025_12-00-00.json"
    new_path = old_path.with_name(new_name)
    messages = [{"role": "user", "type": "message", "content": "latest turn"}]
    oi._queue_deferred_conversation_save(
        str(old_path),
        old_path.name,
        messages,
        completed=True,
        lifecycle=getattr(oi, "_conversation_lifecycle", None),
    )

    assert oi.rename_conversation_file_from_llm_title(
        manual_title="Some title here!"
    )
    assert oi.conversation_filename == new_name
    assert json.loads(new_path.read_text(encoding="utf-8")) == messages
    old_key = oi._deferred_conversation_save_key(str(old_path))
    assert old_key not in oi._deferred_conversation_saves


@pytest.mark.parametrize(
    "same_lifecycle", [False, True], ids=["other-lifecycle", "same-lifecycle"]
)
def test_manual_rename_refuses_destination_with_deferred_turn(
    interpreter_with_conversation_file, same_lifecycle
):
    """A rename cannot replace a destination's queued completed turn."""
    oi = interpreter_with_conversation_file
    old_path = Path(oi.conversation_history_path) / oi.conversation_filename
    new_name = "Some_title_here__January_01_2025_12-00-00.json"
    new_path = old_path.with_name(new_name)
    destination_messages = [
        {"role": "user", "type": "message", "content": "destination"}
    ]
    source_messages = [{"role": "user", "type": "message", "content": "source"}]
    old_identity = oi._conversation_file_identity
    oi._conversation_file_identity = None
    try:
        oi._queue_deferred_conversation_save(
            str(new_path),
            new_name,
            destination_messages,
            completed=True,
            lifecycle=(
                oi._conversation_lifecycle if same_lifecycle else object()
            ),
        )
    finally:
        oi._conversation_file_identity = old_identity
    oi._queue_deferred_conversation_save(
        str(old_path),
        old_path.name,
        source_messages,
        completed=True,
        lifecycle=oi._conversation_lifecycle,
    )

    assert (
        oi.rename_conversation_file_from_llm_title(
            manual_title="Some title here!"
        )
        is False
    )
    assert old_path.exists()
    assert json.loads(old_path.read_text(encoding="utf-8")) == source_messages
    assert json.loads(new_path.read_text(encoding="utf-8")) == destination_messages
    new_key = oi._deferred_conversation_save_key(str(new_path))
    old_key = oi._deferred_conversation_save_key(str(old_path))
    assert new_key not in oi._deferred_conversation_saves
    assert old_key not in oi._deferred_conversation_saves


def test_case_only_rename_migration_keeps_deferred_partial_turn(tmp_path):
    """A case-only rename preserves A's partial turn for replay after B fails."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    old_name = "topic__January_01_2025_12-00-00.json"
    new_name = "Topic__January_01_2025_12-00-00.json"
    old_path = tmp_path / old_name
    new_path = tmp_path / new_name
    initial = [{"role": "user", "type": "message", "content": "prior"}]
    old_path.write_text(json.dumps({"messages": initial}), encoding="utf-8")
    oi.conversation_filename = old_name
    oi.messages = list(initial)
    oi.display_message = lambda _message: None
    # Emulate Windows normcase: names differing only by case share one key.
    oi._deferred_conversation_save_key = (
        lambda path: os.path.abspath(path).casefold()
    )
    lifecycle = oi._conversation_lifecycle
    oi._conversation_file_identity = oi._conversation_file_identity_at(
        str(old_path)
    )
    partial = initial + [
        {"role": "user", "type": "message", "content": "A request"},
        {"role": "assistant", "type": "message", "content": "A partial"},
    ]
    assert oi._queue_deferred_conversation_save(
        str(old_path), old_name, partial, completed=False, lifecycle=lifecycle
    )

    os.replace(old_path, new_path)
    oi.conversation_filename = new_name
    oi._conversation_file_identity = oi._conversation_file_identity_at(
        str(new_path)
    )
    oi._migrate_deferred_conversation_save(str(old_path), str(new_path), new_name)

    key = oi._deferred_conversation_save_key(str(new_path))
    assert oi._deferred_conversation_saves[key][:4] == (
        str(new_path),
        new_name,
        partial,
        False,
    )
    # B's provider fails before persisting a turn; the queued A snapshot must
    # still be replayable under the renamed path.
    with mock.patch(
        "interpreter.core.core.respond", side_effect=RuntimeError("provider failed")
    ), pytest.raises(RuntimeError, match="provider failed"):
        list(oi._streaming_chat(message="B request", display=False))

    oi._flush_deferred_conversation_save(key)
    assert json.loads(new_path.read_text(encoding="utf-8")) == partial


def test_rename_deferred_migration_survives_interrupt_after_install(tmp_path):
    """A migration stopped before popping the source leaves both replayable."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    old_path = str(tmp_path / "old.json")
    new_path = str(tmp_path / "new.json")
    messages = [{"role": "user", "type": "message", "content": "latest"}]
    lifecycle = getattr(oi, "_conversation_lifecycle", None)
    old_key = oi._deferred_conversation_save_key(old_path)
    oi._queue_deferred_conversation_save(
        old_path, "old.json", messages, completed=True, lifecycle=lifecycle
    )

    class InterruptingPopDict(dict):
        fail = True

        def pop(self, key, default=None):
            if self.fail:
                self.fail = False
                raise KeyboardInterrupt
            return super().pop(key, default)

    pending = InterruptingPopDict(oi._deferred_conversation_saves)
    oi._deferred_conversation_saves = pending
    with pytest.raises(KeyboardInterrupt):
        oi._migrate_deferred_conversation_save(
            old_path, new_path, "new.json"
        )
    new_key = oi._deferred_conversation_save_key(new_path)
    assert old_key in pending
    assert new_key in pending
    oi._migrate_deferred_conversation_save(
        old_path, new_path, "new.json"
    )
    assert old_key not in pending
    assert new_key in pending


def test_rename_discards_deferred_save_superseded_before_migration(tmp_path):
    """Renaming must not revive a snapshot that a newer committed save replaced."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    old_path = tmp_path / "old.json"
    new_path = tmp_path / "new.json"
    earlier = [{"role": "user", "type": "message", "content": "earlier"}]
    newer = earlier + [
        {"role": "user", "type": "message", "content": "newer turn"},
        {"role": "assistant", "type": "message", "content": "newer reply"},
    ]
    old_path.write_text(json.dumps({"messages": earlier}), encoding="utf-8")
    lifecycle = getattr(oi, "_conversation_lifecycle", None)
    oi._queue_deferred_conversation_save(
        str(old_path), old_path.name, {"messages": earlier},
        completed=True, lifecycle=lifecycle,
    )
    oi._advance_conversation_save_generation(str(old_path))
    old_path.write_text(json.dumps({"messages": newer}), encoding="utf-8")
    os.replace(old_path, new_path)

    oi._migrate_deferred_conversation_save(
        str(old_path), str(new_path), new_path.name
    )

    old_key = oi._deferred_conversation_save_key(str(old_path))
    new_key = oi._deferred_conversation_save_key(str(new_path))
    assert old_key not in oi._deferred_conversation_saves
    assert new_key not in oi._deferred_conversation_saves
    oi._flush_deferred_conversation_saves()
    assert json.loads(new_path.read_text(encoding="utf-8")) == {"messages": newer}


def test_conversation_title_filename_uses_destination_directory_budget(tmp_path):
    """A nested rename trims to its destination directory's NAME_MAX."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    nested = tmp_path / "nested"
    nested.mkdir()
    date_segment = "September_30_2026_23-59-59"
    with mock.patch.object(
        oi,
        "_filename_byte_budget_for_directory",
        side_effect=lambda directory: 48
        if os.path.realpath(directory) == os.path.realpath(nested)
        else 255,
    ):
        filename = oi._conversation_title_filename(
            "A very long title " * 10,
            date_segment,
            directory=str(nested),
        )
    assert filename is not None
    assert len((filename + ".reserve").encode("utf-8")) <= 48


def test_allocate_filename_releases_reservation_on_interrupted_final_check(tmp_path):
    """Ctrl-C at the post-reservation existence check must not leak the sentinel."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    real_lexists = os.path.lexists
    candidate_checks = 0

    def interrupted_lexists(path):
        nonlocal candidate_checks
        if str(path).endswith(".json"):
            candidate_checks += 1
            if candidate_checks == 2:
                raise KeyboardInterrupt
        return real_lexists(path)

    with mock.patch(
        "interpreter.core.core.os.path.lexists", side_effect=interrupted_lexists
    ):
        with pytest.raises(KeyboardInterrupt):
            oi._allocate_conversation_filename()

    assert not list(tmp_path.glob("*.reserve"))


def test_allocate_filename_fallback_releases_reservation_on_interrupted_check(tmp_path):
    """The mkstemp filename fallback releases its sentinel if the final check is interrupted."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    real_lexists = os.path.lexists
    real_mkstemp = tempfile.mkstemp
    mkstemp_calls = []

    def record_mkstemp(*args, **kwargs):
        result = real_mkstemp(*args, **kwargs)
        mkstemp_calls.append(result[1])
        return result

    def interrupted_lexists(path):
        if mkstemp_calls and str(path).endswith(".json"):
            raise KeyboardInterrupt
        return real_lexists(path)

    with mock.patch.object(
        oi, "_reserve_conversation_path", return_value=None
    ), mock.patch(
        "interpreter.core.core.tempfile.mkstemp", side_effect=record_mkstemp
    ), mock.patch(
        "interpreter.core.core.os.path.lexists", side_effect=interrupted_lexists
    ):
        with pytest.raises(KeyboardInterrupt):
            oi._allocate_conversation_filename()

    assert len(mkstemp_calls) == 1
    assert not list(tmp_path.glob("*.reserve"))


def test_replacement_releases_reservation_on_interrupted_final_check(tmp_path):
    """Ctrl-C at the numbered replacement check must release its sentinel."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    final_path = tmp_path / "conversation__January_01_2025_12-00-00.json"
    candidate = tmp_path / "conversation__January_01_2025_12-00-00_2.json"
    real_lexists = os.path.lexists
    candidate_checks = 0

    def interrupted_lexists(path):
        nonlocal candidate_checks
        if Path(path) == candidate:
            candidate_checks += 1
            if candidate_checks == 2:
                raise KeyboardInterrupt
        return real_lexists(path)

    with mock.patch(
        "interpreter.core.core.os.path.lexists", side_effect=interrupted_lexists
    ):
        with pytest.raises(KeyboardInterrupt):
            oi._reserve_replacement_conversation(str(final_path))

    assert not list(tmp_path.glob("*.reserve"))


def test_replacement_fallback_releases_reservation_on_interrupted_check(tmp_path):
    """The mkstemp replacement fallback releases its sentinel if interrupted."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    final_path = tmp_path / "conversation__January_01_2025_12-00-00.json"
    real_lexists = os.path.lexists

    def interrupted_lexists(path):
        if str(path).endswith(".json"):
            raise KeyboardInterrupt
        return real_lexists(path)

    with mock.patch.object(
        oi, "_conversation_filename_byte_budget", return_value=10
    ), mock.patch(
        "interpreter.core.core.os.path.lexists", side_effect=interrupted_lexists
    ):
        with pytest.raises(KeyboardInterrupt):
            oi._reserve_replacement_conversation(str(final_path))

    assert not list(tmp_path.glob("*.reserve"))


def test_conversation_policy_match_rejects_bad_metadata(monkeypatch):
    """Policy revalidation rejects unreadable, nonregular, and changed files."""
    from interpreter.core import core as core_module

    base = SimpleNamespace(
        st_mode=stat.S_IFREG | 0o600,
        st_dev=1,
        st_ino=2,
        st_uid=3,
        st_gid=4,
    )
    identity = (1, 2)
    snapshot = ("security",)
    matches = core_module._conversation_policy_matches
    fake_os = SimpleNamespace(stat=lambda _path: base)
    monkeypatch.setattr(core_module, "os", fake_os)
    monkeypatch.setattr(core_module, "_export_security_snapshot", lambda _path: snapshot)
    assert matches("chat.json", identity, base, snapshot)

    fake_os.stat = mock.Mock(side_effect=OSError("gone"))
    assert not matches("chat.json", identity, base, snapshot)

    nonregular = SimpleNamespace(**{**vars(base), "st_mode": stat.S_IFDIR | 0o600})
    fake_os.stat = lambda _path: nonregular
    assert not matches("chat.json", identity, base, snapshot)

    fake_os.stat = lambda _path: base
    for changed in (
        SimpleNamespace(**{**vars(base), "st_mode": stat.S_IFREG | 0o640}),
        SimpleNamespace(**{**vars(base), "st_uid": 9}),
        SimpleNamespace(**{**vars(base), "st_gid": 9}),
    ):
        assert not matches("chat.json", identity, changed, snapshot)

    assert not matches("chat.json", (1, 99), base, snapshot)
    monkeypatch.setattr(
        core_module, "_export_security_snapshot", lambda _path: ("different",)
    )
    assert not matches("chat.json", identity, base, snapshot)


def test_conversation_regular_file_identity_rejects_missing_and_nonregular(tmp_path):
    """Regular-file identity only accepts an existing non-symlink file."""
    missing = tmp_path / "missing.json"
    directory = tmp_path / "directory"
    directory.mkdir()
    regular = tmp_path / "chat.json"
    regular.write_text("{}", encoding="utf-8")

    assert OpenInterpreter._conversation_regular_file_identity_at(str(missing)) is None
    assert (
        OpenInterpreter._conversation_regular_file_identity_at(str(directory)) is None
    )
    assert OpenInterpreter._conversation_regular_file_identity_at(
        str(regular)
    ) == (os.stat(regular).st_dev, os.stat(regular).st_ino)


def test_abandon_conversation_reservation_retries_and_ignores_release_errors():
    """Interrupted or failing best-effort cleanup never masks the original save."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi._abandon_conversation_reservation(None)
    reservation = SimpleNamespace(content=b"owned")
    calls = []

    def release_owned(path, content):
        calls.append((path, content))
        if len(calls) == 1:
            raise KeyboardInterrupt

    with mock.patch.object(
        oi, "_release_owned_conversation_reservation", side_effect=release_owned
    ):
        oi._abandon_conversation_reservation(reservation)
    assert calls == [(reservation, b"owned"), (reservation, b"owned")]

    with mock.patch.object(
        oi, "_release_owned_conversation_reservation", side_effect=OSError("busy")
    ):
        oi._abandon_conversation_reservation(reservation, b"owned")

    legacy = SimpleNamespace()
    with mock.patch.object(
        oi, "_release_conversation_reservation", side_effect=OSError("busy")
    ) as release:
        oi._abandon_conversation_reservation(legacy)
    release.assert_called_once_with(legacy)


def test_deferred_migration_and_flush_ignore_missing_pending_entries(tmp_path):
    """Missing queued entries are no-ops rather than migration or replay failures."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi._flush_deferred_conversation_save_locked("missing")
    old_path = tmp_path / "old.json"
    new_path = tmp_path / "new.json"
    old_key = oi._deferred_conversation_save_key(str(old_path))
    oi._deferred_conversation_saves = {old_key: None}

    oi._migrate_deferred_conversation_save(
        str(old_path), str(new_path), new_path.name
    )

    assert oi._deferred_conversation_saves == {old_key: None}


def test_deferred_replay_discards_partial_without_completed_checkpoint(tmp_path):
    """A partial snapshot with no completed checkpoint is dropped before I/O."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat.json"
    path = tmp_path / name
    oi.conversation_filename = name
    oi._conversation_lifecycle = object()
    key = oi._deferred_conversation_save_key(str(path))
    detached = object()

    oi._deferred_conversation_saves = {
        key: (str(path), name, [], False, detached, 0, None, None, None)
    }
    oi._flush_deferred_conversation_save_locked(key)
    assert key not in oi._deferred_conversation_saves

    partial_checkpoint = (str(path), name, [], False, detached, 0, None, None)
    oi._deferred_conversation_saves = {
        key: (str(path), name, [], False, detached, 0, None, partial_checkpoint, None)
    }
    oi._flush_deferred_conversation_save_locked(key)
    assert key not in oi._deferred_conversation_saves


def test_deferred_replay_closes_staged_fd_when_acl_preparation_fails(tmp_path, monkeypatch):
    """A staging failure closes its temporary descriptor and keeps the snapshot."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    notices = []
    oi.display_message = notices.append
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = oi._deferred_conversation_save_key(str(path))
    oi._queue_deferred_conversation_save(
        str(path),
        name,
        [{"role": "assistant", "type": "message", "content": "queued"}],
        completed=True,
        lifecycle=oi._conversation_lifecycle,
    )
    monkeypatch.setattr(
        "interpreter.core.core._remove_export_acl",
        mock.Mock(side_effect=OSError("restrict failed")),
    )
    staged_fds = []
    real_mkstemp = tempfile.mkstemp

    def record_mkstemp(*args, **kwargs):
        fd, temp_path = real_mkstemp(*args, **kwargs)
        staged_fds.append(fd)
        return fd, temp_path

    monkeypatch.setattr(
        "interpreter.core.core.tempfile.mkstemp", record_mkstemp
    )
    try:
        oi._flush_deferred_conversation_save_locked(key)

        assert staged_fds
        for fd in staged_fds:
            with pytest.raises(OSError) as exc_info:
                os.fstat(fd)
            assert exc_info.value.errno == errno.EBADF
    finally:
        for fd in staged_fds:
            try:
                os.close(fd)
            except OSError:
                pass

    assert key in oi._deferred_conversation_saves
    assert any("restrict failed" in notice for notice in notices)
    assert json.loads(path.read_text(encoding="utf-8")) == old_messages


def test_streaming_save_refuses_efs_encrypted_conversation_target(
    tmp_path, monkeypatch
):
    """A primary autosave must not replace an EFS-encrypted transcript."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "untitled__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = list(old_messages)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    monkeypatch.setattr(
        "interpreter.terminal_interface.magic_commands._windows_file_attributes",
        lambda _path: 0x4000,
    )
    with mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="EFS-encrypted"):
            list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_deferred_replay_refuses_efs_encrypted_conversation_target(
    tmp_path, monkeypatch
):
    """Deferred autosave discards a snapshot that would overwrite an encrypted file."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat__2025.json"
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = _queue_deferred_save(oi, path)
    monkeypatch.setattr(
        "interpreter.terminal_interface.magic_commands._windows_file_attributes",
        lambda _path: 0x4000,
    )

    oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert list(tmp_path.glob("*.tmp")) == []
    assert any(
        "EFS-encrypted" in call.args[0]
        for call in oi.display_message.call_args_list
    )


def test_deferred_replay_refuses_moved_efs_source_without_plaintext_sibling(
    tmp_path, monkeypatch
):
    """Queued EFS source cannot replay as a plaintext sibling after it moved."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    name = "chat__2025.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    monkeypatch.setattr(
        "interpreter.terminal_interface.magic_commands._windows_file_attributes",
        lambda _path: 0x4000,
    )
    export_reservation = oi._reserve_export_path(str(path))
    assert export_reservation is not None
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        name,
        [{"role": "user", "type": "message", "content": "queued"}],
        completed=True,
        lifecycle=oi._conversation_lifecycle,
    )

    moved = tmp_path / "moved-encrypted.json"
    os.replace(path, moved)
    oi.reset()
    content = getattr(export_reservation, "content", None)
    if content is not None:
        assert oi._release_owned_conversation_reservation(
            export_reservation, content
        )
    else:
        assert oi._release_conversation_reservation(export_reservation) is None

    assert key not in oi._deferred_conversation_saves
    assert not path.exists()
    assert json.loads(moved.read_text(encoding="utf-8")) == old_messages
    assert [entry.name for entry in tmp_path.iterdir()] == ["moved-encrypted.json"]
    assert any(
        "EFS-encrypted" in call.args[0]
        for call in oi.display_message.call_args_list
    )


def test_streaming_save_recovery_refuses_efs_encrypted_source(
    tmp_path, monkeypatch
):
    """A sibling recovery save refuses to publish plaintext from an EFS source."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = list(old_messages)
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    monkeypatch.setattr(oi, "_reserve_conversation_path", lambda _path: None)
    monkeypatch.setattr(oi, "_export_reservation_is_local", lambda _path: False)
    monkeypatch.setattr(
        "interpreter.terminal_interface.magic_commands._windows_file_attributes",
        lambda _path: 0x4000,
    )
    with mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="EFS-encrypted"):
            list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == old_messages
    assert [entry.name for entry in tmp_path.iterdir()] == [name]


@pytest.mark.parametrize(
    ("original_name", "expected_name"),
    [("log", "log_2.json"), ("chat.txt", "chat.txt_2.json")],
)
def test_replacement_recovery_preserves_non_json_basenames(
    tmp_path, original_name, expected_name
):
    """Recovery names stay siblings when the original filename lacks a .json suffix."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    final_path = tmp_path / original_name
    replacement = oi._reserve_replacement_conversation(str(final_path))
    assert replacement is not None
    destination, reservation = replacement
    try:
        assert os.path.basename(destination) == expected_name
        assert os.path.dirname(destination) == str(tmp_path)
    finally:
        oi._release_conversation_reservation(reservation)
    assert not list(tmp_path.glob("*.reserve"))


def test_rename_preserves_configured_history_root_for_nested_selector(tmp_path):
    """Renaming a nested transcript keeps the configured root and relative selector."""
    history = tmp_path / "history"
    nested = history / "proj"
    nested.mkdir(parents=True)
    old_name = "chat__January_01_2025_12-00-00.json"
    old_path = nested / old_name
    old_path.write_text(json.dumps([]), encoding="utf-8")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(history)
    oi.conversation_filename = os.path.join("proj", old_name)
    oi.display_message = lambda _message: None

    assert oi.rename_conversation_file_from_llm_title(manual_title="New title")

    new_name = "New_title__January_01_2025_12-00-00.json"
    assert oi.conversation_history_path == str(history)
    assert oi.conversation_filename == os.path.join("proj", new_name)
    assert not old_path.exists()
    assert (nested / new_name).is_file()
    oi.reset()
    assert oi.conversation_history_path == str(history)


def test_rename_interrupt_preserves_configured_history_root_for_nested_selector(
    tmp_path,
):
    """Interrupt reconciliation also keeps the configured root for nested selectors."""
    history = tmp_path / "history"
    nested = history / "proj"
    nested.mkdir(parents=True)
    old_name = "chat__January_01_2025_12-00-00.json"
    old_path = nested / old_name
    old_path.write_text(json.dumps([]), encoding="utf-8")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(history)
    oi.conversation_filename = os.path.join("proj", old_name)
    oi.display_message = lambda _message: None
    real_replace = os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    with mock.patch(
        "interpreter.core.core.os.replace", side_effect=replace_then_interrupt
    ):
        with pytest.raises(KeyboardInterrupt):
            oi.rename_conversation_file_from_llm_title(manual_title="New title")

    new_name = "New_title__January_01_2025_12-00-00.json"
    assert oi.conversation_history_path == str(history)
    assert oi.conversation_filename == os.path.join("proj", new_name)
    assert not old_path.exists()
    assert (nested / new_name).is_file()


def test_rename_rejected_cleanup_failure_does_not_claim_success(
    interpreter_with_conversation_file,
):
    """A failed rename with a failed sentinel cleanup still reports it was not renamed."""
    oi = interpreter_with_conversation_file
    old_path = Path(oi.conversation_history_path) / oi.conversation_filename
    raced_name = "Same_title__January_01_2025_12-00-00.json"
    raced_path = old_path.parent / raced_name
    real_reserve = oi._reserve_conversation_path
    real_unlink = os.unlink
    shown = []
    oi.display_message = shown.append

    def racing_reserve(path):
        sentinel = real_reserve(path)
        if sentinel is not None and os.path.abspath(str(path)) == os.path.abspath(
            str(raced_path)
        ):
            raced_path.write_text("raced", encoding="utf-8")
        return sentinel

    def failing_sentinel_unlink(path, *args, **kwargs):
        if str(path).endswith(".reserve"):
            raise PermissionError("read-only directory")
        return real_unlink(path, *args, **kwargs)

    try:
        with mock.patch.object(
            oi, "_reserve_conversation_path", side_effect=racing_reserve
        ), mock.patch(
            "interpreter.core.core.os.unlink", side_effect=failing_sentinel_unlink
        ):
            assert not oi.rename_conversation_file_from_llm_title(
                manual_title="Same title"
            )
    finally:
        for sentinel in old_path.parent.glob("*.reserve"):
            sentinel.unlink()

    assert oi.conversation_filename == old_path.name
    assert old_path.is_file()
    assert raced_path.read_text(encoding="utf-8") == "raced"
    assert any(
        "Did not rename the conversation" in message
        and "reservation could not be removed" in message
        for message in shown
    )
    assert not any(message.startswith("> Renamed the conversation") for message in shown)


def test_sibling_recovery_allows_unwritable_foreign_replacement(tmp_path):
    """A read-only foreign replacement gets a sibling save without being opened for writes."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = name
    oi.display_message = lambda _message: None
    occupant = [{"role": "user", "type": "message", "content": "foreign"}]
    real_reserve = oi._reserve_conversation_path
    real_open = os.open
    raced = {"done": False}
    denied = []

    def race_before_reservation(target):
        if not raced["done"] and os.path.abspath(target) == os.path.abspath(str(path)):
            raced["done"] = True
            replacement = tmp_path / "replacement.json"
            replacement.write_text(json.dumps(occupant), encoding="utf-8")
            os.replace(replacement, path)
        return real_reserve(target)

    def deny_foreign_write(target, flags, *args, **kwargs):
        if (
            os.path.abspath(str(target)) == os.path.abspath(str(path))
            and flags == os.O_WRONLY
        ):
            denied.append(str(target))
            raise PermissionError(errno.EACCES, "read-only foreign file")
        return real_open(target, flags, *args, **kwargs)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "reply"}

    with mock.patch("interpreter.core.core.respond", fake_respond), mock.patch.object(
        oi, "_reserve_conversation_path", side_effect=race_before_reservation
    ), mock.patch(
        "interpreter.core.core.os.open", side_effect=deny_foreign_write
    ):
        list(oi._streaming_chat(message="hi", display=False))

    assert denied == []
    assert json.loads(path.read_text(encoding="utf-8")) == occupant
    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    assert any(
        m.get("content") == "reply"
        for m in json.loads(sibling.read_text(encoding="utf-8"))
    )


def test_streaming_save_refuses_efs_enabled_after_initial_check(tmp_path, monkeypatch):
    """A baseline that gains EFS after the first check cannot authorize plaintext replacement."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old), encoding="utf-8")
    oi.conversation_filename = name
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    monkeypatch.setattr(
        "interpreter.terminal_interface.magic_commands._windows_file_attributes",
        lambda _path: 0,
    )
    monkeypatch.setattr(
        "interpreter.core.core._export_security_snapshot",
        lambda _path: (("windows_efs", True),),
    )
    with mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="EFS-encrypted"):
            list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == old
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob("*.reserve")) == []


def test_deferred_replay_refuses_efs_enabled_after_initial_check(tmp_path, monkeypatch):
    """Deferred replay rejects an exported baseline that gained EFS after its first check."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat__2025.json"
    old = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old), encoding="utf-8")
    oi.conversation_filename = path.name
    oi.messages = [{"role": "user", "type": "message", "content": "new"}]
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = _queue_deferred_save(oi, path)
    notices = []
    oi.display_message = notices.append
    monkeypatch.setattr(
        "interpreter.terminal_interface.magic_commands._windows_file_attributes",
        lambda _path: 0,
    )
    monkeypatch.setattr(
        "interpreter.core.core._export_security_snapshot",
        lambda _path: (("windows_efs", True),),
    )

    oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == old
    assert any("EFS-encrypted" in notice for notice in notices)


def test_sibling_recovery_refuses_efs_enabled_after_initial_check(tmp_path, monkeypatch):
    """Sibling recovery rejects an inherited policy snapshot that gained EFS mid-race."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old), encoding="utf-8")
    oi.conversation_filename = name
    oi.display_message = lambda _message: None

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    monkeypatch.setattr(oi, "_reserve_conversation_path", lambda _path: None)
    monkeypatch.setattr(oi, "_export_reservation_is_local", lambda _path: False)
    monkeypatch.setattr(
        "interpreter.terminal_interface.magic_commands._windows_file_attributes",
        lambda _path: 0,
    )
    monkeypatch.setattr(
        "interpreter.core.core._export_security_snapshot",
        lambda _path: (("windows_efs", True),),
    )
    with mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="EFS-encrypted"):
            list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(path.read_text(encoding="utf-8")) == old
    assert [entry.name for entry in tmp_path.iterdir()] == [name]


def test_reservation_metadata_readers_use_nonblocking_regular_file_open(tmp_path):
    """Reservation metadata readers open nonblocking and ignore non-regular files."""
    if not hasattr(os, "O_NONBLOCK"):
        pytest.skip("O_NONBLOCK unavailable on this platform")
    oi = OpenInterpreter(conversation_history=True, offline=True)
    directory = tmp_path / "reservation-dir"
    directory.mkdir()
    flags_seen = []
    real_open = os.open

    def tracked_open(path, flags, *args, **kwargs):
        flags_seen.append(flags)
        return real_open(path, flags, *args, **kwargs)

    with mock.patch(
        "interpreter.core.core.os.open", side_effect=tracked_open
    ):
        assert oi._reservation_file_content(str(directory)) is None
        assert oi._reservation_owner_is_dead(str(directory)) is False
        assert oi._clear_stale_reservation(str(directory)) is False

    assert flags_seen
    assert all(flags & os.O_NONBLOCK for flags in flags_seen)


def test_reservation_metadata_readers_reject_fifo_without_blocking(tmp_path):
    """FIFO reservation metadata is rejected instead of waiting for a writer."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFOs unavailable on this platform")
    sentinel = tmp_path / "chat.reserve"
    try:
        os.mkfifo(sentinel)
    except (AttributeError, NotImplementedError) as exc:
        pytest.skip(f"FIFO creation unavailable on this platform: {exc}")
    except OSError as exc:
        if exc.errno not in {
            errno.EPERM,
            errno.ENOSYS,
            getattr(errno, "EOPNOTSUPP", errno.ENOSYS),
        }:
            raise
        pytest.skip(f"FIFO creation unsupported by this filesystem: {exc}")

    oi = OpenInterpreter(conversation_history=True, offline=True)
    assert oi._reservation_file_content(str(sentinel)) is None
    assert oi._reservation_owner_is_dead(str(sentinel)) is False
    assert oi._clear_stale_reservation(str(sentinel)) is False
    assert stat.S_ISFIFO(os.stat(sentinel).st_mode)


def test_streaming_save_refuses_moved_efs_source_without_plaintext_sibling(
    tmp_path, monkeypatch
):
    """A stale interpreter cannot publish a plaintext sibling after its EFS source moved."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    path = tmp_path / name
    old_messages = [{"role": "user", "type": "message", "content": "old"}]
    path.write_text(json.dumps(old_messages), encoding="utf-8")
    monkeypatch.setattr(
        "interpreter.terminal_interface.magic_commands._windows_file_attributes",
        lambda candidate: 0x4000 if os.fspath(candidate) == str(path) else 0,
    )
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    oi.messages = list(old_messages)
    moved = tmp_path / "renamed-encrypted.json"
    os.replace(path, moved)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="EFS-encrypted"):
            list(oi._streaming_chat(message="hi", display=False))

    assert not path.exists()
    assert json.loads(moved.read_text(encoding="utf-8")) == old_messages
    assert [entry.name for entry in tmp_path.iterdir()] == [moved.name]


def test_reservation_reader_caps_regular_file_and_handles_read_errors(tmp_path):
    """Metadata reads stop at the byte cap and return None on I/O errors."""
    path = tmp_path / "reserve"
    path.write_bytes(b"a" * 1500)
    oi = OpenInterpreter(conversation_history=True, offline=True)

    assert oi._reservation_file_content(str(path)) == b"a" * 1024
    with mock.patch(
        "interpreter.core.core.os.read", side_effect=OSError("read failed")
    ):
        assert oi._reservation_file_content(str(path)) is None


def test_detached_deferred_replay_discards_snapshot_after_committed_replace(
    tmp_path, monkeypatch
):
    """Interrupt after detached replay publishes cannot leave a duplicate snapshot queued."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = mock.Mock()
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    lifecycle = oi._conversation_lifecycle
    oi.conversation_filename = path.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    messages = [{"role": "user", "type": "message", "content": "queued"}]
    oi.messages = messages
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        list(messages),
        completed=True,
        lifecycle=lifecycle,
    )
    oi._conversation_lifecycle = object()
    real_replace = os.replace

    def replace_then_interrupt(source, destination):
        real_replace(source, destination)
        raise KeyboardInterrupt

    monkeypatch.setattr("interpreter.core.core.os.replace", replace_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        oi._flush_deferred_conversation_save(key)

    assert key not in oi._deferred_conversation_saves
    assert json.loads(path.read_text(encoding="utf-8")) == messages


def test_begin_stream_rollback_releases_reservation_when_setup_fails(
    tmp_path, monkeypatch
):
    """Failed stream setup restores selectors directly and releases its reservation."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi._conversation_filename = None
    oi._conversation_file_identity = None
    sentinel = str(tmp_path / "chat.json.reserve")
    allocated = str(tmp_path / "chat.json")
    monkeypatch.setattr(
        oi,
        "_allocate_conversation_filename",
        lambda: (sentinel, b"owner", allocated, "chat.json", allocated),
    )
    released = []
    monkeypatch.setattr(
        oi,
        "_release_owned_conversation_reservation_retrying",
        lambda path, content: released.append((path, content)),
    )
    monkeypatch.setattr(
        oi,
        "_set_conversation_filename",
        mock.Mock(side_effect=AssertionError("must not recompute the old path")),
    )

    def fail_mark():
        raise RuntimeError("setup failed")

    monkeypatch.setattr(oi, "_mark_pending_chat_accepted", fail_mark)
    owner = object()
    message = {}
    with pytest.raises(RuntimeError, match="setup failed"):
        oi._begin_conversation_stream(message, owner)

    assert released == [(sentinel, b"owner")]
    assert oi._conversation_filename is None
    assert oi._conversation_file_identity is None
    assert oi._conversation_owner is None
    assert oi.responding is False
    assert oi.messages == []
    assert "role" not in message


def test_begin_stream_rollback_keeps_cached_security_for_moved_source(
    tmp_path, monkeypatch
):
    """Rollback preserves captured EFS/DACL policy without rereading a moved path."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    source = tmp_path / "chat.json"
    source.write_text("[]", encoding="utf-8")
    captured_dacl = "O:BAG:SYD:PAI(A;;FA;;;OW)"
    monkeypatch.setattr(
        "interpreter.core.core._conversation_source_is_windows_efs_encrypted",
        lambda candidate: os.path.abspath(os.fspath(candidate)) == str(source),
    )
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot",
        lambda candidate: (
            captured_dacl
            if os.path.abspath(os.fspath(candidate)) == str(source)
            else None
        ),
    )
    oi.conversation_filename = source.name
    assert oi._conversation_source_efs_encrypted is True
    assert oi._conversation_source_windows_dacl == captured_dacl
    moved = tmp_path / "moved.json"
    os.replace(source, moved)

    def fail_mark():
        raise RuntimeError("setup failed")

    monkeypatch.setattr(oi, "_mark_pending_chat_accepted", fail_mark)
    with pytest.raises(RuntimeError, match="setup failed"):
        oi._begin_conversation_stream({}, object())

    assert oi._conversation_filename == source.name
    assert oi._conversation_source_efs_encrypted is True
    assert oi._conversation_source_windows_dacl == captured_dacl


def test_set_conversation_filename_failure_keeps_previous_state(tmp_path, monkeypatch):
    """A failed macOS/Windows security read leaves the selectors and identity unchanged."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    old_path = tmp_path / "old.json"
    old_path.write_text("[]", encoding="utf-8")
    new_path = tmp_path / "new.json"
    new_path.write_text("[]", encoding="utf-8")
    oi.conversation_history_path = str(tmp_path)
    oi._conversation_filename = old_path.name
    old_identity = oi._conversation_file_identity_at(str(old_path))
    oi._conversation_file_identity = old_identity
    oi._conversation_source_efs_encrypted = False
    oi._conversation_source_windows_dacl = "old-dacl"

    def reject_snapshot(_path):
        raise OSError("dacl denied")

    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot", reject_snapshot
    )
    with pytest.raises(OSError, match="dacl denied"):
        oi._set_conversation_filename(new_path.name, directory=str(tmp_path))

    assert oi.conversation_filename == old_path.name
    assert oi.conversation_history_path == str(tmp_path)
    assert oi._conversation_file_identity == old_identity
    assert oi._conversation_source_windows_dacl == "old-dacl"
    assert oi._conversation_source_efs_encrypted is False


def test_set_conversation_filename_uses_captured_policy_without_path_read(
    tmp_path, monkeypatch
):
    """Publication can cache the staged policy without rereading a replaced path."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat.json"
    path.write_text("[]", encoding="utf-8")

    def reject_read(_path):
        raise AssertionError("policy must not be read by path after publication")

    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot", reject_read
    )
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_integrity_label_snapshot",
        reject_read,
    )
    monkeypatch.setattr(
        "interpreter.core.core._conversation_source_is_windows_efs_encrypted",
        reject_read,
    )

    oi._set_conversation_filename(
        path.name,
        (1, 2),
        directory=str(tmp_path),
        security_policy=(
            True,
            "captured-dacl",
            "captured-label",
            b"captured-selinux",
            False,
        ),
    )

    assert oi._conversation_file_identity == (1, 2)
    assert oi._conversation_source_efs_encrypted is True
    assert oi._conversation_source_windows_dacl == "captured-dacl"
    assert oi._conversation_source_windows_label == "captured-label"
    assert oi._conversation_source_selinux_label == b"captured-selinux"
    assert oi._conversation_source_windows_policy_unknown is False


def test_set_conversation_filename_marks_missing_policy_unknown(tmp_path, monkeypatch):
    """An explicit identity without a captured policy is recorded as unknown."""
    oi = OpenInterpreter(conversation_history=False, offline=True)
    oi.conversation_history_path = str(tmp_path)
    path = tmp_path / "chat.json"
    path.write_text("[]", encoding="utf-8")

    def reject_read(_path):
        raise AssertionError("explicit identities must not reread the path")

    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot", reject_read
    )
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_integrity_label_snapshot",
        reject_read,
    )
    monkeypatch.setattr(
        "interpreter.core.core._conversation_source_is_windows_efs_encrypted",
        reject_read,
    )

    oi._set_conversation_filename(path.name, (1, 2), directory=str(tmp_path))

    assert oi._conversation_source_windows_dacl is None
    assert oi._conversation_source_windows_label is None
    assert oi._conversation_source_selinux_label is None
    assert oi._conversation_source_windows_policy_unknown is True


def test_streaming_save_applies_cached_windows_label_on_recovery(
    tmp_path, monkeypatch
):
    """Recovery reapplies the transcript's mandatory label before writing bytes."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "untitled__January_01_2025_12-00-00.json"
    original = tmp_path / name
    original.write_text(json.dumps({"messages": ["ours"]}), encoding="utf-8")
    captured_dacl = "captured-dacl"
    captured_label = "S:(ML;;NWNR;;;LW)"
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot",
        lambda _path: captured_dacl,
    )
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_integrity_label_snapshot",
        lambda _path: captured_label,
    )
    oi.conversation_filename = name
    assert oi._conversation_source_windows_label == captured_label
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    oi.messages = [{"role": "user", "type": "message", "content": "ours"}]
    moved = tmp_path / "renamed.json"
    os.replace(original, moved)
    events = []
    real_dump = json.dump

    def record_dacl(snapshot, temp):
        events.append(("dacl", snapshot, temp))

    def record_label(snapshot, temp):
        events.append(("label", snapshot, os.stat(temp).st_ino))

    def record_dump(value, handle, *args, **kwargs):
        events.append(("dump", None, os.fstat(handle.fileno()).st_ino))
        return real_dump(value, handle, *args, **kwargs)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    monkeypatch.setattr(
        "interpreter.core.core._apply_windows_export_dacl_snapshot", record_dacl
    )
    monkeypatch.setattr(
        "interpreter.core.core._apply_windows_integrity_label_snapshot",
        record_label,
    )
    from interpreter.core import core as core_module

    real_restrict = core_module._restrict_windows_export_dacl

    def record_restrict(temp):
        real_restrict(temp)
        events.append(("restrict", None, os.stat(temp).st_ino))

    monkeypatch.setattr(
        "interpreter.core.core._restrict_windows_export_dacl",
        record_restrict,
    )
    with mock.patch(
        "interpreter.core.core.json.dump", side_effect=record_dump
    ), mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    sibling = tmp_path / oi.conversation_filename
    assert sibling.is_file()
    assert [event[0] for event in events] == ["restrict", "label", "dump"]
    assert events[0][2] == events[1][2] == events[2][2]


def test_streaming_save_refuses_unknown_windows_policy_on_recovery(
    tmp_path, monkeypatch
):
    """Recovery refuses to publish when the source policy could not be tied to it."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    original = tmp_path / name
    original.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    oi._conversation_source_windows_policy_unknown = True
    oi.messages = []
    moved = tmp_path / "moved.json"
    os.replace(original, moved)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    with mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="security policy is unknown"):
            list(oi._streaming_chat(message="hi", display=False))

    assert json.loads(moved.read_text(encoding="utf-8")) == []
    assert [entry.name for entry in tmp_path.iterdir()] == [moved.name]


def test_streaming_save_refuses_recovery_when_label_cannot_be_applied(
    tmp_path, monkeypatch
):
    """Recovery refuses publication when the cached mandatory label cannot be applied."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    original = tmp_path / name
    original.write_text(json.dumps([]), encoding="utf-8")
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_integrity_label_snapshot",
        lambda _path: "captured-label",
    )
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    oi.messages = []
    moved = tmp_path / "moved.json"
    os.replace(original, moved)

    applied_labels = []

    def reject_label(snapshot, _path):
        applied_labels.append(snapshot)
        raise OSError("label denied")

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    monkeypatch.setattr(
        "interpreter.core.core._apply_windows_integrity_label_snapshot",
        reject_label,
    )
    with mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="label denied"):
            list(oi._streaming_chat(message="hi", display=False))

    assert applied_labels == ["captured-label"]
    sibling = tmp_path / oi.conversation_filename
    assert not sibling.exists()
    assert json.loads(moved.read_text(encoding="utf-8")) == []


def test_deferred_replay_retains_windows_label_when_source_moved(
    tmp_path, monkeypatch
):
    """Detached replay keeps the queued label but not a revoked reader grant."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    captured_dacl = (
        "O:LAD:PAI(A;;FA;;;OW)(A;;FR;;;S-1-5-32-546)"
    )
    captured_label = "queued-label"
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_dacl_snapshot",
        lambda _candidate: captured_dacl,
    )
    monkeypatch.setattr(
        "interpreter.core.core._windows_export_integrity_label_snapshot",
        lambda _candidate: captured_label,
    )
    lifecycle = oi._conversation_lifecycle
    oi.conversation_filename = path.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    messages = [{"role": "user", "type": "message", "content": "queued"}]
    oi.messages = messages
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        list(messages),
        completed=True,
        lifecycle=lifecycle,
    )
    queued = oi._deferred_conversation_saves[key]
    assert queued[11] == captured_label
    assert queued[12] is False
    moved = tmp_path / "moved.json"
    os.replace(path, moved)
    oi._conversation_lifecycle = object()
    oi._conversation_source_windows_dacl = None
    oi._conversation_source_windows_label = None
    oi.conversation_filename = None
    events = []
    real_dump = json.dump

    def record_dacl(snapshot, temp):
        events.append(("dacl", snapshot, temp))

    def record_label(snapshot, temp):
        events.append(("label", snapshot))

    def record_restrict(temp):
        events.append(("restrict", temp))

    def record_dump(value, handle, *args, **kwargs):
        events.append(("dump", None))
        return real_dump(value, handle, *args, **kwargs)

    monkeypatch.setattr(
        "interpreter.core.core._apply_windows_export_dacl_snapshot", record_dacl
    )
    monkeypatch.setattr(
        "interpreter.core.core._restrict_windows_export_dacl",
        record_restrict,
    )
    monkeypatch.setattr(
        "interpreter.core.core._apply_windows_integrity_label_snapshot",
        record_label,
    )
    with mock.patch("interpreter.core.core.json.dump", side_effect=record_dump):
        oi._flush_deferred_conversation_save(key)

    assert [event[0] for event in events] == ["restrict", "label", "dump"]
    assert events[1] == ("label", captured_label)
    assert key not in oi._deferred_conversation_saves
    published = [
        entry for entry in tmp_path.iterdir() if entry.name != "moved.json"
    ]
    assert len(published) == 1
    assert published[0].is_file()
    assert json.loads(published[0].read_text(encoding="utf-8")) == messages


def test_deferred_replay_refuses_unknown_windows_policy_when_source_moved(
    tmp_path, monkeypatch
):
    """A detached queued turn with unknown Windows policy is not published."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    notices = []
    oi.display_message = notices.append
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    lifecycle = oi._conversation_lifecycle
    oi.conversation_filename = path.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        [{"role": "user", "type": "message", "content": "queued"}],
        completed=True,
        lifecycle=lifecycle,
    )
    queued = oi._deferred_conversation_saves[key]
    oi._deferred_conversation_saves[key] = queued[:12] + (True, queued[13])
    moved = tmp_path / "moved.json"
    os.replace(path, moved)
    oi._conversation_lifecycle = object()
    oi.conversation_filename = None

    with mock.patch("interpreter.core.core.json.dump") as dump:
        oi._flush_deferred_conversation_save(key)

    dump.assert_not_called()
    assert key in oi._deferred_conversation_saves
    assert json.loads(moved.read_text(encoding="utf-8")) == []
    assert [entry.name for entry in tmp_path.iterdir()] == [moved.name]
    assert any("security policy is unknown" in notice for notice in notices)


def test_streaming_save_applies_cached_selinux_label_on_recovery(
    tmp_path, monkeypatch
):
    """Recovery reapplies the transcript's SELinux label before writing bytes."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    original = tmp_path / name
    original.write_text(json.dumps([]), encoding="utf-8")
    captured_label = b"system_u:object_r:secret_t:s0"
    monkeypatch.setattr(
        "interpreter.core.core._selinux_export_label",
        lambda candidate: (
            captured_label
            if os.path.abspath(os.fspath(candidate)) == str(original)
            else None
        ),
    )
    oi.conversation_filename = name
    assert oi._conversation_source_selinux_label == captured_label
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    oi.messages = []
    moved = tmp_path / "moved.json"
    os.replace(original, moved)
    events = []
    real_dump = json.dump

    def record_apply(label, temp):
        events.append(("selinux", label, temp))

    def record_dump(value, handle, *args, **kwargs):
        events.append(("dump", None, None))
        return real_dump(value, handle, *args, **kwargs)

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    monkeypatch.setattr(
        "interpreter.core.core._apply_selinux_export_label", record_apply
    )
    with mock.patch(
        "interpreter.core.core.json.dump", side_effect=record_dump
    ), mock.patch("interpreter.core.core.respond", fake_respond):
        list(oi._streaming_chat(message="hi", display=False))

    assert [event[0] for event in events] == ["selinux", "dump"]
    assert events[0][1] == captured_label
    assert any(entry.name != "moved.json" for entry in tmp_path.iterdir())


def test_streaming_save_refuses_recovery_when_selinux_label_cannot_be_applied(
    tmp_path, monkeypatch
):
    """Recovery refuses publication when the cached SELinux label cannot be applied."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    name = "chat__January_01_2025_12-00-00.json"
    original = tmp_path / name
    original.write_text(json.dumps([]), encoding="utf-8")
    captured_label = b"system_u:object_r:secret_t:s0"
    monkeypatch.setattr(
        "interpreter.core.core._selinux_export_label",
        lambda candidate: (
            captured_label
            if os.path.abspath(os.fspath(candidate)) == str(original)
            else None
        ),
    )
    oi.conversation_filename = name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(original))
    oi.messages = []
    moved = tmp_path / "moved.json"
    os.replace(original, moved)

    applied_labels = []

    def reject_label(label, _path):
        applied_labels.append(label)
        raise OSError("selinux label denied")

    def fake_respond(_interpreter, stream_owner=None):
        yield {"role": "assistant", "type": "message", "content": "new"}

    monkeypatch.setattr(
        "interpreter.core.core._apply_selinux_export_label", reject_label
    )
    with mock.patch("interpreter.core.core.respond", fake_respond):
        with pytest.raises(OSError, match="selinux label denied"):
            list(oi._streaming_chat(message="hi", display=False))

    assert applied_labels == [captured_label]
    assert json.loads(moved.read_text(encoding="utf-8")) == []
    sibling = tmp_path / oi.conversation_filename
    assert not sibling.exists()


def test_deferred_replay_retains_selinux_label_when_source_moved(
    tmp_path, monkeypatch
):
    """Detached deferred replay applies a queued SELinux label before writing."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    captured_label = b"system_u:object_r:secret_t:s0"
    monkeypatch.setattr(
        "interpreter.core.core._selinux_export_label",
        lambda candidate: (
            captured_label
            if os.path.abspath(os.fspath(candidate)) == str(path)
            else None
        ),
    )
    lifecycle = oi._conversation_lifecycle
    oi.conversation_filename = path.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    messages = [{"role": "user", "type": "message", "content": "queued"}]
    oi.messages = messages
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        list(messages),
        completed=True,
        lifecycle=lifecycle,
    )
    queued = oi._deferred_conversation_saves[key]
    assert queued[13] == captured_label
    moved = tmp_path / "moved.json"
    os.replace(path, moved)
    oi._conversation_lifecycle = object()
    oi._conversation_source_selinux_label = None
    oi.conversation_filename = None
    events = []
    real_dump = json.dump

    def record_label(label, temp):
        events.append(("selinux", label))

    def record_dump(value, handle, *args, **kwargs):
        events.append(("dump", None))
        return real_dump(value, handle, *args, **kwargs)

    monkeypatch.setattr(
        "interpreter.core.core._apply_selinux_export_label", record_label
    )
    with mock.patch("interpreter.core.core.json.dump", side_effect=record_dump):
        oi._flush_deferred_conversation_save(key)

    assert events == [("selinux", captured_label), ("dump", None)]
    assert key not in oi._deferred_conversation_saves


def test_replacement_reservation_skips_sibling_with_completed_snapshot(tmp_path):
    """A recovery sibling keeps another conversation's queued completed turn."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    stem = "chat__January_01_2025_12-00-00"
    path = tmp_path / f"{stem}.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    sibling = tmp_path / f"{stem}_2.json"
    assert oi._queue_deferred_conversation_save(
        str(sibling),
        sibling.name,
        [{"role": "user", "type": "message", "content": "newer"}],
        completed=True,
        lifecycle=oi._conversation_lifecycle,
    )
    sibling_key = oi._deferred_conversation_save_key(str(sibling))

    replacement = oi._reserve_replacement_conversation(str(path))

    assert replacement is not None
    destination, reservation = replacement
    try:
        assert destination == str(tmp_path / f"{stem}_3.json")
        assert sibling_key in oi._deferred_conversation_saves
    finally:
        oi._abandon_conversation_reservation(
            reservation, oi._reservation_content_after_acquire(reservation)
        )


def test_deferred_replay_advances_generation_with_snapshot_lifecycle(
    tmp_path, monkeypatch
):
    """A detached replay advances only the generation belonging to its snapshot."""
    oi = OpenInterpreter(conversation_history=True, offline=True)
    oi.conversation_history_path = str(tmp_path)
    oi.display_message = lambda _message: None
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    oi.conversation_filename = path.name
    oi._conversation_file_identity = oi._conversation_file_identity_at(str(path))
    old_lifecycle = oi._conversation_lifecycle
    key = oi._deferred_conversation_save_key(str(path))
    assert oi._queue_deferred_conversation_save(
        str(path),
        path.name,
        [{"role": "user", "type": "message", "content": "older"}],
        completed=True,
        lifecycle=old_lifecycle,
    )
    moved = tmp_path / "moved.json"
    os.replace(path, moved)
    oi._conversation_lifecycle = object()
    oi.conversation_filename = None
    advance = mock.Mock(wraps=oi._advance_conversation_save_generation)
    monkeypatch.setattr(oi, "_advance_conversation_save_generation", advance)

    oi._flush_deferred_conversation_save(key)

    assert advance.call_count == 1
    assert advance.call_args.kwargs["lifecycle"] is old_lifecycle
    assert key not in oi._deferred_conversation_saves
