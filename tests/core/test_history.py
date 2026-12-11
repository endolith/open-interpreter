import json
from types import SimpleNamespace

from interpreter.core.toolbox.history.history import History
from interpreter.core.toolbox.toolbox import Toolbox


def _history(tmp_path, *, filename=None, messages=None):
    """Build a History whose interpreter points at a fresh conversations dir."""
    conversations = tmp_path / "conversations"
    conversations.mkdir(exist_ok=True)
    if messages is not None:
        name = filename or "current.json"
        (conversations / name).write_text(json.dumps(messages), encoding="utf-8")
        if filename is None:
            filename = name
    interpreter = SimpleNamespace(
        conversation_history_path=str(conversations),
        conversation_filename=filename,
    )
    return History(SimpleNamespace(interpreter=interpreter)), conversations


def _messages():
    return [
        {
            "role": "user",
            "type": "message",
            "content": "Say hello.",
            "sent_at": 1794459460.3208158,  # 2026-11-11 15:57 UTC in this locale
        },
        {"role": "assistant", "type": "message", "content": "Hello, World!"},
        {
            "role": "user",
            "type": "message",
            "content": "Now tell me about CAPYBARAS.",
            "sent_at": 1794459500.0,
        },
        {"role": "assistant", "type": "message", "content": "They are large rodents."},
    ]


def test_search_is_case_insensitive_and_returns_matches(tmp_path):
    """A query matches regardless of case and reports index, role, and exact match."""
    history, _ = _history(tmp_path, messages=_messages())
    result = history.search("world")
    assert result["total"] == 1
    hit = result["hits"][0]
    assert hit["index"] == 1
    assert hit["role"] == "assistant"
    assert hit["sent_at"] is not None
    assert hit["matched_text"] == "World"


def test_search_hit_span_slices_the_matched_text(tmp_path):
    """`span` indexes the message text so `text[start:end] == matched_text`."""
    history, _ = _history(tmp_path, messages=_messages())
    hit = history.search("world")["hits"][0]
    content = history.get(start=1, end=2)["messages"][0]["content"]
    start, end = hit["span"]
    assert content[start:end] == hit["matched_text"]


def test_search_matches_every_occurrence(tmp_path):
    """Every message containing the text is returned, in order."""
    history, _ = _history(tmp_path, messages=_messages())
    assert [hit["index"] for hit in history.search("hello")["hits"]] == [0, 1]


def test_search_returns_one_hit_per_occurrence(tmp_path):
    """Repeated occurrences inside one message each produce a hit, with spans."""
    messages = [{"role": "user", "type": "message", "content": "hi hi hi"}]
    history, _ = _history(tmp_path, messages=messages)
    result = history.search("hi")
    assert result["total"] == 3
    assert [hit["index"] for hit in result["hits"]] == [0, 0, 0]
    assert [hit["span"] for hit in result["hits"]] == [[0, 2], [3, 5], [6, 8]]


def test_search_after_and_before_filter_by_time(tmp_path):
    """`after`/`before` narrow by the message's inherited timestamp."""
    history, _ = _history(tmp_path, messages=_messages())
    day = history.get(start=0, end=1)["messages"][0]["sent_at"][:10]
    assert history.search("e", after=day)["total"] > 0
    assert history.search("e", before=day)["total"] == 0


def test_search_role_filter(tmp_path):
    """`role` restricts hits to messages with that role."""
    history, _ = _history(tmp_path, messages=_messages())
    result = history.search("hello", role="user")
    assert [hit["index"] for hit in result["hits"]] == [0]


def test_search_invalid_regex_reports_error(tmp_path):
    """An invalid `regex` pattern is reported instead of raising."""
    history, _ = _history(tmp_path, messages=_messages())
    result = history.search("(", regex=True)
    assert "error" in result
    assert result["hits"] == []


def test_search_returns_oldest_first_and_respects_limit(tmp_path):
    """Matches are returned in message order and capped at `limit`."""
    history, _ = _history(tmp_path, messages=_messages())
    everything = history.search("e", limit=100)
    indexes = [hit["index"] for hit in everything["hits"]]
    assert indexes == sorted(indexes)
    assert everything["total"] >= len(indexes)
    capped = history.search("e", limit=1)
    assert len(capped["hits"]) == 1
    assert capped["total"] == everything["total"]


def test_search_offset_pages_through_hits(tmp_path):
    """`offset` skips earlier occurrences without changing `total`."""
    history, _ = _history(tmp_path, messages=_messages())
    result = history.search("e", limit=2, offset=1)
    expected = history.search("e", limit=100)["hits"][1:3]
    assert result["hits"] == expected


def test_search_empty_query_returns_nothing(tmp_path):
    """A blank query is not treated as "match everything"."""
    history, _ = _history(tmp_path, messages=_messages())
    assert history.search("   ")["hits"] == []
    assert history.search("")["hits"] == []


def test_search_skips_image_and_data_content(tmp_path):
    """Image parts and base64 data URLs are not searchable text."""
    messages = [
        {
            "role": "user",
            "type": "message",
            "content": [
                {"type": "text", "text": "look at this"},
                {"type": "image", "format": "base64.png", "content": "data:image/png;base64,AAA"}
            ],
            "sent_at": 1794459460.0,
        },
        {"role": "assistant", "type": "message", "content": "data:text/plain;base64,BBB"},
    ]
    history, _ = _history(tmp_path, messages=messages)
    assert history.search("look at this")["hits"][0]["index"] == 0
    assert history.search("base64")["hits"] == []


def test_get_returns_page_and_total(tmp_path):
    """`get` reports the full message count and defaults to a 50-message page."""
    messages = [
        {"role": "user", "type": "message", "content": f"m{i}", "sent_at": 1794459400.0 + i}
        for i in range(60)
    ]
    history, _ = _history(tmp_path, messages=messages)
    page = history.get()
    assert page["total"] == 60
    assert len(page["messages"]) == 50
    assert page["messages"][0]["index"] == 0
    assert page["messages"][0]["content"] == "m0"


def test_get_honors_start_and_end(tmp_path):
    """Explicit `start`/`end` slice the messages half-open."""
    history, _ = _history(tmp_path, messages=_messages())
    page = history.get(start=1, end=3)
    assert [m["index"] for m in page["messages"]] == [1, 2]
    assert page["messages"][0]["role"] == "assistant"


def test_get_around_returns_neighbors(tmp_path):
    """`around` selects a message plus `before`/`after` neighbors."""
    history, _ = _history(tmp_path, messages=_messages())
    page = history.get(around=2, before=1, after=1)
    assert [m["index"] for m in page["messages"]] == [1, 2, 3]


def test_get_clamps_out_of_range(tmp_path):
    """Out-of-range offsets do not raise and never escape the bounds."""
    history, _ = _history(tmp_path, messages=_messages())
    assert history.get(start=100)["messages"] == []
    assert history.get(start=-5, end=2)["messages"][0]["index"] == 0
    page = history.get(start=2, end=999)
    assert [m["index"] for m in page["messages"]] == [2, 3]


def test_missing_file_returns_empty_results(tmp_path):
    """A conversation that has not been saved yet yields empty results and a note."""
    history, conversations = _history(tmp_path, filename=None)
    result = history.search("anything")
    assert result["hits"] == []
    assert "note" in result
    assert result["file_searched"] is None
    page = history.get()
    assert page["messages"] == []
    assert "note" in page


def test_unsaved_conversation_never_reads_another_file(tmp_path):
    """With a known-but-unsaved name, another conversation is never substituted."""
    history, conversations = _history(tmp_path, filename=None)
    (conversations / "other__November_06_2026_16-53-00.json").write_text(
        json.dumps([{"role": "user", "type": "message", "content": "needle"}])
    )
    history.toolbox.interpreter.conversation_filename = (
        "mine__November_07_2026_10-00-00.json"
    )
    result = history.search("needle")
    assert result["hits"] == []
    assert "note" in result
    assert result["file_searched"].endswith("mine__November_07_2026_10-00-00.json")


def test_search_follows_a_title_rename_by_date_segment(tmp_path):
    """A renamed file is still found by its preserved `__<date_segment>`."""
    history, conversations = _history(tmp_path, filename=None)
    renamed = conversations / "a_better_title__November_06_2026_16-53-00.json"
    renamed.write_text(
        json.dumps([{"role": "user", "type": "message", "content": "needle"}])
    )
    history.toolbox.interpreter.conversation_filename = (
        "draft_title__November_06_2026_16-53-00.json"
    )
    result = history.search("needle")
    assert [hit["index"] for hit in result["hits"]] == [0]
    assert result["file_searched"] == str(renamed)


def test_malformed_file_is_treated_as_empty(tmp_path):
    """Corrupt JSON is swallowed rather than crashing the model's tool call."""
    history, conversations = _history(tmp_path)
    (conversations / "broken.json").write_text("{not json", encoding="utf-8")
    history.toolbox.interpreter.conversation_filename = "broken.json"
    assert history.search("x")["hits"] == []
    assert history.get()["total"] == 0


def test_assistant_messages_inherit_the_prompt_timestamp(tmp_path):
    """A reply without its own `sent_at` carries the timestamp of its prompt."""
    history, _ = _history(tmp_path, messages=_messages())
    page = history.get()
    user_ts = page["messages"][0]["sent_at"]
    assert page["messages"][1]["sent_at"] == user_ts


def test_system_message_mentions_history_only_with_a_conversation(tmp_path):
    """The toolbox prompt advertises the saved path only when one exists."""
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    interpreter = SimpleNamespace(
        max_output=1000,
        llm=SimpleNamespace(supports_vision=True),
        conversation_history_path=str(conversations),
        conversation_filename="chat.json",
    )
    toolbox = Toolbox(interpreter)
    assert "This conversation is saved to" in toolbox.system_message
    assert "chat.json" in toolbox.system_message
    assert "file=" not in toolbox.system_message

    interpreter.conversation_filename = None
    assert "This conversation is saved to" not in toolbox.system_message
