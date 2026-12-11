import json
from types import SimpleNamespace

from interpreter.core.toolbox.history.history import History
from interpreter.core.toolbox.toolbox import Toolbox


def _history(tmp_path, *, filename=None, messages=None, write_current=True):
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
        conversation_filename=filename if write_current else None,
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
    """A query matches regardless of case and reports index, role, and snippet."""
    history, _ = _history(tmp_path, messages=_messages())
    results = history.search("world")
    assert len(results) == 1
    assert results[0]["index"] == 1
    assert results[0]["role"] == "assistant"
    assert results[0]["sent_at"] is not None
    assert "World" in results[0]["snippet"]


def test_search_matches_every_occurrence(tmp_path):
    """Every message containing the text is returned, in order."""
    history, _ = _history(tmp_path, messages=_messages())
    assert [r["index"] for r in history.search("hello")] == [0, 1]


def test_search_matches_a_date_query(tmp_path):
    """Searching a date finds messages stamped with that day."""
    history, _ = _history(tmp_path, messages=_messages())
    results = history.search("2026-11-11")
    assert results
    assert all(r["sent_at"].startswith("2026-11-11") for r in results)


def test_search_returns_oldest_first_and_respects_limit(tmp_path):
    """Matches are returned in message order and capped at `limit`."""
    history, _ = _history(tmp_path, messages=_messages())
    everything = history.search("e")
    assert [r["index"] for r in everything] == sorted(r["index"] for r in everything)
    capped = history.search("e", limit=1)
    assert len(capped) == 1


def test_search_empty_query_returns_nothing(tmp_path):
    """A blank query is not treated as "match everything"."""
    history, _ = _history(tmp_path, messages=_messages())
    assert history.search("   ") == []
    assert history.search("") == []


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
    assert history.search("look at this")[0]["index"] == 0
    assert history.search("base64") == []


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


def test_get_clamps_out_of_range(tmp_path):
    """Out-of-range offsets do not raise and never escape the bounds."""
    history, _ = _history(tmp_path, messages=_messages())
    assert history.get(start=100)["messages"] == []
    assert history.get(start=-5, end=2)["messages"][0]["index"] == 0
    page = history.get(start=2, end=999)
    assert [m["index"] for m in page["messages"]] == [2, 3]


def test_missing_file_returns_empty_results(tmp_path):
    """A conversation that has not been saved yet yields empty results, not an error."""
    history, _ = _history(tmp_path, filename=None, write_current=False)
    assert history.search("anything") == []
    assert history.get() == {"total": 0, "messages": []}


def test_malformed_file_is_treated_as_empty(tmp_path):
    """Corrupt JSON is swallowed rather than crashing the model's tool call."""
    history, conversations = _history(tmp_path)
    (conversations / "broken.json").write_text("{not json", encoding="utf-8")
    history.toolbox.interpreter.conversation_filename = "broken.json"
    assert history.search("x") == []
    assert history.get()["total"] == 0


def test_explicit_relative_file_resolves_in_conversations_dir(tmp_path):
    """A relative `file=` is looked up inside the conversations directory."""
    history, conversations = _history(tmp_path)
    (conversations / "other.json").write_text(
        json.dumps([{"role": "user", "type": "message", "content": "needle"}])
    )
    results = history.search("needle", file="other.json")
    assert len(results) == 1


def test_explicit_absolute_file_is_used(tmp_path):
    """An absolute `file=` is read directly."""
    history, _ = _history(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps([{"role": "user", "type": "message", "content": "needle"}]))
    assert len(history.search("needle", file=str(outside))) == 1


def test_falls_back_to_newest_file_without_current_filename(tmp_path):
    """When the interpreter does not know its filename, the newest save is used."""
    history, conversations = _history(tmp_path, filename=None, write_current=False)
    older = conversations / "older.json"
    newer = conversations / "newer.json"
    older.write_text(json.dumps([{"role": "user", "type": "message", "content": "old"}]))
    newer.write_text(json.dumps([{"role": "user", "type": "message", "content": "new"}]))
    import os

    os.utime(older, (1000, 1000))
    os.utime(newer, (2000, 2000))
    assert history.search("new")[0]["snippet"] == "new"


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

    interpreter.conversation_filename = None
    assert "This conversation is saved to" not in toolbox.system_message
