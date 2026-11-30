import json

import pytest

import interpreter.core.llm.llm as llm_mod
from interpreter.core.llm.utils.sanitize_surrogates import (
    sanitize_surrogates,
    sanitize_surrogates_in_place,
)


@pytest.fixture(autouse=True)
def _isolate_litellm_drop_params():
    """fixed_litellm_completions mutates the process-global litellm.drop_params."""
    original = getattr(llm_mod.litellm, "drop_params", None)
    yield
    llm_mod.litellm.drop_params = original


def test_valid_text_is_returned_unchanged():
    """Text that already encodes as UTF-8 must not be rewritten."""
    text = "facepalm \U0001f926"
    assert sanitize_surrogates(text) is text


def test_adjacent_surrogate_pair_is_recombined():
    """A high+low pair is restored to the supplementary character it encodes."""
    assert sanitize_surrogates("\ud83e\udd26") == "\U0001f926"


def test_lone_high_surrogate_is_replaced():
    """An unpaired high surrogate cannot be sent and becomes U+FFFD."""
    assert sanitize_surrogates("\ud83e") == "\ufffd"


def test_lone_low_surrogate_is_replaced():
    """An unpaired low surrogate cannot be sent and becomes U+FFFD."""
    assert sanitize_surrogates("\udd26") == "\ufffd"


def test_surrounding_text_is_preserved():
    """Repair only the malformed units, leaving ordinary text intact."""
    assert sanitize_surrogates("look \ud83e\udd26 now") == "look \U0001f926 now"


def test_recursive_sanitizer_repairs_nested_values():
    """Nested strings in dicts, lists, and tuples are repaired in place."""
    payload = {
        "content": "\ud83e\udd26",
        "messages": [
            {"content": ["bad \ud800", "fine"]},
            "tuple \ud83e\udd26",
        ],
        "tuple": ("bad \udcff", {"nested": "\ud83e\udd26"}),
    }
    result = sanitize_surrogates_in_place(payload)

    assert result is payload
    assert payload["content"] == "\U0001f926"
    assert payload["messages"][0]["content"] == ["bad \ufffd", "fine"]
    assert payload["messages"][1] == "tuple \U0001f926"
    assert payload["tuple"] == ("bad \ufffd", {"nested": "\U0001f926"})


def test_recursive_sanitizer_leaves_non_strings_unchanged():
    """Numbers, booleans, and None need no surrogate handling."""
    payload = {"number": 1, "flag": True, "missing": None}
    assert sanitize_surrogates_in_place(payload) is payload


def test_outbound_request_payload_is_utf8_encodable(monkeypatch):
    """fixed_litellm_completions repairs every string before litellm sends it."""
    captured = {}

    def fake_completion(**params):
        captured.update(params)
        json.dumps(params, ensure_ascii=False).encode("utf-8")
        return iter(())

    monkeypatch.setattr(llm_mod.litellm, "completion", fake_completion)

    list(
        llm_mod.fixed_litellm_completions(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": "look \ud83e\udd26"},
                {"role": "user", "content": [{"type": "text", "text": "bad \ud800"}]},
            ],
            tools=[{"type": "function", "function": {"description": "\udcff"}}],
        )
    )

    assert captured["messages"][0]["content"] == "look \U0001f926"
    assert captured["messages"][1]["content"][0]["text"] == "bad \ufffd"
    assert captured["tools"][0]["function"]["description"] == "\ufffd"


def test_debug_dump_contains_only_repairable_text(monkeypatch, tmp_path):
    """The request debug dump is written after repair, so it is valid UTF-8 too."""
    monkeypatch.setattr(
        llm_mod, "get_storage_path", lambda sub=None: str(tmp_path / (sub or ""))
    )
    monkeypatch.delenv("OI_LOG_LITELLM_REQUESTS", raising=False)
    monkeypatch.setattr(
        llm_mod.litellm, "completion", lambda **params: iter(())
    )

    list(
        llm_mod.fixed_litellm_completions(
            model="gpt-4o",
            messages=[{"role": "user", "content": "look \ud83e\udd26"}],
            _oi_log_requests=True,
        )
    )

    with open(tmp_path / "logs" / "litellm_requests.jsonl") as dump:
        request = json.loads(dump.readline())

    assert request["messages"][0]["content"] == "look \U0001f926"
