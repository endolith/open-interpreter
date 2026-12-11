"""Search and read this conversation's saved message history."""

import json
import os
from datetime import datetime

_DEFAULT_PAGE = 50
_SNIPPET_RADIUS = 80
_SKIP_TYPES = {"image", "view_image_token"}


def _format_sent_at(value):
    """Format a stored `sent_at` as `YYYY-MM-DD HH:MM`, or None if unusable."""
    if value is None:
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).strftime(
            "%Y-%m-%d %H:%M"
        )
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def _message_text(message):
    """Return the plain text of a stored message, or "" when it has none.

    Binary payloads (base64 image data) are skipped so a search does not match
    noise, and image message types are ignored entirely.
    """
    content = message.get("content")
    if isinstance(content, str):
        if content.startswith("data:"):
            return ""
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in _SKIP_TYPES:
                continue
            text = part.get("text") if part.get("type") == "text" else None
            if isinstance(text, str) and not text.startswith("data:"):
                parts.append(text)
        return "\n".join(parts)
    if isinstance(content, (int, float)):
        return str(content)
    return ""


def _timestamps(messages):
    """Give every message a timestamp, carrying the nearest earlier one forward.

    Only user messages store `sent_at`; assistant and tool messages inherit the
    time of the prompt they answer, which is what a reader wants anyway.
    """
    out = []
    last = None
    for message in messages:
        value = message.get("sent_at") if isinstance(message, dict) else None
        formatted = _format_sent_at(value)
        if formatted is not None:
            last = formatted
        out.append(last)
    return out


def _collapse_whitespace(text):
    return " ".join(text.split())


def _snippet(text, needle):
    """Return a short single-line excerpt of `text` centered on `needle`."""
    text = _collapse_whitespace(text)
    if not needle:
        return text[: _SNIPPET_RADIUS * 2]
    position = text.lower().find(needle.lower())
    if position < 0:
        return text[: _SNIPPET_RADIUS * 2]
    start = max(0, position - _SNIPPET_RADIUS)
    end = min(len(text), position + len(needle) + _SNIPPET_RADIUS)
    snippet = text[start:end]
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet


class History:
    def __init__(self, toolbox):
        self.toolbox = toolbox

    def _conversations_dir(self):
        interpreter = getattr(self.toolbox, "interpreter", None)
        path = getattr(interpreter, "conversation_history_path", None)
        if isinstance(path, str) and path:
            return path
        return None

    def _current_file(self):
        interpreter = getattr(self.toolbox, "interpreter", None)
        name = getattr(interpreter, "conversation_filename", None)
        if not (isinstance(name, str) and name):
            return None
        directory = self._conversations_dir()
        if not directory:
            return None
        return os.path.join(directory, name)

    def _resolve_file(self, file):
        """Pick the JSON file to read.

        An explicit `file` wins (relative names resolve inside the conversations
        directory). Otherwise the interpreter's current conversation is used,
        falling back to the newest saved one when the kernel does not know the
        current filename.
        """
        directory = self._conversations_dir()
        if file:
            file = os.path.expanduser(str(file))
            if not os.path.isabs(file) and directory:
                file = os.path.join(directory, file)
            return file
        current = self._current_file()
        if current:
            return current
        if not directory or not os.path.isdir(directory):
            return None
        try:
            candidates = [
                os.path.join(directory, name)
                for name in os.listdir(directory)
                if name.endswith(".json")
            ]
        except OSError:
            return None
        candidates = [path for path in candidates if os.path.isfile(path)]
        if not candidates:
            return None
        return max(candidates, key=os.path.getmtime)

    def _load(self, file):
        """Return `(messages, path)`, treating missing or malformed files as empty."""
        path = self._resolve_file(file)
        if not path:
            return [], None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                messages = json.load(handle)
        except (OSError, ValueError):
            return [], path
        if not isinstance(messages, list):
            return [], path
        return messages, path

    def search(self, query, limit=20, file=None):
        """Find saved messages whose text (or date) matches `query`, case-insensitive. Use this to recall details dropped from your current context.

        Args:
            query: Text or a date like `2026-11-06` to look for.
            limit: Maximum number of matches to return.
            file: Conversation JSON to read; defaults to this conversation.

        Returns:
            list: `[{"index", "sent_at", "role", "snippet"}]`, oldest first; empty if nothing matches.
        """
        messages, _ = self._load(file)
        needle = query.strip().lower() if isinstance(query, str) else ""
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = 20
        if not needle or limit <= 0:
            return []

        timestamps = _timestamps(messages)
        results = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            text = _message_text(message)
            timestamp = timestamps[index]
            haystack = f"{timestamp} {text}" if timestamp else text
            if needle not in haystack.lower():
                continue
            results.append(
                {
                    "index": index,
                    "sent_at": timestamp,
                    "role": message.get("role"),
                    "snippet": _snippet(text, needle) if text else (timestamp or ""),
                }
            )
            if len(results) >= limit:
                break
        return results

    def get(self, start=0, end=None, file=None):
        """Read saved messages by position, oldest first. Follow a `search` match with this to see its full text.

        Args:
            start: Index of the first message to return (0 = oldest).
            end: Index to stop before, exclusive; defaults to 50 messages from `start`.
            file: Conversation JSON to read; defaults to this conversation.

        Returns:
            dict: `{"total": int, "messages": [{"index", "role", "type", "sent_at", "content"}]}`.
        """
        messages, _ = self._load(file)
        total = len(messages)
        try:
            start = int(start)
        except (TypeError, ValueError):
            start = 0
        if start < 0:
            start = 0
        if end is None:
            end = start + _DEFAULT_PAGE
        else:
            try:
                end = int(end)
            except (TypeError, ValueError):
                end = start + _DEFAULT_PAGE
        if start > total:
            start = total
        if end < start:
            end = start
        if end > total:
            end = total

        timestamps = _timestamps(messages)
        page = []
        for index in range(start, end):
            message = messages[index]
            if not isinstance(message, dict):
                continue
            page.append(
                {
                    "index": index,
                    "role": message.get("role"),
                    "type": message.get("type"),
                    "sent_at": timestamps[index],
                    "content": _message_text(message),
                }
            )
        return {"total": total, "messages": page}
