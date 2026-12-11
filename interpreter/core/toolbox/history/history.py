"""Search and read this conversation's saved message history."""

import json
import os
import re
from datetime import datetime

_DEFAULT_PAGE = 50
_SKIP_TYPES = {"image", "view_image_token"}
_DATE_FORMAT = "%Y-%m-%d %H:%M"


def _format_sent_at(value):
    """Format a stored `sent_at` as `YYYY-MM-DD HH:MM`, or None if unusable."""
    if value is None:
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value).strftime(_DATE_FORMAT)
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).strftime(
            _DATE_FORMAT
        )
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def _time_key(value):
    """Normalize a timestamp or date filter to `YYYY-MM-DD HH:MM`.

    Accepts a stored value, an ISO-ish string, or a bare date. A bare date is
    padded to midnight so `after="2026-11-06"` means "from the start of that
    day" and `before="2026-11-07"` means "before that day".
    """
    if value is None:
        return None
    text = str(value).strip().replace("T", " ")
    if not text:
        return None
    if len(text) == 10:
        text = text + " 00:00"
    return text[:16]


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


class History:
    def __init__(self, toolbox):
        self.toolbox = toolbox

    def _conversations_dir(self):
        interpreter = getattr(self.toolbox, "interpreter", None)
        path = getattr(interpreter, "conversation_history_path", None)
        if isinstance(path, str) and path:
            return path
        # Deterministic from the user's home, so it is the same directory the
        # host writes to even if the identity was never injected.
        from interpreter.terminal_interface.utils.local_storage_path import (
            get_storage_path,
        )

        return get_storage_path("conversations")

    def _current_filename(self):
        interpreter = getattr(self.toolbox, "interpreter", None)
        name = getattr(interpreter, "conversation_filename", None)
        if isinstance(name, str) and name:
            return name
        return None

    def _find_renamed(self, directory, filename):
        """Find this conversation after the host renamed its file.

        A rename only changes the title half of `<title>__<date>.json`; the
        `__<date_segment>` half is preserved (see
        `Interpreter._maybe_upgrade_conversation_title`). Matching on it recovers
        the same conversation instead of reading whichever file is newest.
        """
        if not filename.endswith(".json"):
            return None
        _, sep, date_segment = filename[:-5].partition("__")
        if not sep or not date_segment:
            return None
        try:
            names = os.listdir(directory)
        except OSError:
            return None
        matches = []
        for name in names:
            if not name.endswith(".json"):
                continue
            _, name_sep, name_date = name[:-5].partition("__")
            if name_sep and name_date == date_segment:
                path = os.path.join(directory, name)
                if os.path.isfile(path):
                    matches.append(path)
        if not matches:
            return None
        return max(matches, key=os.path.getmtime)

    def _resolve_file(self):
        """Return `(path, note)` for this conversation's saved JSON.

        `path` is where the conversation lives (or would live); `note` explains
        why it cannot be read yet. There is deliberately no fallback to another
        conversation: reading the wrong file silently is worse than returning
        an empty, explained result.
        """
        directory = self._conversations_dir()
        filename = self._current_filename()
        if not filename:
            return None, (
                "This conversation has not been saved to disk yet, so there is "
                "no message history to read. It is written at the end of the "
                "turn; try again after this turn."
            )
        path = os.path.join(directory, filename)
        if os.path.isfile(path):
            return path, None
        renamed = self._find_renamed(directory, filename)
        if renamed:
            return renamed, None
        return path, (
            "This conversation has not been saved to disk yet, so there is no "
            "message history to read. It is written at the end of the turn; "
            "try again after this turn."
        )

    def _load(self):
        """Return `(messages, path, note)` for this conversation."""
        path, note = self._resolve_file()
        messages = []
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
            except (OSError, ValueError):
                data = []
            if isinstance(data, list):
                messages = data
        return messages, path, note

    def search(
        self,
        query,
        regex=False,
        role=None,
        after=None,
        before=None,
        limit=20,
        offset=0,
    ):
        """Search this conversation's saved messages for `query` (case-insensitive); one hit per occurrence, oldest first.

        Matches message text only, not timestamps; narrow by time with `after`
        (inclusive) and `before` (exclusive), which accept `YYYY-MM-DD` or
        `YYYY-MM-DD HH:MM`. Set `regex=True` to treat `query` as a regular
        expression. Filter with `role` ('user', 'assistant', or 'computer') and
        page through matches with `offset` and `limit`.

        Returns:
            dict: `{"file_searched": str, "total": int, "hits": [{"index": int, "role": str, "sent_at": str, "matched_text": str, "span": [int, int]}]}`. `total` counts every occurrence before paging; `span` indexes the message text so `text[start:end] == matched_text`. If the conversation is not saved yet, `hits` is empty and a `note` explains why.
        """
        messages, path, note = self._load()
        result = {"file_searched": path, "total": 0, "hits": []}
        if note:
            result["note"] = note

        text_query = query.strip() if isinstance(query, str) else ""
        if not text_query:
            return result
        try:
            pattern = re.compile(
                text_query if regex else re.escape(text_query), re.IGNORECASE
            )
        except re.error as exc:
            result["error"] = f"Invalid regular expression: {exc}"
            return result

        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = 20
        try:
            offset = max(0, int(offset))
        except (TypeError, ValueError):
            offset = 0
        if limit <= 0:
            return result

        after_key = _time_key(after)
        before_key = _time_key(before)
        timestamps = _timestamps(messages)
        occurrences = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            if role and message.get("role") != role:
                continue
            stamp = timestamps[index]
            if after_key or before_key:
                stamp_key = _time_key(stamp)
                if stamp_key is None:
                    continue
                if after_key and stamp_key < after_key:
                    continue
                if before_key and stamp_key >= before_key:
                    continue
            text = _message_text(message)
            for match in pattern.finditer(text):
                start, end = match.span()
                if start == end:
                    continue
                occurrences.append(
                    {
                        "index": index,
                        "role": message.get("role"),
                        "sent_at": stamp,
                        "matched_text": text[start:end],
                        "span": [start, end],
                    }
                )
        result["total"] = len(occurrences)
        result["hits"] = occurrences[offset : offset + limit]
        return result

    def get(self, around=None, before=2, after=2, start=None, end=None):
        """Read this conversation's saved messages by index (0 = oldest); follow a `search` hit's `index` with this.

        Pass `around=index` to get that message plus `before`/`after` neighbors,
        or pass `start`/`end` (end exclusive) for an explicit page; `around`
        takes precedence when given. Defaults to 50 messages from `start`.

        Returns:
            dict: `{"file_searched": str, "total": int, "messages": [{"index": int, "role": str, "type": str, "sent_at": str, "content": str}]}`. `total` is the conversation length, not the page size. If the conversation is not saved yet, `messages` is empty and a `note` explains why.
        """
        messages, path, note = self._load()
        total = len(messages)
        result = {"file_searched": path, "total": total, "messages": []}
        if note:
            result["note"] = note
        if total == 0:
            return result

        def _int(value, fallback):
            try:
                return int(value)
            except (TypeError, ValueError):
                return fallback

        if around is not None:
            center = _int(around, 0)
            first = center - max(0, _int(before, 2))
            last = center + max(0, _int(after, 2)) + 1
        else:
            first = _int(start, 0) if start is not None else 0
            if end is not None:
                last = _int(end, first + _DEFAULT_PAGE)
            else:
                last = first + _DEFAULT_PAGE
        first = max(0, min(first, total))
        last = max(first, min(last, total))

        timestamps = _timestamps(messages)
        page = []
        for index in range(first, last):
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
        result["messages"] = page
        return result
