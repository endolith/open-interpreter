"""
Repair malformed surrogate characters in outbound LLM request payloads.

Some clients (notably an Android SSH terminal) hand Open Interpreter emoji text
that has already been corrupted into UTF-16 surrogate code units. Python stores
those units in a ``str``, but UTF-8 cannot encode an unpaired surrogate, so
``litellm`` fails while serializing the request with:

    'utf-8' codec can't encode characters in position ...: surrogates not allowed

Valid unpaired surrogates have no useful text representation, so they are
replaced with U+FFFD. An adjacent high+low surrogate pair is not lost: it is
recombined into the supplementary character it was meant to encode.
"""


def sanitize_surrogates(text):
    """Return ``text`` with surrogate code units repaired or replaced."""
    if not isinstance(text, str) or not text:
        return text
    if text.isascii():
        return text
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        pass
    else:
        return text

    repaired = []
    index = 0
    length = len(text)
    while index < length:
        codepoint = ord(text[index])
        if 0xD800 <= codepoint <= 0xDBFF:
            if index + 1 < length:
                following = ord(text[index + 1])
                if 0xDC00 <= following <= 0xDFFF:
                    scalar = (
                        0x10000
                        + ((codepoint - 0xD800) << 10)
                        + (following - 0xDC00)
                    )
                    repaired.append(chr(scalar))
                    index += 2
                    continue
            repaired.append("\ufffd")
        elif 0xDC00 <= codepoint <= 0xDFFF:
            repaired.append("\ufffd")
        else:
            repaired.append(text[index])
        index += 1
    return "".join(repaired)


def sanitize_surrogates_in_place(value):
    """Recursively repair strings inside a request payload.

    Dicts and lists are mutated, and the same object is returned. Dict keys are
    repaired as well: a JSON object key carrying a surrogate cannot be encoded
    either. Tuples cannot be mutated, so a repaired tuple is returned for the
    caller to store back into its parent. Non-string scalar values are returned
    unchanged.
    """
    if isinstance(value, str):
        return sanitize_surrogates(value)
    if isinstance(value, dict):
        for key, item in list(value.items()):
            # Repair the child before touching this dict. A nested repair can
            # raise (for example on a key collision), and a caller-owned dict
            # must not already be missing this key when that happens.
            repaired_item = sanitize_surrogates_in_place(item)
            repaired_key = sanitize_surrogates(key) if isinstance(key, str) else key
            if repaired_key != key:
                # Two keys that repair to the same text cannot both exist. Raise
                # rather than drop one, so a payload is never silently changed.
                if repaired_key in value:
                    raise ValueError(
                        f"sanitized key collision: {repaired_key!r} already exists"
                    )
                del value[key]
                value[repaired_key] = repaired_item
            else:
                value[key] = repaired_item
        return value
    if isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = sanitize_surrogates_in_place(item)
        return value
    if isinstance(value, tuple):
        return tuple(sanitize_surrogates_in_place(item) for item in value)
    return value
