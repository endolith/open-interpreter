def truncate_output(data, max_output_chars=2800, add_scrollbars=False):
    if max_output_chars <= 0:
        raise ValueError(
            f"max_output must be a positive integer, got {max_output_chars!r}"
        )

    # if "@@@DO_NOT_TRUNCATE@@@" in data:
    #     return data

    needs_truncation = False

    # Calculate how much to show from start and end
    chars_per_end = max_output_chars // 2

    message = (f"Output truncated ({len(data):,} characters total). "
               f"Showing {chars_per_end:,} characters from start/end. "
               "To handle large outputs, store result in python var first "
               "`result = command()` then `computer.ai.summarize(result)` for "
               "a summary, search with `result.find('text')`, "
               "repeat shell commands with wc/grep/sed, etc. or break it down "
               "into smaller steps.\n\n")

    # add_scrollbars is retained for its callers but no longer appends a
    # get_last_output() hint: that function was never defined (its terminal.py
    # definition is guarded by `if False`), so the hint promised the model a
    # way out that raised NameError (issue #278).

    # Remove previous truncation message if it exists
    if data.startswith(message):
        data = data[len(message) :]
        needs_truncation = True

    # If data exceeds max length, truncate it and add message
    if len(data) > max_output_chars or needs_truncation:
        first_part = data[:chars_per_end]
        last_part = data[-chars_per_end:] if chars_per_end else ""
        data = message + first_part + "\n[...]\n" + last_part

    return data
