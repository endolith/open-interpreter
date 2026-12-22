"""Periodic model check-ins for long-running subprocess commands.

The model chooses whether a command should keep running or be killed based on
bounded incremental output, elapsed/silent time, and process-tree resource use.
The side-channel call is deliberately best-effort: a failed or malformed
response always means "wait" and never interrupts the command.
"""

import json
import math
import re
import time

from ..llm.utils.side_channel import complete_side_channel, summarize_history

DEFAULT_CHECK_IN_INTERVAL = 120.0
MIN_CHECK_IN_INTERVAL = 5.0
MAX_CHECK_IN_INTERVAL = 86400.0
MAX_CHECK_IN_OUTPUT_CHARS = 4000
MAX_CHECK_IN_COMMAND_CHARS = 4000
MAX_CHECK_IN_LOG_ENTRIES = 20
MAX_CHECK_IN_LOG_ENTRY_CHARS = 300

_CHECK_IN_SYSTEM_PROMPT = (
    "You are supervising a command that is still running on the user's machine. "
    "Decide whether to let it keep running or terminate the command and every "
    "process it started. Use kill only when the evidence shows it is stuck, "
    "runaway, or not doing what was intended. On wait, you may optionally set "
    "the next interval in seconds. Respond using exactly this shape:\n"
    "<check_in><decision>wait</decision><interval>180</interval></check_in>\n"
    "or\n"
    "<check_in><decision>kill</decision></check_in>\n"
    "Do not include any other text after the closing tag."
)


def normalize_check_in_interval(value, default=DEFAULT_CHECK_IN_INTERVAL):
    """Clamp an execute-tool interval; None uses default and non-positive disables."""
    if value is None:
        return default
    if isinstance(value, bool):
        return default
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(seconds):
        return default
    if seconds <= 0:
        return 0.0
    return min(max(seconds, MIN_CHECK_IN_INTERVAL), MAX_CHECK_IN_INTERVAL)


def normalize_check_in_override(value):
    """Return a clamped model-requested interval; zero disables further check-ins."""
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(seconds):
        return None
    if seconds <= 0:
        return 0.0
    return min(max(seconds, MIN_CHECK_IN_INTERVAL), MAX_CHECK_IN_INTERVAL)


def strip_hidden_traceback(content):
    """Apply the same traceback hiding Terminal applies before provider delivery."""
    if "@@@HIDE_TRACEBACK@@@" not in content:
        return content
    return "Stopping execution.\n\n" + content.split("@@@HIDE_TRACEBACK@@@")[-1].strip()


def format_bytes(value):
    """Format a byte count compactly for a one-line status entry."""
    value = float(max(value or 0, 0))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)}{unit}"
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}TB"


def collect_process_tree_metrics(root_pid, previous=None):
    """Return process-tree metrics plus state for the next sample.

    CPU percent is the delta in cumulative CPU seconds over the interval since
    ``previous`` divided by that interval. Cumulative per-PID CPU is retained
    for exited children so their work is not lost when they disappear from the
    live tree. IO and RSS describe the current tree.
    """
    now = time.monotonic()
    state = previous if isinstance(previous, dict) else None
    cpu_by_pid = dict(state.get("cpu_by_pid", {})) if state else {}
    prev_cpu = float(state.get("total_cpu", 0.0)) if state else 0.0
    prev_time = float(state.get("time", now)) if state else now

    try:
        import psutil
    except Exception:
        return {"available": False, "process_count": 0}, {
            "time": now,
            "total_cpu": prev_cpu,
            "cpu_by_pid": cpu_by_pid,
        }

    try:
        root = psutil.Process(root_pid)
        processes = [root] + root.children(recursive=True)
    except Exception:
        return {"available": False, "process_count": 0}, {
            "time": now,
            "total_cpu": prev_cpu,
            "cpu_by_pid": cpu_by_pid,
        }

    rss = 0
    io_read = 0
    io_write = 0
    seen = set()
    for process in processes:
        pid = getattr(process, "pid", None)
        if pid in seen:
            continue
        seen.add(pid)
        try:
            cpu_times = process.cpu_times()
            cpu_seconds = float(getattr(cpu_times, "user", 0.0)) + float(getattr(cpu_times, "system", 0.0))
            cpu_by_pid[pid] = max(float(cpu_by_pid.get(pid, 0.0)), cpu_seconds)
        except Exception:
            pass
        try:
            rss += int(process.memory_info().rss)
        except Exception:
            pass
        try:
            io = process.io_counters()
            io_read += int(getattr(io, "read_bytes", 0))
            io_write += int(getattr(io, "write_bytes", 0))
        except Exception:
            pass

    total_cpu = sum(cpu_by_pid.values())
    elapsed = max(now - prev_time, 0.001)
    cpu_percent = max(total_cpu - prev_cpu, 0.0) / elapsed * 100.0
    metrics = {
        "available": True,
        "process_count": len(seen),
        "cpu_percent": cpu_percent,
        "rss_bytes": rss,
        "io_read_bytes": io_read,
        "io_write_bytes": io_write,
    }
    return metrics, {
        "time": now,
        "total_cpu": total_cpu,
        "cpu_by_pid": cpu_by_pid,
    }


def format_metrics(metrics):
    """Render process metrics as one compact status fragment."""
    if not metrics or not metrics.get("available"):
        return "process metrics unavailable"
    return (
        f"{metrics.get('process_count', 0)} procs, "
        f"cpu {metrics.get('cpu_percent', 0.0):.0f}%, "
        f"rss {format_bytes(metrics.get('rss_bytes', 0))}, "
        f"io read {format_bytes(metrics.get('io_read_bytes', 0))} / "
        f"write {format_bytes(metrics.get('io_write_bytes', 0))}"
    )


def _redact_for_interpreter(interpreter, text):
    """Redact provider-bound text, failing closed when sanitization is required.

    A check-in is optional: if the configured sanitizer cannot run, we must not
    substitute the raw command or output. The caller turns this exception into
    a harmless wait decision.
    """
    from ..llm.utils.sanitize_secrets import redact_text, should_sanitize_for_model

    llm = getattr(interpreter, "llm", None)
    model = getattr(llm, "model", "") if llm is not None else ""
    setting = getattr(llm, "sanitize_secrets", "auto") if llm is not None else "auto"
    if not should_sanitize_for_model(model, setting):
        return text
    return redact_text(text, announce=False)


def redact_check_in_text(interpreter, text):
    """Redact check-in output before any length bound removes its prefix."""
    return _redact_for_interpreter(interpreter, text)


def build_check_in_messages(
    interpreter,
    *,
    command,
    language,
    output_since_last,
    output_truncated,
    elapsed,
    silent,
    metrics,
    check_number,
):
    """Build the summarized prompt for one check-in side-channel call."""
    def redact(text):
        return _redact_for_interpreter(interpreter, text)

    history = summarize_history(interpreter, redact=redact)
    output_text = output_since_last or "(no new output since last check-in)"
    if output_truncated:
        output_text += "\n[bounded: showing only the tail of new output]"
    output_text = redact(output_text)
    command_text = redact(command)
    if len(command_text) > MAX_CHECK_IN_COMMAND_CHARS:
        command_text = (
            command_text[:MAX_CHECK_IN_COMMAND_CHARS]
            + "\n[bounded: command truncated]"
        )
    context = (
        f"Recent conversation (summarized):\n{history}\n\n"
        f"Command ({language}):\n```{language}\n{command_text}\n```\n\n"
        f"Check-in #{check_number} while the command is still running.\n"
        f"Elapsed: {elapsed:.1f}s\n"
        f"Time since last new output: {silent:.1f}s\n"
        f"Process tree: {format_metrics(metrics)}\n\n"
        f"New output since the previous check-in:\n{output_text}"
    )
    return [
        {"role": "system", "type": "message", "content": _CHECK_IN_SYSTEM_PROMPT},
        {"role": "user", "type": "message", "content": context},
    ]


def parse_check_in_response(response):
    """Parse a complete wait/kill instruction; malformed replies are a wait."""
    text = (response or "").strip()
    if not text:
        return "wait", None

    tagged = re.fullmatch(
        r"<check_in>\s*<decision>\s*(wait|kill)\s*</decision>"
        r"\s*(?:<interval>\s*([0-9]+(?:\.[0-9]+)?)\s*</interval>\s*)?</check_in>",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if tagged:
        interval = float(tagged.group(2)) if tagged.group(2) is not None else None
        return tagged.group(1).lower(), interval

    # Accept the bare decision tag only when it is the complete response (for
    # compatibility with older prompts). A kill tag embedded in prose or an
    # otherwise invalid check-in is not a valid instruction.
    bare = re.fullmatch(
        r"<decision>\s*(wait|kill)\s*</decision>",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if bare:
        return bare.group(1).lower(), None

    try:
        payload = json.loads(text)
    except Exception:
        return "wait", None
    if not isinstance(payload, dict):
        return "wait", None
    candidate = str(payload.get("decision", "")).strip().lower()
    if candidate not in ("wait", "kill"):
        return "wait", None
    return candidate, payload.get("interval")


def request_check_in(
    interpreter,
    *,
    command,
    language,
    output_since_last,
    output_truncated,
    elapsed,
    silent,
    metrics,
    check_number,
):
    """Ask the model for a decision; any failure becomes a harmless wait."""
    try:
        messages = build_check_in_messages(
            interpreter,
            command=command,
            language=language,
            output_since_last=output_since_last,
            output_truncated=output_truncated,
            elapsed=elapsed,
            silent=silent,
            metrics=metrics,
            check_number=check_number,
        )
        response = complete_side_channel(interpreter, messages)
        decision, interval = parse_check_in_response(response)
        return {"decision": decision, "interval": interval, "error": None}
    except (Exception, SystemExit) as exc:
        # Route initialization calls exit() when provider setup fails. Treat
        # that as a failed check-in instead of killing the worker before it
        # clears pending state; caller cancellation is BaseException and
        # still propagates.
        return {"decision": "wait", "interval": None, "error": type(exc).__name__}


def format_check_in_status(
    *,
    elapsed,
    silent,
    new_output_chars,
    metrics,
    decision,
    next_interval,
    error=None,
):
    """Build the ephemeral one-line status shown while the command runs."""
    output_part = f"{format_bytes(new_output_chars)} new output"
    if not new_output_chars:
        output_part = "no new output"
    if error:
        outcome = f"check-in failed ({error}); waiting"
    elif decision == "kill":
        outcome = "kill"
    else:
        outcome = f"wait; next in {next_interval:.0f}s"
    return f"[check-in after {elapsed:.0f}s ({silent:.0f}s silent), {output_part}; {format_metrics(metrics)}] {outcome}"


def format_check_in_log_entry(
    *,
    elapsed,
    silent,
    new_output_chars,
    metrics,
    decision,
    next_interval,
    error=None,
):
    """Build one bounded log line for the final command result."""
    output_part = "no new output" if not new_output_chars else f"{format_bytes(new_output_chars)} new output"
    if error:
        outcome = f"failed ({error}), waited"
    elif decision == "kill":
        outcome = "kill"
    else:
        outcome = f"wait (next {next_interval:.0f}s)"
    entry = f"- at {elapsed:.0f}s ({silent:.0f}s silent, {output_part}; {format_metrics(metrics)}): {outcome}"
    if len(entry) > MAX_CHECK_IN_LOG_ENTRY_CHARS:
        entry = entry[: MAX_CHECK_IN_LOG_ENTRY_CHARS - 3] + "..."
    return entry


def format_check_in_log(entries, total_count=None):
    """Render the bounded check-in log appended to the command tool result."""
    if not entries:
        return ""
    total = total_count if total_count is not None else len(entries)
    omitted = max(total - len(entries), 0)
    lines = []
    if omitted:
        lines.append(f"[{omitted} earlier check-in(s) omitted]")
    lines.extend(entries)
    return "\n[Check-ins]\n" + "\n".join(lines) + "\n"
