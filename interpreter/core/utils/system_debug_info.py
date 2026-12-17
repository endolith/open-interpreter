import json
import os
import platform
import subprocess
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

import psutil
from rich import print as rich_print
from rich.markdown import Markdown

from .assemble_system_message import assemble_system_message


def get_python_version():
    return platform.python_version()


def get_pip_version():
    try:
        pip_version = subprocess.check_output(
            ["pip", "--version"]).decode().split()[1]
    except Exception as e:
        pip_version = str(e)
    return pip_version


def get_oi_version():
    try:
        oi_version_cmd = subprocess.check_output(
            ["interpreter", "--version"], text=True
        )
    except Exception as e:
        oi_version_cmd = str(e)
    try:
        pkg_ver = version("open-interpreter")
    except PackageNotFoundError:
        pkg_ver = None
    oi_version = oi_version_cmd.strip(), (pkg_ver.strip() if pkg_ver else None)
    return oi_version


def get_os_version():
    return platform.platform()


def get_cpu_info():
    return platform.processor()


def get_ram_info():
    vm = psutil.virtual_memory()
    used_ram_gb = vm.used / (1024**3)
    free_ram_gb = vm.free / (1024**3)
    total_ram_gb = vm.total / (1024**3)
    return f"{total_ram_gb:.2f} GB, used: {used_ram_gb:.2f}, free: {free_ram_gb:.2f}"


def _format_info_sections(sections):
    parts = []
    for title, body in sections:
        parts.append(f"### {title}\n\n----\n\n{body}\n\n----")
    return "\n\n".join(parts)


def _llm_prompt_sections_for_info(interpreter):
    """Full system prompt and tools payload as sent (or would be sent) to the model."""
    from ..llm.run_tool_calling_llm import build_request_tools

    base = assemble_system_message(interpreter)
    sections = []

    if interpreter.llm.supports_functions:
        system_content = base
        if interpreter.llm.tool_calling_instructions:
            system_content += "\n" + interpreter.llm.tool_calling_instructions
        sections.append(
            ("System message (`messages[0]`)", system_content or "(empty)")
        )

        tools = build_request_tools(interpreter, lmc_messages=interpreter.messages)
        tools_json = json.dumps(tools, indent=2)
        sections.append(
            (
                "Tools (`request.tools` JSON)",
                f"```json\n{tools_json}\n```",
            )
        )
    else:
        system_content = base
        if interpreter.llm.execution_instructions:
            system_content += "\n" + interpreter.llm.execution_instructions
        sections.append(
            ("System Message (text / markdown mode)", system_content or "(empty)")
        )

    return sections


def _messages_for_info(interpreter):
    messages_to_display = []
    for message in interpreter.messages:
        message = str(message.copy())
        if len(message) > 2000:
            message = message[:1000]
        messages_to_display.append(message)
    return messages_to_display


def _system_details_markdown():
    oi_version = get_oi_version()
    return f"""- Python Version: {get_python_version()}
- Pip Version: {get_pip_version()}
- Open-interpreter Version:
  - cmd: {oi_version[0]}
  - pkg: {oi_version[1]}
- OS Version and Architecture: {get_os_version()}
- CPU Info: {get_cpu_info()}
- RAM Info: {get_ram_info()}"""


def _sent_at_epoch(value):
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _conversation_date_range(interpreter, fallback):
    timestamps = []
    for message in getattr(interpreter, "messages", []) or []:
        if not isinstance(message, dict):
            continue
        timestamp = _sent_at_epoch(message.get("sent_at"))
        if timestamp is not None:
            timestamps.append(timestamp)
    if not timestamps:
        return fallback

    start = datetime.fromtimestamp(min(timestamps)).strftime("%B %d %Y %H:%M:%S")
    end = datetime.fromtimestamp(max(timestamps)).strftime("%B %d %Y %H:%M:%S")
    return start if start == end else f"{start} – {end}"


def _conversation_status_fields(interpreter):
    filename = getattr(interpreter, "conversation_filename", None)
    fallback_date = "—"

    if not getattr(interpreter, "conversation_history", True):
        title = "Conversation history disabled"
        file_path = "Conversation history disabled"
    elif not isinstance(filename, str) or not filename:
        title = "Not saved yet"
        file_path = "Not saved yet"
    else:
        base = filename[:-5] if filename.lower().endswith(".json") else filename
        title, sep, date_segment = base.partition("__")
        title = title.replace("_", " ").strip() or "(untitled)"
        if sep:
            fallback_date = date_segment.replace("_", " ").replace("-", ":")

        history_path = getattr(interpreter, "conversation_history_path", None)
        if isinstance(history_path, str) and history_path:
            file_path = os.path.join(history_path, filename)
        else:
            file_path = filename

    date_display = _conversation_date_range(interpreter, fallback_date)
    return title, date_display, file_path


def status_info(interpreter):
    """Short current-conversation summary for `%info`."""
    title, date_display, file_path = _conversation_status_fields(interpreter)
    messages = getattr(interpreter, "messages", []) or []
    return "\n".join(
        [
            "## Status",
            "",
            f"- Title: {title}",
            f"- Date range: {date_display}",
            f"- File: {file_path}",
            f"- Messages: {len(messages)}",
        ]
    )


def model_info(interpreter):
    """Model/provider details for `%info model`."""
    llm = getattr(interpreter, "llm", None)
    toolbox = getattr(interpreter, "toolbox", None)
    return "\n".join(
        [
            "## Model",
            "",
            f"- Model: {getattr(llm, 'model', 'unknown')}",
            f"- API base: {getattr(llm, 'api_base', None)}",
            f"- Offline: {getattr(interpreter, 'offline', False)}",
            f"- Vision: {getattr(llm, 'supports_vision', None)}",
            f"- Function calling: {getattr(llm, 'supports_functions', None)}",
            f"- Context window: {getattr(llm, 'context_window', None)}",
            f"- Max tokens: {getattr(llm, 'max_tokens', None)}",
            f"- Toolbox API: {getattr(toolbox, 'import_toolbox_api', None)}",
            f"- Auto run: {getattr(interpreter, 'auto_run', None)}",
        ]
    )


def system_details_info():
    """System-only details for `%info system`."""
    return f"## System\n\n{_system_details_markdown()}"


def prompt_info(interpreter):
    """System prompt and tools payload for `%info prompt`."""
    prompt_sections = _format_info_sections(_llm_prompt_sections_for_info(interpreter))
    return f"## LLM prompt (system + tools)\n\n{prompt_sections}"


def messages_info(interpreter):
    """Conversation transcript for `%info messages`."""
    return "## Conversation Messages\n\n" + "\n\n".join(_messages_for_info(interpreter))


def interpreter_info(interpreter):
    try:
        if interpreter.offline and interpreter.llm.api_base:
            try:
                curl = subprocess.check_output(
                    f"curl {interpreter.llm.api_base}")
            except Exception as e:
                curl = str(e)
        else:
            curl = "Not local"

        messages_to_display = _messages_for_info(interpreter)
        prompt_sections = _format_info_sections(_llm_prompt_sections_for_info(interpreter))

        return f"""
## Interpreter Info

- Vision: {interpreter.llm.supports_vision}
- Model: {interpreter.llm.model}
- Function calling: {interpreter.llm.supports_functions}
- Context window: {interpreter.llm.context_window}
- Max tokens: {interpreter.llm.max_tokens}
- Toolbox API: {interpreter.toolbox.import_toolbox_api}

- Auto run: {interpreter.auto_run}
- API base: {interpreter.llm.api_base}
- Offline: {interpreter.offline}

- Curl output: {curl}

## LLM prompt (system + tools)

{prompt_sections}

## Conversation Messages

""" + "\n\n".join(
            [str(m) for m in messages_to_display]
        )
    except:
        return "Error, couldn't get interpreter info"


def system_info(interpreter):
    markdown_content = f"""
## System Debug Info

{_system_details_markdown()}
{interpreter_info(interpreter)}
"""
    rich_print(Markdown(markdown_content))
