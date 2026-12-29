import json
import os
import subprocess
import sys
import time
from datetime import datetime

from ..core.llm.utils.stream_usage import format_last_usage_markdown
from .utils.count_tokens import count_messages_tokens
from .utils.downloads_path import get_downloads_path
from .utils.export_to_markdown import export_to_markdown


def handle_undo(self, arguments):
    # Removes all messages after the most recent user entry (and the entry itself).
    # Therefore user can jump back to the latest point of conversation.
    # Also gives a visual representation of the messages removed.
    #
    # Messages with source != "user" (e.g. source="terminal" for
    # "[User declined to run this code.]") are UI-injected and are NOT
    # treated as undo boundaries; we roll back to the last real user input.

    if len(self.messages) == 0:
        return
    def should_preserve_terminal_message(message):
        # Only preserve conversation-resume alerts.
        # Other terminal-injected entries (e.g. declined-run markers) are
        # transient workflow artifacts and should be undoable.
        return (
            message.get("source") == "terminal"
            and message.get("format") == "system_alert"
            and message.get("alert_kind") == "conversation_resumed"
        )

    trailing_preserved_messages = []
    while self.messages and should_preserve_terminal_message(self.messages[-1]):
        trailing_preserved_messages.insert(0, self.messages.pop())

    # At most one resume alert should remain attached after undo; older copies
    # are redundant and were stacking when this list had multiple entries.
    if len(trailing_preserved_messages) > 1:
        trailing_preserved_messages = [trailing_preserved_messages[-1]]

    # Find the index of the last real user entry (role=user, source absent or "user")
    last_user_index = None
    for i, message in enumerate(self.messages):
        if message.get("role") == "user" and message.get("source", "user") == "user":
            last_user_index = i

    removed_messages = []

    # Remove all messages after the last 'role': 'user'
    if last_user_index is not None:
        removed_messages = self.messages[last_user_index:]
        self.messages = self.messages[:last_user_index]
    self.messages.extend(trailing_preserved_messages)

    print("")  # Aesthetics.

    # Print out a preview of what messages were removed.
    for message in removed_messages:
        if message.get("source") == "terminal":
            continue
        msg_type = message.get("type")
        role = message.get("role")
        label = "entry"

        if role == "user" and msg_type == "message":
            label = "user message"
        elif role == "assistant" and msg_type == "message":
            label = "assistant message"
        elif msg_type == "code":
            label = "assistant code block"
        elif msg_type == "console":
            if message.get("format") == "output":
                label = "tool output"
            else:
                label = "console entry"
        elif role == "tool":
            label = "tool message"
        elif "function_call" in message:
            label = "code block"

        if "content" in message and message["content"] is not None:
            # Single-line preview only: newlines break Rich Markdown inline code spans,
            # so a line like "# ..." would be parsed as a heading outside the code.
            preview = " ".join(str(message["content"]).split())
            preview = preview.replace("`", "'")
            preview = preview[:30] + "..."
            self.display_message(f"**Removed {label}:** `\"{preview}\"`")
        else:
            self.display_message(f"**Removed {label}.**")

    print("")  # Aesthetics.


def handle_help(self, arguments):
    commands_description = {
        "%% [commands]": "Run commands in system shell",
        "%verbose [true/false]": "Toggle verbose mode. Without arguments or with 'true', it enters verbose mode. With 'false', it exits verbose mode.",
        "%auto_run [true/false]": "Toggle whether code runs without confirmation. Without arguments or with 'true', it enters auto_run mode. With 'false', it exits auto_run mode.",
        "%model [model-name]": "Show the current model, or switch to a different model without clearing the conversation.",
        "%reset": "Resets the current session.",
        "%undo": "Remove previous messages and its response from the message history.",
        "%save_message [path]": "Saves messages to a specified JSON path. If no path is provided, it defaults to 'messages.json'.",
        "%load_message [path]": "Loads messages from a specified JSON path. If no path is provided, it defaults to 'messages.json'.",
        "%tokens [prompt]": "EXPERIMENTAL: Calculate the tokens used by the next request based on the current conversation's messages and estimate the cost of that request; optionally provide a prompt to also calculate the tokens used by that prompt and the total amount of tokens that will be sent with the next request",
        "%usage": "Show token usage for the last model response (same as one API call in plain chat; if tools ran, shows only the final model call of that reply)",
        "%help": "Show this help message.",
        "%info": "Show current conversation status (same as `%info status`).",
        "%info status": "Show conversation title, date range, saved path, and message count.",
        "%info model": "Show model, API base, offline, context/max tokens, vision, function calling.",
        "%info system": "Show Python, pip, Open Interpreter, OS, CPU, and RAM information.",
        "%info prompt": "Show the full system message and tools JSON sent to the model.",
        "%info messages": "Show the conversation transcript.",
        "%info full": "Show the full system and interpreter debug report (alias: `%info all`).",
        "%jupyter": "Export the conversation to a Jupyter notebook file",
        "%markdown [path]": "Export the conversation to a specified Markdown path. If no path is provided, it will be saved to the Downloads folder with a generated conversation name.",
        "%markdown_final [path]": "Export the conversation to Markdown without the model's reasoning blocks, leaving only the final answers and code. Path behavior is the same as %markdown.",
        "%rename [title]": "Rename the saved conversation JSON on disk. With no title, the model generates one from the full chat (like the automatic title). With text, that string becomes the filename prefix directly.",
        "%width": "Show current terminal width/height and re-detect if needed.",
    }

    base_message = ["> **Available Commands:**\n\n"]

    # Add each command and its description to the message
    for cmd, desc in commands_description.items():
        base_message.append(f"- `{cmd}`: {desc}\n")

    additional_info = [
        "\n\nFor further assistance, please join our community Discord or consider contributing to the project's development."
    ]

    # Combine the base message with the additional info
    full_message = base_message + additional_info

    self.display_message("".join(full_message))


def handle_verbose(self, arguments=None):
    if arguments == "" or arguments == "true":
        self.display_message("> Entered verbose mode")
        print("\n\nCurrent messages:\n")
        for message in self.messages:
            message = message.copy()
            if message["type"] == "image" and message.get("format") not in [
                "path",
                "description",
            ]:
                message["content"] = (
                    message["content"][:30] + "..." + message["content"][-30:]
                )
            print(message, "\n")
        print("\n")
        self.verbose = True
    elif arguments == "false":
        self.display_message("> Exited verbose mode")
        self.verbose = False
    else:
        self.display_message("> Unknown argument to verbose command.")


def handle_debug(self, arguments=None):
    if arguments == "" or arguments == "true":
        self.display_message("> Entered debug mode")
        print("\n\nCurrent messages:\n")
        for message in self.messages:
            message = message.copy()
            if message["type"] == "image" and message.get("format") not in [
                "path",
                "description",
            ]:
                message["content"] = (
                    message["content"][:30] + "..." + message["content"][-30:]
                )
            print(message, "\n")
        print("\n")
        self.debug = True
    elif arguments == "false":
        self.display_message("> Exited verbose mode")
        self.debug = False
    else:
        self.display_message("> Unknown argument to debug command.")


def handle_auto_run(self, arguments=None):
    if arguments == "" or arguments == "true" or arguments == "all":
        self.display_message("> Entered auto_run mode (all)")
        self.auto_run_mode = "all"
    elif arguments == "false" or arguments == "prompt":
        self.display_message("> Exited auto_run mode (prompt)")
        self.auto_run_mode = "prompt"
    elif arguments == "allowlist":
        self.display_message("> Entered auto_run mode (allowlist)")
        self.auto_run_mode = "allowlist"
    else:
        self.display_message("> Unknown argument to auto_run command.")


def handle_model(self, arguments):
    requested = (arguments or "").strip()
    current_model = self.llm.model

    if not requested:
        self.display_message(
            f"> Current model: `{current_model}`\n\n"
            "Use `%model <model-name>` to switch models."
        )
        return

    if (
        any(ch.isspace() for ch in requested)
        or not requested.isprintable()
        or requested.startswith("/")
        or requested.endswith("/")
        or "//" in requested
    ):
        self.display_message(
            f"> Invalid model name: `{requested}`. "
            "Use a single model name with no whitespace or empty path segments. "
            f"Current model is still `{current_model}`."
        )
        return

    if requested == current_model:
        self.display_message(f"> Already using model `{requested}`.")
        return

    self.llm.model = requested
    update_kernel_model = getattr(
        getattr(self, "terminal", None), "update_injected_kernel_model", None
    )
    if callable(update_kernel_model):
        update_kernel_model()
    self.display_message(f"> Model set to `{self.llm.model}`")


def handle_info(self, arguments):
    from ..core.utils import system_debug_info

    section = (arguments or "").strip().lower()
    if section in ("", "status"):
        self.display_message(system_debug_info.status_info(self))
    elif section == "model":
        self.display_message(system_debug_info.model_info(self))
    elif section == "system":
        self.display_message(system_debug_info.system_details_info())
    elif section == "prompt":
        self.display_message(system_debug_info.prompt_info(self))
    elif section == "messages":
        self.display_message(system_debug_info.messages_info(self))
    elif section in ("full", "all"):
        system_debug_info.system_info(self)
    else:
        self.display_message(
            f"> Unknown `%info` section: `{section}`. "
            "Use `status`, `model`, `system`, `prompt`, `messages`, or `full`."
        )


def handle_reset(self, arguments):
    self.reset()
    self.display_message("> Reset Done")


def handle_width(self, arguments):
    import shutil
    import os

    try:
        os_size = os.get_terminal_size()
    except Exception as e:
        os_size = f"Error: {e}"

    shutil_size = shutil.get_terminal_size()
    env_cols = os.environ.get("COLUMNS")
    env_lines = os.environ.get("LINES")

    output = [
        "> **Terminal Dimensions Check:**\n",
        f"- `shutil.get_terminal_size()`: {shutil_size.columns}x{shutil_size.lines}",
        f"- `os.get_terminal_size()`: {os_size}",
        f"- Environment `COLUMNS`: {env_cols}",
        f"- Environment `LINES`: {env_lines}",
    ]

    if env_cols or env_lines:
        output.append(
            "\n> *Note: Environment variables (COLUMNS/LINES) can override auto-detection and prevent updates when you resize.*"
        )

    self.display_message("\n".join(output))


def default_handle(self, arguments):
    self.display_message("> Unknown command")
    handle_help(self, arguments)


def handle_save_message(self, json_path):
    if json_path == "":
        json_path = "messages.json"
    if not json_path.endswith(".json"):
        json_path += ".json"
    with open(json_path, "w") as f:
        json.dump(self.messages, f, indent=2)

    self.display_message(f"> messages json export to {os.path.abspath(json_path)}")


def handle_load_message(self, json_path):
    if json_path == "":
        json_path = "messages.json"
    if not json_path.endswith(".json"):
        json_path += ".json"
    with open(json_path, "r") as f:
        self.messages = json.load(f)
    # The loaded messages are a different conversation from the one that was
    # open, and the autosave name belongs to that one. Drop it with the
    # messages it named, as `reset()` does, or the next turn writes the loaded
    # conversation over the one we left.
    self.conversation_filename = None

    resume_idxs = [
        i
        for i, m in enumerate(self.messages)
        if m.get("alert_kind") == "conversation_resumed"
    ]
    if len(resume_idxs) > 1:
        drop = set(resume_idxs[:-1])
        self.messages = [m for i, m in enumerate(self.messages) if i not in drop]

    from .terminal_interface import _seed_readline_history_from_messages

    _seed_readline_history_from_messages(self.messages)

    self.display_message(f"> messages json loaded from {os.path.abspath(json_path)}")


def handle_last_usage(self, arguments):
    usage = self.llm.last_completion_usage
    if not usage:
        self.display_message(
            "> No usage recorded yet. Send a message to the model first.\n\n"
            "If this stays empty, your provider may omit usage on the stream "
            "(OpenAI-compatible APIs often need `stream_options.include_usage`)."
        )
        return
    self.display_message(format_last_usage_markdown(usage))


def handle_count_tokens(self, prompt):
    messages = [{"role": "system", "message": self.system_message}] + self.messages

    outputs = []

    if len(self.messages) == 0:
        (conversation_tokens, conversation_cost) = count_messages_tokens(
            messages=messages, model=self.llm.model
        )
    else:
        (conversation_tokens, conversation_cost) = count_messages_tokens(
            messages=messages, model=self.llm.model
        )

    outputs.append(
        (
            f"> Tokens sent with next request as context: {conversation_tokens} (Estimated Cost: ${conversation_cost})"
        )
    )

    if prompt:
        (prompt_tokens, prompt_cost) = count_messages_tokens(
            messages=[prompt], model=self.llm.model
        )
        outputs.append(
            f"> Tokens used by this prompt: {prompt_tokens} (Estimated Cost: ${prompt_cost})"
        )

        total_tokens = conversation_tokens + prompt_tokens
        total_cost = conversation_cost + prompt_cost

        outputs.append(
            f"> Total tokens for next request with this prompt: {total_tokens} (Estimated Cost: ${total_cost})"
        )

    outputs.append(
        f"**Note**: This functionality is currently experimental and may not be accurate. Please report any issues you find to the [Open Interpreter GitHub repository](https://github.com/endolith/open-interpreter)."
    )

    self.display_message("\n".join(outputs))


def install_and_import(package):
    module = None
    try:
        module = __import__(package)
    except ImportError:
        try:
            # Install the package silently with pip
            print("")
            print(f"Installing {package}...")
            print("")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", package],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            module = __import__(package)
        except subprocess.CalledProcessError:
            # If pip fails, try pip3
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip3", "install", package],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                module = __import__(package)
            except subprocess.CalledProcessError:
                print(f"Failed to install package {package}.")
                # module stays None: the finally below skips the export and
                # the trailing return hands back None.
    finally:
        if module is not None:
            globals()[package] = module
    return module


def jupyter(self, arguments):
    # Dynamically install nbformat if not already installed
    nbformat = install_and_import("nbformat")
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

    downloads = get_downloads_path()
    current_time = datetime.now()
    formatted_time = current_time.strftime("%m-%d-%y-%I%M%p")
    filename = f"open-interpreter-{formatted_time}.ipynb"
    notebook_path = os.path.join(downloads, filename)
    nb = new_notebook()
    cells = []

    for msg in self.messages:
        if msg["role"] == "user" and msg["type"] == "message":
            # Prefix user messages with '>' to render them as block quotes, so they stand out
            content = f"> {msg['content']}"
            cells.append(new_markdown_cell(content))
        elif msg["role"] == "assistant" and msg["type"] == "message":
            cells.append(new_markdown_cell(msg["content"]))
        elif msg["type"] == "code":
            # Handle the language of the code cell
            if "format" in msg and msg["format"]:
                language = msg["format"]
            else:
                language = "python"  # Default to Python if no format specified
            code_cell = new_code_cell(msg["content"])
            code_cell.metadata.update({"language": language})
            cells.append(code_cell)

    nb["cells"] = cells

    with open(notebook_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print("")
    self.display_message(
        f"Jupyter notebook file exported to {os.path.abspath(notebook_path)}"
    )


def handle_rename_conversation(self, arguments):
    title = arguments.strip()
    if title:
        self.rename_conversation_file_from_llm_title(manual_title=title)
    else:
        self.rename_conversation_file_from_llm_title(use_full_transcript=True)
    print("")


def markdown(self, export_path: str):
    # If it's an empty conversations
    if len(self.messages) == 0:
        print("No messages to export.")
        return

    # If user doesn't specify the export path, then save under the default Downloads folder
    if not export_path:
        # There is no conversation file to name the export after until the
        # autosave has run: conversation_history may be off, or the messages
        # were just loaded or reset.
        if not self.conversation_filename:
            print(
                "No conversation file to name the export after. "
                "Pass a path: %markdown path/to/export.md"
            )
            return
        export_path = os.path.join(
            get_downloads_path(), self.conversation_filename[:-4] + "md"
        )

    export_to_markdown(self.messages, export_path)


def markdown_final(self, export_path: str):
    # Same as %markdown, but skips the model's reasoning/thinking blocks so the
    # exported conversation contains only the final answers and code.
    if len(self.messages) == 0:
        print("No messages to export.")
        return

    if not export_path:
        export_path = os.path.join(
            get_downloads_path(), self.conversation_filename[:-4] + "md"
        )

    export_to_markdown(self.messages, export_path, include_reasoning=False)


def handle_magic_command(self, user_input):
    # Handle shell
    if user_input.startswith("%%"):
        code = user_input[2:].strip()
        import platform

        lang = "cmd" if platform.system() == "Windows" else "bash"
        self.toolbox.run(lang, code, stream=False, display=True)
        print("")
        return

    # split the command into the command and the arguments, by the first whitespace
    switch = {
        "help": handle_help,
        "verbose": handle_verbose,
        "debug": handle_debug,
        "auto_run": handle_auto_run,
        "model": handle_model,
        "reset": handle_reset,
        "save_message": handle_save_message,
        "load_message": handle_load_message,
        "undo": handle_undo,
        "tokens": handle_count_tokens,
        "usage": handle_last_usage,
        "info": handle_info,
        "jupyter": jupyter,
        "markdown": markdown,
        "markdown_final": markdown_final,
        "rename": handle_rename_conversation,
        "width": handle_width,
    }

    user_input = user_input[1:].strip()  # Capture the part after the `%`
    command = user_input.split(" ")[0]
    arguments = user_input[len(command) :].strip()

    if command == "debug":
        print(
            "\n`%debug` / `--debug_mode` has been renamed to `%verbose` / `--verbose`.\n"
        )
        time.sleep(1.5)
        command = "verbose"

    action = switch.get(
        command, default_handle
    )  # Get the function from the dictionary, or default_handle if not found
    action(self, arguments)  # Execute the function
