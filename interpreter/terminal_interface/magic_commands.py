import contextlib
import contextvars
import errno
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime

from ..core.utils.filesystem_path import (
    filesystem_absolute_path,
    replacement_file_mode,
    require_traversable_directory,
    tempfile_directory,
)
from ..core.utils.system_debug_info import system_info
from .utils.count_tokens import count_messages_tokens
from .utils.export_to_markdown import export_to_markdown

# Per-invocation rename outcome for KeyboardInterrupt handling without a shared
# interpreter-wide flag that a concurrent rename could overwrite.
_conversation_rename_state = contextvars.ContextVar(
    "conversation_rename_state", default=None
)


def _copy_export_acl(existing_path, temp_path):
    """Preserve named ACL grants when an export replaces an existing file.

    ``os.replace`` publishes a fresh inode, so copying only mode bits drops
    POSIX ACL entries. Copy ACL attributes before publication; if an existing
    ACL cannot be transferred, fail before replacing the target.
    """
    listxattr = getattr(os, "listxattr", None)
    getxattr = getattr(os, "getxattr", None)
    setxattr = getattr(os, "setxattr", None)
    if listxattr is None or getxattr is None or setxattr is None:
        return
    try:
        try:
            names = listxattr(existing_path, follow_symlinks=False)
        except TypeError:
            names = listxattr(existing_path)
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.ENODATA, errno.ENOTSUP):
            return
        raise
    for name in names:
        if "acl" not in name.lower():
            continue
        try:
            try:
                value = getxattr(existing_path, name, follow_symlinks=False)
            except TypeError:
                value = getxattr(existing_path, name)
            try:
                setxattr(temp_path, name, value, follow_symlinks=False)
            except TypeError:
                setxattr(temp_path, name, value)
        except OSError as exc:
            if exc.errno == errno.ENODATA:
                continue
            raise


def handle_undo(self, arguments):
    # Removes all messages after the most recent user entry (and the entry itself).
    # Therefore user can jump back to the latest point of conversation.
    # Also gives a visual representation of the messages removed.

    if len(self.messages) == 0:
        return
    # Find the index of the last 'role': 'user' entry
    last_user_index = None
    for i, message in enumerate(self.messages):
        if message.get("role") == "user":
            last_user_index = i

    removed_messages = []

    # Remove all messages after the last 'role': 'user'
    if last_user_index is not None:
        removed_messages = self.messages[last_user_index:]
        self.messages = self.messages[:last_user_index]

    print("")  # Aesthetics.

    # Print out a preview of what messages were removed.
    for message in removed_messages:
        if "content" in message and message["content"] != None:
            self.display_message(
                f"**Removed message:** `\"{message['content'][:30]}...\"`"
            )
        elif "function_call" in message:
            self.display_message(
                f"**Removed codeblock**"
            )  # TODO: Could add preview of code removed here.

    print("")  # Aesthetics.


def handle_help(self, arguments):
    commands_description = {
        "%% [commands]": "Run commands in system shell",
        "%verbose [true/false]": "Toggle verbose mode. Without arguments or with 'true', it enters verbose mode. With 'false', it exits verbose mode.",
        "%auto_run [true/false]": "Toggle whether code runs without confirmation. Without arguments or with 'true', it enters auto_run mode. With 'false', it exits auto_run mode.",
        "%reset": "Resets the current session.",
        "%undo": "Remove previous messages and its response from the message history.",
        "%save_message [path]": "Saves messages to a specified JSON path. If no path is provided, it defaults to 'messages.json'.",
        "%load_message [path]": "Loads messages from a specified JSON path. If no path is provided, it defaults to 'messages.json'.",
        "%tokens [prompt]": "EXPERIMENTAL: Calculate the tokens used by the next request based on the current conversation's messages and estimate the cost of that request; optionally provide a prompt to also calculate the tokens used by that prompt and the total amount of tokens that will be sent with the next request",
        "%help": "Show this help message.",
        "%info": "Show system and interpreter information",
        "%jupyter": "Export the conversation to a Jupyter notebook file",
        "%markdown [path]": "Export the conversation to a specified Markdown path. If no path is provided, it will be saved to the Downloads folder with a generated conversation name.",
        "%rename [title]": "Rename the saved conversation JSON on disk. With no title, the model generates one from the available transcript (using the same filtering as automatic titling, but it can include more of the conversation: up to 250,000 characters versus 12,000 for automatic titling). With text, that title is sanitized into a filename and may be shortened to fit the filesystem limit.",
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
    if arguments == "" or arguments == "true":
        self.display_message("> Entered auto_run mode")
        self.auto_run = True
    elif arguments == "false":
        self.display_message("> Exited auto_run mode")
        self.auto_run = False
    else:
        self.display_message("> Unknown argument to auto_run command.")


def handle_info(self, arguments):
    system_info(self)


def handle_reset(self, arguments):
    self.reset()
    self.display_message("> Reset Done")


def default_handle(self, arguments):
    self.display_message("> Unknown command")
    handle_help(self, arguments)


def handle_save_message(self, json_path):
    if json_path == "":
        json_path = "messages.json"
    if not json_path.endswith(".json"):
        json_path += ".json"

    reserve = getattr(self, "_reserve_conversation_path", None)
    if not callable(reserve):
        # Lightweight interpreter stubs used by embedders/tests predate the
        # history publication protocol; keep the plain export working.
        with open(json_path, "w") as f:
            json.dump(self.messages, f, indent=2)
        self.display_message(
            f"> messages json export to {os.path.abspath(json_path)}"
        )
        return

    export_path = filesystem_absolute_path(json_path)
    # The former in-place open("w") followed an existing leaf symlink and
    # updated its target. Keep that contract instead of replacing the alias,
    # then pin the target's parent so a repointed directory cannot move the
    # temp file and publication to another folder.
    if os.path.islink(export_path):
        export_path = os.path.realpath(export_path)
    export_directory = os.path.dirname(export_path)
    try:
        require_traversable_directory(export_directory)
    except OSError as exc:
        self.display_message(
            f"> Could not export messages to {export_path}: {exc}"
        )
        return
    export_directory = os.path.realpath(export_directory)
    export_path = os.path.join(export_directory, os.path.basename(export_path))
    try:
        reservation_path = reserve(export_path)
    except OSError as exc:
        self.display_message(
            f"> Could not export messages to {export_path}: {exc}"
        )
        return
    if reservation_path is None:
        self.display_message(
            "> Export target is being written by another process; choose a "
            "different path."
        )
        return
    reservation_content = None
    temp_path = None
    staged_identity = None
    existing_identity = None
    try:
        reservation_content = getattr(reservation_path, "content", None)
        if reservation_content is None:
            reservation_content = getattr(
                self, "_reservation_file_content", lambda _path: None
            )(reservation_path)
        try:
            fd, temp_path = tempfile.mkstemp(
                prefix=".tmp-",
                suffix=".tmp",
                dir=tempfile_directory(export_directory),
            )
            try:
                file_obj = os.fdopen(fd, "w", encoding="utf-8")
            except BaseException:
                os.close(fd)
                raise
            with file_obj as f:
                json.dump(self.messages, f, indent=2)
                temp_stat = os.fstat(f.fileno())
            file_identity = (temp_stat.st_dev, temp_stat.st_ino)
            staged_identity = file_identity
            existing_stat = None
            if os.path.lexists(export_path):
                existing_stat = os.stat(export_path)
                existing_identity = (existing_stat.st_dev, existing_stat.st_ino)
                if os.name != "nt" and not os.access(export_path, os.W_OK):
                    self.display_message(
                        "> Export target is read-only; not overwriting it."
                    )
                    return
                try:
                    os.chmod(
                        temp_path,
                        replacement_file_mode(existing_stat, temp_stat),
                    )
                except OSError:
                    pass
                try:
                    _copy_export_acl(export_path, temp_path)
                except OSError as exc:
                    self.display_message(
                        "> Export target has an ACL that could not be preserved; "
                        f"not overwriting it: {exc}"
                    )
                    return
            adopt = getattr(self, "_adopt_exported_conversation_identity", None)
            try:
                os.replace(temp_path, export_path)
                temp_path = None
                if callable(adopt):
                    adopt(export_path, existing_identity, file_identity)
            except BaseException:
                # Ctrl-C can land after replace committed but before adoption.
                # Reconcile while the destination reservation is still held,
                # only if the staged inode is actually the destination.
                if staged_identity is not None and callable(adopt):
                    try:
                        destination_stat = os.stat(export_path)
                    except OSError:
                        pass
                    else:
                        if (
                            destination_stat.st_dev,
                            destination_stat.st_ino,
                        ) == staged_identity:
                            adopt(export_path, existing_identity, staged_identity)
                raise
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
    finally:
        if reservation_content is not None:
            owned_release = getattr(
                self, "_release_owned_conversation_reservation", None
            )
            if callable(owned_release):
                owned_release(reservation_path, reservation_content)
            else:
                release = getattr(self, "_release_conversation_reservation", None)
                if callable(release):
                    release(reservation_path)
        else:
            release = getattr(self, "_release_conversation_reservation", None)
            if callable(release):
                release(reservation_path)

    self.display_message(
        f"> messages json export to {export_path}"
    )


def handle_load_message(self, json_path):
    if json_path == "":
        json_path = "messages.json"
    if not json_path.endswith(".json"):
        json_path += ".json"
    with open(json_path, "r") as f:
        messages = json.load(f)
    # An automatic title request may be checking `conversation_filename` in
    # another thread. Replace the conversation's state under the same lock so
    # the title request cannot hand the old file's new name to this
    # conversation.
    terminal_lock = getattr(
        getattr(getattr(self, "computer", None), "terminal", None),
        "_run_lock",
        None,
    )
    if not hasattr(type(terminal_lock), "__enter__"):
        terminal_lock = None
    with terminal_lock or contextlib.nullcontext():
        invalidate = getattr(
            getattr(getattr(self, "computer", None), "terminal", None),
            "invalidate_pending_runs",
            None,
        )
        if callable(invalidate):
            invalidate()
        with self._conversation_lock:
            self.messages = messages
            # The loaded messages are a different conversation from the one that was
            # open, and the autosave name belongs to that one. Drop it with the
            # messages it named, as `reset()` does, or the next turn writes the loaded
            # conversation over the one we left.
            self.conversation_filename = None
            self._conversation_owner = None
            self._conversation_lifecycle = object()
            self.responding = False
            # The loaded messages are a new conversation for title purposes too, so
            # the old conversation's one-attempt flag must not suppress its title.
            self._conversation_title_upgraded = False

    self.display_message(f"> messages json loaded from {os.path.abspath(json_path)}")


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


def get_downloads_path():
    if os.name == "nt":
        # For Windows
        downloads = os.path.join(os.environ["USERPROFILE"], "Downloads")
    else:
        # For MacOS and Linux
        downloads = os.path.join(os.path.expanduser("~"), "Downloads")
        # For some GNU/Linux distros, there's no '~/Downloads' dir by default
        if not os.path.exists(downloads):
            os.makedirs(downloads)
    return downloads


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
    rename_state = {"committed": False}
    token = _conversation_rename_state.set(rename_state)
    try:
        if title:
            self.rename_conversation_file_from_llm_title(manual_title=title)
        else:
            self.rename_conversation_file_from_llm_title(use_full_transcript=True)
    except KeyboardInterrupt as exc:
        # A cancel while waiting for title generation returns to the prompt
        # instead of tearing down the session. Once this invocation reports that
        # the move committed, an interrupt during the final message is not a
        # cancel.
        committed = rename_state["committed"] or getattr(
            exc, "rename_committed", False
        )
        if not committed:
            self.display_message("> Rename cancelled.")
    finally:
        _conversation_rename_state.reset(token)
    try:
        print("")
    except KeyboardInterrupt:
        # The rename has already been reported; do not let an interrupt in the
        # trailing cosmetic write escape the command boundary.
        pass


def markdown(self, export_path: str):
    # If it's an empty conversations
    if len(self.messages) == 0:
        print("No messages to export.")
        return

    # If user doesn't specify the export path, then save the exported PDF in '~/Downloads'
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
        export_path = get_downloads_path() + f"/{self.conversation_filename[:-4]}md"

    export_to_markdown(self.messages, export_path)


def handle_magic_command(self, user_input):
    # Handle shell
    if user_input.startswith("%%"):
        code = user_input[2:].strip()
        self.computer.run("shell", code, stream=False, display=True)
        print("")
        return

    # split the command into the command and the arguments, by the first whitespace
    switch = {
        "help": handle_help,
        "verbose": handle_verbose,
        "debug": handle_debug,
        "auto_run": handle_auto_run,
        "reset": handle_reset,
        "save_message": handle_save_message,
        "load_message": handle_load_message,
        "undo": handle_undo,
        "tokens": handle_count_tokens,
        "info": handle_info,
        "jupyter": jupyter,
        "markdown": markdown,
        "rename": handle_rename_conversation,
    }

    user_input = user_input[1:].strip()  # Capture the part after the `%`
    parts = user_input.split(None, 1)
    command = parts[0] if parts else ""
    arguments = parts[1].strip() if len(parts) > 1 else ""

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
