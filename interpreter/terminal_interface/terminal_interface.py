"""
The terminal interface is just a view. Just handles the very top layer.
If you were to build a frontend this would be a way to do it.
"""

from functools import lru_cache

import os
import platform
import shutil
import sys
import random
import re
import subprocess
import tempfile
import time
import traceback

from ..core.llm.utils.convert_to_openai_messages import (
    image_path_exceeds_shrink_threshold,
)
from ..core.utils.execution_allowlist import (
    persist_allowlist_rule,
    should_require_execution_confirmation,
)
from ..core.code_evaluation.render import print_evaluation
from ..core.utils.prompt_choice import prompt_choice
from ..core.utils.sanitize_terminal_input import sanitize_terminal_input
from ..core.utils.terminal_input import read_input_line
from ..core.utils.truncate_output import truncate_output
from .components.code_block import CodeBlock
from .components.message_block import MessageBlock
from .magic_commands import handle_magic_command
from .utils.cli_input import cli_input
from .utils.display_constants import PADDING_PANEL
from .utils.display_markdown_message import display_markdown_message
from .utils.display_output import display_output
from .utils.find_image_path import find_image_path
from .utils.target_file_lexer import syntax_lang_for_dry_run


def _stdout_is_tty():
    """Whether transient in-place status output can be safely erased."""
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


@lru_cache(maxsize=None)
def _readline():
    """`readline`, or None on platforms without one (e.g. Windows).

    Imported on first use: readline costs ~5 ms of startup and is only needed
    to seed or recall history once the interface has actually started.
    """
    try:
        import readline
    except ImportError:
        return None
    return readline


# Add examples to the readline history
examples = [
    "How many files are on my desktop?",
    "What time is it in Seattle?",
    "Make me a simple Pomodoro app.",
    "Open Chrome and go to YouTube.",
    "Can you set my system to light mode?",
]


@lru_cache(maxsize=None)
def _seed_readline_history():
    """Put the example prompts in readline's history for up-arrow recall.

    Cached so the examples are seeded once per process, as they were when this
    ran at import time; `terminal_interface()` runs once per chat turn.
    """
    readline = _readline()
    if readline is None:
        # If they don't have readline, that's fine
        return
    random.shuffle(examples)
    for example in examples:
        readline.add_history(example)


def _seed_readline_history_from_messages(messages):
    """Append a loaded conversation's real user prompts to readline history.

    When a conversation is resumed from disk, up-arrow should recall what the
    user actually asked rather than only the generic examples. The examples
    are seeded first so they sit deeper in the history, and UI-injected
    terminal entries (system alerts, declined-run markers) and non-text
    messages are skipped. Terminal escape junk is stripped so a poisoned log
    cannot re-arm reporting through history recall.
    """
    readline = _readline()
    if readline is None:
        return
    _seed_readline_history()
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        if (
            message.get("role") != "user"
            or message.get("type") != "message"
            or message.get("source", "user") != "user"
        ):
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        content = sanitize_terminal_input(content).strip()
        if content:
            readline.add_history(content)


def _looks_like_unified_diff(output):
    """True if the preview body is a unified diff rather than a file's contents.

    Most edit languages are dry-run *without* their in-place flag, so what the
    tool prints is the whole rewritten file. Those previews are rendered as a
    diff instead, which means the fence language has to follow the content
    rather than the edit language: highlighting a diff as Python or YAML paints
    every +/- line as ordinary code and throws away the one cue that says which
    lines changed.
    """
    lines = output.splitlines()
    return (
        len(lines) >= 2
        and lines[0].startswith("--- ")
        and any(line.startswith("@@ ") for line in lines)
    )


def _display_edit_dry_run(output, *, interpreter, target, edit_language, ok=True):
    if not output:
        return
    # File-format highlighting only for successful previews; errors are plain text.
    if ok and _looks_like_unified_diff(output):
        fence_lang = "diff"
    else:
        fence_lang = (
            syntax_lang_for_dry_run(target, edit_language)
            if ok
            else "text"
        )
    fence = "````" if "```" in output else "```"
    block = f"{fence}{fence_lang}\n{output}\n{fence}"
    if interpreter.plain_text_display:
        print("  Dry run:", flush=True)
        print(block, flush=True)
        print("", flush=True)
    else:
        display_markdown_message(f"**Dry run:**\n\n{block}\n")


def terminal_interface(interpreter, message):
    # Seed history before the first prompt so the examples are recallable.
    _seed_readline_history()

    # Imported here, not at module scope: these pull in rich.console (~40 ms of
    # startup) and are only used when an image or view-image prompt is shown,
    # which cannot happen before the interface starts.
    from rich.box import ROUNDED
    from rich.console import Console as RichConsole
    from rich.padding import Padding as RichPadding
    from rich.panel import Panel
    from rich.text import Text as RichText

    # Avoid stale environment variables locking terminal width on Windows.
    # shutil (and some of Rich) prioritize these, which prevents auto-detection
    # after a window resize.
    os.environ.pop("COLUMNS", None)
    os.environ.pop("LINES", None)

    # Auto run and offline (this.. this isn't right) don't display messages.
    # Probably worth abstracting this to something like "debug_cli" at some point.
    # If (len(interpreter.messages) == 1), they probably used the advanced "i {command}" entry, so no message should be displayed.
    if (
        interpreter.auto_run_mode != "all"
        and not interpreter.offline
        and not (len(interpreter.messages) == 1)
    ):
        interpreter_intro_message = [
            "**Open Interpreter** will require approval before running code."
        ]

        if interpreter.auto_run_mode == "allowlist":
            interpreter_intro_message.append(
                "**Allowlist mode**: only exact allowlisted commands run without approval."
            )

        if interpreter.auto_run_mode == "prompt":
            interpreter_intro_message.append("Use `interpreter -y` to bypass this.")

        if (
            not interpreter.plain_text_display
        ):  # A proxy/heuristic for standard in mode, which isn't tracked (but prob should be)
            interpreter_intro_message.append("Press `CTRL-C` to exit.")

        interpreter.display_message("\n\n".join(interpreter_intro_message) + "\n")
        print()

    if message:
        interactive = False
    else:
        interactive = True

    active_block = None
    check_in_status_active = False
    check_in_status_width = 0
    plain_text_line_open = False

    def _check_in_terminal_columns():
        return max(1, shutil.get_terminal_size(fallback=(80, 24)).columns)

    def _check_in_columns():
        # Reserve one physical column when printing so a status line does not
        # trigger the terminal's pending-wrap at the right edge.
        return max(1, _check_in_terminal_columns() - 1)

    def _clear_check_in_status():
        nonlocal check_in_status_active, check_in_status_width
        if not check_in_status_active:
            return
        columns = _check_in_terminal_columns()
        width = check_in_status_width
        rows = max(1, (width + columns - 1) // columns)
        if rows == 1:
            print(f"\r{' ' * min(width, columns)}\r", end="", flush=True)
        else:
            # A status written before a resize may now wrap across rows.
            # Erase each occupied row and return to its top row.
            for row in range(rows):
                print("\r\x1b[2K", end="", flush=True)
                if row < rows - 1:
                    print("\x1b[1A", end="", flush=True)
        check_in_status_active = False
        check_in_status_width = 0
    # Bound in the message/code start branches; initialized here so a
    # confirmation that creates a block without a preceding start chunk
    # cannot hit an UnboundLocalError at refresh time (#248).
    render_cursor = False
    voice_subprocess = None

    # If they passed in a message already (probably via "i {command}"), it's waiting in
    # the history instead of being typed at the prompt. Claim it once, here, before the
    # loop: the history looks exactly the same again after any turn that stores no
    # assistant message (an empty completion), so checking this every iteration would
    # re-send that message indefinitely without ever asking for input.
    preloaded_message = None
    if (
        interactive
        and len(interpreter.messages) == 1
        and interpreter.messages[-1]["role"] == "user"
        and interpreter.messages[-1]["type"] == "message"
    ):
        preloaded_message = interpreter.messages[-1]["content"]
        interpreter.messages = interpreter.messages[:-1]

    while True:
        if interactive:
            if preloaded_message is not None:
                message = preloaded_message
                preloaded_message = None
            else:
                ### This is the primary input for Open Interpreter.
                try:
                    message = (
                        cli_input("> ").strip()
                        if interpreter.multi_line
                        # Non-multiline path bypasses cli_input: sanitize here
                        # too (a poisoned log can arm tracking on replay).
                        else sanitize_terminal_input(read_input_line("> ")).strip()
                    )
                except (KeyboardInterrupt, EOFError):
                    # Treat Ctrl-D on an empty line the same as Ctrl-C by exiting gracefully
                    interpreter.display_message("\n\n`Exiting...`")
                    raise KeyboardInterrupt

            try:
                # This lets users hit the up arrow key for past messages.
                # Skip blank strings (e.g. a prompt that held only leaked
                # report bytes) so they never pollute readline history.
                if not (isinstance(message, str) and not message.strip()):
                    _readline().add_history(message)
            except:
                # If the user doesn't have readline (may be the case on windows), that's fine
                pass

        if isinstance(message, str):
            # This is for the terminal interface being used as a CLI — messages are strings.
            # This won't fire if they're in the python package, display=True, and they passed in an array of messages (for example).

            if message == "":
                # Ignore empty messages when user presses enter without typing anything
                continue

            if message.startswith("%") and interactive:
                try:
                    handle_magic_command(interpreter, message)
                except Exception as e:
                    # A magic command is a side trip, not part of the conversation.
                    # A mistyped path or an unsupported command shouldn't end the
                    # session and take the unsaved history with it.
                    interpreter.display_message(
                        f"\n**`{message}` failed:** {type(e).__name__}: {e}\n"
                    )
                    if interpreter.verbose:
                        traceback.print_exc()
                continue

            # Many users do this
            if message.strip() == "interpreter --local":
                print("Please exit this conversation, then run `interpreter --local`.")
                continue
            if message.strip() == "pip install --upgrade open-interpreter":
                print(
                    "Please exit this conversation, then run `pip install --upgrade open-interpreter`."
                )
                continue

            if (
                interpreter.llm.supports_vision
                or interpreter.llm.vision_renderer != None
            ):
                # Is the input a path to an image? Like they just dragged it into the terminal?
                image_paths = find_image_path(message)

                ## If we found images, ask for approval before uploading
                if image_paths:
                    _console = RichConsole(emoji=False)
                    _content = RichText()
                    for p in image_paths:
                        _content.append(p + "\n")
                    _any_large = any(
                        image_path_exceeds_shrink_threshold(p) for p in image_paths
                    )
                    if _any_large:
                        _content.append(
                            "\nf = upload full resolution\n"
                            "r = upload with resize if large\n"
                            "n = don't upload"
                        )
                        _panel = Panel(_content, title="Image Detected", box=ROUNDED, padding=(0, 1))
                        _console.print(RichPadding(_panel, PADDING_PANEL))
                        response = prompt_choice("  ", ("f", "r", "n"))
                    else:
                        _content.append(
                            "\ny = upload image\n"
                            "n = don't upload"
                        )
                        _panel = Panel(_content, title="Image Detected", box=ROUNDED, padding=(0, 1))
                        _console.print(RichPadding(_panel, PADDING_PANEL))
                        response = prompt_choice("  ", ("y", "n"))

                    if (_any_large and response in ("f", "r")) or (
                        not _any_large and response == "y"
                    ):
                        _shrink = _any_large and response == "r"
                        # Add the text message to interpreter's message history
                        interpreter.messages.append(
                            {
                                "role": "user",
                                "type": "message",
                                "content": message,
                                "sent_at": time.time(),
                            }
                        )

                        # Add remaining image messages (first one will be added by chat() when we pass it)
                        for image_path in image_paths[1:]:
                            interpreter.messages.append(
                                {
                                    "role": "user",
                                    "type": "image",
                                    "format": "path",
                                    "content": image_path,
                                    "sent_at": time.time(),
                                    "shrink": _shrink,
                                }
                            )

                        # Pass the first image dict to chat to trigger processing
                        message = {
                            "role": "user",
                            "type": "image",
                            "format": "path",
                            "content": image_paths[0],
                            "sent_at": time.time(),
                            "shrink": _shrink,
                        }
                    else:
                        # User declined, just process the text message normally
                        pass

        try:
            for chunk in interpreter.chat(message, display=False, stream=True):
                is_check_in_chunk = (
                    chunk.get("type") == "console"
                    and chunk.get("format") == "check_in"
                )
                if check_in_status_active and not is_check_in_chunk:
                    _clear_check_in_status()
                yield chunk

                # Is this for thine eyes?
                if "recipient" in chunk and chunk["recipient"] != "user":
                    continue

                if interpreter.verbose:
                    print("Chunk in `terminal_interface`:", chunk)

                # Comply with PyAutoGUI fail-safe for OS mode
                # so people can turn it off by moving their mouse to a corner
                if interpreter.os:
                    if (
                        chunk.get("format") == "output"
                        and "failsafeexception" in chunk["content"].lower()
                    ):
                        print("Fail-safe triggered (mouse in one of the four corners).")
                        break

                if chunk["type"] == "review" and chunk.get("content"):
                    # Specialized models can emit a code review.
                    print(chunk.get("content"), end="", flush=True)

                if is_check_in_chunk:
                    # Live one-line status for a long-running command; replace
                    # it in place and keep the permanent bounded log for the
                    # command result. Preserve the per-command output limit
                    # across the segments flushed by a check-in.
                    if (
                        active_block
                        and not interpreter.plain_text_display
                        and hasattr(active_block, "finalize")
                    ):
                        already_shown = getattr(
                            active_block, "_check_in_shown_chars", 0
                        )
                        pending_chars = len(getattr(active_block, "output", ""))
                        active_block.finalize()
                        active_block._check_in_shown_chars = min(
                            interpreter.max_output, already_shown + pending_chars
                        )
                    if _stdout_is_tty():
                        if interpreter.plain_text_display and plain_text_line_open:
                            # Keep an unfinished plain-text output line visible
                            # instead of letting the carriage return overwrite it.
                            print("", flush=True)
                            plain_text_line_open = False
                        columns = _check_in_columns()
                        if check_in_status_active:
                            _clear_check_in_status()
                        status_line = f"  {chunk.get('content', '')}"[:columns]
                        print(f"\r{status_line}", end="", flush=True)
                        check_in_status_active = True
                        check_in_status_width = len(status_line)
                    continue

                # view_image_approval: AI wants to show image(s); prompt and store result for run_tool_calling_llm
                if chunk.get("type") == "view_image_approval":
                    paths = chunk.get("paths") or []
                    max_len = 72

                    def _truncate(p):
                        return p if len(p) <= max_len else p[: (max_len // 2) - 2] + "..." + p[-(max_len // 2) + 1 :]

                    if not paths:
                        interpreter._view_image_approval = "n"
                    elif interpreter.auto_run:
                        # YOLO: show it without a prompt, but still tell the user
                        # which image the model is looking at. Resize large images
                        # instead of uploading full resolution.
                        interpreter._view_image_approval = (
                            "r"
                            if any(
                                image_path_exceeds_shrink_threshold(p) for p in paths
                            )
                            else "y"
                        )
                        _console = RichConsole(emoji=False)
                        _content = RichText("\n".join(_truncate(p) for p in paths))
                        _panel = Panel(
                            _content,
                            title="Viewing Image",
                            box=ROUNDED,
                            padding=(0, 1),
                        )
                        _console.print(RichPadding(_panel, PADDING_PANEL))
                    else:
                        _console = RichConsole(emoji=False)
                        _content = RichText()
                        for p in paths:
                            _content.append(_truncate(p) + "\n")
                        _large = any(
                            image_path_exceeds_shrink_threshold(p) for p in paths
                        )
                        if _large:
                            _content.append(
                                "\nf = show full resolution\n"
                                "r = show with resize if large\n"
                                "n = don't show"
                            )
                            _panel = Panel(_content, title="View Image Request", box=ROUNDED, padding=(0, 1))
                            _console.print(RichPadding(_panel, PADDING_PANEL))
                            response = prompt_choice("  ", ("f", "r", "n"))
                        else:
                            _content.append(
                                "\ny = show image\n"
                                "n = don't show"
                            )
                            _panel = Panel(_content, title="View Image Request", box=ROUNDED, padding=(0, 1))
                            _console.print(RichPadding(_panel, PADDING_PANEL))
                            response = prompt_choice("  ", ("y", "n"))
                        interpreter._view_image_approval = response

                # Execution notice
                if chunk["type"] == "confirmation":
                    # respond() may have stripped redundant boilerplate from the
                    # code before the confirmation; the code block was already
                    # updated to the stripped version at its end flag. Only the
                    # short removal notice travels with this chunk — print it
                    # with the run prompt, not in the command's terminal output.
                    removed_notice = None
                    confirm_content = chunk.get("content")
                    if isinstance(confirm_content, dict):
                        removed_notice = confirm_content.get("removed")
                        print_evaluation(confirm_content.get("evaluation"), interpreter)

                    if should_require_execution_confirmation(interpreter, chunk):
                        # OI is about to execute code or apply an edit. The user wants to approve this

                        # End the active block so you can run input() below it.
                        # finalize() must be called first (if the block has it) to
                        # properly clear and stop the Rich Live display and flush any
                        # buffered content to the permanent console.  Without it,
                        # live.stop() fires while the Live viewport still has rendered
                        # content, leaving the terminal cursor inside/below the panel
                        # rather than at a clean line boundary — causing the subsequent
                        # input("> ") prompt to appear on the wrong line.
                        if active_block and not interpreter.plain_text_display:
                            if hasattr(active_block, 'finalize'):
                                active_block.finalize()
                            active_block.end()
                            active_block = None

                        if chunk.get("format") == "edit":
                            # Edit tool confirmation — ask y/n (no "edit" option since the
                            # content is structured JSON). Target path is already shown
                            # above the code block; dry-run output (if any) is below.
                            edit_info = chunk["content"]
                            language = edit_info["format"]
                            code = edit_info["content"]
                            target = edit_info["target"]

                            _display_edit_dry_run(
                                edit_info.get("dry_run_output"),
                                interpreter=interpreter,
                                target=target,
                                edit_language=language,
                                ok=edit_info.get("dry_run_ok", True),
                            )

                            # Target path is already shown above the code block.
                            print("", flush=True)
                            edit_prompt = (
                                "Would you like to apply this edit? (y/n)\n\n"
                                if interpreter.plain_text_display
                                else "  Would you like to apply this edit? (y/n)\n\n  "
                            )
                            response = prompt_choice(edit_prompt, ("y", "n"))

                            if response == "y":
                                active_block = CodeBlock(interpreter)
                                active_block.margin_top = False
                                active_block.language = language
                                active_block.target_path = target
                                # Don't repeat the code — it was already shown in the
                                # streaming preview block above the confirmation prompt.
                            else:
                                interpreter.messages.append(
                                    {
                                        "role": "user",
                                        "type": "message",
                                        "content": "[User declined to apply this edit.]",
                                        "sent_at": time.time(),
                                        "source": "terminal",
                                    }
                                )
                                break
                            continue

                        code_to_run = chunk["content"]
                        language = code_to_run["format"]
                        code = code_to_run["content"]

                        # Blank line before approval: leading \n inside input() is often lost after
                        # Rich/console output on Windows (cursor sits on last panel row).
                        print("", flush=True)
                        if removed_notice:
                            print(f"  [{removed_notice}]", flush=True)
                            print("", flush=True)
                        if interpreter.auto_run_mode == "allowlist":
                            run_prompt = (
                                "Would you like to run this code? (y/n/e = edit / a = add to allowlist)\n\n"
                                if interpreter.plain_text_display
                                else "  Would you like to run this code? (y/n/e = edit / a = add to allowlist)\n\n  "
                            )
                            run_choices = ("y", "n", "e", "a")
                        else:
                            run_prompt = (
                                "Would you like to run this code? (y/n/e = edit)\n\n"
                                if interpreter.plain_text_display
                                else "  Would you like to run this code? (y/n/e = edit)\n\n  "
                            )
                            run_choices = ("y", "n", "e")
                        response = prompt_choice(run_prompt, run_choices)

                        if response == "a":
                            rule, added = persist_allowlist_rule(
                                interpreter, language, code
                            )
                            if added:
                                print(
                                    f'  Added to allowlist: {rule["language"]} exact "{rule["pattern"]}"',
                                    flush=True,
                                )
                                print("", flush=True)
                            active_block = CodeBlock(interpreter)
                            active_block.margin_top = False
                            active_block.language = language
                            should_highlight = (
                                interpreter.highlight_active_line
                                if hasattr(interpreter, "highlight_active_line")
                                and interpreter.highlight_active_line is not None
                                else True
                            )
                            if should_highlight:
                                active_block.code = code
                        elif response == "y":
                            # Create a new, identical block where the code will actually be run
                            # Conveniently, the chunk includes everything we need to do this:
                            active_block = CodeBlock(interpreter)
                            active_block.margin_top = False  # <- Aesthetic choice
                            active_block.language = language

                            should_highlight = interpreter.highlight_active_line if hasattr(interpreter, 'highlight_active_line') and interpreter.highlight_active_line is not None else True
                            if should_highlight:
                                active_block.code = code
                            # If should_highlight is False and the code hasn't been edited,
                            # we leave active_block.code empty to avoid printing a duplicate
                            # static code block below the y/n prompt.
                        elif response == "e":
                            # Edit - use mkstemp with the correct extension so the editor
                            # can apply syntax highlighting. mkstemp is used instead of
                            # NamedTemporaryFile because on Windows NamedTemporaryFile holds
                            # an exclusive lock that prevents other processes from opening it.
                            extension_map = {
                                "python": ".py",
                                "javascript": ".js",
                                "typescript": ".ts",
                                "cmd": ".bat",
                                "bash": ".sh",
                                "r": ".r",
                                "ruby": ".rb",
                                "java": ".java",
                                "html": ".html",
                                "css": ".css",
                                "sql": ".sql",
                                "powershell": ".ps1",
                                "applescript": ".applescript",
                            }
                            suffix = extension_map.get(language.lower(), f".{language.lower()}")
                            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
                            try:
                                # Close the fd immediately so the editor can open the file
                                # on Windows (where open fds prevent other processes from
                                # accessing the file).
                                with os.fdopen(fd, "w", encoding="utf-8") as f:
                                    f.write(code)

                                editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
                                if editor:
                                    subprocess.call([editor, tmp_path])
                                elif platform.system() == "Windows":
                                    # "open" runs scripts or opens .html in a browser; use "edit".
                                    # Other types (e.g. .py) often have no "edit" verb registered.
                                    if suffix.lower() in (
                                        ".bat",
                                        ".cmd",
                                        ".ps1",
                                        ".vbs",
                                        ".html",
                                        ".htm",
                                    ):
                                        try:
                                            os.startfile(tmp_path, "edit")
                                        except OSError:
                                            notepad = os.path.join(
                                                os.environ.get(
                                                    "SystemRoot", r"C:\Windows"
                                                ),
                                                "System32",
                                                "notepad.exe",
                                            )
                                            subprocess.call([notepad, tmp_path])
                                    else:
                                        os.startfile(tmp_path)
                                else:
                                    # Try common Linux editors in order
                                    # Skip GUI editors if no display is available
                                    has_display = os.environ.get("DISPLAY") is not None
                                    editors = ["gedit", "kate"] if has_display else []
                                    editors.extend(["nano", "vi"])

                                    for try_editor in editors:
                                        if shutil.which(try_editor):
                                            subprocess.call([try_editor, tmp_path])
                                            break
                                    else:
                                        # No editor found - show error and pause
                                        print("\n" + "="*60)
                                        print("ERROR: Could not find a suitable text editor.")
                                        print("Please set one of these environment variables:")
                                        print("  - VISUAL (preferred, e.g., gedit, kate)")
                                        print("  - EDITOR (e.g., nano, vi)")
                                        print("Or install one of: gedit, kate, nano, vi")
                                        print("="*60 + "\n")
                                        read_input_line("Press Enter to continue without editing...")
                                        continue

                                # On Windows, GUI editors like Notepad++ may be set as a
                                # Notepad replacement and return immediately by opening the
                                # file in an existing instance. We wait for explicit
                                # confirmation so the user has time to finish editing before
                                # we read the file, regardless of editor type.
                                read_input_line("  Press Enter when done editing...")
                                print("")

                                with open(tmp_path, "r", encoding="utf-8") as f:
                                    code = f.read()
                            finally:
                                os.unlink(tmp_path)

                            original_code = interpreter.messages[-1]["content"]
                            interpreter.messages[-1]["content"] = code  # Give it code

                            # Let the LLM know the code was user-edited before running,
                            # including the original so it can see what changed.
                            # source="terminal" marks this as UI-injected so %undo skips it.
                            interpreter.messages.append(
                                {
                                    "role": "user",
                                    "type": "message",
                                    "content": (
                                        f"[The user edited your code before running it. "
                                        f"Your original code was:\n```{language}\n{original_code}\n```\n"
                                        f"The version above is what actually ran.]"
                                    ),
                                    "sent_at": time.time(),
                                    "source": "terminal",
                                }
                            )

                            active_block = CodeBlock(interpreter)
                            active_block.margin_top = False  # <- Aesthetic choice
                            active_block.language = language
                            active_block.code = code
                        else:
                            # Record the refusal as the execute call's result, not
                            # as a user message. An unpaired assistant code
                            # message is re-rendered to the model as a fenced
                            # text block, which teaches it that fences are how
                            # code runs; a result keeps the call shape and tells
                            # it what happened.
                            # source="terminal" marks this as UI-injected so
                            # %undo skips it when finding the last real user
                            # message.
                            interpreter.messages.append(
                                {
                                    "role": "computer",
                                    "type": "console",
                                    "format": "output",
                                    "content": "User declined to run this code.",
                                    "recipient": "assistant",
                                    "sent_at": time.time(),
                                    "source": "terminal",
                                }
                            )
                            break

                    else:
                        # Auto-run mode — `auto_run_mode` is "all" or the code is
                        # allowlisted, so no confirmation prompt appears. This is
                        # the only chance to tell the user that redundant
                        # boilerplate was stripped; in the confirmation path above
                        # the same notice is printed right before the run prompt.
                        if removed_notice:
                            print(f"  [{removed_notice}]", flush=True)
                            print("", flush=True)

                    # Print the run block before dispatching the code. Otherwise the
                    # block's first render waits for the first execution chunk, and a
                    # command that writes straight to the terminal (sudo's password
                    # prompt) lands before the panel and the panel overwrites its line.
                    if (
                        not interpreter.plain_text_display
                        and active_block is not None
                        and hasattr(active_block, "print_code_before_run")
                    ):
                        active_block.print_code_before_run()

                    # The confirmation chunk has been fully handled above (y/n/e all
                    # either break, continue, or fall into the active_block setup).
                    # Skip the rest of the loop body so the chunk isn't re-processed
                    # by the plain-text or rich-display paths below.
                    continue

                # Plain text mode
                if interpreter.plain_text_display:
                    if chunk.get("format") == "reasoning":
                        # Reasoning blocks get [Thinking]/[/Thinking] delimiters so the
                        # user can distinguish thinking from the actual response.
                        # Content tokens are streamed immediately (end="") so the output
                        # is live.  The replace chunk (yielded by run_tool_calling_llm
                        # after streaming completes) is skipped — it exists only to
                        # update the rich-mode display and stored message with clean
                        # blockquote formatting; the streamed tokens were already printed.
                        if "start" in chunk:
                            print("\n[Thinking]", flush=True)
                            plain_text_line_open = False
                        elif chunk.get("replace"):
                            pass  # already printed via streaming above
                        elif "content" in chunk:
                            content = chunk["content"]
                            print(content, end="", flush=True)
                            if content:
                                plain_text_line_open = not content.endswith("\n")
                        elif "end" in chunk:
                            # Leading \n ensures we're on a new line even if the last
                            # streamed token had no trailing newline.  print()'s default
                            # end="\n" plus the message-start print("") that follows gives
                            # exactly one blank line between the footer and the response.
                            print("\n[/Thinking]", flush=True)
                            plain_text_line_open = False
                    else:
                        if chunk.get("replace"):
                            continue  # Replace chunk only updates display/storage; raw content was already printed
                        if "start" in chunk or "end" in chunk:
                            print("")
                            plain_text_line_open = False
                        if chunk["type"] in ["code", "console"] and "format" in chunk:
                            if "start" in chunk:
                                print("```" + chunk["format"], flush=True)
                            if "end" in chunk:
                                print("```", flush=True)
                        if chunk.get("format") != "active_line":
                            content = chunk.get("content", "")
                            print(content, end="", flush=True)
                            if content:
                                plain_text_line_open = not content.endswith("\n")
                    continue

                # Handle special chunk to stop Live display before error panel
                if chunk.get("type") == "stop_live_display":
                    if active_block and hasattr(active_block, 'live') and active_block.live.is_started:
                        active_block.live.stop()
                    continue

                if "end" in chunk and active_block:
                    if chunk["type"] == "code" and hasattr(active_block, "code"):
                        # respond() may have stripped redundant boilerplate
                        # (already-imported modules, redundant cd) from the
                        # stored message before emitting this end flag. Sync the
                        # displayed block so it prints exactly what will run —
                        # otherwise the original code is finalized here and the
                        # stripped version is printed again at the confirmation.
                        stored = interpreter.messages[-1] if interpreter.messages else None
                        if (
                            stored
                            and stored.get("role") == "assistant"
                            and stored.get("type") == "code"
                            and isinstance(stored.get("content"), str)
                        ):
                            active_block.sync_stored_code(stored["content"])

                    if hasattr(active_block, 'finalize'):
                        active_block.finalize()
                    else:
                        active_block.refresh(cursor=False)

                    if chunk["type"] in [
                        "message",
                        "console",
                    ]:  # We don't stop on code's end — code + console output are actually one block.
                        active_block.end()
                        active_block = None

                # Assistant message blocks
                if chunk["type"] == "message":
                    if "start" in chunk:
                        active_block = MessageBlock()
                        # Enable debug mode if environment variable is set
                        active_block.debug = os.environ.get("OI_DEBUG_MARKDOWN", "").lower() in ("1", "true", "yes")
                        if chunk.get("format") == "reasoning":
                            active_block.reasoning_mode = True
                        render_cursor = True

                    if "content" in chunk:
                        if active_block:
                            if chunk.get("replace") and hasattr(active_block, "replace_content"):
                                active_block.replace_content(chunk["content"])
                            elif not chunk.get("replace"):
                                active_block.add_content(chunk["content"])

                    if "end" in chunk and interpreter.os:
                            last_message = interpreter.messages[-1]["content"]

                            # Remove markdown lists and the line above markdown lists
                            lines = last_message.split("\n")
                            i = 0
                            while i < len(lines):
                                # Match markdown lists starting with hyphen, asterisk or number
                                if re.match(r"^\s*([-*]|\d+\.)\s", lines[i]):
                                    del lines[i]
                                    if i > 0:
                                        del lines[i - 1]
                                        i -= 1
                                else:
                                    i += 1
                            message = "\n".join(lines)
                            # Replace newlines with spaces, escape double quotes and backslashes
                            sanitized_message = (
                                message.replace("\\", "\\\\")
                                .replace("\n", " ")
                                .replace('"', '\\"')
                            )

                            # Display notification in OS mode
                            interpreter.toolbox.os.notify(sanitized_message)

                            # Speak message aloud
                            if platform.system() == "Darwin" and interpreter.speak_messages:
                                if voice_subprocess:
                                    voice_subprocess.terminate()
                                voice_subprocess = subprocess.Popen(
                                    [
                                        "osascript",
                                        "-e",
                                        f'say "{sanitized_message}" using "Fred"',
                                    ]
                                )
                            else:
                                pass
                                # User isn't on a Mac, so we can't do this. You should tell them something about that when they first set this up.
                                # Or use a universal TTS library.

                # Assistant code blocks
                elif chunk["role"] == "assistant" and chunk["type"] == "code":
                    if "start" in chunk:
                        active_block = CodeBlock(interpreter)
                        active_block.language = chunk["format"]
                        render_cursor = True

                    if "content" in chunk:
                        active_block.code += chunk["content"]

                # Assistant edit blocks (edit tool: sed/gawk/jq/write/…)
                elif chunk["role"] == "assistant" and chunk["type"] == "edit":
                    if "start" in chunk:
                        active_block = CodeBlock(interpreter)
                        active_block.language = chunk["format"]
                        active_block.target_path = chunk.get("target", "")
                        render_cursor = True

                    if "content" in chunk:
                        # start chunk has no target; it arrives on the content chunk.
                        if chunk.get("target"):
                            active_block.target_path = chunk["target"]
                        active_block.code += chunk["content"]

                # Toolbox can display visual types to user,
                # Which sometimes creates more toolbox output (e.g. HTML errors, eventually)
                if (
                    chunk["role"] == "computer"
                    and "content" in chunk
                    and (
                        chunk["type"] == "image"
                        or ("format" in chunk and chunk["format"] == "html")
                        or ("format" in chunk and chunk["format"] == "javascript")
                    )
                ):
                    if (interpreter.os == True) and (interpreter.verbose == False):
                        # We don't display things to the user in OS control mode, since we use vision to communicate the screen to the LLM so much.
                        # But if verbose is true, we do display it!
                        continue

                    # Never display HTML/JS in browser, just show as plain text
                    if ("format" in chunk and (chunk["format"] == "html" or chunk["format"] == "javascript")):
                        print(chunk["content"])
                        continue

                    assistant_code_blocks = [
                        m
                        for m in interpreter.messages
                        if m.get("role") == "assistant" and m.get("type") == "code"
                    ]
                    if assistant_code_blocks:
                        code = assistant_code_blocks[-1].get("content")
                        if any(
                            text in code
                            for text in [
                                "toolbox.display.view",
                                "toolbox.display.screenshot",
                                "toolbox.view",
                                "toolbox.screenshot",
                            ]
                        ):
                            # If the last line of the code is a toolbox.view command, don't display it.
                            # The LLM is going to see it, the user doesn't need to.
                            continue

                    # Display and give extra output back to the LLM
                    extra_computer_output = display_output(chunk)

                    # We're going to just add it to the messages directly, not changing `recipient` here.
                    # Mind you, the way we're doing this, this would make it appear to the user if they look at their conversation history,
                    # because we're not adding "recipient: assistant" to this block. But this is a good simple solution IMO.
                    # we just might want to change it in the future, once we're sure that a bunch of adjacent type:console blocks will be rendered normally to text-only LLMs
                    # and that if we made a new block here with "recipient: assistant" it wouldn't add new console outputs to that block (thus hiding them from the user)

                    if (
                        interpreter.messages[-1].get("format") != "output"
                        or interpreter.messages[-1]["role"] != "computer"
                        or interpreter.messages[-1]["type"] != "console"
                    ):
                        # If the last message isn't a console output, make a new block
                        interpreter.messages.append(
                            {
                                "role": "computer",
                                "type": "console",
                                "format": "output",
                                "content": extra_computer_output,
                            }
                        )
                    else:
                        # If the last message is a console output, simply append the extra output to it
                        interpreter.messages[-1]["content"] += (
                            "\n" + extra_computer_output
                        )
                        interpreter.messages[-1]["content"] = interpreter.messages[-1][
                            "content"
                        ].strip()

                # Console
                if chunk["type"] == "console":
                    render_cursor = False
                    if "format" in chunk and chunk["format"] == "output":
                        already_shown = getattr(
                            active_block, "_check_in_shown_chars", 0
                        )
                        remaining_output = max(
                            0, interpreter.max_output - already_shown
                        )
                        if remaining_output > 0:
                            active_block.output += "\n" + chunk["content"]
                            active_block.output = (
                                active_block.output.strip()
                            )  # ^ Aesthetic choice

                            # Truncate against the command's remaining budget
                            active_block.output = truncate_output(
                                active_block.output,
                                remaining_output,
                                add_scrollbars=False,
                            )  # ^ Notice that this doesn't add the "scrollbars" line, which I think is fine
                        elif not getattr(
                            active_block, "_output_budget_notice_shown", False
                        ):
                            # The payload limit is already spent; tell the model
                            # once that later output is hidden rather than
                            # silently dropping every subsequent chunk.
                            notice = (
                                f"\n[Output truncated: the {interpreter.max_output:,}-character "
                                "display limit for this command was reached; later output is hidden.]"
                            )
                            active_block.output = (
                                active_block.output + notice
                            ).strip()
                            active_block._output_budget_notice_shown = True
                    if "format" in chunk and chunk["format"] == "active_line":
                        active_block.active_line = chunk["content"]

                        # Display action notifications if we're in OS mode
                        if interpreter.os and active_block.active_line != None:
                            action = ""

                            code_lines = active_block.code.split("\n")
                            if active_block.active_line < len(code_lines):
                                action = code_lines[active_block.active_line].strip()

                            if action.startswith("toolbox") or action.startswith("computer"):
                                description = None

                                # Extract arguments from the action
                                start_index = action.find("(")
                                end_index = action.rfind(")")
                                if start_index != -1 and end_index != -1:
                                    # (If we found both)
                                    arguments = action[start_index + 1 : end_index]
                                else:
                                    arguments = None

                                # NOTE: Do not put the text you're clicking on screen
                                # (unless we figure out how to do this AFTER taking the screenshot)
                                # otherwise it will try to click this notification!

                                if any(
                                    action.startswith(text)
                                    for text in [
                                        "toolbox.screenshot",
                                        "toolbox.display.screenshot",
                                        "toolbox.display.view",
                                        "toolbox.view",
                                    ]
                                ):
                                    description = "Viewing screen..."
                                elif action == "toolbox.mouse.click()":
                                    description = "Clicking..."
                                elif action.startswith("toolbox.mouse.click("):
                                    if "icon=" in arguments:
                                        text_or_icon = "icon"
                                    else:
                                        text_or_icon = "text"
                                    description = f"Clicking {text_or_icon}..."
                                elif action.startswith("toolbox.mouse.move("):
                                    if "icon=" in arguments:
                                        text_or_icon = "icon"
                                    else:
                                        text_or_icon = "text"
                                    if (
                                        "click" in active_block.code
                                    ):  # This could be better
                                        description = f"Clicking {text_or_icon}..."
                                    else:
                                        description = f"Mousing over {text_or_icon}..."
                                elif action.startswith("toolbox.keyboard.write("):
                                    description = f"Typing {arguments}."
                                elif action.startswith("toolbox.keyboard.hotkey("):
                                    description = f"Pressing {arguments}."
                                elif action.startswith("toolbox.keyboard.press("):
                                    description = f"Pressing {arguments}."
                                elif action == "toolbox.os.get_selected_text()":
                                    description = f"Getting selected text."

                                if description:
                                    interpreter.toolbox.os.notify(description)

                    if "start" in chunk:
                        # We need to make a code block if we pushed out an HTML block first, which would have closed our code block.
                        if not isinstance(active_block, CodeBlock):
                            if active_block:
                                active_block.end()
                            active_block = CodeBlock()

                if active_block and not isinstance(active_block, MessageBlock):
                    # MessageBlock handles its own refresh internally
                    active_block.refresh(cursor=render_cursor)

            # (Sometimes -- like if they CTRL-C quickly -- active_block is still None here)
            if "active_block" in locals():
                if active_block:
                    active_block.end()
                    active_block = None
                    time.sleep(0.1)

            # Blank line before the next "> " prompt so it's visually separated
            # from the AI's response.
            if interactive:
                print("", flush=True)

            # Exit only when the user asked to. respond() sets _stopped_retrying
            # when they choose "e" at the API retry prompt -- offered only for
            # faults no in-session action fixes -- or when there is no interactive
            # prompt to ask at all. Choosing "n" deliberately leaves this False so
            # the loop prompts again with the question unanswered, which is how a
            # throttle recovers: refill the account, carry on in the same session.
            #
            # The pop drops the question so the message that carried it cannot be
            # mistaken for undelivered input and re-served on the next iteration.
            if (
                interactive
                and getattr(interpreter, "_stopped_retrying", False)
            ):
                interpreter._stopped_retrying = False
                if interpreter.messages and interpreter.messages[-1].get("role") == "user":
                    interpreter.messages.pop()
                interpreter.display_message("\n\n`Exiting...`")
                raise SystemExit(1)

            if not interactive:
                # Don't loop
                break

        except KeyboardInterrupt:
            # Exit gracefully
            if check_in_status_active:
                _clear_check_in_status()
            if "active_block" in locals() and active_block:
                active_block.end()
                active_block = None

            if interactive:
                # (this cancels LLM, returns to the interactive "> " input)
                continue
            else:
                break
        except Exception as e:
            # For errors, show debug info if enabled and re-raise
            if interpreter.debug:
                from ..core.utils.system_debug_info import system_info

                system_info(interpreter)
            raise
        finally:
            if check_in_status_active:
                _clear_check_in_status()
