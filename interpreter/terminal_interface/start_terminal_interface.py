import argparse
import os
import sys

# Disable Intel Fortran runtime's Ctrl+C handler on Windows so Ctrl+C exits cleanly
# without "forrtl: error (200): program aborting due to control-C event" (Intel docs).
if sys.platform == "win32":
    os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")

import time
import traceback

from importlib.metadata import version, PackageNotFoundError

# These modules pull in third-party packages (inquirer, requests, yaml,
# platformdirs, send2trash, ...) that most invocations never use. They are
# imported inside the delegates below so that merely importing this module — and
# therefore `--help` / `--version`, which exit inside argparse — stays on the
# standard library. The names stay module attributes because tests patch them.


def open_storage_dir(*args, **kwargs):
    """Lazily import and call profiles.open_storage_dir."""
    from .profiles.profiles import open_storage_dir as _open_storage_dir

    return _open_storage_dir(*args, **kwargs)


def profile(*args, **kwargs):
    """Lazily import and call profiles.profile."""
    from .profiles.profiles import profile as _profile

    return _profile(*args, **kwargs)


def reset_profile(*args, **kwargs):
    """Lazily import and call profiles.reset_profile."""
    from .profiles.profiles import reset_profile as _reset_profile

    return _reset_profile(*args, **kwargs)


def check_for_update(*args, **kwargs):
    """Lazily import and call check_for_update."""
    from .utils.check_for_update import check_for_update as _check_for_update

    return _check_for_update(*args, **kwargs)


def conversation_navigator(*args, **kwargs):
    """Lazily import and call conversation_navigator."""
    from .conversation_navigator import conversation_navigator as _conversation_navigator

    return _conversation_navigator(*args, **kwargs)


# =============================================================================
# DEVELOP BRANCH ONLY — DO NOT MERGE TO main / classic/main
#
# classic/develop loads `develop.yaml` by default so day-to-day fork settings
# stay separate from upstream `default.yaml`. Revert `_DEFAULT_PROFILE` to
# `"default.yaml"` before merging this file into main.
# =============================================================================
_DEFAULT_PROFILE = "develop.yaml"


def start_terminal_interface(interpreter):
    """
    Meant to be used from the command line. Parses arguments, starts OI's terminal interface.
    """

    # Instead use an async interpreter, which has a server. Set settings on that
    if "--server" in sys.argv:
        from interpreter import AsyncInterpreter

        interpreter = AsyncInterpreter()

    arguments = [
        {
            "name": "profile",
            "nickname": "p",
            "help_text": "name of profile. run `--profiles` to open profile directory",
            "type": str,
            "default": _DEFAULT_PROFILE,
        },
        {
            "name": "custom_instructions",
            "nickname": "ci",
            "help_text": "custom instructions for the language model. will be appended to the system_message",
            "type": str,
            "attribute": {"object": interpreter, "attr_name": "custom_instructions"},
        },
        {
            "name": "system_message",
            "nickname": "sm",
            "help_text": "(we don't recommend changing this) base prompt for the language model",
            "type": str,
            "attribute": {"object": interpreter, "attr_name": "system_message"},
        },
        {
            "name": "auto_run",
            "nickname": "y",
            "help_text": "automatically run generated code (same as --auto_run_mode all)",
            "type": bool,
            "attribute": {"object": interpreter, "attr_name": "auto_run"},
        },
        {
            "name": "auto_run_mode",
            "help_text": "when to run code without asking: prompt, all, or allowlist",
            "type": str,
            "choices": ["prompt", "all", "allowlist"],
            "default": None,
            "attribute": {"object": interpreter, "attr_name": "auto_run_mode"},
        },
        {
            "name": "no_highlight_active_line",
            "nickname": "nhl",
            "help_text": "turn off active line highlighting in code blocks",
            "type": bool,
            "action": "store_true",
            "default": False,  # Default to False, meaning highlighting is on by default
        },
        {
            "name": "verbose",
            "nickname": "v",
            "help_text": "print detailed logs",
            "type": bool,
            "attribute": {"object": interpreter, "attr_name": "verbose"},
        },
        {
            "name": "model",
            "nickname": "m",
            "help_text": "language model to use (e.g. gpt-4o, openrouter/..., deepseek/..., dashscope-us/...)",
            "type": str,
            "attribute": {"object": interpreter.llm, "attr_name": "model"},
        },
        {
            "name": "temperature",
            "nickname": "t",
            "help_text": "optional temperature setting for the language model",
            "type": float,
            "attribute": {"object": interpreter.llm, "attr_name": "temperature"},
        },
        {
            "name": "llm_supports_vision",
            "nickname": "lsv",
            "help_text": "inform OI that your model supports vision, and can receive vision inputs",
            "type": bool,
            "action": argparse.BooleanOptionalAction,
            "attribute": {"object": interpreter.llm, "attr_name": "supports_vision"},
        },
        {
            "name": "llm_supports_functions",
            "nickname": "lsf",
            "help_text": "inform OI that your model supports OpenAI-style functions, and can make function calls",
            "type": bool,
            "action": argparse.BooleanOptionalAction,
            "attribute": {"object": interpreter.llm, "attr_name": "supports_functions"},
        },
        {
            "name": "shrink_images",
            "nickname": "si",
            "help_text": "resize large images before sending (may reduce detail). Default: off. When you upload images or approve view_image, you are asked y/n; this flag sets the default for images without that prompt (e.g. replay).",
            "type": bool,
            "action": argparse.BooleanOptionalAction,
            "attribute": {"object": interpreter, "attr_name": "shrink_images"},
        },
        {
            "name": "context_window",
            "nickname": "cw",
            "help_text": "optional context window size for the language model",
            "type": int,
            "attribute": {"object": interpreter.llm, "attr_name": "context_window"},
        },
        {
            "name": "max_tokens",
            "nickname": "x",
            "help_text": "optional maximum number of tokens for the language model",
            "type": int,
            "attribute": {"object": interpreter.llm, "attr_name": "max_tokens"},
        },
        {
            "name": "retention_ratio",
            "nickname": "rr",
            "help_text": "enable cache-aware truncation: when the prompt outgrows the context window, drop a variable number of oldest whole turns down to this fraction of the window (e.g. 0.8 keeps 80%% of the window and drops the oldest 20%% at once), keeping the prefix stable so the provider's KV cache stays warm",
            "type": float,
            "attribute": {"object": interpreter.llm, "attr_name": "retention_ratio"},
        },
        {
            "name": "max_budget",
            "nickname": "b",
            "help_text": "optionally set the max budget (in USD) for your llm calls",
            "type": float,
            "attribute": {"object": interpreter.llm, "attr_name": "max_budget"},
        },
        {
            "name": "api_base",
            "nickname": "ab",
            "help_text": "optionally set the API base URL for your llm calls (this will override environment variables)",
            "type": str,
            "attribute": {"object": interpreter.llm, "attr_name": "api_base"},
        },
        {
            "name": "api_key",
            "nickname": "ak",
            "help_text": "optionally set the API key for your llm calls (this will override environment variables)",
            "type": str,
            "attribute": {"object": interpreter.llm, "attr_name": "api_key"},
        },
        {
            "name": "api_version",
            "nickname": "av",
            "help_text": "optionally set the API version for your llm calls (this will override environment variables)",
            "type": str,
            "attribute": {"object": interpreter.llm, "attr_name": "api_version"},
        },
        {
            "name": "sanitize_secrets",
            "help_text": "redact API keys/passwords from messages sent to the LLM (auto=only for API models, on=always, off=never)",
            "type": str,
            "choices": ["auto", "on", "off"],
            "default": "auto",
            "attribute": {"object": interpreter.llm, "attr_name": "sanitize_secrets"},
        },
        {
            "name": "max_output",
            "nickname": "xo",
            "help_text": "optional maximum number of characters for code outputs",
            "type": int,
            "attribute": {"object": interpreter, "attr_name": "max_output"},
        },
        {
            "name": "loop",
            "help_text": "runs OI in a loop, requiring it to admit to completing/failing task",
            "type": bool,
            "attribute": {"object": interpreter, "attr_name": "loop"},
        },
        {
            "name": "disable_telemetry",
            "nickname": "dt",
            "help_text": "disables sending of basic anonymous usage stats",
            "type": bool,
            # No default: an attribute-bound argument must stay None when it
            # isn't passed, or set_attributes would apply it over the profile.
            "attribute": {"object": interpreter, "attr_name": "disable_telemetry"},
        },
        {
            "name": "offline",
            "nickname": "o",
            "help_text": "turns off all online features (except the language model, if it's hosted)",
            "type": bool,
            "attribute": {"object": interpreter, "attr_name": "offline"},
        },
        {
            "name": "speak_messages",
            "nickname": "sp",
            "help_text": "(Mac only, experimental) use the applescript `say` command to read messages aloud",
            "type": bool,
            "attribute": {"object": interpreter, "attr_name": "speak_messages"},
        },
        {
            "name": "code_evaluation",
            "help_text": "show a decision-model safety evaluation above each code block before it runs",
            "type": bool,
            "attribute": {"object": interpreter, "attr_name": "code_evaluation"},
        },
        {
            "name": "code_evaluation_model",
            "help_text": "decision model for code evaluation, e.g. typesafe/jev-latest, openai/gpt-6-luna, cloudflare/clef-flash, or a local model",
            "type": str,
            "attribute": {"object": interpreter.decision_model, "attr_name": "model"},
        },
        {
            "name": "code_evaluation_api_base",
            "help_text": "base URL for the decision-model API (use this for a local or self-hosted server)",
            "type": str,
            "attribute": {"object": interpreter.decision_model, "attr_name": "api_base"},
        },
        {
            "name": "code_evaluation_api_key",
            "help_text": "optionally set the decision-model API key (this will override environment variables)",
            "type": str,
            "attribute": {"object": interpreter.decision_model, "attr_name": "api_key"},
        },
        {
            "name": "code_evaluation_policy",
            "help_text": "policy text describing how code should be judged (defaults to an effects-based policy)",
            "type": str,
            "attribute": {"object": interpreter.decision_model, "attr_name": "policy"},
        },
        {
            "name": "debug",
            "nickname": "debug",
            "help_text": "debug mode for open interpreter developers",
            "type": bool,
            "attribute": {"object": interpreter, "attr_name": "debug"},
        },
        {
            "name": "fast",
            "nickname": "f",
            "help_text": "runs `interpreter --model gpt-4o-mini` and asks OI to be extremely concise (shortcut for `interpreter --profile fast`)",
            "type": bool,
        },
        {
            "name": "multi_line",
            "nickname": "ml",
            "help_text": "enable multi-line inputs starting and ending with ```",
            "type": bool,
            "attribute": {"object": interpreter, "attr_name": "multi_line"},
        },
        {
            "name": "local",
            "nickname": "l",
            "help_text": "setup a local model (shortcut for `interpreter --profile local`)",
            "type": bool,
        },
        {
            "name": "codestral",
            "help_text": "shortcut for `interpreter --profile codestral`",
            "type": bool,
        },
        {
            "name": "assistant",
            "help_text": "shortcut for `interpreter --profile assistant.py`",
            "type": bool,
        },
        {
            "name": "llama3",
            "help_text": "shortcut for `interpreter --profile llama3`",
            "type": bool,
        },
        {
            "name": "groq",
            "help_text": "shortcut for `interpreter --profile groq`",
            "type": bool,
        },
        {
            "name": "vision",
            "nickname": "vi",
            "help_text": "experimentally use vision for supported languages (shortcut for `interpreter --profile vision`)",
            "type": bool,
        },
        {
            "name": "os",
            "nickname": "os",
            "help_text": "deprecated Anthropic computer-use demo (broken with current models); use `interpreter --profile os` for desktop control",
            "type": bool,
        },
        # Special commands
        {
            "name": "reset_profile",
            "help_text": "reset a profile file. run `--reset_profile` without an argument to reset all default profiles",
            "type": str,
            "default": "NOT_PROVIDED",
            "nargs": "?",  # This means you can pass in nothing if you want
        },
        {"name": "profiles", "help_text": "opens profiles directory", "type": bool},
        {
            "name": "local_models",
            "help_text": "opens local models directory",
            "type": bool,
        },
        {
            "name": "conversations",
            "help_text": "list conversations to resume",
            "type": bool,
        },
        {
            "name": "server",
            "help_text": "start open interpreter as a server",
            "type": bool,
        },
        {
            "name": "version",
            "help_text": "get Open Interpreter's version number",
            "type": bool,
        },
        {
            "name": "plain",
            "nickname": "pl",
            "help_text": "set output to plain text",
            "type": bool,
            "attribute": {
                "object": interpreter,
                "attr_name": "plain_text_display",
            },
        },
        {
            "name": "stdin",
            "nickname": "s",
            "help_text": "Run OI in stdin mode",
            "type": bool,
        },
    ]

    if "--stdin" in sys.argv and "--plain" not in sys.argv:
        sys.argv += ["--plain"]

    # i shortcut
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        message = " ".join(sys.argv[1:])
        interpreter.messages.append(
            {
                "role": "user",
                "type": "message",
                "content": "I " + message,
                "sent_at": time.time(),
            }
        )
        sys.argv = sys.argv[:1]

        interpreter.custom_instructions = "UPDATED INSTRUCTIONS: You are in ULTRA FAST, ULTRA CERTAIN mode. Do not ask the user any questions or run code to gathet information. Go as quickly as you can. Run code quickly. Do not plan out loud, simply start doing the best thing. The user expects speed. Trust that the user knows best. Just interpret their ambiguous command as quickly and certainly as possible and try to fulfill it IN ONE COMMAND, assuming they have the right information. If they tell you do to something, just do it quickly in one command, DO NOT try to get more information (for example by running `cat` to get a file's infomration— this is probably unecessary!). DIRECTLY DO THINGS AS FAST AS POSSIBLE."

        files_in_directory = os.listdir()[:100]
        interpreter.custom_instructions += (
            "\nThe files in CWD, which THE USER MAY BE REFERRING TO, are: "
            + ", ".join(files_in_directory)
        )

        # interpreter.debug = True

    # Check for deprecated flags before parsing arguments
    deprecated_flags = {
        "--debug_mode": "--verbose",
    }

    for old_flag, new_flag in deprecated_flags.items():
        if old_flag in sys.argv:
            print(f"\n`{old_flag}` has been renamed to `{new_flag}`.\n")
            time.sleep(1.5)
            sys.argv.remove(old_flag)
            sys.argv.append(new_flag)

    class CustomHelpParser(argparse.ArgumentParser):
        def print_help(self, *args, **kwargs):
            super().print_help(*args, **kwargs)
            special_help_message = '''
Open Interpreter, 2024

Use """ to write multi-line messages.
            '''
            print(special_help_message)

    parser = CustomHelpParser(
        description="Open Interpreter", usage="%(prog)s [options]"
    )

    # Add arguments
    for arg in arguments:
        default = arg.get("default")
        action = arg.get("action", "store_true")
        nickname = arg.get("nickname")

        name_or_flags = [f'--{arg["name"]}']
        if nickname:
            name_or_flags.append(f"-{nickname}")

        # Construct argument name flags
        flags = (
            [f"-{nickname}", f'--{arg["name"]}'] if nickname else [f'--{arg["name"]}']
        )

        if arg["type"] == bool:
            parser.add_argument(
                *flags,
                dest=arg["name"],
                help=arg["help_text"],
                action=action,
                default=default,
            )
        else:
            choices = arg.get("choices")
            parser.add_argument(
                *flags,
                dest=arg["name"],
                help=arg["help_text"],
                type=arg["type"],
                choices=choices,
                default=default,
                nargs=arg.get("nargs"),
            )

    args, unknown_args = parser.parse_known_args()

    # handle unknown arguments
    if unknown_args:
        print(f"\nUnrecognized argument(s): {unknown_args}")
        parser.print_usage()
        print(
            "For detailed documentation of supported arguments, please visit: https://github.com/endolith/open-interpreter/blob/main/docs/settings/all-settings.mdx"
        )
        sys.exit(1)

    if args.profiles:
        open_storage_dir("profiles")
        return

    if args.local_models:
        open_storage_dir("models")
        return

    # "NOT_PROVIDED" means the flag was never passed. A bare `--reset_profile`
    # parses to None, which reset_profile takes as "reset the defaults".
    if args.reset_profile != "NOT_PROVIDED":
        reset_profile(args.reset_profile)
        return

    if args.version:
        oi_version = version("open-interpreter")
        update_name = "Developer Preview"  # Change this with each major update
        print(f"Open Interpreter {oi_version} {update_name}")
        return

    # Deferred: these import litellm (directly or transitively). Placed after all
    # quick-exit flags so --help / --version / --profiles etc. never load them.

    if args.no_highlight_active_line:
        interpreter.highlight_active_line = False

    ### Set attributes on interpreter, so that a profile script can read the arguments passed in via the CLI

    set_attributes(args, arguments)

    ### Apply profile

    # Profile shortcuts, which should probably not exist:

    if args.fast:
        args.profile = "fast.yaml"

    if args.vision:
        args.profile = "vision.yaml"

    if args.os:
        args.profile = "os.py"

    if args.local:
        args.profile = "local.py"
        if args.vision:
            # This is local vision, set up moondream!
            interpreter.toolbox.vision.load()
        if args.os:
            args.profile = "local-os.py"

    if args.codestral:
        args.profile = "codestral.py"
        if args.vision:
            args.profile = "codestral-vision.py"
        if args.os:
            args.profile = "codestral-os.py"

    if args.assistant:
        args.profile = "assistant.py"

    if args.llama3:
        args.profile = "llama3.py"
        if args.vision:
            args.profile = "llama3-vision.py"
        if args.os:
            args.profile = "llama3-os.py"

    if args.groq:
        args.profile = "groq.py"

    interpreter = profile(
        interpreter,
        args.profile or get_argument_dictionary(arguments, "profile")["default"],
    )

    ### Set attributes on interpreter, because the arguments passed in via the CLI should override profile

    set_attributes(args, arguments)

    # The environment variable can only turn telemetry off, never back on
    if os.getenv("DISABLE_TELEMETRY", "false").lower() == "true":
        interpreter.disable_telemetry = True

    ### Set some helpful settings we know are likely to be true

    if interpreter.llm.model == "gpt-4" or interpreter.llm.model == "openai/gpt-4":
        if interpreter.llm.context_window is None:
            interpreter.llm.context_window = 6500
        if interpreter.llm.max_tokens is None:
            interpreter.llm.max_tokens = 4096
        if interpreter.llm.supports_functions is None:
            interpreter.llm.supports_functions = (
                False if "vision" in interpreter.llm.model else True
            )

    elif interpreter.llm.model.startswith("gpt-4") or interpreter.llm.model.startswith(
        "openai/gpt-4"
    ):
        if interpreter.llm.context_window is None:
            interpreter.llm.context_window = 123000
        if interpreter.llm.max_tokens is None:
            interpreter.llm.max_tokens = 4096
        if interpreter.llm.supports_functions is None:
            interpreter.llm.supports_functions = (
                False if "vision" in interpreter.llm.model else True
            )

    if interpreter.llm.model.startswith(
        "gpt-3.5-turbo"
    ) or interpreter.llm.model.startswith("openai/gpt-3.5-turbo"):
        if interpreter.llm.context_window is None:
            interpreter.llm.context_window = 16000
        if interpreter.llm.max_tokens is None:
            interpreter.llm.max_tokens = 4096
        if interpreter.llm.supports_functions is None:
            interpreter.llm.supports_functions = True

    ### Check for update

    try:
        if not interpreter.offline and not args.stdin:
            # This message should actually be pushed into the utility
            if check_for_update():
                interpreter.display_message(
                    "> **A new version of Open Interpreter is available.**\n>Please run: `pip install --upgrade open-interpreter`\n\n---"
                )
    except:
        # Doesn't matter
        pass

    if interpreter.llm.api_base:
        if (
            "/" not in interpreter.llm.model
            and not interpreter.llm.model.lower().startswith("openai/")
            and not interpreter.llm.model.lower().startswith("azure/")
            and not interpreter.llm.model.lower().startswith("deepseek/")
            and not interpreter.llm.model.lower().startswith("dashscope-us/")
            and not interpreter.llm.model.lower().startswith("dashscope-intl/")
            and not interpreter.llm.model.lower().startswith("opencode_go/")
            and not interpreter.llm.model.lower().startswith("ollama")
            and not interpreter.llm.model.lower().startswith("jan")
            and not interpreter.llm.model.lower().startswith("local")
        ):
            interpreter.llm.model = "openai/" + interpreter.llm.model
        elif interpreter.llm.model.lower().startswith("jan/"):
            # Strip jan/ from the model name
            interpreter.llm.model = interpreter.llm.model[4:]

    # If --conversations is used, run conversation_navigator
    if args.conversations:
        conversation_navigator(interpreter)
        return

    if interpreter.llm.model in [
        "claude-3.5",
        "claude-3-5",
        "claude-3.5-sonnet",
        "claude-3-5-sonnet",
    ]:
        interpreter.llm.model = "claude-sonnet-4-6"

    if not args.server:
        # This SHOULD RUN WHEN THE SERVER STARTS. But it can't rn because
        # if you don't have an API key, a prompt shows up, breaking the whole thing.
        validate_llm_settings(
            interpreter
        )  # This should actually just run interpreter.llm.load() once that's == to validate_llm_settings

    if args.server:
        interpreter.server.run()
        return

    interpreter.in_terminal_interface = True

    # Standard in mode
    if args.stdin:
        # Keep this import lazy so importing the CLI entry module for --help or
        # --version stays standard-library-only.
        from ..core.utils.terminal_input import read_input_line

        stdin_input = read_input_line()
        interpreter.plain_text_display = True
        interpreter.chat(stdin_input)
    else:
        interpreter.chat()


def set_attributes(args, arguments):
    for argument_name, argument_value in vars(args).items():
        if argument_value is not None:
            if argument_dictionary := get_argument_dictionary(arguments, argument_name):
                if "attribute" in argument_dictionary:
                    attr_dict = argument_dictionary["attribute"]
                    setattr(attr_dict["object"], attr_dict["attr_name"], argument_value)

                    if args.verbose:
                        print(
                            f"Setting attribute {attr_dict['attr_name']} on {attr_dict['object'].__class__.__name__.lower()} to '{argument_value}'..."
                        )


def get_argument_dictionary(arguments: list[dict], key: str) -> dict:
    if (
        len(
            argument_dictionary_list := list(
                filter(lambda x: x["name"] == key, arguments)
            )
        )
        > 0
    ):
        return argument_dictionary_list[0]
    return {}



def validate_llm_settings(*args, **kwargs):
    """Lazy delegate so callers/tests can patch this module attribute.

    Importing the real module eagerly pulls in litellm, which quick-exit flags
    (`--help`, `--version`, `--profiles`) must not pay for.
    """
    from .validate_llm_settings import validate_llm_settings as _validate

    return _validate(*args, **kwargs)

def main():
    # --help / -h / --version exit immediately inside start_terminal_interface
    # (argparse calls sys.exit), so skip the heavy interpreter import entirely.
    _FAST_EXIT_FLAGS = {"--help", "-h", "--version"}
    if _FAST_EXIT_FLAGS.intersection(sys.argv):
        # The argument table dereferences interpreter.<obj> for every setting
        # (llm, decision_model, ...) before argparse can exit. A stub with a
        # fixed attribute list breaks --help/--version each time a new object
        # joins that table (c55c92c added decision_model and crashed both), so
        # missing attributes resolve to further stubs instead.
        class _Stub:
            def __getattr__(self, name):
                if name.startswith("__"):
                    raise AttributeError(name)
                value = _Stub()
                setattr(self, name, value)
                return value

        start_terminal_interface(_Stub())
        return  # unreachable; already exited

    from interpreter import interpreter

    try:
        start_terminal_interface(interpreter)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
    except KeyboardInterrupt:
        # Ctrl-C ends the session quietly; the finally block does the cleanup.
        pass
    finally:
        interpreter.terminal.terminate()
