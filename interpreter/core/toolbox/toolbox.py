import inspect
import json
import os
import platform

from .ai.ai import Ai
from .browser.browser import Browser
from .calendar.calendar import Calendar
from .clipboard.clipboard import Clipboard
from .contacts.contacts import Contacts
from .display.display import Display
from .files.files import Files
from .history.history import History
from .keyboard.keyboard import Keyboard
from .mail.mail import Mail
from .mouse.mouse import Mouse
from .os.os import Os
from .web.web import DEFAULT_ANSWER_TIMEOUT, DEFAULT_TIMEOUT, Web
from .skills.skills import Skills
from .sms.sms import SMS
from .vision.vision import Vision


class Toolbox:
    def __init__(self, interpreter):
        self.interpreter = interpreter

        self.offline = False
        self.verbose = False
        self.debug = False

        self.mouse = Mouse(self)
        self.keyboard = Keyboard(self)
        self.display = Display(self)
        self.clipboard = Clipboard(self)
        self.mail = Mail(self)
        self.sms = SMS(self)
        self.calendar = Calendar(self)
        self.contacts = Contacts(self)
        self.browser = Browser(self)
        self.os = Os(self)
        self.web = Web(self)
        self.vision = Vision(self)
        self.skills = Skills(self)
        self.ai = Ai(self)
        self._ai2 = None
        self.files = Files(self)
        self.history = History(self)

        self.emit_images = True
        self.api_base = "https://api.openinterpreter.com/v0"
        self.save_skills = True

        self.import_toolbox_api = False  # Defaults to false
        self._has_imported_toolbox_api = False  # Because we only want to do this once

        self.import_skills = False
        self._has_imported_skills = False
        self.max_output = (
            self.interpreter.max_output
        )  # Should mirror interpreter.max_output
        self.web_timeout = getattr(
            self.interpreter, "web_timeout", DEFAULT_TIMEOUT
        )  # Should mirror interpreter.web_timeout
        self.web_answer_timeout = getattr(
            self.interpreter, "web_answer_timeout", DEFAULT_ANSWER_TIMEOUT
        )  # Should mirror interpreter.web_answer_timeout

        self._system_message_override = None

    @property
    def ai2(self):
        """Lazily initialize ai2 so LiteLLM setup only happens on first real use."""
        if self._ai2 is None:
            # Imported here, not at module scope: ai2 pulls in litellm and the
            # OpenAI SDK, which are only needed once an ai2 helper is called.
            from .ai2 import Ai2

            self._ai2 = Ai2(self)
        return self._ai2

    @ai2.setter
    def ai2(self, value):
        self._ai2 = value

    @property
    def system_message(self):
        toolbox_tools = "\n".join(
            self._get_all_toolbox_tools_signature_and_description()
        )
        mac_only_note = ""
        if platform.system() != "Darwin":
            mac_only_note = "\n\nNote: `toolbox.mail`, `toolbox.sms`, `toolbox.calendar`, and `toolbox.contacts` are macOS-only and cannot be used on this system.\n"
        vision_note = ""
        if getattr(self.interpreter.llm, "supports_vision", None) is False:
            vision_note = "\n\nNote: The `view_image` tool is not available as this is a non-vision model; use `toolbox.vision.query(path=..., query='...')` for image descriptions.\n"
        history_note = ""
        conversation_filename = getattr(self.interpreter, "conversation_filename", None)
        history_path = getattr(self.interpreter, "conversation_history_path", None)
        if (
            isinstance(conversation_filename, str)
            and conversation_filename
            and isinstance(history_path, str)
            and history_path
        ):
            conversation_file = os.path.join(history_path, conversation_filename)
            history_note = (
                "\n\n## Your conversation history\n"
                f"This conversation is saved to `{conversation_file}`. "
                "To recall earlier messages — including ones dropped from your context — "
                "call `toolbox.history.search(query)` or "
                "`toolbox.history.get(start=..., end=...)`. They read this conversation "
                "by default; pass `file='...'` to read another saved conversation.\n"
            )
        if self._system_message_override is not None:
            return self._system_message_override
        return f"""

## The `toolbox` API

A `toolbox` object is ALREADY AVAILABLE in your execution environment, and can be used for many tasks:

```python
{toolbox_tools}
```
{mac_only_note}{vision_note}{history_note}
Do NOT `import toolbox`, or try to import any of its sub-modules. The `toolbox` object is already available as a variable in your namespace.

To see what any object offers — including toolbox modules — run `introspect(obj, pattern='', brief=False, doc=False, src=False, private=False)` before calling it (it prints and returns None, and is a bare kernel global, NOT `toolbox.introspect`; do not import it). Anchor `^name$` when you mean one member. Never guess how to use functions or what their return format is—the output reports what you need.

    """.strip()

    @system_message.setter
    def system_message(self, value):
        self._system_message_override = value

    # Backward compatibility: allow profiles to use import_computer_api
    @property
    def import_computer_api(self):
        return self.import_toolbox_api

    @import_computer_api.setter
    def import_computer_api(self, value):
        self.import_toolbox_api = value

    # Shortcut for interpreter.terminal.languages
    @property
    def languages(self):
        return self.interpreter.terminal.languages

    @languages.setter
    def languages(self, value):
        self.interpreter.terminal.languages = value

    def _get_all_toolbox_tools_list(self):
        tools = [
            self.mouse,
            self.keyboard,
            self.display,
            self.clipboard,
            self.browser,
            self.os,
            self.web,
            self.vision,
            self.skills,
            self.ai,
            self.ai2,
            self.files,
            self.history,
        ]
        if platform.system() == "Darwin":
            tools = (
                tools[:4] + [self.mail, self.sms, self.calendar, self.contacts] + tools[4:]
            )
        return tools

    def _get_all_toolbox_tools_signature_and_description(self):
        """
        This function returns a list of all the toolbox tools that are available with their signature and description from the function docstrings.
        for example:
        toolbox.browser.search(query) # Searches the web for the specified query and returns the results.
        toolbox.calendar.create_event(title: str, start_date: datetime.datetime, end_date: datetime.datetime, location: str = "", notes: str = "", calendar: str = None) -> str # Creates a new calendar event in the default calendar with the given parameters using AppleScript.
        """
        tools = self._get_all_toolbox_tools_list()
        tools_signature_and_description = []
        for tool in tools:
            tool_info = self._extract_tool_info(tool)

            # Add module docstring as section header if available
            if tool_info.get("module_doc"):
                tools_signature_and_description.append(f"\n# {tool.__class__.__name__}: {tool_info['module_doc']}")

            for method in tool_info["methods"]:
                # Format as tool_signature # tool_description (first line only)
                formatted_info = f"{method['signature']} # {method['description']}"
                tools_signature_and_description.append(formatted_info)
        return tools_signature_and_description

    def _extract_tool_info(self, tool):
        """
        Helper function to extract the signature and description of a tool's methods.
        """
        tool_info = {"signature": tool.__class__.__name__, "methods": []}

        # Extract module docstring (first line only)
        if tool.__class__.__module__:
            try:
                import sys
                module = sys.modules.get(tool.__class__.__module__)
                if module and module.__doc__:
                    # Get first line of module docstring
                    first_line = module.__doc__.strip().split('\n')[0].strip()
                    if first_line:
                        tool_info["module_doc"] = first_line
            except:
                pass
        if tool.__class__.__name__ == "Browser":
            methods = []
            for name in dir(tool):
                if "driver" in name:
                    continue  # Skip methods containing 'driver' in their name
                attr = getattr(tool, name)
                if (
                    callable(attr)
                    and not name.startswith("_")
                    and not hasattr(attr, "__wrapped__")
                    and not isinstance(attr, property)
                ):
                    # Construct the method signature manually
                    param_str = ", ".join(
                        param
                        for param in attr.__code__.co_varnames[
                            : attr.__code__.co_argcount
                        ]
                    )
                    full_signature = f"toolbox.{tool.__class__.__name__.lower()}.{name}({param_str})"
                    # Get the method description (first line only)
                    method_description = self._get_first_line(attr.__doc__)
                    # Get return format information if available
                    return_format = self._extract_return_format(attr.__doc__)
                    if return_format:
                        method_description += f" Returns: {return_format}"
                    # Append the method details
                    tool_info["methods"].append(
                        {
                            "signature": full_signature,
                            "description": method_description,
                        }
                    )
            return tool_info

        for name, method in inspect.getmembers(tool, predicate=inspect.ismethod):
            # Check if the method should be ignored based on its decorator
            if not name.startswith("_") and not hasattr(method, "__wrapped__"):
                # Get the method signature
                method_signature = inspect.signature(method)
                # Construct the signature string without *args and **kwargs
                param_str = ", ".join(
                    f"{param.name}"
                    if param.default == param.empty
                    else f"{param.name}={param.default!r}"
                    for param in method_signature.parameters.values()
                    if param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
                )
                full_signature = (
                    f"toolbox.{tool.__class__.__name__.lower()}.{name}({param_str})"
                )
                # Get the method description (first line only)
                method_description = self._get_first_line(method.__doc__)
                # Get return format information if available
                return_format = self._extract_return_format(method.__doc__)
                if return_format:
                    method_description += f" Returns: {return_format}"
                # Append the method details
                tool_info["methods"].append(
                    {
                        "signature": full_signature,
                        "description": method_description,
                    }
                )

        # ------------------------------------------------------------------
        # Include read-only @property attributes (e.g., ai2.available_models)
        # ------------------------------------------------------------------
        for attr_name, attr_value in inspect.getmembers(tool.__class__):
            if isinstance(attr_value, property) and not attr_name.startswith("_"):
                full_signature = (
                    f"toolbox.{tool.__class__.__name__.lower()}.{attr_name}"
                )
                prop_doc = self._get_first_line(attr_value.fget.__doc__)
                # Get return format information if available
                return_format = self._extract_return_format(attr_value.fget.__doc__)
                if return_format:
                    prop_doc += f" Returns: {return_format}"
                tool_info["methods"].append(
                    {
                        "signature": full_signature,
                        "description": prop_doc,
                    }
                )
        return tool_info

    def _get_first_line(self, docstring):
        """Extract the first line of a docstring for concise documentation."""
        if not docstring:
            return ""
        # Split on double newline (paragraph break) or single newline
        first_line = docstring.strip().split('\n\n')[0].split('\n')[0].strip()
        return first_line

    def _extract_return_format(self, docstring):
        """Extract return format information from docstring Returns: section."""
        if not docstring:
            return ""

        # Look for "Returns:" section
        lines = docstring.split('\n')
        in_returns_section = False
        return_lines = []
        section_keywords = ['Example:', 'Examples:', 'Args:', 'Arguments:', 'Parameters:', 'Raises:', 'Note:', 'Notes:', 'See also:', 'See Also:']

        for line in lines:
            stripped = line.strip()
            if stripped.startswith('Returns:'):
                in_returns_section = True
                # Get the content after "Returns:"
                content = stripped[8:].strip()  # Remove "Returns:"
                if content:
                    return_lines.append(content)
                continue

            if in_returns_section:
                # Stop at empty line if we already have content
                if stripped == '':
                    if return_lines:
                        break
                    continue
                # Check if this is a new section
                for keyword in section_keywords:
                    if stripped.startswith(keyword):
                        break
                else:
                    # Not a new section, continue collecting
                    if stripped:
                        return_lines.append(stripped)
                        continue
                # Found a new section, stop
                break

        if return_lines:
            return ' '.join(return_lines).strip()
        return ""

    def run(self, *args, **kwargs):
        """
        Shortcut for interpreter.terminal.run
        """
        return self.interpreter.terminal.run(*args, **kwargs)

    def exec(self, code):
        """
        Shortcut for interpreter.terminal.run("bash", code)
        It has hallucinated this.
        """
        return self.interpreter.terminal.run("bash", code)

    def run_bash(self, code, **kwargs):
        return self.interpreter.terminal.run("bash", code, **kwargs)

    def run_cmd(self, code, **kwargs):
        return self.interpreter.terminal.run("cmd", code, **kwargs)

    def stop(self):
        """
        Shortcut for interpreter.terminal.stop
        """
        return self.interpreter.terminal.stop()

    def terminate(self):
        """
        Shortcut for interpreter.terminal.terminate
        """
        return self.interpreter.terminal.terminate()

    def screenshot(self, *args, **kwargs):
        """
        Shortcut for toolbox.display.screenshot
        """
        return self.display.screenshot(*args, **kwargs)

    def view(self, *args, **kwargs):
        """
        Shortcut for toolbox.display.screenshot
        """
        return self.display.screenshot(*args, **kwargs)

    def to_dict(self):
        def json_serializable(obj):
            try:
                json.dumps(obj)
                return True
            except:
                return False

        return {k: v for k, v in self.__dict__.items() if json_serializable(v)}

    def load_dict(self, data_dict):
        for key, value in data_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
