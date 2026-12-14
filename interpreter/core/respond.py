import json
import os
import re
import sys
import time
import traceback

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import html2text
import litellm
from rich import box, get_console
from rich import print as rich_print
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .render_message import render_message


def _pending_code_message(messages):
    """The code message awaiting execution, ignoring trailing reasoning-only chunks.

    Thinking models can emit a final message chunk carrying only reasoning, which
    lands after the code block. Execution keys off the last meaningful message,
    not strictly messages[-1], or that reasoning chunk silently stops the code
    from running.
    """
    for message in reversed(messages):
        if message.get("type") == "code":
            return message
        if (
            message.get("type") == "message"
            and not (message.get("content") or "").strip()
            and message.get("reasoning_content")
        ):
            continue
        return None
    return None


def _error_body_parts(error_str):
    """Return the provider's error text and whether it is Markdown.

    Gateways (OpenRouter, Cloudflare, nginx) often answer a failed request with
    an HTML error page rather than JSON, and the useful part is buried under
    <!DOCTYPE html>... Other providers send a JSON body, which as one line
    hides the fields that make the error actionable. Both conversions produce
    Markdown. A plain provider message passes through untouched, so the display
    path can use a literal Text renderable and Rich does not consume diagnostic
    tokens such as <image>.
    """
    lower = error_str.lower()
    markers = [i for i in (lower.find("<!doctype"), lower.find("<html")) if i != -1]
    if not markers:
        json_body = _json_error_body(error_str)
        if json_body is not None:
            return json_body, True
        return error_str, False

    try:
        converter = html2text.HTML2Text()
        converter.body_width = 0  # Let Rich handle reflowing
        start = min(markers)
        # The text before the markup names the exception class and provider,
        # which is the context this panel exists to show. Keep it.
        prefix = error_str[:start].strip()
        body = converter.handle(error_str[start:]).strip()
        text = f"{prefix}\n\n{body}".strip() if prefix else body
    except Exception:
        return error_str, False

    if not text:
        return error_str, False
    return text, True


def _error_body(error_str):
    """Return the provider's error as plain text, unwrapping an HTML body.

    Gateways often answer with an HTML page; the useful part is buried under
    <!DOCTYPE html>... Plain messages pass through unchanged.
    """
    return _error_body_parts(error_str)[0]


def _print_provider_error(renderable, *, ascii_only=False, console=None):
    panel_options = {"box": box.ASCII} if ascii_only else {}
    panel = Panel(
        renderable,
        border_style="red",
        title="Provider error",
        title_align="left",
        **panel_options,
    )
    if console is None:
        rich_print(panel)
    else:
        console.print(panel)


def _json_error_body(error_str):
    """Format a JSON error body as Markdown bullets, or return None.

    OpenRouter and DeepSeek send `{"error": {...}}` as the message. As a string
    that is a single unreadable line; as bullets the fields (`message`, `type`,
    `code`, `param`) line up under the provider's own wording. litellm usually
    renders the body as a Python repr (single quotes), which is not JSON, so
    this fires only for real JSON bodies and falls back silently otherwise.
    A body nested past the recursion limit also returns None, so the caller
    shows the original message rather than a formatter crash.
    """
    start, end = error_str.find("{"), error_str.rfind("}")
    if start == -1 or end <= start:
        return None

    # The slice starts at the first "{" and ends at the last "}", so anything
    # that parses here is an object: only its values can be arrays or scalars.
    def bullets(mapping, depth):
        pad = "  " * depth
        if isinstance(mapping, dict):
            lines = []
            for key, item in mapping.items():
                if isinstance(item, (dict, list)):
                    lines.append(f"{pad}- **{key}**:")
                    lines.extend(bullets(item, depth + 1))
                else:
                    lines.append(f"{pad}- **{key}**: {item}")
            return lines

        lines = []
        for item in mapping:
            if isinstance(item, (dict, list)):
                lines.append(f"{pad}-")
                lines.extend(bullets(item, depth + 1))
            else:
                lines.append(f"{pad}- {item}")
        return lines

    # Deep nesting can exceed the interpreter's recursion limit while parsing
    # or while building bullets; the raw message is more useful than a
    # formatter traceback, and the provider's error must not be replaced by it.
    try:
        data = json.loads(error_str[start : end + 1])
        body = "\n".join(bullets(data, 0))
    except (TypeError, ValueError, RecursionError):
        return None

    # The text before the JSON names the exception class and provider, which is
    # the context this panel exists to show. Keep it, as the HTML path does.
    # Text after the JSON (e.g. "LiteLLM Retried: N times") is just as
    # actionable and was visible before the body was formatted, so keep it too.
    prefix = error_str[:start].strip()
    suffix = error_str[end + 1 :].strip()
    return "\n\n".join(part for part in (prefix, body, suffix) if part)


def display_provider_error(error):
    """Show the provider's own error message, boxed, instead of paraphrasing it.

    The provider knows what went wrong and has usually already said it well.
    Substituting our own prose loses the detail that makes the error
    actionable (which parameter, which model, which account) and, when the
    guess is wrong, actively misleads.
    """
    error_str = str(error)
    if not error_str.strip():
        # Some providers raise with no message at all. Naming the type is more
        # use than an empty box.
        error_str = type(error).__name__

    body, is_markdown = _error_body_parts(error_str)
    renderable = Markdown(body) if is_markdown else Text(body)
    try:
        _print_provider_error(renderable)
    except Exception:
        # A strict ASCII stdout cannot encode a non-ASCII provider message.
        # Fall back to escaped text so displaying the error never replaces the
        # caller's original exception with an encoding failure.
        escaped = body.encode("ascii", "backslashreplace").decode("ascii")
        # Rich keeps the failed write in its global buffer, so every later print
        # on that console retries the same unencodable text. Discard it before
        # rendering elsewhere, or the next message fails too.
        try:
            get_console()._buffer.clear()
        except Exception:
            pass
        try:
            # A fresh console avoids the poisoned buffer and uses the same
            # ASCII-only panel to match the terminal's encoding.
            _print_provider_error(Text(escaped), ascii_only=True, console=Console())
        except Exception:
            try:
                print(f"Provider error: {escaped}", file=sys.stderr)
            except Exception:
                pass


def _provider_hint(error, interpreter):
    """Return a provider-agnostic hint for a recognized failure, or None.

    The panel carries the provider's own message; this only adds advice that is
    true across providers. It deliberately does not guess at a billing page or
    offer the removed hosted model.
    """
    message = str(error).lower()
    if (
        isinstance(error, litellm.exceptions.AuthenticationError)
        or "authenticationerror" in message
    ):
        hint = "Check the API key for this provider."
        if getattr(interpreter.llm, "api_key", None):
            hint += (
                " `llm.api_key` is set in your profile/config; if you pass a "
                "different `--model` or `--api_key` on the command line, they "
                "must match the same provider."
            )
        return hint
    if (
        isinstance(error, litellm.exceptions.RateLimitError)
        or any(
            marker in message
            for marker in ("rate limit", "rate-limit", "rate limited", "quota")
        )
        or re.search(r"\b429\b", message)
    ):
        return (
            "The provider rate-limited this request or your quota is exhausted; "
            "retry later or check the provider's billing."
        )
    if isinstance(error, litellm.exceptions.NotFoundError) or re.search(
        r"\bmodel\b.{0,80}\b(does not exist|not found|unknown model|no such model)\b",
        message,
    ):
        return "Check the model name."
    if "do not have access" in message or "does not have access" in message:
        return "Check the model name and that your account has access to it."
    return None


def display_provider_hint(error, interpreter):
    """Print a provider-agnostic hint after the provider's own error panel."""
    hint = _provider_hint(error, interpreter)
    if hint:
        interpreter.display_message(f"> **Hint:** {hint}")


def respond(interpreter):
    """
    Yields chunks.
    Responds until it decides not to run any more code or say anything else.
    """

    last_unsupported_code = ""
    insert_loop_message = False

    while True:
        ## RENDER SYSTEM MESSAGE ##

        system_message = interpreter.system_message

        # Add language-specific system messages
        for language in interpreter.computer.terminal.languages:
            if hasattr(language, "system_message"):
                system_message += "\n\n" + language.system_message

        # Add custom instructions
        if interpreter.custom_instructions:
            system_message += "\n\n" + interpreter.custom_instructions

        # Add computer API system message
        if interpreter.computer.import_computer_api:
            if interpreter.computer.system_message not in system_message:
                system_message = (
                    system_message + "\n\n" + interpreter.computer.system_message
                )

        # Storing the messages so they're accessible in the interpreter's computer
        # no... this is a huge time sink.....
        # if interpreter.sync_computer:
        #     output = interpreter.computer.run(
        #         "python", f"messages={interpreter.messages}"
        #     )

        ## Rendering ↓
        rendered_system_message = render_message(interpreter, system_message)
        ## Rendering ↑

        rendered_system_message = {
            "role": "system",
            "type": "message",
            "content": rendered_system_message,
        }

        # Create the version of messages that we'll send to the LLM
        messages_for_llm = interpreter.messages.copy()
        messages_for_llm = [rendered_system_message] + messages_for_llm

        if insert_loop_message:
            messages_for_llm.append(
                {
                    "role": "user",
                    "type": "message",
                    "content": loop_message,
                }
            )
            # Yield two newlines to separate the LLMs reply from previous messages.
            yield {"role": "assistant", "type": "message", "content": "\n\n"}
            insert_loop_message = False

        ### RUN THE LLM ###

        assert (
            len(interpreter.messages) > 0
        ), "User message was not passed in. You need to pass in at least one message."

        # Did the LLM add anything to the conversation this time around? An
        # empty reply is stored nowhere, so the transcript is unchanged and
        # re-prompting would send the identical request again, forever.
        llm_made_progress = True

        if _pending_code_message(interpreter.messages) is None:
            # No code is pending: call the LLM. A code block runs below.
            transcript_before_llm = (
                len(interpreter.messages),
                interpreter.messages[-1].get("content"),
            )
            try:
                for chunk in interpreter.llm.run(messages_for_llm):
                    yield {"role": "assistant", **chunk}

                llm_made_progress = (
                    len(interpreter.messages),
                    interpreter.messages[-1].get("content"),
                ) != transcript_before_llm

            except litellm.exceptions.BudgetExceededError:
                interpreter.display_message(
                    f"""> Max budget exceeded

                    **Session spend:** ${litellm._current_cost}
                    **Max budget:** ${interpreter.llm.max_budget}

                    Press CTRL-C then run `interpreter --max_budget [higher USD amount]` to proceed.
                """
                )
                break

            except Exception as e:
                display_provider_error(e)
                display_provider_hint(e, interpreter)
                try:
                    e._oi_provider_error_displayed = True
                except Exception:
                    pass
                raise

        ### RUN CODE (if it's there) ###

        code_message = _pending_code_message(interpreter.messages)
        if code_message is not None:
            if interpreter.verbose:
                print("Running code:", code_message)

            try:
                # What language/code do you want to run?
                language = code_message["format"].lower().strip()
                code = code_message["content"]

                if code.startswith("`\n"):
                    code = code[2:].strip()
                    if interpreter.verbose:
                        print("Removing `\n")
                    code_message["content"] = code  # So the LLM can see it.

                # A common hallucination
                if code.startswith("functions.execute("):
                    edited_code = code.replace("functions.execute(", "").rstrip(")")
                    try:
                        code_dict = json.loads(edited_code)
                        language = code_dict.get("language", language)
                        code = code_dict.get("code", code)
                        code_message[
                            "content"
                        ] = code  # So the LLM can see it.
                        code_message[
                            "format"
                        ] = language  # So the LLM can see it.
                    except:
                        pass

                # print(code)
                # print("---")
                # time.sleep(2)

                if code.strip().endswith("executeexecute"):
                    code = code.replace("executeexecute", "")
                    try:
                        code_message[
                            "content"
                        ] = code  # So the LLM can see it.
                    except:
                        pass

                if code.replace("\n", "").replace(" ", "").startswith('{"language":'):
                    try:
                        code_dict = json.loads(code)
                        if set(code_dict.keys()) == {"language", "code"}:
                            language = code_dict["language"]
                            code = code_dict["code"]
                            code_message[
                                "content"
                            ] = code  # So the LLM can see it.
                            code_message[
                                "format"
                            ] = language  # So the LLM can see it.
                    except:
                        pass

                if code.replace("\n", "").replace(" ", "").startswith("{language:"):
                    try:
                        code = code.replace("language: ", '"language": ').replace(
                            "code: ", '"code": '
                        )
                        code_dict = json.loads(code)
                        if set(code_dict.keys()) == {"language", "code"}:
                            language = code_dict["language"]
                            code = code_dict["code"]
                            code_message[
                                "content"
                            ] = code  # So the LLM can see it.
                            code_message[
                                "format"
                            ] = language  # So the LLM can see it.
                    except:
                        pass

                # Normalize aliases ("bash" -> "shell", "py" -> "python") after
                # the wrapped-code extraction above, which can replace the
                # language again (`{"language": "py", ...}`). This must run
                # before the python-only fix-ups below so aliased blocks share
                # one process and hit them (#323). Via get_language (rather
                # than Terminal.canonical_language) so stubbed terminals in
                # tests keep working.
                lang_class = interpreter.computer.terminal.get_language(language)
                if lang_class is not None:
                    language = lang_class.name.lower()
                    code_message["format"] = language

                if (
                    language == "text"
                    or language == "markdown"
                    or language == "plaintext"
                ):
                    # It does this sometimes just to take notes. Let it, it's useful.
                    # In the future we should probably not detect this behavior as code at all.
                    real_content = code_message["content"]
                    code_message.clear()
                    code_message.update(
                        {
                            "role": "assistant",
                            "type": "message",
                            "content": f"```\n{real_content}\n```",
                        }
                    )
                    continue

                # Is this language enabled/supported?
                if interpreter.computer.terminal.get_language(language) is None:
                    output = f"`{language}` disabled or not supported."

                    yield {
                        "role": "computer",
                        "type": "console",
                        "format": "output",
                        "content": output,
                    }

                    # Let the response continue so it can deal with the unsupported code in another way. Also prevent looping on the same piece of code.
                    if code != last_unsupported_code:
                        last_unsupported_code = code
                        continue
                    else:
                        break

                # Is there any code at all?
                if code.strip() == "":
                    yield {
                        "role": "computer",
                        "type": "console",
                        "format": "output",
                        "content": "Code block was empty. Please try again, be sure to write code before executing.",
                    }
                    # Without breaking, the loop re-enters this branch forever because
                    # the code message is still empty.
                    break

                # Yield a message, such that the user can stop code execution if they want to
                try:
                    yield {
                        "role": "computer",
                        "type": "confirmation",
                        "format": "execution",
                        "content": {
                            "type": "code",
                            "format": language,
                            "content": code,
                        },
                    }
                except GeneratorExit:
                    # The user might exit here.
                    # We need to tell python what we (the generator) should do if they exit
                    break

                # They may have edited the code! Grab it again
                code = [m for m in interpreter.messages if m["type"] == "code"][-1][
                    "content"
                ]

                # don't let it import computer — we handle that!
                if interpreter.computer.import_computer_api and language == "python":
                    code = code.replace("import computer\n", "pass\n")
                    code = re.sub(
                        r"import computer\.(\w+) as (\w+)", r"\2 = computer.\1", code
                    )
                    code = re.sub(
                        r"from computer import (.+)",
                        lambda m: "\n".join(
                            f"{x.strip()} = computer.{x.strip()}"
                            for x in m.group(1).split(", ")
                        ),
                        code,
                    )
                    code = re.sub(r"import computer\.\w+\n", "pass\n", code)
                    # If it does this it sees the screenshot twice (which is expected jupyter behavior)
                    if any(
                        code.strip().split("\n")[-1].startswith(text)
                        for text in [
                            "computer.display.view",
                            "computer.display.screenshot",
                            "computer.view",
                            "computer.screenshot",
                        ]
                    ):
                        code = code + "\npass"

                # sync up some things (is this how we want to do this?)
                interpreter.computer.verbose = interpreter.verbose
                interpreter.computer.debug = interpreter.debug
                interpreter.computer.emit_images = interpreter.llm.supports_vision
                interpreter.computer.max_output = interpreter.max_output

                # sync up the interpreter's computer with your computer
                try:
                    if interpreter.sync_computer and language == "python":
                        computer_dict = interpreter.computer.to_dict()
                        if "_hashes" in computer_dict:
                            computer_dict.pop("_hashes")
                        if "system_message" in computer_dict:
                            computer_dict.pop("system_message")
                        computer_json = json.dumps(computer_dict)
                        sync_code = f"""import json\ncomputer.load_dict(json.loads('''{computer_json}'''))"""
                        interpreter.computer.run("python", sync_code)
                except Exception as e:
                    if interpreter.debug:
                        raise
                    print(str(e))
                    print("Failed to sync iComputer with your Computer. Continuing...")

                ## ↓ CODE IS RUN HERE

                for line in interpreter.computer.run(language, code, stream=True):
                    yield {"role": "computer", **line}

                ## ↑ CODE IS RUN HERE

                # sync up your computer with the interpreter's computer
                try:
                    if interpreter.sync_computer and language == "python":
                        # sync up the interpreter's computer with your computer
                        result = interpreter.computer.run(
                            "python",
                            """
                            import json
                            computer_dict = computer.to_dict()
                            if '_hashes' in computer_dict:
                                computer_dict.pop('_hashes')
                            if "system_message" in computer_dict:
                                computer_dict.pop("system_message")
                            print(json.dumps(computer_dict))
                            """,
                        )
                        result = result[-1]["content"]
                        interpreter.computer.load_dict(
                            json.loads(result.strip('"').strip("'"))
                        )
                except Exception as e:
                    if interpreter.debug:
                        raise
                    print(str(e))
                    print("Failed to sync your Computer with iComputer. Continuing.")

                # yield final "active_line" message, as if to say, no more code is running. unhighlight active lines
                # (is this a good idea? is this our responsibility? i think so — we're saying what line of code is running! ...?)
                yield {
                    "role": "computer",
                    "type": "console",
                    "format": "active_line",
                    "content": None,
                }

            except KeyboardInterrupt:
                break  # It's fine.
            except:
                yield {
                    "role": "computer",
                    "type": "console",
                    "format": "output",
                    "content": traceback.format_exc(),
                }

        else:
            ## LOOP MESSAGE
            # This makes it utter specific phrases if it doesn't want to be told to "Proceed."

            loop_message = interpreter.loop_message
            if interpreter.os:
                loop_message = loop_message.replace(
                    "If the entire task I asked for is done,",
                    "If the entire task I asked for is done, take a screenshot to verify it's complete, or if you've already taken a screenshot and verified it's complete,",
                )
            loop_breakers = interpreter.loop_breakers

            if (
                interpreter.loop
                and llm_made_progress
                and interpreter.messages
                and interpreter.messages[-1].get("role", "") == "assistant"
                and not any(
                    task_status in interpreter.messages[-1].get("content", "")
                    for task_status in loop_breakers
                )
            ):
                # Remove past loop_message messages
                interpreter.messages = [
                    message
                    for message in interpreter.messages
                    if message.get("content", "") != loop_message
                ]
                # Combine adjacent assistant messages, so hopefully it learns to just keep going!
                combined_messages = []
                for message in interpreter.messages:
                    if (
                        combined_messages
                        and message["role"] == "assistant"
                        and combined_messages[-1]["role"] == "assistant"
                        and message["type"] == "message"
                        and combined_messages[-1]["type"] == "message"
                    ):
                        combined_messages[-1]["content"] += "\n" + message["content"]
                    else:
                        combined_messages.append(message)
                interpreter.messages = combined_messages

                # Send model the loop_message:
                insert_loop_message = True

                continue

            # Doesn't want to run code. We're done!
            break

    return
