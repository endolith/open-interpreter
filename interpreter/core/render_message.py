import re

from .computer.utils.save_skills import suppress_save_skills


def render_message(interpreter, message):
    """
    Renders a dynamic message into a string.
    """
    with suppress_save_skills(interpreter.computer):
        # Split the message into parts by {{ and }}, including multi-line strings
        parts = re.split(r"({{.*?}})", message, flags=re.DOTALL)

        for i, part in enumerate(parts):
            # If the part is enclosed in {{ and }}
            if part.startswith("{{") and part.endswith("}}"):
                # Run the code inside the brackets
                output = interpreter.computer.run(
                    "python", part[2:-2].strip(), display=interpreter.verbose
                )

                # Extract the output content
                outputs = (
                    line["content"]
                    for line in output
                    if line.get("format") == "output"
                    and "IGNORE_ALL_ABOVE_THIS_LINE" not in line["content"]
                )

                # Replace the part with the output
                parts[i] = "\n".join(outputs)

        # Join the parts back into the message
        return "".join(parts).strip()
