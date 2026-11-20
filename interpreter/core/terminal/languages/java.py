import os
import queue
import re
import subprocess
import threading
import time
import traceback
from .subprocess_language import SubprocessLanguage

class Java(SubprocessLanguage):
    file_extension = "java"
    name = "Java"
    execution_mode = "per_block"  # Compiles and runs a fresh JVM process for each code block; no state persists.

    def __init__(self):
        super().__init__()
        self.start_cmd = None  # We will handle the start command in the run method

    def preprocess_code(self, code):
        return preprocess_java(code)

    def line_postprocessor(self, line):
        # Keep the line terminator: the console prints output chunks with
        # end="", so stripping it would run every line of program output
        # together (and eat the indentation of stack traces and formatted
        # output). javac's own diagnostics never pass through here.
        return line

    def detect_end_of_execution(self, line):
        return "##end_of_execution##" in line

    def run(self, code):
        file_name = None
        class_file = None
        try:
            # Extract the class name from the code
            match = re.search(r'class\s+(\w+)', code)
            if not match:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "Error: No class definition found in the provided code."
                }
                return

            class_name = match.group(1)
            file_name = f"{class_name}.java"

            # Write the Java code to a file, preserving newlines
            with open(file_name, "w", newline='\n') as file:
                file.write(code)

            # Compile the Java code
            compile_process = subprocess.Popen(
                ["javac", file_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            stdout, stderr = compile_process.communicate()

            if compile_process.returncode != 0:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": f"Compilation Error:\n{stderr}"
                }
                return

            # Run the compiled Java code
            run_process = subprocess.Popen(
                ["java", class_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            stdout_thread = threading.Thread(
                target=self.handle_stream_output,
                args=(run_process.stdout, False),
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=self.handle_stream_output,
                args=(run_process.stderr, True),
                daemon=True,
            )

            stdout_thread.start()
            stderr_thread.start()

            stdout_thread.join()
            stderr_thread.join()

            run_process.wait()
            self.done.set()

            while True:
                if not self.output_queue.empty():
                    yield self.output_queue.get()
                else:
                    time.sleep(0.1)
                try:
                    output = self.output_queue.get(timeout=0.3)
                    yield output
                except queue.Empty:
                    if self.done.is_set():
                        for _ in range(3):
                            if not self.output_queue.empty():
                                yield self.output_queue.get()
                            time.sleep(0.2)
                        break

        except Exception as e:
            yield {
                "type": "console",
                "format": "output",
                "content": f"{traceback.format_exc()}"
            }
        finally:
            # Clean up the generated Java files
            if file_name and os.path.exists(file_name):
                os.remove(file_name)
            if file_name:
                class_file = file_name.replace(".java", ".class")
            if class_file and os.path.exists(class_file):
                os.remove(class_file)

def preprocess_java(code):
    """
    Add active line markers (when enabled) and end of execution marker.
    """
    active_line_enabled = (
        os.environ.get("INTERPRETER_ACTIVE_LINE_DETECTION", "True").lower() == "true"
    )

    lines = code.split("\n")
    processed_lines = []

    for i, line in enumerate(lines, 1):
        if active_line_enabled:
            processed_lines.append(f'System.out.println("##active_line{i}##");')
        processed_lines.append(line)

    # Join lines to form the processed code
    code = "\n".join(processed_lines)

    # Add end of execution marker
    code += '\nSystem.out.println("##end_of_execution##");'
    return code
