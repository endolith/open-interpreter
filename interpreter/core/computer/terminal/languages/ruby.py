import ntpath
import os
import re
import shutil
import subprocess
from pathlib import Path
from .subprocess_language import SubprocessLanguage


def _irb_start_cmd():
    """Build an irb launch command CreateProcess accepts.

    Popen(["irb"]) relies on PATH lookup of the launcher script, which POSIX
    does itself. Windows resolves executables through CreateProcess, which
    only accepts .exe images — a Ruby launcher (.bat/.cmd) fails with
    WinError 2 — so the resolved launcher is run by cmd.exe.

    The command line is built as one string on purpose. Given argv,
    subprocess.list2cmdline leaves a path without spaces unquoted, so a
    directory containing & splits the command; with a space it adds one quote
    pair, which cmd /c strips, and the now-unquoted path breaks the same way.
    Writing the doubled quotes here means cmd strips exactly one layer and
    hands the launcher a single, fully quoted path, with or without spaces.
    When irb cannot be resolved the bare name is kept, so a missing Ruby still
    fails the same way it did before.
    """
    launcher = shutil.which("irb")
    if launcher and os.name == "nt" and launcher.lower().endswith((".bat", ".cmd")):
        comspec = os.environ.get("COMSPEC", "cmd.exe")
        return f'"{comspec}" /d /c ""{launcher}""'
    return ["irb"]


def _taskkill_path():
    """Absolute taskkill.exe path, so teardown does not depend on PATH.

    Built with ntpath rather than os.path so the result is the Windows path
    it would be on the host that uses it, and the tests can assert it from
    any platform.
    """
    root = os.environ.get("SystemRoot", r"C:\Windows")
    return ntpath.join(root, "System32", "taskkill.exe")


class Ruby(SubprocessLanguage):
    file_extension = "rb"
    name = "Ruby"

    def __init__(self):
        super().__init__()
        self.start_cmd = _irb_start_cmd()
        # True only for the cmd.exe-wrapped form. With the plain ["irb"] form
        # the process is irb itself, so the base terminate() already stops it.
        self._launched_through_cmd = self.start_cmd != ["irb"]

    def _terminate_process(self, process):
        """Stop irb, taking the cmd.exe wrapper's tree down on Windows.

        cmd.exe does not propagate termination to the program it launched, so
        terminating the wrapper alone leaves irb alive holding the pipes.
        taskkill /T ends the whole tree; the base implementation then reaps the
        wrapper and closes the streams. The tree kill is skipped when irb was
        not launched through cmd.exe, because the process is then irb itself.
        """
        if self._launched_through_cmd and os.name == "nt":
            try:
                subprocess.run(
                    [
                        _taskkill_path(),
                        "/T",
                        "/F",
                        "/PID",
                        str(process.pid),
                    ],
                    capture_output=True,
                    timeout=5,
                )
            except Exception:
                pass
        super()._terminate_process(process)

    def preprocess_code(self, code):
        """
        Add active line markers
        Wrap in a tryCatch for better error handling 
        Add end of execution marker
        """

        lines = code.split("\n")
        processed_lines = []

        for i, line in enumerate(lines, 1):
            # Add active line print
            processed_lines.append(f'puts "##active_line{i}##"')
            processed_lines.append(line)
        # Join lines to form the processed code
        processed_code = "\n".join(processed_lines)

        # Wrap in a tryCatch for error handling and add end of execution marker
        processed_code = f"""
begin
  {processed_code}
rescue => e
  puts "##execution_error##\\n" + e.message
ensure
  puts "##end_of_execution##\\n"
end
"""
        self.code_line_count = len(processed_code.split("\n"))
        #print(processed_code)
        return processed_code

    def line_postprocessor(self, line):
        # If the line count attribute is set and non-zero, decrement and skip the line
        if hasattr(self, "code_line_count") and self.code_line_count > 0:
            self.code_line_count -= 1
            return None
        if "nil" in line:
           return None
        return line

    def detect_active_line(self, line):
        if "##active_line" in line:
            return int(line.split("##active_line")[1].split("##")[0])
        return None

    def detect_end_of_execution(self, line):
        return "##end_of_execution##" in line or "##execution_error##" in line