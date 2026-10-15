import re

from .cwd_tracking import CwdTrackingMixin
from .resolve_bash import resolve_bash_executable
from .shell_preprocess import preprocess_shell
from .subprocess_language import SubprocessLanguage


class Bash(CwdTrackingMixin, SubprocessLanguage):
    command_stdin_from_null_device = True
    file_extension = "sh"
    name = "bash"
    execute_tool_hint = "GNU bash — export VAR=value; always bash, never the login shell (fish/zsh). One command per line for readability."
    # POSIX escaping: `cd My\ Documents` is one path with a space.
    cd_unescape_backslashes = True
    # Bash has no `nul` device; redirecting to `nul` creates a literal file.
    null_device = "/dev/null"

    def __init__(self):
        CwdTrackingMixin.__init__(self)
        # Call SubprocessLanguage.__init__ explicitly: with this MRO, super()
        # would resolve to CwdTrackingMixin again and skip it entirely.
        SubprocessLanguage.__init__(self)
        self.start_cmd = [resolve_bash_executable()]

    # Matches the end-of-execution marker with the exit status appended to it.
    _EXIT_CODE_RE = re.compile(r"##end_of_execution##(\d+)")

    def preprocess_code(self, code):
        code, _ = self._normalize_null_redirects(code)
        code = self._strip_redundant_cd(code)
        code = preprocess_shell(code)
        # Save $? the instant the user's code finishes, before anything this
        # method appends can overwrite it. The cwd echo that _insert_cwd_marker
        # adds below runs before the end marker, so reading $? in the marker
        # itself would report that echo's status (always 0) rather than the
        # user's. add_active_line_prints skips lines that run nothing for the
        # same reason: a marker echo after the last real command would set $?.
        # Only the marker this method's own pipeline appended is rewritten: the
        # user's code may itself contain the same echo line (e.g. inside a
        # heredoc), and rewriting those would corrupt their output. The
        # appended marker is the last occurrence, so split there.
        marker = '\necho "##end_of_execution##"'
        head, sep, tail = code.rpartition(marker)
        if sep:
            code = (
                head
                + '\n__oi_exit_code=$?\necho "##end_of_execution##$__oi_exit_code"'
                + tail
            )
        end_marker = '\necho "##end_of_execution##$__oi_exit_code"'
        return self._insert_cwd_marker(code, end_marker)

    def _cwd_marker_echo(self):
        return '\necho "##oi_cwd##$PWD"'

    def _exit_marker_echo(self):
        # $? is the status of the last command, which at this point is the
        # last line of the user's block; the echo lines below come after it.
        return '\necho "##oi_exit:$?##"'

    def detect_end_of_execution(self, line):
        return "##end_of_execution##" in line

    def detect_exit_code(self, line):
        match = self._EXIT_CODE_RE.search(line)
        return int(match.group(1)) if match else None
