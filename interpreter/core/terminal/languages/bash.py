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

    def preprocess_code(self, code):
        code, _ = self._normalize_null_redirects(code)
        code = self._strip_redundant_cd(code)
        code = preprocess_shell(code)
        end_marker = '\necho "##end_of_execution##"'
        return self._insert_cwd_marker(code, end_marker)

    def _cwd_marker_echo(self):
        return '\necho "' + self._cwd_marker + '$PWD"'

    def _exit_marker_echo(self):
        # $? is the status of the last command, which at this point is the
        # last line of the user's block; the echo lines below come after it.
        return '\necho "##oi_exit:$?##"'

    def detect_end_of_execution(self, line):
        return "##end_of_execution##" in line
