import platform

from .cwd_tracking import CwdTrackingMixin
from .shell_preprocess import preprocess_shell
from .subprocess_language import SubprocessLanguage


class Cmd(CwdTrackingMixin, SubprocessLanguage):
    file_extension = "bat"
    name = "cmd"
    # The shell runs in its own Windows console process group, so Ctrl+C no
    # longer reaches it. Interrupt the root through the group so builtin loops
    # (which have no child process) can stop without killing the session.
    root_interrupt = True
    execute_tool_hint = "Windows cmd.exe — set VAR=value, use %VAR%; not bash/PowerShell syntax. One command per line for readability."
    # `cd /d X` is cmd's change-drive form; `;` is not a cmd separator.
    cd_option_prefixes = ("/d",)
    cd_chain_operators = ("&&", "&")
    # `nul` is cmd's actual null device, so there is nothing to normalize.
    null_device = None

    def __init__(self):
        CwdTrackingMixin.__init__(self)
        # Explicit, not super(): with this MRO super() would resolve to
        # CwdTrackingMixin again and skip SubprocessLanguage.__init__.
        SubprocessLanguage.__init__(self)
        if platform.system() != "Windows":
            raise RuntimeError("cmd language is only available on Windows")
        self.start_cmd = ["cmd.exe", "/K", "chcp 65001 >nul"]

    def preprocess_code(self, code):
        code, _ = self._normalize_null_redirects(code)
        code = self._strip_redundant_cd(code)
        code = preprocess_shell(code)
        end_marker = '\necho "##end_of_execution##"'
        return self._insert_cwd_marker(code, end_marker)

    def _cwd_marker_echo(self):
        # `@` suppresses cmd echoing this command back; `%CD%` is the current dir.
        return "\n@echo ##oi_cwd##%CD%"

    def detect_end_of_execution(self, line):
        return "##end_of_execution##" in line
