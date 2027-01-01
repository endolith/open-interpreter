import os
import shutil
import subprocess
from pathlib import Path

from .resolve_bash import resolve_bash_executable
from .subprocess_language import SubprocessLanguage


class Perl(SubprocessLanguage):
    binary_stdio = True
    file_extension = "pl"
    name = "perl"
    root_interrupt = True
    execute_tool_hint = (
        "full Perl per block (separate eval). Use our $var for cross-block state (not my). "
        "Bare $x = 1 also persists. Subs and file I/O persist. "
        "For in-place line edits on a file use bash perl -pi -e"
    )

    def __init__(self):
        super().__init__()
        repl = Path(__file__).with_name("perl_repl.pl")
        self.start_cmd = ["perl", str(repl)]

    @staticmethod
    def _signal_cygwin_process(winpid, signal_name):
        """Send a Cygwin POSIX signal by Windows PID, returning False if not Cygwin."""
        bash = None
        perl = shutil.which("perl")
        if perl:
            # Prefer the bash from the same Cygwin/MSYS installation as Perl;
            # its /proc table is the one that knows this process.
            sibling_bash = Path(perl).with_name("bash.exe")
            if sibling_bash.is_file():
                bash = str(sibling_bash)
        if bash is None:
            try:
                bash = resolve_bash_executable()
            except (FileNotFoundError, OSError):
                return False
        script = (
            'target=$1; sig=$2; '
            'for d in /proc/[0-9]*; do '
            '  IFS= read -r candidate < "$d/winpid" 2>/dev/null || continue; '
            '  if [ "$candidate" = "$target" ]; then '
            '    kill -s "$sig" "${d##*/}"; exit 0; '
            '  fi; '
            'done; exit 2'
        )
        try:
            result = subprocess.run(
                [bash, "-c", script, "bash", str(winpid), signal_name],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise OSError("timed out signalling Cygwin Perl") from exc
        except OSError:
            return False
        if result.returncode == 0:
            return True
        if result.returncode == 2:
            return False
        raise OSError(f"Cygwin signal helper exited with {result.returncode}")

    def _send_root_interrupt(self, proc):
        """Interrupt Cygwin Perl through Cygwin's process table, not a console event."""
        if os.name != "posix" and self._signal_cygwin_process(proc.pid, "INT"):
            return
        super()._send_root_interrupt(proc)

    def preprocess_code(self, code):
        return code.rstrip() + "\n__OI_END__\n"

    def detect_end_of_execution(self, line):
        return "##end_of_execution##" in line or "##execution_error##" in line
