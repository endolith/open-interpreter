import ntpath
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from .subprocess_language import SubprocessLanguage


def _irb_start_cmd():
    """Build an irb launch command CreateProcess accepts.

    Popen(["irb"]) relies on PATH lookup of the launcher script, which POSIX
    does itself. Windows resolves executables through CreateProcess, which
    only accepts .exe images — a Ruby launcher (.bat/.cmd) fails with
    WinError 2 — so the resolved launcher is passed to cmd.exe as one
    argument. Popen's Windows quoting adds surrounding quotes when the path
    contains spaces; wrapping it in another quote pair here makes cmd strip
    the wrong layer and the launcher exits immediately. When irb cannot be
    resolved the bare name is kept, so a missing Ruby still fails the same
    way it did before.
    """
    launcher = shutil.which("irb")
    if launcher and os.name == "nt" and launcher.lower().endswith((".bat", ".cmd")):
        return [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", launcher]
    return ["irb"]


def _taskkill_path():
    """Absolute taskkill.exe path, so teardown does not depend on PATH.

    Built with ntpath rather than os.path so the result is the Windows path
    it would be on the host that uses it, and the tests can assert it from
    any platform.
    """
    root = os.environ.get("SystemRoot", r"C:\Windows")
    return ntpath.join(root, "System32", "taskkill.exe")

# irb prints this once per session when it starts echoing piped input. It is a
# session banner, not part of any block's echo, so it must not consume a line
# from the echo window.
_IRB_BANNER_RE = re.compile(r"Switch to(?: non)? inspect mode\.\s*$")


class Ruby(SubprocessLanguage):
    file_extension = "rb"
    name = "Ruby"

    def __init__(self):
        super().__init__()
        self.start_cmd = _irb_start_cmd()
        # True only for the cmd.exe-wrapped form. With the plain ["irb"] form
        # the process is irb itself, so the base terminate() already stops it.
        self._launched_through_cmd = self.start_cmd != ["irb"]

    def _snapshot_descendants(self):
        """Return earlier background jobs, not the cmd-wrapped irb itself.

        A blanket empty baseline made a later selective kill fall back to
        ``taskkill /T``, which also killed background jobs started by earlier
        blocks. Keep the interpreter chain out of the baseline while retaining
        its other descendants so those jobs are protected.
        """
        if self._launched_through_cmd and os.name == "nt":
            try:
                import psutil

                root = psutil.Process(self.process.pid)
                direct_pids = {
                    child.pid for child in root.children(recursive=False)
                }
                snapshot = {}
                for child in root.children(recursive=True):
                    if child.pid in direct_pids:
                        continue
                    if self._is_irb_process(child):
                        continue
                    snapshot[child.pid] = child.create_time()
                return snapshot
            except Exception:
                return None
        return super()._snapshot_descendants()

    @staticmethod
    def _is_irb_process(child):
        """Identify the irb interpreter chain by executable/script position.

        Only the executable name or the script argument that Ruby actually
        loads identifies irb. Scanning every argument would also exclude an
        earlier background job that merely passes an irb-named filename as a
        trailing argument, letting a later check-in kill it.
        """
        names = {"irb", "irb.exe", "irb.bat", "irb.cmd", "irb.rb"}

        def basename(part):
            normalized = part.replace("\\", "/")
            return normalized.rsplit("/", 1)[-1].lower()

        try:
            name = str(child.name()).lower()
        except Exception:
            name = ""
        if name in names:
            return True
        try:
            cmdline = [str(part).strip().strip("'\"") for part in child.cmdline()]
        except Exception:
            return False
        if not cmdline:
            return False
        executable = basename(cmdline[0])
        if executable in names:
            return True
        if executable in {"cmd", "cmd.exe"}:
            for index, part in enumerate(cmdline[1:], start=1):
                if part.lower() in {"/c", "/k"} and index + 1 < len(cmdline):
                    return basename(cmdline[index + 1]) in names
            return False
        if executable in {"ruby", "ruby.exe"}:
            # `ruby -e CODE ARGV...` is an inline job, not the irb script.
            if any(
                part in {"-e", "--eval"}
                or part.startswith("-e")
                or part.startswith("--eval=")
                for part in cmdline[1:]
            ):
                return False
            for part in cmdline[1:]:
                if part.startswith("-"):
                    continue
                # The first non-option argument is the script Ruby loads;
                # later arguments are ARGV and must not classify the job.
                return basename(part) in {
                    "irb",
                    "irb.rb",
                    "irb.exe",
                    "irb.bat",
                    "irb.cmd",
                }
            return False
        return False

    def _taskkill_windows_tree(self):
        """Stop the cmd wrapper tree and confirm its tracked descendants are gone."""
        process = self.process
        if process is None or process.poll() is not None:
            return False
        inspection_failed = False
        descendants = []
        try:
            import psutil

            descendants = psutil.Process(process.pid).children(recursive=True)
        except Exception:
            inspection_failed = True
        try:
            result = subprocess.run(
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
            return False
        if getattr(result, "returncode", 1) != 0:
            return False
        try:
            process.wait(timeout=5)
        except Exception:
            pass
        if process.poll() is None:
            return False
        if inspection_failed:
            # taskkill was still attempted best-effort, but without the tracked
            # descendant list cleanup cannot be confirmed.
            return False
        if descendants:
            try:
                _gone, alive = psutil.wait_procs(descendants, timeout=2)
            except Exception:
                return False
            if alive:
                return False
        return True

    def _kill_process_group(self, preserve_pids=None, abort_if=None):
        """Stop the wrapper tree; selective kills use per-PID signaling."""
        def aborted():
            if abort_if is None:
                return False
            try:
                return bool(abort_if())
            except Exception:
                return True

        if self._launched_through_cmd and os.name == "nt" and self.process is not None:
            if preserve_pids is None:
                if aborted():
                    return None
                if self.process.poll() is None and self._taskkill_windows_tree():
                    return True
                if self.process.poll() is None:
                    return super()._kill_process_group(
                        preserve_pids=None, abort_if=abort_if
                    )
                return False
            # A model kill must not use taskkill /T: earlier background jobs
            # inside the wrapper tree are preserved by the selective path.
        return super()._kill_process_group(
            preserve_pids=preserve_pids, abort_if=abort_if
        )

    def _signal_block_descendants_once(
        self, preserve_pids, proc, run_token, done=None
    ):
        """Signal only current-block children, never the cmd-wrapped irb chain."""
        if not (self._launched_through_cmd and os.name == "nt"):
            return super()._signal_block_descendants_once(
                preserve_pids, proc, run_token, done=done
            )
        if preserve_pids is None or proc is None:
            return False, []
        try:
            import psutil
        except Exception:
            return False, []
        with self._state_lock:
            if not self._owns_active_run(proc, run_token):
                return False, []
            if done is not None and done.is_set():
                return True, []
            if proc.poll() is not None:
                return True, []
            try:
                root = psutil.Process(proc.pid)
                descendants = root.children(recursive=True)
                protected = self._protected_descendant_pids(
                    descendants, preserve_pids
                )
                for child in descendants:
                    if self._is_irb_process(child):
                        protected.add(child.pid)
                targets = [
                    child for child in descendants if child.pid not in protected
                ]
                for target in reversed(targets):
                    try:
                        target.kill()
                    except psutil.Error:
                        pass
                return True, targets
            except Exception:
                return False, []

    def _capture_block_targets(self, proc, preserve_pids):
        """Capture current-block children before SIGINT can publish completion."""
        if proc is None or preserve_pids is None:
            return []
        try:
            import psutil

            root = psutil.Process(proc.pid)
            descendants = root.children(recursive=True)
            protected = self._protected_descendant_pids(descendants, preserve_pids)
            return [
                (child.pid, child.create_time())
                for child in descendants
                if child.pid not in protected
            ]
        except Exception:
            return None

    def _kill_captured_targets(self, captured, timeout=2):
        """Kill captured children by identity even if ``done`` is already set."""
        if not captured:
            return True
        try:
            import psutil

            targets = []
            inspection_failed = False
            for pid, created_at in captured:
                try:
                    target = psutil.Process(pid)
                    created = target.create_time()
                except psutil.NoSuchProcess:
                    # The captured child already exited; that is a successful
                    # cleanup for this target.
                    continue
                except psutil.Error:
                    # AccessDenied or another inspection failure cannot prove
                    # the child exited, so do not report cleanup as complete.
                    inspection_failed = True
                    continue
                if abs(created - created_at) < 1.0:
                    targets.append(target)
            for target in reversed(targets):
                try:
                    target.kill()
                except psutil.NoSuchProcess:
                    pass
                except psutil.Error:
                    inspection_failed = True
            if not targets:
                return not inspection_failed
            _gone, alive = psutil.wait_procs(targets, timeout=timeout)
            return not alive and not inspection_failed
        except Exception:
            return False

    def _interrupt_block(self, proc, run_token, preserve_pids, done):
        """Interrupt Ruby work running in the root irb process on POSIX.

        irb evaluates blocks in its own process, so a builtin loop has no
        descendants to signal. SIGINT to the root either interrupts or exits
        irb; EOF from the reader confirms completion in the latter case.
        On Windows a cmd-wrapped irb cannot be signaled without losing the
        session, so stop only current-block children and leave the interpreter
        protected.
        """
        if proc is None:
            return False
        if os.name != "posix":
            return super()._interrupt_block(
                proc, run_token, preserve_pids, done
            )
        deadline = time.monotonic() + 2
        captured = None
        cleanup_ok = True
        while time.monotonic() < deadline:
            if done is not None and done.is_set():
                if captured is None:
                    return True
                return self._kill_captured_targets(captured)
            if proc.poll() is not None:
                return self._kill_captured_targets(captured) if captured else True
            with self._state_lock:
                if done is not None and done.is_set():
                    if captured is None:
                        return True
                    return self._kill_captured_targets(captured)
                if not self._owns_active_run(proc, run_token):
                    return False
                if captured is None:
                    captured = self._capture_block_targets(proc, preserve_pids)
                    if captured is None:
                        return False
                try:
                    os.kill(proc.pid, signal.SIGINT)
                except ProcessLookupError:
                    return self._kill_captured_targets(captured) if captured else True
                except OSError:
                    return False
            if captured:
                cleanup_ok = self._kill_captured_targets(captured)
            ownership_ok, _targets = self._signal_block_descendants_once(
                preserve_pids, proc, run_token, done=done
            )
            if not ownership_ok:
                return False
            if done is not None and done.wait(timeout=0.1):
                if captured:
                    cleanup_ok = self._kill_captured_targets(captured)
                return cleanup_ok
        if proc.poll() is not None:
            return self._kill_captured_targets(captured) if captured else True
        if done is not None and done.is_set():
            if captured:
                cleanup_ok = self._kill_captured_targets(captured)
            return cleanup_ok
        return False

    def terminate(self, preserve_pids=None):
        """Stop irb; the base teardown runs the Windows wrapper-tree hook."""
        super().terminate(preserve_pids=preserve_pids)

    def preprocess_code(self, code):
        """
        Add active line markers
        Wrap in a tryCatch for better error handling 
        Add end of execution marker
        """

        active_line_enabled = (
            os.environ.get("INTERPRETER_ACTIVE_LINE_DETECTION", "True").lower() == "true"
        )

        lines = code.split("\n")
        processed_lines = []

        for i, line in enumerate(lines, 1):
            if active_line_enabled:
                processed_lines.append(f'puts "##active_line{i}##"')
            processed_lines.append(line)
        # Join lines to form the processed code
        processed_code = "\n".join(processed_lines)

        # Wrap in a tryCatch for error handling and add end of execution marker
        processed_code = f"""
begin
  {processed_code}
rescue Exception => e
  puts "##execution_error##\\n" + e.message
ensure
  puts "##end_of_execution##\\n"
end
"""
        # The window must span exactly the lines irb echoes back. split("\n")
        # adds a phantom trailing element for the final newline, so the window
        # closed one line too late on every block after the first -- once the
        # one-time session banner was no longer there to spend that extra line,
        # it ate the block's first real output line.
        self.code_line_count = len(processed_code.splitlines())
        #print(processed_code)
        return processed_code

    def line_postprocessor(self, line):
        # Control markers close the echoed-input window. irb echoes the
        # submitted block and adds its own banner, so the line count drifts;
        # letting the window swallow an exact marker loses the completion
        # signal and the next run waits forever. The echoed source lines are
        # not exact markers (they read `puts "##end_of_execution##\n"`), so
        # this exemption cannot mistake an echo for the real marker.
        stripped = line.strip()
        if _IRB_BANNER_RE.fullmatch(stripped) and (
            not hasattr(self, "code_line_count") or self.code_line_count > 0
        ):
            # One-time session banner or echoed-input processing: consume it
            # without spending a source line, or the echoed block's last line
            # would leak as output. Once the echo window has closed, the same
            # text is ordinary command output and must survive.
            return None
        if (
            re.fullmatch(r"##active_line\d+##", stripped)
            or stripped.startswith("##execution_error##")
            or stripped == "##end_of_execution##"
        ):
            self.code_line_count = 0
            return line
        # If the line count attribute is set and non-zero, decrement and skip the line
        if hasattr(self, "code_line_count") and self.code_line_count > 0:
            self.code_line_count -= 1
            return None
        # irb prints a bare `nil` for a nil result. Match only that value so
        # strings such as "vanilla" or "nilpotent" survive as real output.
        if stripped in ("nil", "=> nil"):
            return None
        return line

    def detect_end_of_execution(self, line):
        # A syntax error is raised by the parser before the wrapper's ensure
        # can run, so the marker never prints and the run would wait forever.
        # irb reports it on its own traceback; treat that as the end too.
        # An incomplete block (an unterminated `def`) prints nothing at all,
        # so there is nothing to detect here. That parser-state hang is covered
        # by the periodic wait-or-kill check-in in #401, with #270 as the
        # automatic idle-timeout backstop.
        return (
            "##end_of_execution##" in line
            or "##execution_error##" in line
            or "(SyntaxError)" in line
        )