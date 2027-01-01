import codecs
import os
import selectors
import shlex
import shutil
import signal
import sys
import threading
import time

from .cwd_tracking import CwdTrackingMixin
from .resolve_bash import resolve_bash_executable
from .shell_preprocess import preprocess_shell
from .subprocess_language import SubprocessLanguage

# Keep the control descriptor above the low descriptors scripts commonly use
# (`exec 4>/dev/null`, shell redirections, etc.).
_CONTROL_FD_MIN = 200
# Use a real-time signal on Linux where available so the runner does not take
# over a caller-visible handler (USR1/URG are commonly used by shell scripts).
# macOS lacks POSIX real-time signals, so use USR2 there and leave URG alone.
_ABORT_SIGNAL_NAME = (
    "RTMIN" if sys.platform.startswith("linux") and hasattr(signal, "SIGRTMIN")
    else "USR2"
)
_ABORT_SIGNAL = (
    signal.SIGRTMIN
    if _ABORT_SIGNAL_NAME == "RTMIN"
    else getattr(signal, "SIGUSR2", getattr(signal, "SIGURG", signal.SIGTERM))
)


class Bash(CwdTrackingMixin, SubprocessLanguage):
    """Bash REPL.

    On POSIX a private inherited descriptor reports block completion, exit
    status, and cwd out of band (#279), so command output cannot forge or be
    mistaken for those markers. Other platforms keep the in-band marker
    fallback until they have an equivalent channel.
    """

    command_stdin_from_null_device = True
    file_extension = "sh"
    name = "bash"
    execute_tool_hint = "GNU bash — export VAR=value; always bash, never the login shell (fish/zsh). One command per line for readability."
    # POSIX escaping: `cd My\ Documents` is one path with a space.
    cd_unescape_backslashes = True
    # Bash has no `nul` device; redirecting to `nul` creates a literal file.
    null_device = "/dev/null"
    # Check-ins need the POSIX out-of-band completion channel; Windows Bash
    # keeps the marker fallback and does not run model check-ins.
    check_in_supported = os.name == "posix"

    def __init__(self):
        CwdTrackingMixin.__init__(self)
        # Call SubprocessLanguage.__init__ explicitly: with this MRO, super()
        # would resolve to CwdTrackingMixin again and skip it entirely.
        SubprocessLanguage.__init__(self)
        self.start_cmd = [resolve_bash_executable()]
        self._control_channel_active = False
        self._control_read_fd = None
        self._control_write_fd = None
        self._control_fd = None
        self._control_printf = "command printf"
        self._control_handler_ready = threading.Event()
        self._control_handler_ready_token = None
        self._monitor_stop = None
        self._last_preprocessed_body = None
        self._pending_lock = threading.Lock()
        self._pending_fragments = {"stdout": [], "stderr": []}

    def start_process(self):
        super().start_process()
        # A replacement shell starts in the parent process's directory, not the
        # directory tracked for the shell that just died. Reset before the next
        # block is preprocessed so a needed `cd` is not stripped as redundant.
        self.cwd = os.getcwd()

    def _process_is_replaced(self, process):
        """Whether the child PID now runs a different executable.

        A shell block can use `exec` to replace Bash with another program while
        the process stays alive. That program may legitimately close inherited
        descriptors, including the control pipe; closing the pipe is only a
        loss of Bash's channel when the process is still Bash itself.
        """
        pid = getattr(process, "pid", None)
        if not pid:
            return False
        try:
            import psutil

            executable = psutil.Process(pid).exe()
            return os.path.realpath(executable) != os.path.realpath(self.start_cmd[0])
        except Exception:
            return False

    def _prepare_popen(self, env, popen_kwargs):
        self._control_channel_active = False
        self._control_fd = None
        self._control_handler_ready.clear()
        self._control_handler_ready_token = None
        self.binary_stdio = False
        if os.name != "posix":
            return
        read_fd, write_fd = os.pipe()
        try:
            import fcntl

            reserved_fd = fcntl.fcntl(
                write_fd, fcntl.F_DUPFD_CLOEXEC, _CONTROL_FD_MIN
            )
        except Exception:
            # A descriptor limit below _CONTROL_FD_MIN should not prevent Bash
            # from starting; fall back to the in-band marker path instead.
            os.close(read_fd)
            os.close(write_fd)
            return
        os.close(write_fd)
        write_fd = reserved_fd
        self._control_read_fd = read_fd
        self._control_write_fd = write_fd
        self._control_fd = write_fd
        # Resolve an absolute binary or use `command printf` so disabling or
        # shadowing Bash's printf builtin cannot suppress the completion record.
        printf_path = shutil.which("printf")
        self._control_printf = (
            shlex.quote(printf_path) if printf_path else "command printf"
        )
        self.binary_stdio = True
        popen_kwargs["pass_fds"] = (write_fd,)

    def _finish_popen_setup(self):
        if self._control_write_fd is None:
            return
        try:
            os.close(self._control_write_fd)
        finally:
            self._control_write_fd = None
        self._control_channel_active = True

    def _cleanup_popen_setup(self):
        for attr in ("_control_read_fd", "_control_write_fd"):
            fd = getattr(self, attr, None)
            setattr(self, attr, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._control_fd = None
        self._control_channel_active = False
        self._control_handler_ready.clear()
        self._control_handler_ready_token = None

    @staticmethod
    def _ansi_c_quote(value):
        """Quote text for Bash `$'...'` without needing a temp file."""
        pieces = []
        for byte in value.encode("utf-8"):
            if byte == 0x27:
                pieces.append("\\'")
            elif byte == 0x5C:
                pieces.append("\\\\")
            elif byte == 0x0A:
                pieces.append("\\n")
            elif 0x20 <= byte < 0x7F:
                pieces.append(chr(byte))
            else:
                pieces.append(f"\\x{byte:02x}")
        return "".join(pieces)

    def _control_block_script(self, body):
        """Run a block as a sourced stream so top-level shell scope survives.

        Sourcing preserves global `declare`/`typeset` state and positional
        parameters, unlike a wrapper function. The payload rides a here-string
        on a high descriptor rather than a temporary file, so it is private,
        PATH-independent, keeps stdin on /dev/null, and does not overwrite `$!`.
        On stop, the abort-signal trap returns 130 to unwind the sourced
        stream. Inside a function it also installs a DEBUG gate (with function
        tracing) so callers cannot continue after the interrupted frame; parent
        stop re-sends the signal until unwinding completes because the first
        delivery can land inside an existing DEBUG hook. A block's own trap
        changes are preserved, and an interrupted block restores the caller's
        previous DEBUG hook and function-tracing setting.
        """
        sig = _ABORT_SIGNAL_NAME

        def trap_snapshot(var, trap_name):
            """Capture a trap definition without letting DEBUG output enter it."""
            return (
                "case $- in *T*) __oi_trap_snapshot_functrace=1; set +T;; "
                "*) __oi_trap_snapshot_functrace=0;; esac\n"
                f'{var}="$(trap -p {trap_name})"\n'
                'if [[ "$__oi_trap_snapshot_functrace" == 1 ]]; then set -T; fi\n'
                "unset __oi_trap_snapshot_functrace\n"
            )

        emit_completion = (
            "__oi_block_completed=1\n"
            "__oi_completion_emitted=1\n"
            f"{self._control_printf} 'end\\t%s\\t%s\\000' "
            f'"$__oi_status" "$PWD" >&{self._control_fd}\n'
        )
        xtrace_entry = (
            "{ case $- in *x*) __oi_entry_xtrace=1;; "
            "*) __oi_entry_xtrace=0;; esac; set +x; } 2>/dev/null\n"
            "__oi_leave_xtrace=$__oi_entry_xtrace\n"
        )
        xtrace_suffix = (
            "{ __oi_status=$?; "
            'if [[ -n "${__oi_user_started:-}" ]]; then '
            "case $- in *x*) __oi_leave_xtrace=1;; "
            "*) __oi_leave_xtrace=0;; esac; "
            "__oi_xtrace_recorded=1; fi; set +x; } 2>/dev/null\n"
        )
        xtrace_outer_capture = (
            "{ __oi_outer_status=$?; "
            'if [[ -z "${__oi_xtrace_recorded:-}" ]]; then '
            "__oi_status=$__oi_outer_status; "
            'if [[ -n "${__oi_user_started:-}" ]]; then '
            "case $- in *x*) __oi_leave_xtrace=1;; "
            "*) __oi_leave_xtrace=0;; esac; "
            "fi; __oi_xtrace_recorded=1; fi; set +x; } 2>/dev/null\n"
        )
        xtrace_restore = (
            'if [[ "${__oi_leave_xtrace:-0}" == 1 ]]; then\n'
            "  unset __oi_entry_xtrace __oi_leave_xtrace "
            "__oi_xtrace_recorded __oi_user_started __oi_outer_status\n"
            "  set -x\n"
            "else\n"
            "  unset __oi_entry_xtrace __oi_leave_xtrace "
            "__oi_xtrace_recorded __oi_user_started __oi_outer_status\n"
            "  set +x\n"
            "fi\n"
        )
        cleanup = (
            "unset __oi_payload\n"
            + trap_snapshot("__oi_current_sig_trap", sig)
            + 'if [[ -n "${__oi_aborted:-}" ]]; then\n'
            f'  if [[ -n "$__oi_prev_sig_trap" ]]; then eval "$__oi_prev_sig_trap"; '
            f"else trap - {sig}; fi\n"
            'elif [[ "$__oi_current_sig_trap" == "$__oi_installed_sig_trap" ]]; then\n'
            # Restore a caller's own handler as soon as the block completes so
            # its signal behavior applies between commands. A default
            # disposition stays behind the no-op abort handler until the next
            # wrapper starts, because the monitor may not have read the
            # completion record yet and a late stop signal would terminate the
            # shell if its default disposition were restored immediately.
            '  if [[ -n "$__oi_prev_sig_trap" ]]; then\n'
            '    eval "$__oi_prev_sig_trap"\n'
            '    unset __oi_sig_trap_pending __oi_saved_sig_trap\n'
            '  else\n'
            '    __oi_saved_sig_trap="$__oi_prev_sig_trap"\n'
            '    __oi_sig_trap_pending=1\n'
            '  fi\n'
            'fi\n'
            'if [[ -n "${__oi_aborted:-}" ]]; then\n'
            '  if [[ -n "$__oi_prev_debug_trap" ]]; then eval "$__oi_prev_debug_trap"; '
            "else trap - DEBUG; fi\n"
            '  if [[ "$__oi_prev_functrace" == 1 ]]; then set -T; else set +T; fi\n'
            "  unset __oi_aborted __oi_outer_control\n"
            "fi\n"
            "unset __oi_prev_sig_trap __oi_prev_debug_trap "
            "__oi_prev_functrace __oi_installed_sig_trap __oi_current_sig_trap "
            "__oi_prev_errexit __oi_abort_gate\n"
        )
        suffix = (
            "\n"
            + xtrace_suffix
            # The block is executed through an internal `source`; a caller's
            # RETURN hook must not run at that wrapper boundary. Save the
            # current hook, clear it before source returns, and restore it
            # after source in outer_control. User functions and sourced files
            # inside the payload still see the hook while they run.
            + trap_snapshot("__oi_saved_return_trap", "RETURN")
            + "trap - RETURN\n"
            + emit_completion
            + cleanup
        )
        restore_return = (
            'if [[ -z "${__oi_saved_return_trap+x}" ]]; then\n'
            + trap_snapshot("__oi_saved_return_trap", "RETURN")
            + "  trap - RETURN\n"
            "fi\n"
            'if [[ -n "$__oi_saved_return_trap" ]]; then '
            'eval "$__oi_saved_return_trap"; else trap - RETURN; fi\n'
            "unset __oi_saved_return_trap\n"
            'if [[ -n "${__oi_functrace_temporarily_set:-}" ]]; then '
            "set +T; unset __oi_functrace_temporarily_set; fi\n"
        )
        outer_control = (
            xtrace_outer_capture
            + 'if [[ -n "${__oi_payload_fd:-}" ]]; then '
            'eval "exec $__oi_payload_fd<&-"; fi\n'
            "unset __oi_payload_fd\n"
            '__oi_restore_errexit=${__oi_prev_errexit:-0}\n'
            'if [[ -z "${__oi_completion_emitted:-}" || '
            '-n "${__oi_outer_control:-}" ]]; then\n'
            + cleanup
            + emit_completion
            + '  if [[ "$__oi_restore_errexit" == 1 ]]; then set -e; fi\n'
            "  unset __oi_restore_errexit\n"
            "fi\n"
            + restore_return
            + "unset __oi_completion_emitted\n"
            + xtrace_restore
        )
        abort_gate = (
            'if [[ -n "${BASH_SOURCE[0]:-}" ]]; then return 130; '
            'else trap - DEBUG; set +T; command true; fi'
        )
        abort_handler = (
            'if [[ -n "${__oi_block_completed:-}" ]]; then :\n'
            'elif [[ -z "${BASH_SOURCE[0]:-}" ]]; then '
            f'trap ":" {sig}\n'
            "else\n"
            "__oi_aborted=1; __oi_outer_control=1; set +e\n"
            'if [[ -z "${__oi_saved_return_trap+x}" ]]; then\n'
            + trap_snapshot("__oi_saved_return_trap", "RETURN")
            + "fi\n"
            "trap - RETURN\n"
            'if [[ -n "${FUNCNAME[0]:-}" ]]; then '
            'set -T; trap "$__oi_abort_gate" DEBUG; fi\n'
            "return 130\n"
            "fi"
        )
        return (
            xtrace_entry
            + f"__oi_abort_gate='{abort_gate}'\n"
            f"__oi_abort_handler='{abort_handler}'\n"
            'case $- in *e*) __oi_prev_errexit=1;; *) __oi_prev_errexit=0;; esac\n'
            'if [[ -n "${__oi_sig_trap_pending:-}" ]]; then\n'
            '  if [[ -n "$__oi_saved_sig_trap" ]]; then eval "$__oi_saved_sig_trap"; '
            f'else trap - {sig}; fi\n'
            '  unset __oi_sig_trap_pending __oi_saved_sig_trap\n'
            'fi\n'
            + trap_snapshot("__oi_prev_sig_trap", sig)
            + trap_snapshot("__oi_prev_debug_trap", "DEBUG")
            + 'case $- in *T*) __oi_prev_functrace=1;; '
            "*) __oi_prev_functrace=0;; esac\n"
            + f'trap "$__oi_abort_handler" {sig}\n'
            + trap_snapshot("__oi_installed_sig_trap", sig)
            + "__oi_payload=$'"
            # The completion flag keeps signals ignored through wrapper setup
            # after the previous block; the sourced payload clears it before
            # running the user's code. Readiness is emitted from inside the
            # sourced payload, after source entry makes BASH_SOURCE non-empty,
            # so a stop that follows the record can interrupt the block rather
            # than taking the top-level no-op trap path. The suffix emits the
            # completion record before cleanup, with a fallback around source
            # for an early return/exit from the payload.
            + self._ansi_c_quote(
                "unset __oi_block_completed __oi_completion_emitted\n"
                # Close the sourcing descriptor before user code so a caller
                # can safely reuse it; outer_control remains the fallback when
                # the sourced payload never starts.
                'eval "exec $__oi_payload_fd<&-"; unset __oi_payload_fd\n'
                # Bash suppresses an inherited DEBUG trap inside a sourced
                # stream unless function tracing is enabled. Enable it just
                # for source entry, then restore the caller's setting before
                # user code runs; DEBUG stays active for the payload while
                # user functions keep the caller's inheritance behavior.
                'if [[ "$__oi_prev_functrace" == 1 ]]; then set -T; '
                "else set +T; fi\n"
                "unset __oi_functrace_temporarily_set\n"
                f"{self._control_printf} 'ready\\000' >&{self._control_fd}\n"
                "__oi_user_started=1\n"
                'if [[ "$__oi_entry_xtrace" == 1 ]]; then set -x; fi\n'
                + body
                + suffix
            )
            + "'\n"
            "command export -n __oi_payload\n"
            'if [[ "$__oi_prev_functrace" != 1 ]]; then '
            "set -T; __oi_functrace_temporarily_set=1; fi\n"
            # Bash 4.1 introduced `{name}` descriptor allocation. Find a free
            # fd with portable redirection and open it through eval instead, so
            # Bash 3.2 (macOS /bin/bash) can run the same wrapper. Scan from
            # the low end so a caller's high descriptor (such as fd 199) is
            # left alone.
            'for ((__oi_fd=10; __oi_fd<=199; __oi_fd++)); do '
            'if ( : >&$__oi_fd ) 2>/dev/null; then continue; fi; '
            '__oi_payload_fd=$__oi_fd; break; done\n'
            "unset __oi_fd\n"
            'if [[ -z "${__oi_payload_fd:-}" ]]; then '
            "echo 'Open Interpreter: no free payload descriptor' >&2; "
            'else eval "exec $__oi_payload_fd<<<\\"\\$__oi_payload\\""; '
            'command source /dev/fd/"$__oi_payload_fd"; fi\n'
            + outer_control
        )

    def preprocess_code(self, code):
        code, _ = self._normalize_null_redirects(code)
        code = self._strip_redundant_cd(code)
        if self._control_channel_active:
            body = preprocess_shell(
                code, add_end_marker=False, suppress_trace=True
            )
            if not body.endswith("\n"):
                body += "\n"
            self._last_preprocessed_body = body
            return self._control_block_script(body)
        self._last_preprocessed_body = None
        code = preprocess_shell(code, suppress_trace=True)
        end_marker = '\necho "##end_of_execution##"'
        return self._insert_cwd_marker(code, end_marker)

    def _rebind_processed_code(self, code):
        """Rebind the process-specific control suffix after a process restart."""
        body = self._last_preprocessed_body
        if self._control_channel_active and body is not None:
            return self._control_block_script(body)
        return code

    def _stop_stream_threads(self):
        stop_event = getattr(self, "_monitor_stop", None)
        if stop_event is not None:
            stop_event.set()

    def _interrupt_block(self, proc, run_token, preserve_pids, done):
        """Kill block children, then interrupt Bash itself via its abort signal."""
        if proc is None:
            return False
        if os.name != "posix" or not self._control_channel_active:
            # The marker fallback has no in-band abort trap, and the base
            # descendant-only path must not signal the shell itself.
            return super()._interrupt_block(
                proc, run_token, preserve_pids, done
            )
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if done is not None and done.is_set():
                return True
            if proc.poll() is not None:
                return True
            if self._control_channel_active and not (
                self._control_handler_ready_token is run_token
                and self._control_handler_ready.is_set()
            ):
                if done is not None and done.wait(timeout=0.01):
                    return True
                continue
            with self._state_lock:
                # Recheck completion under the same lock the monitor uses to
                # publish it: the loop-top check can race a block that just
                # finished and is already restoring its trap.
                if done is not None and done.is_set():
                    return True
                if not self._owns_active_run(proc, run_token):
                    return False
                if self._control_channel_active and not (
                    self._control_handler_ready_token is run_token
                    and self._control_handler_ready.is_set()
                ):
                    continue
                # Send Bash's abort signal before releasing the foreground child
                # wait, so the block cannot run its continuation before the
                # shell has received the interruption. The Bash trap silences
                # itself after the first delivery, so re-sending during unwinding
                # cannot interrupt the wrapper's completion record.
                try:
                    os.kill(proc.pid, _ABORT_SIGNAL)
                except ProcessLookupError:
                    return True
                except OSError:
                    return False
            ownership_ok, _targets = self._signal_block_descendants_once(
                preserve_pids, proc, run_token, done=done
            )
            if not ownership_ok:
                return False
            if done is not None and done.wait(timeout=0.1):
                return True
        return done is not None and done.is_set()

    def terminate(self, preserve_pids=None):
        # Reserve teardown ownership under the state lock, then release it
        # before joining the monitor: the monitor takes _state_lock to flush
        # pending output and finish, so joining while holding it deadlocks.
        termination_event = None
        owns_termination = False
        threads = []
        with self._state_lock:
            termination_event = getattr(self, "_termination_event", None)
            if termination_event is None:
                termination_event = threading.Event()
                self._termination_event = termination_event
                owns_termination = True
            if self._control_channel_active:
                stop_event = getattr(self, "_monitor_stop", None)
                if stop_event is not None:
                    stop_event.set()
                current = threading.current_thread()
                threads = [
                    thread
                    for thread in list(getattr(self, "stream_threads", []))
                    if thread is not current
                ]
        try:
            for thread in threads:
                # The monitor polls stop_event every 0.1s. Wait until it has
                # exited before closing descriptors so a late read or close
                # cannot touch a replacement process that reused the fd.
                thread.join()
            super().terminate(preserve_pids=preserve_pids)
            read_fd = getattr(self, "_control_read_fd", None)
            if read_fd is not None:
                try:
                    os.close(read_fd)
                except OSError:
                    pass
                if getattr(self, "_control_read_fd", None) == read_fd:
                    self._control_read_fd = None
        finally:
            if owns_termination:
                self._release_termination_event(termination_event)

    def write_block_to_stdin(self, code):
        if self._control_channel_active:
            # The wrapper reports its trap installation over the control fd;
            # until that arrives, a stop must not signal the shell with the
            # previous block's disposition still installed.
            self._control_handler_ready.clear()
            self._control_handler_ready_token = getattr(
                self, "_active_run_token", None
            )
        super().write_block_to_stdin(code)

    def line_postprocessor(self, line):
        if self._control_channel_active:
            return line
        return super().line_postprocessor(line)

    def detect_end_of_execution(self, line):
        if self._control_channel_active:
            return False
        return "##end_of_execution##" in line

    def _start_io_threads(self, output_queue, done):
        if not self._control_channel_active:
            super()._start_io_threads(output_queue, done)
            return
        stop_event = threading.Event()
        self._monitor_stop = stop_event
        thread = threading.Thread(
            target=self._monitor_control_session,
            args=(
                self.process,
                self._control_read_fd,
                output_queue,
                done,
                stop_event,
            ),
            daemon=True,
        )
        self.stream_threads = [thread]
        thread.start()

    def _has_pending_pipe_output(self):
        """Whether stdout, stderr, or the control pipe has unread bytes."""
        if super()._has_pending_pipe_output():
            return True
        control_fd = getattr(self, "_control_read_fd", None)
        if control_fd is not None:
            pending = self._pending_output_bytes(control_fd)
            if pending is not None and pending > 0:
                return True
        return False

    def _monitor_control_session(
        self, process, control_fd, output_queue, done, stop_event
    ):
        """Read stdout, stderr, and the control fd in one thread.

        The control record can arrive before the stdout reader has consumed
        bytes the command already wrote. Reading all three with one selector
        lets us drain the output pipes at the completion boundary, flush a
        final line that had no newline, and then continue monitoring the
        persistent shell for the next block.
        """
        try:
            stdout_fd = process.stdout.fileno()
            stderr_fd = process.stderr.fileno()
        except (OSError, ValueError):
            try:
                os.close(control_fd)
            except OSError:
                pass
            if getattr(self, "_control_read_fd", None) == control_fd:
                self._control_read_fd = None
            with self._state_lock:
                done.set()
            return

        with self._pending_lock:
            self._pending_fragments = {"stdout": [], "stderr": []}
            stdout_fragments = self._pending_fragments["stdout"]
            stderr_fragments = self._pending_fragments["stderr"]
        streams = {
            stdout_fd: {
                "name": "stdout",
                "is_error": False,
                "decoder": codecs.getincrementaldecoder("utf-8")("replace"),
                "fragments": stdout_fragments,
                "pending_cr": False,
            },
            stderr_fd: {
                "name": "stderr",
                "is_error": True,
                "decoder": codecs.getincrementaldecoder("utf-8")("replace"),
                "fragments": stderr_fragments,
                "pending_cr": False,
            },
        }
        open_fds = {stdout_fd, stderr_fd, control_fd}
        control_buffer = b""
        completed = False
        control_eof_at = None
        control_closed = False
        control_replaced = False
        selector = None

        def unregister(fd):
            open_fds.discard(fd)
            if selector is not None:
                try:
                    selector.unregister(fd)
                except (KeyError, OSError, ValueError):
                    pass

        def close_control():
            nonlocal control_closed
            if control_closed:
                return
            control_closed = True
            unregister(control_fd)
            try:
                os.close(control_fd)
            except OSError:
                pass
            if getattr(self, "_control_read_fd", None) == control_fd:
                self._control_read_fd = None

        def consume_text(fd, text):
            if not text:
                return
            state = streams[fd]
            if state["pending_cr"]:
                text = "\r" + text
                state["pending_cr"] = False
            if text.endswith("\r"):
                # Hold a trailing CR until the next chunk tells us whether it
                # is part of CRLF or a lone CR.
                state["pending_cr"] = True
                text = text[:-1]
            if "\r" in text:
                text = text.replace("\r\n", "\n").replace("\r", "\n")
            if not text:
                return
            lines = []
            with self._pending_lock:
                fragments = state["fragments"]
                if "\n" not in text:
                    fragments.append(text)
                    return
                pieces = text.split("\n")
                first = pieces[0]
                if fragments:
                    fragments.append(first)
                    first = "".join(fragments)
                    fragments.clear()
                lines.append(first + "\n")
                lines.extend(line + "\n" for line in pieces[1:-1])
                if pieces[-1]:
                    fragments.append(pieces[-1])
            for line in lines:
                self._handle_output_line(
                    line, state["is_error"], output_queue, done
                )

        def finalize_stream(fd):
            state = streams[fd]
            tail = state["decoder"].decode(b"", final=True)
            if tail:
                if state["pending_cr"]:
                    tail = "\r" + tail
                    state["pending_cr"] = False
                consume_text(fd, tail)
            if state["pending_cr"]:
                state["pending_cr"] = False
                consume_text(fd, "\n")
            with self._pending_lock:
                pending = "".join(state["fragments"])
                state["fragments"].clear()
            state["decoder"] = codecs.getincrementaldecoder("utf-8")("replace")
            if pending:
                self._handle_output_line(
                    pending, state["is_error"], output_queue, done
                )

        def read_output_fd(fd):
            with self._state_lock:
                try:
                    data = os.read(fd, 4096)
                except OSError:
                    data = b""
                if not data:
                    unregister(fd)
                    finalize_stream(fd)
                    return
                self._last_output_activity = time.monotonic()
                consume_text(fd, streams[fd]["decoder"].decode(data))

        def drain_at_completion():
            for fd in (stdout_fd, stderr_fd):
                if fd not in open_fds:
                    continue
                remaining = self._pending_output_bytes(fd)
                if remaining is None:
                    if selector is None:
                        break
                    deadline = time.monotonic() + 0.05
                    while fd in open_fds and time.monotonic() < deadline:
                        try:
                            events = selector.select(timeout=0)
                        except (OSError, ValueError):
                            break
                        if not any(key.fd == fd for key, _ in events):
                            break
                        read_output_fd(fd)
                    continue
                while fd in open_fds and remaining > 0:
                    try:
                        data = os.read(fd, min(4096, remaining))
                    except OSError:
                        data = b""
                    if not data:
                        unregister(fd)
                        finalize_stream(fd)
                        break
                    remaining -= len(data)
                    self._last_output_activity = time.monotonic()
                    consume_text(fd, streams[fd]["decoder"].decode(data))

        def flush_open_streams():
            # Preserve output already in the OS pipes before a stop closes
            # the monitor; draining only the application queue would drop it.
            drain_at_completion()
            for fd in (stdout_fd, stderr_fd):
                if fd in open_fds:
                    finalize_stream(fd)

        try:
            selector = selectors.DefaultSelector()
            for fd in open_fds:
                selector.register(fd, selectors.EVENT_READ)
            while open_fds:
                if stop_event.is_set():
                    with self._state_lock:
                        flush_open_streams()
                    break
                try:
                    events = selector.select(timeout=0.1)
                except (OSError, ValueError) as error:
                    if stop_event.is_set() or process.poll() is not None:
                        break
                    self._abort_stream(error)
                    try:
                        process.terminate()
                    except Exception:
                        pass
                    break
                if stop_event.is_set():
                    with self._state_lock:
                        flush_open_streams()
                    break
                readable = [key.fd for key, _ in events]
                for fd in (stdout_fd, stderr_fd):
                    if fd in readable and fd in open_fds:
                        read_output_fd(fd)
                if control_fd in readable and control_fd in open_fds:
                    # Read the completion record and mark done under the same
                    # lock the kill guard uses. Otherwise a silent block could
                    # complete between the guard and the read, and be killed.
                    with self._state_lock:
                        try:
                            data = os.read(control_fd, 4096)
                        except OSError:
                            data = b""
                        if not data:
                            close_control()
                            if not completed:
                                control_eof_at = time.monotonic()
                                control_replaced = self._process_is_replaced(process)
                        else:
                            control_buffer += data
                            while b"\0" in control_buffer:
                                record, control_buffer = control_buffer.split(b"\0", 1)
                                if not self._handle_control_record(record):
                                    continue
                                completed = True
                                drain_at_completion()
                                for fd in (stdout_fd, stderr_fd):
                                    if fd in open_fds:
                                        finalize_stream(fd)
                                self._end_marker_seen = True
                                done.set()
                if (
                    control_eof_at is not None
                    and not control_closed
                    and not completed
                ):
                    continue
                if (
                    control_eof_at is not None
                    and not completed
                    and not control_replaced
                    and process.poll() is None
                    and time.monotonic() - control_eof_at >= 0.25
                ):
                    self._abort_stream(
                        RuntimeError(
                            "Bash control descriptor closed before block completion"
                        )
                    )
                    try:
                        process.terminate()
                    except Exception:
                        pass
                    break
        except Exception as error:
            if getattr(process, "poll", lambda: None)() is None:
                self._abort_stream(error)
        finally:
            with self._state_lock:
                flush_open_streams()
                done.set()
            if selector is not None:
                try:
                    selector.close()
                except Exception:
                    pass
            close_control()

    def _flush_output_pending(self, state, output_queue, done):
        with self._pending_lock:
            fragments = state["fragments"]
            if not fragments:
                return
            pending = "".join(fragments)
            fragments.clear()
        self._handle_output_line(
            pending, state["is_error"], output_queue, done
        )

    def _handle_control_record(self, raw_record):
        try:
            record = raw_record.decode("utf-8", errors="replace")
        except Exception:
            return False
        if record == "ready":
            self._control_handler_ready_token = getattr(
                self, "_active_run_token", None
            )
            self._control_handler_ready.set()
            return False
        parts = record.split("\t", 2)
        if len(parts) != 3 or parts[0] != "end":
            return False
        status_text, cwd = parts[1], parts[2]
        try:
            self._last_exit_status = int(status_text)
        except ValueError:
            pass
        if cwd:
            self.cwd = cwd
        return True

    def _cwd_marker_echo(self):
        return '\necho "##oi_cwd##$PWD"'

    def _exit_marker_echo(self):
        # $? is the status of the last command, which at this point is the
        # last line of the user's block; the echo lines below come after it.
        return '\necho "##oi_exit:$?##"'
