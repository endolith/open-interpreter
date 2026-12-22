import codecs
import os
import select
import threading

from .cwd_tracking import CwdTrackingMixin
from .resolve_bash import resolve_bash_executable
from .shell_preprocess import preprocess_shell
from .subprocess_language import SubprocessLanguage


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

    def _prepare_popen(self, env, popen_kwargs):
        self._control_channel_active = False
        self._control_fd = None
        if os.name != "posix":
            return
        read_fd, write_fd = os.pipe()
        self._control_read_fd = read_fd
        self._control_write_fd = write_fd
        self._control_fd = write_fd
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

    def _control_status_echo(self):
        return f'printf \'end\\t%s\\t%s\\0\' "$?" "$PWD" >&{self._control_fd}'

    def preprocess_code(self, code):
        code, _ = self._normalize_null_redirects(code)
        code = self._strip_redundant_cd(code)
        if self._control_channel_active:
            code = preprocess_shell(code, add_end_marker=False)
            if not code.endswith("\n"):
                code += "\n"
            return code + self._control_status_echo() + "\n"
        code = preprocess_shell(code)
        end_marker = '\necho "##end_of_execution##"'
        return self._insert_cwd_marker(code, end_marker)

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
        thread = threading.Thread(
            target=self._monitor_control_session,
            args=(self.process, self._control_read_fd, output_queue, done),
            daemon=True,
        )
        self.stream_threads = [thread]
        thread.start()

    def _monitor_control_session(self, process, control_fd, output_queue, done):
        """Read stdout, stderr, and the control fd in one thread.

        The control record can arrive before the stdout reader has consumed
        bytes the command already wrote. Reading all three with one selector
        lets us drain the output pipes to quiescence before treating the block
        as complete, and lets us flush a final line that had no newline.
        """
        stdout_fd = process.stdout.fileno()
        stderr_fd = process.stderr.fileno()
        streams = {
            stdout_fd: {
                "is_error": False,
                "decoder": codecs.getincrementaldecoder("utf-8")("replace"),
                "pending": "",
            },
            stderr_fd: {
                "is_error": True,
                "decoder": codecs.getincrementaldecoder("utf-8")("replace"),
                "pending": "",
            },
        }
        open_fds = {stdout_fd, stderr_fd, control_fd}
        control_buffer = b""

        def read_output_fd(fd):
            try:
                data = os.read(fd, 4096)
            except OSError:
                data = b""
            state = streams[fd]
            if not data:
                open_fds.discard(fd)
                self._flush_output_pending(state, output_queue, done)
                return
            text = state["decoder"].decode(data)
            if not text:
                return
            pending = state["pending"] + text
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                self._handle_output_line(
                    line + "\n", state["is_error"], output_queue, done
                )
            state["pending"] = pending

        try:
            while open_fds:
                try:
                    readable, _, _ = select.select(list(open_fds), [], [], 0.1)
                except (OSError, ValueError):
                    # terminate() closes the pipes while this selector may be
                    # asleep; that is normal shutdown, not a stream failure.
                    break
                if not readable:
                    continue
                for fd in (stdout_fd, stderr_fd):
                    if fd in readable and fd in open_fds:
                        read_output_fd(fd)
                if control_fd not in readable or control_fd not in open_fds:
                    continue
                try:
                    data = os.read(control_fd, 4096)
                except OSError:
                    data = b""
                if not data:
                    open_fds.discard(control_fd)
                    continue
                control_buffer += data
                while b"\0" in control_buffer:
                    record, control_buffer = control_buffer.split(b"\0", 1)
                    if not self._handle_control_record(record):
                        continue
                    output_fds = [fd for fd in (stdout_fd, stderr_fd) if fd in open_fds]
                    while output_fds:
                        readable_drain, _, _ = select.select(output_fds, [], [], 0.05)
                        if not readable_drain:
                            break
                        for fd in (stdout_fd, stderr_fd):
                            if fd in readable_drain and fd in open_fds:
                                read_output_fd(fd)
                        output_fds = [
                            fd for fd in (stdout_fd, stderr_fd) if fd in open_fds
                        ]
                    for fd in (stdout_fd, stderr_fd):
                        if fd in open_fds:
                            self._flush_output_pending(
                                streams[fd], output_queue, done
                            )
                    self._end_marker_seen = True
                    done.set()
        except Exception as error:
            if getattr(process, "poll", lambda: None)() is None:
                self._abort_stream(error)
        finally:
            try:
                os.close(control_fd)
            except OSError:
                pass
            if getattr(self, "_control_read_fd", None) == control_fd:
                self._control_read_fd = None
            done.set()

    def _flush_output_pending(self, state, output_queue, done):
        pending = state["pending"]
        if not pending:
            return
        state["pending"] = ""
        self._handle_output_line(
            pending, state["is_error"], output_queue, done
        )

    def _handle_control_record(self, raw_record):
        try:
            record = raw_record.decode("utf-8", errors="replace")
        except Exception:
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
