import array
import codecs
import os
import selectors
import shlex
import shutil
import threading
import time

from .cwd_tracking import CwdTrackingMixin
from .resolve_bash import resolve_bash_executable
from .shell_preprocess import preprocess_shell
from .subprocess_language import SubprocessLanguage

# Keep the control descriptor above the low descriptors scripts commonly use
# (`exec 4>/dev/null`, shell redirections, etc.).
_CONTROL_FD_MIN = 200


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
        self._control_printf = "builtin printf"
        self._monitor_stop = None
        self._last_preprocessed_body = None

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
        # Resolve an absolute binary so disabling or shadowing Bash's printf
        # and builtin builtins cannot suppress the completion record.
        printf_path = shutil.which("printf")
        self._control_printf = (
            shlex.quote(printf_path) if printf_path else "builtin printf"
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

    def _control_status_echo(self):
        # An absolute external printf bypasses user functions and disabled
        # builtins; user calls to printf are unaffected.
        return (
            f'{self._control_printf} '
            f'\'end\\t%s\\t%s\\000\' "$?" "$PWD" >&{self._control_fd}'
        )

    def preprocess_code(self, code):
        code, _ = self._normalize_null_redirects(code)
        code = self._strip_redundant_cd(code)
        if self._control_channel_active:
            body = preprocess_shell(code, add_end_marker=False)
            if not body.endswith("\n"):
                body += "\n"
            self._last_preprocessed_body = body
            return body + self._control_status_echo() + "\n"
        self._last_preprocessed_body = None
        code = preprocess_shell(code)
        end_marker = '\necho "##end_of_execution##"'
        return self._insert_cwd_marker(code, end_marker)

    def _rebind_processed_code(self, code):
        """Rebind the process-specific control suffix after a process restart."""
        body = self._last_preprocessed_body
        if self._control_channel_active and body is not None:
            return body + self._control_status_echo() + "\n"
        return code

    def _stop_stream_threads(self):
        stop_event = getattr(self, "_monitor_stop", None)
        if stop_event is not None:
            stop_event.set()

    def terminate(self):
        if self._control_channel_active:
            stop_event = getattr(self, "_monitor_stop", None)
            if stop_event is not None:
                stop_event.set()
            current = threading.current_thread()
            for thread in list(getattr(self, "stream_threads", [])):
                if thread is not current:
                    # The monitor polls stop_event every 0.1s. Wait until it has
                    # exited before closing descriptors so a late read or close
                    # cannot touch a replacement process that reused the fd.
                    thread.join()
        super().terminate()
        read_fd = getattr(self, "_control_read_fd", None)
        if read_fd is not None:
            try:
                os.close(read_fd)
            except OSError:
                pass
            if getattr(self, "_control_read_fd", None) == read_fd:
                self._control_read_fd = None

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

    def _pending_output_bytes(self, fd):
        """Return bytes already buffered in a pipe, or None if unavailable."""
        try:
            import fcntl
            import termios

            buffered = array.array("i", [0])
            fcntl.ioctl(fd, termios.FIONREAD, buffered, True)
            return max(0, buffered[0])
        except Exception:
            return None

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
            done.set()
            return

        streams = {
            stdout_fd: {
                "is_error": False,
                "decoder": codecs.getincrementaldecoder("utf-8")("replace"),
                "fragments": [],
                "pending_cr": False,
            },
            stderr_fd: {
                "is_error": True,
                "decoder": codecs.getincrementaldecoder("utf-8")("replace"),
                "fragments": [],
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
            fragments = state["fragments"]
            if "\n" not in text:
                fragments.append(text)
                return
            pieces = text.split("\n")
            first = pieces[0]
            if fragments:
                fragments.append(first)
                first = "".join(fragments)
                state["fragments"] = []
            self._handle_output_line(
                first + "\n", state["is_error"], output_queue, done
            )
            for line in pieces[1:-1]:
                self._handle_output_line(
                    line + "\n", state["is_error"], output_queue, done
                )
            if pieces[-1]:
                state["fragments"] = [pieces[-1]]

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
            self._flush_output_pending(state, output_queue, done)
            state["decoder"] = codecs.getincrementaldecoder("utf-8")("replace")

        def read_output_fd(fd):
            try:
                data = os.read(fd, 4096)
            except OSError:
                data = b""
            if not data:
                unregister(fd)
                finalize_stream(fd)
                return
            consume_text(fd, streams[fd]["decoder"].decode(data))

        def drain_at_completion():
            for fd in (stdout_fd, stderr_fd):
                if fd not in open_fds:
                    continue
                remaining = self._pending_output_bytes(fd)
                if remaining is None:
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
                    consume_text(fd, streams[fd]["decoder"].decode(data))

        try:
            selector = selectors.DefaultSelector()
            for fd in open_fds:
                selector.register(fd, selectors.EVENT_READ)
            while open_fds:
                if stop_event.is_set():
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
                    break
                readable = [key.fd for key, _ in events]
                for fd in (stdout_fd, stderr_fd):
                    if fd in readable and fd in open_fds:
                        read_output_fd(fd)
                if control_fd in readable and control_fd in open_fds:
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
            if selector is not None:
                try:
                    selector.close()
                except Exception:
                    pass
            close_control()
            done.set()

    def _flush_output_pending(self, state, output_queue, done):
        fragments = state["fragments"]
        if not fragments:
            return
        pending = "".join(fragments)
        state["fragments"] = []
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
