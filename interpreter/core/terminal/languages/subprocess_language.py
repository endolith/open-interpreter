import codecs
import io
import os
import queue
import re
import select
import signal
import subprocess
import threading
import time
import traceback

from ..base_language import BaseLanguage
from ...utils import check_in
from ...utils.recipient_utils import parse_for_recipient

_ACTIVE_LINE_MARKER_RE = re.compile(r"##active_line(\d+)##")
# Block-terminating markers. Both are stripped from the line that carries them so
# neither reaches the user as literal text.
_END_OF_EXECUTION_RE = re.compile(r"##end_of_execution##")
_EXECUTION_ERROR_RE = re.compile(r"##execution_error##")


def _tree_kill_description():
    """How _kill_process_group reaches the command's descendants."""
    if os.name == "posix":
        return "SIGKILL to the shell and tracked descendants"
    return "process-tree termination"


_CHECK_IN_INTERVAL_UNSET = object()


class SubprocessLanguage(BaseLanguage):
    # Perl REPL uses a custom __OI_END__ block marker; text=True on Windows turns
    # \n into \r\n and the REPL waits forever. Subclasses set True for byte pipes.
    binary_stdio = False
    # REPLs that evaluate a block inside the root process (rather than a child)
    # must interrupt the root itself to stop a tight loop.
    root_interrupt = False
    root_interrupt_repeat = True

    def __init__(self):
        self.start_cmd = []
        self.process = None
        self.verbose = False
        self.output_queue = queue.Queue()
        self.done = threading.Event()
        # Set by _abort_stream when the reader fails unexpectedly, so the
        # failure can be inspected after the turn rather than only being logged.
        self._stream_error = None
        # Whether the end-of-execution marker (not just EOF) was seen this run.
        self._end_marker_seen = False
        # Whether run() is currently executing a block (stop() is a no-op when
        # the adapter is idle, preserving a completed persistent session).
        self._active_run = False
        self._active_run_token = None
        # Descendants present when the current block started; stop() preserves
        # those earlier background jobs while halting the unfinished block.
        self._active_block_baseline = None
        # Set when stop() could not interrupt the active block; ownership of
        # the session must not be released or reused until it actually completes.
        self._stop_failed = False
        # Set while a model-kill teardown is replacing the child process, so a
        # concurrent run waits instead of racing teardown with a new shell.
        self._termination_event = None
        self._rejected_execution_tokens = set()
        # Output left queued for a completed run whose successor claims the
        # session before the original stream drains it. Keyed by run token so
        # the displaced stream can finish delivering its own results without
        # reading the successor's output.
        self._orphaned_output = {}
        # Set when a previous block may have left background work that can still
        # write to this session's shared output pipes. Its untagged output must
        # not be attributed to a later block's check-in.
        self._preserved_output_possible = False
        # Serializes block completion/output publication with a check-in kill.
        self._state_lock = threading.RLock()
        # Raw output activity timestamp, updated by byte readers before line
        # buffering so check-ins do not call a newline-less writer silent.
        self._last_output_activity = None
        # Kept so run() can wait for them to drain the pipes when the process
        # dies without printing the end-of-execution marker.
        self.stream_threads = []
        # Check-ins are opt-in: Terminal sets this from an explicit caller
        # interval, and direct language runs stay disabled by default.
        self.check_in_interval = 0

    def detect_active_line(self, line):
        """
        Return the line number from a complete numeric ##active_lineN## marker.

        Command output can legitimately contain placeholder text such as
        ##active_lineN##, so only complete numeric markers are control markers.
        """
        match = _ACTIVE_LINE_MARKER_RE.search(line)
        if match is None:
            return None
        return int(match.group(1))

    def detect_end_of_execution(self, line):
        return None

    def line_postprocessor(self, line):
        return line

    def preprocess_code(self, code):
        """
        This needs to insert an end_of_execution marker of some kind,
        which can be detected by detect_end_of_execution.

        Optionally, add active line markers for detect_active_line.
        """
        return code

    # POSIX shells can run a command with its own stdin pointed at the null
    # device -- `{ cat; } < /dev/null` -- so the command sees EOF immediately
    # instead of blocking forever on a read that nothing will satisfy. Kept off
    # by default because it needs shell syntax: cmd.exe cannot parse braces, and
    # each shell needs its own form.
    #
    # Why not redirect the subprocess's stdin at Popen instead: that pipe is how
    # commands reach a persistent shell, so closing it ends the session. The
    # redirect is scoped to the command body, leaving the shell's own stdin --
    # the command channel -- intact. Verified: the next command still runs.
    #
    # Cost is that a bare `read` now returns 1 at EOF, so `read x && cmd` skips
    # cmd. That is visible in the output, which is the failure mode we want;
    # hanging is not.
    command_stdin_from_null_device = False
    null_device_path = "/dev/null"

    def _wrap_command_for_null_stdin(self, code):
        # The terminator differs by whether `code` already ends in a newline. A
        # newline followed by `;` is a bash syntax error ("near unexpected token
        # `;'"), and multi-line blocks do end in one. Single-line blocks need the
        # `;` added explicitly, since `{ cmd }` alone is a syntax error.
        terminator = "} " if code.endswith("\n") else "; } "
        return "{ " + code + terminator + "< " + self.null_device_path

    def _process_is_dead(self):
        """Whether the child has exited. False when there is no process or no poll().

        A missing ``poll`` means a test double (or a custom language) that does
        not model process state; treat it as alive rather than restarting it.
        """
        if self.process is None:
            return True
        poll = getattr(self.process, "poll", None)
        if not callable(poll):
            return False
        try:
            return poll() is not None
        except Exception:
            return False

    def write_block_to_stdin(self, code):
        """Send a processed code block to the language subprocess."""
        if self.command_stdin_from_null_device:
            code = self._wrap_command_for_null_stdin(code)
        payload = code if code.endswith("\n") else code + "\n"
        if self.binary_stdio:
            self.process.stdin.write(payload.encode("utf-8"))
        else:
            self.process.stdin.write(payload)
        self.process.stdin.flush()

    def _snapshot_descendants(self):
        """Return {pid: create_time} for the shell's descendants, or None on failure."""
        try:
            import psutil

            root = psutil.Process(self.process.pid)
            return {child.pid: child.create_time() for child in root.children(recursive=True)}
        except Exception:
            return None

    def _pending_output_bytes(self, fd):
        """Return bytes already buffered in a pipe, or None if unavailable."""
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes
                import msvcrt

                handle = msvcrt.get_osfhandle(fd)
                available = wintypes.DWORD()
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                ok = kernel32.PeekNamedPipe(
                    wintypes.HANDLE(handle),
                    None,
                    0,
                    None,
                    ctypes.byref(available),
                    None,
                )
                if ok:
                    return int(available.value)
                # ERROR_BROKEN_PIPE means EOF, so there are no pending bytes.
                if ctypes.get_last_error() == 109:
                    return 0
            except Exception:
                pass
            return None
        try:
            import fcntl
            import termios
            import array

            buffered = array.array("i", [0])
            fcntl.ioctl(fd, termios.FIONREAD, buffered, True)
            return max(0, buffered[0])
        except Exception:
            return None

    def _stream_ready_for_read(self, fd, timeout=0.1):
        """Wait until a pipe has bytes or is at EOF, without consuming bytes."""
        if os.name == "posix":
            # select.select() raises EMFILE/ValueError when an interpreter (or
            # one of its plugins) has descriptors at or above FD_SETSIZE, and
            # falling back to a blocking os.read() while holding _state_lock
            # would freeze output draining and completion checks. poll() is
            # not limited by FD_SETSIZE; readiness errors propagate so the
            # reader aborts the stream instead of reading blindly.
            poller = select.poll()
            poller.register(fd, select.POLLIN)
            return bool(poller.poll(max(0, int(timeout * 1000))))
        # Windows select() only handles sockets, so poll PeekNamedPipe. A
        # broken pipe is also "ready" so os.read returns b"" and ends the loop.
        try:
            import ctypes
            from ctypes import wintypes
            import msvcrt

            deadline = time.monotonic() + timeout
            while True:
                handle = msvcrt.get_osfhandle(fd)
                available = wintypes.DWORD()
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                ok = kernel32.PeekNamedPipe(
                    wintypes.HANDLE(handle),
                    None,
                    0,
                    None,
                    ctypes.byref(available),
                    None,
                )
                if ok:
                    if available.value:
                        return True
                elif ctypes.get_last_error() == 109:
                    return True
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.01)
        except Exception:
            return True

    def _has_pending_pipe_output(self):
        """Whether the OS pipes still hold unread command output."""
        proc = self.process
        if not proc:
            return False
        for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            try:
                fd = stream.fileno()
            except Exception:
                continue
            pending = self._pending_output_bytes(fd)
            if pending is not None and pending > 0:
                return True
        return False

    def _terminal_output_pipe_targets(self):
        """Inode targets of the stdout/stderr pipes Terminal actually owns.

        Inspecting the shell's current fds is not enough: a later `exec >file`
        redirects the shell while an earlier background job still holds the
        original pipe. The parent-side readers keep the endpoints Terminal
        closes during teardown, so compare against those inodes instead.
        """
        targets = set()
        for stream_name in ("stdout", "stderr"):
            stream = getattr(self.process, stream_name, None)
            if stream is None:
                continue
            try:
                inode = os.fstat(stream.fileno()).st_ino
            except Exception:
                return None
            targets.add(f"pipe:[{inode}]")
            targets.add(f"socket:[{inode}]")
        return targets or None

    def _descendant_uses_shell_output_pipes(self, child, root, pipe_targets=None):
        """Whether a preserved job still holds Terminal's stdout/stderr pipes.

        A job redirected to its own file does not depend on Terminal's pipes,
        so preserving it must not block stopping the current block. When the
        platform has no /proc to inspect descriptors, stay conservative.
        """
        if os.name != "posix" or not os.path.isdir("/proc"):
            return True
        if pipe_targets is None:
            pipe_targets = self._terminal_output_pipe_targets()
        if pipe_targets is None:
            return True
        try:
            for fd_name in os.listdir(f"/proc/{child.pid}/fd"):
                try:
                    target = os.readlink(f"/proc/{child.pid}/fd/{fd_name}")
                except OSError:
                    continue
                if target in pipe_targets:
                    return True
            return False
        except Exception:
            return True

    def _has_preserved_descendant(self, preserve_pids):
        """Whether a protected earlier job still depends on Terminal's output pipes."""
        if not preserve_pids or not self.process:
            return False
        try:
            import psutil

            pipe_targets = self._terminal_output_pipe_targets()
            if pipe_targets is None:
                return True
            root = psutil.Process(self.process.pid)
            descendants = root.children(recursive=True)
            protected = self._protected_descendant_pids(descendants, preserve_pids)
            return any(
                child.pid in protected
                and self._descendant_uses_shell_output_pipes(
                    child, root, pipe_targets=pipe_targets
                )
                for child in descendants
            )
        except Exception:
            # Cannot confirm that preserving earlier jobs would leave their
            # inherited output pipes intact; refuse the selective kill.
            return True

    def _protected_descendant_pids(self, descendants, preserve):
        """Descendant PIDs belonging to earlier blocks (and their subtrees)."""
        protected_roots = set()
        for child in descendants:
            if child.pid in preserve:
                try:
                    if abs(child.create_time() - preserve[child.pid]) < 1.0:
                        protected_roots.add(child.pid)
                except Exception:
                    pass
        protected = set(protected_roots)
        for child in descendants:
            if child.pid in protected_roots:
                try:
                    protected.update(
                        nested.pid for nested in child.children(recursive=True)
                    )
                except Exception:
                    pass
        return protected

    def _kill_process_group(self, preserve_pids=None, abort_if=None):
        """SIGKILL the shell and its command tree; return whether cleanup is confirmed.

        With ``preserve_pids`` (a {pid: create_time} snapshot from the start of
        the current block), only processes started by that block are targeted;
        earlier background jobs in the persistent shell are preserved. Without
        it, the whole session is terminated (the explicit terminate path).
        When ``abort_if`` is supplied, it is rechecked after process target
        resolution and before any signal is sent; a truthy result aborts the
        kill and returns None so the caller can treat the command as still
        running.
        """
        proc = self.process
        if not proc or proc.poll() is not None:
            return False
        selective = preserve_pids is not None
        preserve = dict(preserve_pids or {})
        psutil_module = None
        targets = []
        enumeration_ok = True
        try:
            import psutil as psutil_module

            root = psutil_module.Process(proc.pid)
            descendants = root.children(recursive=True)
            if selective:
                protected = self._protected_descendant_pids(descendants, preserve)
                targets = [
                    child for child in descendants if child.pid not in protected
                ]
            else:
                targets = descendants
        except Exception:
            enumeration_ok = False
            targets = []
        if abort_if is not None:
            try:
                if abort_if():
                    return None
            except Exception:
                return None
        if selective and not enumeration_ok:
            # The target set could not be scoped; stop the shell but do not
            # claim that its tree was contained (earlier jobs must not be
            # signaled blindly).
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
            return False
        try:
            if selective:
                # Do not use killpg: earlier background jobs and the shell share
                # its process group and must survive a later command's kill.
                # Stop the shell first so it cannot run a wait continuation
                # (e.g. echo after `wait`) while its children are being killed.
                try:
                    proc.kill()
                except Exception:
                    pass
                for target in reversed(targets):
                    try:
                        target.kill()
                    except Exception:
                        pass
            elif os.name == "posix":
                try:
                    pgid = os.getpgid(proc.pid)
                    if pgid != os.getpgid(0):
                        os.killpg(pgid, signal.SIGKILL)
                    else:
                        proc.kill()
                except Exception:
                    proc.kill()
                for target in reversed(targets):
                    if target.pid == proc.pid:
                        continue
                    try:
                        target.kill()
                    except Exception:
                        pass
            else:
                # taskkill /T can block on Windows when a console process
                # spawned by Git Bash ignores the tree walk; psutil kills the
                # descendants and the shell directly so the pipes close.
                if psutil_module is None:
                    proc.kill()
                else:
                    for child in reversed(targets):
                        if child.pid == proc.pid:
                            continue
                        try:
                            child.kill()
                        except psutil_module.Error:
                            pass
                    # The descendants-only list never contains the root, so
                    # signal it explicitly after its tree.
                    try:
                        proc.kill()
                    except Exception:
                        pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
        root_gone = proc.poll() is not None
        if not enumeration_ok:
            return False if selective else root_gone
        if not targets:
            return root_gone
        try:
            _gone, alive = psutil_module.wait_procs(targets, timeout=2)
        except Exception:
            return False
        return root_gone and not alive

    def _owns_active_run(self, proc, run_token):
        """Whether this run token and process still own the live session."""
        return (
            getattr(self, "_active_run", False)
            and self.process is proc
            and getattr(self, "_active_run_token", None) is run_token
        )

    def _signal_block_descendants_once(
        self, preserve_pids, proc, run_token, done=None
    ):
        """Signal current-block descendants if the original run still owns them.

        Returns ``(ownership_ok, targets)``. Selection and signaling happen
        under the same ownership lock so a stop captured for one block can
        never pick descendants of a replacement session. A block that has
        already published completion must not have its remaining background
        jobs treated as part of the stop.
        """
        if preserve_pids is None or proc is None:
            return False, []
        with self._state_lock:
            if not self._owns_active_run(proc, run_token):
                return False, []
            if done is not None and done.is_set():
                return True, []
            if proc.poll() is not None:
                return True, []
            try:
                import psutil
                root = psutil.Process(proc.pid)
                descendants = root.children(recursive=True)
                protected = self._protected_descendant_pids(
                    descendants, preserve_pids
                )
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

    def _kill_block_descendants(self, preserve_pids, done=None, proc=None, run_token=None):
        """Halt only processes started by the current block, never the shell."""
        if preserve_pids is None:
            return False
        if proc is None:
            with self._state_lock:
                proc = self.process
                if run_token is None:
                    run_token = getattr(self, "_active_run_token", None)
        try:
            import psutil
        except Exception:
            return False
        deadline = time.monotonic() + 1
        while True:
            if proc is None or proc.poll() is not None:
                return True
            ownership_ok, targets = self._signal_block_descendants_once(
                preserve_pids, proc, run_token, done=done
            )
            if not ownership_ok:
                return False
            if targets:
                try:
                    _gone, alive = psutil.wait_procs(targets, timeout=2)
                    return not alive
                except Exception:
                    return False
            if done is not None and done.is_set():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def _interrupt_block(self, proc, run_token, preserve_pids, done):
        """Interrupt the active block while preserving protected earlier jobs."""
        if self.root_interrupt:
            return self._interrupt_root_block(
                proc, run_token, preserve_pids, done
            )
        return self._kill_block_descendants(
            preserve_pids, done, proc=proc, run_token=run_token
        )

    def _has_any_preserved_descendant(self, proc, preserve_pids):
        """Whether any earlier-block descendant still exists under ``proc``.

        Windows console control events target a whole process group, so unlike
        the selective per-PID kill path they cannot exclude preserved jobs.
        Enumeration failures are conservative: refuse the group signal rather
        than risk terminating an earlier job.
        """
        if proc is None or not preserve_pids:
            return False
        try:
            import psutil

            root = psutil.Process(proc.pid)
            descendants = root.children(recursive=True)
            return bool(self._protected_descendant_pids(descendants, preserve_pids))
        except Exception:
            return True

    def _send_root_interrupt(self, proc):
        """Send the platform's root-process interrupt to ``proc``."""
        if os.name == "posix":
            os.kill(proc.pid, signal.SIGINT)
        else:
            proc.send_signal(signal.CTRL_BREAK_EVENT)

    def _interrupt_root_block(self, proc, run_token, preserve_pids, done):
        """Interrupt work evaluated in the REPL process itself.

        REPLs that evaluate blocks in their root process have no current-block
        descendant to signal for a tight loop. Send the platform's interrupt
        signal to the root while still killing only current-block descendants,
        so earlier background jobs survive. A process that chooses to exit
        confirms completion through EOF/done and is restarted by the next run.
        """
        if proc is None:
            return False
        if os.name != "posix" and self._has_any_preserved_descendant(
            proc, preserve_pids
        ):
            # CTRL_BREAK_EVENT reaches every process in the console group,
            # including earlier same-console jobs the baseline protects.
            return False
        deadline = time.monotonic() + 2
        sent_signal = False
        repeat_interrupt = getattr(self, "root_interrupt_repeat", True)
        while time.monotonic() < deadline:
            if done is not None and done.is_set():
                return True
            if proc.poll() is not None:
                return True
            ownership_ok, _targets = self._signal_block_descendants_once(
                preserve_pids, proc, run_token, done=done
            )
            if not ownership_ok:
                return False
            with self._state_lock:
                if done is not None and done.is_set():
                    return True
                if not self._owns_active_run(proc, run_token):
                    return False
                if not sent_signal or repeat_interrupt:
                    try:
                        self._send_root_interrupt(proc)
                    except ProcessLookupError:
                        return True
                    except (OSError, ValueError):
                        return False
                    sent_signal = True
            if not repeat_interrupt and sent_signal:
                while time.monotonic() < deadline:
                    if done is not None and done.is_set():
                        return True
                    if proc.poll() is not None:
                        return True
                    with self._state_lock:
                        if not self._owns_active_run(proc, run_token):
                            return False
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if done is not None:
                        if done.wait(timeout=min(0.1, remaining)):
                            return True
                    else:
                        time.sleep(min(0.05, remaining))
                return proc.poll() is not None or (
                    done is not None and done.is_set()
                )
            if done is not None and done.wait(timeout=0.1):
                return True
        return proc.poll() is not None or (done is not None and done.is_set())

    def stop(self, run_token=None):
        """Halt running code without terminating the persistent session."""
        with self._state_lock:
            if not getattr(self, "_active_run", False):
                return True
            if (
                run_token is not None
                and getattr(self, "_active_run_token", None) is not run_token
            ):
                return True
            # A generator may still be yielding buffered output after the block
            # completed (done is set by the completion marker/reader). Closing
            # that stream must not erase the persistent session's state.
            done = getattr(self, "done", None)
            if done is not None and done.is_set():
                self._stop_failed = False
                return True
            baseline = getattr(self, "_active_block_baseline", None)
            proc = self.process
            active_token = getattr(self, "_active_run_token", None)
        if not self._interrupt_block(proc, active_token, baseline, done):
            with self._state_lock:
                if self._owns_active_run(proc, active_token) and (
                    done is None or not done.is_set()
                ):
                    self._stop_failed = True
            return False
        # Do not fabricate a block-completion event: wait for the shell's real
        # completion marker if it arrives promptly, otherwise report failure.
        if done is not None:
            done.wait(timeout=2)
            with self._state_lock:
                if not self._owns_active_run(proc, active_token):
                    return False
                if not done.is_set():
                    self._stop_failed = True
                    return False
                self._stop_failed = False
            return True
        return True

    def execution_needs_stop(self, run_token=None):
        """Whether a failed stop still reserves this execution's session."""
        lock = getattr(self, "_state_lock", None)
        if lock is None:
            return bool(
                getattr(self, "_stop_failed", False)
                and (
                    run_token is None
                    or getattr(self, "_active_run_token", None) is run_token
                )
            )
        with lock:
            return bool(
                getattr(self, "_stop_failed", False)
                and (
                    run_token is None
                    or getattr(self, "_active_run_token", None) is run_token
                )
                and getattr(self, "_active_run", False)
            )

    def terminate(self, preserve_pids=None):
        if self.process:
            # Stop the reader threads before the process can be replaced.
            # Closing a reader's stream does not unblock the Windows
            # PeekNamedPipe poll loop, and a leftover thread polling a closed
            # descriptor can reuse a new process's pipe and steal its output.
            self._stop_stream_threads()
            self._kill_process_group(preserve_pids=preserve_pids)
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                try:
                    if stream:
                        stream.close()
                except Exception:
                    pass
            self._join_stream_threads()
            try:
                self.process.wait(timeout=5)
            except Exception:
                pass
            self.process = None
        self._stop_failed = False

    def _prepare_popen(self, env, popen_kwargs):
        """Hook for a language that needs extra descriptors or environment."""
        pass

    def _finish_popen_setup(self):
        """Hook called after Popen succeeds (close parent-side descriptors)."""
        pass

    def _cleanup_popen_setup(self):
        """Hook called when Popen fails (close any parent-side descriptors)."""
        pass

    def _rebind_processed_code(self, code):
        """Rebind process-specific state in code before a retry writes it."""
        return code

    def _check_in_visible_output(self, content):
        """Keep only output that normal chat would send to the assistant."""
        if not isinstance(content, str):
            return ""
        try:
            recipient, parsed = parse_for_recipient(content)
        except (IndexError, ValueError):
            # A malformed recipient frame is ordinary output as far as the
            # display is concerned, but it must not enter check-in context.
            return ""
        if recipient is not None:
            if recipient != "assistant":
                return ""
            content = parsed
        # A partial recipient frame (for example a pending line that has not
        # received its closing marker yet) is still user-addressed text.
        elif content.startswith("@@@RECIPIENT:"):
            return ""
        return check_in.strip_hidden_traceback(content)

    def _start_io_threads(self, output_queue, done):
        """Start the readers for stdout/stderr. Languages may use one monitor."""
        self.stream_threads = [
            threading.Thread(
                target=self.handle_stream_output,
                args=(self.process.stdout, False, output_queue, done),
                daemon=True,
            ),
            threading.Thread(
                target=self.handle_stream_output,
                args=(self.process.stderr, True, output_queue, done),
                daemon=True,
            ),
        ]
        for thread in self.stream_threads:
            thread.start()

    def start_process(self):
        if self.process:
            self.terminate()

        # A new queue/event belongs to the new process. Reader threads from a
        # previous process keep a reference to the old pair, so their late EOF
        # cannot end this run or inject stale output into it. A new reader also
        # clears the previous process's failure so a restart gets a fresh start.
        self.output_queue = queue.Queue()
        self.done = threading.Event()
        self._stream_error = None

        my_env = os.environ.copy()
        my_env["PYTHONIOENCODING"] = "utf-8"
        popen_kwargs = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "bufsize": 0,
            "env": my_env,
        }
        # Give the shell its own session/process group so stop()/check-in kill
        # reaches every descendant without risking Open Interpreter's own group.
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        else:
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        self._prepare_popen(my_env, popen_kwargs)
        try:
            if self.binary_stdio:
                self.process = subprocess.Popen(self.start_cmd, **popen_kwargs)
            else:
                self.process = subprocess.Popen(
                    self.start_cmd,
                    text=True,
                    universal_newlines=True,
                    encoding="utf-8",
                    errors="replace",
                    **popen_kwargs,
                )
        except Exception:
            self._cleanup_popen_setup()
            raise
        self._finish_popen_setup()
        self._end_marker_seen = False
        self._stop_failed = False
        self._start_io_threads(self.output_queue, self.done)

    def _orphan_pending_output(self, run_token):
        """Move queued results and completion status to the displaced run.

        The successor must not consume these chunks, but the old caller still
        owns them: a generator suspended after completion would otherwise lose
        its remaining queued output and final status line when ownership
        transfers.
        """
        out = getattr(self, "output_queue", None)
        if out is None:
            return
        items = []
        for _ in range(max(0, out.qsize())):
            try:
                items.append(out.get_nowait())
            except queue.Empty:
                break
        state_line = getattr(self, "_state_line", None)
        if self.process is not None and callable(state_line):
            line = state_line()
            if line:
                items.append(
                    {
                        "type": "console",
                        "format": "output",
                        "content": line,
                        "state_line": True,
                    }
                )
        if not items or run_token is None:
            return
        orphaned = getattr(self, "_orphaned_output", None)
        if orphaned is not None:
            orphaned.setdefault(run_token, []).extend(items)

    def _take_orphaned_output(self, run_token):
        """Take any queued output preserved for a displaced run."""
        orphaned = getattr(self, "_orphaned_output", None)
        if orphaned is None or run_token is None:
            return []
        lock = getattr(self, "_state_lock", None)
        if lock is None:
            return orphaned.pop(run_token, [])
        with lock:
            return orphaned.pop(run_token, [])

    def _may_have_older_background_output(self):
        """Whether earlier background work can still write to shared pipes."""
        if getattr(self, "process", None) is None:
            return False
        descendants = self._snapshot_descendants()
        if descendants is None or descendants:
            return True
        pending = getattr(self, "_has_pending_pipe_output", None)
        if callable(pending):
            try:
                return bool(pending())
            except Exception:
                return True
        return False

    def _claim_run_ownership(self, run_token):
        """Claim the session unless a live block still owns it."""
        lock = getattr(self, "_state_lock", None)
        if lock is None:
            previous_done = getattr(self, "done", None)
            replaced_completed_run = bool(
                getattr(self, "_active_run", False)
                and getattr(self, "_active_run_token", None) is not run_token
                and previous_done is not None
                and previous_done.is_set()
            )
            if getattr(self, "_stop_failed", False):
                if previous_done is None or not previous_done.is_set():
                    return False
                self._stop_failed = False
                self._active_run = False
                self._active_run_token = None
                self._active_block_baseline = None
            if (
                getattr(self, "_active_run", False)
                and getattr(self, "_active_run_token", None) is not run_token
                and (previous_done is None or not previous_done.is_set())
            ):
                return False
            if replaced_completed_run:
                self._orphan_pending_output(
                    getattr(self, "_active_run_token", None)
                )
            self._active_run_token = run_token
            self._active_run = True
            self._stop_failed = False
            return True
        while True:
            with lock:
                termination = getattr(self, "_termination_event", None)
                if termination is None:
                    previous_done = getattr(self, "done", None)
                    replaced_completed_run = bool(
                        getattr(self, "_active_run", False)
                        and getattr(self, "_active_run_token", None) is not run_token
                        and previous_done is not None
                        and previous_done.is_set()
                    )
                    if getattr(self, "_stop_failed", False):
                        if previous_done is None or not previous_done.is_set():
                            return False
                        self._stop_failed = False
                        self._active_run = False
                        self._active_run_token = None
                        self._active_block_baseline = None
                    if (
                        getattr(self, "_active_run", False)
                        and getattr(self, "_active_run_token", None) is not run_token
                        and (previous_done is None or not previous_done.is_set())
                    ):
                        return False
                    if replaced_completed_run:
                        self._orphan_pending_output(
                            getattr(self, "_active_run_token", None)
                        )
                    self._active_run_token = run_token
                    self._active_run = True
                    self._stop_failed = False
                    return True
            termination.wait()

    def take_rejected_execution(self, run_token=None):
        """Report and clear a refused token so Terminal can restore ownership."""
        with self._state_lock:
            rejected = run_token in self._rejected_execution_tokens
            self._rejected_execution_tokens.discard(run_token)
            return rejected

    def _release_termination_event(self, event):
        if event is None:
            return
        with self._state_lock:
            if self._termination_event is event:
                self._termination_event = None
        event.set()

    def run(
        self,
        code,
        check_in_interval=_CHECK_IN_INTERVAL_UNSET,
        execution_token=None,
    ):
        run_token = object() if execution_token is None else execution_token
        if not self._claim_run_ownership(run_token):
            with self._state_lock:
                self._rejected_execution_tokens.add(run_token)
            yield {
                "type": "console",
                "format": "output",
                "content": (
                    "\nThe previous command could not be stopped or is still "
                    "running and owns this shell session; wait for it to finish, "
                    "stop it, or reset the terminal before running more code.\n"
                ),
            }
            return
        self._preserved_output_possible = self._may_have_older_background_output()
        try:
            yield from self._run(code, check_in_interval)
        except KeyboardInterrupt:
            # The shell is in its own session, so Ctrl+C does not reach it.
            # Stop only while this run still owns the instance so a stale
            # generator cannot interrupt a replacement command.
            if getattr(self, "_active_run_token", None) is run_token:
                self.stop(run_token=run_token)
            raise
        except GeneratorExit:
            # Closing the display generator must stop the active command before
            # the runner clears _active_run (otherwise stop() becomes a no-op).
            # A replacement run owns the instance now, so leave it alone.
            if getattr(self, "_active_run_token", None) is run_token:
                self.stop(run_token=run_token)
            raise
        finally:
            # An old suspended generator must not clear ownership of a newer
            # run, and a failed stop must keep the session reserved.
            lock = getattr(self, "_state_lock", None)
            if lock is None:
                getattr(self, "_orphaned_output", {}).pop(run_token, None)
                if (
                    getattr(self, "_active_run_token", None) is run_token
                    and not getattr(self, "_stop_failed", False)
                ):
                    self._active_run = False
                    self._active_run_token = None
                    self._active_block_baseline = None
            else:
                termination_event = None
                with lock:
                    getattr(self, "_orphaned_output", {}).pop(run_token, None)
                    owns_token = getattr(self, "_active_run_token", None) is run_token
                    if owns_token:
                        termination_event = getattr(self, "_termination_event", None)
                        if termination_event is not None:
                            self._termination_event = None
                        if not getattr(self, "_stop_failed", False):
                            self._active_run = False
                            self._active_run_token = None
                            self._active_block_baseline = None
                if termination_event is not None:
                    termination_event.set()

    def _run(self, code, check_in_interval=_CHECK_IN_INTERVAL_UNSET):
        run_owner = getattr(self, "_active_run_token", None)
        preserved_output_possible = getattr(
            self, "_preserved_output_possible", False
        )
        retry_count = 0
        max_retries = 3

        # Setup
        try:
            if self._process_is_dead() or getattr(self, "_stream_error", None) is not None:
                # A hard exit (node process.exit, ruby syntax error killing
                # irb, os._exit) leaves a Popen object behind. A reader failure
                # leaves a shell nobody is monitoring. Restart instead of
                # writing to a dead pipe or an unmonitored shell and waiting
                # forever for a completion marker.
                self.start_process()
            command_text = code
            code = self.preprocess_code(code)
        except:
            lock = getattr(self, "_state_lock", None)
            if lock is None:
                if getattr(self, "_active_run_token", None) is run_owner:
                    self._active_run = False
                    self._active_run_token = None
                    self._active_block_baseline = None
                    self._stop_failed = False
            else:
                with lock:
                    if getattr(self, "_active_run_token", None) is run_owner:
                        self._active_run = False
                        self._active_run_token = None
                        self._active_block_baseline = None
                        self._stop_failed = False
            yield {
                "type": "console",
                "format": "output",
                "content": traceback.format_exc(),
            }
            return

        # Fresh block, fresh status: a stash left over from a previous block
        # must never appear on this block's state line.
        self._last_exit_status = None
        self._end_marker_seen = False
        block_baseline = None
        output_queue = self.output_queue
        done = self.done

        while retry_count <= max_retries:
            if self.verbose:
                print(f"(after processing) Running processed code:\n{code}\n---")

            block_baseline = self._snapshot_descendants()
            state_lock = getattr(self, "_state_lock", None)
            lost_ownership = False
            wrote = False
            try:
                if state_lock is None:
                    if (
                        run_owner is not None
                        and getattr(self, "_active_run_token", None)
                        is not run_owner
                    ):
                        lost_ownership = True
                    else:
                        self._active_block_baseline = block_baseline
                        done.clear()
                else:
                    with state_lock:
                        if (
                            run_owner is not None
                            and getattr(self, "_active_run_token", None)
                            is not run_owner
                        ):
                            lost_ownership = True
                        else:
                            self._active_block_baseline = block_baseline
                            done.clear()
                # A monitor can fail between start_process() and clearing done.
                # Re-arm done so that failure is not erased and run() does not
                # wait forever for a completion that can never arrive.
                if (
                    not lost_ownership
                    and getattr(self, "_stream_error", None) is not None
                ):
                    done.set()
                # Clearing done while still owning the session stops a successor
                # from claiming it, so the pipe write can stay outside the state
                # lock without reintroducing the ownership race.
                if not lost_ownership:
                    self.write_block_to_stdin(code)
                    wrote = True
            except:
                if retry_count != 0:
                    # For UX, I like to hide this if it happens once. Obviously feels better to not see errors
                    # Most of the time it doesn't matter, but we should figure out why it happens frequently with:
                    # applescript
                    yield {
                        "type": "console",
                        "format": "output",
                        "content": f"{traceback.format_exc()}\nRetrying... ({retry_count}/{max_retries})\nRestarting process.",
                    }

                self.start_process()
                output_queue = self.output_queue
                done = self.done
                code = self._rebind_processed_code(code)

                retry_count += 1
                if retry_count > max_retries:
                    yield {
                        "type": "console",
                        "format": "output",
                        "content": "Maximum retries reached. Could not execute code.",
                    }
                    return
            else:
                if lost_ownership:
                    for chunk in self._take_orphaned_output(run_owner):
                        yield chunk
                    return
                if wrote:
                    break

        # A process that exited is handled by the checks below. A process that
        # stays alive but never prints the marker is the target of the periodic
        # model check-in; the side-channel call runs in a worker thread so
        # output draining never blocks on the network.
        check_in_setting = (
            getattr(self, "check_in_interval", None)
            if check_in_interval is _CHECK_IN_INTERVAL_UNSET
            else check_in_interval
        )
        check_in_interval = check_in.normalize_check_in_interval(check_in_setting)
        interpreter = getattr(self, "interpreter", None)
        if (
            not getattr(self, "check_in_supported", True)
            or interpreter is None
            or getattr(interpreter, "llm", None) is None
        ):
            check_in_interval = 0.0
        started_at = time.monotonic()
        self._last_output_activity = None
        last_output_at = started_at
        last_check_in_at = started_at
        metrics_state = None
        if check_in_interval > 0 and getattr(self.process, "pid", None) is not None:
            try:
                _initial_metrics, metrics_state = check_in.collect_process_tree_metrics(
                    self.process.pid, protected=block_baseline
                )
            except Exception:
                metrics_state = None
        if not isinstance(metrics_state, dict):
            metrics_state = {
                "time": started_at,
                "total_cpu": 0.0,
                "cpu_by_process": {},
            }
        check_in_results = queue.Queue()
        check_in_pending = False
        pending_info = None
        pending_process = None
        pending_requested_at = None
        check_in_number = 0
        check_in_total = 0
        check_in_entries = []
        output_since_check_entries = []
        output_since_check_retained_chars = 0
        output_since_check_chars = 0
        output_redaction_error = None
        check_in_secrets = set()

        def owns_run():
            if run_owner is None:
                return True
            lock = getattr(self, "_state_lock", None)
            if lock is None:
                return getattr(self, "_active_run_token", None) is run_owner
            with lock:
                return getattr(self, "_active_run_token", None) is run_owner

        while True:
            if not owns_run():
                for chunk in self._take_orphaned_output(run_owner):
                    yield chunk
                return
            activity = getattr(self, "_last_output_activity", None)
            if activity is not None and activity > last_output_at:
                last_output_at = activity
            state_lock = getattr(self, "_state_lock", None)
            if state_lock is None:
                try:
                    output = output_queue.get(timeout=0.1)
                except queue.Empty:
                    output = None
                if output is not None and not owns_run():
                    for chunk in self._take_orphaned_output(run_owner):
                        yield chunk
                    return
            else:
                lost_ownership = False
                with state_lock:
                    if not owns_run():
                        lost_ownership = True
                        output = None
                    else:
                        try:
                            output = output_queue.get_nowait()
                        except queue.Empty:
                            output = None
                if lost_ownership:
                    for chunk in self._take_orphaned_output(run_owner):
                        yield chunk
                    return
            if output is not None:
                last_output_at = max(last_output_at, time.monotonic())
                if output.get("type") == "console" and output.get("format") == "output":
                    content = ""
                    if check_in_interval > 0 and not preserved_output_possible:
                        content = self._check_in_visible_output(
                            output.get("content")
                        )
                    if content:
                        # Each output item is one complete logical line, even for
                        # languages whose line_postprocessor strips the newline
                        # (R). Classify this line before applying the tail bound,
                        # and do no capture at all when check-ins are disabled.
                        try:
                            captured, classified_sanitizing = (
                                check_in.redact_check_in_output(
                                    interpreter, content, check_in_secrets
                                )
                            )
                        except Exception as exc:
                            captured = ""
                            classified_sanitizing = False
                            output_redaction_error = type(exc).__name__
                        if captured:
                            if not captured.endswith(("\n", "\r")):
                                captured += "\n"
                            output_since_check_chars += len(captured)
                            output_since_check_entries.append(
                                (captured, classified_sanitizing)
                            )
                            output_since_check_retained_chars += len(captured)
                            while (
                                output_since_check_retained_chars
                                > check_in.MAX_CHECK_IN_OUTPUT_CHARS
                                and output_since_check_entries
                            ):
                                first_text, first_flag = output_since_check_entries[0]
                                overflow = (
                                    output_since_check_retained_chars
                                    - check_in.MAX_CHECK_IN_OUTPUT_CHARS
                                )
                                if len(first_text) <= overflow:
                                    output_since_check_entries.pop(0)
                                    output_since_check_retained_chars -= len(
                                        first_text
                                    )
                                else:
                                    output_since_check_entries[0] = (
                                        first_text[overflow:],
                                        first_flag,
                                    )
                                    output_since_check_retained_chars = (
                                        check_in.MAX_CHECK_IN_OUTPUT_CHARS
                                    )
                yield output
            elif done.is_set() or self._process_is_dead():
                lock = getattr(self, "_state_lock", None)
                if lock is None:
                    if run_owner is None or getattr(
                        self, "_active_run_token", None
                    ) is run_owner:
                        self._stop_failed = False
                else:
                    with lock:
                        if run_owner is None or getattr(
                            self, "_active_run_token", None
                        ) is run_owner:
                            self._stop_failed = False
                # The process can die before printing the end marker (`exit`,
                # a fatal syntax error, a crash). Report what happened, then
                # drop the dead handle so the next run starts a fresh process.
                returncode = self._poll_process()
                if (
                    returncode is None
                    and done.is_set()
                    and not self._end_marker_seen
                    and getattr(self, "_stream_error", None) is None
                    and self.process is not None
                ):
                    # Pipe EOF can arrive just before Windows reports the exit
                    # code from poll(). Give the process a brief moment to be
                    # reaped so the exit diagnostic is not dropped.
                    exit_deadline = time.monotonic() + 2
                    while time.monotonic() < exit_deadline:
                        if self._process_is_dead():
                            returncode = self._poll_process()
                            break
                        time.sleep(0.01)
                if returncode is not None:
                    dead_process = self.process
                    self._stop_stream_threads()
                    readers_finished = self._join_stream_threads()
                    while not output_queue.empty():
                        yield output_queue.get()
                    if not readers_finished:
                        yield {
                            "type": "console",
                            "format": "output",
                            "content": f"\nThe {self.name} process exited while its output "
                            "reader was still running, so some output may be missing.",
                        }
                    if not self._end_marker_seen:
                        yield {
                            "type": "console",
                            "format": "output",
                            "content": f"\nThe {self.name} process exited with code {returncode} "
                            "before the end of this block. Anything after the line that ended it "
                            "did not run, and the next block starts a new process, so state from "
                            "this one (working directory, variables) is gone.",
                        }
                    termination_event = None
                    with self._state_lock:
                        owns_dead_process = (
                            self.process is dead_process
                            and (
                                run_owner is None
                                or getattr(self, "_active_run_token", None) is run_owner
                            )
                        )
                        if (
                            owns_dead_process
                            and getattr(self, "_termination_event", None) is None
                        ):
                            termination_event = threading.Event()
                            self._termination_event = termination_event
                    if owns_dead_process:
                        # Teardown joins the monitor and must not hold
                        # _state_lock: the monitor takes it to flush output.
                        try:
                            self.terminate()
                        finally:
                            with self._state_lock:
                                if self.process is dead_process:
                                    self.process = None
                            if termination_event is not None:
                                self._release_termination_event(termination_event)
                # Try to yank 3 more times from it... maybe there's something in there...
                # (I don't know if this actually helps. Maybe we just need to yank 1 more time)
                for _ in range(3):
                    if not output_queue.empty():
                        yield output_queue.get()
                    time.sleep(0.2)
                break

            if check_in_pending:
                try:
                    result = check_in_results.get_nowait()
                except queue.Empty:
                    result = None
                if result is not None:
                    check_in_pending = False
                    activity = getattr(self, "_last_output_activity", None)
                    if activity is not None and activity > last_output_at:
                        last_output_at = activity
                    # A side-channel decision that arrives after the command
                    # finished must never kill or report on a completed block.
                    if not (done.is_set() or self._process_is_dead()):
                        decision = result.get("decision", "wait")
                        error = result.get("error")
                        next_interval = check_in_interval
                        if error is None and decision == "wait":
                            override = check_in.normalize_check_in_override(result.get("interval"))
                            if override is not None:
                                next_interval = override
                                check_in_interval = override
                        now = time.monotonic()
                        last_check_in_at = now
                        killed = False
                        contained = False
                        terminate_killed_process = False
                        termination_event = None
                        if decision == "kill":
                            # Hold the same lock used by the reader/monitor
                            # completion transitions while checking and
                            # signaling, so a block cannot finish between the
                            # guard and the kill.
                            with self._state_lock:
                                activity = getattr(self, "_last_output_activity", None)
                                if activity is not None and activity > last_output_at:
                                    last_output_at = activity
                                still_same_process = (
                                    pending_process is self.process
                                    and (
                                        run_owner is None
                                        or getattr(self, "_active_run_token", None)
                                        is run_owner
                                    )
                                )
                                still_idle = (
                                    pending_requested_at is not None
                                    and last_output_at <= pending_requested_at
                                    and output_since_check_chars == 0
                                    and output_queue.empty()
                                    and not self._has_pending_pipe_output()
                                )
                                if block_baseline is None:
                                    decision = "wait"
                                    next_interval = check_in_interval
                                    error = (
                                        "kill skipped: could not establish the "
                                        "block process baseline"
                                    )
                                elif self._has_preserved_descendant(block_baseline):
                                    decision = "wait"
                                    next_interval = check_in_interval
                                    error = (
                                        "kill skipped: preserving earlier background "
                                        "jobs would close their output pipes"
                                    )
                                elif (
                                    done.is_set()
                                    or self._process_is_dead()
                                    or not still_same_process
                                    or not still_idle
                                ):
                                    decision = "wait"
                                    next_interval = check_in_interval
                                else:
                                    def _kill_still_safe():
                                        activity = getattr(
                                            self, "_last_output_activity", None
                                        )
                                        if activity is not None and activity > max(
                                            last_output_at, pending_requested_at
                                        ):
                                            return True
                                        return (
                                            done.is_set()
                                            or self._process_is_dead()
                                            or pending_process is not self.process
                                            or (
                                                run_owner is not None
                                                and getattr(
                                                    self, "_active_run_token", None
                                                )
                                                is not run_owner
                                            )
                                            or output_since_check_chars != 0
                                            or not output_queue.empty()
                                            or self._has_pending_pipe_output()
                                        )

                                    contained = self._kill_process_group(
                                        preserve_pids=block_baseline,
                                        abort_if=_kill_still_safe,
                                    )
                                    if contained is None:
                                        decision = "wait"
                                        next_interval = check_in_interval
                                        error = (
                                            "kill skipped: command resumed output "
                                            "before the signal"
                                        )
                                    else:
                                        done.set()
                                        killed = True
                                        terminate_killed_process = True
                                        self._termination_event = threading.Event()
                                        termination_event = self._termination_event
                        if terminate_killed_process:
                            # Finish teardown and capture this command's late
                            # output before yielding. New runs wait for this
                            # event, so a replacement shell cannot be torn down
                            # by the old model decision. Protected earlier jobs
                            # must survive teardown too.
                            self.terminate(preserve_pids=block_baseline)
                        killed_output = []
                        killed_content = None
                        readers_finished = True
                        if killed:
                            self._stop_stream_threads()
                            readers = list(self.stream_threads)
                            join_deadline = time.monotonic() + 2
                            for reader in readers:
                                reader.join(
                                    timeout=max(0.0, join_deadline - time.monotonic())
                                )
                            readers_finished = all(
                                not reader.is_alive() for reader in readers
                            )
                            while True:
                                try:
                                    killed_output.append(output_queue.get_nowait())
                                except queue.Empty:
                                    break
                            if contained and readers_finished:
                                killed_content = (
                                    f"\n[Open Interpreter] Command killed by the model "
                                    f"check-in after {pending_info['elapsed']:.0f}s. "
                                    f"The command and its tracked process tree were terminated "
                                    f"({_tree_kill_description()}). Detached processes that "
                                    f"left that tree before the kill, or children created during "
                                    f"the stop, cannot be confirmed stopped; a retry may overlap "
                                    f"with them. The next command starts a fresh {self.name} "
                                    f"session.\n"
                                )
                            else:
                                reasons = []
                                if not contained:
                                    reasons.append(
                                        f"process-tree cleanup could not be confirmed "
                                        f"({_tree_kill_description()})"
                                    )
                                if not readers_finished:
                                    reasons.append("command output readers did not finish")
                                killed_content = (
                                    f"\n[Open Interpreter] Termination was requested by the "
                                    f"model check-in after {pending_info['elapsed']:.0f}s. "
                                    f"The stop was issued, but "
                                    + "; ".join(reasons)
                                    + f". Some processes or output may remain; the next "
                                    f"command starts a fresh {self.name} session.\n"
                                )
                        if termination_event is not None:
                            self._release_termination_event(termination_event)
                            termination_event = None
                        status = check_in.format_check_in_status(
                            elapsed=pending_info["elapsed"],
                            silent=pending_info["silent"],
                            new_output_chars=pending_info["new_output_chars"],
                            metrics=pending_info["metrics"],
                            decision=decision,
                            next_interval=next_interval,
                            error=error,
                        )
                        yield {
                            "type": "console",
                            "format": "check_in",
                            "content": status,
                        }
                        check_in_entries.append(
                            check_in.format_check_in_log_entry(
                                elapsed=pending_info["elapsed"],
                                silent=pending_info["silent"],
                                new_output_chars=pending_info["new_output_chars"],
                                metrics=pending_info["metrics"],
                                decision=decision,
                                next_interval=next_interval,
                                error=error,
                            )
                        )
                        check_in_total += 1
                        if len(check_in_entries) > check_in.MAX_CHECK_IN_LOG_ENTRIES:
                            check_in_entries.pop(0)
                        if killed:
                            yield from killed_output
                            yield {
                                "type": "console",
                                "format": "output",
                                "content": killed_content,
                            }
                            break

            if (
                check_in_interval > 0
                and not check_in_pending
                and not done.is_set()
                and not self._process_is_dead()
                and owns_run()
            ):
                now = time.monotonic()
                idle_since = max(last_output_at, last_check_in_at)
                if now - idle_since >= check_in_interval:
                    check_in_number += 1
                    snapshot_entries = output_since_check_entries
                    snapshot_output = "".join(
                        text for text, _classified in snapshot_entries
                    )
                    snapshot_chars = output_since_check_chars
                    output_since_check_entries = []
                    output_since_check_retained_chars = 0
                    output_since_check_chars = 0

                    # Incomplete reader-buffered lines are deliberately not
                    # sent to the provider: a later part of the same line can
                    # carry @@@HIDE_TRACEBACK@@@, which Terminal would suppress
                    # from normal output, and an already-sent check-in request
                    # cannot be retracted. Complete lines are captured in
                    # snapshot_output above after the same visibility filter.
                    metrics, metrics_state = check_in.collect_process_tree_metrics(
                        self.process.pid,
                        metrics_state,
                        protected=block_baseline,
                    )
                    pending_info = {
                        "elapsed": now - started_at,
                        "silent": now - last_output_at,
                        "new_output_chars": snapshot_chars,
                        "metrics": metrics,
                        "check_number": check_in_number,
                    }
                    payload = {
                        "command": command_text,
                        "language": self.name,
                        "output_since_last": snapshot_output,
                        "output_since_last_classifications": snapshot_entries,
                        "output_truncated": snapshot_chars > len(snapshot_output),
                        "elapsed": pending_info["elapsed"],
                        "silent": pending_info["silent"],
                        "metrics": metrics,
                        "check_number": check_in_number,
                    }

                    pending_process = self.process
                    pending_requested_at = now
                    if output_redaction_error is not None:
                        check_in_results.put(
                            {
                                "decision": "wait",
                                "interval": None,
                                "error": output_redaction_error,
                            }
                        )
                        output_redaction_error = None
                    else:
                        def _run_check_in(args=payload):
                            check_in_results.put(check_in.request_check_in(interpreter, **args))

                        threading.Thread(target=_run_check_in, daemon=True).start()
                    check_in_pending = True
                    last_check_in_at = now

            if output is None:
                # Queue publication and ownership transfer both take the state
                # lock, so dequeue only while holding it. Wait outside the lock
                # for the next chunk or completion event without dropping a
                # chunk published just before done is set.
                time.sleep(0.01)

        if check_in_entries:
            yield {
                "type": "console",
                "format": "output",
                "content": check_in.format_check_in_log(check_in_entries, check_in_total),
            }

        # Persistent shells report where they are after every command, the way
        # JupyterLanguage reports CWD/variables for Python. Opt-in via the
        # method existing, so languages without tracked state are unaffected.
        state_line = getattr(self, "_state_line", None)
        current_owner = getattr(self, "_active_run_token", None)
        owns_current_session = run_owner is None or current_owner is run_owner
        if not owns_current_session:
            for chunk in self._take_orphaned_output(run_owner):
                yield chunk
            return
        if self.process is not None and callable(state_line):
            line = state_line()
            if line:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": line,
                    "state_line": True,
                }

    def _stop_stream_threads(self):
        """Ask reader threads to stop once the process is known to be gone."""
        pass

    def _join_stream_threads(self):
        """Wait for finite reader threads and report whether all of them finished."""
        for thread in self.stream_threads:
            thread.join(timeout=5)
        return all(not thread.is_alive() for thread in self.stream_threads)

    def _poll_process(self):
        """Return the process exit code, or None while the handle is gone.

        _abort_stream clears self.process when the stdout reader dies, and the
        consumer can reach its liveness check before done is set. Treat a
        cleared handle as "not exited yet"; the queued diagnostic and done
        event finish the turn.
        """
        if self.process is None:
            return None
        poll = getattr(self.process, "poll", None)
        if not callable(poll):
            return None
        try:
            return poll()
        except Exception:
            return None

    def handle_stream_output(self, stream, is_error_stream, output_queue=None, done=None):
        output_queue = self.output_queue if output_queue is None else output_queue
        done = self.done if done is None else done

        def emit_line(line):
            if self.verbose:
                print(f"Received output line:\n{line}\n---")
            self._handle_output_line_locked(
                line, is_error_stream, output_queue, done
            )

        try:
            try:
                fd = stream.fileno()
            except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
                fd = None

            if fd is not None:
                encoding = getattr(stream, "encoding", None) or "utf-8"
                try:
                    decoder = codecs.getincrementaldecoder(encoding)("replace")
                except LookupError:
                    decoder = codecs.getincrementaldecoder("utf-8")("replace")
                if not self.binary_stdio:
                    decoder = io.IncrementalNewlineDecoder(decoder, translate=True)
                fragments = []
                while True:
                    if getattr(stream, "closed", False):
                        break
                    if not self._stream_ready_for_read(fd):
                        continue
                    with self._state_lock:
                        if getattr(stream, "closed", False):
                            break
                        try:
                            data = os.read(fd, 4096)
                        except OSError:
                            data = b""
                        if not data:
                            tail = decoder.decode(b"", final=True)
                            if tail:
                                fragments.append(tail)
                            if fragments:
                                emit_line("".join(fragments))
                            break
                        # Publish activity while still holding the lock bytes
                        # were read under. A check-in kill guard cannot observe
                        # a drained pipe with a stale silent timestamp.
                        self._last_output_activity = time.monotonic()
                        text = decoder.decode(data)
                        if not text:
                            continue
                        if "\n" not in text:
                            fragments.append(text)
                            continue
                        parts = text.split("\n")
                        for line in parts[:-1]:
                            if fragments:
                                fragments.append(line)
                                emit_line("".join(fragments) + "\n")
                                fragments.clear()
                            else:
                                emit_line(line + "\n")
                        if parts[-1]:
                            fragments.append(parts[-1])
            else:
                eof = b"" if self.binary_stdio else ""
                for raw_line in iter(stream.readline, eof):
                    if self.binary_stdio:
                        line = raw_line.decode("utf-8", errors="replace")
                    else:
                        line = raw_line
                    with self._state_lock:
                        emit_line(line)
        except ValueError as e:
            if "operation on closed file" in str(e):
                if self.verbose:
                    print("Stream closed while reading.")
            else:
                self._abort_stream(e, output_queue, done)
        except Exception as e:
            self._abort_stream(e, output_queue, done)
        finally:
            # EOF (process died, see #308) or a reader failure: without this,
            # run() waits forever for a completion marker that cannot arrive.
            with self._state_lock:
                done.set()

    def _handle_output_line(self, line, is_error_stream, output_queue, done):
        """Postprocess one decoded output line and enqueue its chunks.

        Both the per-stream reader threads and Bash's single monitor thread use
        this, so marker parsing and chunk shapes stay in one place.
        """
        with self._state_lock:
            self._handle_output_line_locked(line, is_error_stream, output_queue, done)

    def _handle_output_line_locked(self, line, is_error_stream, output_queue, done):
        if line:
            self._last_output_activity = time.monotonic()
        line = self.line_postprocessor(line)

        if line is None:
            return  # `line = None` is the postprocessor's signal to discard completely

        # Program output is untrusted and can resemble a marker. Each
        # language parses the marker itself, so a bad parse here must
        # not be allowed to kill the reader thread: nothing would drain
        # the pipe and run() would wait for a marker that never comes.
        try:
            active_line = self.detect_active_line(line)
        except ValueError:
            active_line = None

        if active_line:
            # Sometimes there's a little extra on the same line, so be sure to send that out
            line = _ACTIVE_LINE_MARKER_RE.sub("", line)
            active_line_enabled = os.environ.get("INTERPRETER_ACTIVE_LINE_DETECTION", "True").lower() == "true"
            if active_line_enabled:
                output_queue.put(
                    {
                        "type": "console",
                        "format": "active_line",
                        "content": active_line,
                    }
                )
            # The marker is usually printed on a line of its own, so what
            # is left after removing it is just the newline that
            # terminated it. A whitespace-only remainder carries no
            # output and would show up as a stray blank line.
            if line.strip():
                output_queue.put({"type": "console", "format": "output", "content": line})
        elif self.detect_end_of_execution(line):
            # Both markers end the block, so both must be stripped. An
            # error marker that reaches the user verbatim reads as
            # protocol noise rather than the error itself.
            line = _END_OF_EXECUTION_RE.sub("", line)
            line = _EXECUTION_ERROR_RE.sub("", line).strip()
            if line:
                output_queue.put({"type": "console", "format": "output", "content": line})
            self._end_marker_seen = True
            done.set()
        elif is_error_stream and "KeyboardInterrupt" in line:
            output_queue.put(
                {
                    "type": "console",
                    "format": "output",
                    "content": "KeyboardInterrupt",
                }
            )
            time.sleep(0.1)
            done.set()
        else:
            output_queue.put({"type": "console", "format": "output", "content": line})

    def _abort_stream(self, error, output_queue=None, done=None):
        """End the turn after an unexpected reader failure, and report it.

        Without this the reader thread just dies. `done` is then never set --
        it is only set by the end-of-execution marker or the KeyboardInterrupt
        branch, both of which live in this method -- so run()'s consumer loop
        spins on `while True` forever, the turn never ends, and whatever the
        command had already printed stays unread in the pipe.

        The visible symptom is output that vanished, plus a terminal that stops
        responding to Ctrl-C, because the Rich Live display stays up for the
        whole hang. That was reported as "the previous attempt's output got
        swallowed" and mistaken for the model losing interest.

        The failure is surfaced rather than swallowed: a reader that dies quietly
        looks identical to a command that produced no output. Whatever was
        already queued has been yielded by this point, so only the abort itself
        needs reporting.
        """
        output_queue = self.output_queue if output_queue is None else output_queue
        done = self.done if done is None else done
        self._stream_error = error
        with self._state_lock:
            output_queue.put(
                {
                    "type": "console",
                    "format": "output",
                    "content": (f"\n[output stream stopped unexpectedly: {type(error).__name__}: {error}]"),
                }
            )
            # Ends the consumer loop. Set last, so the diagnostic above is already
            # queued and gets drained rather than lost to the teardown.
            done.set()
