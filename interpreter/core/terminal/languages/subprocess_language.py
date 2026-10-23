import os
import queue
import re
import signal
import subprocess
import threading
import time
import traceback

from ..base_language import BaseLanguage

_ACTIVE_LINE_MARKER_RE = re.compile(r"##active_line(\d+)##")
# Block-terminating markers. Both are stripped from the line that carries them so
# neither reaches the user as literal text.
_END_OF_EXECUTION_RE = re.compile(r"##end_of_execution##")
_EXECUTION_ERROR_RE = re.compile(r"##execution_error##")


def _env_seconds(name, default):
    """Read a timeout (in seconds) from the environment. 0 / negative disables it."""
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)
    return value if value > 0 else 0.0


def _tree_kill_description():
    """How _kill_process_group reaches the command's descendants, for the timeout message."""
    if os.name == "posix":
        return "SIGKILL to the process group"
    return "taskkill /T /F on the process tree"


# A command that produces no output for this long is treated as hung and killed.
# This is what stops `sshfs`, `ssh`, `apt` waiting on a prompt, etc. from blocking
# the agent forever. Commands that keep streaming output are never killed by this.
DEFAULT_IDLE_TIMEOUT = 120.0
# Absolute wall-clock cap. Disabled (0) by default so long *productive* builds run
# to completion; the idle timeout is what catches genuine hangs.
DEFAULT_TOTAL_TIMEOUT = 0.0


class SubprocessLanguage(BaseLanguage):
    # Perl REPL uses a custom __OI_END__ block marker; text=True on Windows turns
    # \n into \r\n and the REPL waits forever. Subclasses set True for byte pipes.
    binary_stdio = False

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
        # Kept so run() can wait for them to drain the pipes when the process
        # dies without printing the end-of-execution marker, or after a timeout
        # kill so late output is not left queued for the next command.
        self.stream_threads = []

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

    def _kill_process_group(self):
        """SIGKILL the shell *and every process it spawned*.

        ``Popen.terminate()`` only signals the shell itself, so a child that is
        blocking (sshfs, ssh, a package manager waiting on a prompt) survives and
        keeps the pipes open — which is precisely how a hung command wedged the
        whole interpreter.

        Safety: the process group is only signalled when it is genuinely NOT our
        own. If ``start_new_session`` ever failed, the child would share our group
        and ``killpg`` would kill Open Interpreter itself (and its parent shell).
        In that case fall back to killing just the child.

        Windows has no process groups to signal: ``proc.kill()`` is
        ``TerminateProcess`` on the shell alone, and ``CREATE_NEW_PROCESS_GROUP``
        only scopes Ctrl-Break delivery. ``taskkill /T`` walks the parent-PID
        tree instead, so a hung ssh or installer dies with the shell. If
        taskkill is missing, hangs or fails, fall back to killing just the shell.
        """
        proc = self.process
        if not proc or proc.poll() is not None:
            return
        try:
            if os.name == "posix":
                pgid = os.getpgid(proc.pid)
                if pgid != os.getpgid(0):  # never signal our own group
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    proc.kill()
            else:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=True,
                )
        except (ProcessLookupError, PermissionError, OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except Exception:
                pass

    def stop(self):
        """Halt a running command.

        ``BaseLanguage.stop()`` is a no-op, so before this override Ctrl-C (and
        ``Terminal.stop()``) could not interrupt a running shell command at all.
        """
        self._kill_process_group()
        self.done.set()

    def terminate(self):
        if self.process:
            self._kill_process_group()
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                try:
                    if stream:
                        stream.close()
                except Exception:
                    pass
            try:
                self.process.wait(timeout=5)
            except Exception:
                pass
            self.process = None

    def start_process(self):
        if self.process:
            self.terminate()

        # A new queue/event belongs to the new process. Reader threads from a
        # previous process keep a reference to the old pair, so their late EOF
        # cannot end this run or inject stale output into it.
        self.output_queue = queue.Queue()
        self.done = threading.Event()

        my_env = os.environ.copy()
        my_env["PYTHONIOENCODING"] = "utf-8"
        popen_kwargs = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "bufsize": 0,
            "env": my_env,
        }
        # Give the shell its own session/process group so the whole tree can be
        # killed together on timeout. Without this the child shares our group and
        # killpg() would take down Open Interpreter itself.
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        else:
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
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
        self._end_marker_seen = False
        output_queue, done = self.output_queue, self.done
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

    def run(self, code):
        retry_count = 0
        max_retries = 3

        # Setup
        try:
            code = self.preprocess_code(code)
            if self._process_is_dead():
                # A hard exit (node process.exit, ruby syntax error killing
                # irb, os._exit) leaves a Popen object behind. Restart instead
                # of writing to a dead pipe and waiting for a marker forever.
                self.start_process()
        except:
            yield {
                "type": "console",
                "format": "output",
                "content": traceback.format_exc(),
            }
            return

        # Fresh block, fresh status: a stash left over from a previous block
        # must never appear on this block's state line.
        self._last_exit_status = None

        while retry_count <= max_retries:
            if self.verbose:
                print(f"(after processing) Running processed code:\n{code}\n---")

            self.done.clear()

            try:
                self.write_block_to_stdin(code)
                break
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

                retry_count += 1
                if retry_count > max_retries:
                    yield {
                        "type": "console",
                        "format": "output",
                        "content": "Maximum retries reached. Could not execute code.",
                    }
                    return

        # A process that exited is handled by the checks below. A process that
        # stays alive but never prints the marker (a command blocked on I/O, an
        # unterminated compound) is caught by the idle timeout below (#270).
        # #401 plans the periodic check-in that hands the LLM live runtime
        # evidence (output so far, CPU/IO, elapsed) and lets it choose wait or
        # kill; #270 is the automatic idle-timeout backstop for a hang nobody
        # is around for.
        idle_timeout = _env_seconds("INTERPRETER_COMMAND_IDLE_TIMEOUT", DEFAULT_IDLE_TIMEOUT)
        total_timeout = _env_seconds("INTERPRETER_COMMAND_TIMEOUT", DEFAULT_TOTAL_TIMEOUT)
        started_at = time.time()
        last_output_at = started_at

        def _timed_out():
            """Return a reason string if this command should be killed, else None."""
            now = time.time()
            if idle_timeout and (now - last_output_at) > idle_timeout:
                return (
                    f"produced no output for {idle_timeout:.0f}s",
                    idle_timeout,
                    "INTERPRETER_COMMAND_IDLE_TIMEOUT",
                )
            if total_timeout and (now - started_at) > total_timeout:
                return (
                    f"exceeded the {total_timeout:.0f}s total time limit",
                    total_timeout,
                    "INTERPRETER_COMMAND_TIMEOUT",
                )
            return None

        while True:
            if not self.output_queue.empty():
                yield self.output_queue.get()
                last_output_at = time.time()
            else:
                time.sleep(0.1)
            try:
                output = self.output_queue.get(timeout=0.3)  # Waits for 0.3 seconds
                yield output
                last_output_at = time.time()
            except queue.Empty:
                if self.done.is_set() or self._process_is_dead():
                    # The process can die before printing the end marker (`exit`,
                    # a fatal syntax error, a crash). Report what happened, then
                    # drop the dead handle so the next run starts a fresh process.
                    returncode = self._poll_process()
                    if returncode is not None:
                        readers_finished = self._join_stream_threads()
                        while not self.output_queue.empty():
                            yield self.output_queue.get()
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
                        self.terminate()
                        self.process = None
                    # Try to yank 3 more times from it... maybe there's something in there...
                    # (I don't know if this actually helps. Maybe we just need to yank 1 more time)
                    for _ in range(3):
                        if not self.output_queue.empty():
                            yield self.output_queue.get()
                        time.sleep(0.2)
                    break

            # Check whether this command has hung or run too long. Without this
            # the loop waits forever for an end-of-execution marker that a
            # blocked command (sshfs, ssh, a prompt-waiting installer) will
            # never print. Checked on every pass, not only when the queue came
            # up empty: a command that prints at least every 0.3s (`yes`, a
            # runaway loop, `tail -f`) never comes up empty, so the total cap
            # would never fire for exactly the runaway it exists to stop. A
            # finished command is only being drained here, so it is never
            # killed.
            timed_out = None if self.done.is_set() else _timed_out()
            if timed_out:
                reason, limit, env_var = timed_out
                self._kill_process_group()
                self.done.set()
                # The readers see EOF only once the killed tree has closed the
                # pipes, and what they read then -- often the prompt the
                # command was stuck on, which never got its newline -- would
                # otherwise be queued after this drain and reported as the
                # *next* command's output. Bounded, because a descendant that
                # escaped the kill can hold a pipe open indefinitely.
                join_deadline = time.time() + 2
                for reader in self.stream_threads:
                    reader.join(timeout=max(0.0, join_deadline - time.time()))
                # Drain anything the command managed to emit before the kill.
                while not self.output_queue.empty():
                    yield self.output_queue.get()
                yield {
                    "type": "console",
                    "format": "output",
                    "content": (
                        f"\n[Open Interpreter] Command killed: it {reason}.\n"
                        f"The command and every process it started were terminated "
                        f"({_tree_kill_description()}).\n"
                        f"If this command legitimately needs longer, raise {env_var} "
                        f"(seconds, 0 disables), or run it in the background "
                        f"(e.g. append ' &' or use nohup) so it does not block.\n"
                    ),
                }
                # The shell is dead; reap it and close its pipes, and the next
                # run() will start a fresh one. Skip the state line below: it
                # queries the shell, which no longer exists.
                self.terminate()
                break

        # Persistent shells report where they are after every command, the way
        # JupyterLanguage reports CWD/variables for Python. Opt-in via the
        # method existing, so languages without tracked state are unaffected.
        # Skipped after a timeout kill, when the shell is gone.
        state_line = getattr(self, "_state_line", None)
        if self.process is not None and callable(state_line):
            line = state_line()
            if line:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": line,
                    "state_line": True,
                }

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

    def handle_stream_output(
        self, stream, is_error_stream, output_queue=None, done=None
    ):
        output_queue = self.output_queue if output_queue is None else output_queue
        done = self.done if done is None else done
        try:
            eof = b"" if self.binary_stdio else ""
            for raw_line in iter(stream.readline, eof):
                if self.verbose:
                    print(f"Received output line:\n{raw_line}\n---")

                if self.binary_stdio:
                    line = raw_line.decode("utf-8", errors="replace")
                else:
                    line = raw_line

                line = self.line_postprocessor(line)

                if line is None:
                    continue  # `line = None` is the postprocessor's signal to discard completely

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
                    active_line_enabled = (
                        os.environ.get("INTERPRETER_ACTIVE_LINE_DETECTION", "True").lower()
                        == "true"
                    )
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
                        output_queue.put(
                            {"type": "console", "format": "output", "content": line}
                        )
                elif self.detect_end_of_execution(line):
                    # Both markers end the block, so both must be stripped. An
                    # error marker that reaches the user verbatim reads as
                    # protocol noise rather than the error itself.
                    line = _END_OF_EXECUTION_RE.sub("", line)
                    line = _EXECUTION_ERROR_RE.sub("", line).strip()
                    if line:
                        output_queue.put(
                            {"type": "console", "format": "output", "content": line}
                        )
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
                    output_queue.put(
                        {"type": "console", "format": "output", "content": line}
                    )
        except ValueError as e:
            if "operation on closed file" in str(e):
                if self.verbose:
                    print("Stream closed while reading.")
            else:
                self._abort_stream(e)
        except Exception as e:
            self._abort_stream(e)
        finally:
            # EOF (process died, see #308) or a reader failure: without this,
            # run() waits forever for a completion marker that cannot arrive.
            done.set()

    def _abort_stream(self, error):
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
        self._stream_error = error
        self.output_queue.put(
            {
                "type": "console",
                "format": "output",
                "content": (
                    f"\n[output stream stopped unexpectedly: "
                    f"{type(error).__name__}: {error}]"
                ),
            }
        )
        # Ends the consumer loop. Set last, so the diagnostic above is already
        # queued and gets drained rather than lost to the teardown.
        self.done.set()
