import os
import queue
import re
import select
import subprocess
import threading
import time
import traceback

from ..base_language import BaseLanguage


class SubprocessLanguage(BaseLanguage):
    def __init__(self):
        self.start_cmd = []
        self.process = None
        self.verbose = False
        self.output_queue = queue.Queue()
        self.done = threading.Event()
        # Set by _abort_stream when the reader fails unexpectedly, so the
        # failure can be inspected after the turn rather than only logged.
        self._stream_error = None
        # Kept so run() can wait for them to drain the pipes when the process
        # dies without printing the end-of-execution marker.
        self.stream_threads = []

    def detect_active_line(self, line):
        return None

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

    def terminate(self):
        if self.process:
            self.process.terminate()
            self.process.stdin.close()
            self.process.stdout.close()

    def start_process(self):
        if self.process:
            self.terminate()

        my_env = os.environ.copy()
        my_env["PYTHONIOENCODING"] = "utf-8"
        self.process = subprocess.Popen(
            self.start_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=0,
            universal_newlines=True,
            env=my_env,
            encoding="utf-8",
            errors="replace",
        )
        self.stream_threads = [
            threading.Thread(
                target=self.handle_stream_output,
                args=(self.process.stdout, False),
                daemon=True,
            ),
            threading.Thread(
                target=self.handle_stream_output,
                args=(self.process.stderr, True),
                daemon=True,
            ),
        ]
        for thread in self.stream_threads:
            thread.start()

    def begin_run(self, code, admission):
        """Start a run only while Terminal's launch lock still owns this runtime.

        The initial process dispatch happens before Terminal releases its reset
        lock, so reset either sees and terminates the process or rejects this
        run instead of leaving a stale consumer able to spawn one afterward.
        """
        try:
            code = self.preprocess_code(code)
            if not self.process and not self._dispatch_admitted(
                admission, self.start_process, activate=False
            ):
                return iter(())
        except BaseException:
            return iter((
                {
                    "type": "console",
                    "format": "output",
                    "content": traceback.format_exc(),
                },
            ))
        return self._stream_processed_code(code, admission)

    def run(self, code):
        def lazy_stream():
            yield from self.begin_run(code, None)

        return lazy_stream()

    def _dispatch_admitted(self, admission, callback, *, activate=True):
        if admission is None:
            callback()
            return True
        if activate:
            return admission.dispatch(callback)
        run_if_current = getattr(admission, "run_if_current", None)
        if run_if_current is not None:
            return run_if_current(callback)
        return admission.dispatch(callback)

    def _write_submission(self, code, admission):
        """Write a block without holding the launch lock on a full stdin pipe."""
        stdin = self.process.stdin
        data = code + "\n"
        if admission is None or not hasattr(stdin, "fileno"):
            stdin.write(data)
            stdin.flush()
            return True
        try:
            fd = stdin.fileno()
        except (AttributeError, OSError, ValueError):
            fd = None
        if not isinstance(fd, int) or not hasattr(os, "set_blocking"):
            stdin.write(data)
            stdin.flush()
            return True
        encoding = getattr(stdin, "encoding", None) or "utf-8"
        errors = getattr(stdin, "errors", None) or "replace"
        payload = data.encode(encoding, errors)
        try:
            was_blocking = os.get_blocking(fd)
            os.set_blocking(fd, False)
        except (AttributeError, OSError):
            stdin.write(data)
            stdin.flush()
            return True
        try:
            offset = 0
            while offset < len(payload):
                is_current = getattr(admission, "is_current", None)
                if is_current is not None and not is_current():
                    return False
                try:
                    written = os.write(fd, payload[offset:])
                except BlockingIOError:
                    # Wait briefly for room, but keep checking ownership so a
                    # reset revokes the submission instead of waiting forever.
                    select.select([], [fd], [], 0.05)
                    continue
                except InterruptedError:
                    continue
                if written <= 0:
                    raise OSError("Incomplete stdin write")
                offset += written
            return True
        finally:
            try:
                os.set_blocking(fd, was_blocking)
            except OSError:
                pass

    def _stream_processed_code(self, code, admission):
        # WARNING: Do not add a wall-clock timeout to this method.
        # Long-running shell jobs (btrfs scrub, model downloads, training)
        # are valid use cases that can take hours or days.
        # See PR #144 (closed) and issue #148 for history.

        retry_count = 0
        max_retries = 3

        while retry_count <= max_retries:
            if self.verbose:
                print(f"(after processing) Running processed code:\n{code}\n---")

            try:
                if admission is None:
                    self.done.clear()
                    self.process.stdin.write(code + "\n")
                    self.process.stdin.flush()
                else:
                    # Activation belongs to the submission itself. Keep the run
                    # pending while an idle process starts so a reset can still
                    # revoke this block before it sends input.
                    if not admission.dispatch(lambda: None):
                        return
                    self.done.clear()
                    if not self._write_submission(code, admission):
                        return
                break
            except Exception:
                if retry_count != 0:
                    # For UX, I like to hide this if it happens once. Obviously feels better to not see errors
                    # Most of the time it doesn't matter, but we should figure out why it happens frequently with:
                    # applescript
                    yield {
                        "type": "console",
                        "format": "output",
                        "content": f"{traceback.format_exc()}\nRetrying... ({retry_count}/{max_retries})\nRestarting process.",
                    }

                if not self._dispatch_admitted(
                    admission, self.start_process, activate=False
                ):
                    return

                retry_count += 1
                if retry_count > max_retries:
                    yield {
                        "type": "console",
                        "format": "output",
                        "content": "Maximum retries reached. Could not execute code.",
                    }
                    return

        while True:
            if not self.output_queue.empty():
                yield self.output_queue.get()
            else:
                time.sleep(0.1)
            try:
                output = self.output_queue.get(timeout=0.3)  # Waits for 0.3 seconds
                yield output
            except queue.Empty:
                if self.done.is_set():
                    # Try to yank 3 more times from it... maybe there's something in there...
                    # (I don't know if this actually helps. Maybe we just need to yank 1 more time)
                    for _ in range(3):
                        if not self.output_queue.empty():
                            yield self.output_queue.get()
                        time.sleep(0.2)
                    break

                # The process can die before printing the end marker (`exit`, a
                # fatal syntax error, a crash), so `done` would never be set and
                # this loop would spin forever. This is a liveness check, not a
                # timeout: a live process that takes hours is still waited on.
                #
                # A reader failure can clear the process between the done check
                # above and this poll. The reader has already queued its
                # diagnostic and will set done; loop until it does rather than
                # crashing on a cleared handle.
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
                    if not self.done.is_set():
                        yield {
                            "type": "console",
                            "format": "output",
                            "content": f"\nThe {self.name} process exited with code {returncode} "
                            "before the end of this block. Anything after the line that ended it "
                            "did not run, and the next block starts a new process, so state from "
                            "this one (working directory, variables) is gone.",
                        }
                    # Drop the dead process so the next run() starts a fresh one
                    # instead of writing into a closed pipe.
                    self.terminate()
                    self.process = None
                    break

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
        return self.process.poll()

    def handle_stream_output(self, stream, is_error_stream):
        try:
            for line in iter(stream.readline, ""):
                if self.verbose:
                    print(f"Received output line:\n{line}\n---")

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
                    self.output_queue.put(
                        {
                            "type": "console",
                            "format": "active_line",
                            "content": active_line,
                        }
                    )
                    # Sometimes there's a little extra on the same line, so be sure to send that out
                    line = re.sub(r"##active_line\d+##", "", line)
                    if line:
                        self.output_queue.put(
                            {"type": "console", "format": "output", "content": line}
                        )
                elif self.detect_end_of_execution(line):
                    # Sometimes there's a little extra on the same line, so be sure to send that out
                    line = line.replace("##end_of_execution##", "").strip()
                    if line:
                        self.output_queue.put(
                            {"type": "console", "format": "output", "content": line}
                        )
                    self.done.set()
                elif is_error_stream and "KeyboardInterrupt" in line:
                    self.output_queue.put(
                        {
                            "type": "console",
                            "format": "output",
                            "content": "KeyboardInterrupt",
                        }
                    )
                    time.sleep(0.1)
                    self.done.set()
                else:
                    self.output_queue.put(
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

    def _abort_stream(self, error):
        """End the turn after an unexpected reader failure, and report it.

        Without this the reader thread just dies. ``done`` is then never set --
        it is only set by the end-of-execution marker or the KeyboardInterrupt
        branch, both of which live in this method -- so run()'s consumer loop
        spins on ``while True`` forever, the turn never ends, and whatever the
        command had already printed stays unread in the pipe.

        The visible symptom is output that vanished, plus a terminal that stops
        responding to Ctrl-C, because the Rich Live display stays up for the
        whole hang. Surfacing the failure matters too: a reader that dies
        quietly looks identical to a command that produced no output.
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
        # Discard the process: its stdout reader is gone, so a later run()
        # would write to it and wait forever for a completion marker that can
        # no longer arrive. Clear the handle before terminating so nothing can
        # reuse it if termination is slow or raises.
        process, self.process = self.process, None
        if process is not None:
            try:
                process.terminate()
            except Exception:
                pass

        # Set last, so the diagnostic above is already queued and gets drained
        # rather than lost to the teardown.
        self.done.set()
