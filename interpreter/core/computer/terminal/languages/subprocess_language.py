import contextlib
from collections import deque
import errno
import os
import queue
import re
import select
import subprocess
import threading
import time
import traceback

from ..base_language import BaseLanguage


_WRITER_CLEANUP_TIMEOUT = 0.5


class _EchoedInputCount(int):
    """Echoed-input count tagged with the submission that queued it."""

    def __new__(cls, value, token):
        instance = super().__new__(cls, value)
        instance.token = token
        return instance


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
        # Serialize writers sharing one stdin pipe and its blocking mode.
        self._stdin_write_lock = threading.Lock()
        # Writers that could not be joined after cancellation still own a
        # descriptor to the old pipe. Keep later submissions off that pipe
        # until the writer exits instead of letting them interleave.
        self._unfinished_stdin_writers = []
        self._unfinished_stdin_writers_lock = threading.Lock()
        # A blocking writer can still be inside stdin.write() when a restart
        # terminates the old process. Closing stdin from another thread can
        # wait on the writer on Windows, so track active writers and defer
        # stdin.close until the writer exits.
        self._active_stdin_writer_pipes = []
        self._deferred_stdin_closes = []
        self._stdin_writer_lifecycle_lock = threading.Lock()
        # A reader thread can still own a stream's buffer lock while a
        # descendant keeps the output pipe open. Closing stdout/stderr from
        # terminate() then waits for the descendant, so defer that close until
        # the reader releases the stream.
        self._active_output_reader_streams = []
        self._deferred_output_stream_closes = []
        self._output_stream_lifecycle_lock = threading.Lock()
        # Echoed-input line counts for accepted blocks, oldest first. The
        # reader consumes these in order so a rejected submission cannot
        # replace a running block's filter.
        self._echoed_input_counts = deque()
        self._echoed_input_lock = threading.RLock()
        # Each replacement process gets fresh echo bookkeeping. Reader threads
        # carry their own generation so an old reader cannot consume a new
        # submission's echo count while its pipe drains.
        self._process_generation = 0
        self._reader_local = threading.local()

    def _unfinished_writer_state(self):
        entries = getattr(self, "_unfinished_stdin_writers", None)
        lock = getattr(self, "_unfinished_stdin_writers_lock", None)
        if entries is None or lock is None:
            entries = []
            lock = threading.Lock()
            self._unfinished_stdin_writers = entries
            self._unfinished_stdin_writers_lock = lock
        return entries, lock

    def _register_unfinished_stdin_writer(self, thread, finished, stdin):
        entries, lock = self._unfinished_writer_state()
        with lock:
            entries.append((thread, finished, stdin))

    def _has_unfinished_stdin_writer(self, stdin=None):
        entries, lock = self._unfinished_writer_state()
        with lock:
            live = [
                entry
                for entry in entries
                if not entry[1].is_set() and entry[0].is_alive()
            ]
            entries[:] = live
            if stdin is None:
                return bool(live)
            return any(entry[2] is stdin for entry in live)

    def _stdin_writer_lifecycle_state(self):
        lock = getattr(self, "_stdin_writer_lifecycle_lock", None)
        active = getattr(self, "_active_stdin_writer_pipes", None)
        deferred = getattr(self, "_deferred_stdin_closes", None)
        if lock is None or active is None or deferred is None:
            lock = threading.Lock()
            active = []
            deferred = []
            self._stdin_writer_lifecycle_lock = lock
            self._active_stdin_writer_pipes = active
            self._deferred_stdin_closes = deferred
        return active, deferred, lock

    def _begin_active_stdin_write(self, stdin):
        active, _deferred, lock = self._stdin_writer_lifecycle_state()
        token = object()
        with lock:
            active.append((stdin, token))
        return token

    def _finish_active_stdin_write(self, stdin, token):
        active, deferred, lock = self._stdin_writer_lifecycle_state()
        close_deferred = False
        with lock:
            removed = False
            for index, entry in enumerate(active):
                if entry[0] is stdin and entry[1] is token:
                    del active[index]
                    removed = True
                    break
            if not removed:
                return
            if all(entry[0] is not stdin for entry in active):
                matching = [entry for entry in deferred if entry is stdin]
                if matching:
                    deferred[:] = [
                        entry for entry in deferred if entry is not stdin
                    ]
                    close_deferred = True
        if close_deferred:
            try:
                stdin.close()
            except Exception:
                pass

    def _close_stdin_when_writer_idle(self, stdin):
        if stdin is None:
            return
        active, deferred, lock = self._stdin_writer_lifecycle_state()
        with lock:
            if any(entry[0] is stdin for entry in active):
                if all(entry is not stdin for entry in deferred):
                    deferred.append(stdin)
                return
        stdin.close()

    def _output_stream_lifecycle_state(self):
        lock = getattr(self, "_output_stream_lifecycle_lock", None)
        active = getattr(self, "_active_output_reader_streams", None)
        deferred = getattr(self, "_deferred_output_stream_closes", None)
        if lock is None or active is None or deferred is None:
            lock = threading.Lock()
            active = []
            deferred = []
            self._output_stream_lifecycle_lock = lock
            self._active_output_reader_streams = active
            self._deferred_output_stream_closes = deferred
        return active, deferred, lock

    def _begin_active_output_read(self, stream):
        if stream is None:
            return
        active, _deferred, lock = self._output_stream_lifecycle_state()
        with lock:
            if all(entry is not stream for entry in active):
                active.append(stream)

    def _finish_active_output_read(self, stream):
        if stream is None:
            return
        active, deferred, lock = self._output_stream_lifecycle_state()
        close_deferred = False
        with lock:
            for index, entry in enumerate(active):
                if entry is stream:
                    del active[index]
                    break
            if all(entry is not stream for entry in active):
                matching = [entry for entry in deferred if entry is stream]
                if matching:
                    deferred[:] = [
                        entry for entry in deferred if entry is not stream
                    ]
                    close_deferred = True
        if close_deferred:
            try:
                stream.close()
            except Exception:
                pass

    def _close_output_stream_when_reader_idle(self, stream):
        if stream is None:
            return
        active, deferred, lock = self._output_stream_lifecycle_state()
        with lock:
            if any(entry is stream for entry in active):
                if all(entry is not stream for entry in deferred):
                    deferred.append(stream)
                return
        stream.close()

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

    def prepare_code(self, code):
        """Return processed code and optional echoed-input line count metadata."""
        return self.preprocess_code(code), None

    def echoed_input_line_count(self, processed_code):
        """Return how many processed lines the runtime echoes back, if known."""
        return None

    def _prepare_submission(self, code):
        """Prepare code while preserving whichever preprocessing hook is overridden.

        ``prepare_code`` also carries echo-count metadata for R/Ruby. A subclass
        that overrides only ``preprocess_code`` must still get virtual dispatch,
        so choose the more-derived hook and derive metadata from the processed
        output when possible.
        """
        mro = type(self).__mro__
        preprocess_owner = next(
            cls for cls in mro if "preprocess_code" in cls.__dict__
        )
        prepare_owner = next(cls for cls in mro if "prepare_code" in cls.__dict__)
        if (
            prepare_owner is not SubprocessLanguage
            and mro.index(prepare_owner) <= mro.index(preprocess_owner)
            and "preprocess_code" not in vars(self)
        ):
            return self.prepare_code(code)
        processed = self.preprocess_code(code)
        return processed, self.echoed_input_line_count(processed)

    def _echoed_input_state(self):
        counts = getattr(self, "_echoed_input_counts", None)
        if counts is None:
            counts = self._echoed_input_counts = deque()
        lock = getattr(self, "_echoed_input_lock", None)
        if lock is None:
            lock = self._echoed_input_lock = threading.RLock()
        return counts, lock

    def _queue_echoed_input_lines(self, count, token=None):
        if count:
            counts, lock = self._echoed_input_state()
            with lock:
                if token is None:
                    counts.append(count)
                else:
                    counts.append(_EchoedInputCount(count, token))

    def _remove_last_queued_echoed_input_lines(self, count):
        if not count:
            return
        counts, lock = self._echoed_input_state()
        with lock:
            if counts and counts[-1] == count:
                counts.pop()

    def _remove_echoed_input_record(self, token):
        """Remove exactly the record queued by a specific installation attempt."""
        if token is None:
            return False
        counts, lock = self._echoed_input_state()
        with lock:
            for index in range(len(counts) - 1, -1, -1):
                if getattr(counts[index], "token", None) is token:
                    del counts[index]
                    return True
        return False

    def _clear_echoed_input_lines(self):
        counts, lock = self._echoed_input_state()
        with lock:
            counts.clear()

    def _reader_is_current(self, generation):
        """Return whether a reader belongs to the active process generation."""
        return generation is None or generation == getattr(
            self, "_process_generation", 0
        )

    def _consume_echoed_input_line(self):
        reader_local = getattr(self, "_reader_local", None)
        reader_generation = getattr(reader_local, "generation", None)
        if not self._reader_is_current(reader_generation):
            return False
        counts, lock = self._echoed_input_state()
        with lock:
            while counts:
                count = counts[0]
                if count <= 0:
                    counts.popleft()
                    continue
                count -= 1
                if count <= 0:
                    counts.popleft()
                else:
                    token = getattr(counts[0], "token", None)
                    counts[0] = (
                        _EchoedInputCount(count, token)
                        if token is not None
                        else count
                    )
                return True
        return False

    def terminate(self):
        if self.process:
            self.process.terminate()
        self._clear_echoed_input_lines()
        if self.process:
            # A blocked stdin writer must not make terminate (or a restart
            # holding the terminal launch lock) wait on a Windows pipe close.
            # Defer closing that pipe until the writer thread exits.
            self._close_stdin_when_writer_idle(
                getattr(self.process, "stdin", None)
            )
            # A reader blocked on a descendant-held output pipe owns its
            # buffer lock; close the stream only after that reader returns.
            self._close_output_stream_when_reader_idle(
                getattr(self.process, "stdout", None)
            )

    def start_process(self):
        if self.process:
            self.terminate()

        self._process_generation = getattr(self, "_process_generation", 0) + 1
        self._clear_echoed_input_lines()
        process_generation = self._process_generation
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
                args=(self.process.stdout, False, process_generation),
                daemon=True,
            ),
            threading.Thread(
                target=self.handle_stream_output,
                args=(self.process.stderr, True, process_generation),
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
            with self._admission_context(admission):
                code, echoed_line_count = self._prepare_submission(code)

            def start_if_missing():
                if self.process is None:
                    self.start_process()

            if not self.process and not self._dispatch_admitted(
                admission, start_if_missing, activate=False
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
        return self._stream_processed_code(
            code, admission, echoed_line_count=echoed_line_count
        )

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

    def _restart_process_and_clear_output(self):
        """Restart the process and drop queued output from the replaced one."""
        self.start_process()
        while True:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                break

    def _discard_partially_written_submission(
        self, admission, *, in_flight=False
    ):
        """Restart the runtime when a partial stdin submission is revoked.

        The process already accepted bytes, so cancellation must discard it
        even if conversation replacement cleared the parent's pending token.
        The child's own active-token ownership still authorizes the restart.
        An in-flight blocking writer has not activated its admission yet, so
        it uses runtime ownership directly instead of requiring an active token.
        """
        restart_process = self._restart_process_and_clear_output
        if admission is None:
            restart_process()
            return True
        if in_flight:
            run_if_inflight = getattr(
                admission, "run_if_inflight_submission", None
            )
            if callable(run_if_inflight):
                if run_if_inflight(restart_process):
                    return True
                # The terminal refused the restart because a successor now
                # owns the language slot. The predecessor is detached, but its
                # blocked writer could still send this cancelled submission to
                # the old process after cancellation returns, so stop that
                # process directly before releasing the write lock.
                process = getattr(self, "process", None)
                stop_process = getattr(process, "terminate", None)
                if callable(stop_process):
                    stop_process()
                    wait = getattr(process, "wait", None)
                    if callable(wait):
                        try:
                            wait(timeout=1)
                        except BaseException:
                            pass
                return False
        run_if_active = getattr(admission, "run_if_active", None)
        if run_if_active is not None:
            return run_if_active(restart_process)
        run_if_current = getattr(admission, "run_if_current", None)
        if run_if_current is not None:
            return run_if_current(restart_process)
        dispatch = getattr(admission, "dispatch", None)
        if dispatch is not None:
            return dispatch(restart_process)
        return False

    def _admission_lock(self, admission):
        terminal = getattr(admission, "_terminal", None)
        lock = getattr(terminal, "_run_lock", None)
        return lock if lock is not None else contextlib.nullcontext()

    def _admitted_locked(self, admission, callback):
        """Run callback under the lifecycle lock while admission still owns it.

        Returns (None, None) for legacy test doubles with no ownership check,
        (False, None) when revoked, and (True, callback_result) when admitted.
        """
        has_locked_check = hasattr(admission, "_is_current_locked")
        is_current = getattr(admission, "is_current", None)
        if not has_locked_check and not callable(is_current):
            return None, None
        with self._admission_lock(admission):
            if has_locked_check:
                if not admission._is_current_locked():
                    return False, None
            elif not is_current():
                return False, None
            return True, callback()

    @staticmethod
    def _wait_writable(fd, timeout):
        if os.name == "nt":
            # select() on Windows accepts only sockets, not pipe descriptors.
            time.sleep(timeout)
            return
        poll_factory = getattr(select, "poll", None)
        if poll_factory is not None:
            poller = poll_factory()
            poller.register(fd, getattr(select, "POLLOUT", 1))
            poller.poll(max(1, int(timeout * 1000)))
        else:
            select.select([], [fd], [], timeout)

    def _write_blocking_submission(
        self,
        data,
        admission,
        stdin,
        *,
        clear_done=False,
        on_write_started=None,
        on_write_aborted=None,
    ):
        """Write through a blocking stdin pipe while keeping admission checks.

        Windows Python 3.11 has no ``os.set_blocking`` for anonymous pipes. A
        helper thread keeps a full pipe from holding the lifecycle lock so a
        reset can still terminate the runtime and unblock the writer. The
        worker checks admission and commits the write under a local handoff,
        so revocation before that point prevents any bytes from reaching the
        pipe while revocation after it can still cancel the blocked writer.
        """
        outcome = {}
        finished = threading.Event()
        state_lock = threading.Lock()
        cancel_requested = threading.Event()
        state = {"write_started": False, "discarded": False}
        previous_done = None
        filter_installed = False

        def prepare_write_locked():
            nonlocal previous_done, filter_installed
            if cancel_requested.is_set():
                return False
            if clear_done:
                previous_done = self.done.is_set()
                self.done.clear()
            try:
                if on_write_started is not None:
                    on_write_started()
                    filter_installed = True
            except BaseException:
                if on_write_started is not None:
                    if on_write_aborted is not None:
                        try:
                            on_write_aborted()
                        except BaseException:
                            pass
                    filter_installed = False
                if clear_done and previous_done:
                    self.done.set()
                previous_done = None
                raise
            # Commit the submission while still holding the launch lock. A
            # cancellation observes write_started under the same handoff lock,
            # so it either prevents this write or knows to discard the runtime.
            with state_lock:
                if cancel_requested.is_set():
                    return False
                state["write_started"] = True
            return True

        startup_gate = threading.Event()

        stdin_write_token = None

        def writer():
            startup_gate.wait()
            try:
                admitted, prepared = self._admitted_locked(
                    admission, prepare_write_locked
                )
                if admitted is False or not prepared:
                    outcome["revoked"] = True
                    return
                stdin.write(data)
                outcome["wrote"] = True
                stdin.flush()
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                self._finish_active_stdin_write(stdin, stdin_write_token)
                finished.set()

        def abort_filter_locked():
            nonlocal filter_installed
            if filter_installed and on_write_aborted is not None:
                filter_installed = False
                try:
                    on_write_aborted()
                except BaseException:
                    pass

        def cancel_and_cleanup():
            nonlocal filter_installed
            cleanup_error = None
            with state_lock:
                cancel_requested.set()
                write_started = state["write_started"]
                discarded = state["discarded"]
                if write_started:
                    state["discarded"] = True
            if write_started and not discarded:
                # The process accepted bytes, so discard it even if the
                # admission was revoked. Cleanup failures must reach the
                # caller instead of silently releasing the pipe lock.
                try:
                    self._discard_partially_written_submission(
                        admission, in_flight=True
                    )
                except BaseException as exc:
                    cleanup_error = exc
            # Never release _stdin_write_lock while the daemon writer is still
            # blocked: a later write could otherwise interleave or be sent
            # after the cancelled submission returned. Bound the join and
            # quarantine a writer that outlives it so later submissions fail
            # fast instead of reusing the old pipe.
            if not finished.is_set() and cleanup_error is None:
                try:
                    finished.wait(_WRITER_CLEANUP_TIMEOUT)
                except BaseException as exc:
                    cleanup_error = cleanup_error or exc
            if not finished.is_set():
                self._register_unfinished_stdin_writer(
                    writer_thread, finished, stdin
                )
            abort_filter_locked()
            filter_installed = False
            if clear_done and previous_done and not outcome.get("wrote"):
                self.done.set()
            if cleanup_error is not None:
                raise cleanup_error

        writer_thread = threading.Thread(target=writer, daemon=True)
        stdin_write_token = self._begin_active_stdin_write(stdin)
        try:
            writer_thread.start()
        except BaseException:
            self._finish_active_stdin_write(stdin, stdin_write_token)
            # Thread.start() can raise after creating the worker. Keep the
            # worker behind the gate until cancellation is recorded so an
            # interrupted startup cannot later write the cancelled command.
            with state_lock:
                cancel_requested.set()
            if clear_done and previous_done:
                self.done.set()
            raise
        finally:
            startup_gate.set()

        revoked = False
        try:
            while not finished.wait(0.02):
                admitted, _ = self._admitted_locked(admission, lambda: True)
                if admitted is False:
                    revoked = True
                    break
        except BaseException:
            try:
                cancel_and_cleanup()
            except BaseException:
                pass
            raise

        if revoked:
            cancel_and_cleanup()
            return False

        if outcome.get("revoked"):
            # The worker stayed revoked even if this later check could now
            # succeed. Return False before activating a submission that wrote
            # no bytes.
            cancel_and_cleanup()
            return False

        error = outcome.get("error")
        if error is not None:
            abort_filter_locked()
            if clear_done and previous_done and not outcome.get("wrote"):
                self.done.set()
            raise error

        def activate_write():
            activate_locked = getattr(admission, "_activate_locked", None)
            if activate_locked is not None:
                activate_locked()

        try:
            admitted, _ = self._admitted_locked(admission, activate_write)
        except BaseException:
            try:
                cancel_and_cleanup()
            except BaseException:
                pass
            raise
        if admitted is False:
            cancel_and_cleanup()
            return False
        return True

    def _write_submission(
        self,
        code,
        admission,
        *,
        clear_done=False,
        on_write_started=None,
        on_write_aborted=None,
        write_guard=None,
    ):
        """Write a block without holding the launch lock on a full stdin pipe."""
        data = code + "\n"
        if self._has_unfinished_stdin_writer(getattr(self.process, "stdin", None)):
            return False
        if admission is None:
            if clear_done:
                self.done.clear()
            self.process.stdin.write(data)
            self.process.stdin.flush()
            return True
        write_lock = getattr(self, "_stdin_write_lock", None)
        if write_lock is None:
            write_lock = threading.Lock()
            self._stdin_write_lock = write_lock
        while not write_lock.acquire(timeout=0.05):
            if self._has_unfinished_stdin_writer(
                getattr(self.process, "stdin", None)
            ):
                return False
            admitted, _ = self._admitted_locked(admission, lambda: True)
            if admitted is False:
                return False
        try:
            if self._has_unfinished_stdin_writer(
                getattr(self.process, "stdin", None)
            ):
                return False
            holder = {}
            owned_fd = None
            was_blocking = None

            def acquire_writer_handle():
                stdin = getattr(self.process, "stdin", None)
                holder["stdin"] = stdin
                if stdin is None or not hasattr(stdin, "fileno"):
                    return
                if not hasattr(os, "set_blocking"):
                    return
                try:
                    fd = stdin.fileno()
                except ValueError as exc:
                    # A closed pipe needs a new process. Let the caller retry.
                    raise OSError("stdin is closed") from exc
                except (AttributeError, OSError):
                    return
                if not isinstance(fd, int):
                    return
                try:
                    # Pin the pipe with our own descriptor under the lifecycle
                    # lock, so reset cannot close/reuse the integer we write to.
                    pinned_fd = os.dup(fd)
                    holder["fd"] = pinned_fd
                except OSError:
                    return

            try:
                admitted, _ = self._admitted_locked(admission, acquire_writer_handle)
                if admitted is False:
                    return False
                stdin = holder.get("stdin", getattr(self.process, "stdin", None))
                if stdin is None:
                    raise OSError("stdin is not available")

                def buffered_submission():
                    # Reachable only for legacy admissions without ownership
                    # checks. A revocable launch must keep its pinned descriptor:
                    # buffered stdin.write() would release the lifecycle lock
                    # before writing, letting revocation race accepted bytes.
                    if clear_done:
                        self.done.clear()
                    installed_filter = False
                    try:
                        if on_write_started is not None:
                            try:
                                on_write_started()
                            except BaseException:
                                if on_write_aborted is not None:
                                    on_write_aborted()
                                raise
                            installed_filter = True
                        stdin.write(data)
                    except BaseException:
                        if installed_filter and on_write_aborted is not None:
                            on_write_aborted()
                        raise
                    stdin.flush()
                    return True

                if admitted is None:
                    # Legacy admission doubles may expose only dispatch().
                    dispatch = getattr(admission, "dispatch", None)
                    if callable(dispatch):
                        return dispatch(buffered_submission)
                    if callable(getattr(admission, "is_current", None)):
                        if not admission.is_current():
                            return False
                        return buffered_submission()
                    return buffered_submission()

                owned_fd = holder.get("fd")
                if owned_fd is None:
                    if os.name == "nt" and not hasattr(os, "set_blocking"):
                        # Windows Python 3.11 lacks nonblocking anonymous
                        # pipes; keep writes admission-checked and cancellable
                        # through a worker thread instead of refusing them.
                        return self._write_blocking_submission(
                            data,
                            admission,
                            stdin,
                            clear_done=clear_done,
                            on_write_started=on_write_started,
                            on_write_aborted=on_write_aborted,
                        )
                    # Admission was checked under the lifecycle lock, but the
                    # buffered fallback would run after releasing it. Fail the
                    # launch instead of writing bytes a revocation cannot undo.
                    return False
                try:
                    was_blocking = os.get_blocking(owned_fd)
                    os.set_blocking(owned_fd, False)
                except (AttributeError, OSError):
                    return False

                encoding = getattr(stdin, "encoding", None) or "utf-8"
                errors = getattr(stdin, "errors", None) or "replace"
                payload = memoryview(data.encode(encoding, errors))
                offset = 0
                filter_installed = False
                possible_acceptance = False
                activation_completed = False

                def write_once():
                    nonlocal offset, filter_installed, possible_acceptance
                    nonlocal activation_completed
                    guard = (
                        write_guard
                        if offset == 0 and write_guard is not None
                        else contextlib.nullcontext()
                    )
                    with guard:
                        previous_done = None
                        if offset == 0 and clear_done:
                            previous_done = self.done.is_set()
                            self.done.clear()
                        installed_now = False
                        if (
                            not filter_installed
                            and offset == 0
                            and on_write_started is not None
                        ):
                            try:
                                on_write_started()
                            except BaseException:
                                if on_write_aborted is not None:
                                    on_write_aborted()
                                filter_installed = False
                                if offset == 0 and clear_done and previous_done:
                                    self.done.set()
                                raise
                            installed_now = True
                            filter_installed = True
                        # A signal can arrive after the kernel accepted bytes
                        # but before the count below records them. Track that
                        # uncertain window so cleanup still restarts the input.
                        possible_acceptance = True
                        try:
                            written = os.write(owned_fd, payload[offset:])
                        except OSError as exc:
                            # A failed write syscall transfers no bytes.
                            possible_acceptance = False
                            if installed_now and on_write_aborted is not None:
                                on_write_aborted()
                                installed_now = False
                                filter_installed = False
                            if os.name == "nt" and exc.errno in (
                                errno.EAGAIN,
                                errno.EWOULDBLOCK,
                                errno.EINVAL,
                                errno.ENOSPC,
                            ):
                                # Windows reports a full nonblocking pipe with
                                # EINVAL/ENOSPC or no Win32 error instead of EAGAIN.
                                written = 0
                            else:
                                if offset == 0 and clear_done and previous_done:
                                    self.done.set()
                                raise
                        except BaseException:
                            if installed_now and on_write_aborted is not None:
                                on_write_aborted()
                                installed_now = False
                                filter_installed = False
                            if offset == 0 and clear_done and previous_done:
                                self.done.set()
                            raise
                        if written == 0 and os.name == "nt":
                            possible_acceptance = False
                            if installed_now and on_write_aborted is not None:
                                on_write_aborted()
                                installed_now = False
                                filter_installed = False
                            # A full Windows pipe can report zero bytes without an
                            # exception. Treat it like EAGAIN so the caller waits
                            # outside the lifecycle lock and retries.
                            if offset == 0 and clear_done and previous_done:
                                self.done.set()
                            raise BlockingIOError(
                                errno.EAGAIN, "stdin pipe is full"
                            )
                        if written <= 0:
                            possible_acceptance = False
                            if installed_now and on_write_aborted is not None:
                                on_write_aborted()
                                installed_now = False
                                filter_installed = False
                            if offset == 0 and clear_done and previous_done:
                                self.done.set()
                            raise OSError("Incomplete stdin write")
                        if offset == 0:
                            # Record acceptance before activation so Ctrl-C in
                            # either step still discards the partially written run.
                            offset += written
                            # The pipe accepted bytes: this submission is now
                            # active and owns cancellation of the new command.
                            activate_locked = getattr(
                                admission, "_activate_locked", None
                            )
                            if activate_locked is not None:
                                activate_locked()
                            activation_completed = True
                        else:
                            offset += written
                        return written

                try:
                    while offset < len(payload):
                        try:
                            admitted, _accepted = self._admitted_locked(
                                admission, write_once
                            )
                        except BlockingIOError:
                            # Wait outside the lifecycle lock, then recheck
                            # ownership before attempting another write.
                            self._wait_writable(owned_fd, 0.05)
                            continue
                        except InterruptedError:
                            continue
                        if not admitted:
                            if offset > 0:
                                try:
                                    self._discard_partially_written_submission(
                                        admission
                                    )
                                except BaseException:
                                    # The revoked submission still must not
                                    # leave a partially typed command on stdin.
                                    pass
                            return False
                except KeyboardInterrupt:
                    if offset > 0 or possible_acceptance:
                        # Ctrl-C after bytes may have reached the pipe leaves the
                        # command partially typed on stdin. Before activation the
                        # active-token check cannot authorize cleanup, so use the
                        # owner-checked in-flight path until activation completes.
                        try:
                            self._discard_partially_written_submission(
                                admission, in_flight=not activation_completed
                            )
                        except BaseException:
                            # Cleanup must not replace the original interrupt or
                            # let the outer retry loop resubmit cancelled code.
                            pass
                    raise
                return True
            finally:
                fd_to_close = (
                    owned_fd if owned_fd is not None else holder.get("fd")
                )
                if fd_to_close is not None:
                    if was_blocking is not None:
                        try:
                            os.set_blocking(fd_to_close, was_blocking)
                        except OSError:
                            pass
                    try:
                        os.close(fd_to_close)
                    except OSError:
                        pass
        finally:
            write_lock.release()

    def _stream_processed_code(
        self, code, admission, *, echoed_line_count=None
    ):
        # WARNING: Do not add a wall-clock timeout to this method.
        # Long-running shell jobs (btrfs scrub, model downloads, training)
        # are valid use cases that can take hours or days.
        # See PR #144 (closed) and issue #148 for history.

        retry_count = 0
        max_retries = 3

        while retry_count <= max_retries:
            if self.verbose:
                print(f"(after processing) Running processed code:\n{code}\n---")

            echo_token = object()

            def install_echo_filter():
                self._queue_echoed_input_lines(echoed_line_count, token=echo_token)

            def revert_echo_filter():
                self._remove_echoed_input_record(echo_token)

            try:
                if admission is None:
                    self.done.clear()
                    install_echo_filter()
                    try:
                        self.process.stdin.write(code + "\n")
                        self.process.stdin.flush()
                    except BaseException:
                        revert_echo_filter()
                        raise
                else:
                    # Activation belongs to the first accepted bytes, not to
                    # starting an idle process or announcing a blocked write.
                    if not self._write_submission(
                        code,
                        admission,
                        clear_done=True,
                        on_write_started=(
                            install_echo_filter if echoed_line_count else None
                        ),
                        on_write_aborted=(
                            revert_echo_filter if echoed_line_count else None
                        ),
                        write_guard=(
                            self._echoed_input_state()[1]
                            if echoed_line_count
                            else None
                        ),
                    ):
                        is_current = getattr(admission, "is_current", None)
                        if callable(is_current) and is_current():
                            yield {
                                "type": "console",
                                "format": "output",
                                "content": (
                                    "Could not submit code: stdin could not be "
                                    "prepared for a cancellable write."
                                ),
                            }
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

    def handle_stream_output(self, stream, is_error_stream, generation=None):
        self._begin_active_output_read(stream)
        reader_local = getattr(self, "_reader_local", None)
        if reader_local is not None and generation is not None:
            reader_local.generation = generation
        try:
            for line in iter(stream.readline, ""):
                if not self._reader_is_current(generation):
                    # A replacement reader owns the current process. Retired
                    # readers must not publish output, consume echo counts, or
                    # finish the successor's turn with stale markers.
                    return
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
            elif self._reader_is_current(generation):
                self._abort_stream(e)
        except Exception as e:
            if self._reader_is_current(generation):
                self._abort_stream(e)
        finally:
            self._finish_active_output_read(stream)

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
