import threading

import pytest

from tests.helpers import ObservingRLock


def test_observing_lock_release_keeps_ownership_metadata_consistent():
    """Release updates depth/owner before waking a waiter and rejects bad releases."""
    lock = ObservingRLock()
    owner = threading.get_ident()
    waiting = threading.Event()
    acquired = threading.Event()
    observed = []

    class GatedReleaseLock:
        def __init__(self):
            self._inner = threading.RLock()
            self.contender_recorded = threading.Event()
            self.gate_release = False

        def acquire(self, *args, **kwargs):
            return self._inner.acquire(*args, **kwargs)

        def release(self):
            self._inner.release()
            if self.gate_release:
                self.gate_release = False
                assert self.contender_recorded.wait(2)

    gated = GatedReleaseLock()
    lock._lock = gated

    def contender():
        waiting.set()
        with lock:
            observed.append((lock._depth, lock._owner == threading.get_ident()))
            gated.contender_recorded.set()
            acquired.set()

    assert lock.acquire()
    assert lock._depth == 1 and lock._owner == owner
    assert lock.acquire()
    assert lock._depth == 2 and lock._owner == owner
    lock.release()
    assert lock._depth == 1 and lock._owner == owner
    worker = threading.Thread(target=contender)
    worker.start()
    assert waiting.wait(2)
    # Hold the underlying release until the contender records what ownership
    # state it acquired, so a post-release bookkeeping update cannot hide.
    gated.gate_release = True
    lock.release()
    assert acquired.wait(2)
    worker.join(2)
    assert observed == [(1, True)]
    assert lock._depth == 0 and lock._owner is None

    with pytest.raises(RuntimeError):
        lock.release()
    assert lock._depth == 0 and lock._owner is None
