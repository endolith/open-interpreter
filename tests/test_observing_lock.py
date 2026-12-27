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

    def contender():
        waiting.set()
        with lock:
            observed.append((lock._depth, lock._owner == threading.get_ident()))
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
    lock.release()
    assert acquired.wait(2)
    worker.join(2)
    assert observed == [(1, True)]
    assert lock._depth == 0 and lock._owner is None

    with pytest.raises(RuntimeError):
        lock.release()
    assert lock._depth == 0 and lock._owner is None
