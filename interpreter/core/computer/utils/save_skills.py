import threading
from contextlib import contextmanager

_STATE_LOCK = threading.Lock()
_STATE_ATTRIBUTE = "_oi_save_skills_suppression"


@contextmanager
def suppress_save_skills(computer):
    """Temporarily disable save_skills and restore the original once all users exit.

    Skill import and message rendering can overlap on the same computer. A
    plain save/modify/restore pair lets the later finisher restore a stale
    False value, so the suppression is reference-counted per computer.
    """
    with _STATE_LOCK:
        state = getattr(computer, _STATE_ATTRIBUTE, None)
        if not isinstance(state, dict):
            state = {"count": 0, "original": computer.save_skills}
            setattr(computer, _STATE_ATTRIBUTE, state)
        if state["count"] == 0:
            state["original"] = computer.save_skills
            computer.save_skills = False
        state["count"] += 1
    try:
        yield
    finally:
        with _STATE_LOCK:
            state["count"] -= 1
            if state["count"] == 0:
                computer.save_skills = state["original"]
