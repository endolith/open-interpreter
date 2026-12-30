from contextlib import contextmanager
import threading
import time

from interpreter.core.llm.utils.sanitize_secrets import _redact_secrets, redact_text


def test_redacts_bare_fine_grained_github_token():
    """Bare fine-grained GitHub PATs are redacted without a secret-like variable name."""
    token = f"github_pat_{'A' * 22}_{'b' * 59}"
    text = f"observed {token} in command output"

    redacted = _redact_secrets(text)

    assert token not in redacted
    assert redacted.endswith("observed [REDACTED] in command output")


def test_does_not_redact_invalid_fine_grained_github_token_shape():
    """A malformed fine-grained GitHub token is preserved instead of over-redacted."""
    token = f"github_pat_{'A' * 21}_{'b' * 59}"
    text = f"observed {token} in command output"

    assert _redact_secrets(text) == text


def test_redact_text_serializes_transient_detector_settings(monkeypatch):
    """Concurrent redactions must not overlap detect-secrets' global settings."""
    import detect_secrets.core.scan as scan_mod
    import detect_secrets.settings as settings_mod

    state_lock = threading.Lock()
    active = 0
    max_active = 0

    @contextmanager
    def fake_transient_settings(config):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        try:
            yield None
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(settings_mod, "transient_settings", fake_transient_settings)
    monkeypatch.setattr(scan_mod, "scan_line", lambda line: [])
    barrier = threading.Barrier(2)

    def worker():
        barrier.wait()
        redact_text("no secrets here", announce=False)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert max_active == 1
