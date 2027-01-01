"""Capability detection for custom Computer.run implementations."""

import pytest

from interpreter.core.utils.run_capabilities import (
    accepts_explicit_keyword,
    supports_submission_callback,
)


def test_accepts_explicit_keyword_requires_a_named_parameter():
    """A named keyword parameter is accepted while **kwargs alone is not."""

    def explicit(run, _on_submit=None):
        pass

    def forwarding(run, **kwargs):
        pass

    def positional_only(run, _on_submit=None, /):
        pass

    def variadic(run, *_on_submit, **kwargs):
        pass

    def keyword_only(run, *, _on_submit=None):
        pass

    assert accepts_explicit_keyword(explicit, "_on_submit") is True
    assert accepts_explicit_keyword(forwarding, "_on_submit") is False
    assert accepts_explicit_keyword(positional_only, "_on_submit") is False
    assert accepts_explicit_keyword(variadic, "_on_submit") is False
    assert accepts_explicit_keyword(keyword_only, "_on_submit") is True


def test_accepts_explicit_keyword_returns_none_when_signature_is_unavailable(
    monkeypatch,
):
    """Uninspectable callables are reported as unknown rather than supported."""
    monkeypatch.setattr(
        "interpreter.core.utils.run_capabilities.inspect.signature",
        lambda _run: (_ for _ in ()).throw(ValueError("no signature")),
    )
    assert accepts_explicit_keyword(lambda: None, "_on_submit") is None


@pytest.mark.parametrize("marker", [True, 1])
def test_supports_submission_callback_accepts_explicit_marker(marker):
    """A forwarding wrapper can declare support despite accepting **kwargs."""

    def wrapper(run, **kwargs):
        pass

    wrapper._oi_supports_submission_callback = marker
    assert supports_submission_callback(wrapper) is True


def test_supports_submission_callback_requires_declared_support():
    """A bare **kwargs callable is legacy because it may ignore _on_submit."""

    def legacy(run, **kwargs):
        pass

    assert supports_submission_callback(legacy) is False
