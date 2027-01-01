"""Capability checks for custom Computer.run implementations."""

import inspect

SUBMISSION_CALLBACK_ATTRIBUTE = "_oi_supports_submission_callback"


def accepts_explicit_keyword(run, name):
    """Return whether ``run`` explicitly accepts keyword ``name``.

    ``**kwargs`` alone does not tell us whether a wrapper consumes or merely
    ignores the keyword, so compatibility gates require a named parameter or
    an explicit capability marker.
    """
    try:
        parameters = inspect.signature(run).parameters
    except (TypeError, ValueError):
        return None
    parameter = parameters.get(name)
    if parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return False


def supports_submission_callback(run):
    """Return whether ``run`` accepts the private ``_on_submit`` callback."""
    if getattr(run, SUBMISSION_CALLBACK_ATTRIBUTE, False):
        return True
    return accepts_explicit_keyword(run, "_on_submit") is True
