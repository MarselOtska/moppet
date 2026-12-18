"""Shared pytest configuration."""
from __future__ import annotations

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Skip, rather than fail, a test that reaches code left out of the public release.

    `moppet.hair.scalp_rectified_flow` is a placeholder here: calling anything in it raises
    `WithheldFromPublicRelease`. The class is matched by name so that collecting the suite does
    not import the hair package.
    """
    try:
        return (yield)
    except Exception as exc:
        if type(exc).__name__ == "WithheldFromPublicRelease":
            pytest.skip(str(exc))
        raise
