"""Placeholder for the scalp rectified-flow prior and the Unreal groom Alembic exporter.

The original module is not part of the public release. The project's provenance audit
(`docs/hair_license_provenance.md`, items P1 and P2) found that parts of it closely mirror
third-party code, and that question is not settled. Until it is, every name this module used
to export resolves to a callable that raises `WithheldFromPublicRelease`, so the rest of the
package still imports and callers get a clear message instead of an `ImportError`.

A clean-room replacement is welcome; see "Contributing" in the README.
"""
from __future__ import annotations

from typing import Any


class WithheldFromPublicRelease(NotImplementedError):
    """Raised when code reaches something that was left out of the public release."""


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)

    def _withheld(*args: Any, **kwargs: Any) -> Any:
        raise WithheldFromPublicRelease(
            f"moppet.hair.scalp_rectified_flow.{name} is not included in the public release "
            "(provenance items P1/P2 in docs/hair_license_provenance.md)."
        )

    _withheld.__name__ = name
    _withheld.__qualname__ = name
    return _withheld
