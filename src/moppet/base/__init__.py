"""Pluggable base mesh adapters for moppet."""

from moppet.base.manifest import AdapterRegistry, BaseMeshAdapter, CustomBaseMeshAdapter, DEFAULT_REGISTRY
from moppet.base.mpfb2_hd_adapter import MPFB2HDAdapter
from moppet.base.vitruvian_cc0_adapter import VitruvianCC0Adapter

__all__ = [
    "AdapterRegistry",
    "BaseMeshAdapter",
    "CustomBaseMeshAdapter",
    "DEFAULT_REGISTRY",
    "MPFB2HDAdapter",
    "VitruvianCC0Adapter",
]
