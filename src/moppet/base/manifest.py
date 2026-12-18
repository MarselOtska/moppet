"""Pluggable base mesh adapter contract and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

from moppet.schema import BaseParams, BaseTopologyManifest, load_json


class BaseMeshAdapter(ABC):
    """Abstract interface for any pluggable base character mesh (MPFB2 HD, custom CC5-density mesh, etc.)."""

    adapter_id: str

    @abstractmethod
    def build(self, params: BaseParams, out_dir: Path) -> BaseTopologyManifest:
        """Build or stage the rigged, morph-ready HD base mesh and write BaseTopologyManifest."""


class CustomBaseMeshAdapter(BaseMeshAdapter):
    """Drop-in adapter for any custom HD base mesh supplying a pre-authored BaseTopologyManifest JSON."""

    adapter_id = "custom_hd"

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)

    def build(self, params: BaseParams, out_dir: Path) -> BaseTopologyManifest:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Custom base manifest not found: {self.manifest_path}")
        manifest = load_json(BaseTopologyManifest, self.manifest_path)
        for req_path in (manifest.head_npz_path, manifest.glb_path):
            if not Path(req_path).exists():
                raise FileNotFoundError(
                    f"Custom base asset referenced by {self.manifest_path} missing: {req_path}"
                )
        return manifest


class AdapterRegistry:
    """Registry of available base mesh adapters."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], BaseMeshAdapter]] = {}

    def register(self, adapter_id: str, factory: Callable[[], BaseMeshAdapter]) -> None:
        self._factories[adapter_id] = factory

    def list_adapters(self) -> list[str]:
        return sorted(self._factories.keys())

    def create(self, adapter_id: str) -> BaseMeshAdapter:
        if adapter_id in self._factories:
            return self._factories[adapter_id]()
        # Allow passing a direct path to a custom BaseTopologyManifest JSON
        p = Path(adapter_id)
        if p.exists() and p.suffix.lower() == ".json":
            return CustomBaseMeshAdapter(p)
        raise KeyError(
            f"Unknown base adapter '{adapter_id}'. Available: {self.list_adapters()} or path to manifest .json"
        )


DEFAULT_REGISTRY = AdapterRegistry()
