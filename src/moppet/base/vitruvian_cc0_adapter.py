"""Pluggable CC0 Vitruvian base mesh adapter (`vitruvian_cc0_v1`).

Loads CC0 Vitruvian assets (`char.blend`, `rigs.blend`, `morphs/L2`, `morphs/L3`,
`weights/mixamo.npz`) directly via headless Blender 5.3 — ZERO GPL CharMorph code.
Kept behind `--base-adapter vitruvian_cc0_v1` so default `mpfb2_hd_v1` is untouched.
"""

from __future__ import annotations

import os
from pathlib import Path

from moppet.base.manifest import BaseMeshAdapter, DEFAULT_REGISTRY
from moppet.base.mpfb2_hd_adapter import default_base_material_extras
from moppet.core.blender_runner import run_blender_script
from moppet.core.mesh_io import patch_glb_moppet_materials
from moppet.schema import BaseParams, BaseTopologyManifest, load_json


def resolve_vitruvian_dir(explicit: str | Path | None = None) -> Path:
    """Locate the cached CC0 Vitruvian asset directory (`moppet/.cache/vitruvian_cc0`)."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("MOPPET_VITRUVIAN_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / ".cache" / "vitruvian_cc0")
    for c in candidates:
        if (c / "char.blend").exists():
            return c.resolve()
    raise FileNotFoundError(
        "CC0 Vitruvian assets not found. Expected char.blend in moppet/.cache/vitruvian_cc0 "
        "or set MOPPET_VITRUVIAN_DIR."
    )


class VitruvianCC0Adapter(BaseMeshAdapter):
    """Builds a clean CC0 Vitruvian HD base character with 67 ARKit/viseme morphs & 56-bone game rig."""

    adapter_id = "vitruvian_cc0_v1"

    def __init__(self, vitruvian_dir: str | Path | None = None, uv_layer: str = "VitruvianUV") -> None:
        self._vitruvian_dir = vitruvian_dir
        self._uv_layer = uv_layer

    def build(self, params: BaseParams, out_dir: Path) -> BaseTopologyManifest:
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        vit_dir = resolve_vitruvian_dir(self._vitruvian_dir)

        cfg = {
            "params": params.model_dump(),
            "vitruvian_dir": str(vit_dir),
            "uv_layer": self._uv_layer,
            "out_dir": str(out_dir),
        }
        res = run_blender_script(
            "build_vitruvian_cc0.py",
            cfg,
            out_dir,
            factory_startup=True,
            timeout_s=360,
        )
        manifest_path = Path(res.payload.get("manifest_path", out_dir / "base_manifest.json"))
        manifest = load_json(BaseTopologyManifest, manifest_path)

        glb_path = Path(manifest.glb_path)
        if glb_path.exists():
            patch_glb_moppet_materials(glb_path, glb_path, default_base_material_extras())

        return manifest


DEFAULT_REGISTRY.register(VitruvianCC0Adapter.adapter_id, VitruvianCC0Adapter)
