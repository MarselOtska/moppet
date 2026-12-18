"""Upgraded CC0 MPFB2 HD base mesh adapter (subdiv L1 + 67 morphs + 4-layer eyes + 3D lashes/brows)."""

from __future__ import annotations

from pathlib import Path

from moppet.base.manifest import BaseMeshAdapter, DEFAULT_REGISTRY
from moppet.core.blender_runner import run_blender_script
from moppet.core.mesh_io import patch_glb_moppet_materials
from moppet.schema import (
    BaseParams,
    BaseTopologyManifest,
    MoppetMaterialExtras,
    load_json,
)


def default_base_material_extras() -> dict[str, dict]:
    """Default glTF extras.moppet shader descriptors for base character materials."""
    return {
        "skin": MoppetMaterialExtras(
            shader="skin",
            sss_strength=0.38,
            sss_tint=(0.82, 0.34, 0.28),
            micro_normal_scale=0.35,
            micro_normal_tile=26.0,
            sheen_intensity=0.22,
            sheen_roughness=0.68,
        ).model_dump(),
        "cornea": MoppetMaterialExtras(shader="cornea").model_dump(),
        "iris": MoppetMaterialExtras(shader="iris").model_dump(),
        "eye_occlusion": MoppetMaterialExtras(shader="eye_occlusion").model_dump(),
        "tearline": MoppetMaterialExtras(shader="tearline").model_dump(),
        "eyelash": MoppetMaterialExtras(shader="eyelash").model_dump(),
        "eyebrow": MoppetMaterialExtras(shader="eyebrow").model_dump(),
    }


class MPFB2HDAdapter(BaseMeshAdapter):
    """Builds the upgraded CC0 MPFB2 HD base mesh in headless Blender."""

    adapter_id = "mpfb2_hd_v1"

    def build(self, params: BaseParams, out_dir: Path) -> BaseTopologyManifest:
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        cfg = {
            "params": params.model_dump(),
            "out_dir": str(out_dir),
        }
        # MPFB2 requires user extensions (do not pass --factory-startup)
        res = run_blender_script(
            "build_base_hd.py",
            cfg,
            out_dir,
            factory_startup=False,
            timeout_s=360,
        )

        manifest_path = Path(res.payload.get("manifest_path", out_dir / "base_manifest.json"))
        manifest = load_json(BaseTopologyManifest, manifest_path)

        # Rest pose = reference pose = bind pose: the CC0 body is an A-pose (arms ~43 deg out, forearms forward); the reference photographs
        # show relaxed arms. Bake an arms-down rest pose into the rig + every morph target before anything downstream sees the body.
        if getattr(params, "arms_down", True):
            blend_p, glb_p = out_dir / "base_hd.blend", Path(manifest.glb_path)
            if blend_p.exists():
                run_blender_script("pose_arms.py", {"in_blend": str(blend_p), "out_blend": str(blend_p), "out_glb": str(glb_p), "npz_path": str(out_dir / "base_hd_head.npz"), "arm_deg": float(getattr(params, "arm_deg", 20.0)), "fore_deg": float(getattr(params, "fore_deg", 14.0)), "stance_m": getattr(params, "stance_m", None)},
                                   out_dir, factory_startup=False, timeout_s=300)

        # Patch base_hd.glb with standard extras.moppet metadata so Workbench viewer upgrades it immediately
        glb_path = Path(manifest.glb_path)
        if glb_path.exists():
            patch_glb_moppet_materials(glb_path, glb_path, default_base_material_extras())

        return manifest


DEFAULT_REGISTRY.register(MPFB2HDAdapter.adapter_id, MPFB2HDAdapter)
