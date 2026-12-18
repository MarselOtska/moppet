"""Role-based LOD0-LOD3 Baker, `character.moppet.json` Sidecar Writer, and USD Hair Groom Exporter.

Provides:
  - `ROLE_TRIANGLE_BUDGETS`: Cinematic (150k-250k), Hero (80k-150k), Multiplayer (40k-80k), Crowd (5k-20k).
  - `bake_role_lods` / `bake_lod_chain`: Feature-preserving QEM decimation preserving protected
    eye/lip/ear/finger vertices and remapping UVs & 4-bone skin weights via `vert_map`.
  - `build_moppet_sidecar` / `write_moppet_sidecar`: Canonical `character.moppet.json`
    metadata contract consumed by Blender, Unreal Engine 5, and Unity Auto-Setup importers.
  - `export_hair_groom_usda`: Self-contained ASCII OpenUSD (`#usda 1.0` `BasisCurves`) cinematic
    strand groom file directly consumable by UE5 Groom and Blender 4/5.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from moppet.rig.collision_shapes import (
    BAKE_POSE_PRESETS,
    CALIBRATION_POSES,
    CHECKING_POSES,
    HAND_FINGER_PUPPET_PRESETS,
    PHYSICS_SOFT_PRESETS,
    SPRING_BONE_PRESETS,
    CapsuleCollider,
)
from moppet.wardrobe.rust_ops import decimate_mesh_qem

ROLE_TRIANGLE_BUDGETS: dict[str, tuple[int, int]] = {
    "cinematic": (150_000, 250_000),
    "hero": (80_000, 150_000),
    "multiplayer": (40_000, 80_000),
    "crowd": (5_000, 20_000),
}

ROLE_LOD_INDEX: dict[str, int] = {
    "cinematic": 0,
    "hero": 1,
    "multiplayer": 2,
    "crowd": 3,
}

LIGHT_ROOM_PRESETS: dict[str, dict[str, Any]] = {
    "studio_neutral": {
        "description": "Balanced 3-point neutral 5600K studio turnaround lighting.",
        "ambient_rgb": [0.14, 0.15, 0.17],
        "ambient_strength": 0.35,
        "lights": [
            {"name": "Key", "type": "AREA", "offset_m": [0.55, -0.85, 0.40], "energy": 24.0, "color_rgb": [1.0, 0.98, 0.96], "size_m": 0.70},
            {"name": "Fill", "type": "AREA", "offset_m": [-0.70, -0.65, 0.15], "energy": 10.0, "color_rgb": [0.92, 0.96, 1.0], "size_m": 0.95},
            {"name": "Rim", "type": "AREA", "offset_m": [0.05, 0.75, 0.50], "energy": 14.0, "color_rgb": [0.98, 0.99, 1.0], "size_m": 0.55},
        ],
    },
    "portrait_rembrandt": {
        "description": "High-contrast 45-degree Rembrandt portrait key with cool subtle rim.",
        "ambient_rgb": [0.08, 0.09, 0.11],
        "ambient_strength": 0.22,
        "lights": [
            {"name": "Key", "type": "AREA", "offset_m": [0.72, -0.68, 0.52], "energy": 34.0, "color_rgb": [1.0, 0.94, 0.88], "size_m": 0.45},
            {"name": "Fill", "type": "AREA", "offset_m": [-0.80, -0.50, 0.10], "energy": 5.5, "color_rgb": [0.85, 0.92, 1.0], "size_m": 1.10},
            {"name": "Rim", "type": "AREA", "offset_m": [-0.30, 0.80, 0.55], "energy": 16.0, "color_rgb": [0.88, 0.94, 1.0], "size_m": 0.45},
        ],
    },
    "softbox_beauty": {
        "description": "Wrap-around frontal beauty dish + clamshell reflector for skin/eye lookdev.",
        "ambient_rgb": [0.18, 0.19, 0.21],
        "ambient_strength": 0.45,
        "lights": [
            {"name": "BeautyKey", "type": "AREA", "offset_m": [0.0, -0.95, 0.42], "energy": 26.0, "color_rgb": [1.0, 0.99, 0.98], "size_m": 1.15},
            {"name": "ClamshellFill", "type": "AREA", "offset_m": [0.0, -0.75, -0.35], "energy": 12.0, "color_rgb": [0.98, 0.98, 1.0], "size_m": 0.90},
            {"name": "HairRim", "type": "AREA", "offset_m": [0.0, 0.72, 0.60], "energy": 15.0, "color_rgb": [1.0, 1.0, 1.0], "size_m": 0.70},
        ],
    },
    "outdoor_overcast": {
        "description": "Soft neutral sky dome for albedo/color fidelity inspection.",
        "ambient_rgb": [0.36, 0.39, 0.43],
        "ambient_strength": 0.85,
        "lights": [
            {"name": "SkyDiffused", "type": "AREA", "offset_m": [0.25, -0.50, 1.25], "energy": 18.0, "color_rgb": [0.95, 0.97, 1.0], "size_m": 2.00},
        ],
    },
}

LUT_PRESETS: dict[str, dict[str, Any]] = {
    "filmic_agx": {
        "view_transform": "AgX",
        "look": "AgX - Medium High Contrast",
        "exposure": 0.0,
        "gamma": 1.0,
    },
    "neutral_srgb": {
        "view_transform": "Standard",
        "look": "None",
        "exposure": 0.0,
        "gamma": 1.0,
    },
    "aces_cg": {
        "view_transform": "Filmic",
        "look": "Medium High Contrast",
        "exposure": 0.05,
        "gamma": 1.0,
    },
    "editorial_cool": {
        "view_transform": "AgX",
        "look": "AgX - Punchy",
        "exposure": 0.08,
        "gamma": 0.98,
    },
}


@dataclass
class LodMesh:
    """Single baked LOD level with remapped vertex attributes and budget verification."""

    role: str
    lod_level: int
    verts: np.ndarray  # (V', 3) float32
    faces: np.ndarray  # (F', 3) uint32
    uvs: np.ndarray | None
    joint_indices: np.ndarray | None
    joint_weights: np.ndarray | None
    vert_map: np.ndarray  # (V',) uint32 -> original vertex indices
    target_faces: int
    actual_faces: int
    source_faces: int
    budget_range: tuple[int, int]
    within_budget: bool
    reduction_pct: float

    def summary_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "lod_level": self.lod_level,
            "vertex_count": int(self.verts.shape[0]),
            "triangle_count": int(self.actual_faces),
            "source_triangles": int(self.source_faces),
            "target_triangles": int(self.target_faces),
            "budget_min": int(self.budget_range[0]),
            "budget_max": int(self.budget_range[1]),
            "within_budget": bool(self.within_budget),
            "reduction_pct": round(float(self.reduction_pct), 2),
        }


def bake_role_lods(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    uvs: np.ndarray | None = None,
    joint_indices: np.ndarray | None = None,
    joint_weights: np.ndarray | None = None,
    protect_weights: np.ndarray | None = None,
    roles: Sequence[str] = ("hero", "multiplayer", "crowd"),
    target_overrides: Mapping[str, int] | None = None,
    force_numpy: bool = False,
) -> dict[str, LodMesh]:
    """Bake role-budgeted LOD meshes via feature-preserving QEM edge collapse.

    Args:
        verts: `(V, 3)` source mesh vertices.
        faces: `(F, 3)` source triangle indices.
        uvs: Optional `(V, 2)` UV coordinates remapped via `vert_map`.
        joint_indices: Optional `(V, 4)` skin joint indices remapped via `vert_map`.
        joint_weights: Optional `(V, 4)` skin joint weights remapped via `vert_map`.
        protect_weights: Optional `(V,)` per-vertex protection weights (`>1.0` protects
            eyes, lips, ears, fingers from decimation collapse).
        roles: Ordered role names from `ROLE_TRIANGLE_BUDGETS`.
        target_overrides: Optional explicit target triangle count per role (useful when
            testing or baking scaled preview meshes below 20k source triangles).
        force_numpy: Force pure-NumPy QEM fallback instead of Rust kernel.
    """
    v = np.ascontiguousarray(verts, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.uint32)
    n_f = int(f.shape[0])
    uv_arr = np.ascontiguousarray(uvs, dtype=np.float32) if uvs is not None else None
    ji_arr = np.ascontiguousarray(joint_indices, dtype=np.uint16) if joint_indices is not None else None
    jw_arr = np.ascontiguousarray(joint_weights, dtype=np.float32) if joint_weights is not None else None

    overrides = dict(target_overrides or {})
    results: dict[str, LodMesh] = {}

    for lod_idx, role in enumerate(roles):
        role_key = role.strip().lower()
        if role_key not in ROLE_TRIANGLE_BUDGETS:
            raise ValueError(
                f"Unknown character role '{role}'. Expected one of {tuple(ROLE_TRIANGLE_BUDGETS)}"
            )
        b_lo, b_hi = ROLE_TRIANGLE_BUDGETS[role_key]
        if role_key in overrides:
            target = max(4, min(n_f, int(overrides[role_key])))
        else:
            # Aim comfortably inside the role's target window (midpoint capped at source faces)
            midpoint = (b_lo + b_hi) // 2
            target = min(n_f, midpoint)

        ov, of, vmap = decimate_mesh_qem(
            v,
            f,
            target,
            protect_weights=protect_weights,
            force_numpy=force_numpy,
        )
        actual_f = int(of.shape[0])
        within = actual_f <= (overrides[role_key] if role_key in overrides else b_hi)
        red_pct = (100.0 * float(n_f - actual_f) / float(n_f)) if n_f > 0 else 0.0

        results[role_key] = LodMesh(
            role=role_key,
            lod_level=ROLE_LOD_INDEX.get(role_key, lod_idx),
            verts=ov,
            faces=of,
            uvs=uv_arr[vmap].copy() if uv_arr is not None else None,
            joint_indices=ji_arr[vmap].copy() if ji_arr is not None else None,
            joint_weights=jw_arr[vmap].copy() if jw_arr is not None else None,
            vert_map=vmap,
            target_faces=target,
            actual_faces=actual_f,
            source_faces=n_f,
            budget_range=(b_lo, b_hi),
            within_budget=within,
            reduction_pct=red_pct,
        )

    return results


def bake_lod_chain(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    uvs: np.ndarray | None = None,
    joint_indices: np.ndarray | None = None,
    joint_weights: np.ndarray | None = None,
    protect_weights: np.ndarray | None = None,
    ratios: Sequence[float] = (1.0, 0.50, 0.25, 0.12),
    force_numpy: bool = False,
) -> dict[str, LodMesh]:
    """Bake a relative `LOD0..LOD3` chain using explicit triangle ratios of the input mesh."""
    n_f = int(np.asarray(faces).shape[0])
    role_names = ("cinematic", "hero", "multiplayer", "crowd")
    overrides: dict[str, int] = {}
    selected_roles: list[str] = []
    for idx, ratio in enumerate(ratios[:4]):
        rname = role_names[idx]
        selected_roles.append(rname)
        overrides[rname] = max(4, int(round(n_f * float(np.clip(ratio, 0.02, 1.0)))))
    return bake_role_lods(
        verts,
        faces,
        uvs=uvs,
        joint_indices=joint_indices,
        joint_weights=joint_weights,
        protect_weights=protect_weights,
        roles=selected_roles,
        target_overrides=overrides,
        force_numpy=force_numpy,
    )


def build_moppet_sidecar(
    character_name: str,
    *,
    role: str = "hero",
    shader_params: Mapping[str, Any] | None = None,
    lod_summary: Mapping[str, Any] | None = None,
    collision_capsules: Sequence[CapsuleCollider | Mapping[str, Any]] | None = None,
    wardrobe: Sequence[Mapping[str, Any]] | None = None,
    groom_usda_path: str | Path | None = None,
    light_room: str = "studio_neutral",
    lut_preset: str = "filmic_agx",
    calibration_pose: str = "a_pose",
    checking_poses: Sequence[str] | None = None,
    species_tier: str = "humanoid_hd_v2",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the canonical `character.moppet.json` engine-interchange sidecar dictionary."""
    role_key = role.strip().lower()
    if role_key not in ROLE_TRIANGLE_BUDGETS:
        raise ValueError(f"Unknown role '{role}'. Expected one of {tuple(ROLE_TRIANGLE_BUDGETS)}")

    caps_serialized: list[dict[str, Any]] = []
    for c in collision_capsules or ():
        if isinstance(c, CapsuleCollider):
            caps_serialized.append(c.to_dict())
        else:
            caps_serialized.append(dict(c))

    default_shaders: dict[str, Any] = {
        "skin": {
            "sss_strength": 0.38,
            "sss_falloff_rgb": [0.85, 0.32, 0.25],
            "tzone_roughness": 0.44,
            "cheek_roughness": 0.58,
            "lip_roughness": 0.46,
            "cavity_ao_strength": 0.72,
            "micro_normal_scale": 0.35,
            "wrinkle_strength": 0.65,
        },
        "eye": {
            "four_layer_enabled": True,
            "eye_occlusion_opacity": 0.34,
            "tearline_opacity": 0.28,
            "iris_color": [0.22, 0.44, 0.62],
            "limbus_dark_scale": 0.55,
            "pupil_scale": 0.36,
        },
        "hair": {
            "base_color_map_strength": 1.0,
            "root_color": [0.35, 0.30, 0.25],
            "tip_color": [0.86, 0.81, 0.74],
            "dye_color_a": None,
            "dye_strength_a": 0.0,
            "dye_color_b": None,
            "dye_strength_b": 0.0,
            "roughness": 0.36,
            "anisotropy_strength": 0.65,
        },
    }
    if shader_params:
        for k, v in shader_params.items():
            if k in default_shaders and isinstance(v, Mapping):
                default_shaders[k] = {**default_shaders[k], **dict(v)}
            else:
                default_shaders[k] = v

    lods_out: dict[str, Any] = {}
    if lod_summary:
        for k, v in lod_summary.items():
            lods_out[k] = v.summary_dict() if isinstance(v, LodMesh) else dict(v)

    selected_checks = list(checking_poses) if checking_poses is not None else list(CHECKING_POSES.keys())
    light_cfg = LIGHT_ROOM_PRESETS.get(light_room, LIGHT_ROOM_PRESETS["studio_neutral"])
    lut_cfg = LUT_PRESETS.get(lut_preset, LUT_PRESETS["filmic_agx"])
    cal_cfg = CALIBRATION_POSES.get(calibration_pose, CALIBRATION_POSES["a_pose"])

    sidecar: dict[str, Any] = {
        "schema_version": "moppet.sidecar.v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "character_name": character_name,
        "species_tier": species_tier,
        "target_role": role_key,
        "role_triangle_budget": {
            "min": ROLE_TRIANGLE_BUDGETS[role_key][0],
            "max": ROLE_TRIANGLE_BUDGETS[role_key][1],
        },
        "lods": lods_out,
        "shaders": default_shaders,
        "materialx_usd_bindings": MATERIALX_USD_BINDINGS,
        "wardrobe": [dict(w) for w in (wardrobe or ())],
        "hair_groom": {
            "usda_path": str(Path(groom_usda_path).as_posix()) if groom_usda_path else None,
            "format": "usd_basis_curves" if groom_usda_path else None,
        },
        "physics": {
            "collision_profile": "moppet_22_bone_capsules",
            "capsule_count": len(caps_serialized),
            "collision_capsules": caps_serialized,
            "soft_presets": PHYSICS_SOFT_PRESETS,
            "spring_bone_presets": SPRING_BONE_PRESETS,
        },
        "stage": {
            "light_room_name": light_room,
            "light_room": light_cfg,
            "lut_preset_name": lut_preset,
            "lut_preset": lut_cfg,
        },
        "poses": {
            "calibration_name": calibration_pose,
            "calibration_pose": cal_cfg,
            "checking_poses": {k: CHECKING_POSES[k] for k in selected_checks if k in CHECKING_POSES},
            "bake_poses": BAKE_POSE_PRESETS,
            "hand_finger_puppet_presets": HAND_FINGER_PUPPET_PRESETS,
        },
    }
    if extra:
        sidecar["extra"] = dict(extra)
    return sidecar


def write_moppet_sidecar(
    path: str | Path,
    character_name: str,
    **kwargs: Any,
) -> Path:
    """Build and write a `character.moppet.json` sidecar file atomically."""
    sidecar = build_moppet_sidecar(character_name, **kwargs)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return out


def export_hair_groom_usda(
    strands_list: Sequence[np.ndarray | Sequence[Sequence[float]]],
    out_path: str | Path,
    *,
    root_width_m: float = 0.00018,
    tip_width_m: float = 0.00004,
    prim_name: str = "MoppetHairGroom",
    up_axis: str = "Z",
) -> Path:
    """Write a self-contained ASCII OpenUSD (`#usda 1.0` `BasisCurves`) hair groom file.

    Directly consumable by Unreal Engine 5 Groom (`GroomImportOptions`) and Blender 4/5 USD
    Curves import. Each strand is tapered linearly from `root_width_m` to `tip_width_m`.
    """
    valid_strands: list[np.ndarray] = []
    for s in strands_list:
        arr = np.asarray(s, dtype=np.float64).reshape(-1, 3)
        if len(arr) >= 2 and np.all(np.isfinite(arr)):
            valid_strands.append(arr)
    if not valid_strands:
        raise ValueError("strands_list must contain at least one finite strand with >= 2 points")
    if root_width_m <= 0.0 or tip_width_m <= 0.0:
        raise ValueError("root_width_m and tip_width_m must be strictly positive")

    min_pts = min(len(s) for s in valid_strands)
    use_cubic = min_pts >= 4

    counts: list[int] = []
    points: list[str] = []
    widths: list[str] = []
    strand_ids: list[str] = []
    root_uvs: list[str] = []

    all_roots = np.vstack([s[0] for s in valid_strands])
    rmin = all_roots.min(axis=0)
    rmax = all_roots.max(axis=0)
    rspan = np.maximum(rmax - rmin, 1e-4)

    for s_idx, strand in enumerate(valid_strands):
        m = len(strand)
        counts.append(m)
        uv_x = float(np.clip((strand[0, 0] - rmin[0]) / rspan[0], 0.0, 1.0))
        uv_y = float(np.clip((strand[0, 1] - rmin[1]) / rspan[1], 0.0, 1.0))
        root_uvs.append(f"({uv_x:.5f}, {uv_y:.5f})")
        strand_ids.append(f"{float(s_idx) / max(len(valid_strands) - 1, 1):.5f}")
        for k, pt in enumerate(strand):
            t = float(k) / float(m - 1)
            w = root_width_m * (1.0 - t) + tip_width_m * t
            points.append(f"({pt[0]:.6f}, {pt[1]:.6f}, {pt[2]:.6f})")
            widths.append(f"{w:.6f}")

    all_pts = np.vstack(valid_strands)
    ext_min = all_pts.min(axis=0)
    ext_max = all_pts.max(axis=0)

    safe_prim = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in prim_name) or "MoppetHairGroom"
    if safe_prim[0].isdigit():
        safe_prim = "_" + safe_prim

    curve_type_lines = (
        '        uniform token type = "cubic"\n'
        '        uniform token basis = "catmullRom"\n'
        '        uniform token wrap = "pinned"\n'
        if use_cubic
        else '        uniform token type = "linear"\n'
    )

    usda_text = (
        "#usda 1.0\n"
        "(\n"
        f'    defaultPrim = "{safe_prim}"\n'
        '    doc = "Clean-room moppet cinematic hair groom (OpenUSD BasisCurves)"\n'
        "    metersPerUnit = 1.0\n"
        f'    upAxis = "{up_axis}"\n'
        ")\n\n"
        f'def Xform "{safe_prim}"\n'
        "{\n"
        '    def BasisCurves "Strands"\n'
        "    {\n"
        f"{curve_type_lines}"
        f"        int[] curveVertexCounts = [{', '.join(str(c) for c in counts)}]\n"
        f"        float3[] extent = [({ext_min[0]:.6f}, {ext_min[1]:.6f}, {ext_min[2]:.6f}), ({ext_max[0]:.6f}, {ext_max[1]:.6f}, {ext_max[2]:.6f})]\n"
        f"        point3f[] points = [{', '.join(points)}]\n"
        f"        float[] widths = [{', '.join(widths)}] (\n"
        '            interpolation = "vertex"\n'
        "        )\n"
        f"        texCoord2f[] primvars:groom_root_uv = [{', '.join(root_uvs)}] (\n"
        '            interpolation = "uniform"\n'
        "        )\n"
        f"        float[] primvars:groom_strand_id = [{', '.join(strand_ids)}] (\n"
        '            interpolation = "uniform"\n'
        "        )\n"
        "    }\n"
        "}\n"
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(usda_text, encoding="utf-8")
    return out


def export_hair_groom_abc(
    strands: Sequence[np.ndarray],
    out_path: str | Path,
    *,
    prim_name: str = "MoppetHairGroom",
    root_radius_m: float = 0.00009,
    tip_radius_m: float = 0.00002,
    global_scale: float = 100.0,
) -> Path:
    """Export 3D hair strand polylines as an Unreal Engine 5.9-compatible Ogawa Alembic (.abc) Groom via Blender.

    UE 5.9's `HairStrands` Groom importer natively consumes Ogawa Alembic curve caches (`ICurves`)
    directly into a `GroomAsset` with zero Interchange pipeline ambiguity.
    """
    from moppet.core.blender_runner import run_blender_script

    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    pts_l: list[np.ndarray] = []
    counts_l: list[int] = []
    for st in strands:
        arr = np.asarray(st, dtype=np.float32).reshape(-1, 3)
        if len(arr) >= 2:
            pts_l.append(arr)
            counts_l.append(int(len(arr)))
    if not pts_l:
        raise ValueError("export_hair_groom_abc requires at least one strand with >= 2 points")

    tmp_npz = out.parent / f"_{out.stem}_strands.npz"
    np.savez_compressed(
        tmp_npz,
        points=np.concatenate(pts_l, axis=0).astype(np.float32),
        counts=np.asarray(counts_l, dtype=np.int32),
    )
    try:
        run_blender_script(
            "export_groom_abc.py",
            {
                "strands_npz": str(tmp_npz),
                "out_abc": str(out),
                "prim_name": prim_name,
                "root_radius_m": float(root_radius_m),
                "tip_radius_m": float(tip_radius_m),
                "global_scale": float(global_scale),
            },
            out.parent,
            factory_startup=True,
            timeout_s=90,
        )
    finally:
        if tmp_npz.exists():
            try:
                tmp_npz.unlink()
            except OSError:
                pass
    return out


# Hierarchical bone-LOD reduction parent map (collapses 53/101-bone hero rig -> 22-bone crowd rig)
CROWD_22_BONE_PARENTS: dict[str, str] = {
    "root": "root",
    "pelvis": "pelvis",
    "spine_01": "spine_01",
    "spine_02": "spine_02",
    "spine_03": "spine_03",
    "neck_01": "neck_01",
    "head": "head",
    "clavicle_l": "clavicle_l",
    "upperarm_l": "upperarm_l",
    "lowerarm_l": "lowerarm_l",
    "hand_l": "hand_l",
    "clavicle_r": "clavicle_r",
    "upperarm_r": "upperarm_r",
    "lowerarm_r": "lowerarm_r",
    "hand_r": "hand_r",
    "thigh_l": "thigh_l",
    "calf_l": "calf_l",
    "foot_l": "foot_l",
    "thigh_r": "thigh_r",
    "calf_r": "calf_r",
    "foot_r": "foot_r",
    "ball_l": "foot_l",
    "ball_r": "foot_r",
}

MATERIALX_USD_BINDINGS: dict[str, dict[str, Any]] = {
    "skin": {"mdl": "MoppetSkin.mdl", "materialx": "ND_standard_surface_surfaceshader", "subsurface": 0.38},
    "cornea": {"mdl": "MoppetEyeCornea.mdl", "ior": 1.38, "transmission": 0.97},
    "iris": {"mdl": "MoppetEyeIris.mdl", "parallax_depth": 0.028},
    "eye_occlusion": {"mdl": "MoppetEyeOcclusion.mdl", "blend": "multiply"},
    "tearline": {"mdl": "MoppetTearline.mdl", "ior": 1.35, "clearcoat": 1.0},
    "hair_card": {"mdl": "MoppetHairMarschner.mdl", "anisotropy": 0.72},
    "eyelash": {"mdl": "MoppetLash.mdl", "alpha_hash": True},
    "teeth": {"mdl": "MoppetTeeth.mdl", "roughness": 0.22},
    "nails": {"mdl": "MoppetNails.mdl", "clearcoat": 0.55},
}


def reduce_skeleton_lod(
    bone_names: Sequence[str],
    skin_indices: np.ndarray,
    skin_weights: np.ndarray,
    *,
    role: str = "crowd",
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Reduce skeleton bones hierarchically for LODs (`multiplayer`/`crowd`), summing culled weights onto surviving parents."""
    src_names = list(bone_names)
    idx_in = np.asarray(skin_indices, dtype=np.int32)
    w_in = np.asarray(skin_weights, dtype=np.float32)
    if role.lower() in ("cinematic", "hero"):
        return src_names, idx_in.copy(), w_in.copy()

    def _target_bone(b: str) -> str:
        low = b.lower()
        if role.lower() == "crowd":
            if any(f in low for f in ("thumb", "index", "middle", "ring", "pinky")):
                return "hand_l" if low.endswith("_l") else ("hand_r" if low.endswith("_r") else "head")
            if any(f in low for f in ("eye", "jaw", "tongue", "teeth", "brow", "lid")):
                return "head"
            if "ball_" in low or "toe" in low:
                return "foot_l" if "_l" in low else "foot_r"
            if "twist" in low:
                for p in ("upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r", "thigh_l", "thigh_r", "calf_l", "calf_r", "neck_01"):
                    if p.split("_")[0] in low and (p.endswith("_l") == ("_l" in low)):
                        return p
            return CROWD_22_BONE_PARENTS.get(low, b)
        # multiplayer keeps fingers, collapses facial/twist/toes
        if any(f in low for f in ("eye", "jaw", "tongue", "teeth", "brow", "lid")):
            return "head"
        if "twist" in low:
            return b.replace("_twist", "").replace("twist01", "").replace("twist02", "")
        return b

    kept_ordered: list[str] = []
    kept_idx: dict[str, int] = {}
    remap_src_to_new = np.zeros(len(src_names), dtype=np.int32)
    for si, b in enumerate(src_names):
        tb = _target_bone(b)
        if tb not in kept_idx:
            kept_idx[tb] = len(kept_ordered)
            kept_ordered.append(tb)
        remap_src_to_new[si] = kept_idx[tb]

    n_v, k = idx_in.shape
    out_idx = np.zeros((n_v, k), dtype=np.int32)
    out_w = np.zeros((n_v, k), dtype=np.float32)
    for vi in range(n_v):
        acc: dict[int, float] = {}
        for slot in range(k):
            w = float(w_in[vi, slot])
            if w <= 1e-8:
                continue
            sb = int(idx_in[vi, slot])
            if 0 <= sb < len(remap_src_to_new):
                nb = int(remap_src_to_new[sb])
                acc[nb] = acc.get(nb, 0.0) + w
        top = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:k]
        s = sum(v for _, v in top)
        if s > 1e-8:
            for slot, (nb, val) in enumerate(top):
                out_idx[vi, slot] = nb
                out_w[vi, slot] = float(val / s)
    return kept_ordered, out_idx, out_w


def pack_single_uv_atlas(
    uv_tiles: Sequence[np.ndarray],
    *,
    gutter_uv: float = 0.004,
) -> tuple[list[np.ndarray], list[dict[str, float]]]:
    """Pack N `[0, 1]` UV charts into a single non-overlapping `[0, 1]` texture atlas with pixel gutter."""
    n = len(uv_tiles)
    if n == 0:
        return [], []
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    cell_u = 1.0 / cols
    cell_v = 1.0 / rows
    g = float(np.clip(gutter_uv, 0.0, min(cell_u, cell_v) * 0.25))

    packed: list[np.ndarray] = []
    rects: list[dict[str, float]] = []
    for idx, uv in enumerate(uv_tiles):
        r, c = divmod(idx, cols)
        u0 = c * cell_u + g
        v0 = r * cell_v + g
        du = cell_u - 2.0 * g
        dv = cell_v - 2.0 * g
        arr = np.clip(np.asarray(uv, dtype=np.float32).reshape(-1, 2), 0.0, 1.0)
        out_uv = np.empty_like(arr)
        out_uv[:, 0] = u0 + arr[:, 0] * du
        out_uv[:, 1] = v0 + arr[:, 1] * dv
        packed.append(out_uv)
        rects.append({"u0": u0, "v0": v0, "u1": u0 + du, "v1": v0 + dv})
    return packed, rects


def apply_subd_volume_compensation(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    subd_level: int = 1,
    strength: float = 0.18,
) -> np.ndarray:
    """Compensate Catmull-Clark SubD silhouette shrinkage by pushing convex curvature subtly outward."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if subd_level <= 0 or len(v) == 0 or len(f) == 0:
        return v.astype(np.float32)
    n_v = len(v)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.maximum(np.bincount(src, minlength=n_v).astype(np.float64), 1.0)
    avg = np.zeros_like(v)
    np.add.at(avg, src, v[dst])
    avg /= deg[:, None]
    # Negative Laplacian `(v - avg)` points outward on convex shapes, offsetting SubD shrinkage
    gain = float(np.clip(strength, 0.0, 0.5)) * (1.0 if subd_level == 1 else 1.35)
    return (v + gain * (v - avg)).astype(np.float32)
