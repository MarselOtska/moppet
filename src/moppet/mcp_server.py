"""MCP Server v2 for moppet — exposes semantic character creation, refinement, wardrobe,
multi-pass rendering, LOD export, and snapshot undo/redo tools to coding agents.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from mcp.server.mcpserver import Image as McpImage, MCPServer
except ImportError:  # pragma: no cover - fallback for mcp 1.x environments
    from mcp.server.fastmcp import FastMCP as MCPServer, Image as McpImage  # type: ignore[no-redef]

from moppet.base.manifest import DEFAULT_REGISTRY
import moppet.base.mpfb2_hd_adapter  # noqa: F401
from moppet.base.species_registry import DEFAULT_SPECIES_REGISTRY
from moppet.core.gpu_guard import get_gpu_status
from moppet.core.paths import find_blender, find_jolteon_gpu, find_shared_models_dir, find_workbench_dir
from moppet.eval.render_passes import (
    RENDER_PASS_KINDS,
    default_turnaround_cameras,
    render_multipass_cpu,
)
from moppet.export.engine_autosetup import generate_all_autosetup_scripts
from moppet.export.lod_baker import (
    ROLE_TRIANGLE_BUDGETS,
    bake_role_lods,
    write_moppet_sidecar,
)
from moppet.pipeline import MoppetProject
from moppet.rig.collision_shapes import fit_collision_capsules_from_mesh
from moppet.schema import save_json
from moppet.skin.skingen import SkinLayer, parse_srgb_color
from moppet.wardrobe.conform import conform_wardrobe_stack
from moppet.wardrobe.cull_body import build_protected_body_mask, cull_occluded_body_faces
from moppet.wardrobe.rust_ops import has_wardrobe_lod_rust_ops
from moppet.wardrobe.starter_wardrobe import build_starter_wardrobe

mcp = MCPServer("moppet")

# Project-relative files captured atomically inside each undo/redo snapshot
_TRACKED_STATE_FILES: tuple[str, ...] = (
    "recipe.json",
    "02_face/morph_preset.json",
    "02_face/bezier_pins.json",
    "02_face/sculpt_cycles_config.json",
    "02_face/expression_state.json",
    "04_hair/hair_dye_override.json",
    "06_wardrobe/wardrobe_spec.json",
)

_DEFAULT_SCULPT_CYCLES: tuple[str, ...] = (
    "face_structure",
    "nose_structure",
    "eye_shape",
    "ear_shape",
    "lips",
)


# ---------------------------------------------------------------------------
# Versioned Snapshot Manager (<project_dir>/recipe_history/)
# ---------------------------------------------------------------------------


def _history_dir(project_dir: str | Path) -> Path:
    d = Path(project_dir).resolve() / "recipe_history"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _capture_tracked_files(root: Path) -> dict[str, str | None]:
    captured: dict[str, str | None] = {}
    for rel in _TRACKED_STATE_FILES:
        p = root / rel
        captured[rel] = p.read_text(encoding="utf-8") if p.exists() else None
    return captured


def _restore_tracked_files(root: Path, files_map: dict[str, str | None]) -> None:
    for rel, content in files_map.items():
        p = root / rel
        if content is None:
            if p.exists():
                p.unlink()
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")


def _load_history_index(project_dir: str | Path) -> dict[str, Any]:
    hdir = _history_dir(project_dir)
    idx_path = hdir / "index.json"
    if not idx_path.exists():
        return {"cursor": -1, "next_seq": 0, "snapshots": []}
    return json.loads(idx_path.read_text(encoding="utf-8"))


def _write_history_index(project_dir: str | Path, idx: dict[str, Any]) -> None:
    hdir = _history_dir(project_dir)
    (hdir / "index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")


def _ensure_initial_snapshot(project_dir: str | Path) -> None:
    """Capture the pre-edit baseline snapshot if recipe history is still empty."""
    idx = _load_history_index(project_dir)
    if not idx["snapshots"]:
        _save_snapshot(project_dir, label="initial")


def _save_snapshot(project_dir: str | Path, label: str = "edit") -> dict[str, Any]:
    """Persist a versioned snapshot of `recipe.json` and active edit sidecars under `recipe_history/`."""
    root = Path(project_dir).resolve()
    hdir = _history_dir(root)
    idx = _load_history_index(root)

    cursor = int(idx.get("cursor", -1))
    snaps: list[dict[str, Any]] = list(idx.get("snapshots", []))
    # Drop any future redo branch when a new edit occurs after undo
    if cursor < len(snaps) - 1:
        snaps = snaps[: cursor + 1]

    seq = int(idx.get("next_seq", len(snaps)))
    snap_filename = f"snap_{seq:04d}.json"
    snap_payload = {
        "seq": seq,
        "label": label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "files": _capture_tracked_files(root),
    }
    (hdir / snap_filename).write_text(json.dumps(snap_payload, indent=2), encoding="utf-8")

    entry = {
        "seq": seq,
        "label": label,
        "file": snap_filename,
        "timestamp_utc": snap_payload["timestamp_utc"],
    }
    snaps.append(entry)
    idx["snapshots"] = snaps
    idx["cursor"] = len(snaps) - 1
    idx["next_seq"] = seq + 1
    _write_history_index(root, idx)
    return entry


# ---------------------------------------------------------------------------
# Internal Project Mesh & Preview Helpers
# ---------------------------------------------------------------------------


def _load_project_mesh(proj: MoppetProject) -> tuple[np.ndarray, np.ndarray, str]:
    """Load the latest available mesh NPZ from a project, or synthesize a clean UV-sphere proxy."""
    candidates = [
        proj.face_dir / "head_fitted.npz",
        proj.face_dir / "face_fitted.npz",
        proj.base_dir / "base_hd_head.npz",
        proj.base_dir / "body_mesh.npz",
    ]
    for c in candidates:
        if c.exists():
            data = np.load(c)
            v_key = next((k for k in ("verts", "vertices", "v", "body_verts") if k in data), None)
            f_key = next((k for k in ("faces", "tris", "f", "body_faces") if k in data), None)
            if v_key and f_key:
                return (
                    np.asarray(data[v_key], dtype=np.float32).reshape(-1, 3),
                    np.asarray(data[f_key], dtype=np.uint32).reshape(-1, 3),
                    str(c),
                )

    # Synthesize a clean procedural studio bust/body preview mesh so render/export tools never fail on fresh projects
    verts, faces = _make_procedural_preview_humanoid()
    return verts, faces, "synthetic_preview_humanoid"


def _make_procedural_preview_humanoid(n_lat: int = 24, n_lon: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Build a lightweight manifold Z-up humanoid silhouette (0..1.72 m) for offline preview/testing."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    height = 1.72

    def profile_radii(z_frac: float) -> tuple[float, float]:
        # Smooth anatomical torso/neck/head profile (rx, ry in meters)
        if z_frac > 0.87:
            t = (z_frac - 0.87) / 0.13
            r = 0.088 * np.sqrt(max(0.02, 1.0 - (2.0 * t - 1.0) ** 2))
            return r * 0.85, r * 1.02
        if z_frac > 0.81:
            return 0.056, 0.054
        if z_frac > 0.60:
            # Shoulders & chest tapering to waist
            t = (z_frac - 0.60) / 0.21
            rx = 0.125 + 0.075 * np.sin(min(1.0, t * 1.15) * np.pi * 0.5)
            ry = 0.095 + 0.025 * t
            return rx, ry
        if z_frac > 0.45:
            # Hips
            t = (z_frac - 0.45) / 0.15
            rx = 0.155 - 0.030 * t
            ry = 0.105 - 0.010 * t
            return rx, ry
        # Legs column tapering slightly to ankles
        t = z_frac / 0.45
        rx = 0.085 + 0.060 * t
        ry = 0.075 + 0.030 * t
        return rx, ry

    verts.append([0.0, 0.0, height])
    for i in range(1, n_lat):
        z_frac = 1.0 - (i / float(n_lat))
        z = z_frac * height
        rx, ry = profile_radii(z_frac)
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / float(n_lon)
            verts.append([rx * np.cos(phi), ry * np.sin(phi), z])
    bottom_idx = len(verts)
    verts.append([0.0, 0.0, 0.0])

    for j in range(n_lon):
        faces.append([0, 1 + j, 1 + (j + 1) % n_lon])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    last_r = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append([last_r + j, bottom_idx, last_r + (j + 1) % n_lon])

    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.uint32)


def _compute_wrinkle_regions_from_arkit(arkit_weights: dict[str, float]) -> dict[str, float]:
    """Compute 3-region dynamic expression wrinkle activations from ARKit-52 weights."""
    try:
        from moppet.rig.wrinkles import compute_wrinkle_region_weights  # type: ignore

        res = compute_wrinkle_region_weights(arkit_weights)
        if isinstance(res, dict):
            return {str(k): round(float(v), 4) for k, v in res.items()}
        if isinstance(res, (tuple, list)) and len(res) >= 3:
            # W-112: `compute_wrinkle_region_weights` returns `(upper/forehead, mid/crowfeet, lower/nasolabial)`
            return {
                "forehead_glabella": round(float(res[0]), 4),
                "periorbital_crowfeet": round(float(res[1]), 4),
                "nasolabial_cheek": round(float(res[2]), 4),
            }
    except Exception:
        pass

    def g(k: str) -> float:
        return float(np.clip(arkit_weights.get(k, 0.0), 0.0, 1.0))

    forehead = float(
        np.clip(
            0.55 * g("browInnerUp")
            + 0.35 * max(g("browOuterUpLeft"), g("browOuterUpRight"))
            + 0.45 * max(g("browDownLeft"), g("browDownRight")),
            0.0,
            1.0,
        )
    )
    crowfeet = float(
        np.clip(
            0.60 * max(g("eyeSquintLeft"), g("eyeSquintRight"))
            + 0.40 * max(g("cheekSquintLeft"), g("cheekSquintRight"))
            + 0.25 * max(g("mouthSmileLeft"), g("mouthSmileRight")),
            0.0,
            1.0,
        )
    )
    nasolabial = float(
        np.clip(
            0.55 * max(g("mouthSmileLeft"), g("mouthSmileRight"))
            + 0.45 * max(g("noseSneerLeft"), g("noseSneerRight"))
            + 0.25 * max(g("mouthUpperUpLeft"), g("mouthUpperUpRight")),
            0.0,
            1.0,
        )
    )
    return {
        "forehead_glabella": round(forehead, 4),
        "periorbital_crowfeet": round(crowfeet, 4),
        "nasolabial_cheek": round(nasolabial, 4),
    }


def list_registered_tool_names() -> list[str]:
    """Synchronously return sorted tool names registered on the moppet MCP server."""
    tm = getattr(mcp, "_tool_manager", None)
    if tm is not None:
        tools_dict = getattr(tm, "_tools", None)
        if isinstance(tools_dict, dict):
            return sorted(tools_dict.keys())
        if hasattr(tm, "list_tools"):
            return sorted(t.name for t in tm.list_tools())
    return []


# ---------------------------------------------------------------------------
# Phase 0-2 Backward-Compatible MCP Tools (5 Tools)
# ---------------------------------------------------------------------------


@mcp.tool()
def moppet_doctor() -> str:
    """Inspect local Blender, GPU VRAM, ComfyUI queue status, shared models, Workbench, adapters, and species tiers."""
    gpu = get_gpu_status()
    return json.dumps(
        {
            "blender": str(find_blender() or "NOT FOUND"),
            "shared_models": str(find_shared_models_dir() or "NOT FOUND"),
            "workbench": str(find_workbench_dir() or "NOT FOUND"),
            "jolteon": str(find_jolteon_gpu() or "NOT FOUND"),
            "adapters": DEFAULT_REGISTRY.list_adapters(),
            "species_tiers": DEFAULT_SPECIES_REGISTRY.list_tiers(),
            "rust_wardrobe_lod_available": has_wardrobe_lod_rust_ops(),
            "cuda_available": gpu.cuda_available,
            "vram_free_mb": gpu.vram_free_mb,
            "vram_total_mb": gpu.vram_total_mb,
            "comfy_busy": gpu.comfy_busy,
        },
        indent=2,
    )


@mcp.tool()
def moppet_ingest(
    project_dir: str,
    refs_dir: str,
    name: str = "character",
    source_blend_path: str | None = None,
    coarse_target_mesh: str | None = None,
    use_gpu_marigold: bool = True,
    gpu_policy: str = "fail_fast",
) -> str:
    """Initialize a moppet project and run Stage 0 reference ingestion, audit, masks, Gabor hair & Marigold signals."""
    import contextlib, sys as _sys

    with contextlib.redirect_stdout(_sys.stderr):
        proj = MoppetProject(project_dir)
        overrides: dict[str, Any] = {}
        if source_blend_path:
            overrides["base"] = {"source_blend_path": source_blend_path}
        if coarse_target_mesh:
            overrides["face"] = {"coarse_target_mesh": coarse_target_mesh}
        proj.init_recipe(refs_dir, name=name, **overrides)
        _save_snapshot(project_dir, label="ingest_init")
        audit = proj.run_stage("ingest", use_gpu_marigold=use_gpu_marigold, gpu_policy=gpu_policy)
    return json.dumps(audit, indent=2)


@mcp.tool()
def moppet_build(
    project_dir: str,
    from_stage: str = "base",
    to_stage: str = "eval",
    use_gpu_marigold: bool = True,
    gpu_policy: str = "fail_fast",
) -> str:
    """Build or rebuild cached moppet pipeline stages (ingest -> base -> fit_face -> skin -> hair -> eval)."""
    import contextlib, sys as _sys

    with contextlib.redirect_stdout(_sys.stderr):
        proj = MoppetProject(project_dir)
        res = proj.build(from_stage=from_stage, to_stage=to_stage, use_gpu_marigold=use_gpu_marigold, gpu_policy=gpu_policy)
    return json.dumps(res, indent=2)


@mcp.tool()
def moppet_refine(
    project_dir: str,
    section: str,
    adjustments: dict[str, Any],
    rebuild_to: str = "eval",
) -> str:
    """Apply typed semantic adjustments to base/face/skin/hair and rebuild downstream stages.

    Examples:
      section="face", adjustments={"jaw_taper_mm": 2.5, "cheekbone_prominence_mm": -1.5, "eyelid_hood_amount": 0.16}
      section="skin", adjustments={"delight_strength": 0.9, "pore_normal_strength": 0.5, "lip_roughness": 0.28}
      section="hair", adjustments={"archetype": "side_part_bob", "root_lift_mm": 8.0, "ear_tuck_strength": 0.8, "warmth_shift": 0.08}
    """
    import contextlib, sys as _sys

    with contextlib.redirect_stdout(_sys.stderr):
        proj = MoppetProject(project_dir)
        _ensure_initial_snapshot(project_dir)
        proj.patch_recipe(section, adjustments)
        _save_snapshot(project_dir, label=f"refine:{section}")
        stage_map = {"base": "base", "face": "fit_face", "skin": "skin", "hair": "hair"}
        res = proj.build(from_stage=stage_map[section], to_stage=rebuild_to)
    return json.dumps(res, indent=2)


@mcp.tool()
def moppet_score(project_dir: str) -> str:
    """Run standardized Portrait Studio + normal-pass evaluation and return 3-metric score + compare_sheet.png path."""
    import contextlib, sys as _sys

    with contextlib.redirect_stdout(_sys.stderr):
        proj = MoppetProject(project_dir)
        res = proj.run_stage("eval")
    return json.dumps(res, indent=2)


# ---------------------------------------------------------------------------
# Phase 4 MCP v2 Tools (11 New Tools with Snapshot Undo/Redo & Native PNGs)
# ---------------------------------------------------------------------------


@mcp.tool()
def moppet_refine_morphs(
    project_dir: str,
    morph_weights: dict[str, float],
    rebuild: bool = False,
) -> str:
    """Update CC0 parametric morph weights in the project recipe with snapshot history and optional rebuild."""
    proj = MoppetProject(project_dir)
    _ensure_initial_snapshot(project_dir)
    recipe = proj.load_recipe()

    merged_targets = dict(recipe.base.targets)
    for name, val in morph_weights.items():
        merged_targets[str(name)] = float(np.clip(float(val), -2.0, 2.0))

    preset_path = proj.face_dir / "morph_preset.json"
    preset_path.parent.mkdir(parents=True, exist_ok=True)
    preset_path.write_text(json.dumps({"morph_weights": merged_targets}, indent=2), encoding="utf-8")

    recipe.base = recipe.base.model_copy(update={"targets": merged_targets})
    recipe.face = recipe.face.model_copy(update={"morph_preset_path": str(preset_path)})
    save_json(recipe, proj.recipe_path)
    snap = _save_snapshot(project_dir, label="refine_morphs")

    out: dict[str, Any] = {
        "ok": True,
        "updated_count": len(morph_weights),
        "total_morphs": len(merged_targets),
        "morph_preset_path": str(preset_path),
        "snapshot": snap,
    }
    if rebuild:
        # W-112: `recipe.base.targets` is consumed by `base`, so rebuild must start from `base`!
        import contextlib, sys as _sys
        with contextlib.redirect_stdout(_sys.stderr):
            out["build"] = proj.build(from_stage="base", to_stage="eval")
    return json.dumps(out, indent=2)


@mcp.tool()
def moppet_refine_bezier_pins(
    project_dir: str,
    pins: list[dict[str, Any]],
    rebuild: bool = False,
) -> str:
    """Persist Stage-2 2D Bezier contour pins on the project recipe with snapshot history and optional rebuild."""
    proj = MoppetProject(project_dir)
    _ensure_initial_snapshot(project_dir)
    recipe = proj.load_recipe()

    pins_path = proj.face_dir / "bezier_pins.json"
    pins_path.parent.mkdir(parents=True, exist_ok=True)
    pins_path.write_text(json.dumps({"pins": pins}, indent=2), encoding="utf-8")

    recipe.face = recipe.face.model_copy(update={"bezier_pins_path": str(pins_path)})
    save_json(recipe, proj.recipe_path)
    snap = _save_snapshot(project_dir, label="refine_bezier_pins")

    out: dict[str, Any] = {
        "ok": True,
        "pin_count": len(pins),
        "bezier_pins_path": str(pins_path),
        "snapshot": snap,
    }
    if rebuild:
        import contextlib, sys as _sys
        with contextlib.redirect_stdout(_sys.stderr):
            out["build"] = proj.build(from_stage="fit_face", to_stage="eval")
    return json.dumps(out, indent=2)


@mcp.tool()
def moppet_sculpt_cycles(
    project_dir: str,
    cycles: list[str] | None = None,
) -> str:
    """Configure or execute the 5-cycle iterative render-to-reference pointmap sculpting pass."""
    proj = MoppetProject(project_dir)
    _ensure_initial_snapshot(project_dir)
    recipe = proj.load_recipe()

    selected = list(cycles) if cycles else list(_DEFAULT_SCULPT_CYCLES)
    cfg_path = proj.face_dir / "sculpt_cycles_config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_payload = {"enabled": True, "cycles": selected}
    cfg_path.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    recipe.face = recipe.face.model_copy(update={"enable_sculpt_cycles": True})
    save_json(recipe, proj.recipe_path)
    snap = _save_snapshot(project_dir, label="sculpt_cycles")

    return json.dumps(
        {
            "ok": True,
            "cycles": selected,
            "config_path": str(cfg_path),
            "snapshot": snap,
        },
        indent=2,
    )


@mcp.tool()
def moppet_set_skin_layer(
    project_dir: str,
    layer_spec: dict[str, Any],
) -> str:
    """Upsert a non-destructive SkinGen layer (`freckles`, `blush`, `eyeshadow`, `lip_tint`, `nails`, `scar`, etc.)."""
    proj = MoppetProject(project_dir)
    _ensure_initial_snapshot(project_dir)
    recipe = proj.load_recipe()

    # Validate layer fields via SkinLayer dataclass (normalizes colors & bounds)
    layer_obj = SkinLayer.from_any(layer_spec)
    normalized: dict[str, Any] = {
        "name": layer_obj.name,
        "kind": layer_obj.kind,
        "color_srgb": list(parse_srgb_color(layer_obj.color_srgb)),
        "opacity": float(np.clip(layer_obj.opacity, 0.0, 1.0)),
        "blend_mode": layer_obj.blend_mode,
        "roughness_delta": float(layer_obj.roughness_delta),
        "normal_strength": float(layer_obj.normal_strength),
        "zone_name": layer_obj.zone_name,
        "seed": int(layer_obj.seed),
    }
    if layer_obj.uv_bbox is not None:
        normalized["uv_bbox"] = list(layer_obj.uv_bbox)

    layers = [dict(x) for x in recipe.skin.layers]
    replaced = False
    for idx, existing in enumerate(layers):
        if existing.get("name") == normalized["name"]:
            layers[idx] = normalized
            replaced = True
            break
    if not replaced:
        layers.append(normalized)

    recipe.skin = recipe.skin.model_copy(update={"layers": layers})
    save_json(recipe, proj.recipe_path)
    snap = _save_snapshot(project_dir, label=f"skin_layer:{normalized['name']}")

    return json.dumps(
        {
            "ok": True,
            "action": "updated" if replaced else "added",
            "layer": normalized,
            "total_layers": len(layers),
            "snapshot": snap,
        },
        indent=2,
    )


@mcp.tool()
def moppet_set_hair_style_and_dye(
    project_dir: str,
    archetype: str | None = None,
    root_color: list[float] | str | None = None,
    tip_color: list[float] | str | None = None,
    dye_color_a: list[float] | str | None = None,
    dye_strength_a: float | None = None,
    dye_color_b: list[float] | str | None = None,
    dye_strength_b: float | None = None,
    base_color_map_strength: float | None = None,
) -> str:
    """Configure groomed hair archetype, root/tip gradient override, and dual grayscale-masked hair dye channels."""
    proj = MoppetProject(project_dir)
    _ensure_initial_snapshot(project_dir)
    recipe = proj.load_recipe()

    hair_updates: dict[str, Any] = {}
    if archetype is not None:
        hair_updates["archetype"] = str(archetype)
    if dye_color_a is not None:
        hair_updates["dye_color_a"] = parse_srgb_color(dye_color_a)
    if dye_strength_a is not None:
        hair_updates["dye_strength_a"] = float(np.clip(dye_strength_a, 0.0, 1.0))
    if dye_color_b is not None:
        hair_updates["dye_color_b"] = parse_srgb_color(dye_color_b)
    if dye_strength_b is not None:
        hair_updates["dye_strength_b"] = float(np.clip(dye_strength_b, 0.0, 1.0))
    if base_color_map_strength is not None:
        hair_updates["base_color_map_strength"] = float(np.clip(base_color_map_strength, 0.0, 1.0))

    if hair_updates:
        recipe.hair = recipe.hair.model_copy(update=hair_updates)
        save_json(recipe, proj.recipe_path)

    dye_override_path = proj.hair_dir / "hair_dye_override.json"
    existing_ov: dict[str, Any] = {}
    if dye_override_path.exists():
        existing_ov = json.loads(dye_override_path.read_text(encoding="utf-8"))
    if root_color is not None:
        existing_ov["root_color"] = list(parse_srgb_color(root_color))
    if tip_color is not None:
        existing_ov["tip_color"] = list(parse_srgb_color(tip_color))
    existing_ov["archetype"] = recipe.hair.archetype
    existing_ov["base_color_map_strength"] = recipe.hair.base_color_map_strength
    existing_ov["dye_color_a"] = list(recipe.hair.dye_color_a) if recipe.hair.dye_color_a else None
    existing_ov["dye_strength_a"] = recipe.hair.dye_strength_a
    existing_ov["dye_color_b"] = list(recipe.hair.dye_color_b) if recipe.hair.dye_color_b else None
    existing_ov["dye_strength_b"] = recipe.hair.dye_strength_b

    dye_override_path.parent.mkdir(parents=True, exist_ok=True)
    dye_override_path.write_text(json.dumps(existing_ov, indent=2), encoding="utf-8")
    snap = _save_snapshot(project_dir, label="hair_style_and_dye")

    return json.dumps(
        {
            "ok": True,
            "hair": recipe.hair.model_dump(),
            "dye_override_path": str(dye_override_path),
            "dye_override": existing_ov,
            "snapshot": snap,
        },
        indent=2,
    )


@mcp.tool()
def moppet_fit_wardrobe(
    project_dir: str,
    garments: list[str | dict[str, Any]],
    cull_hidden_body: bool = True,
) -> str:
    """Fit starter or custom layered garments onto the character body with 22-bone collision push-out and body culling."""
    proj = MoppetProject(project_dir)
    _ensure_initial_snapshot(project_dir)

    body_verts, body_faces, mesh_source = _load_project_mesh(proj)
    capsules = fit_collision_capsules_from_mesh(body_verts)

    slots = []
    for item in garments:
        if isinstance(item, str):
            slots.extend(build_starter_wardrobe(item, body_verts, body_faces))
        elif isinstance(item, dict):
            preset = str(item.get("preset") or item.get("name") or "bodysuit_turnaround")
            kw = {k: v for k, v in item.items() if k not in ("preset", "name")}
            slots.extend(build_starter_wardrobe(preset, body_verts, body_faces, **kw))

    conformed = conform_wardrobe_stack(body_verts, body_faces, body_verts, slots, capsules=capsules)
    cull_info: dict[str, Any] = {"enabled": bool(cull_hidden_body), "culled_count": 0, "savings_pct": 0.0}
    if cull_hidden_body and conformed:
        prot = build_protected_body_mask(body_verts)
        cull_res = cull_occluded_body_faces(body_verts, body_faces, conformed, protected_vert_mask=prot)
        cull_info = {
            "enabled": True,
            "culled_count": cull_res.culled_count,
            "kept_faces": int(len(cull_res.kept_faces)),
            "total_faces": cull_res.total_faces,
            "savings_pct": round(cull_res.savings_pct, 2),
        }

    wardrobe_dir = proj.root / "06_wardrobe"
    wardrobe_dir.mkdir(parents=True, exist_ok=True)
    spec_payload = {
        "mesh_source": mesh_source,
        "cull_hidden_body": bool(cull_hidden_body),
        "cull_summary": cull_info,
        "capsule_count": len(capsules),
        "garments": [
            {
                "name": cg.name,
                "layer": cg.layer,
                "vertex_count": int(cg.verts.shape[0]),
                "face_count": int(cg.faces.shape[0]),
                "material_color": list(cg.slot.material_color),
                "roughness": cg.slot.roughness,
                "max_penetration_m": round(cg.max_penetration_m, 6),
            }
            for cg in conformed
        ],
    }
    spec_path = wardrobe_dir / "wardrobe_spec.json"
    spec_path.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")
    snap = _save_snapshot(project_dir, label="fit_wardrobe")

    return json.dumps(
        {
            "ok": True,
            "wardrobe_spec_path": str(spec_path),
            **spec_payload,
            "snapshot": snap,
        },
        indent=2,
    )


@mcp.tool()
def moppet_set_expression(
    project_dir: str,
    arkit_weights: dict[str, float],
    compute_wrinkles: bool = True,
) -> str:
    """Set ARKit-52 facial expression weights and compute dynamic 3-region expression wrinkle activations."""
    proj = MoppetProject(project_dir)
    _ensure_initial_snapshot(project_dir)

    clamped = {str(k): round(float(np.clip(float(v), 0.0, 1.0)), 4) for k, v in arkit_weights.items()}
    wrinkles = _compute_wrinkle_regions_from_arkit(clamped) if compute_wrinkles else {}

    expr_path = proj.face_dir / "expression_state.json"
    expr_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arkit_weights": clamped,
        "compute_wrinkles": bool(compute_wrinkles),
        "wrinkle_region_weights": wrinkles,
    }
    expr_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    snap = _save_snapshot(project_dir, label="set_expression")

    return json.dumps(
        {
            "ok": True,
            "expression_state_path": str(expr_path),
            **payload,
            "snapshot": snap,
        },
        indent=2,
    )


@mcp.tool()
def moppet_render_pass(
    project_dir: str,
    view_name: str = "front",
    passes: list[str] | None = None,
    inline_png: bool = True,
) -> list[McpImage | str] | str:
    """Render aligned ControlNet passes (`beauty`, `normal`, `depth16`, `canny`, `openpose`, `material_id`, `silhouette_xor`).

    When `inline_png=True` and a PNG render exists, returns `[McpImage(path=...), json_manifest]`
    so multimodal agents can inspect the rendered character directly alongside structured paths.
    """
    proj = MoppetProject(project_dir)
    verts, faces, mesh_source = _load_project_mesh(proj)
    req_passes = list(passes) if passes else list(RENDER_PASS_KINDS)

    cams = default_turnaround_cameras(verts, res=(384, 384), views=(view_name,))
    out_dir = proj.eval_dir / "passes"
    manifest = render_multipass_cpu(verts, faces, cams, out_dir, passes=req_passes, res=(384, 384))
    manifest["mesh_source"] = mesh_source

    view_passes = manifest.get("views", {}).get(view_name, {}).get("passes", {})
    primary_png: Path | None = None
    for pref in ("beauty", "normal", "canny", "openpose", "material_id", "silhouette_xor", "depth16"):
        if pref in view_passes and Path(view_passes[pref]).exists():
            primary_png = Path(view_passes[pref])
            break

    manifest_json = json.dumps(manifest, indent=2)
    if inline_png and primary_png is not None:
        return [
            McpImage(path=primary_png),
            manifest_json,
        ]
    return manifest_json


@mcp.tool()
def moppet_export_lod(
    project_dir: str,
    role: str = "hero",
    generate_autosetup: bool = True,
) -> str:
    """Bake role-budgeted LODs, write `character.moppet.json`, and generate Blender/UE5/Unity auto-setup scripts."""
    proj = MoppetProject(project_dir)
    recipe = proj.load_recipe()
    role_key = role.strip().lower()
    if role_key not in ROLE_TRIANGLE_BUDGETS:
        raise ValueError(f"Unknown role '{role}'. Expected one of {tuple(ROLE_TRIANGLE_BUDGETS)}")

    verts, faces, mesh_source = _load_project_mesh(proj)
    capsules = fit_collision_capsules_from_mesh(verts)
    lods = bake_role_lods(verts, faces, roles=(role_key,))

    export_dir = proj.root / "07_export" / role_key
    export_dir.mkdir(parents=True, exist_ok=True)

    # Save baked LOD NPZ
    lod_mesh = lods[role_key]
    lod_npz = export_dir / f"{recipe.name}_{role_key}.npz"
    np.savez_compressed(lod_npz, verts=lod_mesh.verts, faces=lod_mesh.faces, vert_map=lod_mesh.vert_map)

    sidecar_path = write_moppet_sidecar(
        export_dir / "character.moppet.json",
        recipe.name,
        role=role_key,
        shader_params={
            "skin": {
                "sss_strength": recipe.skin.sss_strength,
                "sss_falloff_rgb": list(recipe.skin.sss_falloff_rgb) if recipe.skin.sss_falloff_rgb else [0.85, 0.32, 0.25],
                "tzone_roughness": recipe.skin.tzone_roughness,
                "cheek_roughness": recipe.skin.cheek_roughness,
                "lip_roughness": recipe.skin.lip_roughness,
                "wrinkle_strength": recipe.skin.wrinkle_strength,
            },
            "hair": {
                "base_color_map_strength": recipe.hair.base_color_map_strength,
                "dye_color_a": list(recipe.hair.dye_color_a) if recipe.hair.dye_color_a else None,
                "dye_strength_a": recipe.hair.dye_strength_a,
                "dye_color_b": list(recipe.hair.dye_color_b) if recipe.hair.dye_color_b else None,
                "dye_strength_b": recipe.hair.dye_strength_b,
                "roughness": recipe.hair.roughness,
            },
        },
        lod_summary={role_key: lod_mesh.summary_dict()},
        collision_capsules=capsules,
    )

    autosetup_paths: dict[str, str] = {}
    if generate_autosetup:
        scripts = generate_all_autosetup_scripts(sidecar_path, export_dir)
        autosetup_paths = {k: str(v) for k, v in scripts.items()}

    return json.dumps(
        {
            "ok": True,
            "role": role_key,
            "mesh_source": mesh_source,
            "lod_npz_path": str(lod_npz),
            "lod_summary": lod_mesh.summary_dict(),
            "sidecar_path": str(sidecar_path),
            "autosetup_scripts": autosetup_paths,
        },
        indent=2,
    )


@mcp.tool()
def moppet_undo(project_dir: str) -> str:
    """Revert `recipe.json` and edit sidecars to the previous snapshot in `<project_dir>/recipe_history/`."""
    root = Path(project_dir).resolve()
    hdir = _history_dir(root)
    idx = _load_history_index(root)
    snaps: list[dict[str, Any]] = list(idx.get("snapshots", []))
    cursor = int(idx.get("cursor", -1))

    if cursor <= 0 or not snaps:
        return json.dumps(
            {
                "ok": False,
                "reason": "nothing_to_undo",
                "cursor": cursor,
                "total_snapshots": len(snaps),
            },
            indent=2,
        )

    cursor -= 1
    target_entry = snaps[cursor]
    snap_data = json.loads((hdir / target_entry["file"]).read_text(encoding="utf-8"))
    _restore_tracked_files(root, snap_data.get("files", {}))
    idx["cursor"] = cursor
    _write_history_index(root, idx)

    return json.dumps(
        {
            "ok": True,
            "cursor": cursor,
            "total_snapshots": len(snaps),
            "restored_seq": target_entry["seq"],
            "restored_label": target_entry["label"],
        },
        indent=2,
    )


@mcp.tool()
def moppet_redo(project_dir: str) -> str:
    """Re-apply the next snapshot forward in `<project_dir>/recipe_history/` after an undo."""
    root = Path(project_dir).resolve()
    hdir = _history_dir(root)
    idx = _load_history_index(root)
    snaps: list[dict[str, Any]] = list(idx.get("snapshots", []))
    cursor = int(idx.get("cursor", -1))

    if cursor < 0 or cursor >= len(snaps) - 1:
        return json.dumps(
            {
                "ok": False,
                "reason": "nothing_to_redo",
                "cursor": cursor,
                "total_snapshots": len(snaps),
            },
            indent=2,
        )

    cursor += 1
    target_entry = snaps[cursor]
    snap_data = json.loads((hdir / target_entry["file"]).read_text(encoding="utf-8"))
    _restore_tracked_files(root, snap_data.get("files", {}))
    idx["cursor"] = cursor
    _write_history_index(root, idx)

    return json.dumps(
        {
            "ok": True,
            "cursor": cursor,
            "total_snapshots": len(snaps),
            "restored_seq": target_entry["seq"],
            "restored_label": target_entry["label"],
        },
        indent=2,
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
