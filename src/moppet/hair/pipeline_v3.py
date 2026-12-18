"""General hair reconstruction entry point for Hair Engine v3.

Until now every reconstruction was a separate script with its own hand-set values. This module is the one
code path: ``reconstruct_groom(case, fit_views)`` runs volume -> hairstyle analysis -> 3D orientation field
-> guide tracing -> differentiable guide sculpt -> strand expansion and returns a ``CanonicalGroom``.

Nothing here depends on which character is being reconstructed. The only data-dependent switch is the
hairstyle class the engine infers from the volume (``spiky_short`` versus everything else), through
``reconstruction_config_for``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from moppet.core.paths import package_root
from moppet.hair.canonical_scalp import CalibratedViewMask, CanonicalScalpMap
from moppet.hair.groom import CanonicalGroom
from moppet.hair.hair_engine_v3 import (
    HairEngineV3SculptConfig,
    analyze_hairstyle_geometry,
    build_3d_orientation_field_v3,
    build_multiview_hair_volume_v3,
    expand_4layer_salon_strands_v3,
    extract_dog_gabor_orientation,
    sculpt_guides_differentiable_v3,
    trace_guides_from_strand_field_v3,
)


@dataclass(frozen=True)
class GroomReconstructionConfig:
    """Everything the reconstruction is free to choose. Defaults are the values of the last legacy script
    that was written as a general driver (the Rex iter2 script); see ``reconstruction_config_for``."""

    grid_res: int = 128
    far_air_dilate_px: int = 26
    field_res: int = 72
    n_guides: int = 2048
    n_ctrl: int = 8
    n_eval_guides: int = 24
    n_strands: int = 125_000
    n_points: int = 16
    n_meso_clumps: int = 600
    seed: int = 2026
    voxel_spacing: str = "isotropic"     # "per_axis" uses the true spacing of the non-cubic voxel grid
    drop_unexplained_hair: bool = False  # ignore hair pixels that conflict with the other fit views
    ear_mask_source: str = "scalp_file"  # "base_topology": the base mesh's ear label also applies (no roots on ears)
    sculpt: HairEngineV3SculptConfig = field(
        default_factory=lambda: HairEngineV3SculptConfig(
            n_ctrl=8, n_eval=24, render_res=512, n_iters=380, lr=0.0026,
            root_radius_m=0.00145, tip_radius_m=0.00085, uv_pos_laplacian_w=500.0, uv_tan_smooth_w=1.95,
        )
    )


def reconstruction_config_for(archetype: str) -> GroomReconstructionConfig:
    """Configuration for an inferred hairstyle class. The class is the only input, by design."""
    base = GroomReconstructionConfig()
    if archetype == "spiky_short":
        return replace(
            base,
            n_meso_clumps=720,
            sculpt=replace(base.sculpt, root_radius_m=0.00135, tip_radius_m=0.00055, uv_pos_laplacian_w=190.0, uv_tan_smooth_w=0.95),
        )
    return base


def apply_config_overrides(cfg: GroomReconstructionConfig, overrides: dict[str, str]) -> GroomReconstructionConfig:
    """Return a copy of ``cfg`` with top-level fields replaced; values are cast to each field's current type."""
    updates = {}
    for key, raw in overrides.items():
        if key == "sculpt" or not hasattr(cfg, key):
            raise KeyError(f"{key} is not an overridable reconstruction setting")
        current = getattr(cfg, key)
        if isinstance(current, bool):
            if str(raw).lower() not in ("true", "false", "1", "0", "yes", "no"):
                raise ValueError(f"{key} expects true or false, got {raw!r}")
            updates[key] = str(raw).lower() in ("true", "1", "yes")
        else:
            updates[key] = type(current)(raw)
    return replace(cfg, **updates)


BASE_TOPOLOGY_EAR_LABEL = Path("assets") / "scalp" / "canonical_scalp_female_v2.npz"     # key ear_pinna_mask, one flag per base-mesh vertex


def load_base_topology_ear_label(n_vertices: int, *, root: Path | None = None) -> np.ndarray:
    """The ear vertex set of the base mesh topology. Refuses a head built on another topology."""
    path = (Path(root) if root is not None else package_root()) / BASE_TOPOLOGY_EAR_LABEL
    if not path.is_file():
        raise FileNotFoundError(f"the base-topology ear label is missing: {path}")
    label = np.load(path, allow_pickle=False)["ear_pinna_mask"].astype(bool)
    if len(label) != int(n_vertices):
        raise ValueError(f"the ear label is for a topology of {len(label)} vertices; this head has {n_vertices}")
    return label


def scalp_vertex_mesh_indices(scalp: CanonicalScalpMap, faces_full: np.ndarray) -> np.ndarray:
    """For each scalp vertex, its index in the full mesh.

    Stored scalp files number their vertices in one of two ways, both in increasing mesh index: every
    vertex flagged ``full_vert_is_scalp``, or only the vertices some scalp face uses. The numbering is
    accepted when it turns the scalp's faces into the mesh's scalp faces; otherwise the scalp does not
    belong to this mesh.
    """
    mesh_scalp_faces = np.asarray(faces_full)[np.asarray(scalp.full_face_is_scalp, dtype=bool)]
    local = np.asarray(scalp.scalp_faces)
    for cand in (np.nonzero(np.asarray(scalp.full_vert_is_scalp, dtype=bool))[0], np.unique(mesh_scalp_faces)):
        if len(cand) == len(scalp.scalp_verts_world) and local.shape == mesh_scalp_faces.shape and np.array_equal(cand[local], mesh_scalp_faces):
            return cand
    raise ValueError(f"this scalp's {len(local)} scalp faces over {len(scalp.scalp_verts_world)} vertices are not the {len(mesh_scalp_faces)} scalp faces of the mesh it is used with")


def apply_ear_label(scalp: CanonicalScalpMap, faces_full: np.ndarray, ear_label: np.ndarray) -> tuple[CanonicalScalpMap, dict]:
    """``scalp`` with the topology's ear label applied: its ear mask becomes the union of its own and the
    label, and scalp faces that touch a labelled vertex get zero root-sampling weight (the rest renormalised).
    """
    label = np.asarray(ear_label, dtype=bool)
    if len(label) != len(scalp.full_vert_is_scalp):
        raise ValueError(f"the ear label is for a topology of {len(label)} vertices; this scalp's mesh has {len(scalp.full_vert_is_scalp)}")
    own = np.asarray(scalp.ear_pinna_mask, dtype=bool) if scalp.ear_pinna_mask is not None else np.zeros(len(label), bool)
    vert_on_ear = label[scalp_vertex_mesh_indices(scalp, faces_full)]
    face_on_ear = vert_on_ear[np.asarray(scalp.scalp_faces)].any(axis=1)
    w = np.asarray(scalp.scalp_tri_weights, dtype=np.float64)
    total = float(w.sum())
    kept = np.where(face_on_ear, 0.0, w)
    if float(kept.sum()) <= 0.0:
        raise ValueError("the ear label covers every scalp face")
    info = {
        "ear_vertices_in_scalp_file": int(own.sum()), "ear_vertices_in_label": int(label.sum()),
        "scalp_vertices_on_ear": int(vert_on_ear.sum()), "scalp_faces_on_ear": int(face_on_ear.sum()),
        "root_weight_removed": float(w[face_on_ear].sum() / total) if total > 0 else 0.0,
    }
    if not face_on_ear.any():
        return replace(scalp, ear_pinna_mask=own | label), info
    return replace(scalp, ear_pinna_mask=own | label, scalp_tri_weights=(kept / kept.sum() * total).astype(np.float32)), info


def load_canonical_scalp(path: Path | str) -> CanonicalScalpMap:
    # Scalp files hold plain numeric and string arrays; pickled objects are refused, not executed.
    sd = np.load(path, allow_pickle=False)
    uv_g = sd["uv_occupancy_grid"]
    n = len(sd["scalp_verts_world"])
    return CanonicalScalpMap(
        head_center=sd["head_center"],
        scalp_verts_world=sd["scalp_verts_world"],
        scalp_normals_world=sd["scalp_normals_world"],
        scalp_uv=sd["scalp_uv"],
        scalp_prob=sd["scalp_prob"],
        scalp_faces=sd["scalp_faces"],
        scalp_tri_weights=sd["scalp_tri_weights"],
        full_vert_is_scalp=sd["full_vert_is_scalp"],
        full_face_is_scalp=sd["full_face_is_scalp"],
        uv_occupancy_grid=uv_g,
        uv_resolution=int(uv_g.shape[0]),
        scalp_surface_area_cm2=float(sd["scalp_surface_area_cm2"]) if "scalp_surface_area_cm2" in sd else 0.0,
        hairline_z_front=float(sd["hairline_z_front"]) if "hairline_z_front" in sd else float(sd["scalp_verts_world"][:, 2].min()),
        ear_pinna_mask=sd["ear_pinna_mask"],
        hairline_feather=sd["hairline_feather"] if "hairline_feather" in sd else np.ones(n, np.float32),
        gender=str(sd["gender"]) if "gender" in sd else "female",
    )


@dataclass
class FitInputs:
    views: list[CalibratedViewMask]
    refs: list[np.ndarray]
    bares: list[np.ndarray]
    gabor_xy: list[np.ndarray]
    gabor_conf: list[np.ndarray]


def load_fit_inputs(case: dict, view_names: Sequence[str], *, root: Path | None = None) -> FitInputs:
    """Reference images, masks, bare renders and 2D orientation fields of the views a fit may use."""
    root = Path(root) if root is not None else package_root()
    out = FitInputs([], [], [], [], [])
    for vn in view_names:
        v = case["views"][vn]
        if v["split"] != "fit":
            raise ValueError(f"view {vn!r} is a {v['split']} view and must not be used for fitting")
        w, h = int(v["width"]), int(v["height"])
        area = cv2.INTER_AREA
        ref = cv2.cvtColor(cv2.resize(cv2.imread(str(root / v["image"]), cv2.IMREAD_COLOR), (w, h), interpolation=area), cv2.COLOR_BGR2RGB)
        bare = cv2.cvtColor(cv2.resize(cv2.imread(str(root / v["bare_image"]), cv2.IMREAD_COLOR), (w, h), interpolation=area), cv2.COLOR_BGR2RGB)
        hm = cv2.resize(cv2.imread(str(root / v["hair_mask"]), 0), (w, h), interpolation=area).astype(np.float32) / 255.0
        sm = cv2.resize(cv2.imread(str(root / v["skin_mask"]), 0), (w, h), interpolation=area).astype(np.float32) / 255.0
        bd = np.load(root / v["bare_depth"]).astype(np.float32)
        if bd.shape[:2] != (h, w):
            bd = cv2.resize(bd, (w, h), interpolation=cv2.INTER_NEAREST)
        g_xy, g_cf = extract_dog_gabor_orientation(ref, hm)
        out.views.append(
            CalibratedViewMask(
                name=vn, K=np.asarray(v["K"], np.float64), R=np.asarray(v["R"], np.float64), t=np.asarray(v["t"], np.float64),
                width=w, height=h, hair_mask=hm, skin_mask=sm, bare_depth=bd,
            )
        )
        out.refs.append(ref)
        out.bares.append(bare)
        out.gabor_xy.append(g_xy)
        out.gabor_conf.append(g_cf)
    return out


def drop_unexplained_hair(
    inp: FitInputs,
    foreground_masks: Sequence[np.ndarray],
    head_center,
    *,
    half_extent: tuple[float, float, float] = (0.24, 0.26, 0.32),
    grid_res: int = 144,
) -> dict[str, float]:
    """Remove from each fit view's hair mask the pixels no 3D shape consistent with the other fit views can produce.

    Uses only the views being fitted (their foreground masks carve a leave-one-out hull), so nothing about a
    validation view can reach the fit. The same pixels lose their orientation confidence. Returns the share
    of each view's hair mask that was removed; with fewer than three views nothing can be cross-checked and
    nothing is changed. Contradictory references are resolved toward one coherent shape; the removed share
    is the measure of how much they contradicted each other.
    """
    from moppet.hairbench.camera import Camera
    from moppet.hairbench.consistency import leave_one_out_hull_violation

    if len(inp.views) < 3:
        return {}
    cams = {v.name: Camera(K=np.asarray(v.K, np.float64), R=np.asarray(v.R, np.float64), t=np.asarray(v.t, np.float64), width=int(v.width), height=int(v.height)) for v in inp.views}
    res = leave_one_out_hull_violation(
        cams, {v.name: fg for v, fg in zip(inp.views, foreground_masks)}, {v.name: v.hair_mask for v in inp.views},
        center=head_center, half_extent=half_extent, grid_res=grid_res, return_masks=True,
    )
    removed: dict[str, float] = {}
    for i, v in enumerate(inp.views):
        bad = res[v.name]["unexplained_mask"]
        removed[v.name] = float(res[v.name]["unexplained"]["value"]) if res[v.name]["unexplained"]["den"] else 0.0
        if bad.any():
            v.hair_mask = np.where(bad, 0.0, v.hair_mask).astype(np.float32)
            if inp.gabor_conf[i] is not None:
                inp.gabor_conf[i] = np.where(bad, 0.0, inp.gabor_conf[i]).astype(np.float32)
    return removed


def prepare_fit_inputs(case: dict, fit_views: Sequence[str], base_cfg: GroomReconstructionConfig, *, root: Path, log: Callable[[str], None] = print):
    """Everything the volume and the fit read: view inputs, head mesh and scalp, after the configured input
    corrections (ear label, unexplained hair). Returns (inputs, verts, faces, scalp, ear_label_info, removed_unexplained)."""
    inp = load_fit_inputs(case, fit_views, root=root)
    head = np.load(root / case["head_mesh"])
    verts, faces = head["verts"].astype(np.float32), head["faces"].astype(np.int32)
    scalp = load_canonical_scalp(root / case["scalp"])
    ear_label_info: dict = {}
    if base_cfg.ear_mask_source == "base_topology":
        scalp, ear_label_info = apply_ear_label(scalp, faces, load_base_topology_ear_label(len(verts), root=root))
        log(f"[reconstruct {case['name']}] ear label of the base topology applied: {ear_label_info}")
    elif base_cfg.ear_mask_source != "scalp_file":
        raise ValueError(f"unknown ear_mask_source {base_cfg.ear_mask_source!r}")
    removed_unexplained: dict[str, float] = {}
    if base_cfg.drop_unexplained_hair:
        fg_masks = []
        for vn, vm in zip(fit_views, inp.views):
            v = case["views"][vn]
            if v.get("foreground_mask"):
                fg = cv2.resize(cv2.imread(str(root / v["foreground_mask"]), 0), (vm.width, vm.height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            else:
                fg = np.maximum(vm.hair_mask, vm.skin_mask)
            fg_masks.append(fg)
        removed_unexplained = drop_unexplained_hair(inp, fg_masks, case["head_center"])
        log(f"[reconstruct {case['name']}] hair removed as unexplained by the other fit views: " + ", ".join(f"{k}={100 * x:.1f}%" for k, x in removed_unexplained.items()))
    return inp, verts, faces, scalp, ear_label_info, removed_unexplained


def build_acceptance_volume(case: dict, fit_views: Sequence[str], *, overrides: dict[str, str] | None = None, root: Path | None = None, log: Callable[[str], None] = print):
    """The acceptance volume a reconstruction from ``fit_views`` starts from, without reconstructing.

    Returns (volume, body_sdf, fit view inputs, base configuration).
    """
    root = Path(root) if root is not None else package_root()
    base_cfg = apply_config_overrides(reconstruction_config_for(""), overrides or {})
    inp, verts, faces, scalp, _ear, _removed = prepare_fit_inputs(case, fit_views, base_cfg, root=root, log=log)
    np.random.seed(base_cfg.seed)
    vol, body_sdf, _ear_pts = build_multiview_hair_volume_v3(
        inp.views, verts, faces, scalp, grid_res=base_cfg.grid_res, far_air_dilate_px=base_cfg.far_air_dilate_px,
        voxel_spacing=base_cfg.voxel_spacing,
    )
    return vol, body_sdf, inp, base_cfg


def reconstruct_groom(
    case: dict,
    fit_views: Sequence[str],
    *,
    device=None,
    config_for: Callable[[str], GroomReconstructionConfig] = reconstruction_config_for,
    overrides: dict[str, str] | None = None,
    root: Path | None = None,
    log: Callable[[str], None] = print,
) -> tuple[CanonicalGroom, dict]:
    """Reconstruct a groom from the given fit views of a case. Returns the groom and the intermediate volume data."""
    import torch

    root = Path(root) if root is not None else package_root()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timings: dict[str, float] = {}

    def timed(name: str, t0: float) -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        timings[name] = round(time.perf_counter() - t0, 2)

    def configured(archetype: str) -> GroomReconstructionConfig:
        return apply_config_overrides(config_for(archetype), overrides or {})

    base_cfg = configured("")
    t0 = time.perf_counter()
    inp, verts, faces, scalp, ear_label_info, removed_unexplained = prepare_fit_inputs(case, fit_views, base_cfg, root=root, log=log)
    timed("load_inputs_s", t0)
    np.random.seed(base_cfg.seed)
    torch.manual_seed(base_cfg.seed)

    t0 = time.perf_counter()
    vol, body_sdf, ear_front_pts = build_multiview_hair_volume_v3(
        inp.views, verts, faces, scalp, grid_res=base_cfg.grid_res, far_air_dilate_px=base_cfg.far_air_dilate_px,
        voxel_spacing=base_cfg.voxel_spacing,
    )
    style = analyze_hairstyle_geometry(vol, scalp, inp.views, inp.refs, inp.gabor_xy, inp.gabor_conf, verts)
    timed("volume_and_style_s", t0)
    cfg = configured(style.archetype)
    log(f"[reconstruct {case['name']}] style={style.archetype} has_part={style.has_part} views={list(fit_views)}")

    t0 = time.perf_counter()
    orient_3d, conf_3d = build_3d_orientation_field_v3(vol, scalp, inp.views, inp.gabor_xy, inp.gabor_conf, style, field_res=cfg.field_res, device=dev)
    timed("orientation_field_s", t0)

    t0 = time.perf_counter()
    ctrl_init, g_roots, g_norms, g_uv, trace_meta = trace_guides_from_strand_field_v3(
        scalp, vol, body_sdf, orient_3d, conf_3d, style, ear_front_pts,
        n_guides=cfg.n_guides, n_ctrl=cfg.n_ctrl, n_eval=cfg.n_eval_guides, seed=cfg.seed,
    )
    timed("trace_guides_s", t0)

    t0 = time.perf_counter()
    ctrl, sculpt_meta = sculpt_guides_differentiable_v3(
        ctrl_init, g_roots, g_uv, vol, body_sdf, inp.views, inp.refs, inp.bares, inp.gabor_xy, inp.gabor_conf,
        ear_front_pts, style, cfg=cfg.sculpt, device=dev,
    )
    timed("sculpt_guides_s", t0)
    log(f"[reconstruct {case['name']}] sculpt best per-view IoU {sculpt_meta['best_per_view_iou']} mean {sculpt_meta['best_mean_iou']}")

    t0 = time.perf_counter()
    strands, c_idx, c_w, layers, expand_meta = expand_4layer_salon_strands_v3(
        ctrl, g_roots, g_norms, g_uv, scalp, vol, body_sdf, ear_front_pts, style,
        polish_views=inp.views, n_strands=cfg.n_strands, n_eval=cfg.n_points, n_meso_clumps=cfg.n_meso_clumps, seed=cfg.seed,
    )
    timed("expand_strands_s", t0)

    meta = {
        "case": case["name"],
        "fit_views": list(fit_views),
        "units": "metre",
        "seed": cfg.seed,
        "config": {**{k: v for k, v in asdict(cfg).items() if k != "sculpt"}, "sculpt": asdict(cfg.sculpt)},
        "style": {k: (v if isinstance(v, (bool, str)) else float(v)) for k, v in style.__dict__.items()},
        "trace_meta": trace_meta,
        "sculpt_meta": sculpt_meta,
        "expand_meta": expand_meta,
        "sculpt_returned_unsculpted_guides": not bool(sculpt_meta.get("best_per_view_iou")),
        "unexplained_hair_removed": removed_unexplained,
        "ear_label": ear_label_info,
        "timings": timings,
    }
    groom = CanonicalGroom(
        guide_ctrl=np.asarray(ctrl, np.float32),
        guide_roots=np.asarray(g_roots, np.float32),
        guide_normals=np.asarray(g_norms, np.float32),
        guide_uv=np.asarray(g_uv, np.float32),
        strands=np.asarray(strands, np.float32),
        child_guide_idx=np.asarray(c_idx, np.int32),
        child_guide_w=np.asarray(c_w, np.float32),
        strand_layer=np.asarray(layers, np.uint8),
        meta=meta,
    )
    return groom, {"volume": vol, "body_sdf": body_sdf, "ear_front_pts": ear_front_pts, "style": style, "scalp": scalp, "verts": verts, "faces": faces}
