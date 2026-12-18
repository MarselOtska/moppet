"""Canonical scalp-anchored groom: the one container every renderer and exporter reads.

Arrays (world space, metres, +Z up):

* ``guide_ctrl``       (G, C, 3) float32  clamped cubic B-spline control points; ``guide_ctrl[:, 0]`` is the root
* ``guide_roots``      (G, 3)    float32
* ``guide_normals``    (G, 3)    float32  scalp normal at each guide root
* ``guide_uv``         (G, 2)    float32  canonical scalp UV of each guide root
* ``strands``          (N, P, 3) float32  explicit strand points, root first
* ``child_guide_idx``  (N, 3)    int32    the three guides each strand is bound to
* ``child_guide_w``    (N, 3)    float32  their weights (non-negative, sum to 1)
* ``strand_layer``     (N,)      uint8    0 undercoat, 1 body, 2 canopy, 3 halo

``save_groom`` writes ``<stem>.npz`` (arrays, lossless) and ``<stem>.json`` (metadata).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ARRAY_NAMES = ("guide_ctrl", "guide_roots", "guide_normals", "guide_uv", "strands", "child_guide_idx", "child_guide_w", "strand_layer")
_GUIDE_ARRAYS = ("guide_ctrl", "guide_roots", "guide_normals", "guide_uv")
_STRAND_ARRAYS = ("strands", "child_guide_idx", "child_guide_w", "strand_layer")
_FLOAT_ARRAYS = ("guide_ctrl", "guide_roots", "guide_normals", "guide_uv", "strands", "child_guide_w")


@dataclass
class CanonicalGroom:
    guide_ctrl: np.ndarray
    guide_roots: np.ndarray
    guide_normals: np.ndarray
    guide_uv: np.ndarray
    strands: np.ndarray
    child_guide_idx: np.ndarray
    child_guide_w: np.ndarray
    strand_layer: np.ndarray
    meta: dict = field(default_factory=dict)


def save_groom(groom: CanonicalGroom, stem: Path | str) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stem.with_suffix(".npz"), **{n: getattr(groom, n) for n in ARRAY_NAMES})
    stem.with_suffix(".json").write_text(json.dumps(groom.meta, indent=1), encoding="utf-8")


def load_groom(stem: Path | str) -> CanonicalGroom:
    stem = Path(stem)
    with np.load(stem.with_suffix(".npz")) as z:
        arrays = {n: z[n] for n in ARRAY_NAMES}
    meta_p = stem.with_suffix(".json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    return CanonicalGroom(**arrays, meta=meta)


def validate_groom(groom: CanonicalGroom, *, root_tolerance_m: float = 1e-4) -> list[str]:
    """Structural defects of a groom; an empty list means none were found."""
    problems: list[str] = []
    n_g = len(groom.guide_ctrl)
    n_s = len(groom.strands)
    for name in _GUIDE_ARRAYS:
        if len(getattr(groom, name)) != n_g:
            problems.append(f"{name}: {len(getattr(groom, name))} entries for {n_g} guides")
    for name in _STRAND_ARRAYS:
        if len(getattr(groom, name)) != n_s:
            problems.append(f"{name}: {len(getattr(groom, name))} entries for {n_s} strands")
    for name in _FLOAT_ARRAYS:
        bad = int((~np.isfinite(getattr(groom, name))).sum())
        if bad:
            problems.append(f"{name}: {bad} NaN or infinite values")
    if len(groom.guide_roots) == n_g and n_g:
        d = np.linalg.norm(np.nan_to_num(groom.guide_ctrl[:, 0, :] - groom.guide_roots), axis=1)
        off = int((d > root_tolerance_m).sum())
        if off:
            problems.append(f"{off} guide(s) detached from their root: first control point up to {d.max() * 1000:.3f} mm away")
    if len(groom.child_guide_idx) == n_s and n_s:
        idx = groom.child_guide_idx
        bad = int(((idx < 0) | (idx >= n_g)).any(axis=1).sum())
        if bad:
            problems.append(f"child_guide_idx: {bad} strands bound to a guide index outside 0..{n_g - 1}")
    if len(groom.child_guide_w) == n_s and n_s:
        w = np.nan_to_num(groom.child_guide_w)
        bad = int(((np.abs(w.sum(axis=1) - 1.0) > 1e-3) | (w < 0).any(axis=1)).sum())
        if bad:
            problems.append(f"child_guide_w: {bad} strands whose weights are negative or do not sum to 1")
    if len(groom.strand_layer) and int(groom.strand_layer.max()) > 3:
        problems.append(f"strand_layer: values above 3 (max {int(groom.strand_layer.max())})")
    return problems


def root_report(
    roots: np.ndarray,
    scalp_verts: np.ndarray,
    scalp_faces: np.ndarray,
    *,
    head_verts: np.ndarray | None = None,
    forbidden_vertex_mask: np.ndarray | None = None,
    tolerance_m: float = 1e-4,
) -> dict:
    """Measure how well roots sit on the scalp: exact distance to the scalp surface, and forbidden placements.

    ``forbidden_vertex_mask`` marks head vertices no follicle may grow from (the ear pinnae); a root is
    counted when its nearest head vertex is marked. This is a measurement, unlike the constant
    ``root_drift_mm: 0.0`` the expansion writes into its metadata.
    """
    from scipy.spatial import cKDTree

    from moppet.hair.canonical_scalp import point_to_scalp_surface_distance

    roots = np.asarray(roots, dtype=np.float32)
    d = point_to_scalp_surface_distance(roots, scalp_verts, scalp_faces).astype(np.float64)
    rep: dict = {
        "n_roots": int(len(roots)),
        "tolerance_mm": tolerance_m * 1000.0,
        "detached_roots": int((d > tolerance_m).sum()),
        "distance_mm": {
            "median": float(np.median(d) * 1000.0),
            "p99": float(np.percentile(d, 99) * 1000.0),
            "max": float(d.max() * 1000.0),
        },
    }
    if head_verts is not None and forbidden_vertex_mask is not None:
        _, nn = cKDTree(np.asarray(head_verts, dtype=np.float64)).query(roots.astype(np.float64), k=1)
        rep["roots_on_forbidden_region"] = int(np.asarray(forbidden_vertex_mask, dtype=bool)[nn].sum())
    return rep


def export_loss_report(groom: CanonicalGroom, work_dir: Path | str) -> dict:
    """Round-trip a groom through the canonical file and through the compact ``.cbhair`` v2 bundle.

    Reports the largest position error and which attributes each form cannot hold. The canonical
    ``groom.npz`` is the source of truth; ``.cbhair`` v2 (float16, guides only) is a derived, lossy export.
    """
    from moppet.hair.hybrid_coupling import load_unified_cbhair_v2, save_unified_cbhair_v2

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    save_groom(groom, work_dir / "roundtrip")
    back = load_groom(work_dir / "roundtrip")
    npz_err = max(float(np.abs(getattr(back, n).astype(np.float64) - getattr(groom, n).astype(np.float64)).max()) for n in ARRAY_NAMES)
    n_g = len(groom.guide_ctrl)
    save_unified_cbhair_v2(
        work_dir / "roundtrip.cbhair",
        guide_ctrl=groom.guide_ctrl, guide_roots=groom.guide_roots, guide_normals=groom.guide_normals, guide_uv=groom.guide_uv,
        guide_albedo_lin=np.full((n_g, 3), 0.5, np.float32), guide_roughness=np.full((n_g,), 0.3, np.float32),
        head_center=groom.guide_roots.mean(axis=0), part_x_m=0.0, metadata={},
    )
    cb = load_unified_cbhair_v2(work_dir / "roundtrip.cbhair")
    return {
        "groom_npz": {"max_abs_error_mm": npz_err * 1000.0, "attributes_lost": [n for n in ARRAY_NAMES if getattr(back, n).dtype != getattr(groom, n).dtype]},
        "cbhair_v2": {
            "guide_ctrl_max_abs_error_mm": float(np.abs(cb["guide_ctrl"].astype(np.float64) - groom.guide_ctrl.astype(np.float64)).max() * 1000.0),
            "root_max_abs_error_mm": float(np.abs(cb["guide_roots"].astype(np.float64) - groom.guide_roots.astype(np.float64)).max() * 1000.0),
            "attributes_lost": [n for n in _STRAND_ARRAYS],
            "bytes": (work_dir / "roundtrip.cbhair").stat().st_size,
        },
    }
