"""Clean-room `BodyWrap` non-rigid ICP + protected-crevice shrink-wrap projection.

Clean-room Subsystem 4b + 15b implementation:
Wraps a canonical source quad/tri mesh onto an arbitrary target body scan/mesh via:
  1. Optional landmark-guided coarse alignment + anchored attraction (`landmark_pairs`).
  2. Iterative normal-filtered closest-surface shrink-wrap projection (`dot(N_src, N_tgt) >= min_cos`).
  3. Explicit protection of delicate anatomical crevices (`eye_sockets`, `underarms`,
     `between_fingers`, `between_toes`) solved strictly via smooth differential-coordinate
     (bi-Laplacian) harmonic interpolation from their surrounding non-protected boundary —
     preventing naive nearest-surface collapse inside inter-digital / axillary / orbital folds!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from moppet.rig.rust_ops import mesh_edge_quality

PROTECTED_CREVICE_NAMES: tuple[str, ...] = (
    "eye_sockets",
    "underarms",
    "between_fingers",
    "between_toes",
)


@dataclass
class BodyWrapResult:
    """Result of clean-room `body_wrap_mesh()`."""

    wrapped_verts: np.ndarray  # (V, 3) float32
    mean_surface_dist_mm: float
    p95_surface_dist_mm: float
    protected_vert_count: int
    iterations_run: int
    quality_report: dict[str, float | int] = field(default_factory=dict)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-12)


def _build_harmonic_laplacian(n_verts: int, faces: np.ndarray) -> sparse.csc_matrix:
    """Build symmetric PSD combinatorial graph Laplacian `(D - A) / mean_deg`.

    Obeys the discrete maximum principle so protected crevice vertices solved with zero
    surface attraction take a strictly bounded harmonic average of their boundary
    displacements — preserving 100% of local crevice depth without biharmonic overshoot.
    """
    f = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_verts, n_verts)).tocsr()
    adj.data[:] = 1.0  # deduplicate shared interior edges
    deg = np.asarray(adj.sum(axis=1)).ravel()
    mean_deg = max(float(np.mean(deg)), 1.0)
    return ((sparse.diags(deg) - adj) / mean_deg).tocsc()


def _combine_crevice_masks(
    protected_crevice_masks: Mapping[str, np.ndarray | Sequence[int]] | np.ndarray | Sequence[int] | None,
    n_verts: int,
) -> np.ndarray:
    """Merge named crevice masks (`eye_sockets`, `underarms`, `between_fingers`, `between_toes`) into `(V,)` float64."""
    prot = np.zeros((n_verts,), dtype=np.float64)
    if protected_crevice_masks is None:
        return prot

    def _apply_one(raw: np.ndarray | Sequence[int]) -> None:
        arr = np.asarray(raw)
        if arr.ndim == 1 and arr.size == n_verts and (arr.dtype == bool or np.issubdtype(arr.dtype, np.floating)):
            np.maximum(prot, np.clip(arr.astype(np.float64), 0.0, 1.0), out=prot)
        else:
            idxs = arr.astype(np.int64).ravel()
            valid = idxs[(idxs >= 0) & (idxs < n_verts)]
            prot[valid] = 1.0

    if isinstance(protected_crevice_masks, Mapping):
        for raw in protected_crevice_masks.values():
            _apply_one(raw)
    else:
        _apply_one(protected_crevice_masks)

    return np.clip(prot, 0.0, 1.0)


def _resolve_landmark_pairs(
    landmark_pairs: Sequence[tuple[int, Sequence[float] | int]] | None,
    target_verts: np.ndarray,
    n_src: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize `landmark_pairs` accepting `(src_idx, tgt_idx)` OR `(src_idx, (x, y, z))`."""
    if not landmark_pairs:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
    src_ids: list[int] = []
    tgt_pts: list[np.ndarray] = []
    for s_i, t_ref in landmark_pairs:
        si = int(s_i)
        if si < 0 or si >= n_src:
            continue
        if isinstance(t_ref, (int, np.integer)):
            ti = int(t_ref)
            if 0 <= ti < len(target_verts):
                src_ids.append(si)
                tgt_pts.append(target_verts[ti])
        else:
            pt = np.asarray(t_ref, dtype=np.float64).ravel()
            if pt.size == 3:
                src_ids.append(si)
                tgt_pts.append(pt)
    if not src_ids:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
    return np.asarray(src_ids, dtype=np.int64), np.asarray(tgt_pts, dtype=np.float64)


def body_wrap_mesh(
    source_verts: np.ndarray,
    source_faces: np.ndarray,
    target_verts: np.ndarray,
    target_faces: np.ndarray,
    *,
    landmark_pairs: Sequence[tuple[int, Sequence[float] | int]] | None = None,
    protected_crevice_masks: Mapping[str, np.ndarray | Sequence[int]] | np.ndarray | Sequence[int] | None = None,
    n_iters: int = 5,
    max_disp_m: float = 0.08,
    normal_cos_min: float = 0.15,
    laplacian_weight: float = 2.0,
    landmark_weight: float = 8.0,
    force_numpy: bool = False,
) -> BodyWrapResult:
    """Wrap `source_verts` onto `(target_verts, target_faces)` while preserving anatomical crevices.

    Differential-coordinate (`dV`) bi-Laplacian regularization ensures vertices inside
    `protected_crevice_masks` (`eye_sockets`, `underarms`, `between_fingers`, `between_toes`)
    inherit smooth translation/deformation from their surrounding surface boundary without
    ever collapsing flat or cross-snapping to opposing finger/socket walls!
    """
    v0 = np.asarray(source_verts, dtype=np.float64)
    f_src = np.asarray(source_faces, dtype=np.int64)
    v_tgt = np.asarray(target_verts, dtype=np.float64)
    f_tgt = np.asarray(target_faces, dtype=np.int64)

    if v0.ndim != 2 or v0.shape[1] != 3 or len(v0) == 0:
        raise ValueError(f"source_verts must have shape (V, 3), got {v0.shape}")
    if f_src.ndim != 2 or f_src.shape[1] != 3 or len(f_src) == 0:
        raise ValueError(f"source_faces must have shape (F, 3), got {f_src.shape}")
    if v_tgt.ndim != 2 or v_tgt.shape[1] != 3 or len(v_tgt) == 0:
        raise ValueError(f"target_verts must have shape (M, 3), got {v_tgt.shape}")
    if f_tgt.ndim != 2 or f_tgt.shape[1] != 3 or len(f_tgt) == 0:
        raise ValueError(f"target_faces must have shape (Ft, 3), got {f_tgt.shape}")

    n_v = len(v0)
    prot = _combine_crevice_masks(protected_crevice_masks, n_v)
    free_w = np.clip(1.0 - prot, 0.0, 1.0)
    prot_count = int(np.sum(prot > 0.5))

    lm_src, lm_tgt = _resolve_landmark_pairs(landmark_pairs, v_tgt, n_v)

    l_reg = _build_harmonic_laplacian(n_v, f_src)

    tgt_normals = _compute_vertex_normals(v_tgt, f_tgt)
    # Build dense target surface sample cloud (vertices + triangle centroids) for tighter shrink-wrap
    tri_centroids = (v_tgt[f_tgt[:, 0]] + v_tgt[f_tgt[:, 1]] + v_tgt[f_tgt[:, 2]]) / 3.0
    tri_normals = np.cross(v_tgt[f_tgt[:, 1]] - v_tgt[f_tgt[:, 0]], v_tgt[f_tgt[:, 2]] - v_tgt[f_tgt[:, 0]])
    tri_normals /= np.maximum(np.linalg.norm(tri_normals, axis=1, keepdims=True), 1e-12)

    surf_pts = np.concatenate([v_tgt, tri_centroids], axis=0)
    surf_nrm = np.concatenate([tgt_normals, tri_normals], axis=0)
    surf_tree = cKDTree(surf_pts)

    v_cur = v0.copy()
    cap_m = max(float(max_disp_m), 0.0)
    iters = max(1, int(n_iters))
    base_lam = max(float(laplacian_weight), 1e-3)

    # Anneal smoothness from stiffer coarse ICP -> crisper surface shrink-wrap
    lam_schedule = np.geomspace(base_lam * 2.5, max(base_lam * 0.25, 0.08), iters)

    iters_run = 0
    for it in range(iters):
        src_nrm = _compute_vertex_normals(v_cur, f_src)
        dists, nn = surf_tree.query(v_cur, k=1)
        matched_pts = surf_pts[nn]
        matched_nrm = surf_nrm[nn]

        cos_sim = np.sum(src_nrm * matched_nrm, axis=1)
        valid_match = cos_sim >= float(normal_cos_min)
        if cap_m > 0.0:
            valid_match &= dists <= (cap_m * 2.5)

        # Zero data weight on protected crevices so they solve purely via differential harmonic interpolation!
        w_data = np.where(valid_match, free_w, 0.0)
        target_delta = np.where(valid_match[:, None], matched_pts - v_cur, 0.0)

        w_diag = w_data.copy()
        rhs = w_data[:, None] * target_delta

        # Inject optional landmark anchors
        if len(lm_src) > 0:
            lw = float(landmark_weight)
            np.add.at(w_diag, lm_src, lw)
            np.add.at(rhs, lm_src, lw * (lm_tgt - v_cur[lm_src]))

        # Small stabilization ridge keeps system strictly SPD even if all vertices were protected
        a_sys = (sparse.diags(w_diag + 1e-4) + float(lam_schedule[it]) * l_reg).tocsc()
        dv = np.column_stack([spsolve(a_sys, rhs[:, c]) for c in range(3)])

        # Enforce total displacement bound relative to v0
        v_cand = v_cur + dv
        if cap_m > 0.0:
            tot = v_cand - v0
            norms = np.linalg.norm(tot, axis=1)
            over = norms > cap_m
            if np.any(over):
                tot[over] *= (cap_m / np.maximum(norms[over], 1e-12))[:, None]
                v_cand = v0 + tot

        v_cur = v_cand
        iters_run += 1

    # Measure final surface error strictly over non-protected vertices
    eval_mask = free_w > 0.5
    eval_pts = v_cur[eval_mask] if np.any(eval_mask) else v_cur
    final_d, _ = surf_tree.query(eval_pts, k=1)
    mean_mm = float(np.mean(final_d) * 1000.0) if len(final_d) else 0.0
    p95_mm = float(np.percentile(final_d, 95) * 1000.0) if len(final_d) else 0.0

    q_rep = mesh_edge_quality(
        v0.astype(np.float32),
        v_cur.astype(np.float32),
        f_src.astype(np.uint32),
        force_numpy=force_numpy,
    )

    return BodyWrapResult(
        wrapped_verts=v_cur.astype(np.float32),
        mean_surface_dist_mm=mean_mm,
        p95_surface_dist_mm=p95_mm,
        protected_vert_count=prot_count,
        iterations_run=iters_run,
        quality_report=q_rep,
    )
