"""G02 — High-resolution anatomical master geometry, confidence fields, mesh integrity, and calibrated surface evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


def umeyama_align(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    """Rigid (default, metric-preserving) or similarity Umeyama alignment mapping src -> dst."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = (xd.T @ xs) / max(len(src), 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = float(np.mean(np.sum(xs * xs, axis=1)))
        s = float(np.sum(D * np.diag(S)) / max(var_s, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def icp_rigid_align(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    max_iters: int = 25,
    trim_quantile: float = 0.85,
    with_scale: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Trimmed rigid (or similarity) ICP aligning visible head+neck surfaces in metres."""
    src = np.asarray(src_pts, dtype=np.float64).copy()
    dst = np.asarray(dst_pts, dtype=np.float64)
    tree = cKDTree(dst)
    # Initial centroid alignment
    shift = dst.mean(axis=0) - src.mean(axis=0)
    cur = src + shift[None, :]
    tot_scale = 1.0
    for _ in range(max_iters):
        dists, idx = tree.query(cur, k=1)
        cutoff = float(np.quantile(dists, trim_quantile))
        keep = dists <= max(cutoff, 1e-6)
        if keep.sum() < 20:
            break
        s, R, t = umeyama_align(cur[keep], dst[idx[keep]], with_scale=with_scale)
        cur = s * (cur @ R.T) + t[None, :]
        tot_scale *= s
        if abs(s - 1.0) < 1e-5 and float(np.linalg.norm(t)) < 1e-5:
            break
    return cur, {"with_scale": with_scale, "scale_factor": round(tot_scale, 5)}


def point_to_triangle_surface_mm(points: np.ndarray, verts: np.ndarray, faces: np.ndarray, *, k_tris: int = 12) -> np.ndarray:
    """Exact Ericson point-to-triangle closest surface distance (mm) via k-nearest triangle centroids."""
    pts = np.asarray(points, dtype=np.float64)
    tris = np.asarray(verts, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    centroids = tris.mean(axis=1)
    k = min(k_tris, len(tris))
    _, idxs = cKDTree(centroids).query(pts, k=k)
    if k == 1:
        idxs = idxs[:, None]
    A = tris[idxs, 0]
    B = tris[idxs, 1]
    C = tris[idxs, 2]
    P = pts[:, None, :]

    ab = B - A
    ac = C - A
    ap = P - A
    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)
    bp = P - B
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)
    cp = P - C
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    mA = (d1 <= 0.0) & (d2 <= 0.0)
    mB = (d3 >= 0.0) & (d4 <= d3)
    mAB = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = np.clip(d1 / (d1 - d3 + 1e-18), 0.0, 1.0)[..., None]
    mC = (d6 >= 0.0) & (d5 <= d6)
    mAC = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = np.clip(d2 / (d2 - d6 + 1e-18), 0.0, 1.0)[..., None]
    mBC = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-18), 0.0, 1.0)[..., None]

    denom = 1.0 / (va + vb + vc + 1e-18)
    out = A + ab * (vb * denom)[..., None] + ac * (vc * denom)[..., None]
    out = np.where(mBC[..., None], B + (C - B) * w_bc, out)
    out = np.where(mAC[..., None], A + ac * w_ac, out)
    out = np.where(mC[..., None], C, out)
    out = np.where(mAB[..., None], A + ab * v_ab, out)
    out = np.where(mB[..., None], B, out)
    out = np.where(mA[..., None], A, out)
    return np.linalg.norm(P - out, axis=-1).min(axis=1) * 1000.0


def evaluate_surface_accuracy_mm(
    pred_verts: np.ndarray,
    gt_verts: np.ndarray,
    *,
    gt_faces: np.ndarray | None = None,
    pred_faces: np.ndarray | None = None,
    head_z_span_m: float = 0.28,
    visible_only_front_hemisphere: bool = True,
    with_scale: bool = False,
) -> dict[str, Any]:
    """Evaluate aligned visible-surface error (mm) on calibrated GT head+neck meshes (G02 exit gate).

    When `gt_faces` (and optionally `pred_faces`) are supplied, computes exact bidirectional
    point-to-triangle surface distance (avoiding coarse-triangle vertex discretization bias).
    Published metrics: median_mm, p95_mm, mean_mm, coverage_pct, alignment_method, scale_factor.
    """
    pv = np.asarray(pred_verts, dtype=np.float64)
    gv = np.asarray(gt_verts, dtype=np.float64)
    p_zmax = float(pv[:, 2].max())
    g_zmax = float(gv[:, 2].max())

    p_head_mask = pv[:, 2] >= p_zmax - head_z_span_m
    g_head_mask = gv[:, 2] >= g_zmax - head_z_span_m
    p_head = pv[p_head_mask]
    g_head = gv[g_head_mask]
    if visible_only_front_hemisphere:
        # Anterior face + lateral cheeks + ears + anterior neck (y <= median_y + 0.04m in Blender -Y forward)
        p_ymed = float(np.median(p_head[:, 1]))
        g_ymed = float(np.median(g_head[:, 1]))
        p_vis_mask = p_head_mask & (pv[:, 1] <= p_ymed + 0.04)
        g_vis_mask = g_head_mask & (gv[:, 1] <= g_ymed + 0.04)
        p_vis = pv[p_vis_mask]
        g_vis = gv[g_vis_mask]
    else:
        p_vis_mask, g_vis_mask = p_head_mask, g_head_mask
        p_vis, g_vis = p_head, g_head

    # Subsample evenly for fast deterministic ICP if dense
    p_icp = p_vis[:: max(1, len(p_vis) // 4000)]
    g_icp = g_vis[:: max(1, len(g_vis) // 4000)]
    p_aligned_sub, align_meta = icp_rigid_align(p_icp, g_icp, max_iters=30, with_scale=with_scale)
    # Apply same transform to full mesh via final exact rigid fit
    s, R, t = umeyama_align(p_icp, p_aligned_sub, with_scale=with_scale)
    p_aligned = s * (p_vis @ R.T) + t[None, :]
    pv_aligned_all = s * (pv @ R.T) + t[None, :]

    # Bidirectional exact point-to-surface distances when faces are provided; vertex-to-vertex fallback otherwise
    if gt_faces is not None and len(gt_faces) > 0:
        gf = np.asarray(gt_faces, dtype=np.int64)
        gf_head = gf[g_head_mask[gf].all(axis=1)]
        d_p2g_mm = point_to_triangle_surface_mm(p_aligned, gv, gf_head if len(gf_head) else gf)
        dist_mode = "bidirectional_point_to_triangle_surface"
    else:
        d_p2g_mm = cKDTree(g_vis).query(p_aligned, k=1)[0] * 1000.0
        dist_mode = "bidirectional_nearest_vertex"

    if pred_faces is not None and len(pred_faces) > 0:
        pf = np.asarray(pred_faces, dtype=np.int64)
        pf_head = pf[p_head_mask[pf].all(axis=1)]
        d_g2p_mm = point_to_triangle_surface_mm(g_vis, pv_aligned_all, pf_head if len(pf_head) else pf)
    else:
        d_g2p_mm = cKDTree(p_aligned).query(g_vis, k=1)[0] * 1000.0

    sym_mm = np.concatenate([d_p2g_mm, d_g2p_mm])
    coverage_2mm = float((d_g2p_mm <= 2.0).mean() * 100.0)
    coverage_4mm = float((d_g2p_mm <= 4.0).mean() * 100.0)

    med = float(np.median(sym_mm))
    p95 = float(np.percentile(sym_mm, 95))
    return {
        "alignment_method": "trimmed_similarity_icp" if with_scale else "trimmed_rigid_metric_icp",
        "distance_method": dist_mode,
        "scale_factor": align_meta["scale_factor"],
        "pred_visible_verts": int(len(p_vis)),
        "gt_visible_verts": int(len(g_vis)),
        "median_mm": round(med, 4),
        "p95_mm": round(p95, 4),
        "mean_mm": round(float(np.mean(sym_mm)), 4),
        "coverage_le_2mm_pct": round(coverage_2mm, 2),
        "coverage_le_4mm_pct": round(coverage_4mm, 2),
        "passed_g02_gate": bool(med <= 1.5 and p95 <= 4.0),
    }


def check_mesh_integrity_arrays(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    rest_verts: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify G02 mesh integrity: finite vertices, non-degenerate faces, edge manifoldness, connected components, proportions, and zero folds."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    non_finite = int((~np.isfinite(v)).any(axis=1).sum())
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    cross = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    degenerate = int((areas < 1e-10).sum())

    flipped_vs_rest = 0
    if rest_verts is not None and len(rest_verts) == len(v):
        rv = np.asarray(rest_verts, dtype=np.float64)
        rn = np.cross(rv[f[:, 1]] - rv[f[:, 0]], rv[f[:, 2]] - rv[f[:, 0]])
        rn_norm = np.linalg.norm(rn, axis=1, keepdims=True)
        cn_norm = np.linalg.norm(cross, axis=1, keepdims=True)
        valid_n = (rn_norm[:, 0] > 1e-12) & (cn_norm[:, 0] > 1e-12)
        if np.any(valid_n):
            dots = np.sum((rn[valid_n] / rn_norm[valid_n]) * (cross[valid_n] / cn_norm[valid_n]), axis=1)
            flipped_vs_rest = int((dots < 0.0).sum())

    # Edge manifoldness count (edges shared by >2 faces)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges_sorted = np.sort(edges, axis=1)
    _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    non_manifold_edges = int((counts > 2).sum())
    open_boundary_edges = int((counts == 1).sum())

    # Connected components via BFS on vertex adjacency
    n_v = len(v)
    adj: list[list[int]] = [[] for _ in range(n_v)]
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    visited = np.zeros(n_v, dtype=bool)
    comp_sizes: list[int] = []
    for start in range(n_v):
        if visited[start] or not adj[start]:
            continue
        stack = [start]
        visited[start] = True
        sz = 0
        while stack:
            cur = stack.pop()
            sz += 1
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        comp_sizes.append(sz)
    comp_sizes.sort(reverse=True)

    # Anatomical proportion sanity check (head height 0.16..0.30m, width 0.11..0.22m)
    z_max = float(v[:, 2].max())
    hv = v[v[:, 2] >= z_max - 0.25]
    head_w = float(hv[:, 0].max() - hv[:, 0].min()) if len(hv) else 0.0
    head_d = float(hv[:, 1].max() - hv[:, 1].min()) if len(hv) else 0.0
    proportions_plausible = bool(0.11 <= head_w <= 0.24 and 0.14 <= head_d <= 0.28)

    passed = bool(
        non_finite == 0
        and degenerate == 0
        and non_manifold_edges == 0
        and flipped_vs_rest == 0
        and len(comp_sizes) <= 1
        and proportions_plausible
    )
    return {
        "vertex_count": int(n_v),
        "triangle_count": int(len(f)),
        "non_finite_vertices": non_finite,
        "degenerate_faces": degenerate,
        "flipped_faces_vs_rest": flipped_vs_rest,
        "non_manifold_edges": non_manifold_edges,
        "open_boundary_edges": open_boundary_edges,
        "connected_components": len(comp_sizes),
        "largest_component_verts": comp_sizes[0] if comp_sizes else 0,
        "head_width_m": round(head_w, 4),
        "head_depth_m": round(head_d, 4),
        "proportions_plausible": proportions_plausible,
        "passed": passed,
    }


def compute_vertex_confidence_and_regions(
    verts: np.ndarray,
    faces: np.ndarray,
    eye_sockets: dict[str, Any],
    observed_view_kinds: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Emit per-vertex observation confidence [0..1] and integer anatomical region labels (G02 deliverable)."""
    v = np.asarray(verts, dtype=np.float64)
    n_v = len(v)
    lc = np.asarray(eye_sockets["left"]["center"], dtype=np.float64)
    rc = np.asarray(eye_sockets["right"]["center"], dtype=np.float64)
    eye_mid = 0.5 * (lc + rc)
    ipd = max(float(np.linalg.norm(lc - rc)), 0.04)

    # Region IDs: 0=body, 1=cranium/scalp, 2=forehead, 3=orbital/eyelids, 4=nose/nostrils,
    #             5=cheeks/zygoma, 6=lips/perioral, 7=chin/jaw, 8=ears, 9=neck/scm
    labels = np.zeros(n_v, dtype=np.uint8)
    z = v[:, 2]
    x = v[:, 0]
    y = v[:, 1]
    in_head = z >= eye_mid[2] - 2.35 * ipd
    labels[in_head & (z < eye_mid[2] - 1.35 * ipd)] = 9  # neck/SCM
    labels[in_head & (z >= eye_mid[2] + 0.55 * ipd)] = 1  # cranium/scalp
    labels[in_head & (y > eye_mid[1] + 0.45 * ipd) & (z >= eye_mid[2] - 1.35 * ipd)] = 1  # rear cranium
    front = in_head & (y <= eye_mid[1] + 0.45 * ipd) & (z >= eye_mid[2] - 1.35 * ipd)
    labels[front & (z >= eye_mid[2] + 0.25 * ipd) & (z < eye_mid[2] + 0.85 * ipd)] = 2  # forehead
    labels[front & (z < eye_mid[2] - 0.55 * ipd)] = 7  # chin/jaw
    labels[front & (z >= eye_mid[2] - 0.55 * ipd) & (z < eye_mid[2] + 0.25 * ipd)] = 5  # cheeks/zygoma
    # Nose
    nose_m = front & (np.abs(x) < 0.36 * ipd) & (z >= eye_mid[2] - 0.62 * ipd) & (z <= eye_mid[2] + 0.12 * ipd) & (y < eye_mid[1] - 0.02 * ipd)
    labels[nose_m] = 4
    # Lips
    lip_m = front & (np.abs(x) < 0.54 * ipd) & (z >= eye_mid[2] - 1.08 * ipd) & (z <= eye_mid[2] - 0.62 * ipd) & (y < eye_mid[1] - 0.02 * ipd)
    labels[lip_m] = 6
    # Orbital / eyelids
    for side in ("left", "right"):
        ec = np.asarray(eye_sockets[side]["center"], dtype=np.float64)
        er = float(eye_sockets[side]["radius"])
        labels[np.linalg.norm(v - ec[None, :], axis=1) < er * 1.95] = 3
    # Ears
    ear_m = in_head & (np.abs(x) > 0.98 * ipd) & (z >= eye_mid[2] - 0.85 * ipd) & (z <= eye_mid[2] + 0.35 * ipd)
    labels[ear_m] = 8

    # Per-vertex observation confidence driven by actual observed view directions
    # Compute smooth vertex normals
    v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    view_dirs = {
        "front": np.array([0.0, -1.0, 0.0]),
        "three_quarter_left": np.array([0.67, -0.74, 0.0]),
        "three_quarter_right": np.array([-0.67, -0.74, 0.0]),
        "profile_left": np.array([1.0, 0.0, 0.0]),
        "profile_right": np.array([-1.0, 0.0, 0.0]),
        "back": np.array([0.0, 1.0, 0.0]),
        "three_quarter_back_left": np.array([0.67, 0.74, 0.0]),
        "three_quarter_back_right": np.array([-0.67, 0.74, 0.0]),
    }
    conf = np.full(n_v, 0.15, dtype=np.float32)  # unobserved inferred floor
    for vk in observed_view_kinds:
        d = view_dirs.get(vk)
        if d is None:
            continue
        ndot = np.clip((vn @ d).astype(np.float32), 0.0, 1.0)
        conf = np.maximum(conf, ndot)

    region_legend = {
        "body": 0, "cranium_scalp": 1, "forehead": 2, "orbital_eyelids": 3,
        "nose_nostrils": 4, "cheeks_zygoma": 5, "lips_perioral": 6,
        "chin_jaw": 7, "ears": 8, "neck_scm": 9,
    }
    return np.clip(conf, 0.0, 1.0), labels, region_legend


def refine_anatomical_secondary_forms(
    verts: np.ndarray,
    faces: np.ndarray,
    eye_sockets: dict[str, Any],
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """Enhance subtle, anatomically faithful secondary relief on neck SCM tendons, orbital rim,
    and nasolabial/philtrum transitions without imposing a generic face or destroying asymmetry.

    Bounded to <= 1.2 mm max displacement so calibrated identity accuracy is preserved while neutral clay
    renders exhibit crisp 2027 AAA anatomical definition (especially neck SCM/clavicle & orbital rim).
    """
    v = np.asarray(verts, dtype=np.float64).copy()
    if strength <= 0.0:
        return v.astype(np.float32)

    lc = np.asarray(eye_sockets["left"]["center"], dtype=np.float64)
    rc = np.asarray(eye_sockets["right"]["center"], dtype=np.float64)
    eye_mid = 0.5 * (lc + rc)
    ipd = max(float(np.linalg.norm(lc - rc)), 0.04)

    # Smooth unit vertex normals
    v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    disp = np.zeros(len(v), dtype=np.float64)

    # 1. Bilateral Sternocleidomastoid (SCM) neck tendon ridges running from mastoid behind ear -> sternal notch!
    #    Addresses G00 finding: weak neck anatomical definition.
    z_top_neck = eye_mid[2] - 0.85 * ipd
    z_bot_neck = eye_mid[2] - 2.65 * ipd
    t_neck = np.clip((z_top_neck - v[:, 2]) / max(z_top_neck - z_bot_neck, 1e-4), 0.0, 1.0)
    in_neck = (v[:, 2] < z_top_neck) & (v[:, 2] > z_bot_neck) & (v[:, 1] < eye_mid[1] + 0.55 * ipd)
    for sign in (-1.0, 1.0):
        # Line from mastoid (sign * 0.92 * ipd, y_ear) down to sternal notch (sign * 0.14 * ipd, y_front_neck)
        x_scm = sign * ipd * (0.92 * (1.0 - t_neck) + 0.14 * t_neck)
        dx = (v[:, 0] - x_scm) / (0.19 * ipd)
        # Mild ridge along SCM belly + subtle suprasternal hollow between the two heads
        env_z = np.sin(np.pi * t_neck) ** 0.8
        ridge = np.exp(-0.5 * dx * dx) * env_z * in_neck
        disp += 0.0011 * strength * ridge

    # Subtle suprasternal notch & laryngeal prominence (anterior midline neck)
    mid_neck = in_neck & (v[:, 1] < eye_mid[1] + 0.05 * ipd)
    dx_mid = v[:, 0] / (0.18 * ipd)
    notch_z = (t_neck - 0.86) / 0.12
    disp -= 0.0009 * strength * np.exp(-0.5 * (dx_mid * dx_mid + notch_z * notch_z)) * mid_neck

    # 2. Subtle supraorbital brow ridge & zygomatic malar definition (<= 0.55 mm)
    for sign in (-1.0, 1.0):
        ec = lc if sign > 0 else rc
        # Supraorbital arch
        dx_o = (v[:, 0] - ec[0]) / (0.42 * ipd)
        dz_o = (v[:, 2] - (ec[2] + 0.27 * ipd)) / (0.12 * ipd)
        dy_o = (v[:, 1] - (ec[1] - 0.12 * ipd)) / (0.28 * ipd)
        disp += 0.00055 * strength * np.exp(-0.5 * (dx_o * dx_o + dz_o * dz_o + dy_o * dy_o))

    # 3. Philtrum columns + gentle midline philtral dimple above upper lip (<= 0.45 mm)
    z_phil = eye_mid[2] - 0.72 * ipd
    dz_p = (v[:, 2] - z_phil) / (0.11 * ipd)
    front_p = (v[:, 1] < eye_mid[1] - 0.10 * ipd)
    disp -= 0.00045 * strength * np.exp(-0.5 * ((v[:, 0] / (0.065 * ipd)) ** 2 + dz_p * dz_p)) * front_p
    for sign in (-1.0, 1.0):
        disp += 0.00032 * strength * np.exp(-0.5 * (((v[:, 0] - sign * 0.095 * ipd) / (0.055 * ipd)) ** 2 + dz_p * dz_p)) * front_p

    disp = np.clip(disp, -0.0012, 0.0012)
    v += vn * disp[:, None]
    return v.astype(np.float32)
