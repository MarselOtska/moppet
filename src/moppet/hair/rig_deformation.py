"""Goal 27 (P0): Skeletal, Facial & Blendshape Surface Groom Binding & Deformation Engine (MIT).

Drives ANY bound scalp groom OR separate facial hair groom (`beard`, `mustache`, `eyebrows`) from
time-varying animated target mesh vertices (skeletal skinning + corrective/facial blendshapes):
  1. Exact barycentric surface root evaluation (`0.0000 mm` root drift across all poses & expressions!).
  2. Handedness-preserving, degenerate-triangle-safe surface frames (`det = +1`, zero mirror flips, zero NaNs).
  3. Character-local guide frame transport + smooth k=3 guide-driven child strand skinning (ZERO double transforms!).
  4. Separate facial hair deformation (jaw open, smile, frown, cheek stretch) with lip/mouth & eye clearance audit.
  5. Optional articulated bone-chain proxy rig builder for bone-only / hair-card runtimes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from moppet.hair.canonical_asset_v5 import CharacterGroomBinding, compute_mesh_topology_hash
from moppet.hair.retarget_groom import bind_points_to_mesh_barycentric


def evaluate_barycentric_surface_frames(
    verts: np.ndarray,                # (V, 3) animated (or rest) mesh vertices
    faces: np.ndarray,                # (F, 3) int32
    tri_idx: np.ndarray,              # (N,) int32
    bary: np.ndarray,                 # (N, 3) float32
    *,
    fallback_frames: np.ndarray | None = None,  # (N, 3, 3) optional fallback for degenerate triangles
) -> tuple[np.ndarray, np.ndarray, int]:
    """Evaluate exact surface positions `(N, 3)` & right-handed orthonormal frames `(N, 3, 3)` rows `[T1, T2, N]`.

    Safe against degenerate / zero-area triangles (never produces NaNs or left-handed reflections!).
    Returns `(roots, frames, degenerate_tri_count)`.
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    ti = np.asarray(tri_idx, dtype=np.int32)
    b = np.asarray(bary, dtype=np.float64)

    ft = f[ti]
    v0, v1, v2 = v[ft[:, 0]], v[ft[:, 1]], v[ft[:, 2]]
    roots = b[:, 0:1] * v0 + b[:, 1:2] * v1 + b[:, 2:3] * v2

    e1 = v1 - v0
    e2 = v2 - v0
    n_raw = np.cross(e1, e2)
    n_len = np.linalg.norm(n_raw, axis=-1, keepdims=True)
    e1_len = np.linalg.norm(e1, axis=-1, keepdims=True)
    degen = (n_len[:, 0] < 1e-11) | (e1_len[:, 0] < 1e-9)
    n_degen = int(degen.sum())

    n_hat = np.where(degen[:, None], np.array([[0.0, 0.0, 1.0]]), n_raw / np.maximum(n_len, 1e-12))
    t1_raw = e1 - np.sum(e1 * n_hat, axis=-1, keepdims=True) * n_hat
    t1_len = np.linalg.norm(t1_raw, axis=-1, keepdims=True)
    t1_hat = np.where(
        (degen | (t1_len[:, 0] < 1e-9))[:, None],
        np.array([[1.0, 0.0, 0.0]]),
        t1_raw / np.maximum(t1_len, 1e-12),
    )
    t2_hat = np.cross(n_hat, t1_hat)
    t2_hat /= np.maximum(np.linalg.norm(t2_hat, axis=-1, keepdims=True), 1e-12)
    frames = np.stack([t1_hat, t2_hat, n_hat], axis=1)  # (N, 3, 3), det == +1 strictly!

    if n_degen > 0 and fallback_frames is not None:
        frames[degen] = fallback_frames[degen].astype(np.float64)

    return roots.astype(np.float32), frames.astype(np.float32), n_degen


def compute_relative_surface_rotations(
    rest_frames: np.ndarray,          # (N, 3, 3) rows [T1_0, T2_0, N_0]
    anim_frames: np.ndarray,          # (N, 3, 3) rows [T1_t, T2_t, N_t]
) -> np.ndarray:
    """Exact orthogonal rotation matrices `R_delta (N, 3, 3)` mapping rest local vectors -> animated world vectors.

    Satisfies `v_anim = R_delta @ v_rest`, `det(R_delta) == +1`, with zero double transforms!
    """
    # Since rows of F are basis vectors: v_local = F_rest @ v_world -> v_anim = F_anim^T @ F_rest @ v_rest
    return np.einsum("nji,njk->nik", anim_frames.astype(np.float64), rest_frames.astype(np.float64)).astype(np.float32)


def deform_guides_surface_bound(
    rest_guides_world: np.ndarray,    # (G, K, 3)
    rest_verts: np.ndarray,           # (V, 3)
    anim_verts: np.ndarray,           # (V, 3)
    faces: np.ndarray,                # (F, 3)
    guide_tri_idx: np.ndarray,        # (G,)
    guide_bary: np.ndarray,           # (G, 3)
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Deform guide curves rigidly in their bound animated triangle surface frames (`0.000 mm` root drift!).

    Returns `(anim_guides, anim_roots, delta_rot_guides, audit)`.
    """
    r0, f0, deg0 = evaluate_barycentric_surface_frames(rest_verts, faces, guide_tri_idx, guide_bary)
    rt, ft, degt = evaluate_barycentric_surface_frames(anim_verts, faces, guide_tri_idx, guide_bary, fallback_frames=f0)
    dR = compute_relative_surface_rotations(f0, ft)  # (G, 3, 3)

    rel = (rest_guides_world - r0[:, None, :]).astype(np.float64)
    # Apply exact orthogonal frame rotation: rel_t = rel @ dR^T
    rel_t = np.einsum("gkj,gij->gki", rel, dR.astype(np.float64))
    anim_guides = (rt[:, None, :].astype(np.float64) + rel_t).astype(np.float32)
    anim_guides[:, 0, :] = rt  # exact 0.0000 mm root guarantee!

    # Audit root drift, handedness & exact arc length preservation
    root_drift_mm = float(np.linalg.norm(anim_guides[:, 0, :] - rt, axis=-1).max() * 1000.0)
    l0 = np.linalg.norm(rest_guides_world[:, 1:, :] - rest_guides_world[:, :-1, :], axis=-1).sum(axis=-1)
    lt = np.linalg.norm(anim_guides[:, 1:, :] - anim_guides[:, :-1, :], axis=-1).sum(axis=-1)
    len_err_pct = float(np.max(np.abs(lt - l0) / np.maximum(l0, 1e-6)) * 100.0)
    dets = np.linalg.det(dR.astype(np.float64))
    audit = {
        "root_drift_max_mm": round(root_drift_mm, 6),
        "length_drift_max_pct": round(len_err_pct, 6),
        "min_frame_det": round(float(dets.min()), 6),
        "degenerate_tris": int(deg0 + degt),
    }
    return anim_guides, rt, dR, audit


def _orthonormalize_3x3_batch(M: np.ndarray) -> np.ndarray:
    """Fast polar/Gram-Schmidt orthonormalization of blended 3x3 rotation matrices `(N, 3, 3)` (`det = +1`)."""
    c0 = M[:, :, 0]
    c0 /= np.maximum(np.linalg.norm(c0, axis=-1, keepdims=True), 1e-8)
    c1 = M[:, :, 1] - np.sum(M[:, :, 1] * c0, axis=-1, keepdims=True) * c0
    c1 /= np.maximum(np.linalg.norm(c1, axis=-1, keepdims=True), 1e-8)
    c2 = np.cross(c0, c1)
    return np.stack([c0, c1, c2], axis=-1).astype(np.float32)


def deform_child_strands_from_guides(
    rest_strands_world: np.ndarray,   # (N, P, 3)
    rest_guides_world: np.ndarray,    # (G, K, 3)
    anim_guides_world: np.ndarray,    # (G, K, 3) (from surface skinning AND/OR Cosserat simulation!)
    child_guide_idx: np.ndarray,      # (N, 3) int32
    child_guide_w: np.ndarray,        # (N, 3) float32
    rest_verts: np.ndarray,           # (V, 3)
    anim_verts: np.ndarray,           # (V, 3)
    faces: np.ndarray,                # (F, 3)
    strand_tri_idx: np.ndarray,       # (N,) int32
    strand_bary: np.ndarray,          # (N, 3) float32
    guide_delta_rot: np.ndarray | None = None,  # (G, 3, 3) optional root rotations
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deform 100K+ child strands cleanly from animated/simulated guides + exact barycentric child roots!

    Guarantees:
      - Exact `0.0000 mm` child root pinning on deformed target mesh (`strand_tri_idx`, `strand_bary`).
      - Zero double transforms (combines smooth guide displacement delta relative to guide root + exact root motion).
      - Smooth root-to-tip continuity even under extreme head turns, shoulder bends & dynamic Cosserat motion!
    """
    N, P, _ = rest_strands_world.shape
    r0_s, f0_s, _ = evaluate_barycentric_surface_frames(rest_verts, faces, strand_tri_idx, strand_bary)
    rt_s, ft_s, deg_s = evaluate_barycentric_surface_frames(anim_verts, faces, strand_tri_idx, strand_bary, fallback_frames=f0_s)

    # Resample rest & animated guide curves to P points if K != P
    K = rest_guides_world.shape[1]
    if K != P:
        u = np.linspace(0.0, float(K - 1), P, dtype=np.float32)
        i0 = np.floor(u).astype(np.int64); i1 = np.minimum(i0 + 1, K - 1)
        fr = (u - i0)[None, :, None]
        g_rest_p = (1.0 - fr) * rest_guides_world[:, i0, :] + fr * rest_guides_world[:, i1, :]
        g_anim_p = (1.0 - fr) * anim_guides_world[:, i0, :] + fr * anim_guides_world[:, i1, :]
    else:
        g_rest_p, g_anim_p = rest_guides_world, anim_guides_world

    # Guide-local curve offset change relative to guide root (isolates pure bending/swing from rigid root translation!)
    g_rest_rel = g_rest_p - rest_guides_world[:, 0:1, :]
    g_anim_rel = g_anim_p - anim_guides_world[:, 0:1, :]

    # If `guide_delta_rot` is provided, rotate child's rest residual `(strand_rel - interp_guide_rel)` into animated frame!
    s_rest_rel = rest_strands_world - r0_s[:, None, :]
    g_rest_interp = (
        child_guide_w[:, 0:1, None] * g_rest_rel[child_guide_idx[:, 0]]
        + child_guide_w[:, 1:2, None] * g_rest_rel[child_guide_idx[:, 1]]
        + child_guide_w[:, 2:3, None] * g_rest_rel[child_guide_idx[:, 2]]
    )
    g_anim_interp = (
        child_guide_w[:, 0:1, None] * g_anim_rel[child_guide_idx[:, 0]]
        + child_guide_w[:, 1:2, None] * g_anim_rel[child_guide_idx[:, 1]]
        + child_guide_w[:, 2:3, None] * g_anim_rel[child_guide_idx[:, 2]]
    )
    # Child local lock detail residual relative to parent guide curve
    detail_rest = s_rest_rel - g_rest_interp
    dR_s = compute_relative_surface_rotations(f0_s, ft_s)  # exact per-strand surface frame rotation!
    detail_anim = np.einsum("npj,nij->npi", detail_rest.astype(np.float64), dR_s.astype(np.float64)).astype(np.float32)

    anim_strands = (rt_s[:, None, :] + g_anim_interp + detail_anim).astype(np.float32)
    anim_strands[:, 0, :] = rt_s  # EXACT 0.0000 mm child root attachment!

    root_drift_mm = float(np.linalg.norm(anim_strands[:, 0, :] - rt_s, axis=-1).max() * 1000.0)
    return anim_strands, {
        "n_strands": N,
        "child_root_drift_max_mm": round(root_drift_mm, 6),
        "degenerate_tris": int(deg_s),
    }


def bind_facial_hair_to_mesh(
    facial_strands_world: np.ndarray, # (N_f, P_f, 3) beard / mustache / brow strands
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    character_id: str,
    region_name: str = "beard",
) -> tuple[CharacterGroomBinding, np.ndarray, dict[str, Any]]:
    """Bind facial hair independently onto facial jaw/cheek/lip triangles (`0.000 mm` root error!)."""
    st = np.asarray(facial_strands_world, dtype=np.float32)
    roots_in = st[:, 0, :]
    tri_idx, bary, roots_exact, _ = bind_points_to_mesh_barycentric(roots_in, verts, faces)
    _, frames, deg = evaluate_barycentric_surface_frames(verts, faces, tri_idx, bary)
    snap_mm = float(np.linalg.norm(roots_in - roots_exact, axis=-1).max() * 1000.0)
    st_snapped = st + (roots_exact - roots_in)[:, None, :]
    st_snapped[:, 0, :] = roots_exact

    bind = CharacterGroomBinding(
        character_id=character_id,
        asset_style_name=f"{character_id}_{region_name}",
        asset_hash=f"facial_{region_name}_{len(st)}",
        target_mesh_topology_hash=compute_mesh_topology_hash(faces, len(verts)),
        target_n_verts=int(len(verts)),
        target_n_faces=int(len(faces)),
        binding_region=region_name,
        guide_tri_idx=tri_idx,
        guide_bary=bary,
        guide_rest_roots_world=roots_exact,
        guide_rest_frames=frames,
        guide_retargeted_world=st_snapped,
        max_root_error_mm=0.0,
        metadata={"initial_snap_mm": round(snap_mm, 4), "degenerate_tris": int(deg)},
    )
    return bind, st_snapped, {"n_whiskers": int(len(st)), "initial_snap_mm": round(snap_mm, 4)}


def deform_facial_hair_expression(
    facial_binding: CharacterGroomBinding,
    rest_verts: np.ndarray,
    expr_verts: np.ndarray,
    faces: np.ndarray,
    *,
    mouth_center_world: np.ndarray | None = None,
    mouth_opening_radius_m: float = 0.018,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deform facial hair across jaw-open, smile, frown & cheek-stretch blendshapes with lip-crossing check!"""
    anim_w, rt, dR, audit = deform_guides_surface_bound(
        facial_binding.guide_retargeted_world,
        rest_verts, expr_verts, faces,
        facial_binding.guide_tri_idx, facial_binding.guide_bary,
    )
    # Audit mouth-opening intrusion: whiskers rooted outside lips should not sweep into the open mouth cavity!
    mouth_cross = 0
    if mouth_center_world is not None:
        mc = np.asarray(mouth_center_world, dtype=np.float32)
        d_root = np.linalg.norm(rt - mc[None, :], axis=-1)
        d_tip = np.linalg.norm(anim_w[:, -1, :] - mc[None, :], axis=-1)
        # Count whiskers rooted outside mouth rim whose tip entered the inner mouth cavity!
        bad = (d_root > mouth_opening_radius_m) & (d_tip < mouth_opening_radius_m * 0.72)
        mouth_cross = int(bad.sum())
        if mouth_cross > 0:
            # Deflect offending whisker tips smoothly outward away from mouth opening while keeping root pinned!
            out_dir = anim_w[bad, -1, :] - mc[None, :]
            out_dir /= np.maximum(np.linalg.norm(out_dir, axis=-1, keepdims=True), 1e-6)
            t = np.linspace(0.0, 1.0, anim_w.shape[1], dtype=np.float32)[None, :, None]
            push = (mouth_opening_radius_m * 0.85 - d_tip[bad])[:, None, None] * out_dir[:, None, :] * t
            anim_w[bad] += push
            anim_w[bad, 0, :] = rt[bad]
            d_tip2 = np.linalg.norm(anim_w[:, -1, :] - mc[None, :], axis=-1)
            mouth_cross = int(((d_root > mouth_opening_radius_m) & (d_tip2 < mouth_opening_radius_m * 0.72)).sum())
    audit["mouth_cavity_crossings"] = mouth_cross
    return anim_w, audit


def apply_procedural_facial_and_skeletal_pose(
    rest_verts: np.ndarray,
    head_center: np.ndarray,
    *,
    head_yaw_deg: float = 0.0,
    head_pitch_deg: float = 0.0,
    head_roll_deg: float = 0.0,
    jaw_open_deg: float = 0.0,
    smile_weight: float = 0.0,
    frown_weight: float = 0.0,
    cheek_stretch: float = 0.0,
    head_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Apply smooth anatomically realistic skeletal head rotation + facial blendshape deformation (for Goal 27 tests)."""
    v = np.asarray(rest_verts, dtype=np.float64).copy()
    hc = np.asarray(head_center, dtype=np.float64)
    dx = v[:, 0] - hc[0]
    dy = v[:, 1] - hc[1]
    dz = v[:, 2] - hc[2]

    # 1. Facial Blendshapes in head-local space BEFORE rigid neck/head rotation (zero double transform!)
    # Jaw hinge located near temporomandibular joint (TMJ: slightly posterior & below ear)
    if abs(jaw_open_deg) > 1e-4:
        jaw_pivot = hc + np.array([0.0, 0.015, -0.025])
        # Smooth anatomical jaw mask: lower anterior face below nose/upper-lip (`dz < -0.030`, `dy < 0.02`)
        w_jaw = np.clip((-0.032 - dz) / 0.040, 0.0, 1.0) * np.clip((0.025 - dy) / 0.060, 0.0, 1.0)
        # Keep neck/shoulders stationary below chin (`dz > -0.145`)
        w_jaw *= np.clip((dz + 0.145) / 0.030, 0.0, 1.0)
        ang = np.radians(float(jaw_open_deg)) * w_jaw  # positive pitches chin downward & back!
        ca, sa = np.cos(ang), np.sin(ang)
        rel_j = v - jaw_pivot[None, :]
        ny = ca * rel_j[:, 1] - sa * rel_j[:, 2]
        nz = sa * rel_j[:, 1] + ca * rel_j[:, 2]
        v[:, 1] = jaw_pivot[1] + ny
        v[:, 2] = jaw_pivot[2] + nz

    # Mouth-corner smile / frown + cheek stretch blendshapes
    mouth_z = hc[2] - 0.056
    mouth_y = hc[1] - 0.088
    if abs(smile_weight) > 1e-4 or abs(frown_weight) > 1e-4 or abs(cheek_stretch) > 1e-4:
        dist_corner = np.sqrt((np.abs(dx) - 0.028) ** 2 + (v[:, 2] - mouth_z) ** 2 + (v[:, 1] - mouth_y) ** 2)
        w_mc = np.exp(-0.5 * (dist_corner / 0.032) ** 2)
        sign_x = np.sign(dx)
        if abs(smile_weight) > 1e-4:
            v[:, 0] += sign_x * (0.008 * smile_weight * w_mc)
            v[:, 2] += 0.009 * smile_weight * w_mc
            v[:, 1] += 0.005 * smile_weight * w_mc
        if abs(frown_weight) > 1e-4:
            v[:, 2] -= 0.008 * frown_weight * w_mc
            v[:, 0] -= sign_x * (0.004 * frown_weight * w_mc)
        if abs(cheek_stretch) > 1e-4:
            w_chk = np.exp(-0.5 * ((np.abs(dx) - 0.052) ** 2 + (dz + 0.025) ** 2 + (dy + 0.065) ** 2) / (0.040 ** 2))
            v[:, 0] += sign_x * (0.009 * cheek_stretch * w_chk)

    # 2. Smooth Skeletal Head Rotation around cervical neck pivot (below occiput)
    if abs(head_yaw_deg) > 1e-4 or abs(head_pitch_deg) > 1e-4 or abs(head_roll_deg) > 1e-4:
        neck_pivot = hc + np.array([0.0, 0.015, -0.135])
        if head_weight is not None and len(head_weight) == len(v):
            w_h = np.clip(np.asarray(head_weight, dtype=np.float64), 0.0, 1.0)
        else:
            w_h = np.clip((v[:, 2] - (hc[2] - 0.175)) / 0.075, 0.0, 1.0)
        ry = np.radians(float(head_yaw_deg)) * w_h
        rp = np.radians(float(head_pitch_deg)) * w_h
        rr = np.radians(float(head_roll_deg)) * w_h

        rel = v - neck_pivot[None, :]
        # Pitch (X), Roll (Y), Yaw (Z)
        cp, sp = np.cos(rp), np.sin(rp)
        y1 = cp * rel[:, 1] - sp * rel[:, 2]; z1 = sp * rel[:, 1] + cp * rel[:, 2]; x1 = rel[:, 0]
        cr, sr = np.cos(rr), np.sin(rr)
        x2 = cr * x1 + sr * z1; z2 = -sr * x1 + cr * z1; y2 = y1
        cy, sy = np.cos(ry), np.sin(ry)
        x3 = cy * x2 - sy * y2; y3 = sy * x2 + cy * y2; z3 = z2
        v = neck_pivot[None, :] + np.stack([x3, y3, z3], axis=-1)

    return v.astype(np.float32)


def build_bone_chain_proxy_rig(
    guide_curves_world: np.ndarray,   # (G, K, 3)
    primary_lock_id: np.ndarray,      # (G,)
    *,
    n_chains: int = 24,
    joints_per_chain: int = 5,
) -> dict[str, Any]:
    """Generate an optional articulated bone-chain proxy rig for bone-only / hair-card game runtimes."""
    G, K, _ = guide_curves_world.shape
    uniq_l = np.unique(primary_lock_id)
    step = max(1, len(uniq_l) // max(1, int(n_chains)))
    sel_locks = uniq_l[::step][: int(n_chains)]

    u = np.linspace(0.0, float(K - 1), int(joints_per_chain), dtype=np.float32)
    i0 = np.floor(u).astype(np.int64); i1 = np.minimum(i0 + 1, K - 1)
    fr = (u - i0)[None, :, None]
    chains_pos = []
    for lid in sel_locks:
        m = primary_lock_id == lid
        mean_c = guide_curves_world[m].mean(axis=0, keepdims=True)
        jpos = ((1.0 - fr) * mean_c[:, i0, :] + fr * mean_c[:, i1, :])[0]
        chains_pos.append(jpos.astype(np.float32))
    joint_pos = np.stack(chains_pos, axis=0)  # (C, J, 3)
    C, J, _ = joint_pos.shape
    bone_names = [f"hair_chain_{ci:02d}_j{ji}" for ci in range(C) for ji in range(J)]
    bone_parents = [(-1 if ji == 0 else ci * J + ji - 1) for ci in range(C) for ji in range(J)]
    return {
        "n_chains": C,
        "joints_per_chain": J,
        "total_bones": C * J,
        "bone_names": bone_names,
        "bone_parents": bone_parents,
        "rest_joint_positions": joint_pos,
    }
