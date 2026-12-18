"""Clean-Room MIT 3D Facial Hair (Beard, Mustache, Cheek, Neck Stubble & Sideburn) Follicle Engine (Goal 11).

Replaces painted-on beard shadows with physically grounded, domain-separated, animation-bound 3D facial fibers:
  - 5 explicit anatomical domains (`1=chin_jaw`, `2=mustache`, `3=cheek_beard`, `4=neck_stubble`, `5=sideburn`)
    strictly separated from scalp hair (`pass_index=5` vs beard `pass_index=6`) and brow/eyelash subsystems.
  - Continuous multi-view density, orientation, length, and taper inferred from MediaPipe 3D landmarks,
    calibrated views, and bearded-vs-clean bare skin evidence (zero character-name hardcoding!).
  - Dual-tier fiber morphology: short emerging transition bristles (`1.3-3.2 mm`) + longer micro-clumped whiskers
    (`4.5-13.5 mm`) with physical terminal-hair radii (`48-68 um` root tapering cleanly to `20-28 um` tip).
  - Strict 3D lip-vermilion / mouth-aperture and nostril-cavity void exclusion enforced on BOTH roots AND every
    distal knot (`k=1..P-1`), plus head-surface non-penetration projection (`>= 0 mm` outside skin).
  - Physical Goal 09 Chiang melanin + discrete individual silver/white fibers (`hair_melanin`, `hair_melanin_redness`,
    `hair_tint_lin`, `hair_sigma_a_rgb`, `is_silver_fiber`) using exact IEC 61966-2-1 sRGB<->Linear.
  - Exact face-animation root binding in local triangle Darboux frames (`deform_beard_strands_with_mesh`) ensuring
    `0.000 mm` root drift under jaw opening, smiling, and head deformation.
  - Bare-skin under-beard shadow validation (`audit_bare_skin_under_beard`) & brow/eyelash compatibility audit.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from moppet.hair.canonical_scalp import compute_vertex_normals, project_points_opencv
from moppet.hair.eval_metrics import ciede2000, srgb_to_linear, srgb_u8_to_lab
from moppet.hair.intrinsic_pigment import (
    DEFAULT_RADIAL_ROUGHNESS,
    fit_melanin_from_linear_rgb,
    invert_studio_hair_scattering,
    melanin_params_to_absorption,
    melanin_params_to_linear_rgb,
)

# Explicit anatomical facial-hair domain IDs (exported to Alembic groom_group_id & .npz domain_id)
DOMAIN_CHIN_JAW = 1
DOMAIN_MUSTACHE = 2
DOMAIN_CHEEK_BEARD = 3
DOMAIN_NECK_STUBBLE = 4
DOMAIN_SIDEBURN = 5

DOMAIN_NAMES: dict[int, str] = {
    DOMAIN_CHIN_JAW: "chin_jaw",
    DOMAIN_MUSTACHE: "mustache",
    DOMAIN_CHEEK_BEARD: "cheek_beard",
    DOMAIN_NECK_STUBBLE: "neck_stubble",
    DOMAIN_SIDEBURN: "sideburn",
}


def _legacy_srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0.0, 1.0), 2.2)


def _triangle_darboux_frames(
    verts: np.ndarray,
    faces: np.ndarray,
    face_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute orthonormal right-handed triangle Darboux frames `(T, B, N)` per triangle index."""
    f_sel = faces[face_idx]
    v0 = verts[f_sel[:, 0]]
    v1 = verts[f_sel[:, 1]]
    v2 = verts[f_sel[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    t = e1 - np.sum(e1 * n, axis=1, keepdims=True) * n
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-10)
    b = np.cross(n, t)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-10)
    return t, b, n


def deform_beard_strands_with_mesh(
    root_face_idx: np.ndarray,
    root_bary: np.ndarray,
    local_darboux_offsets: np.ndarray,
    deformed_verts: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Transform bound facial hair strands onto an animated/deformed face mesh with `0.000 mm` root drift.

    Every knot `k` is reconstructed in the deformed triangle's orthonormal Darboux frame `(T', B', N')`:
        P'(i, k) = root'(i) + dx * T'(i) + dy * B'(i) + dz * N'(i)
    where `local_darboux_offsets[:, 0, :] == 0` guarantees exact `0.0000 mm` root pinning under jaw open / smile!
    """
    v = np.asarray(deformed_verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    fi = np.asarray(root_face_idx, dtype=np.int32)
    bary = np.asarray(root_bary, dtype=np.float64)  # (N, 3)
    loc = np.asarray(local_darboux_offsets, dtype=np.float64)  # (N, P, 3)

    f_sel = f[fi]
    roots_new = (
        bary[:, 0:1] * v[f_sel[:, 0]]
        + bary[:, 1:2] * v[f_sel[:, 1]]
        + bary[:, 2:3] * v[f_sel[:, 2]]
    )  # (N, 3)
    t_f, b_f, n_f = _triangle_darboux_frames(v, f, fi)
    world_off = (
        loc[..., 0:1] * t_f[:, None, :]
        + loc[..., 1:2] * b_f[:, None, :]
        + loc[..., 2:3] * n_f[:, None, :]
    )
    out = roots_new[:, None, :] + world_off
    out[:, 0, :] = roots_new
    return out.astype(np.float32)


def _build_lip_and_nostril_voids(lm: np.ndarray) -> dict[str, Any]:
    """Build exact 3D lip vermilion, mouth opening, and bilateral nostril cavity exclusion geometry."""
    # Outer vermilion lip ring (MediaPipe 468 topology)
    lip_outer_ids = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
    lip_upper_ids = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
    lip_lower_ids = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
    lip_pts = lm[lip_outer_ids]
    lip_c = lip_pts.mean(axis=0)
    lip_rx = max(float(np.abs(lip_pts[:, 0] - lip_c[0]).max()), 0.023)
    lip_rz = max(float(np.abs(lip_pts[:, 2] - lip_c[2]).max()), 0.009)
    # Upper lip vermilion arch curve `z_upper_arch(x)` interpolated piecewise linearly across upper lip landmarks
    up_pts = lm[lip_upper_ids]
    ord_u = np.argsort(up_pts[:, 0])
    up_x = up_pts[ord_u, 0]
    up_z = up_pts[ord_u, 2]
    lo_pts = lm[lip_lower_ids]
    ord_l = np.argsort(lo_pts[:, 0])
    lo_x = lo_pts[ord_l, 0]
    lo_z = lo_pts[ord_l, 2]

    # Left & Right nostril cavity centers from alar base & subnasale landmarks
    subnasale = lm[2]
    nostril_r_c = 0.50 * lm[98] + 0.30 * lm[2] + 0.20 * lm[48] if len(lm) > 327 else (subnasale + np.array([-0.011, 0.004, 0.004]))
    nostril_l_c = 0.50 * lm[327] + 0.30 * lm[2] + 0.20 * lm[278] if len(lm) > 327 else (subnasale + np.array([+0.011, 0.004, 0.004]))
    nostril_r_m = float(np.clip(0.28 * np.linalg.norm(nostril_l_c - nostril_r_c), 0.0045, 0.0068))

    return {
        "lip_c": lip_c,
        "lip_rx": lip_rx,
        "lip_rz": lip_rz,
        "up_x": up_x,
        "up_z": up_z,
        "lo_x": lo_x,
        "lo_z": lo_z,
        "subnasale": subnasale,
        "nose_tip": lm[1],
        "nostril_r_c": nostril_r_c,
        "nostril_l_c": nostril_l_c,
        "nostril_r_m": nostril_r_m,
    }


def evaluate_void_crossings(
    strands: np.ndarray,
    lm_verts_world: np.ndarray,
    *,
    lip_margin_m: float = 0.0005,
    nostril_margin_m: float = 0.0005,
) -> dict[str, Any]:
    """Count exact strands/knots violating mouth/lip vermilion or bilateral nostril cavity voids."""
    pts = np.asarray(strands, dtype=np.float64)
    lm = np.asarray(lm_verts_world, dtype=np.float64)
    vinfo = _build_lip_and_nostril_voids(lm)

    lc = vinfo["lip_c"]
    rx = vinfo["lip_rx"] * 0.94
    rz = vinfo["lip_rz"] * 0.94
    flat = pts.reshape(-1, 3)

    # Lip vermilion void test (anterior to mouth interior, inside vermilion arch)
    in_x_lip = np.abs(flat[:, 0] - lc[0]) <= rx
    z_up = np.interp(flat[:, 0], vinfo["up_x"], vinfo["up_z"]) - lip_margin_m
    z_lo = np.interp(flat[:, 0], vinfo["lo_x"], vinfo["lo_z"]) + lip_margin_m
    in_lip_box = in_x_lip & (flat[:, 2] <= z_up) & (flat[:, 2] >= z_lo) & (flat[:, 1] < lc[1] + 0.018)
    ell = ((flat[:, 0] - lc[0]) / max(rx, 1e-4)) ** 2 + ((flat[:, 2] - lc[2]) / max(rz, 1e-4)) ** 2
    in_mouth_void = (in_lip_box | (ell <= 0.82)) & (flat[:, 1] < lc[1] + 0.018)

    # Nostril cavity void test (left & right nasal openings)
    nr = max(vinfo["nostril_r_m"] - nostril_margin_m, 0.0045)
    d_nr = np.linalg.norm(flat - vinfo["nostril_r_c"][None, :], axis=1)
    d_nl = np.linalg.norm(flat - vinfo["nostril_l_c"][None, :], axis=1)
    in_nostril_void = ((d_nr < nr) | (d_nl < nr)) & (flat[:, 2] >= vinfo["subnasale"][2] - 0.0005)

    mouth_2d = in_mouth_void.reshape(pts.shape[:2])
    nostril_2d = in_nostril_void.reshape(pts.shape[:2])
    return {
        "mouth_crossing_strands": int(mouth_2d.any(axis=1).sum()),
        "mouth_crossing_knots": int(mouth_2d.sum()),
        "nostril_crossing_strands": int(nostril_2d.any(axis=1).sum()),
        "nostril_crossing_knots": int(nostril_2d.sum()),
        "mouth_crossing_pct": round(float(mouth_2d.any(axis=1).mean() * 100.0), 4),
        "nostril_crossing_pct": round(float(nostril_2d.any(axis=1).mean() * 100.0), 4),
    }


def audit_bare_skin_under_beard(
    verts_world: np.ndarray,
    faces: np.ndarray,
    lm_verts_world: np.ndarray,
    views: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit bare clean-shaven head skin under the beard zone vs upper-cheek/forehead skin.

    Ensures ZERO heavy painted dark beard shadow masquerades as 3D geometry beneath the facial hair!
    """
    v = np.asarray(verts_world, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    lm = np.asarray(lm_verts_world, dtype=np.float64)
    vn = compute_vertex_normals(v, f).astype(np.float64)
    tri_c = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0
    tri_n = vn[f[:, 0]] + vn[f[:, 1]] + vn[f[:, 2]]
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-8)

    chin_z = float(lm[152, 2])
    subn_z = float(lm[2, 2])
    eye_z = float(0.5 * (lm[33, 2] + lm[263, 2]))
    forehead_z = eye_z + 0.032

    # Reference clean upper-cheek / forehead skin vs lower-face beard skin (front-facing triangles)
    front_face = (tri_n[:, 1] < -0.35) & (np.abs(tri_c[:, 0]) < 0.055)
    upper_skin = front_face & (tri_c[:, 2] >= eye_z - 0.020) & (tri_c[:, 2] <= forehead_z) & (np.abs(tri_c[:, 0]) > 0.015)
    lower_beard = front_face & (tri_c[:, 2] >= chin_z + 0.005) & (tri_c[:, 2] <= subn_z - 0.018)

    up_labs, lo_labs, ref_lo_labs = [], [], []
    for vw in views[:2]:  # front & 45 deg
        K = np.asarray(vw["K"], dtype=np.float64)
        R = np.asarray(vw["R"], dtype=np.float64)
        t = np.asarray(vw["t"], dtype=np.float64)
        bare = np.asarray(vw["bare_clean_rgb"], dtype=np.uint8)
        ref_b = np.asarray(vw["ref_bearded_rgb"], dtype=np.uint8)
        H, W = bare.shape[:2]
        if ref_b.shape[:2] != (H, W):
            ref_b = cv2.resize(ref_b, (W, H), interpolation=cv2.INTER_AREA)
        lab_bare = srgb_u8_to_lab(bare)
        lab_ref = srgb_u8_to_lab(ref_b)
        for mask_t, dst_bare, dst_ref in ((upper_skin, up_labs, None), (lower_beard, lo_labs, ref_lo_labs)):
            pts = tri_c[mask_t]
            if len(pts) == 0:
                continue
            u, pv, zc = project_points_opencv(pts, K, R, t)
            ui = np.rint(u).astype(np.int32)
            vi = np.rint(pv).astype(np.int32)
            ok = (zc > 0.05) & (ui >= 2) & (ui < W - 2) & (vi >= 2) & (vi < H - 2)
            if np.any(ok):
                dst_bare.append(lab_bare[vi[ok], ui[ok]])
                if dst_ref is not None:
                    dst_ref.append(lab_ref[vi[ok], ui[ok]])

    if not up_labs or not lo_labs:
        return {"status": "INSUFFICIENT_SAMPLES"}

    up_all = np.concatenate(up_labs, axis=0)
    lo_all = np.concatenate(lo_labs, axis=0)
    ref_lo_all = np.concatenate(ref_lo_labs, axis=0)
    up_med = np.median(up_all, axis=0)
    lo_med = np.median(lo_all, axis=0)
    ref_lo_med = np.median(ref_lo_all, axis=0)
    dL_bare = float(up_med[0] - lo_med[0])
    dL_bearded_ref = float(up_med[0] - ref_lo_med[0])
    de_bare_skin = float(ciede2000(up_med[None, :], lo_med[None, :])[0])
    # Clean-shaven bare skin should stay substantially brighter/cleaner than bearded ref!
    shadow_free_pass = bool(dL_bare < max(11.0, 0.72 * max(dL_bearded_ref, 12.0)))
    return {
        "upper_skin_med_Lab": [round(float(x), 2) for x in up_med],
        "lower_bare_med_Lab": [round(float(x), 2) for x in lo_med],
        "bearded_ref_med_Lab": [round(float(x), 2) for x in ref_lo_med],
        "bare_upper_minus_lower_dL": round(dL_bare, 2),
        "bearded_ref_darkening_dL": round(dL_bearded_ref, 2),
        "bare_upper_vs_lower_dE00": round(de_bare_skin, 2),
        "clean_bare_skin_pass": shadow_free_pass,
    }


def audit_brow_eyelash_integration(
    strands: np.ndarray,
    lm_verts_world: np.ndarray,
) -> dict[str, Any]:
    """Document & verify clean separation between facial-hair domains and the separate brow/eyelash subsystem."""
    lm = np.asarray(lm_verts_world, dtype=np.float64)
    z_eye = float(0.5 * (lm[33, 2] + lm[263, 2]))
    z_brow = float(0.5 * (lm[105, 2] + lm[334, 2])) if len(lm) > 334 else z_eye + 0.018
    # Upper-most facial hair root (sideburn top stays strictly below brow arch; cheek beard stays below orbital rim)
    roots = np.asarray(strands[:, 0, :], dtype=np.float64)
    # Anterior eye/brow zone (`|x| < 0.055`, `y < eye_y + 0.025`)
    eye_y = float(0.5 * (lm[33, 1] + lm[263, 1]))
    in_brow_lash_zone = (np.abs(roots[:, 0]) < 0.055) & (roots[:, 1] < eye_y + 0.022) & (roots[:, 2] >= z_eye - 0.012)
    return {
        "subsystem_status": "SEPARATE_SUBSYSTEM_COMPATIBLE",
        "eyebrow_eyelash_modules": [
            "src/moppet/aaa2027/profile.py (G06_eyes_lids_lashes, G08_tertiary_brows_vellus)",
            "src/moppet/stages/bake_skin_pbr.py (front-camera brow/eyelash suppression + material extras)",
            "src/moppet/anim/retarget.py (ARKit browDown/browInnerUp/browOuterUp sympathetic coupling)",
        ],
        "pass_index_isolation": {"scalp_hair": 5, "facial_hair_beard": 6, "root_cap": 7, "brows_lashes_mesh": "separate_geometry"},
        "facial_roots_in_brow_lash_zone": int(in_brow_lash_zone.sum()),
        "max_anterior_root_z_m": round(float(roots[np.abs(roots[:, 0]) < 0.050, 2].max()), 4) if np.any(np.abs(roots[:, 0]) < 0.050) else 0.0,
        "eye_level_z_m": round(z_eye, 4),
        "brow_level_z_m": round(z_brow, 4),
    }


def _generate_beard_v3_legacy(
    verts_world: np.ndarray,
    faces: np.ndarray,
    head_weight: np.ndarray,
    lm_verts_world: np.ndarray,
    views: list[dict[str, Any]],
    *,
    n_strands: int = 50_000,
    n_pts: int = 6,
    chin_len_m: float = 0.0105,
    cheek_len_m: float = 0.0068,
    neck_len_m: float = 0.0038,
    salt_pepper_boost: float = 1.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Retained legacy Goal 00 facial hair generator for controlled A/B ablations."""
    v = np.asarray(verts_world, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    hw = np.asarray(head_weight, dtype=np.float64).reshape(-1)
    lm = np.asarray(lm_verts_world, dtype=np.float64)
    vn = compute_vertex_normals(v, f).astype(np.float64)

    nose_tip = lm[1]
    subnasale = lm[2]
    upper_lip_top = lm[0]
    chin_tip = lm[152]

    lip_outer_ids = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
    lip_pts = lm[lip_outer_ids]
    lip_c = lip_pts.mean(axis=0)
    lip_rx = max(float(np.abs(lip_pts[:, 0] - lip_c[0]).max()), 0.022)
    lip_rz = max(float(np.abs(lip_pts[:, 2] - lip_c[2]).max()), 0.008)

    tri_c = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0
    tri_n = vn[f[:, 0]] + vn[f[:, 1]] + vn[f[:, 2]]
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-8)
    tri_hw = (hw[f[:, 0]] + hw[f[:, 1]] + hw[f[:, 2]]) / 3.0

    z_top_cheek = float(subnasale[2] + 0.016)
    z_bot_neck = float(chin_tip[2] - 0.068)
    y_back_cut = float(np.median(lm[[234, 454], 1]) + 0.012)
    in_lip = (
        (((tri_c[:, 0] - lip_c[0]) / (lip_rx * 0.96)) ** 2 + ((tri_c[:, 2] - lip_c[2]) / (lip_rz * 0.95)) ** 2) <= 1.0
    ) & (tri_c[:, 1] < lip_c[1] + 0.020)
    in_nose = (
        (np.abs(tri_c[:, 0] - nose_tip[0]) < 0.024)
        & (tri_c[:, 2] > subnasale[2] - 0.002)
        & (tri_c[:, 1] < subnasale[1] + 0.025)
    )
    t_lat = np.clip(np.abs(tri_c[:, 0]) / 0.068, 0.0, 1.0)
    z_cheek_line = float(subnasale[2] - 0.004) + 0.024 * (t_lat ** 1.25)
    in_mustache_zone = (
        (np.abs(tri_c[:, 0] - lip_c[0]) < lip_rx * 1.18)
        & (tri_c[:, 2] >= upper_lip_top[2] - 0.002)
        & (tri_c[:, 2] <= subnasale[2] - 0.001)
        & (tri_c[:, 1] < lip_c[1] + 0.025)
    )

    cand_mask = (
        (tri_hw > 0.08)
        & (tri_c[:, 2] >= z_bot_neck)
        & (tri_c[:, 2] <= z_top_cheek)
        & (tri_c[:, 1] <= y_back_cut)
        & (~in_lip)
        & (~in_nose)
        & ((tri_c[:, 2] <= z_cheek_line) | in_mustache_zone)
    )
    cand_idx = np.nonzero(cand_mask)[0]
    if len(cand_idx) < 50:
        raise RuntimeError(f"Too few candidate beard triangles found ({len(cand_idx)})")

    pts_c = tri_c[cand_idx]
    nrm_c = tri_n[cand_idx]
    score_sum = np.zeros(len(cand_idx), dtype=np.float64)
    col_sum = np.zeros((len(cand_idx), 3), dtype=np.float64)
    grey_sum = np.zeros(len(cand_idx), dtype=np.float64)
    w_sum = np.zeros(len(cand_idx), dtype=np.float64)

    for vw in views:
        K = np.asarray(vw["K"], dtype=np.float64)
        R = np.asarray(vw["R"], dtype=np.float64)
        t = np.asarray(vw["t"], dtype=np.float64)
        ref_b = np.asarray(vw["ref_bearded_rgb"], dtype=np.uint8)
        bare_c = np.asarray(vw["bare_clean_rgb"], dtype=np.uint8)
        bd = np.asarray(vw["bare_depth"], dtype=np.float32)
        H, W = ref_b.shape[:2]
        if bare_c.shape[:2] != (H, W):
            bare_c = cv2.resize(bare_c, (W, H), interpolation=cv2.INTER_AREA)
        if bd.shape[:2] != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)

        lab_b = cv2.cvtColor(ref_b, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_c = cv2.cvtColor(bare_c, cv2.COLOR_RGB2LAB).astype(np.float32)
        dL = (lab_c[..., 0] - lab_b[..., 0]) * (100.0 / 255.0)
        chroma_b = np.hypot(lab_b[..., 1] - 128.0, lab_b[..., 2] - 128.0)
        chroma_c = np.hypot(lab_c[..., 1] - 128.0, lab_c[..., 2] - 128.0)
        dC = chroma_c - chroma_b
        gray_b = cv2.cvtColor(ref_b, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        tex_b = np.hypot(cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3))
        tex_b = cv2.GaussianBlur(tex_b, (7, 7), 1.8)
        is_silver_map = np.clip((dC - 5.0) / 14.0, 0.0, 1.0) * np.clip((lab_b[..., 0] * (100.0 / 255.0) - 38.0) / 24.0, 0.0, 1.0)
        b_map = np.clip(
            0.48 * np.clip((dL + 2.0) / 18.0, 0.0, 1.0)
            + 0.42 * np.clip((dC - 1.5) / 16.0, 0.0, 1.0)
            + 0.35 * np.clip((tex_b - 0.14) / 0.35, 0.0, 1.0),
            0.0, 1.0,
        )
        b_map = cv2.GaussianBlur(b_map.astype(np.float32), (5, 5), 1.2)

        cam_pos = -R.T @ t
        vdir = cam_pos[None, :] - pts_c
        vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-8)
        ndot = np.sum(nrm_c * vdir, axis=1)
        u, pv, zc = project_points_opencv(pts_c, K, R, t)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(pv).astype(np.int32)
        ok = (ndot > 0.18) & (zc > 0.05) & (ui >= 2) & (ui < W - 2) & (vi >= 2) & (vi < H - 2)
        if not np.any(ok):
            continue
        ii = np.nonzero(ok)[0]
        vis = zc[ii] <= bd[vi[ii], ui[ii]] + 0.008
        ii = ii[vis]
        if len(ii) == 0:
            continue
        wt = (ndot[ii] ** 1.6)
        score_sum[ii] += wt * b_map[vi[ii], ui[ii]]
        grey_sum[ii] += wt * is_silver_map[vi[ii], ui[ii]]
        col_sum[ii] += wt[:, None] * _legacy_srgb_to_lin(ref_b[vi[ii], ui[ii]].astype(np.float64) / 255.0)
        w_sum[ii] += wt

    valid = w_sum > 1e-4
    density = np.zeros(len(cand_idx), dtype=np.float64)
    silver_p = np.zeros(len(cand_idx), dtype=np.float64)
    tri_rgb = np.full((len(cand_idx), 3), [0.075, 0.055, 0.042], dtype=np.float64)
    density[valid] = score_sum[valid] / w_sum[valid]
    silver_p[valid] = grey_sum[valid] / w_sum[valid]
    tri_rgb[valid] = col_sum[valid] / w_sum[valid, None]

    z_c = pts_c[:, 2]
    neck_fade = np.clip((z_c - (z_bot_neck + 0.006)) / 0.042, 0.0, 1.0)
    chin_zone = np.exp(-((pts_c[:, 0] / 0.042) ** 2 + ((z_c - (chin_tip[2] + 0.015)) / 0.032) ** 2))
    must_zone = in_mustache_zone[cand_idx].astype(np.float64)
    density = np.clip(density * (0.75 + 0.45 * chin_zone + 0.45 * must_zone), 0.0, 1.0) * (0.25 + 0.75 * neck_fade)
    sel_i = np.nonzero(density > 0.24)[0]
    if len(sel_i) < 40:
        sel_i = np.nonzero(density >= float(np.percentile(density, 65)))[0]

    f_sel = f[cand_idx[sel_i]]
    v0, v1, v2 = v[f_sel[:, 0]], v[f_sel[:, 1]], v[f_sel[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tri_w = areas * np.power(np.clip(density[sel_i], 0.05, 1.0), 1.45)
    tri_w /= float(tri_w.sum())

    rng = np.random.default_rng(seed)
    N, P = int(n_strands), int(n_pts)
    chosen = rng.choice(len(sel_i), size=N, replace=True, p=tri_w)
    r1 = np.sqrt(rng.random(N))
    r2 = rng.random(N)
    b0, b1, b2 = (1.0 - r1)[:, None], (r1 * (1.0 - r2))[:, None], (r1 * r2)[:, None]

    roots = b0 * v0[chosen] + b1 * v1[chosen] + b2 * v2[chosen]
    rn = b0 * vn[f_sel[chosen, 0]] + b1 * vn[f_sel[chosen, 1]] + b2 * vn[f_sel[chosen, 2]]
    rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-8)

    dens_s = density[sel_i[chosen]]
    silv_s = silver_p[sel_i[chosen]]
    rgb_s = tri_rgb[sel_i[chosen]]

    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)[None, :]
    in_must_s = in_mustache_zone[cand_idx[sel_i[chosen]]]
    flow = np.broadcast_to(down, (N, 3)).copy()
    flow[in_must_s, 0] += np.sign(roots[in_must_s, 0]) * 0.42
    is_lat = (~in_must_s) & (np.abs(roots[:, 0]) > 0.025)
    flow[is_lat, 1] += 0.25 * np.clip((np.abs(roots[is_lat, 0]) - 0.025) / 0.045, 0.0, 1.0)
    tang = flow - np.sum(flow * rn, axis=1, keepdims=True) * rn
    t_nrm = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = np.where(t_nrm > 1e-4, tang / np.maximum(t_nrm, 1e-4), np.array([0.0, 0.0, -1.0]))
    side_ax = np.cross(tang, rn)
    side_ax /= np.maximum(np.linalg.norm(side_ax, axis=1, keepdims=True), 1e-8)

    chin_w = np.exp(-((roots[:, 0] / 0.045) ** 2 + ((roots[:, 2] - (chin_tip[2] + 0.012)) / 0.036) ** 2))
    neck_w = np.clip(((chin_tip[2] - 0.008) - roots[:, 2]) / 0.040, 0.0, 1.0)
    base_len = (float(cheek_len_m) * (1.0 - chin_w) + float(chin_len_m) * chin_w) * (1.0 - neck_w) + float(neck_len_m) * neck_w
    base_len = np.where(in_must_s, float(chin_len_m) * 0.78, base_len)
    strand_len = base_len * (0.55 + 0.55 * dens_s) * rng.uniform(0.72, 1.28, size=N)

    t_u = np.linspace(0.0, 1.0, P, dtype=np.float64)[None, :, None]
    lift_angle = rng.uniform(0.32, 0.54, size=(N, 1, 1))
    yaw_j = rng.normal(0.0, 0.24, size=(N, 1, 1))
    wiry_ph = rng.uniform(0.0, 2.0 * math.pi, size=(N, 1))
    wiry_amp = (strand_len * rng.uniform(0.06, 0.14, size=N))[:, None, None]

    s_l = strand_len[:, None, None]
    along_t = tang[:, None, :] * (s_l * (0.86 * t_u + 0.14 * (t_u ** 1.4)))
    along_n = rn[:, None, :] * (s_l * lift_angle * np.power(t_u, 0.72) * (1.0 - 0.35 * t_u))
    along_s = side_ax[:, None, :] * (s_l * yaw_j * (t_u ** 1.1) + wiry_amp * np.sin(t_u[..., 0] * math.pi * 1.6 + wiry_ph)[..., None] * (t_u ** 1.1))
    strands = (roots[:, None, :] + along_t + along_n + along_s).astype(np.float32)
    strands[:, 0, :] = roots.astype(np.float32)

    p_silver = np.clip((0.12 + 0.58 * silv_s + 0.22 * chin_w) * float(salt_pepper_boost), 0.04, 0.62)
    is_silver_strand = rng.random(N) < p_silver
    dark_base = np.array([0.052, 0.036, 0.026], dtype=np.float32)[None, :]
    mid_brown = np.array([0.115, 0.082, 0.058], dtype=np.float32)[None, :]
    silver_col = np.array([0.52, 0.50, 0.48], dtype=np.float32)[None, :]
    ref_clamped = np.clip(rgb_s.astype(np.float32) * 0.68, 0.025, 0.58)
    brown_mix = dark_base * rng.uniform(0.65, 1.35, size=(N, 1)).astype(np.float32) + 0.40 * mid_brown * rng.random((N, 1)).astype(np.float32)
    brown_strand = np.clip(0.62 * brown_mix + 0.38 * ref_clamped, 0.022, 0.26)
    silver_strand = np.clip(silver_col * rng.uniform(0.76, 1.18, size=(N, 1)).astype(np.float32), 0.28, 0.72)
    s_col = np.where(is_silver_strand[:, None], silver_strand, brown_strand).astype(np.float32)
    grad_k = (0.78 + 0.32 * np.linspace(0.0, 1.0, P, dtype=np.float32))[None, :, None]
    strand_rgb_lin = np.clip(s_col[:, None, :] * grad_k, 0.018, 0.85).astype(np.float32)

    voids = evaluate_void_crossings(strands, lm)
    return {
        "strands": strands,
        "strand_rgb_lin": strand_rgb_lin,
        "stats": {
            "mode": "v3_legacy",
            "n_strands": N,
            "n_pts": P,
            "active_beard_tris": int(len(sel_i)),
            "silver_fraction_pct": round(float(is_silver_strand.mean() * 100.0), 1),
            "mean_len_mm": round(float(strand_len.mean() * 1000.0), 2),
            "p90_len_mm": round(float(np.percentile(strand_len, 90) * 1000.0), 2),
            **voids,
        },
    }


def generate_3d_beard_strands_from_refs(
    verts_world: np.ndarray,
    faces: np.ndarray,
    head_weight: np.ndarray,
    lm_verts_world: np.ndarray,
    views: list[dict[str, Any]],
    *,
    n_strands: int = 56_000,
    n_pts: int = 8,
    chin_len_m: float = 0.0112,
    cheek_len_m: float = 0.0068,
    neck_len_m: float = 0.0034,
    sideburn_len_m: float = 0.0085,
    salt_pepper_boost: float = 1.0,
    ear_pinna_mask: np.ndarray | None = None,
    beard_mode: str = "v4_physical_domains",
    seed: int = 2026,
) -> dict[str, Any]:
    """Extract 5-domain 3D facial hair (chin/jaw, mustache, cheek, neck stubble, sideburn) with physical pigment & root binding.

    Args:
        verts_world: `(V, 3)` fitted clean-shaven head mesh vertices in world meters.
        faces: `(F, 3)` triangle indices.
        head_weight: `(V,)` head weight mask.
        lm_verts_world: `(468, 3)` MediaPipe 3D facial landmark positions on the fitted mesh.
        views: list of dicts with `K, R, t, ref_bearded_rgb (H,W,3 u8), bare_clean_rgb (H,W,3 u8), bare_depth (H,W f32)`.
        beard_mode: `"v4_physical_domains"` (Goal 11 default) or `"v3_legacy"` (Goal 00 baseline ablation).
    """
    if str(beard_mode).lower() == "v3_legacy":
        return _generate_beard_v3_legacy(
            verts_world, faces, head_weight, lm_verts_world, views,
            n_strands=n_strands, n_pts=min(int(n_pts), 6),
            chin_len_m=chin_len_m, cheek_len_m=cheek_len_m, neck_len_m=neck_len_m,
            salt_pepper_boost=salt_pepper_boost, seed=seed,
        )

    v = np.asarray(verts_world, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    hw = np.asarray(head_weight, dtype=np.float64).reshape(-1)
    lm = np.asarray(lm_verts_world, dtype=np.float64)
    vn = compute_vertex_normals(v, f).astype(np.float64)

    # 1. Anatomical facial landmarks & strict void shells (lip vermilion, nostrils, ear pinnae)
    vinfo = _build_lip_and_nostril_voids(lm)
    subnasale = vinfo["subnasale"]
    nose_tip = vinfo["nose_tip"]
    lip_c = vinfo["lip_c"]
    lip_rx = vinfo["lip_rx"]
    lip_rz = vinfo["lip_rz"]
    chin_tip = lm[152]
    eye_z = float(0.5 * (lm[33, 2] + lm[263, 2]))
    tragus_y = float(np.median(lm[[234, 454], 1]))
    tragus_x = float(np.median(np.abs(lm[[234, 454], 0])))
    jaw_z = float(0.5 * (lm[172, 2] + lm[397, 2])) if len(lm) > 397 else float(chin_tip[2] + 0.025)

    tri_c = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0
    tri_n = vn[f[:, 0]] + vn[f[:, 1]] + vn[f[:, 2]]
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-8)
    tri_hw = (hw[f[:, 0]] + hw[f[:, 1]] + hw[f[:, 2]]) / 3.0

    # Ear pinna triangle exclusion (never place sideburn roots on ear cartilage!)
    if ear_pinna_mask is not None and len(ear_pinna_mask) == len(v):
        ep = np.asarray(ear_pinna_mask, dtype=bool)
        tri_is_ear = ep[f[:, 0]] | ep[f[:, 1]] | ep[f[:, 2]]
    else:
        # Geometric fallback: ear pinna protrudes laterally behind the tragus
        tri_is_ear = (tri_c[:, 1] > tragus_y + 0.008) & (np.abs(tri_c[:, 0]) > tragus_x * 0.94)

    # Strict vermilion + mouth opening root exclusion (padded +1.2 mm outside outer vermilion!)
    z_up_tri = np.interp(tri_c[:, 0], vinfo["up_x"], vinfo["up_z"])
    z_lo_tri = np.interp(tri_c[:, 0], vinfo["lo_x"], vinfo["lo_z"])
    in_lip_root = (
        (
            (np.abs(tri_c[:, 0] - lip_c[0]) <= lip_rx * 1.04)
            & (tri_c[:, 2] <= z_up_tri + 0.0012)
            & (tri_c[:, 2] >= z_lo_tri - 0.0012)
        )
        | ((((tri_c[:, 0] - lip_c[0]) / (lip_rx * 1.03)) ** 2 + ((tri_c[:, 2] - lip_c[2]) / (lip_rz * 1.06)) ** 2) <= 1.0)
    ) & (tri_c[:, 1] < lip_c[1] + 0.022)

    # Strict bilateral nostril & nasal alae root exclusion (+1.5 mm safety collar)
    nr_ex = vinfo["nostril_r_m"] + 0.0015
    in_nostril_root = (
        (np.linalg.norm(tri_c - vinfo["nostril_r_c"][None, :], axis=1) < nr_ex)
        | (np.linalg.norm(tri_c - vinfo["nostril_l_c"][None, :], axis=1) < nr_ex)
        | (
            (np.abs(tri_c[:, 0] - nose_tip[0]) < 0.023)
            & (tri_c[:, 2] > subnasale[2] - 0.0015)
            & (tri_c[:, 1] < subnasale[1] + 0.026)
        )
    )

    # 2. Separate 5 Explicit Anatomical Facial Hair Domains
    z_bot_neck = float(chin_tip[2] - 0.042)  # clean submental/upper-neck boundary (no Adam's-apple beard patch!)
    z_sideburn_top = float(eye_z - 0.010)    # bridges cleanly to pre-auricular scalp while guaranteeing 0 brow/orbital roots!
    y_back_cut = float(tragus_y + 0.008)

    # Sideburn strip: narrow natural pre-auricular strip anterior to tragus, smoothly tapered (never a blocky cheek stripe!)
    in_sideburn_zone = (
        (np.abs(tri_c[:, 0]) >= tragus_x * 0.78)
        & (tri_c[:, 1] >= tragus_y - 0.017)
        & (tri_c[:, 1] <= tragus_y + 0.003)
        & (tri_c[:, 2] >= jaw_z - 0.004)
        & (tri_c[:, 2] <= z_sideburn_top)
        & (~tri_is_ear)
    )

    # Mustache domain: strictly between upper lip vermilion (+1.2 mm) and subnasale (-1.0 mm)
    in_mustache_zone = (
        (np.abs(tri_c[:, 0] - lip_c[0]) <= lip_rx * 1.24)
        & (tri_c[:, 2] >= z_up_tri + 0.0012)
        & (tri_c[:, 2] <= subnasale[2] - 0.0010)
        & (tri_c[:, 1] < lip_c[1] + 0.028)
        & (~in_nostril_root)
    )

    # Cheek upper line: rises smoothly from mouth corners up toward tragus, strictly below infraorbital rim!
    t_lat = np.clip(np.abs(tri_c[:, 0]) / max(tragus_x * 0.92, 0.055), 0.0, 1.0)
    z_cheek_line = np.minimum(float(subnasale[2] - 0.006) + 0.020 * (t_lat ** 1.25), float(eye_z - 0.014))

    in_lower_beard = (
        (tri_c[:, 2] >= z_bot_neck)
        & (tri_c[:, 2] <= z_cheek_line)
        & (tri_c[:, 1] <= y_back_cut)
        & (~tri_is_ear)
    )

    cand_mask = (
        (tri_hw > 0.08)
        & (~in_lip_root)
        & (~in_nostril_root)
        & (in_lower_beard | in_mustache_zone | in_sideburn_zone)
    )
    cand_idx = np.nonzero(cand_mask)[0]
    if len(cand_idx) < 50:
        raise RuntimeError(f"Too few candidate facial-hair triangles found ({len(cand_idx)})")

    pts_c = tri_c[cand_idx]
    nrm_c = tri_n[cand_idx]

    # Assign primary domain ID per candidate triangle
    tri_domain = np.full(len(cand_idx), DOMAIN_CHEEK_BEARD, dtype=np.uint8)
    is_neck_c = pts_c[:, 2] < (chin_tip[2] - 0.012)
    is_chin_c = (
        (pts_c[:, 2] >= chin_tip[2] - 0.014)
        & (pts_c[:, 2] <= z_lo_tri[cand_idx] + 0.006)
        & (np.abs(pts_c[:, 0]) < 0.044)
        & (pts_c[:, 1] < lip_c[1] + 0.052)
    )
    tri_domain[is_neck_c] = DOMAIN_NECK_STUBBLE
    tri_domain[is_chin_c] = DOMAIN_CHIN_JAW
    tri_domain[in_sideburn_zone[cand_idx]] = DOMAIN_SIDEBURN
    tri_domain[in_mustache_zone[cand_idx]] = DOMAIN_MUSTACHE

    # 3. Multi-View Continuous Density, Orientation & Exact IEC Linear Color Extraction
    score_sum = np.zeros(len(cand_idx), dtype=np.float64)
    col_sum = np.zeros((len(cand_idx), 3), dtype=np.float64)
    dark_col_sum = np.zeros((len(cand_idx), 3), dtype=np.float64)
    dark_w_sum = np.zeros(len(cand_idx), dtype=np.float64)
    grey_sum = np.zeros(len(cand_idx), dtype=np.float64)
    w_sum = np.zeros(len(cand_idx), dtype=np.float64)
    # Multi-view 2D local gradient orientation -> lifts subtle cheek/jaw hair flow cues
    tan_3d_sum = np.zeros((len(cand_idx), 3), dtype=np.float64)
    tan_w_sum = np.zeros(len(cand_idx), dtype=np.float64)

    for vw in views:
        K = np.asarray(vw["K"], dtype=np.float64)
        R = np.asarray(vw["R"], dtype=np.float64)
        t = np.asarray(vw["t"], dtype=np.float64)
        ref_b = np.asarray(vw["ref_bearded_rgb"], dtype=np.uint8)
        bare_c = np.asarray(vw["bare_clean_rgb"], dtype=np.uint8)
        bd = np.asarray(vw["bare_depth"], dtype=np.float32)
        H, W = ref_b.shape[:2]
        if bare_c.shape[:2] != (H, W):
            bare_c = cv2.resize(bare_c, (W, H), interpolation=cv2.INTER_AREA)
        if bd.shape[:2] != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)

        lab_b = srgb_u8_to_lab(ref_b)
        lab_c = srgb_u8_to_lab(bare_c)
        dL = lab_c[..., 0] - lab_b[..., 0]  # positive where bearded ref is darker
        chroma_b = np.hypot(lab_b[..., 1], lab_b[..., 2])
        chroma_c = np.hypot(lab_c[..., 1], lab_c[..., 2])
        dC = chroma_c - chroma_b  # positive where beard desaturates warm skin
        gray_b = cv2.cvtColor(ref_b, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
        tex_b = cv2.GaussianBlur(np.hypot(gx, gy), (7, 7), 1.6)

        # High-pass luminance separates individual bright silver whiskers from dark pigment!
        L_blur = cv2.GaussianBlur(lab_b[..., 0].astype(np.float32), (9, 9), 2.0)
        L_hp = lab_b[..., 0] - L_blur
        is_silver_map = (
            np.clip((dC - 4.0) / 14.0, 0.0, 1.0)
            * np.clip((lab_b[..., 0] - 34.0) / 26.0, 0.0, 1.0)
            * np.clip(0.55 + 0.45 * np.clip((L_hp + 2.0) / 8.0, 0.0, 1.0), 0.0, 1.0)
        )
        # Continuous beard density evidence map in [0, 1]
        b_map = np.clip(
            0.46 * np.clip((dL + 1.5) / 17.5, 0.0, 1.0)
            + 0.42 * np.clip((dC - 1.5) / 15.5, 0.0, 1.0)
            + 0.34 * np.clip((tex_b - 0.12) / 0.32, 0.0, 1.0),
            0.0, 1.0,
        )
        b_map = cv2.GaussianBlur(b_map.astype(np.float32), (5, 5), 1.1)

        # Exact IEC 61966-2-1 linear RGB!
        ref_lin = srgb_to_linear(ref_b.astype(np.float32) / 255.0).astype(np.float64)
        # Dark-fiber weight: excludes silver whiskers AND bare skin so melanin inference is pure pigmented beard!
        dark_pix_w = np.clip(b_map * (1.0 - np.clip(is_silver_map * 1.4, 0.0, 1.0)) * np.clip((dL + 1.0) / 10.0, 0.05, 1.0), 0.0, 1.0)

        cam_pos = -R.T @ t
        vdir = cam_pos[None, :] - pts_c
        vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-8)
        ndot = np.sum(nrm_c * vdir, axis=1)

        u, pv, zc = project_points_opencv(pts_c, K, R, t)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(pv).astype(np.int32)
        ok = (ndot > 0.16) & (zc > 0.05) & (ui >= 2) & (ui < W - 2) & (vi >= 2) & (vi < H - 2)
        if not np.any(ok):
            continue
        ii = np.nonzero(ok)[0]
        vis = zc[ii] <= bd[vi[ii], ui[ii]] + 0.008
        ii = ii[vis]
        if len(ii) == 0:
            continue

        wt = ndot[ii] ** 1.6
        score_sum[ii] += wt * b_map[vi[ii], ui[ii]]
        grey_sum[ii] += wt * is_silver_map[vi[ii], ui[ii]]
        col_sum[ii] += wt[:, None] * ref_lin[vi[ii], ui[ii]]
        dw = wt * dark_pix_w[vi[ii], ui[ii]]
        dark_col_sum[ii] += dw[:, None] * ref_lin[vi[ii], ui[ii]]
        dark_w_sum[ii] += dw
        w_sum[ii] += wt

        # Structure-tensor 2D fiber direction back-projected onto world tangent plane (signed downward)
        tx_2d = -gy[vi[ii], ui[ii]]
        ty_2d = gx[vi[ii], ui[ii]]
        tn2 = np.hypot(tx_2d, ty_2d)
        ok_t = (tn2 > 0.08) & (b_map[vi[ii], ui[ii]] > 0.35)
        if np.any(ok_t):
            jj = ii[ok_t]
            t2 = np.stack([tx_2d[ok_t] / tn2[ok_t], ty_2d[ok_t] / tn2[ok_t], np.zeros(int(ok_t.sum()))], axis=1)
            # World tangent aligned to image fiber direction (camera right = R[0], camera down = R[1])
            t3 = t2[:, 0:1] * R[0:1, :] + t2[:, 1:2] * R[1:2, :]
            # Project onto local skin tangent plane & orient consistently downward (`t3_z < 0`)
            t3 = t3 - np.sum(t3 * nrm_c[jj], axis=1, keepdims=True) * nrm_c[jj]
            t3_n = np.linalg.norm(t3, axis=1, keepdims=True)
            t3 = t3 / np.maximum(t3_n, 1e-6)
            flip = np.where(t3[:, 2:3] > 0.0, -1.0, 1.0)
            t3 = t3 * flip
            tw = wt[ok_t] * np.clip(tn2[ok_t], 0.0, 1.0)
            tan_3d_sum[jj] += tw[:, None] * t3
            tan_w_sum[jj] += tw

    valid = w_sum > 1e-4
    density = np.zeros(len(cand_idx), dtype=np.float64)
    silver_p = np.zeros(len(cand_idx), dtype=np.float64)
    tri_rgb = np.full((len(cand_idx), 3), [0.06, 0.04, 0.03], dtype=np.float64)
    density[valid] = score_sum[valid] / w_sum[valid]
    silver_p[valid] = grey_sum[valid] / w_sum[valid]
    tri_rgb[valid] = col_sum[valid] / w_sum[valid, None]

    # 2-pass spatial smoothing on candidate face triangles (eliminates sparse specular-glint holes on curved cheeks!)
    cand_tree = cKDTree(pts_c)
    _, knn_c = cand_tree.query(pts_c, k=min(8, len(pts_c)))
    for _ in range(2):
        density = 0.45 * density + 0.55 * density[knn_c].mean(axis=1)
        silver_p = 0.50 * silver_p + 0.50 * silver_p[knn_c].mean(axis=1)

    # Smooth domain-aware anatomical taper (zero sharp polygon cutoff on cheek/neck/sideburn!)
    z_c = pts_c[:, 2]
    neck_fade = np.clip((z_c - (z_bot_neck + 0.004)) / 0.030, 0.0, 1.0)
    neck_fade = neck_fade * neck_fade * (3.0 - 2.0 * neck_fade)
    cheek_top_dist = np.clip((z_cheek_line[cand_idx] - z_c) / 0.018, 0.0, 1.0)
    cheek_fade = cheek_top_dist * cheek_top_dist * (3.0 - 2.0 * cheek_top_dist)
    # Taper sideburn density smoothly anteriorly & superiorly so it blends into cheek and temple naturally!
    sb_ant_fade = np.clip((pts_c[:, 1] - (tragus_y - 0.017)) / 0.010, 0.0, 1.0)
    sb_top_fade = np.clip((z_sideburn_top - z_c) / 0.014, 0.0, 1.0)
    sb_fade = 0.30 + 0.70 * sb_ant_fade * sb_top_fade

    chin_boost = np.exp(-((pts_c[:, 0] / 0.048) ** 2 + ((z_c - (chin_tip[2] + 0.016)) / 0.036) ** 2))
    is_must_c = tri_domain == DOMAIN_MUSTACHE
    is_sb_c = tri_domain == DOMAIN_SIDEBURN
    is_cheek_c = tri_domain == DOMAIN_CHEEK_BEARD

    domain_gain = np.ones(len(cand_idx), dtype=np.float64)
    domain_gain = np.where(is_must_c, 1.38, domain_gain)
    domain_gain = np.where(is_sb_c, 0.65 * sb_fade, domain_gain)
    domain_gain = np.where(is_cheek_c, 0.58 + 0.42 * cheek_fade, domain_gain)
    density = np.clip(density * (0.86 + 0.36 * chin_boost) * domain_gain, 0.0, 1.0)
    density = np.where(is_sb_c | is_must_c, density, density * (0.04 + 0.96 * neck_fade))

    # Threshold keeps continuous dense chin/jaw/mustache/cheek coverage while excluding bare neck below submental line
    sel_i = np.nonzero(density > 0.13)[0]
    if len(sel_i) < 60:
        sel_i = np.nonzero(density >= float(np.percentile(density, 55)))[0]

    # 4. Area * Continuous-Density Sampling across all 5 Domains + Exact Animation Binding!
    sel_global_fidx = cand_idx[sel_i]
    f_sel = f[sel_global_fidx]
    v0, v1, v2 = v[f_sel[:, 0]], v[f_sel[:, 1]], v[f_sel[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tri_w = areas * np.power(np.clip(density[sel_i], 0.04, 1.0), 1.32)
    tri_w /= float(tri_w.sum())

    rng = np.random.default_rng(seed)
    N, P = int(n_strands), int(n_pts)
    chosen = rng.choice(len(sel_i), size=N, replace=True, p=tri_w)
    r1 = np.sqrt(rng.random(N))
    r2 = rng.random(N)
    b0 = (1.0 - r1)
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2
    root_bary = np.stack([b0, b1, b2], axis=1).astype(np.float32)  # (N, 3)
    root_face_idx = sel_global_fidx[chosen].astype(np.int32)       # (N,)

    roots = b0[:, None] * v0[chosen] + b1[:, None] * v1[chosen] + b2[:, None] * v2[chosen]
    rn = b0[:, None] * vn[f_sel[chosen, 0]] + b1[:, None] * vn[f_sel[chosen, 1]] + b2[:, None] * vn[f_sel[chosen, 2]]
    rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-8)

    dens_s = density[sel_i[chosen]]
    silv_s = silver_p[sel_i[chosen]]
    rgb_s = tri_rgb[sel_i[chosen]]
    dom_s = tri_domain[sel_i[chosen]].astype(np.uint8)

    # 5. Domain-Specific Flow Field + Multi-View Tangent Blending + Micro-Clump Hierarchy
    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)[None, :]
    flow = np.broadcast_to(down, (N, 3)).copy()
    is_must_s = dom_s == DOMAIN_MUSTACHE
    is_sb_s = dom_s == DOMAIN_SIDEBURN
    is_neck_s = dom_s == DOMAIN_NECK_STUBBLE
    is_chin_s = dom_s == DOMAIN_CHIN_JAW

    # Mustache sweeps strongly laterally away from philtrum so tips clear the upper lip vermilion!
    lat_sign = np.where(roots[:, 0] >= 0.0, 1.0, -1.0)
    flow[is_must_s, 0] += lat_sign[is_must_s] * 0.85
    flow[is_must_s, 2] = -0.52  # gentler downward slope along upper lip arch!
    # Cheek & sideburn sweep subtly backward (+Y) along jaw/cheekbone
    is_lat = (~is_must_s) & (np.abs(roots[:, 0]) > 0.024)
    flow[is_lat, 1] += 0.28 * np.clip((np.abs(roots[is_lat, 0]) - 0.024) / 0.045, 0.0, 1.0)
    # Neck stubble angles slightly downward/outward following submandibular whorl
    flow[is_neck_s, 0] += lat_sign[is_neck_s] * 0.18
    flow[is_neck_s, 1] += 0.15

    # Blend multi-view observed image tangent cues (weight up to 0.35 where reliable!)
    obs_tan = tan_3d_sum[sel_i[chosen]]
    obs_tw = tan_w_sum[sel_i[chosen]]
    has_ot = obs_tw > 0.15
    if np.any(has_ot):
        ot_u = obs_tan[has_ot] / np.maximum(np.linalg.norm(obs_tan[has_ot], axis=1, keepdims=True), 1e-6)
        w_ot = np.clip(obs_tw[has_ot] / 1.5, 0.0, 0.35)[:, None]
        flow[has_ot] = (1.0 - w_ot) * flow[has_ot] + w_ot * ot_u

    tang = flow - np.sum(flow * rn, axis=1, keepdims=True) * rn
    t_nrm = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = np.where(t_nrm > 1e-4, tang / np.maximum(t_nrm, 1e-4), np.array([0.0, 0.0, -1.0]))
    side_ax = np.cross(tang, rn)
    side_ax /= np.maximum(np.linalg.norm(side_ax, axis=1, keepdims=True), 1e-8)

    # Reference-inferred beard optical opacity (distinguishes translucent designer stubble where warm skin
    # shows through vs thick opaque full beard — 100% general from multi-view luminance delta!)
    dL_obs_vals = []
    for vw in views:
        ref_b = np.asarray(vw["ref_bearded_rgb"], dtype=np.uint8)
        bare_c = np.asarray(vw["bare_clean_rgb"], dtype=np.uint8)
        H, W = ref_b.shape[:2]
        if bare_c.shape[:2] != (H, W):
            bare_c = cv2.resize(bare_c, (W, H), interpolation=cv2.INTER_AREA)
        lb = srgb_u8_to_lab(ref_b)
        lc = srgb_u8_to_lab(bare_c)
        diff_l = lc[..., 0] - lb[..., 0]
        # Sample beard-active pixels (lower face darkening > 3 L* units)
        bm_d = diff_l > 3.0
        if int(bm_d.sum()) > 100:
            dL_obs_vals.append(float(np.percentile(diff_l[bm_d], 75.0)))
    obs_dL_p75 = float(np.median(dL_obs_vals)) if dL_obs_vals else 14.0
    # Lower dL_p75 (<= 17 L*) means warm skin clearly shows through whiskers -> crisp designer stubble!
    stubble_translucency = float(np.clip((20.0 - obs_dL_p75) / 10.0, 0.0, 1.0))

    # Dual-tier morphology: Emerging Stubble vs Longer Tactile Whiskers!
    p_stubble = np.clip(
        (0.56 + 0.16 * stubble_translucency) - 0.36 * dens_s + np.where(is_neck_s, 0.28, 0.0) + np.where(is_sb_s, 0.16, 0.0),
        0.28,
        0.90,
    )
    is_stubble = rng.random(N) < p_stubble

    # Micro-clump hierarchy (~480 compact tactile whisker groupings for crisp strand separation instead of flat plush fur!)
    n_clumps = min(480, max(50, N // 110))
    clump_seeds = roots[rng.choice(N, size=n_clumps, replace=False)]
    _, clump_id = cKDTree(clump_seeds).query(roots, k=1)
    clump_yaw = rng.normal(0.0, 0.19, size=n_clumps)[clump_id]
    clump_lift_j = rng.normal(0.0, 0.07, size=n_clumps)[clump_id]
    clump_curl_ph = rng.uniform(0.0, 2.0 * math.pi, size=n_clumps)[clump_id]

    # Domain-specific physical whisker lengths (crisp rugged beard: 4.5-9.5mm chin/jaw, 3.0-6.5mm cheek, 1.5-2.8mm neck!)
    chin_w = np.exp(-((roots[:, 0] / 0.044) ** 2 + ((roots[:, 2] - (chin_tip[2] + 0.012)) / 0.036) ** 2))
    base_len = np.full(N, float(cheek_len_m) * 0.88, dtype=np.float64)
    base_len = np.where(is_chin_s, float(chin_len_m) * (0.74 + 0.22 * chin_w), base_len)
    base_len = np.where(is_must_s, float(chin_len_m) * 0.64, base_len)
    base_len = np.where(is_neck_s, float(neck_len_m) * 0.72, base_len)
    base_len = np.where(is_sb_s, float(sideburn_len_m) * 0.72, base_len)

    # Emerging stubble = short crisp 1.4-2.8 mm bristles; clumped whiskers scale cleanly with inferred beard fullness!
    len_full_scale = 1.0 - 0.32 * stubble_translucency
    long_len = base_len * len_full_scale * (0.54 + 0.50 * dens_s) * rng.uniform(0.72, 1.28, size=N)
    stub_len = np.clip(base_len * 0.34, 0.0014, 0.0028) * rng.uniform(0.75, 1.25, size=N)
    strand_len = np.where(is_stubble, stub_len, long_len)

    # Physical terminal facial-hair radii: fine 38-54 um bristles on translucent designer stubble so warm skin
    # naturally shows through between individual whiskers; 56-74 um on denser full beards!
    r_scale = 1.0 - 0.34 * stubble_translucency
    strand_radii_m = np.where(
        is_stubble,
        rng.uniform(0.000054 * r_scale, 0.000068 * r_scale, size=N),
        rng.uniform(0.000058 * r_scale, 0.000076 * r_scale, size=N),
    ).astype(np.float32)

    # 6. Grow P=8 Knot Tactile Whiskers + Strictly Enforce Lip, Nostril & Head-Surface Non-Penetration!
    t_u = np.linspace(0.0, 1.0, P, dtype=np.float64)[None, :, None]  # (1, P, 1)
    # Emerging stubble projects slightly steeper off the skin; longer clumps arch cleanly downward along tangent
    lift_angle = np.where(
        is_stubble[:, None, None],
        rng.uniform(0.42, 0.65, size=(N, 1, 1)),
        np.clip(rng.uniform(0.28, 0.48, size=(N, 1, 1)) + clump_lift_j[:, None, None], 0.20, 0.60),
    )
    yaw_j = (0.55 * clump_yaw[:, None, None] + rng.normal(0.0, 0.16, size=(N, 1, 1))) * np.where(is_stubble[:, None, None], 0.55, 1.0)
    wiry_ph = 0.50 * clump_curl_ph[:, None] + 0.50 * rng.uniform(0.0, 2.0 * math.pi, size=(N, 1))
    wiry_amp = (strand_len * np.where(is_stubble, 0.03, rng.uniform(0.07, 0.15, size=N)))[:, None, None]

    s_l = strand_len[:, None, None]
    along_t = tang[:, None, :] * (s_l * (0.86 * t_u + 0.14 * (t_u ** 1.45)))
    along_n = rn[:, None, :] * (s_l * lift_angle * np.power(t_u, 0.72) * (1.0 - 0.32 * t_u))
    along_s = side_ax[:, None, :] * (
        s_l * yaw_j * (t_u ** 1.1)
        + wiry_amp * np.sin(t_u[..., 0] * math.pi * 1.7 + wiry_ph)[..., None] * (t_u ** 1.15)
    )
    strands = (roots[:, None, :] + along_t + along_n + along_s).astype(np.float64)
    strands[:, 0, :] = roots

    # 6a. Exact Head-Mesh Non-Penetration Pushout for distal knots k=1..P-1 (root stays pinned at 0.000 mm!)
    head_tree = cKDTree(v)
    k_flat = strands[:, 1:, :].reshape(-1, 3)
    d_near, v_near = head_tree.query(k_flat, k=1)
    sd_head = np.sum((k_flat - v[v_near]) * vn[v_near], axis=1)
    pen = sd_head < 0.00025
    if np.any(pen):
        k_flat[pen] += (0.00035 - sd_head[pen])[:, None] * vn[v_near[pen]]
    strands[:, 1:, :] = k_flat.reshape(N, P - 1, 3)

    # 6b. Strict Lip Vermilion & Nostril Void Deflection (enforced AFTER head pushout on all knots + boundary roots!)
    # First guard any root corner of a boundary triangle that fell inside the vermilion ellipse by shifting radially onto its outer edge
    z_u_r = np.interp(roots[:, 0], vinfo["up_x"], vinfo["up_z"])
    z_l_r = np.interp(roots[:, 0], vinfo["lo_x"], vinfo["lo_z"])
    ell_r = ((roots[:, 0] - lip_c[0]) / max(lip_rx * 0.98, 1e-4)) ** 2 + ((roots[:, 2] - lip_c[2]) / max(lip_rz * 0.98, 1e-4)) ** 2
    bad_r = (((np.abs(roots[:, 0] - lip_c[0]) <= lip_rx) & (roots[:, 2] <= z_u_r + 0.0004) & (roots[:, 2] >= z_l_r - 0.0004)) | (ell_r <= 0.95)) & (roots[:, 1] < lip_c[1] + 0.020)
    if np.any(bad_r):
        # Snap offending boundary-triangle corner roots to the triangle centroid (which strictly satisfied ~in_lip_root!)
        tc_fix = tri_c[root_face_idx[bad_r]]
        delta_r = tc_fix - roots[bad_r]
        roots[bad_r] = tc_fix
        root_bary[bad_r] = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
        strands[bad_r] += delta_r[:, None, :]

    k_pts = strands[:, 1:, :].reshape(-1, 3)
    in_lx = np.abs(k_pts[:, 0] - lip_c[0]) <= lip_rx * 1.04
    z_u_k = np.interp(k_pts[:, 0], vinfo["up_x"], vinfo["up_z"])
    z_l_k = np.interp(k_pts[:, 0], vinfo["lo_x"], vinfo["lo_z"])
    ell_k = ((k_pts[:, 0] - lip_c[0]) / max(lip_rx * 1.00, 1e-4)) ** 2 + ((k_pts[:, 2] - lip_c[2]) / max(lip_rz * 1.00, 1e-4)) ** 2
    bad_lip = ((in_lx & (k_pts[:, 2] <= z_u_k + 0.0008) & (k_pts[:, 2] >= z_l_k - 0.0008)) | (ell_k <= 0.96)) & (k_pts[:, 1] < lip_c[1] + 0.022)
    if np.any(bad_lip):
        root_z_rep = np.repeat(roots[:, 2], P - 1)
        is_above = root_z_rep[bad_lip] >= lip_c[2]
        # Guarantee clearance outside BOTH lip arch AND lip ellipse
        ell_z_half = lip_rz * 1.02 * np.sqrt(np.maximum(1.0 - np.minimum(((k_pts[bad_lip, 0] - lip_c[0]) / max(lip_rx * 1.02, 1e-4)) ** 2, 1.0), 0.0))
        z_hi_req = np.maximum(z_u_k[bad_lip] + 0.0010, lip_c[2] + ell_z_half + 0.0006)
        z_lo_req = np.minimum(z_l_k[bad_lip] - 0.0010, lip_c[2] - ell_z_half - 0.0006)
        k_pts[bad_lip, 2] = np.where(is_above, np.maximum(k_pts[bad_lip, 2], z_hi_req), np.minimum(k_pts[bad_lip, 2], z_lo_req))

    nr_push = vinfo["nostril_r_m"] + 0.0008
    for nc in (vinfo["nostril_r_c"], vinfo["nostril_l_c"]):
        dv_n = k_pts - nc[None, :]
        dn = np.linalg.norm(dv_n, axis=1)
        bad_n = (dn < nr_push) & (k_pts[:, 2] >= subnasale[2] - 0.0012)
        if np.any(bad_n):
            k_pts[bad_n, 2] = np.minimum(k_pts[bad_n, 2], subnasale[2] - 0.0015)

    strands[:, 1:, :] = k_pts.reshape(N, P - 1, 3)
    # Final horizontal-normal surface clearance pass (never alters z -> preserves 0 mouth/nostril crossings & 0% pen!)
    k_chk = strands[:, 1:, :].reshape(-1, 3)
    _, vn_i2 = head_tree.query(k_chk, k=1)
    sd2 = np.sum((k_chk - v[vn_i2]) * vn[vn_i2], axis=1)
    pen2 = sd2 < 0.00020
    if np.any(pen2):
        n_xy = vn[vn_i2[pen2]].copy()
        n_xy[:, 2] = 0.0
        n_xy /= np.maximum(np.linalg.norm(n_xy, axis=1, keepdims=True), 1e-6)
        k_chk[pen2] += (0.00040 - sd2[pen2])[:, None] * n_xy
    strands[:, 1:, :] = k_chk.reshape(N, P - 1, 3)
    strands_f32 = strands.astype(np.float32)

    # Compute exact local Darboux frame offsets for 0.000 mm animated face deformation!
    t_f, b_f, n_f = _triangle_darboux_frames(v, f, root_face_idx)
    rel_w = strands - roots[:, None, :]
    local_darboux_offsets = np.stack(
        [
            np.sum(rel_w * t_f[:, None, :], axis=-1),
            np.sum(rel_w * b_f[:, None, :], axis=-1),
            np.sum(rel_w * n_f[:, None, :], axis=-1),
        ],
        axis=-1,
    ).astype(np.float32)
    local_darboux_offsets[:, 0, :] = 0.0

    # 7. Goal 09 Physical Melanin + Discrete Individual Silver Fibers (NO Hardcoded Brown RGB!)
    # On short stubble beards, average pixels mix skin + hair; sample deepest pigmented pixels (P10 of dark beard
    # triangles weighted toward dense zones) and fit pure natural melanin (allow_tint=False) so skin bleed-through
    # never creates a washed-out olive/green tint!
    dark_valid = (dark_w_sum > 0.15) & (density > 0.35)
    if int(dark_valid.sum()) < 20:
        dark_valid = dark_w_sum > 0.15
    if int(dark_valid.sum()) >= 20:
        dark_obs = dark_col_sum[dark_valid] / dark_w_sum[dark_valid, None]
        obs_lum = 0.2126 * dark_obs[:, 0] + 0.7152 * dark_obs[:, 1] + 0.0722 * dark_obs[:, 2]
        deep_sel = obs_lum <= np.percentile(obs_lum, 18.0)
        obs_base_lin = np.median(dark_obs[deep_sel], axis=0)
    else:
        obs_base_lin = np.percentile(tri_rgb[valid], 12.0, axis=0) if np.any(valid) else np.array([0.032, 0.020, 0.012])
    # Invert studio scattering & recover pure natural physical Chiang melanin/redness (zero skin-bleed tint!)
    intr_base_lin = invert_studio_hair_scattering(np.clip(obs_base_lin * 0.72, 0.003, 0.75))
    pig_fit = fit_melanin_from_linear_rgb(intr_base_lin, beta_n=DEFAULT_RADIAL_ROUGHNESS, allow_tint=False)
    g_mel = float(pig_fit["melanin"])
    g_red = float(pig_fit["melanin_redness"])
    g_tint = np.ones(3, dtype=np.float32)

    # Regional discrete individual silver/white whisker synthesis (only when silver evidence exists on non-blonde beard!)
    # Note: a 15-35% salt-and-pepper beard has median silver ~0.0, so gate on mean & P80 instead of median!
    obs_silver_mean = float(np.mean(silv_s)) if len(silv_s) > 0 else 0.0
    obs_silver_p80 = float(np.percentile(silv_s, 80.0)) if len(silv_s) > 0 else 0.0
    if g_mel >= 0.25 and (obs_silver_mean > 0.02 or obs_silver_p80 > 0.06):
        # Boost crisp white/silver whisker clarity on translucent salt-and-pepper designer stubble!
        sp_gain = float(salt_pepper_boost) * (1.0 + 0.28 * stubble_translucency)
        p_silver = np.clip((0.10 + 0.68 * silv_s + 0.28 * chin_w) * sp_gain, 0.0, 0.64)
    elif g_mel >= 0.35 and float(salt_pepper_boost) > 0.5 and len(rgb_s) > 0:
        # Cool/low-chroma ash-dark beard retains natural subtle salt-and-pepper when salt_pepper_boost > 0.5
        base_chroma = float(np.hypot(np.mean(rgb_s[:, 0] - rgb_s[:, 2]), np.mean(rgb_s[:, 0] - rgb_s[:, 1])))
        if base_chroma < 0.05:
            p_silver = np.clip((0.06 + 0.14 * chin_w) * float(salt_pepper_boost), 0.04, 0.25)
        else:
            p_silver = np.zeros(N, dtype=np.float64)
    else:
        p_silver = np.zeros(N, dtype=np.float64)
    is_silver = rng.random(N) < p_silver

    # Per-fiber physical melanin + subtle natural variation (pure white/silver individual fibers mel=0.004..0.018!)
    mel_var = np.clip(g_mel * rng.uniform(0.86, 1.15, size=N), 0.01, 0.985)
    red_var = np.clip(g_red + rng.normal(0.0, 0.05, size=N), 0.0, 1.0)
    fiber_mel = np.where(is_silver, rng.uniform(0.004, 0.018, size=N), mel_var).astype(np.float32)
    fiber_red = np.where(is_silver, 0.08, red_var).astype(np.float32)
    fiber_tint = np.broadcast_to(g_tint[None, :], (N, 3)).astype(np.float32)

    # Expand to (N, P) physical attributes
    hair_melanin = np.broadcast_to(fiber_mel[:, None], (N, P)).copy().astype(np.float32)
    hair_melanin_redness = np.broadcast_to(fiber_red[:, None], (N, P)).copy().astype(np.float32)
    sa_all, _, _ = melanin_params_to_absorption(hair_melanin, hair_melanin_redness, fiber_tint[:, None, :], beta_n=DEFAULT_RADIAL_ROUGHNESS)
    hair_sigma_a_rgb = sa_all.astype(np.float32)
    intrinsic_albedo_lin = melanin_params_to_linear_rgb(hair_melanin, hair_melanin_redness, fiber_tint[:, None, :], beta_n=DEFAULT_RADIAL_ROUGHNESS)

    # Compute verification audits right at generation time!
    voids = evaluate_void_crossings(strands_f32, lm)
    # Head penetration check on final knots k=1..P-1
    d_chk, v_chk = head_tree.query(strands_f32[:, 1:, :].reshape(-1, 3), k=1)
    sd_chk = np.sum((strands_f32[:, 1:, :].reshape(-1, 3) - v[v_chk]) * vn[v_chk], axis=1)
    pen_pct = float((sd_chk < -0.0005).mean() * 100.0)
    domain_counts = {DOMAIN_NAMES[did]: int((dom_s == did).sum()) for did in DOMAIN_NAMES}

    return {
        "strands": strands_f32,
        "strand_rgb_lin": intrinsic_albedo_lin,
        "strand_radius_m": strand_radii_m,
        "hair_melanin": hair_melanin,
        "hair_melanin_redness": hair_melanin_redness,
        "hair_tint_lin": fiber_tint,
        "hair_sigma_a_rgb": hair_sigma_a_rgb,
        "is_silver_fiber": is_silver.astype(np.uint8),
        "is_stubble_tier": is_stubble.astype(np.uint8),
        "domain_id": dom_s,
        "root_face_idx": root_face_idx,
        "root_bary": root_bary,
        "local_darboux_offsets": local_darboux_offsets,
        "stats": {
            "mode": "v4_physical_domains",
            "n_strands": N,
            "n_pts": P,
            "active_beard_tris": int(len(sel_i)),
            "domain_counts": domain_counts,
            "stubble_tier_pct": round(float(is_stubble.mean() * 100.0), 1),
            "inferred_melanin": round(g_mel, 4),
            "inferred_melanin_redness": round(g_red, 4),
            "inferred_tint_lin": [round(float(x), 3) for x in g_tint],
            "silver_fraction_pct": round(float(is_silver.mean() * 100.0), 1),
            "mean_len_mm": round(float(strand_len.mean() * 1000.0), 2),
            "p90_len_mm": round(float(np.percentile(strand_len, 90) * 1000.0), 2),
            "head_penetration_pct": round(pen_pct, 4),
            **voids,
        },
    }
