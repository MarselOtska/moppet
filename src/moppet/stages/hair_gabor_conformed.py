"""Reference-Measured 5-Group Modular Smart-Hair Card Generator (CC0, Reallusion Smart Hair architecture).

Builds a plush, layered, studio-grade hair-card groom directly calibrated to the subject's multi-view
reference hair masks (`hair.png`), landmarks (`landmarks.npy`), Gabor orientation field, and optional
Pixal3D 3D hair volume:

  Group 0 (`scalp_patch`):       Morphable feathered cranial scalp patch hugging ONLY the skull down
                                 to the measured low natural forehead hairline (widow's peak + temples)
                                 with soft root-to-skin feathering (zero hanging cardboard curtain!).
  Group 1 (`bangs_sweep`):       Broad 3D-curved V-section sweeping front bangs & forehead-arch ribbons
                                 emerging from the deep side-part + forehead hairline with lush root
                                 loft (+22..34 mm), sweeping diagonally across the forehead & cascading
                                 in layered S-waves down the heavy side.
  Group 2 (`side_tuck`):         Sleek arched ribbons on the part side sweeping smoothly OVER & BEHIND
                                 the exposed ear, then blooming into an inward-curling chin-length bob.
  Group 3 (`rear_volume`):       3 concentric shells (dense inner base + 3D-twisted S-wave mid clumps +
                                 graduated outer tapered locks) matching full occiput volume & back waves.
  Group 4 (`baby_hair_flyaways`):Ultra-fine hairline baby-hair wisps along forehead/temples/ear-top plus
                                 airy outer catchlight flyaway strands.

Outputs per-vertex Smart Hair Vertex Color AO (`vertex_ao`) darkening deep part roots, inner layers,
and nape interior for photographic self-shadowing in Blender EEVEE, glTF 2.0, Three.js, and UE 5.9.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from moppet.core.mesh_io import compute_vertex_normals
from moppet.stages.hair_archetypes import HairCardMesh, _append_curved_card, _estimate_skull_ellipsoid


def extract_pixal3d_hair_surface(
    pixal3d_glb: str | Path,
    aligned_verts: np.ndarray,
    faces: np.ndarray,
    head_verts: np.ndarray,
    cameras: dict[str, dict[str, Any]],
) -> np.ndarray:
    """Extract clean 3D hair surface points from a landmark-aligned Pixal3D head GLB."""
    pts = aligned_verts.astype(np.float64)
    center, radii = _estimate_skull_ellipsoid(head_verts)
    z_top = float(head_verts[:, 2].max())
    rel = (pts - center[None, :]) / np.maximum(radii[None, :], 1e-6)
    r_ell = np.linalg.norm(rel, axis=1)
    geo_ok = (pts[:, 2] > z_top - 0.30) & (r_ell > 0.96) & (r_ell < 2.25)

    hair_votes = np.zeros(len(pts), dtype=np.float32)
    skin_votes = np.zeros(len(pts), dtype=np.float32)
    normals = compute_vertex_normals(pts, faces)

    for cam in cameras.values():
        masks_dir = cam.get("masks_dir")
        if not masks_dir:
            continue
        hm_p = Path(masks_dir) / "hair.png"
        sm_p = Path(masks_dir) / "skin.png"
        if not hm_p.exists():
            continue
        hm = cv2.imread(str(hm_p), cv2.IMREAD_GRAYSCALE)
        sm = cv2.imread(str(sm_p), cv2.IMREAD_GRAYSCALE) if sm_p.exists() else None
        if hm is None:
            continue
        ih, iw = hm.shape[:2]
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64)

        pts_cam = (pts @ R.T) + t[None, :]
        z = pts_cam[:, 2]
        proj = pts_cam @ K.T
        u = np.rint(proj[:, 0] / np.maximum(z, 1e-5)).astype(np.int32)
        v = np.rint(proj[:, 1] / np.maximum(z, 1e-5)).astype(np.int32)

        cam_pos = -R.T @ t
        vdir = cam_pos[None, :] - pts
        vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-8)
        facing = np.sum(normals * vdir, axis=1) > 0.15

        ok = geo_ok & facing & (z > 0.05) & (u >= 0) & (u < iw) & (v >= 0) & (v < ih)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            continue
        is_h = hm[v[idx], u[idx]] > 110
        hair_votes[idx[is_h]] += 1.0
        if sm is not None:
            is_s = sm[v[idx], u[idx]] > 140
            skin_votes[idx[is_s]] += 1.0

    keep = geo_ok & ((hair_votes >= 1.0) & (skin_votes <= hair_votes))
    if np.sum(keep) < 500:
        keep = geo_ok & (
            (pts[:, 2] > center[2] + radii[2] * 0.45)
            | (pts[:, 1] > center[1] - 0.01)
            | (np.abs(pts[:, 0] - center[0]) > radii[0] * 0.92)
        )

    hair_pts = pts[keep]
    if len(hair_pts) > 8000:
        step = max(1, len(hair_pts) // 8000)
        hair_pts = hair_pts[::step]
    return hair_pts.astype(np.float32)


def detect_gabor_part_and_sweep(cameras: dict[str, dict[str, Any]], head_verts: np.ndarray) -> tuple[float, float]:
    """Read the front view's 2D Gabor orientation & hair-mass asymmetry for exact 3D part_x and sweep sign.

    Returns (part_x_m, sweep_sign) where sweep_sign = -1 means heavy bangs sweep toward -X (viewer's left).
    """
    center, radii = _estimate_skull_ellipsoid(head_verts)
    front_cands = [
        (10 if n.lower().startswith("03-") else 0, c)
        for n, c in cameras.items()
        if c.get("kind") == "front" and c.get("masks_dir")
        and not (n.lower().startswith(("02-", "04-", "05-", "06-")) or "copy" in n.lower())
    ]
    front_cam = max(front_cands, key=lambda x: x[0])[1] if front_cands else next(
        (c for c in cameras.values() if c.get("kind") == "front"), None
    )
    if front_cam is None or not front_cam.get("masks_dir"):
        return 0.036, -1.0

    v_dir = Path(front_cam["masks_dir"]).parent
    gabor_p = v_dir / "gabor_hair.npz"
    hm_p = Path(front_cam["masks_dir"]) / "hair.png"
    if not hm_p.exists():
        return 0.036, -1.0

    hm = cv2.imread(str(hm_p), cv2.IMREAD_GRAYSCALE)
    if hm is None:
        return 0.036, -1.0
    h, w = hm.shape[:2]
    top_band = hm[: int(h * 0.42), :] > 127
    if top_band.sum() < 100:
        return 0.036, -1.0

    K = np.asarray(front_cam["K"], dtype=np.float64)
    R = np.asarray(front_cam["R"], dtype=np.float64)
    t = np.asarray(front_cam["t"], dtype=np.float64)
    z_forehead = float((R @ (center + np.array([0.0, -radii[1], radii[2] * 0.6])) + t)[2])

    # Project skull center into the front image so parting search & mass test never bias off-center portraits (W-422)
    c_cam = R @ center + t
    mid_u_f = float(K[0, 0] * c_cam[0] / max(float(c_cam[2]), 1e-4) + K[0, 2]) if c_cam[2] > 0.05 else float(K[0, 2])
    mid_u = int(np.clip(round(mid_u_f), int(w * 0.15), int(w * 0.85)))
    half_win = max(16, int(round(w * 0.22)))
    x0, x1 = max(0, mid_u - half_win), min(w, mid_u + half_win)

    part_x = 0.036
    has_gabor_peak = False
    if gabor_p.exists():
        g = np.load(gabor_p)
        part_score = g["part_score"]
        col_score = (part_score[: int(h * 0.42), :] * top_band).sum(axis=0)
        # W-422: OpenCV ksize=(width, height); (0, 0) with sigmaX=7.0 properly smooths horizontally along the 1D row!
        col_score = cv2.GaussianBlur(col_score.reshape(1, -1).astype(np.float32), (0, 0), sigmaX=7.0).ravel()
        win_slice = col_score[x0:x1]
        if len(win_slice) > 0:
            peak_val = float(np.max(win_slice))
            med_val = float(np.median(win_slice))
            if peak_val > max(med_val * 1.18, 1e-4):
                part_u = float(x0 + int(np.argmax(win_slice)))
                part_x = float(((part_u - mid_u_f) / max(K[0, 0], 1.0)) * z_forehead)
                has_gabor_peak = True
            else:
                # Flat parting ridge -> natural center part!
                part_x = 0.0

    # Cross-check with upper-crown hair mass asymmetry centered on projected skull center `mid_u`
    mass_span = int(w * 0.30)
    left_mass = float(top_band[:, max(0, mid_u - mass_span) : mid_u].sum())
    right_mass = float(top_band[:, mid_u : min(w, mid_u + mass_span)].sum())
    asym = abs(left_mass - right_mass) / max(left_mass + right_mass, 1.0)
    if asym > 0.08:
        expected_part_sign = 1.0 if left_mass > right_mass else -1.0
        if (not has_gabor_peak) or (part_x * expected_part_sign < -0.008):
            part_x = expected_part_sign * max(abs(part_x), 0.032)

    part_x = float(np.clip(part_x, -0.048, 0.048))
    sweep_sign = -1.0 if part_x >= 0.0 else 1.0
    return part_x, sweep_sign


def measure_reference_hair_envelope(
    cameras: dict[str, dict[str, Any]],
    head_verts: np.ndarray,
    center: np.ndarray,
    radii: np.ndarray,
) -> dict[str, float]:
    """Measure exact 3D forehead hairline elevation, crown loft, bob width asymmetry, back loft, and bob hem Z
    directly from the character's multi-view reference `hair.png` masks + calibrated cameras.
    """
    z_top = float(center[2] + radii[2])
    env = {
        "el_hairline_front": 0.30,   # natural low female forehead hairline (~3 cm above brows, NEVER receding!)
        "crown_loft_m": 0.030,       # plush crown lift above skull top
        "sweep_width_extra_m": 0.038,# extra lateral fullness on heavy sweeping side
        "part_width_extra_m": 0.028, # lateral fullness on ear-tucked part side
        "back_loft_m": 0.044,        # full rounded occiput bulk behind skull
        "bob_end_z": z_top - 0.228,  # chin-length bob bottom height
    }

    # Pick cleanest front view (prefer 03-01 turnaround over 01-master) and profile view
    front_cands = [
        (10 if n.lower().startswith("03-") else 0, n, c)
        for n, c in cameras.items()
        if c.get("kind") == "front" and c.get("masks_dir")
        and not (n.lower().startswith(("02-", "04-", "05-", "06-")) or "copy" in n.lower())
    ]
    if front_cands:
        _, _, fc = max(front_cands, key=lambda x: x[0])
        hm_p = Path(fc["masks_dir"]) / "hair.png"
        if hm_p.exists():
            hm = cv2.imread(str(hm_p), cv2.IMREAD_GRAYSCALE)
            if hm is not None and (hm > 127).sum() > 500:
                ih, iw = hm.shape[:2]
                K = np.asarray(fc["K"], dtype=np.float64)
                R = np.asarray(fc["R"], dtype=np.float64)
                t = np.asarray(fc["t"], dtype=np.float64)
                # Project skull center & crown top to measure exact pixel-to-meter scale at head plane
                pc_c = R @ center + t
                m_per_px = float(max(pc_c[2], 0.25) / max(K[0, 0], 1.0))
                p_top_cam = R @ np.array([center[0], center[1], z_top]) + t
                v_skull_top = float((K[1, 1] * p_top_cam[1] / max(p_top_cam[2], 1e-4)) + K[1, 2])
                u_mid = int(round((K[0, 0] * pc_c[0] / max(pc_c[2], 1e-4)) + K[0, 2]))

                # 1. Crown loft above skull top
                ys_h, xs_h = np.nonzero(hm > 127)
                v_hair_top = float(np.percentile(ys_h, 0.8))
                crown_loft = float(np.clip((v_skull_top - v_hair_top) * m_per_px, 0.018, 0.044))
                env["crown_loft_m"] = crown_loft

                # 2. Forehead center hairline Z: lowest hair pixel near vertical midline in upper half
                col_w = max(8, int(iw * 0.035))
                mid_strip = hm[: int(ih * 0.50), max(0, u_mid - col_w) : min(iw, u_mid + col_w)] > 127
                if mid_strip.sum() > 25:
                    v_hl = float(np.percentile(np.nonzero(mid_strip)[0], 96))
                    # Convert v_hl to 3D Z on anterior forehead surface
                    p_fh_cam = R @ np.array([center[0], center[1] - radii[1], center[2] + radii[2] * 0.45]) + t
                    z_hl_est = (center[2] + radii[2] * 0.45) - (v_hl - ((K[1, 1] * p_fh_cam[1] / max(p_fh_cam[2], 1e-4)) + K[1, 2])) * m_per_px
                    sin_el = float(np.clip((z_hl_est - center[2]) / max(radii[2], 0.06), 0.14, 0.44))
                    env["el_hairline_front"] = float(math.asin(sin_el))

                # 3. Bob bottom Z & lateral width asymmetry
                v_bob_bot = float(np.percentile(ys_h, 97.5))
                bob_drop = float(np.clip((v_bob_bot - v_skull_top) * m_per_px, 0.175, 0.285))
                env["bob_end_z"] = z_top - bob_drop

                # Measure hair outer X extents in mid-bob vertical band (around jaw/cheek height)
                v_c = float((K[1, 1] * pc_c[1] / max(pc_c[2], 1e-4)) + K[1, 2])
                mid_band = (ys_h >= v_c - 0.04 / m_per_px) & (ys_h <= v_bob_bot - 0.015 / m_per_px)
                if mid_band.sum() > 100:
                    xs_b = xs_h[mid_band]
                    left_ext_m = max(0.0, (u_mid - float(np.percentile(xs_b, 2))) * m_per_px - radii[0])
                    right_ext_m = max(0.0, (float(np.percentile(xs_b, 98)) - u_mid) * m_per_px - radii[0])
                    env["sweep_width_extra_m"] = float(np.clip(max(left_ext_m, right_ext_m), 0.026, 0.056))
                    env["part_width_extra_m"] = float(np.clip(min(left_ext_m, right_ext_m), 0.020, 0.044))

    # Measure back-of-head occiput hair bulk directly from profile view (`03-03-profile-head`)!
    prof_cands = [
        c for n, c in cameras.items()
        if c.get("kind") in ("profile_right", "profile_left") and c.get("masks_dir")
        and not (n.lower().startswith(("02-", "04-", "05-", "06-")) or "copy" in n.lower())
    ]
    if prof_cands:
        pc = prof_cands[0]
        hm_p = Path(pc["masks_dir"]) / "hair.png"
        if hm_p.exists():
            hm = cv2.imread(str(hm_p), cv2.IMREAD_GRAYSCALE)
            if hm is not None and (hm > 127).sum() > 500:
                K = np.asarray(pc["K"], dtype=np.float64)
                R = np.asarray(pc["R"], dtype=np.float64)
                t = np.asarray(pc["t"], dtype=np.float64)
                pc_c = R @ center + t
                m_per_px = float(max(pc_c[2], 0.25) / max(K[0, 0], 1.0))
                p_back_skull = R @ np.array([center[0], center[1] + radii[1], center[2]]) + t
                u_back_skull = float((K[0, 0] * p_back_skull[0] / max(p_back_skull[2], 1e-4)) + K[0, 2])
                _, xs_p = np.nonzero(hm > 127)
                if pc["kind"] == "profile_right":
                    # Looking at subject's right side: nose points right (+u), back of head points left (-u)
                    back_extra = (u_back_skull - float(np.percentile(xs_p, 1.5))) * m_per_px
                else:
                    back_extra = (float(np.percentile(xs_p, 98.5)) - u_back_skull) * m_per_px
                env["back_loft_m"] = float(np.clip(back_extra, 0.028, 0.062))

    return env


def _catmull_rom_resample(pts: np.ndarray, n_out: int) -> np.ndarray:
    """Smoothly resample a 3D polyline via centripetal Catmull-Rom spline."""
    if len(pts) < 4:
        t_old = np.linspace(0.0, 1.0, len(pts))
        t_new = np.linspace(0.0, 1.0, n_out)
        return np.stack([np.interp(t_new, t_old, pts[:, c]) for c in range(3)], axis=-1)

    p_ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    n_seg = len(pts) - 1
    out = np.zeros((n_out, 3), dtype=np.float64)
    u_all = np.linspace(0.0, n_seg, n_out)
    for k, u in enumerate(u_all):
        seg = min(int(math.floor(u)), n_seg - 1)
        t = u - seg
        p0, p1, p2, p3 = p_ext[seg], p_ext[seg + 1], p_ext[seg + 2], p_ext[seg + 3]
        t2, t3 = t * t, t * t * t
        out[k] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
    return out


def _build_feathered_scalp_patch(
    center: np.ndarray,
    radii: np.ndarray,
    head_verts: np.ndarray,
    el_hairline_front: float,
    part_x: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group 0 (Reallusion Morphable Scalp Patch): hugs ONLY the cranial scalp down to the true low natural
    forehead hairline + widow's peak + temples + nape with soft alpha-feathered border. NEVER hangs below
    the skull into thin air (zero sawtooth curtain)!
    """
    head_tree = cKDTree(head_verts.astype(np.float64))
    n_az = 40
    n_v = 11
    azs = np.linspace(-math.pi, math.pi, n_az + 1)
    grid = np.zeros((n_v, n_az + 1, 3), dtype=np.float64)
    uvs = np.zeros((n_v, n_az + 1, 2), dtype=np.float32)

    for i, az in enumerate(azs):
        abs_az = abs(az)
        # Natural female hairline contour around head:
        #   - Front center (abs_az=0): subtle widow's peak dip (-0.04 rad)
        #   - Forehead corners / temples (abs_az~0.65): slightly arched upward (+0.07 rad)
        #   - Above ear (abs_az~1.45): dips gently around temple sideburn then clears ear
        #   - Nape / back (abs_az > 2.2): drops smoothly to low occipital hairline (-0.28 rad)
        widows_peak = -0.045 * math.exp(-((az / 0.22) ** 2))
        temple_arch = 0.065 * math.exp(-(((abs_az - 0.62) / 0.30) ** 2))
        if abs_az < 1.15:
            el_edge = el_hairline_front + widows_peak + temple_arch
        elif abs_az < 1.95:
            t_e = (abs_az - 1.15) / 0.80
            el_edge = (el_hairline_front + 0.03) * (1.0 - t_e) + (-0.05) * t_e
        else:
            t_b = min(1.0, (abs_az - 1.95) / 1.19)
            el_edge = -0.05 * (1.0 - t_b) + (-0.34) * t_b

        for j in range(n_v):
            vt = j / float(n_v - 1)  # 0 = crown apex, 1 = hairline border
            el = 1.50 * (1.0 - vt) + el_edge * vt
            ce, se = math.cos(el), math.sin(el)
            # Hug scalp closely (+2.5mm at crown, tapering flush to +1.0mm at feathered hairline rim)
            off = 0.0028 * (1.0 - 0.62 * (vt ** 2))
            grid[j, i] = np.array([
                center[0] + math.sin(az) * ce * (radii[0] + off),
                center[1] - math.cos(az) * ce * (radii[1] + off),
                center[2] + se * (radii[2] + off),
            ])
            # UV v runs 0.90 (opaque dense root at crown) -> 0.03 (soft feathered fade right at hairline edge!)
            uvs[j, i, 0] = 0.04 + 0.92 * (i / float(n_az))
            uvs[j, i, 1] = 0.90 * (1.0 - vt) + 0.03 * vt

    # Snap tightly outside actual fitted skull surface (+1.0..+2.2 mm)
    flat = grid.reshape(-1, 3)
    dists, idxs = head_tree.query(flat, k=1)
    near_h = head_verts[idxs].astype(np.float64)
    for k in range(len(flat)):
        j_r, _ = divmod(k, n_az + 1)
        req = 0.0010 if j_r >= n_v - 2 else 0.0024
        rp = flat[k] - center
        rh = near_h[k] - center
        rnp, rnh = float(np.linalg.norm(rp)), float(np.linalg.norm(rh))
        if rnp < rnh + req:
            flat[k] = center + (rp / max(rnp, 1e-6)) * (rnh + req)
    grid = flat.reshape(n_v, n_az + 1, 3)
    seam = 0.5 * (grid[:, 0] + grid[:, n_az])
    grid[:, 0] = seam
    grid[:, n_az] = seam

    verts_arr = grid.reshape(-1, 3).astype(np.float32)
    uvs_arr = uvs.reshape(-1, 2).astype(np.float32)
    faces = []
    stride = n_az + 1
    for j in range(n_v - 1):
        for i in range(n_az):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            faces.append([a, d, c])
            faces.append([a, c, b])
    faces_arr = np.asarray(faces, dtype=np.int32)
    # Verify outward winding
    mf = faces_arr[len(faces_arr) // 2]
    fn = np.cross(verts_arr[mf[1]] - verts_arr[mf[0]], verts_arr[mf[2]] - verts_arr[mf[0]])
    if float(np.dot(fn, verts_arr[mf].mean(axis=0) - center)) < 0.0:
        faces_arr = faces_arr[:, [0, 2, 1]]
    return verts_arr, faces_arr, uvs_arr


def build_gabor_conformed_hair_cards(
    head_verts: np.ndarray,
    target_hair_pts: np.ndarray | None,
    cameras: dict[str, dict[str, Any]],
    *,
    part_offset_x_mm: float = 0.0,
    root_lift_mm: float = 8.0,
    volume_scale: float = 1.0,
    length_scale: float = 1.0,
    ear_tuck_strength: float = 0.78,
    end_turn_under: float = 0.45,
    seed: int = 2026,
) -> HairCardMesh:
    """Build 5-group Reallusion Smart-Hair-style layered 3D curved ribbon cards matched to reference silhouette."""
    center, radii = _estimate_skull_ellipsoid(head_verts)
    rng = np.random.default_rng(seed)

    gabor_part_x, sweep_sign = detect_gabor_part_and_sweep(cameras, head_verts)
    # Apply subtle agent offset without pushing part off the crown
    eff_part_off = float(np.clip(part_offset_x_mm, -20.0, 20.0)) * 0.0005
    part_x = float(np.clip(gabor_part_x + eff_part_off, -0.046, 0.046))
    if abs(part_x) < 0.018:
        part_x = 0.036
    sweep_sign = -1.0 if part_x >= 0.0 else 1.0

    env = measure_reference_hair_envelope(cameras, head_verts, center, radii)
    el_hl = float(env["el_hairline_front"])
    crown_loft = float(env["crown_loft_m"]) * float(volume_scale) + max(0.0, float(root_lift_mm) - 6.0) * 0.0008
    sweep_extra = float(env["sweep_width_extra_m"]) * float(volume_scale)
    part_extra = float(env["part_width_extra_m"]) * float(volume_scale)
    back_loft = float(env["back_loft_m"]) * float(volume_scale)

    z_top = float(center[2] + radii[2])
    z_end_base = z_top - (z_top - float(env["bob_end_z"])) * float(length_scale)
    if target_hair_pts is not None and len(target_hair_pts) > 300:
        z_vol_bot = float(np.percentile(target_hair_pts[:, 2], 4))
        z_end_base = 0.65 * z_end_base + 0.35 * float(np.clip(z_vol_bot, z_top - 0.28, z_top - 0.17))

    vol_tree = cKDTree(target_hair_pts.astype(np.float64)) if (target_hair_pts is not None and len(target_hair_pts) > 300) else None
    head_tree = cKDTree(head_verts.astype(np.float64))

    print(
        f"[smart_hair] part_x={part_x*1000:+.1f}mm sweep={sweep_sign:+.0f} el_hl={math.degrees(el_hl):.1f}deg "
        f"crown_loft={crown_loft*1000:.1f}mm sweep_w={sweep_extra*1000:.1f}mm part_w={part_extra*1000:.1f}mm "
        f"back_loft={back_loft*1000:.1f}mm bob_drop={(z_top-z_end_base)*1000:.1f}mm",
        flush=True,
    )

    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    uvs_list: list[np.ndarray] = []
    root_list: list[np.ndarray] = []
    layer_list: list[np.ndarray] = []
    ao_list: list[np.ndarray] = []

    def enforce_skull_clearance(pts: np.ndarray, min_clear_m: float = 0.0040, root_clear_m: float = 0.0014) -> np.ndarray:
        """Keep every hair ribbon station strictly outside the actual fitted skull/face/ear surface."""
        out = pts.copy()
        dists, idxs = head_tree.query(out, k=1)
        nearest_head = head_verts[idxs].astype(np.float64)
        for k in range(len(out)):
            req = root_clear_m if k == 0 else (root_clear_m + (min_clear_m - root_clear_m) * min(1.0, k / 2.5))
            rad_p = out[k] - center
            rad_h = nearest_head[k] - center
            rn_p = float(np.linalg.norm(rad_p))
            rn_h = float(np.linalg.norm(rad_h))
            if rn_p < rn_h + req or dists[k] < req:
                r_dir = rad_p / max(rn_p, 1e-6)
                out[k] = center + r_dir * max(rn_p, rn_h + req)
        return out

    def conform_to_volume_soft(pts: np.ndarray, layer_bias_m: float, strength: float = 0.35) -> np.ndarray:
        if vol_tree is None or strength <= 1e-4:
            return pts
        out = pts.copy()
        for k in range(2, len(out)):
            t = k / float(len(out) - 1)
            dist, idx = vol_tree.query(out[k], k=1)
            if dist < 0.042:
                q = target_hair_pts[idx].astype(np.float64)
                rad = q - center
                q_b = q + (rad / max(float(np.linalg.norm(rad)), 1e-6)) * layer_bias_m
                w = strength * math.sin(t * math.pi * 0.90)
                out[k] = (1.0 - w) * out[k] + w * q_b
        return out

    def make_normals(spine: np.ndarray, bias_fwd: float = 0.0) -> np.ndarray:
        nrms = spine - center[None, :]
        nrms[len(spine) // 2 :, 2] *= 0.25
        if abs(bias_fwd) > 1e-4:
            nrms[:, 1] -= bias_fwd * 0.04
        nrms /= np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-8)
        return nrms

    def ellipsoid_pt(az: float, el: float, rx_add: float, ry_add: float, rz_add: float) -> np.ndarray:
        ce, se = math.cos(el), math.sin(el)
        return np.array([
            center[0] + math.sin(az) * ce * (radii[0] + rx_add),
            center[1] - math.cos(az) * ce * (radii[1] + ry_add),
            center[2] + se * (radii[2] + rz_add),
        ], dtype=np.float64)

    # ------------------------------------------------------------------
    # GROUP 0: Feathered Morphable Scalp Patch (cranial scalp ONLY!)
    # ------------------------------------------------------------------
    cap_v, cap_f, cap_uv = _build_feathered_scalp_patch(center, radii, head_verts, el_hl, part_x)

    # ------------------------------------------------------------------
    # GROUP 1: Deep-Part Sweeping Front Bangs & Heavy Side-Wave (68 ribbons!)
    # Covers forehead hairline -> lush arched root loft -> sweeping diagonal wave -> voluminous right cheek!
    # ------------------------------------------------------------------
    # 1A. Primary Deep-Part Sweeping Bangs (48 broad ribbons in 3 stratified depth shells)
    part_az_front = math.atan2(part_x - center[0], radii[1] * math.cos(el_hl))
    for i in range(48):
        shell = i % 3  # 0=inner solid, 1=mid wave, 2=outer voluminous sweep
        u_part = (i + 0.35) / 48.0  # 0 = right at front forehead hairline! 1 = rear crown along part!
        # Root along the deep part line from low forehead hairline (el=el_hl+0.02) over crown (el=1.36)
        el_r = (el_hl + 0.04) + (1.34 - (el_hl + 0.04)) * (u_part ** 0.78)
        az_r = part_az_front * (1.0 - 0.55 * u_part) + sweep_sign * (0.04 + 0.05 * shell)
        # Sweep all the way across the forehead to sweep_sign * [0.85 .. 1.55] (frames right cheek cleanly!)
        target_az = sweep_sign * (0.86 + 0.68 * (u_part ** 0.85) + rng.uniform(-0.07, 0.07))

        layer_off = shell * 0.0068
        loft_arch = crown_loft * (0.82 + 0.24 * (1.0 - 0.45 * u_part)) + layer_off
        side_bulk = sweep_extra * (0.88 + 0.18 * (1.0 - 0.35 * u_part)) + layer_off
        len_m = float(rng.uniform(0.95, 1.04)) - 0.04 * (1.0 - u_part) * (shell == 2)
        z_end = z_top - (z_top - z_end_base) * len_m

        n_ctrl = 8
        ctrl = np.zeros((n_ctrl, 3), dtype=np.float64)
        ctrl[0] = ellipsoid_pt(az_r, el_r, 0.0018, 0.0018, 0.0018)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        for k in range(1, n_ctrl):
            t = k / float(n_ctrl - 1)
            # Sweep smoothly ACROSS forehead in the first 48% of length with BIG arched root lift!
            s_az = 1.0 - (1.0 - min(1.0, t / 0.54)) ** 2.0
            az = az_r + (target_az - az_r) * s_az
            arch_lift = loft_arch * math.sin(min(1.0, t * 1.65) * math.pi * 0.68)
            if t <= 0.46:
                ud = t / 0.46
                # Stay gracefully low enough over forehead so hairline arch frames brow/temple naturally
                el_mid = max(el_hl - 0.06, el_r * (1.0 - ud ** 1.25))
                # Forward push (-Y) on front bangs creates Vela's iconic plush sweeping forehead wave!
                fwd_wave = 0.015 * (1.0 - u_part * 0.6) * math.sin(ud * math.pi)
                p = ellipsoid_pt(az, el_mid, side_bulk * ud + 0.005, arch_lift * 0.65 + fwd_wave, arch_lift)
            else:
                uf = (t - 0.46) / 0.54
                # Dramatic S-wave fullness around cheek + gentle inward J-curl at chin-bob tips!
                cheek_swell = 0.014 * math.sin(uf * math.pi * 0.90) * (1.0 + 0.35 * (shell == 2))
                curl_in = end_turn_under * 0.022 * (max(0.0, uf - 0.45) / 0.55) ** 2
                # Slight wispy outward kick on outermost front cheek layer (matches 01-master-headshot-cannon!)
                outer_kick = (0.007 if (shell == 2 and u_part < 0.45) else 0.0) * math.sin(uf * math.pi)
                rx_f = radii[0] + side_bulk + cheek_swell + outer_kick - curl_in
                ry_f = radii[1] + side_bulk * 0.85 + cheek_swell * 0.7 - curl_in
                z_start = center[2] + math.sin(max(0.0, el_hl - 0.06)) * (radii[2] + arch_lift * 0.5)
                z_cur = z_start * (1.0 - uf ** 1.02) + z_end * (uf ** 1.02)
                x = center[0] + math.sin(az) * rx_f
                y = center[1] - math.cos(az) * ry_f
                # Soft organic S-wave undulation
                wave = 0.0045 * (uf ** 1.1) * math.sin(uf * 5.2 + phase)
                x += math.cos(az) * wave
                y += math.sin(az) * wave
                p = np.array([x, y, z_cur], dtype=np.float64)
            ctrl[k] = p

        spine = _catmull_rom_resample(ctrl, 14)
        spine = conform_to_volume_soft(spine, layer_off - 0.004, strength=0.28)
        spine = enforce_skull_clearance(spine, min_clear_m=0.0055 + layer_off * 0.5)
        nrms = make_normals(spine, bias_fwd=0.25 if u_part < 0.45 else 0.0)
        w_card = 0.036 if shell == 0 else (0.030 if shell == 1 else 0.024)
        tile_i = 0 if shell == 0 else (5 if shell == 1 else 3)
        ao_r = 0.68 if shell == 0 else (0.76 if shell == 1 else 0.86)
        ao_t = 0.88 if shell == 0 else (0.98 if shell == 1 else 1.06)
        _append_curved_card(
            verts_list, faces_list, uvs_list, root_list, layer_list,
            spine, nrms, width_m=w_card, arch_depth_m=0.0048, tile_idx=tile_i, layer=shell + 1,
            twist_deg=float(rng.uniform(-16.0, 16.0)), ao_list=ao_list, ao_root=ao_r, ao_tip=ao_t,
        )

    # 1B. Front Hairline Root-Sweep Bridge (20 curved ribbons along low forehead hairline -> sweeps across into bangs!)
    for i in range(20):
        u_hl = (i + 0.5) / 20.0  # spans from right temple (sweep_sign*0.82) across widow's peak to part_az_front
        az_r = (sweep_sign * 0.82) * (1.0 - u_hl) + part_az_front * u_hl
        # Low natural hairline contour following widow's peak!
        widows_dip = -0.04 * math.exp(-((az_r / 0.22) ** 2))
        temple_lift = 0.05 * math.exp(-(((abs(az_r) - 0.62) / 0.30) ** 2))
        el_r = el_hl + widows_dip + temple_lift + rng.uniform(-0.015, 0.020)
        target_az = sweep_sign * (0.95 + 0.45 * (1.0 - u_hl) + rng.uniform(-0.06, 0.06))
        layer_off = (i % 2) * 0.005
        z_end = z_top - (z_top - z_end_base) * float(rng.uniform(0.92, 1.02))

        n_ctrl = 7
        ctrl = np.zeros((n_ctrl, 3), dtype=np.float64)
        ctrl[0] = ellipsoid_pt(az_r, el_r, 0.0014, 0.0014, 0.0014)
        for k in range(1, n_ctrl):
            t = k / float(n_ctrl - 1)
            s_az = 1.0 - (1.0 - min(1.0, t / 0.50)) ** 1.9
            az = az_r + (target_az - az_r) * s_az
            lift_k = (0.018 + crown_loft * 0.55) * math.sin(min(1.0, t * 1.9) * math.pi * 0.65) + layer_off
            if t <= 0.40:
                ud = t / 0.40
                # Root rises UP slightly first from the low forehead hairline before sweeping laterally!
                el_k = el_r + 0.14 * math.sin(ud * math.pi * 0.72) - 0.18 * (ud ** 1.5)
                p = ellipsoid_pt(az, max(0.05, el_k), sweep_extra * 0.78 * ud + 0.004, lift_k * 0.65, lift_k)
            else:
                uf = (t - 0.40) / 0.60
                curl_in = end_turn_under * 0.020 * (max(0.0, uf - 0.48) / 0.52) ** 2
                swell = 0.010 * math.sin(uf * math.pi)
                rx_f = radii[0] + sweep_extra * 0.88 + layer_off + swell - curl_in
                ry_f = radii[1] + sweep_extra * 0.75 + layer_off - curl_in
                z_start = center[2] + math.sin(max(0.05, el_r - 0.04)) * (radii[2] + lift_k * 0.5)
                z_cur = z_start * (1.0 - uf) + z_end * uf
                p = np.array([center[0] + math.sin(az) * rx_f, center[1] - math.cos(az) * ry_f, z_cur])
            ctrl[k] = p
        spine = _catmull_rom_resample(ctrl, 13)
        spine = enforce_skull_clearance(spine, min_clear_m=0.0048 + layer_off * 0.5, root_clear_m=0.0012)
        _append_curved_card(
            verts_list, faces_list, uvs_list, root_list, layer_list,
            spine, make_normals(spine, bias_fwd=0.30), width_m=0.026, arch_depth_m=0.0036,
            tile_idx=5, layer=2, twist_deg=float(rng.uniform(-12.0, 12.0)),
            ao_list=ao_list, ao_root=0.72, ao_tip=1.00,
        )

    # ------------------------------------------------------------------
    # GROUP 2: Sleek Ear-Tuck Part Side (48 broad curved ribbons!)
    # Arches cleanly from deep part & left temple OVER/BEHIND the exposed ear, then blooms into chin bob!
    # ------------------------------------------------------------------
    part_side = -sweep_sign  # +1.0 (subject's left / viewer's right)
    for i in range(48):
        shell = i % 2  # 0=inner sleek volume, 1=outer glossy drape
        u_p = (i + 0.4) / 48.0
        el_r = (el_hl + 0.02) + (1.32 - (el_hl + 0.02)) * (u_p ** 0.80)
        az_r = part_az_front * (1.0 - 0.45 * u_p) + part_side * (0.04 + 0.28 * (i % 3) * 0.5 * (1.0 - u_p))
        # Sweep smoothly behind ear (az ~ 1.38..2.05) so the left ear peeks out naturally just like Vela's refs!
        target_az = part_side * (1.36 + 0.68 * u_p + rng.uniform(-0.07, 0.07))
        layer_off = shell * 0.0062
        z_end = z_top - (z_top - z_end_base) * float(rng.uniform(0.95, 1.03))

        n_ctrl = 7
        ctrl = np.zeros((n_ctrl, 3), dtype=np.float64)
        ctrl[0] = ellipsoid_pt(az_r, el_r, 0.0018, 0.0018, 0.0018)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        for k in range(1, n_ctrl):
            t = k / float(n_ctrl - 1)
            s_az = 1.0 - (1.0 - min(1.0, t / 0.52)) ** 1.8
            az = az_r + (target_az - az_r) * s_az
            arch_l = crown_loft * 0.68 * math.sin(min(1.0, t * 1.7) * math.pi * 0.65) + layer_off
            if t <= 0.44:
                ud = t / 0.44
                el_k = max(0.08, el_r * (1.0 - ud ** 1.15))
                p = ellipsoid_pt(az, el_k, part_extra * 0.85 * ud + 0.005, arch_l * 0.5, arch_l)
            else:
                uf = (t - 0.44) / 0.56
                curl_in = end_turn_under * 0.020 * (max(0.0, uf - 0.46) / 0.54) ** 2
                swell = 0.011 * math.sin(uf * math.pi)
                rx_f = radii[0] + part_extra + layer_off + swell - curl_in
                ry_f = radii[1] + part_extra * 0.90 + layer_off + swell * 0.7 - curl_in
                z_start = center[2] + math.sin(0.08) * (radii[2] + arch_l * 0.4)
                z_cur = z_start * (1.0 - uf) + z_end * uf
                x = center[0] + math.sin(az) * rx_f
                y = center[1] - math.cos(az) * ry_f
                # Tuck cleanly behind ear around earlobe height (y shifts +Y back!) then blooms below earlobe
                ear_band = math.exp(-((z_cur - (center[2] - 0.016)) / 0.036) ** 2)
                y += ear_tuck_strength * 0.024 * ear_band * (0.4 + 0.6 * uf)
                wave = 0.0032 * uf * math.sin(uf * 5.0 + phase)
                x += math.cos(az) * wave
                p = np.array([x, y, z_cur], dtype=np.float64)
            ctrl[k] = p

        spine = _catmull_rom_resample(ctrl, 13)
        spine = conform_to_volume_soft(spine, layer_off - 0.003, strength=0.30)
        spine = enforce_skull_clearance(spine, min_clear_m=0.0050 + layer_off * 0.5)
        _append_curved_card(
            verts_list, faces_list, uvs_list, root_list, layer_list,
            spine, make_normals(spine), width_m=0.034 if shell == 0 else 0.026,
            arch_depth_m=0.0044, tile_idx=1 if shell == 0 else 4, layer=shell + 1,
            twist_deg=float(rng.uniform(-14.0, 14.0)),
            ao_list=ao_list, ao_root=0.70 if shell == 0 else 0.82, ao_tip=0.90 if shell == 0 else 1.02,
        )

    # ------------------------------------------------------------------
    # GROUP 3: 3-Shell Layered Wavy Back & Occiput Bob (152 broad 3D-twisted S-wave ribbons!)
    # Modeled directly on Reallusion's 32_hair-system-Shader-Designed-for-Performance.jpg bob wireframe!
    # ------------------------------------------------------------------
    shell_configs = [
        # (n_cards, width_m, arch_m, layer_off, tile_choices, layer_id, len_range, wave_amp, twist_max, ao_r, ao_t)
        (56, 0.040, 0.0052, -0.004, (0, 1, 2), 1, (0.96, 1.03), 0.0038, 12.0, 0.68, 0.84),  # Inner solid core
        (56, 0.031, 0.0046,  0.004, (3, 4),    2, (0.92, 1.03), 0.0072, 24.0, 0.82, 0.98),  # Mid 3D-twisted S-waves
        (40, 0.023, 0.0038,  0.011, (4, 5),    3, (0.80, 1.02), 0.0085, 28.0, 0.92, 1.06),  # Outer graduated locks
    ]
    for n_cards, w_c, arch_c, l_off, tiles, lay_id, len_rng, w_amp, tw_max, ao_r, ao_t in shell_configs:
        for i in range(n_cards):
            # Continuous wrap-safe azimuth from right temple (+1.12) across back (pi) to left temple (2*pi - 1.12)
            u_az = (i + rng.uniform(0.15, 0.85)) / float(n_cards)
            az_cont = 1.05 + u_az * (2.0 * math.pi - 2.10)
            az_r = ((az_cont + math.pi) % (2.0 * math.pi)) - math.pi
            # Root elevation staggered from high crown (1.38) down to mid-occiput (0.35) for plush layered depth
            el_r = 0.38 + 0.98 * (((i * 7 + lay_id * 3) % 13) / 12.0)

            # Smoothly interpolate radial bulk from side width -> lush full occiput back_loft at |az|=pi!
            back_w = max(0.0, (abs(az_r) - 1.25) / (math.pi - 1.25))
            side_w_here = sweep_extra if (az_r * sweep_sign > 0) else part_extra
            rad_bulk = (1.0 - back_w) * side_w_here + back_w * back_loft + l_off
            # Slight graduated lift at back nape (classic chic chin-length bob profile!)
            nape_lift = 0.010 * (back_w ** 1.4)
            z_end = z_top - (z_top - z_end_base) * float(rng.uniform(len_rng[0], len_rng[1])) + nape_lift

            n_ctrl = 7
            ctrl = np.zeros((n_ctrl, 3), dtype=np.float64)
            ctrl[0] = ellipsoid_pt(az_r, el_r, 0.0020, 0.0020, 0.0020)
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            az_drift = float(rng.uniform(-0.10, 0.10))
            for k in range(1, n_ctrl):
                t = k / float(n_ctrl - 1)
                az = az_r + az_drift * (t ** 1.2)
                if t <= 0.36:
                    ud = t / 0.36
                    el_k = el_r * (1.0 - ud) + 0.10 * ud
                    r_xy = rad_bulk * (0.35 + 0.65 * math.sin(ud * math.pi * 0.5))
                    r_z = crown_loft * (0.70 + 0.30 * (1.0 - back_w * 0.3)) + l_off
                    p = ellipsoid_pt(az, el_k, r_xy, r_xy * (1.0 + 0.15 * back_w), r_z)
                else:
                    uf = (t - 0.36) / 0.64
                    # Plush rounded bob volume swelling around mid-nape, then curling cleanly under at tips!
                    mid_swell = (0.014 + 0.008 * back_w) * math.sin(uf * math.pi * 0.90)
                    curl_in = end_turn_under * (0.022 + 0.008 * back_w) * (max(0.0, uf - 0.44) / 0.56) ** 2
                    rx_f = radii[0] + rad_bulk + mid_swell - curl_in
                    ry_f = radii[1] + rad_bulk * (1.0 + 0.12 * back_w) + mid_swell - curl_in
                    z_start = center[2] + math.sin(0.10) * (radii[2] + crown_loft * 0.5)
                    z_cur = z_start * (1.0 - uf) + z_end * uf
                    x = center[0] + math.sin(az) * rx_f
                    y = center[1] - math.cos(az) * ry_f
                    # Pronounced interlocking S-wave locks across the back (matches 03-05-back-head.png!)
                    swave = w_amp * (0.25 + 0.75 * uf) * math.sin(uf * 6.4 + phase)
                    x += math.cos(az) * swave
                    y += math.sin(az) * swave
                    # Ear-tuck clearance near both ears
                    if 1.05 < abs(az) < 1.85 and ear_tuck_strength > 0.05:
                        ear_b = math.exp(-((z_cur - (center[2] - 0.016)) / 0.036) ** 2)
                        tuck_s = 1.0 if (az * part_side > 0) else 0.45
                        y += ear_tuck_strength * tuck_s * 0.018 * ear_b * uf
                    p = np.array([x, y, z_cur], dtype=np.float64)
                ctrl[k] = p

            spine = _catmull_rom_resample(ctrl, 12)
            spine = conform_to_volume_soft(spine, l_off, strength=0.32)
            spine = enforce_skull_clearance(spine, min_clear_m=max(0.0045, 0.0065 + l_off))
            _append_curved_card(
                verts_list, faces_list, uvs_list, root_list, layer_list,
                spine, make_normals(spine), width_m=w_c, arch_depth_m=arch_c,
                tile_idx=int(tiles[i % len(tiles)]), layer=lay_id,
                twist_deg=float(rng.uniform(-tw_max, tw_max)),
                ao_list=ao_list, ao_root=ao_r, ao_tip=ao_t,
            )

    # ------------------------------------------------------------------
    # GROUP 4: Hairline Baby Hair (24 wisps) + Outer Catchlight Flyaways (24 wisps)
    # ------------------------------------------------------------------
    for i in range(24):
        u_b = (i + 0.5) / 24.0
        az_r = -1.35 + 2.70 * u_b  # spans temple-to-temple across forehead hairline & widow's peak
        widows_dip = -0.042 * math.exp(-((az_r / 0.22) ** 2))
        temple_lift = 0.055 * math.exp(-(((abs(az_r) - 0.62) / 0.30) ** 2))
        el_r = el_hl + widows_dip + temple_lift - 0.015
        side_dir = sweep_sign if (az_r * part_side < part_az_front * part_side) else part_side
        ctrl = np.zeros((5, 3), dtype=np.float64)
        ctrl[0] = ellipsoid_pt(az_r, el_r, 0.0012, 0.0012, 0.0012)
        for k in range(1, 5):
            t = k / 4.0
            az_k = az_r + side_dir * 0.32 * (t ** 1.1)
            el_k = el_r + 0.08 * math.sin(t * math.pi * 0.7) - 0.14 * (t ** 1.5)
            ctrl[k] = ellipsoid_pt(az_k, el_k, 0.002 + 0.008 * t, 0.002 + 0.006 * t, 0.002 + 0.007 * t)
        spine = _catmull_rom_resample(ctrl, 9)
        spine = enforce_skull_clearance(spine, min_clear_m=0.0024, root_clear_m=0.0010)
        _append_curved_card(
            verts_list, faces_list, uvs_list, root_list, layer_list,
            spine, make_normals(spine, bias_fwd=0.35), width_m=0.014, arch_depth_m=0.0018,
            tile_idx=6, layer=3, twist_deg=float(rng.uniform(-10.0, 10.0)),
            ao_list=ao_list, ao_root=0.76, ao_tip=0.98,
        )

    for i in range(24):
        u_f = (i + 0.5) / 24.0
        az_cont = 0.70 + u_f * (2.0 * math.pi - 1.40)
        az_r = ((az_cont + math.pi) % (2.0 * math.pi)) - math.pi
        el_r = 0.55 + 0.65 * ((i * 5) % 9) / 8.0
        back_w = max(0.0, (abs(az_r) - 1.25) / (math.pi - 1.25))
        side_w_here = sweep_extra if (az_r * sweep_sign > 0) else part_extra
        rad_bulk = (1.0 - back_w) * side_w_here + back_w * back_loft + 0.016
        z_end = z_top - (z_top - z_end_base) * float(rng.uniform(0.94, 1.07))
        ctrl = np.zeros((6, 3), dtype=np.float64)
        ctrl[0] = ellipsoid_pt(az_r, el_r, 0.0025, 0.0025, 0.0025)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        for k in range(1, 6):
            t = k / 5.0
            if t <= 0.40:
                ud = t / 0.40
                ctrl[k] = ellipsoid_pt(az_r, el_r * (1.0 - ud) + 0.12 * ud, rad_bulk * ud, rad_bulk * ud, crown_loft + 0.012)
            else:
                uf = (t - 0.40) / 0.60
                swell = 0.016 * math.sin(uf * math.pi)
                rx_f = radii[0] + rad_bulk + swell - end_turn_under * 0.014 * (uf ** 2)
                ry_f = radii[1] + rad_bulk + swell - end_turn_under * 0.014 * (uf ** 2)
                z_cur = (center[2] + 0.012) * (1.0 - uf) + z_end * uf
                w_off = 0.007 * uf * math.sin(uf * 6.0 + phase)
                ctrl[k] = np.array([
                    center[0] + math.sin(az_r) * rx_f + math.cos(az_r) * w_off,
                    center[1] - math.cos(az_r) * ry_f + math.sin(az_r) * w_off,
                    z_cur,
                ])
        spine = _catmull_rom_resample(ctrl, 11)
        spine = enforce_skull_clearance(spine, min_clear_m=0.012)
        _append_curved_card(
            verts_list, faces_list, uvs_list, root_list, layer_list,
            spine, make_normals(spine), width_m=0.012, arch_depth_m=0.0018,
            tile_idx=7, layer=4, twist_deg=float(rng.uniform(-24.0, 24.0)),
            ao_list=ao_list, ao_root=0.92, ao_tip=1.08,
        )

    return HairCardMesh(
        verts=np.concatenate(verts_list, axis=0),
        faces=np.concatenate(faces_list, axis=0),
        uvs=np.concatenate(uvs_list, axis=0),
        is_root=np.concatenate(root_list, axis=0),
        layer_id=np.concatenate(layer_list, axis=0),
        cap_verts=cap_v,
        cap_faces=cap_f,
        archetype="gabor_pixal3d_bob",
        cap_uvs=cap_uv,
        vertex_ao=np.concatenate(ao_list, axis=0),
    )
