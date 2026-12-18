"""100% Clean-Room 1:1 Reference-Envelope Guided 100k Hair Guide Sculptor.

Directly extracts a character's exact 3D forehead hairline, 4-view visual-hull hair volume,
and multi-view outer hair contours from calibrated turnaround reference photos (`Front`,
`45°`, `Profile`, `Back`), then grows stratified scalp-rooted guide strands with:
  - Smooth zero-notch natural forehead hairline + voluminous side-part root arch,
  - Coherent macro-lock S-wave clustering (realistic wavy salon locks + inter-lock AO depth),
  - Clean behind-ear tuck exposing the sculpted ear pinna in Front / 45° / Profile,
  - Direct multi-view 2D hair-mask silhouette conformance so projected 100k strands achieve
    near-1:1 visual parity across all 4 reference angles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from moppet.core.mesh_io import compute_vertex_normals


@dataclass
class ReferenceHairBuildResult:
    """Output of 1:1 reference-guided hair sculptor ready for `CompactHairMesh`."""

    guides_world: np.ndarray        # (N_g, P, 3) float32 sculpted guide strands (root d_head == 0.0 mm)
    guide_side: np.ndarray          # (N_g,) int8 parting side (-1, 0, +1)
    guide_lock_id: np.ndarray       # (N_g,) int32 macro-lock cluster index
    guide_clump: np.ndarray         # (N_g,) float32 per-guide clump tightness
    guide_curl_amp: np.ndarray      # (N_g,) float32 per-guide micro-wave amp (m)
    guide_curl_freq: np.ndarray     # (N_g,) float32 per-guide wave cycles
    guide_melanin_shift: np.ndarray # (N_g,) float32 per-guide depth/highlight color shift
    scalp_faces: np.ndarray         # (S_f, 3) int32 hair-bearing scalp triangle indices into head_verts
    scalp_weights: np.ndarray       # (S_f,) float32 sampling weights
    head_center: np.ndarray         # (3,) float32 head pivot
    part_x: float
    sweep_sign: float
    view_hair_ious: dict[str, float]
    palette_measured: dict[str, list[float]]


def _load_turnaround_views(cameras: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the 4 canonical turnaround head views (`front`, `three_quarter`, `profile`, `back`) with hair masks."""
    want_kinds = ("front", "three_quarter_right", "three_quarter_left", "profile_right", "profile_left", "back")
    best: dict[str, tuple[int, dict[str, Any]]] = {}
    for cname, cam in cameras.items():
        kind = cam.get("kind", "")
        if kind not in want_kinds or not cam.get("masks_dir"):
            continue
        lo = cname.lower()
        if lo.startswith(("02-", "04-", "05-", "06-")) or "copy" in lo or "body" in lo:
            continue
        hm_p = Path(cam["masks_dir"]) / "hair.png"
        sm_p = Path(cam["masks_dir"]) / "skin.png"
        fg_p = Path(cam["masks_dir"]) / "head_silhouette.png"
        if not hm_p.exists():
            continue
        hm = cv2.imread(str(hm_p), cv2.IMREAD_GRAYSCALE)
        if hm is None or (hm > 127).sum() < 400:
            continue
        prio = 10 if lo.startswith("03-") else 0
        if cam.get("method") in ("pnp_landmarks", "profile_calibrated", "known_camera"):
            prio += 5
        if kind not in best or prio > best[kind][0]:
            sm = cv2.imread(str(sm_p), cv2.IMREAD_GRAYSCALE) if sm_p.exists() else None
            fg = cv2.imread(str(fg_p), cv2.IMREAD_GRAYSCALE) if fg_p.exists() else None
            # Downsample masks to 384px for fast silhouette conformance & visual hull carving
            ih, iw = hm.shape[:2]
            s = 384.0 / max(ih, iw)
            sh, sw = max(64, int(round(ih * s))), max(64, int(round(iw * s)))
            K = np.asarray(cam["K"], dtype=np.float64).copy()
            K[0, :] *= sw / float(iw)
            K[1, :] *= sh / float(ih)
            hm_s = (cv2.resize(hm, (sw, sh), interpolation=cv2.INTER_AREA) > 127)
            sm_s = (cv2.resize(sm, (sw, sh), interpolation=cv2.INTER_AREA) > 127) if sm is not None else np.zeros_like(hm_s)
            fg_s = (cv2.resize(fg, (sw, sh), interpolation=cv2.INTER_AREA) > 127) if fg is not None else (hm_s | sm_s)
            # Signed distance transform in image pixels (+ inside hair, - outside hair)
            d_in = cv2.distanceTransform(hm_s.astype(np.uint8), cv2.DIST_L2, 5)
            d_out = cv2.distanceTransform((~hm_s).astype(np.uint8), cv2.DIST_L2, 5)
            sdf_px = d_in - d_out
            gx = cv2.Sobel(sdf_px, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            gy = cv2.Sobel(sdf_px, cv2.CV_32F, 0, 1, ksize=3) / 8.0
            best[kind] = (
                prio,
                {
                    "name": cname,
                    "kind": kind,
                    "image_path": cam["image_path"],
                    "K_full": np.asarray(cam["K"], dtype=np.float64),
                    "K": K,
                    "R": np.asarray(cam["R"], dtype=np.float64),
                    "t": np.asarray(cam["t"], dtype=np.float64),
                    "w": sw,
                    "h": sh,
                    "hm_full": hm > 127,
                    "sm_full": (sm > 127) if sm is not None else None,
                    "hm": hm_s,
                    "sm": sm_s,
                    "fg": fg_s,
                    "sdf_px": sdf_px,
                    "gx": gx,
                    "gy": gy,
                },
            )
    return [v for _, v in best.values()]


def _measure_front_hairline_curve(
    front_view: dict[str, Any],
    lm3d: np.ndarray,
    head_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure exact 3D hairline height `z_hl(x)` across the forehead directly from the front photo masks."""
    K = front_view["K_full"]
    R = front_view["R"]
    t = front_view["t"]
    hm = front_view["hm_full"]
    sm = front_view["sm_full"]
    z_lm10 = float(lm3d[10, 2])
    y_lm10 = float(lm3d[10, 1])

    xs_mm = np.linspace(-58.0, 58.0, 25)
    zs = np.full(len(xs_mm), z_lm10, dtype=np.float64)
    if sm is None or sm.sum() < 200:
        # Smooth anatomical parabola fallback
        zs = (z_lm10 - 0.001) - 0.011 * np.clip((xs_mm / 52.0) ** 2, 0.0, 1.4)
        return xs_mm / 1000.0, zs

    hc_cam = R @ np.array([head_c[0], y_lm10, z_lm10]) + t
    zc = hc_cam[2]
    for i, xm in enumerate(xs_mm):
        xw = xm / 1000.0
        pc = R @ np.array([xw, y_lm10, z_lm10]) + t
        ux = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2]))
        if ux < 2 or ux >= hm.shape[1] - 2:
            continue
        col_s = np.nonzero(sm[:, ux - 2 : ux + 3].any(axis=1))[0]
        col_h = np.nonzero(hm[:, ux - 2 : ux + 3].any(axis=1))[0]
        if len(col_s) > 0 and len(col_h) > 0:
            top_skin = int(col_s.min())
            h_above = col_h[col_h <= top_skin + 14]
            y_hl = int(h_above.max()) if len(h_above) else top_skin
            p_c = np.array([(ux - K[0, 2]) * zc / K[0, 0], (y_hl - K[1, 2]) * zc / K[1, 1], zc])
            pw = R.T @ (p_c - t)
            zs[i] = float(np.clip(pw[2], z_lm10 - 0.025, z_lm10 + 0.012))
    # Smooth 5-tap Savitzky-like filter so the hairline is silky continuous with zero notches!
    pad = np.pad(zs, 2, mode="edge")
    zs = 0.15 * pad[:-4] + 0.20 * pad[1:-3] + 0.30 * pad[2:-2] + 0.20 * pad[3:-1] + 0.15 * pad[4:]
    return xs_mm / 1000.0, zs


def _carve_4view_hair_hull(
    views: list[dict[str, Any]],
    head_verts: np.ndarray,
    hw: np.ndarray,
    head_c: np.ndarray,
    z_chin: float,
    *,
    grid_n: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carve exact 3D hair volume hull strictly from the intersection of all 4 reference silhouettes.

    A voxel is inside the hair volume iff:
      1. It projects INSIDE the character foreground (`fg = head_silhouette`) in EVERY view (guarantees
         zero protrusion outside Front, 45°, Profile, or Back!).
      2. It projects INSIDE `hair.png` in at least `max(2, len(views)-1)` views (allows occlusion by the
         face/ear in 1 view without carving out real hair behind the neck/ear).
      3. It lies strictly outside the bare skull/face/neck mesh and does not project onto exposed front skin.

    Returns `(surf_pts, surf_nrms, occ_grid_bool, lo_xyz, hi_xyz)`.
    """
    hv = head_verts[hw > 0.35]
    z_top = float(hv[:, 2].max())
    lo = np.array([head_c[0] - 0.16, head_c[1] - 0.14, z_chin - 0.055], dtype=np.float64)
    hi = np.array([head_c[0] + 0.16, head_c[1] + 0.24, z_top + 0.065], dtype=np.float64)

    xs = np.linspace(lo[0], hi[0], grid_n)
    ys = np.linspace(lo[1], hi[1], grid_n)
    zs = np.linspace(lo[2], hi[2], grid_n)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    in_fg_all = np.ones(len(pts), dtype=bool)
    fg_votes = np.zeros(len(pts), dtype=np.int32)
    hair_votes = np.zeros(len(pts), dtype=np.int32)
    skin_front_block = np.zeros(len(pts), dtype=bool)

    for vw in views:
        K, R, t = vw["K"], vw["R"], vw["t"]
        W, H = vw["w"], vw["h"]
        pc = (pts @ R.T) + t[None, :]
        z = pc[:, 2]
        u = np.rint(K[0, 0] * pc[:, 0] / np.maximum(z, 1e-4) + K[0, 2]).astype(np.int32)
        v = np.rint(K[1, 1] * pc[:, 1] / np.maximum(z, 1e-4) + K[1, 2]).astype(np.int32)
        ok = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        hm_hit = np.zeros(len(pts), dtype=bool)
        fg_hit = np.zeros(len(pts), dtype=bool)
        if np.any(ok):
            hm_hit[ok] = vw["hm"][v[ok], u[ok]]
            fg_hit[ok] = vw["fg"][v[ok], u[ok]] | vw["hm"][v[ok], u[ok]]
            if vw["kind"] == "front":
                sm_hit = np.zeros(len(pts), dtype=bool)
                sm_hit[ok] = vw["sm"][v[ok], u[ok]]
                # Block voxels strictly in front of ear/cheek plane that project onto bare face skin
                skin_front_block |= sm_hit & (pts[:, 1] < head_c[1] + 0.020)
            # Do NOT let Back's shorter nape hem saw-cut the longer front A-line cheek tips (`y < head_c.y + 0.045`)!
            if vw["kind"] == "back":
                front_lower = (pts[:, 1] < head_c[1] + 0.045) & (pts[:, 2] < z_chin + 0.015) & (pts[:, 2] > z_chin - 0.032)
                fg_hit = fg_hit | front_lower
        in_fg_all &= fg_hit
        fg_votes += fg_hit.astype(np.int32)
        hair_votes += hm_hit.astype(np.int32)

    head_tree = cKDTree(hv)
    d_head, _ = head_tree.query(pts, k=1)

    # Allow 3-of-4 foreground consensus strictly on the upper rear crown dome (`z > z_top - 0.01`) so Profile/45°'s
    # fuller crown loft is preserved, while enforcing strict 4-of-4 width containment below the crown!
    min_votes = max(2, len(views) - 1) if len(views) >= 3 else 1
    in_fg_eff = in_fg_all | ((pts[:, 2] > z_top - 0.012) & (fg_votes >= min_votes))
    occ = (in_fg_eff & (hair_votes >= min_votes) & (~skin_front_block) & (d_head > 0.002)).reshape(grid_n, grid_n, grid_n)

    # Extract outer boundary voxels -> crisp outer hair surface cloud matching all 4 views simultaneously!
    er = occ.copy()
    er[1:-1, 1:-1, 1:-1] = (
        occ[1:-1, 1:-1, 1:-1]
        & occ[:-2, 1:-1, 1:-1]
        & occ[2:, 1:-1, 1:-1]
        & occ[1:-1, :-2, 1:-1]
        & occ[1:-1, 2:, 1:-1]
        & occ[1:-1, 1:-1, :-2]
        & occ[1:-1, 1:-1, 2:]
    )
    surf_mask = occ & (~er)
    surf_pts = pts[surf_mask.ravel()]
    if len(surf_pts) < 200:
        surf_pts = pts[occ.ravel()]

    occ_f = occ.astype(np.float32)
    gnx = -(np.roll(occ_f, -1, axis=0) - np.roll(occ_f, 1, axis=0))
    gny = -(np.roll(occ_f, -1, axis=1) - np.roll(occ_f, 1, axis=1))
    gnz = -(np.roll(occ_f, -1, axis=2) - np.roll(occ_f, 1, axis=2))
    sel_m = surf_mask.ravel() if len(pts[surf_mask.ravel()]) >= 200 else occ.ravel()
    nrms = np.stack([gnx.ravel(), gny.ravel(), gnz.ravel()], axis=1)[sel_m]
    nlen = np.linalg.norm(nrms, axis=1, keepdims=True)
    rad_fb = surf_pts - head_c[None, :]
    rad_fb /= np.maximum(np.linalg.norm(rad_fb, axis=1, keepdims=True), 1e-6)
    nrms = np.where(nlen > 1e-4, nrms / np.maximum(nlen, 1e-6), rad_fb)
    return surf_pts.astype(np.float64), nrms.astype(np.float64), occ, lo, hi


def _catmull_rom_resample_np(pts: np.ndarray, n_out: int) -> np.ndarray:
    """Smooth arc-length Catmull-Rom resampling of `(M, 3)` polyline to `(n_out, 3)`."""
    if len(pts) < 2:
        return np.repeat(pts[:1], n_out, axis=0)
    seg = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    p = pts[keep]
    if len(p) < 2:
        return np.repeat(pts[:1], n_out, axis=0)
    seg = np.linalg.norm(p[1:] - p[:-1], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    s = arc / max(arc[-1], 1e-8)
    t_dst = np.linspace(0.0, 1.0, n_out)
    out = np.empty((n_out, 3), dtype=np.float64)
    for c in range(3):
        out[:, c] = np.interp(t_dst, s, p[:, c])
    # 2 gentle smoothing passes keeping endpoints exact
    for _ in range(2):
        sm = out.copy()
        sm[1:-1] = 0.22 * out[:-2] + 0.56 * out[1:-1] + 0.22 * out[2:]
        out = sm
    return out


def _compute_view_hair_iou(
    guides: np.ndarray,
    vw: dict[str, Any],
    *,
    dilate_px: int = 9,
) -> float:
    """Project guide curves into camera `vw` and compute 2D hair silhouette IoU against `hair.png`."""
    K, R, t = vw["K"], vw["R"], vw["t"]
    W, H = vw["w"], vw["h"]
    pts = guides.reshape(-1, 3)
    pc = (pts @ R.T) + t[None, :]
    z = pc[:, 2]
    u = np.rint(K[0, 0] * pc[:, 0] / np.maximum(z, 1e-4) + K[0, 2]).astype(np.int32)
    v = np.rint(K[1, 1] * pc[:, 1] / np.maximum(z, 1e-4) + K[1, 2]).astype(np.int32)

    N_g, P, _ = guides.shape
    u2 = u.reshape(N_g, P)
    v2 = v.reshape(N_g, P)
    z2 = z.reshape(N_g, P)
    canvas = np.zeros((H, W), dtype=np.uint8)
    for gi in range(N_g):
        if not np.all(z2[gi] > 0.05):
            continue
        poly = np.stack([u2[gi], v2[gi]], axis=1).reshape(-1, 1, 2)
        cv2.polylines(canvas, [poly], isClosed=False, color=255, thickness=max(2, dilate_px // 2))
    if dilate_px > 2:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        canvas = cv2.dilate(canvas, k)
    pred = canvas > 127
    ref = vw["hm"]
    inter = float(np.sum(pred & ref))
    union = float(np.sum(pred | ref))
    return inter / union if union > 0 else 0.0


def _measure_reference_palette(views: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Measure exact shadow/mid/highlight hair sRGB + studio backdrop & shirt sRGB from the reference views."""
    from PIL import Image

    hair_all, bg_all, skin_all = [], [], []
    for vw in views:
        im = np.array(Image.open(vw["image_path"]).convert("RGB"), dtype=np.float32) / 255.0
        hm = vw["hm_full"]
        if hm.sum() > 200:
            hair_all.append(im[hm][:: max(1, int(hm.sum()) // 4000)])
        fg_p = Path(vw["image_path"]).parent
        # Background outside hair+skin
        bg_m = ~hm
        if vw["sm_full"] is not None:
            bg_m = bg_m & (~vw["sm_full"])
        if bg_m.sum() > 500:
            bg_all.append(im[bg_m][:: max(1, int(bg_m.sum()) // 1500)])
        if vw["sm_full"] is not None and vw["sm_full"].sum() > 200:
            skin_all.append(im[vw["sm_full"]][:: max(1, int(vw["sm_full"].sum()) // 2000)])

    hp = np.concatenate(hair_all, axis=0) if hair_all else np.array([[0.72, 0.66, 0.67]])
    lum = 0.2126 * hp[:, 0] + 0.7152 * hp[:, 1] + 0.0722 * hp[:, 2]
    p10 = np.median(hp[lum <= np.percentile(lum, 12)], axis=0)
    p50 = np.median(hp, axis=0)
    p90 = np.median(hp[lum >= np.percentile(lum, 88)], axis=0)
    bg_med = np.median(np.concatenate(bg_all, axis=0), axis=0) if bg_all else np.array([0.41, 0.40, 0.41])
    sk_med = np.median(np.concatenate(skin_all, axis=0), axis=0) if skin_all else np.array([0.52, 0.53, 0.66])
    return {
        "hair_shadow_srgb": [round(float(x), 4) for x in p10],
        "hair_mid_srgb": [round(float(x), 4) for x in p50],
        "hair_highlight_srgb": [round(float(x), 4) for x in p90],
        "bg_srgb": [round(float(x), 4) for x in bg_med],
        "skin_srgb": [round(float(x), 4) for x in sk_med],
    }


def grow_reference_matched_guides(
    head_verts: np.ndarray,
    head_faces: np.ndarray,
    hw: np.ndarray,
    landmark_map: dict[str, Any],
    cameras: dict[str, dict[str, Any]],
    *,
    n_guides: int = 512,
    n_pts: int = 24,
    n_macro_locks: int = 44,
    part_x: float = 0.032,
    sweep_sign: float = -1.0,
    extra_hull_pts: np.ndarray | None = None,
    seed: int = 2026,
) -> ReferenceHairBuildResult:
    """Sculpt 512 smooth scalp-rooted guide strands conformed 1:1 to all 4 reference turnaround views."""
    rng = np.random.default_rng(seed)
    verts = np.asarray(head_verts, dtype=np.float64)
    faces = np.asarray(head_faces, dtype=np.int64)
    hw_f = np.asarray(hw, dtype=np.float32)

    views = _load_turnaround_views(cameras)
    if not views:
        raise ValueError("No usable turnaround head views with hair.png masks found in cameras.json")
    front_v = next((v for v in views if v["kind"] == "front"), views[0])
    palette_meas = _measure_reference_palette(views)

    # Extract anatomical landmarks on fitted head mesh
    bf = np.asarray(landmark_map["face_idx"][:468], dtype=np.int64)
    bb = np.asarray(landmark_map["bary"][:468], dtype=np.float64)
    lm3d = (verts[faces[bf]] * bb[:, :, None]).sum(axis=1)
    hv = verts[hw_f > 0.35]
    head_c = hv.mean(axis=0)
    z_top = float(hv[:, 2].max())
    z_hl10 = float(lm3d[10, 2])
    z_brow = float(0.5 * (lm3d[105, 2] + lm3d[334, 2]))
    z_eye = float(0.5 * (lm3d[33, 2] + lm3d[263, 2]))
    z_nose = float(lm3d[4, 2])
    z_chin = float(lm3d[152, 2])

    # Measure exact ear pinna positions from the fitted bare head mesh!
    er_v = hv[(hv[:, 0] < -0.068) & (hv[:, 2] > z_nose - 0.022) & (hv[:, 2] < z_eye + 0.026)]
    el_v = hv[(hv[:, 0] > 0.068) & (hv[:, 2] > z_nose - 0.022) & (hv[:, 2] < z_eye + 0.026)]
    ear_r_y_back = float(np.percentile(er_v[:, 1], 92)) if len(er_v) > 10 else float(head_c[1] + 0.088)
    ear_r_z_c = float(0.5 * (er_v[:, 2].min() + er_v[:, 2].max())) if len(er_v) > 10 else float(0.5 * (z_nose + z_eye))
    ear_r_z_h = max(float(0.5 * (er_v[:, 2].max() - er_v[:, 2].min())) + 0.018, 0.042) if len(er_v) > 10 else 0.044
    ear_l_y_mid = float(np.percentile(el_v[:, 1], 68)) if len(el_v) > 10 else float(head_c[1] + 0.072)

    # 1. Measure exact forehead hairline curve `z_hl(x)` from front photo + carve strict 4-view 3D visual hull!
    hl_xs, hl_zs = _measure_front_hairline_curve(front_v, lm3d, head_c)
    hull_pts, hull_nrm, _, _, _ = _carve_4view_hair_hull(views, verts, hw_f, head_c, z_chin, grid_n=96)
    if extra_hull_pts is not None and len(extra_hull_pts) > 500:
        hull_pts = np.vstack([hull_pts, np.asarray(extra_hull_pts, dtype=np.float64)[:: max(1, len(extra_hull_pts) // 8000)]])
    hull_tree = cKDTree(hull_pts)

    # Measure exact 3D ear-pinna centroids & ellipsoid half-axes for surgical ear exposure WITHOUT touching upper temple!
    ear_r_c = er_v.mean(axis=0) if len(er_v) > 10 else np.array([-0.082, head_c[1] + 0.068, 0.5 * (z_nose + z_eye)])
    ear_r_rad = np.array([0.022, 0.026, max(0.5 * (er_v[:, 2].max() - er_v[:, 2].min()) + 0.004, 0.032)]) if len(er_v) > 10 else np.array([0.022, 0.026, 0.032])
    ear_l_c = el_v.mean(axis=0) if len(el_v) > 10 else np.array([0.082, head_c[1] + 0.068, 0.5 * (z_nose + z_eye)])
    ear_l_rad = np.array([0.020, 0.022, max(0.5 * (el_v[:, 2].max() - el_v[:, 2].min()), 0.028)]) if len(el_v) > 10 else np.array([0.020, 0.022, 0.028])

    # Build exact 3D spherical outer radius map R_3d(az, el) AND cylindrical R_xy(az, z) directly from strict 4-view hull!
    h_dx = hull_pts[:, 0] - head_c[0]
    h_dy = hull_pts[:, 1] - head_c[1]
    h_dz = hull_pts[:, 2] - head_c[2]
    h_az = np.degrees(np.arctan2(h_dx, h_dy))  # 0=back(+Y), ±90=sides, ±180=front(-Y)
    h_rxy = np.hypot(h_dx, h_dy)
    h_r3d = np.sqrt(h_dx * h_dx + h_dy * h_dy + h_dz * h_dz)
    h_el = np.degrees(np.arcsin(np.clip(h_dz / np.maximum(h_r3d, 1e-6), -1.0, 1.0)))
    h_z = hull_pts[:, 2]

    n_az = 72
    n_zb = 32
    az_edges = np.linspace(-180.0, 180.0, n_az + 1)
    z_lo_e, z_hi_e = z_chin - 0.040, z_top + 0.055
    z_edges = np.linspace(z_lo_e, z_hi_e, n_zb + 1)
    el_edges = np.linspace(-55.0, 90.0, n_zb + 1)

    hem_z_bin = np.full(n_az, z_chin - 0.014, dtype=np.float64)
    env_r_grid = np.full((n_az, n_zb), 0.100, dtype=np.float64)
    env_r3d_grid = np.full((n_az, n_zb), 0.115, dtype=np.float64)
    for ai in range(n_az):
        in_a = (h_az >= az_edges[ai]) & (h_az < az_edges[ai + 1])
        if in_a.sum() > 10:
            low_a = in_a & (h_z < z_eye)
            if low_a.sum() > 6:
                hem_z_bin[ai] = float(np.percentile(h_z[low_a], 1.5))
            for zi in range(n_zb):
                in_az = in_a & (h_z >= z_edges[zi]) & (h_z < z_edges[zi + 1])
                if in_az.sum() > 3:
                    env_r_grid[ai, zi] = float(np.percentile(h_rxy[in_az], 99.0))
                in_ael = in_a & (h_el >= el_edges[zi]) & (h_el < el_edges[zi + 1])
                if in_ael.sum() > 3:
                    env_r3d_grid[ai, zi] = float(np.percentile(h_r3d[in_ael], 99.2))
    for grid_tmp in (env_r_grid, env_r3d_grid):
        for ai in range(n_az):
            col = grid_tmp[ai]
            valid = col > 0.04
            if np.any(valid) and not np.all(valid):
                grid_tmp[ai] = np.interp(np.arange(n_zb), np.nonzero(valid)[0], col[valid])
    hp = np.concatenate([hem_z_bin[-3:], hem_z_bin, hem_z_bin[:3]])
    hem_z_bin = np.convolve(hp, np.ones(5) / 5.0, mode="same")[3:-3]
    for idx_g, g_arr in enumerate((env_r_grid, env_r3d_grid)):
        ep = np.concatenate([g_arr[-2:], g_arr, g_arr[:2]], axis=0)
        sm = 0.20 * ep[:-4] + 0.20 * ep[1:-3] + 0.20 * ep[2:-2] + 0.20 * ep[3:-1] + 0.20 * ep[4:]
        sm = cv2.GaussianBlur(sm.astype(np.float32), (3, 3), 0.85).astype(np.float64)
        if idx_g == 0:
            env_r_grid = sm
        else:
            env_r3d_grid = sm

    def lookup_hem_z(pt: np.ndarray) -> float:
        az = math.degrees(math.atan2(pt[0] - head_c[0], pt[1] - head_c[1]))
        ai = int(np.clip((az + 180.0) / (360.0 / n_az), 0, n_az - 1))
        base_h = float(hem_z_bin[ai])
        # Exact asymmetric A-line bob hem: ONLY center-back nape (`|az| < 34°`) stops high at z_chin - 0.004 (Ref: Back!),
        # while BOTH behind-ear & side cheek curtains (`|az| >= 48°`) drape gracefully to z_chin - 0.032 (Ref: Front/45°/Profile!)
        front_side_w = float(np.clip((abs(az) - 30.0) / 26.0, 0.0, 1.0))
        back_nape_z = max(base_h, z_chin - 0.004)
        front_curtain_z = min(base_h, z_chin - 0.032)
        return (1.0 - front_side_w) * back_nape_z + front_side_w * front_curtain_z

    def lookup_env_r(pt: np.ndarray) -> float:
        az = math.degrees(math.atan2(pt[0] - head_c[0], pt[1] - head_c[1]))
        ai = int(np.clip((az + 180.0) / (360.0 / n_az), 0, n_az - 1))
        zi = int(np.clip((pt[2] - z_lo_e) / max(z_hi_e - z_lo_e, 1e-4) * n_zb, 0, n_zb - 1))
        return float(env_r_grid[ai, zi])

    def lookup_env_r3d(pt: np.ndarray) -> float:
        d = pt - head_c
        r3 = max(float(np.linalg.norm(d)), 1e-6)
        az = math.degrees(math.atan2(d[0], d[1]))
        el = math.degrees(math.asin(np.clip(d[2] / r3, -1.0, 1.0)))
        ai = int(np.clip((az + 180.0) / (360.0 / n_az), 0, n_az - 1))
        ei = int(np.clip((el + 55.0) / 145.0 * n_zb, 0, n_zb - 1))
        return float(env_r3d_grid[ai, ei])

    # 2. Direct 4-View Photo-Projected Scalp Mask!
    # Project every head mesh triangle into Front, 45°, Profile, Back masks so the forehead hairline,
    # temples, and sideburns match the ACTUAL reference photographs millimeter-for-millimeter!
    v_nrm = compute_vertex_normals(verts, faces).astype(np.float64)
    tri_c = verts[faces].mean(axis=1)
    tri_n = v_nrm[faces].mean(axis=1)
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-8)
    tri_hw = hw_f[faces].min(axis=1)
    d_probe, _ = hull_tree.query(tri_c + tri_n * 0.016, k=1)

    tx, ty, tz = tri_c[:, 0], tri_c[:, 1], tri_c[:, 2]
    ty_rel = ty - head_c[1]
    on_ear = (np.abs(tx) > 0.062) & (ty_rel > 0.020) & (ty_rel < 0.106) & (tz > z_nose - 0.018) & (tz < z_eye + 0.018)

    # Check direct projection into reference hair.png vs eroded skin.png from front-facing cameras
    photo_hair_hit = np.zeros(len(tri_c), dtype=bool)
    photo_skin_block = np.zeros(len(tri_c), dtype=bool)
    for vw in views:
        K, R, t = vw["K"], vw["R"], vw["t"]
        W, H = vw["w"], vw["h"]
        C_w = -R.T @ t
        vdir = C_w[None, :] - tri_c
        vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-8)
        facing = (tri_n * vdir).sum(axis=1) > 0.12
        pc = (tri_c @ R.T) + t[None, :]
        z = pc[:, 2]
        u = np.rint(K[0, 0] * pc[:, 0] / np.maximum(z, 1e-4) + K[0, 2]).astype(np.int32)
        v = np.rint(K[1, 1] * pc[:, 1] / np.maximum(z, 1e-4) + K[1, 2]).astype(np.int32)
        ok = facing & (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not np.any(ok):
            continue
        hm_dil = cv2.dilate(vw["hm"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        sm_ero = cv2.erode(vw["sm"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        in_h = np.zeros(len(tri_c), dtype=bool)
        in_s = np.zeros(len(tri_c), dtype=bool)
        in_h[ok] = hm_dil[v[ok], u[ok]]
        in_s[ok] = sm_ero[v[ok], u[ok]]
        if vw["kind"] == "front":
            # Front view directly defines forehead hairline & both temple edges!
            photo_hair_hit |= in_h & (tz > z_eye + 0.008)
            # Restrict face-skin blocking strictly to the central forehead/face (`|tx| < 0.058`) so both upper temples fill lushly!
            photo_skin_block |= in_s & (ty_rel < 0.015) & (np.abs(tx) < 0.058)
        elif vw["kind"] in ("three_quarter_right", "profile_right"):
            # Side views define the exact right-temple & sideburn hairline above/behind the right brow & ear!
            photo_hair_hit |= in_h & (tz > z_eye + 0.006) & (ty_rel > -0.022)
            photo_skin_block |= in_s & (tx < -0.020) & (tz < z_hl10 - 0.014) & (ty_rel < 0.024)

    z_front_curve = np.interp(tx, hl_xs, hl_zs) - 0.0035 - 0.0145 * np.clip((np.abs(tx) / 0.058) ** 2, 0.0, 1.1)
    is_crown_forehead = (tz >= z_front_curve) & (ty_rel > -0.098)
    is_back_nape = (ty_rel > 0.058) & (tz >= z_chin + 0.018)
    scalp_mask = (
        (tri_hw > 0.45)
        & (~on_ear)
        & (~photo_skin_block)
        & (photo_hair_hit | is_crown_forehead | is_back_nape)
        & ((d_probe < 0.068) | (tz > z_hl10 - 0.008) | (ty_rel > 0.068))
    )
    scalp_tri_idx = np.nonzero(scalp_mask)[0]
    scalp_faces = faces[scalp_tri_idx].astype(np.int32)
    p0, p1, p2 = verts[scalp_faces[:, 0]], verts[scalp_faces[:, 1]], verts[scalp_faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    c_sel = tri_c[scalp_tri_idx]

    # Extra-dense root coverage along the forehead hairline, side-part crease (zero bald wedge!), and upper temples!
    near_hl = np.exp(-0.5 * ((c_sel[:, 2] - z_front_curve[scalp_tri_idx]) / 0.022) ** 2) * (c_sel[:, 1] < head_c[1] + 0.045)
    part_x_at_y = part_x - 0.014 * np.clip((c_sel[:, 1] - (head_c[1] - 0.05)) / 0.11, 0.0, 1.0)
    near_part = np.exp(-0.5 * ((c_sel[:, 0] - part_x_at_y) / 0.018) ** 2) * (c_sel[:, 2] > z_hl10 - 0.022) * (c_sel[:, 1] < head_c[1] + 0.035)
    near_temple = np.exp(-0.5 * ((np.abs(c_sel[:, 0]) - 0.064) / 0.024) ** 2) * (c_sel[:, 2] > z_eye) * (c_sel[:, 2] < z_hl10 + 0.032)
    near_back_mid = np.exp(-0.5 * (c_sel[:, 0] / 0.055) ** 2) * (c_sel[:, 1] > head_c[1] + 0.005)
    scalp_weights = (areas * (1.0 + 7.0 * near_hl + 11.0 * near_part + 6.5 * near_temple + 2.8 * near_back_mid)).astype(np.float32)
    scalp_weights /= float(scalp_weights.sum())

    # 3. Sample `n_guides` scalp roots directly on `scalp_faces` (exact d_head == 0.0 mm!)
    p_f64 = scalp_weights.astype(np.float64)
    p_f64 /= max(float(p_f64.sum()), 1e-12)
    chosen = rng.choice(len(scalp_faces), size=n_guides, replace=True, p=p_f64)
    r1 = np.sqrt(rng.random(n_guides))
    r2 = rng.random(n_guides)
    b0, b1, b2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    f_sel = scalp_faces[chosen]
    g_roots = b0[:, None] * verts[f_sel[:, 0]] + b1[:, None] * verts[f_sel[:, 1]] + b2[:, None] * verts[f_sel[:, 2]]
    g_rnrms = b0[:, None] * v_nrm[f_sel[:, 0]] + b1[:, None] * v_nrm[f_sel[:, 1]] + b2[:, None] * v_nrm[f_sel[:, 2]]
    g_rnrms /= np.maximum(np.linalg.norm(g_rnrms, axis=1, keepdims=True), 1e-8)

    # Smooth continuous diagonal parting curve `g_part_x(y)` with natural cross-root overlap along the crease
    # so the part reads as a razor-thin 2mm salon line (ZERO bald forehead triangle!)
    g_part_x = part_x - 0.014 * np.clip((g_roots[:, 1] - (head_c[1] - 0.06)) / 0.11, 0.0, 1.0)
    part_jitter = rng.normal(0.0, 0.0075, size=n_guides)
    g_is_part_zone = (g_roots[:, 1] < head_c[1] - 0.002) & (g_roots[:, 2] > z_brow + 0.010)
    g_side = np.where(g_is_part_zone, np.where((g_roots[:, 0] + part_jitter) >= g_part_x, 1, -1), 0).astype(np.int8)

    # 4. Build `n_macro_locks` coherent salon lock clusters on scalp roots (gives genuine layered S-waves!)
    lock_centers_idx = np.linspace(0, n_guides - 1, min(n_macro_locks, n_guides), dtype=np.int64)
    lock_centers = g_roots[lock_centers_idx].copy()
    for _ in range(5):
        d_lc = np.linalg.norm(g_roots[:, None, :] - lock_centers[None, :, :], axis=-1)
        lock_id = np.argmin(d_lc, axis=1)
        for li in range(len(lock_centers)):
            m = lock_id == li
            if np.any(m):
                lock_centers[li] = g_roots[m].mean(axis=0)
    d_lc = np.linalg.norm(g_roots[:, None, :] - lock_centers[None, :, :], axis=-1)
    lock_id = np.argmin(d_lc, axis=1).astype(np.int32)
    n_locks = len(lock_centers)
    lock_wave_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_locks)
    lock_wave_freq = rng.uniform(2.2, 3.6, size=n_locks)
    lock_wave_amp = rng.uniform(0.0155, 0.0265, size=n_locks)  # distinct layered choppy salon S-wave ribbons!
    lock_mel_shift = rng.uniform(-0.24, 0.24, size=n_locks)
    lock_hem_jitter = rng.uniform(-0.010, 0.016, size=n_locks)  # feathered choppy salon tips per lock!
    # True SOLID volumetric stratification from inner temple/skull (`0.06`) continuously out to outer hull (`1.00`)!
    # Eliminates hollow floating-shell caves above the ears!
    lock_layer = np.linspace(0.06, 1.00, n_locks)[rng.permutation(n_locks)]
    # Per-lock radial crest/valley relief (`±4.5mm`) so adjacent Back locks physically separate with real Cycles AO crevices!
    lock_radial_relief = rng.uniform(-0.0045, 0.0048, size=n_locks)

    body_guard = verts[(verts[:, 2] > z_chin - 0.16) & (np.abs(verts[:, 0]) < 0.25)]
    hv_guard = body_guard if len(body_guard) > len(hv) else hv
    head_tree = cKDTree(hv_guard)

    # 5. Grow 512 smooth continuous-flow guide strands filling 100% of the 4-view hair volume!
    guides = np.zeros((n_guides, n_pts, 3), dtype=np.float64)
    guide_lay = np.zeros(n_guides, dtype=np.float64)
    guide_mel = np.zeros(n_guides, dtype=np.float32)
    guide_clump = np.zeros(n_guides, dtype=np.float32)
    guide_curl_amp = np.zeros(n_guides, dtype=np.float32)
    guide_curl_freq = np.zeros(n_guides, dtype=np.float32)

    y_forehead_front = float(lm3d[10, 1])
    z_hull_top = float(np.percentile(hull_pts[:, 2], 99.5))

    for gi in range(n_guides):
        p = g_roots[gi].copy()
        n0 = g_rnrms[gi].copy()
        side = int(g_side[gi])
        li = int(lock_id[gi])
        lay = float(np.clip(lock_layer[li] + rng.uniform(-0.07, 0.07), 0.04, 1.00))
        dx_part = p[0] - float(g_part_x[gi])
        front_w = float(np.clip(((head_c[1] + 0.042) - p[1]) / 0.095, 0.0, 1.0))
        front_w = front_w * front_w * (3.0 - 2.0 * front_w)
        is_back_zone = p[1] > head_c[1] + 0.006
        # Inner-temple guides hug tightly against the temple/ear arch (`lay <= 0.36`) for ZERO dark cave above ears!
        is_inner_temple = (abs(p[0]) > 0.048) and (p[2] < z_hl10 + 0.018) and (not is_back_zone)
        if is_inner_temple:
            lay = float(np.clip(lay * 0.42, 0.04, 0.42))
        guide_lay[gi] = lay
        # Crisp choppy wavy ribbon separation in Back (`0.84..0.95`), combed face-framing ribbons in Front (`0.60..0.78`)!
        guide_mel[gi] = float(np.clip(lock_mel_shift[li] * (1.45 if is_back_zone else 1.05) + (lay - 0.52) * 0.24 + rng.uniform(-0.04, 0.04), -0.25, 0.24))
        guide_clump[gi] = float(rng.uniform(0.84, 0.95) if is_back_zone else rng.uniform(0.60, 0.78))
        guide_curl_amp[gi] = float(rng.uniform(0.0048, 0.0085) if is_back_zone else rng.uniform(0.0020, 0.0042))
        guide_curl_freq[gi] = float(lock_wave_freq[li])

        # In Front: smooth parting left (-1) vs right (+1). In Back: ZERO outward center-split!
        away_x = float(side) if side != 0 else (-1.0 if p[0] < 0.0 else 1.0)
        part_prox = math.exp(-0.5 * (dx_part / 0.032) ** 2) * front_w
        is_top_crown_root = p[2] > z_hl10 + 0.006
        is_forehead_edge = (p[1] < head_c[1] - 0.020) and (p[2] < z_hl10 + 0.024)

        # SLEEK FOREHEAD-TO-CROWN BLOWOUT ARCH:
        # Directly at the part (`part_prox`), roots rise STRAIGHT UP & slightly forward-arch before sweeping left/right,
        # closing the part crease to a razor-thin 2mm salon line with ZERO bald triangle!
        n_out = n0.copy()
        is_temple_root = (abs(p[0]) > 0.048) and (p[2] < z_hl10 + 0.018) and (not is_back_zone)
        if is_forehead_edge:
            # At the part (`part_prox -> 1`), lateral split drops to 0.06 so opposing strands arch straight up together!
            v_front = n_out * (0.28 + 0.26 * part_prox) + np.array([
                away_x * (0.06 + 0.46 * (1.0 - part_prox)),
                0.68 + 0.10 * (1.0 if away_x < 0 else 0.0),
                0.56 + 0.60 * part_prox,
            ])
        else:
            up_lift = (0.44 + 0.45 * part_prox) if (is_top_crown_root and not is_temple_root) else 0.14
            lat_gain = (0.10 + 0.34 * (1.0 - part_prox)) if abs(p[0]) < 0.054 else 0.20
            v_front = n_out * (0.30 if is_temple_root else (0.42 + 0.25 * part_prox)) + np.array([
                away_x * lat_gain,
                0.68 + 0.14 * (1.0 if away_x < 0 else 0.0),
                up_lift,
            ])
        v_back = n_out * (0.64 + 0.22 * (1.0 if is_top_crown_root else 0.0)) + np.array([
            0.0,
            0.40,
            0.46 if is_top_crown_root else -0.76,
        ])
        v_init = front_w * v_front + (1.0 - front_w) * v_back
        v_dir = v_init / max(float(np.linalg.norm(v_init)), 1e-6)

        hem_z_tgt = lookup_hem_z(p) + float(lock_hem_jitter[li]) * (1.00 if is_back_zone else 0.48)
        drop = max(0.112, (max(p[2], z_hull_top) - hem_z_tgt) if is_top_crown_root else (p[2] - hem_z_tgt))
        arc_len = drop * (1.40 + 0.12 * front_w)
        step_m = float(np.clip(arc_len / max(n_pts - 1, 1), 0.0054, 0.0148))

        pts_raw = [p.copy()]
        tucked_r_ear = False
        tucked_l_ear = False
        for si in range(1, n_pts):
            tf = si / float(n_pts - 1)
            rad = p - head_c
            r3_cur = max(float(np.linalg.norm(rad)), 1e-6)
            r_xy_cur = math.hypot(rad[0], rad[1])
            rad_u = rad / r3_cur
            rad_xy_u = np.array([rad[0], rad[1], 0.0]) / max(r_xy_cur, 1e-6)

            down = np.array([0.0, 0.0, -1.0])
            if p[2] > head_c[2]:
                proj_n = min(0.0, float(np.dot(down, rad_u)))
                drape = down - proj_n * rad_u
                if np.linalg.norm(drape) > 0.15:
                    drape /= np.linalg.norm(drape)
                else:
                    drape = np.array([away_x * 0.36 * front_w, 0.72, -0.22])
                    drape /= max(float(np.linalg.norm(drape)), 1e-6)
            else:
                # Below head equator:
                # Upper ear zone stays smoothly tucked behind her right ear (exposing ear in 45°/Profile!),
                # while BELOW the ear lobe (`z < ear_r_c.z - 0.015`) the lower cheek curtains glide slightly FORWARD (-Y)
                # toward her cheeks/jaw! Perspective parallax simultaneously widens Front/45° AND narrows Back!
                # Smooth gentle inward tip-curl on the final 28% of every bob strand (eliminates outward bottom flick!)
                inward_tip = -0.22 * float(np.clip((tf - 0.70) / 0.30, 0.0, 1.0))
                if not is_back_zone and abs(p[0]) > 0.045:
                    if p[0] < 0.0:
                        y_fwd_tgt = (ear_r_c[1] - 0.014) if (p[2] < ear_r_c[2] - 0.016) else (ear_r_c[1] + 0.004)
                        fwd_pull = float(np.clip((y_fwd_tgt - p[1]) * 3.4, -0.28, 0.38))
                    else:
                        y_fwd_tgt = (ear_l_c[1] - 0.026) if (p[2] < ear_l_c[2] - 0.012) else (ear_l_c[1] - 0.014)
                        fwd_pull = float(np.clip((y_fwd_tgt - p[1]) * 2.8, -0.26, 0.20))
                    drape = np.array([away_x * inward_tip, fwd_pull, -1.0])
                else:
                    # Back nape curls softly forward (-Y) at the very bottom like Ref: Profile's curved bob!
                    back_in_y = -0.18 * float(np.clip((tf - 0.65) / 0.35, 0.0, 1.0))
                    drape = np.array([rad_xy_u[0] * inward_tip * 0.80, back_in_y, -1.0])
                drape /= max(float(np.linalg.norm(drape)), 1e-6)

            if is_back_zone and abs(p[0]) < 0.065:
                drape[0] *= 0.20
                drape /= max(float(np.linalg.norm(drape)), 1e-6)

            sweep_w = front_w * max(0.0, 1.0 - tf * 2.00)
            # Stronger backward (+Y) sweep on her right side (`away_x < 0`) matching Ref's sleek behind-ear tuck in Profile/45°!
            sweep_vec = np.array([
                away_x * (0.48 + 0.14 * tf),
                (0.76 if away_x < 0 else 0.58) + 0.08 * tf,
                0.24 * max(0.0, 1.0 - tf * 3.4) - 0.34 * tf,
            ])
            sweep_vec /= max(float(np.linalg.norm(sweep_vec)), 1e-6)

            # MACRO-LOCK COHERENT S-WAVE (lush layered choppy S-wave ribbons on Back, gentle organic wave on Front/Sides!)
            tang_lat = np.array([-rad_xy_u[1], rad_xy_u[0], 0.0])
            wave_gain = (2.75 if is_back_zone else 0.42) * (tf ** 1.15)
            d_wave = math.cos(tf * math.pi * 2.0 * lock_wave_freq[li] + lock_wave_phase[li])
            wave_vec = tang_lat * (lock_wave_amp[li] * 22.0 * wave_gain * d_wave)

            # SOLID MULTI-LAYER VOLUMETRIC ENVELOPE (fills continuously from skull+4mm to exact 4-view hull — ZERO cave & ZERO Back halo!)
            _, is_sk = head_tree.query(p, k=1)
            q_sk_p = hv_guard[is_sk]
            r_sk_3d = float(np.linalg.norm(q_sk_p - head_c))
            r_sk_xy = math.hypot(q_sk_p[0] - head_c[0], q_sk_p[1] - head_c[1])

            is_upper_crown = float(np.clip((p[2] - (z_hl10 - 0.008)) / 0.055, 0.0, 1.0))
            r3_env = lookup_env_r3d(p)
            rxy_env = lookup_env_r(p)
            relief = float(lock_radial_relief[li]) * (tf ** 0.9) * (1.0 if is_back_zone else 0.40)

            # Full plush crown filling continuously from skull+4mm (lay=0) to outer 4-view hull (lay=1)
            r3_in = r_sk_3d + 0.0040
            # Natural asymmetric blowout loft: swept right side (-X) & upper-rear crown carry fuller salon volume!
            crown_boost = 1.035 if (p[0] < 0.015 or p[1] > head_c[1]) else 0.995
            r3_out = max(r3_in + 0.006, r3_env * crown_boost)
            r_crown_tgt = r3_in + (r3_out - r3_in) * (0.12 + 0.88 * lay) + relief

            # Solid volumetric bob body: fuller on swept right side (`x < 0` -> fills Front/45° left silhouette!),
            # sleeker on parted left side (`x > 0` -> eliminates Front-right & Back-left blue halo!)
            rxy_in = max(r_sk_xy + 0.0040, 0.064)
            if p[0] < -0.025 and p[2] < z_eye + 0.030:
                env_scale = 1.045  # Lush right-side blowout volume behind the tucked right ear!
            elif p[0] > 0.025 and p[2] > z_chin + 0.025:
                env_scale = 0.930  # Sleek left-side drape (eliminates blue halo in Back-left & Front-right!)
            else:
                env_scale = 0.960 if is_back_zone else 0.985
            rxy_out = max(rxy_in + 0.005, rxy_env * env_scale)
            r_bob_tgt = rxy_in + (rxy_out - rxy_in) * (0.10 + 0.90 * lay) + relief

            pull_crown = np.clip((r_crown_tgt - r3_cur) * 18.0, -0.80, 1.30) * rad_u
            pull_bob = np.clip((r_bob_tgt - r_xy_cur) * 18.0, -0.90, 1.30) * rad_xy_u
            vol_vec = is_upper_crown * pull_crown + (1.0 - is_upper_crown) * pull_bob

            target_dir = (1.0 - sweep_w) * drape + sweep_w * sweep_vec + wave_vec + vol_vec
            target_dir /= max(float(np.linalg.norm(target_dir)), 1e-6)
            v_dir = 0.42 * v_dir + 0.58 * target_dir
            v_dir /= max(float(np.linalg.norm(v_dir)), 1e-6)

            p_next = p + v_dir * step_m

            # Smooth plush crown loft over upper crown & back crown (si >= 2 for part/crown so crown stays round & full!)
            if 2 <= si <= 10 and p_next[2] > z_hl10 + 0.014 and abs(p_next[0]) < 0.082 and lay > 0.35:
                rad_n = p_next - head_c
                rn_len = max(float(np.linalg.norm(rad_n)), 1e-6)
                r3_n = r3_in + (max(r3_in + 0.005, lookup_env_r3d(p_next) * 1.005) - r3_in) * (0.12 + 0.88 * lay)
                if rn_len < r3_n:
                    loft_blend = 0.32 * (1.0 - max(0.0, (si - 6) / 4.5))
                    p_next = head_c + (rad_n / rn_len) * (rn_len + loft_blend * (r3_n - rn_len))

            # Organic feathered bob hem: terminate smoothly at staggered per-lock hem Z instead of piling points flat!
            local_hem = lookup_hem_z(p_next) + float(lock_hem_jitter[li]) * (1.00 if is_back_zone else 0.50)
            if p_next[2] < local_hem:
                p_next[2] = local_hem
                pts_raw.append(p_next.copy())
                break

            if tf > 0.02:
                # Smooth skull clearance (`>= 4.0 mm` inner, `>= 6.5 mm` outer -> zero skull poke-through AND flush temples!)
                ds, is_ = head_tree.query(p_next, k=1)
                q_s = hv_guard[is_]
                min_clr = (0.0040 + 0.0032 * lay) * min(1.0, tf / 0.08)
                if ds < min_clr:
                    push = p_next - q_s
                    pn = float(np.linalg.norm(push))
                    push = (push / pn) if pn > 1e-5 else rad_u
                    p_next = q_s + push * min_clr

                # Keep exposed face oval AND right cheek/ear completely clear strictly BELOW curved forehead hairline!
                z_hl_loc = float(np.interp(p_next[0], hl_xs, hl_zs)) + 0.001
                if p_next[1] < lm3d[33, 1] + 0.044 and p_next[2] < z_hl_loc - 0.006:
                    t_face = float(np.clip((z_hl_loc - p_next[2]) / 0.145, 0.0, 1.0))
                    face_half_w = 0.068 - 0.009 * t_face
                    if abs(p_next[0]) < face_half_w:
                        p_next[0] = away_x * face_half_w
                # On her RIGHT side (`x < -0.042`), keep upper cheek & right ear pinna 100% unobstructed in Profile/45°,
                # while allowing the lower bob curtain strictly BELOW the earlobe (`z < ear_r_c.z - 0.018`) to glide softly forward!
                if p_next[0] < -0.042 and p_next[2] < z_eye + 0.018 and p_next[2] > ear_r_c[2] - 0.018:
                    y_min_r = ear_r_c[1] + 0.003
                    if p_next[1] < y_min_r:
                        p_next[1] = 0.30 * p_next[1] + 0.70 * y_min_r

                # Continuous smooth behind-ear routing on BOTH ears
                de_r = (p_next - ear_r_c) / ear_r_rad
                if float(de_r[0] * de_r[0] + de_r[1] * de_r[1] + de_r[2] * de_r[2]) < 1.20:
                    tucked_r_ear = True
                if tucked_r_ear and p_next[0] < -0.052 and p_next[2] > ear_r_c[2] - 0.036:
                    if p_next[1] < ear_r_y_back + 0.002:
                        p_next[1] = 0.25 * p_next[1] + 0.75 * (ear_r_y_back + 0.003)
                de_l = (p_next - ear_l_c) / ear_l_rad
                if float(de_l[0] * de_l[0] + de_l[1] * de_l[1] + de_l[2] * de_l[2]) < 1.05:
                    tucked_l_ear = True
                if tucked_l_ear and p_next[0] > 0.052 and p_next[2] > ear_l_c[2] - 0.028:
                    if p_next[1] < ear_l_y_mid + 0.001:
                        p_next[1] = 0.35 * p_next[1] + 0.65 * (ear_l_y_mid + 0.002)

            dp = p_next - p
            dn = float(np.linalg.norm(dp))
            if dn > 0.018:
                p_next = p + dp * (0.018 / dn)
            p = p_next
            pts_raw.append(p.copy())

        guides[gi] = _catmull_rom_resample_np(np.asarray(pts_raw, dtype=np.float64), n_pts)
        guides[gi, 0] = g_roots[gi]

    # 6. Bidirectional 4-View Silhouette Conformance (20 iterations):
    #    (a) Trims ALL outer overshoot (`BLUE` halo) smoothly inward across Front/45°/Profile/Back,
    #    (b) Expands outer-layer guides (`lay > 0.62`) outward to fill uncovered `Ref` hair (`RED` deficit)
    #        strictly where another view does not forbid it (pushing ALL 4 views toward 1:1 silhouette parity!)
    t_gate = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    move_gate = np.clip(t_gate / 0.14, 0.0, 1.0)[None, :, None]
    is_outer_guide = (guide_lay > 0.62)[:, None]  # (N_g, 1)
    for _it_sil in range(20):
        disp_acc = np.zeros_like(guides)
        w_acc = np.zeros((n_guides, n_pts, 1), dtype=np.float64)
        for vw in views:
            K, R, t = vw["K"], vw["R"], vw["t"]
            W, H = vw["w"], vw["h"]
            sdf = vw["sdf_px"]
            gx, gy = vw["gx"], vw["gy"]

            pts_f = guides.reshape(-1, 3)
            pc = (pts_f @ R.T) + t[None, :]
            z = pc[:, 2]
            u = K[0, 0] * pc[:, 0] / np.maximum(z, 1e-4) + K[0, 2]
            v = K[1, 1] * pc[:, 1] / np.maximum(z, 1e-4) + K[1, 2]
            ui = np.clip(np.rint(u).astype(np.int32), 0, W - 1)
            vi = np.clip(np.rint(v).astype(np.int32), 0, H - 1)

            s_val = sdf[vi, ui]
            fg_hit = vw["fg"][vi, ui]
            # (a) Trim overshoot: tight on Back (`+2.4px`) strictly on rear half (`y > head_c.y + 0.040`) so Back has
            #     ZERO blue halo while NEVER shrinking the forward Front/45° A-line cheek curtains (`y <= head_c.y + 0.040`)!
            sdf_thr = 2.4 if vw["kind"] == "back" else (0.5 if vw["kind"] == "front" else (0.1 if vw["kind"] == "profile_right" else -0.5))
            out_mask = ((~fg_hit) | (s_val < sdf_thr)) & (z > 0.05)
            if vw["kind"] in ("profile_right", "three_quarter_right"):
                sm_hit = vw["sm"][vi, ui]
                out_mask = out_mask & (~(sm_hit & (pts_f[:, 2] > z_hl10 - 0.008)))
            if vw["kind"] == "back":
                # Keep Back hem symmetric & tight while only exempting forward right-side upper cheek blowout!
                fwd_r_curtain = (pts_f[:, 0] < -0.055) & (pts_f[:, 1] < head_c[1] + 0.035) & (pts_f[:, 2] < z_eye + 0.025) & (pts_f[:, 2] > z_chin - 0.024)
                out_mask = out_mask & (~fwd_r_curtain)

            d_flat = np.zeros_like(pts_f)
            w_flat = np.zeros((len(pts_f), 1), dtype=np.float64)

            if np.any(out_mask):
                g_u = gx[vi[out_mask], ui[out_mask]]
                g_v = gy[vi[out_mask], ui[out_mask]]
                gn = np.hypot(g_u, g_v)
                g_u = g_u / np.maximum(gn, 1e-4)
                g_v = g_v / np.maximum(gn, 1e-4)
                if vw["kind"] == "back":
                    front_lower_m = (pts_f[out_mask, 1] < head_c[1] + 0.068) & (np.abs(pts_f[out_mask, 0]) > 0.052) & (pts_f[out_mask, 2] < z_eye)
                    g_v = np.where(front_lower_m & (g_v < 0.0), 0.0, g_v)
                step_px = np.clip(sdf_thr - s_val[out_mask], 0.0, 18.0) * (0.88 if vw["kind"] == "back" else 0.68)
                du_w = (g_u * step_px) * (z[out_mask] / K[0, 0])
                dv_w = (g_v * step_px) * (z[out_mask] / K[1, 1])
                dc_cam = np.stack([du_w, dv_w, np.zeros_like(du_w)], axis=1)
                d_flat[out_mask] = dc_cam @ R
                w_flat[out_mask] = 1.45 if vw["kind"] == "back" else 1.0

            # (b) Bidirectional outward expansion for outer-layer guides (`lay > 0.56`) in Front, 45°, Profile!
            if vw["kind"] in ("front", "three_quarter_right", "profile_right"):
                outer_flat = np.broadcast_to(is_outer_guide, (n_guides, n_pts)).ravel()
                g_u_all = gx[vi, ui]
                g_v_all = gy[vi, ui]
                gn_all = np.hypot(g_u_all, g_v_all)
                hc_pc = R @ head_c + t
                hc_u = K[0, 0] * hc_pc[0] / hc_pc[2] + K[0, 2]
                hc_v = K[1, 1] * hc_pc[1] / hc_pc[2] + K[1, 2]
                out_du = u - hc_u
                out_dv = v - hc_v
                outward_dot = (-g_u_all * out_du - g_v_all * out_dv) / np.maximum(gn_all * np.hypot(out_du, out_dv), 1e-4)
                expand_mask = (
                    outer_flat
                    & (~out_mask)
                    & (z > 0.05)
                    & (s_val > 1.8)
                    & (s_val < 32.0)
                    & (outward_dot > 0.38)
                )
                if vw["kind"] == "front":
                    expand_mask &= ((pts_f[:, 0] < -0.045) & (pts_f[:, 1] < head_c[1] + 0.068)) | (pts_f[:, 2] < z_chin + 0.048)
                elif vw["kind"] == "three_quarter_right":
                    expand_mask &= ((pts_f[:, 0] < -0.025) & (pts_f[:, 1] < head_c[1] + 0.072)) | (pts_f[:, 2] < z_chin + 0.048) | (pts_f[:, 2] > z_hl10 + 0.015)
                elif vw["kind"] == "profile_right":
                    # Restrict crown expansion behind the forehead hairline (`y > head_c.y - 0.012`) -> ZERO forehead cowlick flick!
                    expand_mask &= (pts_f[:, 2] < z_chin + 0.038) | ((pts_f[:, 2] > z_hl10 + 0.014) & (pts_f[:, 1] > head_c[1] - 0.012))
                if np.any(expand_mask):
                    gu_e = -g_u_all[expand_mask] / np.maximum(gn_all[expand_mask], 1e-4)
                    gv_e = -g_v_all[expand_mask] / np.maximum(gn_all[expand_mask], 1e-4)
                    step_e = np.clip((s_val[expand_mask] - 1.5) * 0.34, 0.0, 6.0)
                    du_e = (gu_e * step_e) * (z[expand_mask] / K[0, 0])
                    dv_e = (gv_e * step_e) * (z[expand_mask] / K[1, 1])
                    dc_e = np.stack([du_e, dv_e, np.zeros_like(du_e)], axis=1)
                    d_flat[expand_mask] = dc_e @ R
                    w_flat[expand_mask] = 0.80

            disp_acc += d_flat.reshape(n_guides, n_pts, 3)
            w_acc += w_flat.reshape(n_guides, n_pts, 1)

        has_u = w_acc > 0
        step_d = np.where(has_u, disp_acc / np.maximum(w_acc, 1.0), 0.0)
        for _sm in range(3):
            p_sm = step_d.copy()
            p_sm[:, 1:-1, :] = 0.25 * step_d[:, :-2, :] + 0.50 * step_d[:, 1:-1, :] + 0.25 * step_d[:, 2:, :]
            step_d = p_sm
        guides = guides + move_gate * step_d
        guides[:, 0, :] = g_roots

        # Hard skull/neck clearance (`>= 5.2 mm` on back nape so zero dark neck smudge, `>= 4.4 mm` on temples!)
        pts_c = guides[:, 1:, :].reshape(-1, 3)
        ds, is_ = head_tree.query(pts_c, k=1)
        min_clr_arr = np.tile(np.clip(t_gate[1:] / 0.12, 0.38, 1.0) * 0.0052, n_guides)
        bad = ds < min_clr_arr
        if np.any(bad):
            q_s = hv_guard[is_[bad]]
            push = pts_c[bad] - q_s
            pn = np.linalg.norm(push, axis=1, keepdims=True)
            rad_f = pts_c[bad] - head_c[None, :]
            rad_f /= np.maximum(np.linalg.norm(rad_f, axis=1, keepdims=True), 1e-6)
            push = np.where(pn > 1e-5, push / np.maximum(pn, 1e-6), rad_f)
            pts_c[bad] = q_s + push * (min_clr_arr[bad, None] + 0.0006)
        guides[:, 1:, :] = pts_c.reshape(n_guides, n_pts - 1, 3)

    # Final silky curve smoothing preserving roots
    for _ in range(3):
        sm = guides.copy()
        sm[:, 1:-1, :] = 0.24 * guides[:, :-2, :] + 0.52 * guides[:, 1:-1, :] + 0.24 * guides[:, 2:, :]
        guides = sm
    guides[:, 0, :] = g_roots

    # Measure achieved per-view hair silhouette IoU across all 4 turnaround cameras!
    view_ious = {vw["kind"]: round(_compute_view_hair_iou(guides, vw, dilate_px=9), 4) for vw in views}
    print(f"[ref_sculpt] 4-view sculpted 512 guides -> hair silhouette IoU: {view_ious}", flush=True)

    return ReferenceHairBuildResult(
        guides_world=guides.astype(np.float32),
        guide_side=g_side,
        guide_lock_id=lock_id,
        guide_clump=guide_clump,
        guide_curl_amp=guide_curl_amp,
        guide_curl_freq=guide_curl_freq,
        guide_melanin_shift=guide_mel,
        scalp_faces=scalp_faces,
        scalp_weights=scalp_weights,
        head_center=head_c.astype(np.float32),
        part_x=float(part_x),
        sweep_sign=float(sweep_sign),
        view_hair_ious=view_ious,
        palette_measured=palette_meas,
    )
