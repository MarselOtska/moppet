"""2D frontal-plane non-rigid ICP neck & shoulder silhouette fitter + neck bake-weight extension.

Why: When a character starts from a different-phenotype `source_blend_path` (e.g. a male subject fitted
onto a female seed body), Stage 2 `fit_face` only moves head vertices (`head_weight > 0`), leaving the
neck width and trapezius slope locked to the seed body.

What it does (symmetric, head strictly frozen `head_weight > 0.7`, hair-curtain safe):
  1. Extracts the front reference's hair-free neck & shoulder outer half-width curve below the chin,
     skipping any row edge occluded by hanging hair (`hair.png`) so long/bob hairstyles never inflate
     the neck, and subtracting `tee_mm` along the outward normal where the outline is clothing.
  2. Iterates 2D frontal-plane Gaussian-kernel ICP to align the mesh's neck/trapezius/shoulder outline
     to the reference while keeping head vertices strictly untouched (`w_region = 0` for `hw >= 0.7`).
  3. Scales the neck column's anterior-posterior Y depth about its center axis by the same width ratio
     (fading smoothly into the trapezius) for neutral isotropic neck cross-section.
  4. Samples the exact same displacement field onto a regular `(gx, gz)` grid so `apply_face_fit.py`
     can retarget the armature's rest bones in sync with the mesh (bind pose == rest pose).
  5. Raises the bake copy of `head_weight` smoothly up to `0.37` over exposed neck vertices above the
     collar plane so Stage 3 skin projection covers the bare neck while preserving `head_weight_pipeline`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree


def _smoothstep(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rasterize_sil(
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    W: int,
    H: int,
    *,
    scale: float = 0.5,
    pad: float = 0.5,
) -> np.ndarray:
    """Fast OpenCV triangle-fill silhouette on a padded canvas `(1 + 2*pad)` times the frame."""
    pc = verts @ R.T + t
    z_safe = np.maximum(pc[:, 2], 1e-5)
    u = (K[0, 0] * pc[:, 0] / z_safe + K[0, 2]) * scale + pad * W * scale
    v = (K[1, 1] * pc[:, 1] / z_safe + K[1, 2]) * scale + pad * H * scale
    cw = max(16, int(round(W * scale * (1.0 + 2.0 * pad))))
    ch = max(16, int(round(H * scale * (1.0 + 2.0 * pad))))
    m = np.zeros((ch, cw), dtype=np.uint8)
    pts = np.stack([u, v], axis=1)
    ok = (pc[faces, 2] > 0.05).all(axis=1)
    tri = np.rint(pts[faces[ok]] * 16.0).astype(np.int32)
    for p in tri:
        cv2.fillConvexPoly(m, p, 1, lineType=cv2.LINE_8, shift=4)
    return m > 0


def _unproject_to_frontal_plane(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    y_plane: float,
) -> tuple[np.ndarray, np.ndarray]:
    C = -R.T @ t
    dw = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=np.float64)], axis=1) @ R
    denom = np.where(np.abs(dw[:, 1]) < 1e-8, 1e-8, dw[:, 1])
    lam = (y_plane - C[1]) / denom
    P = C[None, :] + lam[:, None] * dw
    return P[:, 0], P[:, 2]


def _half_width_curve(
    mask: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    W: int,
    H: int,
    y_plane: float,
    z_top: float,
    *,
    scale: float = 1.0,
    pad: float = 0.0,
    skin: np.ndarray | None = None,
    hair_dil: np.ndarray | None = None,
    frame_only: bool = False,
) -> np.ndarray:
    """Extract symmetric outer half-width polyline `[(half_width, z, shirt_flag)]` from top downward."""
    off_x = pad * W * scale
    off_y = pad * H * scale
    rows = np.nonzero(mask.any(axis=1))[0]
    out: list[tuple[float, float, float]] = []
    for r in rows:
        xs = np.nonzero(mask[r])[0]
        if len(xs) < 4:
            continue
        uL = (float(xs[0]) - off_x) / scale
        uR = (float(xs[-1]) - off_x) / scale
        vv = (float(r) - off_y) / scale
        okL = (not frame_only) or (uL > 2.0)
        okR = (not frame_only) or (uR < float(W - 3))
        if hair_dil is not None and 0 <= int(round(vv)) < H:
            ri = int(round(vv))
            if okL and hair_dil[ri, int(np.clip(round(uL), 0, W - 1))]:
                okL = False
            if okR and hair_dil[ri, int(np.clip(round(uR), 0, W - 1))]:
                okR = False
        if not (okL or okR):
            continue
        (xl, xr), (zl, zr) = _unproject_to_frontal_plane(
            K, R, t, np.array([uL, uR], dtype=np.float64), np.array([vv, vv], dtype=np.float64), y_plane
        )
        ws: list[float] = []
        zs: list[float] = []
        sh: list[float] = []
        ri_c = int(np.clip(round(vv), 0, H - 1))
        if okL:
            ws.append(-float(xl))
            zs.append(float(zl))
            sh.append(1.0 if (skin is not None and not skin[ri_c, min(int(uL) + 3, W - 1)]) else 0.0)
        if okR:
            ws.append(float(xr))
            zs.append(float(zr))
            sh.append(1.0 if (skin is not None and not skin[ri_c, max(int(uR) - 3, 0)]) else 0.0)
        w_m = float(np.mean(ws))
        z_m = float(np.mean(zs))
        if z_m <= z_top and w_m > 0.01:
            out.append((w_m, z_m, float(np.mean(sh))))
    if not out:
        return np.zeros((0, 3), dtype=np.float64)
    c = np.asarray(out, dtype=np.float64)
    return c[np.argsort(-c[:, 1])]


def _resample_poly(poly: np.ndarray, step: float = 0.002) -> np.ndarray:
    if len(poly) < 2:
        return poly.copy()
    seg = np.linalg.norm(np.diff(poly[:, :2], axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    poly = poly[keep]
    if len(poly) < 2:
        return poly.copy()
    seg = np.linalg.norm(np.diff(poly[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < step:
        return poly.copy()
    si = np.arange(0.0, s[-1], step)
    return np.stack([np.interp(si, s, poly[:, k]) for k in range(poly.shape[1])], axis=1)


def _kernel_field(P: np.ndarray, src: np.ndarray, e: np.ndarray, sigma: float, lam: float) -> np.ndarray:
    """Symmetric Gaussian kernel regression of 2D outline displacements `(dx, dz)`."""
    S = np.concatenate([src, src * np.array([-1.0, 1.0])], axis=0)
    E = np.concatenate([e, e * np.array([-1.0, 1.0])], axis=0)
    out = np.zeros((len(P), 2), dtype=np.float64)
    inv_2sig2 = 0.5 / (sigma * sigma)
    for i in range(0, len(P), 4000):
        d2 = ((P[i : i + 4000, None, :] - S[None, :, :]) ** 2).sum(axis=2)
        Kw = np.exp(-d2 * inv_2sig2)
        out[i : i + 4000] = (Kw @ E) / (Kw.sum(axis=1, keepdims=True) + lam)
    return out


def compute_neck_bake_head_weight(
    verts: np.ndarray,
    head_weight: np.ndarray,
    z_chin: float,
    collar_line: tuple[tuple[float, float], tuple[float, float]] | list[list[float]] | None = None,
) -> np.ndarray:
    """Extend bake-time `head_weight` smoothly up to 0.37 over the exposed neck above the collar plane.

    Stage 3 only projects photos where `head_weight > 0.16`, which otherwise stops ~2 cm below the chin.
    Raising the bake copy to `<= 0.37` enables full neck projection while staying below the `0.62`
    skin-mask gate so shirt/backdrop pixels remain excluded.
    """
    V = np.asarray(verts, dtype=np.float64)
    hw = np.asarray(head_weight, dtype=np.float64)
    if collar_line is not None:
        (c_yf, c_zf), (c_yb, c_zb) = collar_line
    else:
        (c_yf, c_zf), (c_yb, c_zb) = (-0.065, z_chin - 0.074), (0.034, z_chin - 0.010)
    dy = float(c_yb - c_yf)
    if abs(dy) < 1e-5:
        dy = 0.099
    z_col = float(c_zf) + float(c_zb - c_zf) / dy * (np.clip(V[:, 1], float(c_yf) - 0.05, float(c_yb) + 0.03) - float(c_yf))
    tb = _smoothstep((V[:, 2] - (z_col - 0.045)) / 0.03)
    hw_bake = np.maximum(hw, 0.37 * tb * (V[:, 2] < z_chin + 0.03).astype(np.float64))
    return hw_bake.astype(np.float32)


def fit_neck_shoulders_to_front(
    verts: np.ndarray,
    faces: np.ndarray,
    head_weight: np.ndarray,
    landmark_map: dict[str, Any] | None,
    front_cam: dict[str, Any],
    *,
    skin_mask: np.ndarray,
    hair_mask: np.ndarray | None = None,
    shirt_mask: np.ndarray | None = None,
    fg_mask: np.ndarray | None = None,
    collar_line: list[list[float]] | None = None,
    tee_mm: float = 3.5,
    sigma: float = 0.026,
    lam: float = 0.8,
    step: float = 0.6,
    iters: int = 45,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray] | None, dict[str, Any]]:
    """Fit neck & shoulder silhouette to the front reference while keeping the head strictly frozen.

    Returns `(verts_new, hw_bake, field_dict, report)`. If too few hair-free neck/shoulder samples are
    available (e.g. completely occluded neck), returns original `verts` with safe `hw_bake` and
    `field_dict = None`.
    """
    V0 = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    hw = np.asarray(head_weight, dtype=np.float64)

    K = np.asarray(front_cam["K"], dtype=np.float64)
    R = np.asarray(front_cam["R"], dtype=np.float64)
    t = np.asarray(front_cam["t"], dtype=np.float64)
    W = int(front_cam["width"])
    H = int(front_cam["height"])

    if landmark_map is not None and len(landmark_map.get("face_idx", [])) > 152:
        lm_f = np.asarray(landmark_map["face_idx"], dtype=np.int64)
        lm_b = np.asarray(landmark_map["bary"], dtype=np.float64)
        L3 = (V0[F[lm_f]] * lm_b[:, :, None]).sum(axis=1)
        z_chin = float(L3[152, 2])
    else:
        head_z = V0[hw > 0.5, 2] if np.any(hw > 0.5) else V0[:, 2]
        z_chin = float(np.percentile(head_z, 8))

    z_top = z_chin - 0.010
    neck_v = V0[(hw > 0.02) & (hw < 0.65) & (V0[:, 2] < z_chin) & (V0[:, 2] > z_chin - 0.14)]
    y_plane = float(np.median(neck_v[:, 1])) if len(neck_v) >= 20 else -0.030

    def _to_bool(m: np.ndarray | None) -> np.ndarray | None:
        if m is None:
            return None
        arr = np.asarray(m)
        if arr.shape[:2] != (H, W):
            arr = cv2.resize(arr.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        return arr > 127 if arr.dtype != bool else arr

    sk_b = _to_bool(skin_mask)
    hr_b = _to_bool(hair_mask)
    sh_b = _to_bool(shirt_mask)
    fg_b = _to_bool(fg_mask)
    if sk_b is None:
        hw_bake = compute_neck_bake_head_weight(V0, hw, z_chin, collar_line=collar_line)
        return V0.astype(np.float32), hw_bake, None, {"skipped": True, "reason": "missing_skin_mask"}

    # Reclaim dark shirt-collar pixels below the chin that heuristic ingest misclassified as `hair.png`
    # (when a crew-neck tee rises above y=0.74*H, a disconnected hair blob sitting directly on top of
    # `shirt_mask` strictly below the chin is clothing, NOT hanging hair — leaving it in hair deletes
    # the entire mid-neck curve and causes upper-neck bulging!).
    if hr_b is not None and sh_b is not None and np.any(hr_b) and np.any(sh_b):
        pc_c0 = np.array([0.0, y_plane, z_chin]) @ R.T + t
        v_chin_px = int(round(K[1, 1] * pc_c0[1] / max(pc_c0[2], 1e-4) + K[1, 2]))
        sh_touch = cv2.dilate(sh_b.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        n_hc, hc_lbl, hc_st, _ = cv2.connectedComponentsWithStats(hr_b.astype(np.uint8), connectivity=8)
        reclaimed = np.zeros_like(hr_b)
        for ci in range(1, n_hc):
            top_y = int(hc_st[ci, cv2.CC_STAT_TOP])
            comp = hc_lbl == ci
            # Only reclaim components whose top starts at/below chin AND that directly touch the shirt
            if top_y >= max(0, v_chin_px - 6) and np.any(comp & sh_touch):
                reclaimed |= comp
        if np.any(reclaimed):
            hr_b = hr_b & (~reclaimed)
            sh_b = sh_b | reclaimed

    hair_dil = (
        cv2.dilate(hr_b.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        if hr_b is not None and np.any(hr_b)
        else None
    )

    # Hair-safe body mask: skin | shirt (never hair!). Falls back to fg & ~hair_dil when shirt mask is absent.
    if sh_b is not None and np.any(sh_b):
        body_ref = sk_b | sh_b
    elif fg_b is not None and np.any(fg_b):
        body_ref = fg_b & (~hair_dil if hair_dil is not None else True)
    else:
        body_ref = sk_b

    raw_curve = _half_width_curve(
        body_ref, K, R, t, W, H, y_plane, z_top, scale=1.0, pad=0.0, skin=sk_b, hair_dil=hair_dil, frame_only=True
    )
    if len(raw_curve) < 20:
        hw_bake = compute_neck_bake_head_weight(V0, hw, z_chin, collar_line=collar_line)
        return V0.astype(np.float32), hw_bake, None, {"skipped": True, "reason": f"few_ref_samples:{len(raw_curve)}"}

    rc = _resample_poly(raw_curve, step=0.002)
    if len(rc) < 16:
        hw_bake = compute_neck_bake_head_weight(V0, hw, z_chin, collar_line=collar_line)
        return V0.astype(np.float32), hw_bake, None, {"skipped": True, "reason": f"few_resampled:{len(rc)}"}

    # Remove tee thickness along the outward normal strictly on clothing rows
    tan = np.gradient(rc[:, :2], axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
    nrm *= np.sign((nrm * np.array([1.0, 0.3])).sum(axis=1, keepdims=True))
    k_sh = min(13, max(3, (len(rc) // 2) * 2 - 1))
    pad_sh = k_sh // 2
    shirt_w = np.convolve(np.pad(rc[:, 2], pad_sh, mode="edge"), np.ones(k_sh) / k_sh, mode="valid")
    ref_curve = rc[:, :2] - nrm * (float(tee_mm) / 1000.0) * shirt_w[:, None]
    ref_tree = cKDTree(ref_curve)

    # Region weights: head (hw >= 0.7) is strictly frozen (w_region == 0.0), AND fade smoothly above
    # the lower neck / occluded hair ceiling so the posterior neck behind the jaw/occiput NEVER bulges!
    z_ref_max = float(ref_curve[:, 1].max())
    z_ref_min = float(ref_curve[:, 1].min())
    w_hw = 1.0 - _smoothstep((hw - 0.18) / 0.50)
    # Upper vertical fade: reach 0 cleanly by z_chin + 0.022 (and lower if hanging hair occluded upper neck)
    z_fade_lo = min(z_chin - 0.016, z_ref_max + 0.004)
    w_z_top = 1.0 - _smoothstep((V0[:, 2] - z_fade_lo) / 0.038)
    w_region = w_hw * w_z_top
    gx, gz = np.meshgrid(np.arange(-0.40, 0.4001, 0.005), np.arange(z_chin - 0.50, z_chin + 0.1001, 0.005))
    G0 = np.stack([gx.ravel(), gz.ravel()], axis=1)
    wG = 1.0 - _smoothstep((G0[:, 1] - z_fade_lo) / 0.038)

    faces_fit = F[(V0[F][:, :, 2].min(axis=1) > z_chin - 0.55)]
    if len(faces_fit) < 20:
        faces_fit = F

    def mesh_curve(Vw: np.ndarray) -> np.ndarray:
        sil = _rasterize_sil(Vw, faces_fit, K, R, t, W, H, scale=0.5, pad=0.5)
        hwc = _half_width_curve(sil, K, R, t, W, H, y_plane, z_top, scale=0.5, pad=0.5)
        return _resample_poly(hwc[:, :2], step=0.002) if len(hwc) >= 2 else np.zeros((0, 2), dtype=np.float64)

    def _below_chin_iou(Vw: np.ndarray) -> float:
        m = _rasterize_sil(Vw, F, K, R, t, W, H, scale=0.5, pad=0.0)
        rm = cv2.resize(body_ref.astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        hr_s = (
            cv2.resize(hair_dil.astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if hair_dil is not None
            else np.zeros_like(rm)
        )
        # Project chin point to find row cutoff
        pc_c = np.array([0.0, y_plane, z_chin]) @ R.T + t
        v_chin = int(round((K[1, 1] * pc_c[1] / max(pc_c[2], 1e-4) + K[1, 2]) * 0.5))
        r0 = max(0, min(m.shape[0] - 4, v_chin))
        a = m[r0:] & (~hr_s[r0:])
        b = rm[r0:] & (~hr_s[r0:])
        return round(float((a & b).sum() / max((a | b).sum(), 1)), 4)

    iou_before = _below_chin_iou(V0)
    mc0 = mesh_curve(V0)
    if len(mc0) < 12:
        hw_bake = compute_neck_bake_head_weight(V0, hw, z_chin, collar_line=collar_line)
        return V0.astype(np.float32), hw_bake, None, {"skipped": True, "reason": f"few_mesh_samples:{len(mc0)}"}

    V = V0.copy()
    G = G0.copy()
    hist: list[float] = []
    for _ in range(int(iters)):
        mc = mesh_curve(V)
        if len(mc) < 10:
            break
        dist, idx = ref_tree.query(mc)
        # Strict vertical correspondence bounds: never pull an upper-neck vertex outward toward
        # a lower-neck/trapezius sample when hanging hair occluded the upper neck!
        ok = (
            (idx > 0)
            & (idx < len(ref_curve) - 1)
            & (dist < 0.06)
            & (mc[:, 1] <= z_ref_max - 0.002)
            & (mc[:, 1] >= z_ref_min + 0.002)
            & (np.abs(ref_curve[idx, 1] - mc[:, 1]) < 0.015)
        )
        if int(ok.sum()) < 10:
            break
        e = ref_curve[idx[ok]] - mc[ok]
        mean_mm = float(np.abs(dist[ok]).mean() * 1000.0)
        hist.append(round(mean_mm, 2))
        if mean_mm < 0.5:
            break
        V[:, [0, 2]] += float(step) * _kernel_field(V[:, [0, 2]], mc[ok], e, sigma, lam) * w_region[:, None]
        G += float(step) * _kernel_field(G, mc[ok], e, sigma, lam) * wG[:, None]

    # Anatomical elliptical neck depth: human necks widen primarily laterally (X) via sternocleidomastoid
    # & trapezius, with modest posterior Y growth (~42%) and subtle anterior throat Y growth (~20%).
    # Wide 45mm lower ramp + w_region upper fade eliminates anterior throat goiters & posterior nape humps!
    mc1 = mesh_curve(V)
    zs = np.arange(z_chin - 0.14, z_top + 0.004, 0.002)

    def w_of_z(curve: np.ndarray) -> np.ndarray:
        o = np.argsort(curve[:, 1])
        return np.interp(zs, curve[o, 1], curve[o, 0])

    w0 = w_of_z(mc0)
    w1 = w_of_z(mc1) if len(mc1) >= 2 else w0.copy()
    i_min = int(np.argmin(w0))
    wider_below = np.nonzero((w0 > 1.25 * w0[i_min]) & (zs < zs[i_min]))[0]
    z_nb = float(zs[wider_below.max()]) if len(wider_below) > 0 else z_chin - 0.045
    ratio = np.clip(w1 / np.maximum(w0, 1e-6), 0.85, 1.40)
    ta = _smoothstep((zs - (z_nb - 0.045)) / 0.045)
    s_y_post = 1.0 + 0.42 * (ratio - 1.0) * ta
    s_y_ant = 1.0 + 0.20 * (ratio - 1.0) * ta
    k_sy = min(15, max(3, (len(s_y_post) // 2) * 2 - 1))
    s_y_post = np.convolve(np.pad(s_y_post, k_sy // 2, mode="edge"), np.ones(k_sy) / k_sy, mode="valid")
    s_y_ant = np.convolve(np.pad(s_y_ant, k_sy // 2, mode="edge"), np.ones(k_sy) / k_sy, mode="valid")
    s_y_post = np.clip(s_y_post, 0.90, 1.18)
    s_y_ant = np.clip(s_y_ant, 0.92, 1.10)
    s_y = 0.5 * (s_y_post + s_y_ant)

    strip = np.abs(V0[:, 0]) < 0.03
    y_c_list = []
    for z_val in zs:
        sel = strip & (np.abs(V0[:, 2] - z_val) < 0.006)
        if np.any(sel):
            y_c_list.append(0.5 * (float(V0[sel, 1].min()) + float(V0[sel, 1].max())))
        else:
            y_c_list.append(np.nan)
    y_c = np.asarray(y_c_list, dtype=np.float64)
    if np.any(np.isfinite(y_c)):
        y_c = np.interp(zs, zs[np.isfinite(y_c)], y_c[np.isfinite(y_c)])
    else:
        y_c = np.full_like(zs, y_plane)
    y_c[zs > z_chin - 0.015] = y_c[int(np.argmin(np.abs(zs - (z_chin - 0.015))))]

    sy_post_v = np.interp(V0[:, 2], zs, s_y_post, left=1.0, right=1.0)
    sy_ant_v = np.interp(V0[:, 2], zs, s_y_ant, left=1.0, right=1.0)
    yc_v = np.interp(V0[:, 2], zs, y_c)
    t_post = _smoothstep((V0[:, 1] - (yc_v - 0.015)) / 0.030)
    sy_v = sy_ant_v * (1.0 - t_post) + sy_post_v * t_post
    col = np.clip((1.6 * np.interp(V0[:, 2], zs, w1) - np.abs(V0[:, 0])) / 0.025, 0.0, 1.0)
    V[:, 1] = yc_v + (V0[:, 1] - yc_v) * (1.0 + (sy_v - 1.0) * w_region * col)

    # C-inf graph-Laplacian smoothing of the neck/collar displacement field (strictly pinning head hw >= 0.70
    # to 0.000 mm every pass so head->jaw->neck->trapezius->shoulders flows with zero shelf or bulge!).
    import scipy.sparse as sp

    nv = len(V0)
    e01, e12, e20 = F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]
    edges_s = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
    Adj = sp.coo_matrix((np.ones(len(edges_s)), (edges_s[:, 0], edges_s[:, 1])), shape=(nv, nv)).tocsr()
    Adj.data[:] = 1.0
    deg = np.maximum(np.asarray(Adj.sum(1)).ravel(), 1.0)
    A_norm = (sp.diags(1.0 / deg) @ Adj).tocsr()

    D_neck = V - V0
    head_pin = hw >= 0.70
    collar_w = ((~head_pin) & (V0[:, 2] > z_chin - 0.22)).astype(np.float64) * 0.45
    D_neck[head_pin] = 0.0
    for _ in range(14):
        D_avg = A_norm @ D_neck
        D_neck = D_neck + collar_w[:, None] * (D_avg - D_neck)
        D_neck[head_pin] = 0.0
    V = V0 + D_neck

    iou_after = _below_chin_iou(V)
    D = V - V0
    moved = np.linalg.norm(D, axis=1)
    head_moved_mm = float(moved[hw > 0.7].max() * 1000.0) if np.any(hw > 0.7) else 0.0

    # Guard against IoU regression (e.g. heavily occluded front portrait)
    if iou_after < iou_before - 0.015:
        hw_bake = compute_neck_bake_head_weight(V0, hw, z_chin, collar_line=collar_line)
        return V0.astype(np.float32), hw_bake, None, {
            "skipped": True,
            "reason": "iou_regression_guard",
            "iou_before": iou_before,
            "iou_after_candidate": iou_after,
        }

    hw_bake = compute_neck_bake_head_weight(V, hw, z_chin, collar_line=collar_line)
    field_dict = {
        "gx": gx[0].astype(np.float64),
        "gz": gz[:, 0].astype(np.float64),
        "dx": (G - G0)[:, 0].reshape(gx.shape).astype(np.float64),
        "dz": (G - G0)[:, 1].reshape(gx.shape).astype(np.float64),
        "zs": zs.astype(np.float64),
        "s_y": s_y.astype(np.float64),
        "y_c": y_c.astype(np.float64),
        "w1": w1.astype(np.float64),
        "hw_fade": np.array([z_chin - 0.02, z_chin + 0.03], dtype=np.float64),
    }
    report = {
        "skipped": False,
        "tee_thickness_removed_mm": float(tee_mm),
        "kernel_sigma_m": float(sigma),
        "iterations": len(hist),
        "outline_distance_mm_per_iter": hist,
        "neck_width_mm_before_after": [round(float(2.0 * w0[i_min] * 1000.0), 1), round(float(2.0 * w1[i_min] * 1000.0), 1)],
        "neck_depth_scale_max": round(float(s_y.max()), 3),
        "neck_depth_scale_min": round(float(s_y.min()), 3),
        "vertices_moved": int((moved > 1e-4).sum()),
        "max_move_mm": round(float(moved.max() * 1000.0), 2),
        "head_max_move_mm": round(head_moved_mm, 3),
        "front_below_chin_iou_before": iou_before,
        "front_below_chin_iou_after": iou_after,
        "neck_bake_verts_raised": int((hw_bake > hw + 1e-6).sum()),
    }
    return V.astype(np.float32), hw_bake, field_dict, report
