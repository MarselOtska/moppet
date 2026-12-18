"""Seamless C1-continuous bald-head skin albedo finish and hairline roughness weight generator.

Transforms a raw multi-view UV skin projection (`skin_albedo.pipeline.png`) into a seamless,
hair-bleed-free, C1-continuous bare-head albedo while preserving 100% of real photographic face,
freckle, makeup, beard, and neck detail:
  - Strict submental underside detection behind chin tip (never cuts anterior chin beard or throat)
  - Bilinearly smoothed full-res masks + C1 `distanceTransform` smoothstep ramps (zero 8x8 blocky
    staircasing and zero hard alpha cliff)
  - Bilateral low-pass symmetry de-shadowing + highlight knee + neck chroma/shadow balance
  - Head-only sub-texel 3D mirror fill for grazing-only ear/side regions (never mirrors neck shadow)
  - 3D mirror-folded clear-skin scalp fill + radial-spectrum isotropic forehead mottle + optional
    back-reference nape chroma
  - Forehead/temple low-pass harmonization + 4K ear/tragus pale specular cap + throat-rim fringe guard
  - Interior `w_om^2`-weighted multi-band detail restoration
  - Returns the exact C1-continuous `w_om` coverage weight map so Stage 3 can also smooth the
    roughness hairline step across the exact same transition zone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from moppet.schema import IngestAudit
from moppet.skin.rust_ops import uv_dilate


def _s2l(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _l2s(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def _lum(x: np.ndarray) -> np.ndarray:
    return (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]).astype(np.float32)


def _nc(img: np.ndarray, w: np.ndarray, sig: float) -> np.ndarray:
    den = np.maximum(cv2.GaussianBlur(w.astype(np.float32), (0, 0), max(float(sig), 0.5)), 1e-6)
    if img.ndim == 3:
        num = cv2.GaussianBlur((img * w[..., None]).astype(np.float32), (0, 0), max(float(sig), 0.5))
        return (num / den[..., None]).astype(np.float32)
    num = cv2.GaussianBlur((img * w).astype(np.float32), (0, 0), max(float(sig), 0.5))
    return (num / den).astype(np.float32)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _multiband_blend(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask_a: np.ndarray,
    levels: int = 5,
) -> np.ndarray:
    """Burt & Adelson multi-band Laplacian pyramid blend in linear RGB.

    Low-frequency skin tone blends over a wide, smooth spatial band (eliminating hard
    "skin mask" tonal cliffs & Mach bands), while high-frequency pores, freckles, makeup,
    and stubble cross-fade cleanly across the tight transition without ghosting.
    """
    h, w = img_a.shape[:2]
    max_lv = max(1, min(int(levels), int(np.floor(np.log2(max(min(h, w), 2)))) - 2))
    if max_lv < 1:
        m3 = np.clip(mask_a.astype(np.float32), 0.0, 1.0)[..., None]
        return (img_a * m3 + img_b * (1.0 - m3)).astype(np.float32)

    ga = [img_a.astype(np.float32)]
    gb = [img_b.astype(np.float32)]
    gm = [np.clip(mask_a.astype(np.float32), 0.0, 1.0)]
    for _ in range(max_lv):
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1]))

    # Blend coarsest residual level, then reconstruct upward adding per-band blended Laplacians
    out = ga[-1] * gm[-1][..., None] + gb[-1] * (1.0 - gm[-1][..., None])
    for lv in range(max_lv - 1, -1, -1):
        sh = (ga[lv].shape[1], ga[lv].shape[0])
        la = ga[lv] - cv2.pyrUp(ga[lv + 1], dstsize=sh)
        lb = gb[lv] - cv2.pyrUp(gb[lv + 1], dstsize=sh)
        m_lv = np.clip(gm[lv], 0.0, 1.0)[..., None]
        out = cv2.pyrUp(out, dstsize=sh) + (la * m_lv + lb * (1.0 - m_lv))
    return np.maximum(out, 0.0).astype(np.float32)


def _sample_triplanar_mottle(
    syn_tile: np.ndarray,
    uv_pos_s: np.ndarray,
    uv_nrm_s: np.ndarray,
    valid_s: np.ndarray,
    out_size: int,
    period_m: float = 0.14,
) -> np.ndarray:
    """Evaluate a periodic 2D mottle tile seamlessly in 3D world space via triplanar projection.

    Eliminates 2D UV-island seam stripes (such as the midline seam down the back of the scalp).
    """
    nt = int(syn_tile.shape[0])
    if nt < 8 or float(np.abs(syn_tile).max()) < 1e-6:
        return np.zeros((out_size, out_size), dtype=np.float32)

    # Smoothly upsample 3D world positions & normals to out_size inside valid UV islands
    vs_f = valid_s.astype(np.float32)
    if uv_pos_s.shape[0] != out_size:
        den = np.maximum(cv2.resize(vs_f, (out_size, out_size), interpolation=cv2.INTER_LINEAR), 1e-4)
        pos_f = cv2.resize((uv_pos_s * vs_f[..., None]).astype(np.float32), (out_size, out_size), interpolation=cv2.INTER_LINEAR) / den[..., None]
        nrm_f = cv2.resize((uv_nrm_s * vs_f[..., None]).astype(np.float32), (out_size, out_size), interpolation=cv2.INTER_LINEAR) / den[..., None]
    else:
        pos_f = uv_pos_s.astype(np.float32)
        nrm_f = uv_nrm_s.astype(np.float32)

    nw = nrm_f * nrm_f
    nw_sum = np.maximum(nw.sum(axis=-1, keepdims=True), 1e-6)
    nw = nw / nw_sum

    inv_p = float(nt) / max(float(period_m), 1e-3)
    # Periodic wrap-around sampling on each orthogonal projection plane
    def _sample_plane(c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
        mx = np.mod(c0 * inv_p, float(nt)).astype(np.float32)
        my = np.mod(c1 * inv_p, float(nt)).astype(np.float32)
        return cv2.remap(syn_tile.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    s_yz = _sample_plane(pos_f[..., 1], pos_f[..., 2])
    s_xz = _sample_plane(pos_f[..., 0], pos_f[..., 2])
    s_xy = _sample_plane(pos_f[..., 0], pos_f[..., 1])
    tri = nw[..., 0] * s_yz + nw[..., 1] * s_xz + nw[..., 2] * s_xy
    # Compensate variance reduction from convex triplanar blending (~1/sqrt(sum(w^2)))
    var_comp = 1.0 / np.sqrt(np.maximum((nw * nw).sum(axis=-1), 0.34))
    return (tri * var_comp).astype(np.float32)


def _synth_radial_mottle(patch_log_lum: np.ndarray, tile_size: int, seed: int, hp_sigma: float) -> np.ndarray:
    n = int(min(patch_log_lum.shape[0], patch_log_lum.shape[1]))
    n -= n % 2
    if n < 16:
        return np.zeros((tile_size, tile_size), dtype=np.float32)
    p = patch_log_lum[:n, :n].astype(np.float32)
    hp = p - cv2.GaussianBlur(p, (0, 0), max(float(hp_sigma), 1.0))
    std_hp = float(hp.std())
    if std_hp < 1e-6:
        return np.zeros((tile_size, tile_size), dtype=np.float32)
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    mag = np.abs(np.fft.fft2((hp - hp.mean()) * win))
    fr = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
    bins = np.linspace(0.0, 0.5, n // 2 + 1)
    which = np.clip(np.digitize(fr.ravel(), bins) - 1, 0, len(bins) - 2)
    prof = np.bincount(which, mag.ravel(), len(bins) - 1) / np.maximum(np.bincount(which, minlength=len(bins) - 1), 1)
    frT = np.hypot(*np.meshgrid(np.fft.fftfreq(tile_size), np.fft.fftfreq(tile_size)))
    magT = np.interp(frT, 0.5 * (bins[:-1] + bins[1:]), prof, right=0.0)
    magT[0, 0] = 0.0
    ph = np.fft.fft2(np.random.default_rng(seed).standard_normal((tile_size, tile_size)))
    syn = np.real(np.fft.ifft2(magT * ph / np.maximum(np.abs(ph), 1e-9))).astype(np.float32)
    syn *= std_hp / max(float(syn.std()), 1e-9)
    return syn


def _estimate_nape_chroma_ratio(audit: IngestAudit | None) -> np.ndarray | None:
    """Measure linear RGB chromatic ratio (back nape / front face skin), normalized to unit luminance."""
    if audit is None:
        return None
    back_v = next(
        (
            v for v in reversed(audit.views)
            if v.kind == "back" and v.masks_dir and (Path(v.masks_dir) / "skin.png").exists()
            and not v.name.lower().startswith(("02-", "04-", "05-", "06-"))
        ),
        None,
    )
    front_v = next(
        (
            v for v in reversed(audit.views)
            if v.kind == "front" and v.masks_dir and (Path(v.masks_dir) / "skin.png").exists()
            and v.landmarks_path and Path(v.landmarks_path).exists()
            and not v.name.lower().startswith(("02-", "04-", "05-", "06-"))
        ),
        None,
    )
    if back_v is None or front_v is None:
        return None

    def _med(v_obj, face_only: bool) -> np.ndarray | None:
        bgr = cv2.imread(str(v_obj.image_path))
        sk = cv2.imread(str(Path(v_obj.masks_dir) / "skin.png"), cv2.IMREAD_GRAYSCALE)
        if bgr is None or sk is None:
            return None
        im = _s2l(bgr[..., ::-1].astype(np.float32) / 255.0)
        m = cv2.erode((sk > 127).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if face_only and v_obj.landmarks_path and Path(v_obj.landmarks_path).exists():
            lm2 = np.load(v_obj.landmarks_path).astype(np.float64)
            if float(lm2.max()) <= 1.5:
                lm2 = lm2.copy()
                lm2[:, 0] *= float(im.shape[1])
                lm2[:, 1] *= float(im.shape[0])
            yy = np.mgrid[0 : im.shape[0], 0 : im.shape[1]][0]
            m &= (yy > lm2[[105, 334], 1].max() + 6) & (yy < lm2[13, 1] - 4)
        if int(m.sum()) < 250:
            return None
        px = im[m]
        lv = _lum(px)
        sel = (lv > np.percentile(lv, 40)) & (lv < np.percentile(lv, 90))
        return np.median(px[sel] if np.any(sel) else px, axis=0).astype(np.float32)

    m_back = _med(back_v, False)
    m_front = _med(front_v, True)
    if m_back is None or m_front is None:
        return None
    r_nape = m_back / np.maximum(m_front, 1e-4)
    r_nape = r_nape / max(float(_lum(r_nape[None])[0]), 1e-4)
    return np.clip(r_nape, 0.75, 1.35).astype(np.float32)


def finish_bald_skin_albedo(
    raw_albedo_srgb: np.ndarray,
    uv_pos: np.ndarray,
    uv_hw: np.ndarray,
    uv_valid: np.ndarray,
    covered: np.ndarray,
    zone_mask: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    landmark_map: dict[str, Any] | None,
    *,
    audit: IngestAudit | None = None,
    sym_strength: float = 0.9,
    mottle_strength: float = 0.9,
    highlight_knee: float = 0.12,
    neck_chroma_strength: float = 0.75,
    nape_chroma_strength: float = 1.8,
    forehead_harmonize: float = 0.72,
    detail_band_gains: tuple[float, float, float, float] = (1.55, 1.35, 1.18, 1.10),
    dilate_iterations: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run C1-continuous bald-head albedo finish on a raw baked skin texture.

    Returns `(finished_albedo_srgb_float, w_om_float, diagnostics_dict)`.
    """
    T = int(raw_albedo_srgb.shape[0])
    scale_4k = float(T) / 4096.0
    S = min(512, T)
    q = float(T) / float(S)

    def up(m: np.ndarray, interp: int = cv2.INTER_LINEAR) -> np.ndarray:
        if m.shape[0] == T and m.shape[1] == T:
            return m.astype(np.float32, copy=False)
        return cv2.resize(m, (T, T), interpolation=interp)

    def smooth_mask_full(mask_s: np.ndarray, blur_s: float = 1.2) -> np.ndarray:
        f = cv2.GaussianBlur(mask_s.astype(np.float32), (0, 0), max(float(blur_s), 0.4))
        return up(f, cv2.INTER_LINEAR) > 0.5

    def _odd_k(px_4k: float, min_k: int = 3) -> int:
        k = max(min_k, int(round(px_4k * scale_4k)))
        return k if (k % 2 == 1) else (k + 1)

    A = _s2l(raw_albedo_srgb.astype(np.float32))
    valid = uv_valid.astype(bool).copy()
    cov = (covered.astype(bool) & valid).copy()

    if not np.any(cov) or not np.any(valid):
        return raw_albedo_srgb.astype(np.float32).copy(), cov.astype(np.float32), {"skipped": True, "reason": "empty_coverage"}

    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)

    # Downsample UV geometry maps to working resolution S (512px max) for fast 3D KD-tree ops
    if uv_pos.shape[0] != S:
        pos = cv2.resize(uv_pos.astype(np.float32), (S, S), interpolation=cv2.INTER_NEAREST).astype(np.float64)
        hw = cv2.resize(uv_hw.astype(np.float32), (S, S), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        zone = cv2.resize(zone_mask.astype(np.float32), (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)
        valid_s = (cv2.resize(valid.astype(np.float32), (S, S), interpolation=cv2.INTER_NEAREST) > 0.5) & pos.any(axis=-1)
        cov_s = cv2.resize(cov.astype(np.float32), (S, S), interpolation=cv2.INTER_AREA) > 0.9
    else:
        pos = uv_pos.astype(np.float64)
        hw = uv_hw.astype(np.float32)
        zone = zone_mask.astype(np.float32)
        valid_s = valid & pos.any(axis=-1)
        cov_s = cov.copy()

    if not np.any(cov_s) or not np.any(valid_s):
        return raw_albedo_srgb.astype(np.float32).copy(), cov.astype(np.float32), {"skipped": True, "reason": "empty_working_coverage"}

    # Anatomical reference planes from landmark map (or geometric fallback for synthetic tests)
    if landmark_map is not None and len(landmark_map.get("face_idx", [])) >= 400:
        lm_f = np.asarray(landmark_map["face_idx"], dtype=np.int64)
        lm_b = np.asarray(landmark_map["bary"], dtype=np.float64)
        L3 = (V[F[lm_f]] * lm_b[:, :, None]).sum(axis=1)
        x_mid = float(0.5 * (L3[33, 0] + L3[263, 0]))
        z_brow = float(max(L3[105, 2], L3[334, 2]))
        z_eye = float(0.5 * (L3[33, 2] + L3[263, 2]))
        z_chin = float(L3[152, 2])
        y_chin = float(L3[152, 1])
        z_nose_base = float(L3[2, 2])
        y_face = float(0.5 * (L3[33, 1] + L3[263, 1])) + 0.025
        pb_beard = 0.5 * (L3[61] + L3[172])
    else:
        hv_pts = pos[valid_s & (hw > 0.5)] if np.any(valid_s & (hw > 0.5)) else pos[valid_s]
        x_mid = float(np.median(hv_pts[:, 0]))
        z_min, z_max = float(hv_pts[:, 2].min()), float(hv_pts[:, 2].max())
        z_span = max(z_max - z_min, 0.18)
        z_chin = z_min + 0.05 * z_span
        z_eye = z_min + 0.52 * z_span
        z_brow = z_eye + 0.09 * z_span
        z_nose_base = z_min + 0.30 * z_span
        y_chin = float(np.percentile(hv_pts[:, 1], 10))
        y_face = y_chin + 0.04
        pb_beard = np.array([x_mid - 0.03, y_chin + 0.01, z_chin + 0.025], dtype=np.float64)

    def mirror_pts(Pm: np.ndarray) -> np.ndarray:
        return np.c_[2.0 * x_mid - Pm[:, 0], Pm[:, 1], Pm[:, 2]]

    # 1. Strict submental underside detection behind anterior chin tip (never cuts chin beard or anterior neck)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    vy_, vx_ = np.nonzero(valid_s)
    vn_s = np.zeros((S, S, 3), dtype=np.float32)
    vn_s[vy_, vx_] = vn[cKDTree(V).query(pos[vy_, vx_])[1]]
    nz_s = vn_s[..., 2]

    down_s = (
        valid_s
        & (cv2.GaussianBlur(nz_s, (0, 0), 1.5) < -0.66)
        & (pos[..., 1] > y_chin + 0.014)
        & (pos[..., 2] < z_chin + 0.006)
        & (pos[..., 2] > z_chin - 0.020)
        & (hw > 0.52)
    )
    down_s = cv2.morphologyEx(down_s.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    cov_s &= ~down_s
    cov &= ~smooth_mask_full(down_s, 1.0)

    # 2. Separate fillable uncovered scalp/sides from small enclosed facial holes (eyes, lips, nostrils)
    featz_s = np.maximum(zone[..., 1], zone[..., 2]) > 0.12
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats((valid_s & ~cov_s).astype(np.uint8), connectivity=4)
    big = st[:, cv2.CC_STAT_AREA] >= 0.004 * S * S
    big[0] = False
    for k in range(1, n_cc):
        if not big[k]:
            pc = pos[cc == k].mean(axis=0)
            big[k] = not (pc[2] > z_chin + 0.012 and pc[1] < y_face and abs(pc[0] - x_mid) < 0.055)
    fillable_s = big[cc]
    fillable_full = smooth_mask_full(fillable_s, 1.3)
    keep = (valid & ~fillable_full) | cov

    # ---- Step A: Bilateral low-pass symmetry de-shadowing (head covered texels only) ----
    A_s = cv2.resize(A, (S, S), interpolation=cv2.INTER_AREA) if S != T else A.copy()
    w = cov_s.astype(np.float32)
    sig_s = float(S) / 512.0
    lpc = _nc(np.log(np.maximum(A_s, 1e-3)), w, 14.0 * sig_s)
    lpl = _nc(np.log(np.maximum(_lum(A_s), 1e-3)), w, 14.0 * sig_s)
    ys, xs = np.nonzero(cov_s & (hw > 0.5))
    P = pos[ys, xs]
    A1 = A.copy()
    n_sym_pairs = 0
    if len(P) >= 32 and sym_strength > 1e-4:
        dist, idx = cKDTree(P).query(mirror_pts(P), distance_upper_bound=0.006)
        ok = np.isfinite(dist)
        n_sym_pairs = int(ok.sum())
        if n_sym_pairs >= 16:
            gm = np.zeros((S, S, 3), dtype=np.float32)
            gw = np.zeros((S, S), dtype=np.float32)
            dl = lpl[ys[idx[ok]], xs[idx[ok]]] - lpl[ys[ok], xs[ok]]
            sel = 1.0 / (1.0 + np.exp(-np.clip(dl / 0.04, -40.0, 40.0)))
            gm[ys[ok], xs[ok]] = float(sym_strength) * sel[:, None] * np.clip(
                lpc[ys[idx[ok]], xs[idx[ok]]] - lpc[ys[ok], xs[ok]], -0.35, float(np.log(2.5))
            )
            gw[ys, xs] = 1.0
            g = _nc(gm, gw, 8.0 * sig_s) * np.clip(cv2.GaussianBlur(gw, (0, 0), max(8.0 * sig_s, 1.0)) * 2.0, 0.0, 1.0)[..., None]
            A1 = A * np.exp(up(g, cv2.INTER_CUBIC))

    # ---- Step A2 / A3: Highlight knee & neck chroma/shadow balance ----
    A1_s = cv2.resize(A1, (S, S), interpolation=cv2.INTER_AREA) if S != T else A1.copy()
    lpc1 = _nc(np.log(np.maximum(A1_s, 1e-3)), w, 10.0 * sig_s)
    lpl1 = _nc(np.log(np.maximum(_lum(A1_s), 1e-3)), w, 10.0 * sig_s)
    clear = cov_s & (hw > 0.5) & (~featz_s)
    if not np.any(clear):
        clear = cov_s
    med_clear_l = float(np.median(lpl1[clear]))
    clear_hi = clear & (lpl1 > med_clear_l - 0.25)
    if np.any(clear_hi):
        clear = clear_hi
    m_l = float(np.median(lpl1[clear]))
    ex = lpl1 - m_l
    knee_v = max(float(highlight_knee), 1e-3)
    g2 = np.where(ex > 0.0, knee_v * np.tanh(ex / knee_v) - ex, 0.0)
    exn = -0.22 - ex
    wneck = _smoothstep((0.64 - hw) / 0.16)
    g2 = g2 + wneck * np.where(exn > 0.0, exn - 0.14 * np.tanh(exn / 0.14), 0.0)
    chroma = lpc1 - lpc1.mean(axis=-1, keepdims=True)
    c_ref = np.median(chroma[clear], axis=0)
    wn = _smoothstep((0.55 - hw) / 0.15)
    c_new = chroma + float(neck_chroma_strength) * wn[..., None] * (c_ref - chroma)
    n_ref = max(float(np.linalg.norm(c_ref)), 1e-4)
    e_c = np.linalg.norm(c_new, axis=-1) / n_ref - 1.0
    # Guard denominator cleanly against zero on achromatic texels
    denom_ec = np.maximum(1.0 + e_c, 1e-4)
    scale_ec = np.where(e_c > 0.10, (1.10 + 0.15 * np.tanh((e_c - 0.10) / 0.15)) / denom_ec, 1.0)
    c_new = c_new * scale_ec[..., None]
    g23 = _nc(((g2[..., None] + (c_new - chroma)) * w[..., None]).astype(np.float32), w, 3.0 * sig_s) * np.clip(
        cv2.GaussianBlur(w, (0, 0), max(3.0 * sig_s, 0.8)) * 2.0, 0.0, 1.0
    )[..., None]
    A1 = A1 * np.exp(up(g23, cv2.INTER_CUBIC))

    # ---- Step D: C1-continuous photo-covered alpha (protects real ear pinna, zero cliff) ----
    unc = (fillable_full & ~cov).astype(np.uint8)
    ear_pinna_s = (
        (np.abs(pos[..., 0] - x_mid) > 0.064)
        & (pos[..., 1] > y_face + 0.012)
        & (pos[..., 2] < z_brow + 0.004)
        & (pos[..., 2] > z_eye - 0.056)
    )
    hairline_zone_s = (
        (pos[..., 2] > z_brow + 0.004)
        | ((pos[..., 2] > z_eye - 0.012) & (np.abs(pos[..., 0] - x_mid) > 0.045))
    ) & (~ear_pinna_s)
    above_brow_f = up(cv2.GaussianBlur(hairline_zone_s.astype(np.float32), (0, 0), max(2.5 * sig_s, 0.8)), cv2.INTER_LINEAR)
    above_brow = above_brow_f > 0.5
    ear_pinna_f = up(cv2.GaussianBlur(ear_pinna_s.astype(np.float32), (0, 0), max(2.0 * sig_s, 0.8)), cv2.INTER_LINEAR)
    ear_pinna = ear_pinna_f > 0.5

    chin_beard_s = (pos[..., 2] < z_chin + 0.032) & (np.abs(pos[..., 0] - x_mid) < 0.055) & (pos[..., 1] < y_chin + 0.020) & (hw > 0.50)
    chin_beard_f = up(cv2.GaussianBlur(chin_beard_s.astype(np.float32), (0, 0), max(2.0 * sig_s, 0.8)), cv2.INTER_LINEAR)
    chin_beard = chin_beard_f > 0.5

    k_ch, k_ear, k_ba, k_hr = _odd_k(11.0), _odd_k(13.0), _odd_k(15.0), _odd_k(27.0)
    erode_chin = (cv2.dilate(unc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ch, k_ch))) > 0) & chin_beard
    erode_ear = (cv2.dilate(unc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ear, k_ear))) > 0) & ear_pinna
    erode_base = (cv2.dilate(unc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ba, k_ba))) > 0) & (~chin_beard) & (~ear_pinna)
    erode_hair = (cv2.dilate(unc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_hr, k_hr))) > 0) & above_brow
    core = keep & (~erode_chin) & (~erode_ear) & (~erode_base) & (~erode_hair)
    if not np.any(core):
        core = keep.copy()
    core_s = (cv2.resize(core.astype(np.float32), (S, S), interpolation=cv2.INTER_AREA) > 0.92) if S != T else core.copy()

    # ---- Step B: Overlapping head-only sub-texel 3D mirror fill (ZERO boundary trench!) ----
    # Populate M across ALL head texels whose 3D mirror lies inside core_s (overlapping core
    # completely!) so a_m stays 1.0 across the core boundary and w_om never drops into a dark trench.
    ty, tx = np.nonzero(core_s & (hw > 0.30))
    fy_, fx_ = np.nonzero(valid_s & (hw > 0.35))
    M = A1.copy()
    a_m = np.zeros((T, T), dtype=np.float32)
    m_ok_full = np.zeros((T, T), dtype=bool)
    n_mir_support = 0
    if len(ty) >= 16 and len(fy_) >= 4:
        Pc = pos[ty, tx]
        dq, j = cKDTree(Pc).query(mirror_pts(pos[fy_, fx_]), distance_upper_bound=0.0045)
        okm = np.isfinite(dq)
        if np.any(okm):
            sy, sx = ty[j[okm]], tx[j[okm]]
            ex_v = 0.5 * (pos[sy, np.minimum(sx + 1, S - 1)] - pos[sy, np.maximum(sx - 1, 0)])
            ey_v = 0.5 * (pos[np.minimum(sy + 1, S - 1), sx] - pos[np.maximum(sy - 1, 0), sx])
            r_v = mirror_pts(pos[fy_[okm], fx_[okm]]) - pos[sy, sx]
            a11 = (ex_v * ex_v).sum(axis=1)
            a12 = (ex_v * ey_v).sum(axis=1)
            a22 = (ey_v * ey_v).sum(axis=1)
            b1 = (ex_v * r_v).sum(axis=1)
            b2 = (ey_v * r_v).sum(axis=1)
            det = np.maximum(a11 * a22 - a12 * a12, 1e-18)
            da = np.clip((a22 * b1 - a12 * b2) / det, -1.5, 1.5)
            db = np.clip((a11 * b2 - a12 * b1) / det, -1.5, 1.5)
            mx = np.zeros((S, S), dtype=np.float32)
            my = np.zeros((S, S), dtype=np.float32)
            mw = np.zeros((S, S), dtype=np.float32)
            mx[fy_[okm], fx_[okm]] = sx + da
            my[fy_[okm], fx_[okm]] = sy + db
            mw[fy_[okm], fx_[okm]] = 1.0
            mw = cv2.morphologyEx(mw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n_mir_support = int(((mw > 0.5) & (~core_s)).sum())
            if int((mw > 0.5).sum()) > 0:
                mxe, mye = _nc(mx, mw, 1.2), _nc(my, mw, 1.2)
                mapx = (up(mxe) + 0.5) * q - 0.5
                mapy = (up(mye) + 0.5) * q - 0.5
                M = cv2.remap(A1, mapx.astype(np.float32), mapy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                m_ok_full = smooth_mask_full(mw > 0.5, 1.2)
                k_me = _odd_k(5.0)
                m_ok_er = cv2.erode(m_ok_full.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_me, k_me)))
                dist_m = cv2.distanceTransform(m_ok_er, cv2.DIST_L2, 5)
                a_m = _smoothstep(dist_m / max(28.0 * scale_4k, 4.0))

                # Smooth low-frequency harmonic tone-match of M against A1 across their overlap region
                # so mirrored cheek/ear enters the transition at the exact local luminance & chroma of A1!
                ov_s = (core_s & (mw > 0.5) & (hw > 0.40) & (~featz_s)).astype(np.float32)
                if float(ov_s.sum()) >= 32.0:
                    M_s = cv2.resize(M, (S, S), interpolation=cv2.INTER_AREA) if S != T else M
                    A1_s_m = cv2.resize(A1, (S, S), interpolation=cv2.INTER_AREA) if S != T else A1
                    d_log = np.clip(np.log(np.maximum(A1_s_m, 1e-3)) - np.log(np.maximum(M_s, 1e-3)), -0.28, 0.28)
                    gain_m_s = _nc(d_log, ov_s, 10.0 * sig_s)
                    ov_reach = np.clip(cv2.GaussianBlur(ov_s, (0, 0), max(12.0 * sig_s, 1.5)) * 2.5, 0.0, 1.0)
                    M = np.clip(M * np.exp(up(gain_m_s * ov_reach[..., None], cv2.INTER_CUBIC)), 0.0, 1.0).astype(np.float32)

    # C1 continuous photo alpha: 0.0 at edge of core -> 1.0 over R_blend
    dist_core = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
    r_blend = (56.0 + 44.0 * above_brow_f - 24.0 * chin_beard_f - 20.0 * ear_pinna_f) * scale_4k
    alpha = _smoothstep(dist_core / np.maximum(r_blend, max(16.0 * scale_4k, 4.0)))
    featz_keep = keep & (~fillable_full) & smooth_mask_full(featz_s, 1.0)
    if np.any(featz_keep):
        fk_soft = cv2.GaussianBlur(featz_keep.astype(np.float32), (0, 0), max(8.0 * scale_4k, 1.0))
        alpha = np.maximum(alpha, np.clip(fk_soft * 1.4, 0.0, 1.0))

    # Strip narrow hair-cast rim shadows right inside the outer border of core (e.g. bob-hair cheek edge)
    # where mirrored opposite cheek M is clean and brighter, preventing dark "skin mask" rim lines!
    if np.any(m_ok_full) and np.any(core):
        rim_zone = (dist_core > 0.0) & (dist_core < 72.0 * scale_4k) & (~featz_keep) & (~chin_beard)
        if np.any(rim_zone):
            rim_w = _smoothstep(1.0 - dist_core / max(72.0 * scale_4k, 6.0)) * (dist_core > 0.0) * a_m * (~featz_keep) * (~chin_beard)
            lp_a1 = _nc(A1, core.astype(np.float32), max(14.0 * scale_4k, 2.0))
            lp_m = _nc(M, m_ok_full.astype(np.float32), max(14.0 * scale_4k, 2.0))
            dark_dip = np.log(np.maximum(_lum(lp_m), 1e-4) / np.maximum(_lum(lp_a1), 1e-4)) - 0.03
            w_lift = cv2.GaussianBlur((_smoothstep(dark_dip / 0.14) * rim_w).astype(np.float32), (0, 0), max(8.0 * scale_4k, 1.0))
            A1 = np.clip(A1 * (np.clip(np.maximum(lp_m, 1e-4) / np.maximum(lp_a1, 1e-4), 1.0, 1.45) ** (0.80 * w_lift[..., None])), 0.0, 1.0).astype(np.float32)

    # Multi-band Laplacian pyramid blend between A1 (own photo) and M (mirrored opposite side)
    # where M is available; outside M, keep A1 weighted cleanly by alpha.
    own_mir_blend = _multiband_blend(A1, M, alpha, levels=4) if n_mir_support > 0 else A1.copy()
    w_om = np.clip(alpha + a_m * (1.0 - alpha), 0.0, 1.0).astype(np.float32)
    # Where M is absent (a_m == 0), own_mir_blend should carry A1 (weighted by w_om = alpha into fill_d below)
    own_mir_src = own_mir_blend * a_m[..., None] + A1 * (1.0 - a_m[..., None])
    own_mir = own_mir_src * w_om[..., None]

    # ---- Step C: Symmetric 3D mirror-folded clear-skin fill + seamless 3D triplanar scalp mottle ----
    om_s = cv2.resize(own_mir, (S, S), interpolation=cv2.INTER_AREA) if S != T else own_mir.copy()
    wom_s = cv2.resize(w_om, (S, S), interpolation=cv2.INTER_AREA) if S != T else w_om.copy()
    c_s = om_s / np.maximum(wom_s[..., None], 1e-6)
    l1 = _lum(c_s)
    med_mask = core_s & (hw > 0.5) & (~featz_s)
    if not np.any(med_mask):
        med_mask = core_s if np.any(core_s) else cov_s
    med = max(float(np.median(l1[med_mask])), 1e-4)
    src = (wom_s > 0.90) & (hw > 0.25) & (~featz_s) & (l1 > 0.62 * med) & (l1 < 1.6 * med)
    if not np.any(src):
        src = (wom_s > 0.5) & valid_s
    C = _nc(c_s, src.astype(np.float32), 6.0 * sig_s)

    sy_, sx_ = np.nonzero(src)
    def fold_pts(Pm: np.ndarray) -> np.ndarray:
        return np.c_[np.abs(Pm[:, 0] - x_mid), Pm[:, 1], Pm[:, 2]]

    fill_s = np.zeros((S, S, 3), dtype=np.float32)
    vs = (valid_s & (hw > 0.02)).astype(np.float32)
    n_clusters = 0
    if len(sy_) >= 8:
        Pf = fold_pts(pos[sy_, sx_])
        Cf = C[sy_, sx_].astype(np.float64)
        _, inv, cnt = np.unique(np.floor(Pf / 0.012).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        n_clusters = len(cnt)
        cl_p = np.stack([np.bincount(inv, Pf[:, k]) / cnt for k in range(3)], axis=1)
        cl_c = np.stack([np.bincount(inv, Cf[:, k]) / cnt for k in range(3)], axis=1)
        gy, gx = np.nonzero(valid_s & (hw > 0.02))
        Tf = fold_pts(pos[gy, gx])
        for i0 in range(0, len(gy), 20000):
            d2 = ((Tf[i0 : i0 + 20000, None, :] - cl_p[None, :, :]) ** 2).sum(axis=-1)
            wt = cnt[None, :] / ((d2 + 0.012 ** 2) ** 2)
            fill_s[gy[i0 : i0 + 20000], gx[i0 : i0 + 20000]] = (wt @ cl_c) / np.maximum(wt.sum(axis=1, keepdims=True), 1e-12)
    else:
        fill_s[valid_s] = np.median(c_s[med_mask], axis=0)

    vs_up = up(vs)
    # Safe UV gutter fallback to A1 when vs_up <= 1e-3 (zero black neck-island boundary pixels!)
    fill = np.where(vs_up[..., None] > 1e-3, up(fill_s * vs[..., None]) / np.maximum(vs_up, 1e-3)[..., None], A1)
    fill_clear = fill.copy()

    # Unbiased local continuation strictly in immediate submental / lower-jaw underside (NEVER chest/shoulders
    # and NEVER double-weighted darkening!)
    loc_m = ((wom_s > 0.85) & (hw > 0.42)).astype(np.float32)
    if float(loc_m.sum()) >= 16.0:
        loc = _nc(c_s, loc_m, 7.0 * sig_s)
        submental_loc_s = (
            _smoothstep((cv2.GaussianBlur(loc_m, (0, 0), max(6.0 * sig_s, 1.0)) - 0.08) / 0.50)
            * _smoothstep((z_nose_base - pos[..., 2]) / 0.018)
            * _smoothstep((pos[..., 2] - (z_chin - 0.028)) / 0.018)
            * _smoothstep((hw - 0.40) / 0.16)
            * _smoothstep((y_chin + 0.055 - pos[..., 1]) / 0.025)
            * valid_s
        )
        wl_f = up(submental_loc_s.astype(np.float32))[..., None]
        fill = fill * (1.0 - wl_f) + up(loc.astype(np.float32)) * wl_f
    else:
        wl_f = np.zeros((T, T, 1), dtype=np.float32)

    # Seamless 3D triplanar isotropic forehead skin mottle (ZERO back-of-head vertical UV seam!)
    NT = min(512, T)
    fh = core_s & (np.abs(pos[..., 0] - x_mid) < 0.035) & (pos[..., 2] > z_brow + 0.008) & (pos[..., 2] < z_brow + 0.034)
    syn = np.zeros((NT, NT), dtype=np.float32)
    if mottle_strength > 1e-4 and int(fh.sum()) >= 16:
        fy, fx = np.nonzero(fh)
        y0, y1 = int(round(fy.min() * q)), int(round(fy.max() * q))
        x0, x1 = int(round(fx.min() * q)), int(round(fx.max() * q))
        n = min(int(round(256 * max(scale_4k, 0.25))), y1 - y0, x1 - x0)
        n -= n % 2
        if n >= 16:
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            y_a, y_b = max(0, cy - n // 2), min(T, cy - n // 2 + n)
            x_a, x_b = max(0, cx - n // 2), min(T, cx - n // 2 + n)
            patch = np.log(np.maximum(_lum(A1[y_a:y_b, x_a:x_b]), 1e-3))
            syn = _synth_radial_mottle(patch, NT, seed=7, hp_sigma=14.0 * max(scale_4k, 0.25))

    grain_scalp = _sample_triplanar_mottle(syn, pos, vn_s, valid_s, T, period_m=0.14)
    # Dampen mottle slightly so synthesized scalp matches natural smooth forehead texture (never coarse blotches)
    grain = np.clip(0.55 * float(mottle_strength) * grain_scalp, -0.14, 0.14)
    fill_d = np.clip(fill * np.exp(grain)[..., None], 0.0, 1.0).astype(np.float32)

    # Extend dom smoothly down head & upper posterior nape (NEVER down onto bare chest/shoulders hw < 0.26!)
    vsf = valid_s.astype(np.float32)
    hw_f = up(hw * vsf) / np.maximum(up(vsf), 1e-3)
    dom_hw = _smoothstep((hw_f - 0.26) / 0.18)
    back_nape_s = (
        _smoothstep((pos[..., 1] - 0.008) / 0.03)
        * _smoothstep((pos[..., 2] - (z_chin - 0.095)) / 0.035)
        * _smoothstep((hw - 0.08) / 0.14)
        * valid_s
    )
    dom = np.maximum(dom_hw, up(back_nape_s.astype(np.float32))).astype(np.float32)

    # Multi-band Laplacian pyramid composite of photo/mirror (`own_mir_src`) into synthesized scalp (`fill_d`)!
    # Eliminates tonal cliffs & "skin mask" borders across forehead, temples, cheeks, and jawline.
    new = _multiband_blend(own_mir_src, fill_d, w_om, levels=5)
    # Protect crisp eyes/lips from coarse pyramid haloing
    if np.any(featz_keep):
        fk_crisp = cv2.GaussianBlur(featz_keep.astype(np.float32), (0, 0), max(4.0 * scale_4k, 0.8))[..., None]
        new = new * (1.0 - fk_crisp) + A1 * fk_crisp

    # Gentle hairline low-pass equalization over ~95px band strictly on anterior/lateral hairline above brows
    dist_unc = cv2.distanceTransform((unc == 0).astype(np.uint8), cv2.DIST_L2, 5)
    ant_s = _smoothstep((0.025 - pos[..., 1]) / 0.030)
    ant_f = up(ant_s.astype(np.float32))
    wr = (_smoothstep(1.0 - dist_unc / max(95.0 * scale_4k, 8.0)) * above_brow_f * ant_f).astype(np.float32)
    wsel = w_om
    lp_new = _nc(new, np.maximum(wsel, 1e-4), max(24.0 * scale_4k, 2.0))
    wr = wr * _smoothstep((cv2.GaussianBlur(wsel, (0, 0), max(20.0 * scale_4k, 2.0)) - 0.15) / 0.45) * wsel
    new = new * (np.clip(np.maximum(fill_clear, 1e-4) / np.maximum(lp_new, 1e-4), 0.65, 1.55) ** wr[..., None])

    dom_m = (dom * valid)[..., None]
    out = A1 * (1.0 - dom_m) + new * dom_m

    # ---- Step F: Anterior forehead/temple harmonization + Back nape chroma + Ear specular cap + Throat guard ----
    zf = up(pos[..., 2].astype(np.float32))
    xf = up(np.abs(pos[..., 0] - x_mid).astype(np.float32))
    wz_f = np.maximum(
        _smoothstep((zf - z_brow - 0.006) / 0.016),
        _smoothstep((zf - z_eye + 0.012) / 0.014) * _smoothstep((xf - 0.044) / 0.012),
    ) * ant_f * (1.0 - ear_pinna_f)
    wsel2 = valid.astype(np.float32)
    lp_out = _nc(out, wsel2, max(24.0 * scale_4k, 2.0))
    w_fh = float(forehead_harmonize) * wz_f * wsel2 * _smoothstep((cv2.GaussianBlur(wsel2, (0, 0), max(20.0 * scale_4k, 2.0)) - 0.15) / 0.45)
    out = out * (np.clip(np.maximum(fill_clear, 1e-4) / np.maximum(lp_out, 1e-4), 0.68, 1.50) ** w_fh[..., None])

    # Lift residual anterior hairline & pre-auricular scalp-sideburn shadow patches smoothly (R02 fix)
    lp10 = _nc(out, wsel2, max(12.0 * scale_4k, 1.5))
    out_s_now = cv2.resize(out, (S, S), interpolation=cv2.INTER_AREA) if S != T else out
    c_fh = np.median(out_s_now[fh if np.any(fh) else med_mask], axis=0).astype(np.float32)
    ex_d = np.log(max(float(_lum(c_fh[None])[0]), 1e-4) / np.maximum(_lum(lp10), 1e-4)) - 0.10
    wz_d = np.maximum(
        _smoothstep((zf - z_brow - 0.006) / 0.014),
        _smoothstep((zf - z_eye + 0.004) / 0.010) * _smoothstep((xf - 0.044) / 0.012),
    ) * ant_f * (1.0 - ear_pinna_f)
    w_d = cv2.GaussianBlur((_smoothstep(ex_d / 0.12) * wz_d * wsel2).astype(np.float32), (0, 0), max(8.0 * scale_4k, 1.0))
    out = out * (np.clip(c_fh[None, None, :] / np.maximum(lp10, 1e-4), 1.0, 1.65) ** w_d[..., None])

    # Pre-auricular bald-temple sideburn cleanup (R02.1): smoothly blends hanging scalp sideburn tufts
    # directly anterior to the ear/tragus (z in [z_eye - 0.044 .. z_eye + 0.026]) into natural temple/cheek skin
    # while leaving the real lower-cheek / jaw beard below z_eye - 0.044 completely intact!
    sideburn_zone_s = (
        _smoothstep((np.abs(pos[..., 0] - x_mid) - 0.050) / 0.008)
        * _smoothstep((pos[..., 2] - (z_eye - 0.048)) / 0.010)
        * _smoothstep(((z_eye + 0.028) - pos[..., 2]) / 0.010)
        * _smoothstep((pos[..., 1] - (-0.058)) / 0.012)
        * _smoothstep((0.036 - pos[..., 1]) / 0.012)
        * valid_s
    ).astype(np.float32)
    sb_zone_full = up(sideburn_zone_s, cv2.INTER_LINEAR) * (1.0 - ear_pinna_f)
    sb_dark = _smoothstep((max(float(_lum(c_fh[None])[0]), 0.15) * 0.88 - _lum(out)) / 0.12)
    sb_w = cv2.GaussianBlur((sb_zone_full * sb_dark).astype(np.float32), (0, 0), max(8.0 * scale_4k, 1.4))
    out = out * (1.0 - 0.96 * sb_w[..., None]) + fill_d * (0.96 * sb_w[..., None])

    # Optional back-reference nape chroma applied AFTER anterior harmonization over a wide 14cm ramp
    # (zero horizontal ear-level occiput band!)
    r_nape = _estimate_nape_chroma_ratio(audit) if nape_chroma_strength > 1e-4 else None
    if r_nape is not None:
        r_nape_safe = np.clip(r_nape, 0.85, 1.18).astype(np.float32)
        wy = _smoothstep((pos[..., 1] - 0.000) / 0.065)
        wz = _smoothstep((z_chin + 0.16 - pos[..., 2]) / 0.14)
        w_nape = (wy * wz * valid_s).astype(np.float32)
        eff_nape_s = min(float(nape_chroma_strength), 0.90)
        tint = np.exp(up((eff_nape_s * w_nape)[..., None] * np.log(r_nape_safe)[None, None, :].astype(np.float32)))
        out = out * (1.0 - dom_m) + (out * tint) * dom_m

    # Ears + Tragus + Pre-auricular pale specular cleanup (strictly caps OVER-BRIGHT specular blowouts <= 1.06,
    # NEVER flattens dark photographic ear concha/helix shadows!)
    ear_x = _smoothstep((np.abs(pos[..., 0] - x_mid) - 0.054) / 0.008)
    ear_z = _smoothstep((pos[..., 2] - (z_eye - 0.054)) / 0.008) * _smoothstep(((z_eye + 0.038) - pos[..., 2]) / 0.008)
    ear_y = _smoothstep((pos[..., 1] - (-0.078)) / 0.008)
    ear_w_s = (ear_x * ear_z * ear_y * valid_s).astype(np.float32)

    o_e = cv2.resize(out, (S, S), interpolation=cv2.INTER_AREA) if S != T else out
    f_e = cv2.resize(fill_clear, (S, S), interpolation=cv2.INTER_AREA) if S != T else fill_clear
    m_e = (valid_s & (wom_s > 0.2)).astype(np.float32)
    lp_e = _nc(o_e, np.maximum(m_e, 1e-4), 2.5 * sig_s)
    w_e = cv2.GaussianBlur((0.80 * ear_w_s * m_e).astype(np.float32), (0, 0), max(1.5 * sig_s, 0.6))
    out = out * up((np.clip(np.maximum(f_e, 1e-4) / np.maximum(lp_e, 1e-4), 0.45, 1.06) ** w_e[..., None]).astype(np.float32))

    ear_w_full = up(ear_w_s, cv2.INTER_LINEAR)
    o_blur4 = cv2.GaussianBlur(out, (0, 0), max(6.0 * scale_4k, 1.0))
    lum_ear = _lum(o_blur4)
    lum_fc = _lum(fill_clear)
    over_bright = np.log(np.maximum(lum_ear, 1e-4) / np.maximum(lum_fc, 1e-4)) - float(np.log(1.04))
    w_trag = cv2.GaussianBlur((_smoothstep(over_bright / 0.14) * ear_w_full * valid).astype(np.float32), (0, 0), max(6.0 * scale_4k, 1.0))
    out = out * (np.clip(np.maximum(fill_clear, 1e-4) / np.maximum(o_blur4, 1e-4), 0.35, 1.0) ** (0.95 * w_trag[..., None]))
    ex_px = np.log(np.maximum(_lum(out), 1e-4) / np.maximum(lum_fc * 1.12, 1e-4))
    w_px = _smoothstep(ex_px / 0.18) * ear_w_full * valid
    out = out * (1.0 - 0.80 * w_px[..., None]) + (fill_clear * 1.08) * (0.80 * w_px[..., None])

    # Side-of-head grazing pale highlight guard
    o_s = cv2.resize(out, (S, S), interpolation=cv2.INTER_AREA) if S != T else out
    f_s = cv2.resize(fill_clear, (S, S), interpolation=cv2.INTER_AREA) if S != T else fill_clear
    m_side = (valid_s & (wom_s > 0.3)).astype(np.float32)
    lp_s = _nc(o_s, np.maximum(m_side, 1e-4), 3.0 * sig_s)
    exs = np.log(np.maximum(_lum(lp_s), 1e-4) / np.maximum(_lum(f_s), 1e-4)) - float(np.log(1.10))
    wp = (
        _smoothstep(exs / 0.14)
        * _smoothstep((np.abs(pos[..., 0] - x_mid) - 0.052) / 0.008)
        * _smoothstep((pos[..., 2] - (z_eye - 0.032)) / 0.008)
        * (~featz_s)
        * m_side
    )
    wp = cv2.GaussianBlur(wp.astype(np.float32), (0, 0), max(2.0 * sig_s, 0.8))
    rat = np.clip(np.maximum(f_s, 1e-4) / np.maximum(lp_s, 1e-4), 0.45, 1.0) ** wp[..., None]
    out = out * up(rat.astype(np.float32))

    # Fine-scale bilateral cheek handoff crease polish (both cheeks)
    o_ck = cv2.resize(out, (S, S), interpolation=cv2.INTER_AREA) if S != T else out
    lpc_f = _nc(np.log(np.maximum(o_ck, 1e-3)), w, 5.0 * sig_s)
    lpl_f = _nc(np.log(np.maximum(_lum(o_ck), 1e-3)), w, 5.0 * sig_s)
    cheek_s = (
        cov_s
        & (np.abs(pos[..., 0] - x_mid) > 0.028)
        & (np.abs(pos[..., 0] - x_mid) < 0.068)
        & (pos[..., 2] > z_eye - 0.044)
        & (pos[..., 2] < z_eye - 0.002)
        & (pos[..., 1] < -0.040)
    )
    if len(P) >= 32 and np.any(cheek_s):
        yc, xc = np.nonzero(cheek_s)
        dc_l, jc_l = cKDTree(P).query(mirror_pts(pos[yc, xc]), distance_upper_bound=0.006)
        ok_c = np.isfinite(dc_l)
        if np.any(ok_c):
            g_ck = np.zeros((S, S, 3), dtype=np.float32)
            w_ck = np.zeros((S, S), dtype=np.float32)
            dl_c = lpl_f[ys[jc_l[ok_c]], xs[jc_l[ok_c]]] - lpl_f[yc[ok_c], xc[ok_c]]
            sel_c = _smoothstep((dl_c - 0.025) / 0.09)
            g_ck[yc[ok_c], xc[ok_c]] = 0.85 * sel_c[:, None] * np.clip(
                lpc_f[ys[jc_l[ok_c]], xs[jc_l[ok_c]]] - lpc_f[yc[ok_c], xc[ok_c]], 0.0, 0.45
            )
            w_ck[yc, xc] = 1.0
            g_ck_s = cv2.GaussianBlur(g_ck, (0, 0), max(3.0 * sig_s, 0.8)) * cv2.GaussianBlur(w_ck, (0, 0), max(3.0 * sig_s, 0.8))[..., None]
            out = out * np.exp(up(g_ck_s, cv2.INTER_CUBIC))

    # Palette-invariant anterior throat-rim pale grey projection fringe cleanup
    throat_top_s = (
        valid_s
        & (hw < 0.46)
        & (hw > 0.22)
        & (pos[..., 2] > z_chin - 0.048)
        & (pos[..., 2] < z_chin - 0.012)
        & (pos[..., 1] < 0.005)
    )
    n_throat_clean = 0
    if np.any(throat_top_s):
        tt_w = up(cv2.GaussianBlur(throat_top_s.astype(np.float32), (0, 0), max(2.5 * sig_s, 0.8)), cv2.INTER_LINEAR)
        o_c = out / np.maximum(out.mean(axis=-1, keepdims=True), 1e-4)
        f_c = fill_clear / np.maximum(fill_clear.mean(axis=-1, keepdims=True), 1e-4)
        sat_est = np.max(o_c, axis=-1) - np.min(o_c, axis=-1)
        sat_fill = np.maximum(np.max(f_c, axis=-1) - np.min(f_c, axis=-1), 0.25)
        pale_grey = _smoothstep((0.58 * sat_fill - sat_est) / (0.25 * sat_fill)) * _smoothstep((_lum(out) - lum_fc * 0.72) / 0.14)
        w_th = cv2.GaussianBlur((tt_w * pale_grey * valid).astype(np.float32), (0, 0), max(4.0 * scale_4k, 1.0))
        n_throat_clean = int((w_th > 0.25).sum())
        out = out * (1.0 - 0.88 * w_th[..., None]) + (fill_d * 0.88) * (0.88 * w_th[..., None])

    # ---- Step E: Interior w_om^2-weighted multi-band detail restoration ----
    bands = list(detail_band_gains)
    if len(bands) == 4 and any(abs(gb - 1.0) > 1e-3 for gb in bands):
        ll = np.log(np.maximum(_lum(out), 1e-4)).astype(np.float32)
        sigmas = [max(sg * scale_4k, 0.8) for sg in (2.4, 4.8, 10.0, 20.0)]
        pyr = [ll] + [cv2.GaussianBlur(ll, (0, 0), sg) for sg in sigmas]
        boost = sum((float(gb) - 1.0) * (pyr[i] - pyr[i + 1]) for i, gb in enumerate(bands))
        # Weight strictly by alpha^2 (interior own-photo only, fading to 0 before own->mirror and hairline seams!)
        detail_w = (alpha * alpha * np.maximum(dom, 0.25) * (1.0 - 0.75 * ear_w_full)).astype(np.float32)
        out = out * np.exp(np.clip(boost, -0.3, 0.3) * detail_w)[..., None]

    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    if dilate_iterations > 0 and np.any(valid) and np.any(~valid):
        out = uv_dilate(out, valid.astype(np.float32), iterations=int(dilate_iterations))

    out_srgb = np.clip(_l2s(out), 0.0, 1.0).astype(np.float32)
    val_sum = max(float(valid.sum()), 1.0)
    stats = {
        "skipped": False,
        "tex_size": T,
        "submental_texels_512": int(down_s.sum()),
        "fillable_texels_512": int(fillable_s.sum()),
        "sym_mirror_pairs_512": n_sym_pairs,
        "mirror_fill_support_512": n_mir_support,
        "clear_skin_clusters": n_clusters,
        "tragus_cap_texels": int((w_trag > 0.3).sum()),
        "side_guard_texels_512": int((wp > 0.2).sum()),
        "throat_clean_texels": n_throat_clean,
        "nape_chroma_ratio": np.round(r_nape, 3).tolist() if r_nape is not None else None,
        "own_photo_pct": round(100.0 * float((alpha > 0.5).sum()) / val_sum, 1),
        "mirrored_pct": round(100.0 * float(((a_m > 0.5) & (alpha <= 0.5)).sum()) / val_sum, 1),
        "synthesized_fill_pct": round(100.0 * float(((w_om <= 0.5) & (dom > 0.5) & valid).sum()) / val_sum, 1),
    }
    print(
        f"[albedo_finish] own={stats['own_photo_pct']}% mirror={stats['mirrored_pct']}% "
        f"synth={stats['synthesized_fill_pct']}% tragus_cap={stats['tragus_cap_texels']}px "
        f"throat_clean={stats['throat_clean_texels']}px",
        flush=True,
    )
    return out_srgb, w_om, stats


def smooth_roughness_across_coverage(
    raw_rough: np.ndarray,
    covered: np.ndarray,
    target_rough: float,
    *,
    w_om: np.ndarray | None = None,
    match_median: bool = True,
) -> np.ndarray:
    """Blend baked Marigold roughness into uniform `target_rough` with C1 continuity across BOTH
    the bald hairline (`w_om`) AND any enclosed uncovered holes (`~covered`), eliminating specular
    sheen steps at every coverage boundary.

    When `match_median=True`, removes any global DC offset between `raw_rough` on covered skin
    and `target_rough` (preserving local specular/matte micro-variation while killing face-to-scalp
    roughness mask borders).
    """
    T = int(raw_rough.shape[0])
    scale_4k = float(T) / 4096.0
    rr = raw_rough.astype(np.float32).copy()
    cov_b = covered.astype(bool)
    if match_median and np.any(cov_b):
        med_r = float(np.median(rr[cov_b]))
        # Gently align clean-skin DC offset toward target_rough without crushing local contrast
        rr = np.clip(rr + (float(target_rough) - med_r) * 0.85, 0.18, 0.90)

    dist_cov = cv2.distanceTransform(cov_b.astype(np.uint8), cv2.DIST_L2, 5)
    # Wide 48px ramp at 4K (min 4px) guarantees 0.0 strictly at every uncovered pixel (including eye/nostril holes!)
    w_cov = _smoothstep(dist_cov / max(48.0 * scale_4k, 4.0))
    if w_om is not None and w_om.shape == rr.shape:
        w_om_soft = cv2.GaussianBlur(np.clip(w_om.astype(np.float32), 0.0, 1.0), (0, 0), max(18.0 * scale_4k, 1.5))
        w_r = np.minimum(w_om_soft, w_cov)
    else:
        w_r = _smoothstep(dist_cov / max(80.0 * scale_4k, 6.0))
    return (rr * w_r + float(target_rough) * (1.0 - w_r)).astype(np.float32)

