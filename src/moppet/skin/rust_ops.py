"""Typed ctypes wrappers for Phase 1 `moppet_core` skin & hair kernels, with exact pure-NumPy fallbacks.

Every public function loads native symbols lazily from `moppet.core.rust_accel.load_rust_lib()`,
checks symbol availability (gracefully falling back to pure NumPy if the shared library has not
been rebuilt yet or `force_numpy=True`), and maintains numerical parity (`atol <= 1e-3`).
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import numpy as np

from moppet.core.rust_accel import load_rust_lib

_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)

_CONFIGURED_LIB_ID: int | None = None
_FUNCS: dict[str, Any] = {}


def _get_rust_fn(name: str) -> Any | None:
    """Return configured ctypes function from `moppet_core`, or None if unavailable."""
    global _CONFIGURED_LIB_ID, _FUNCS
    lib = load_rust_lib()
    if lib is None:
        return None
    lib_id = id(lib)
    if _CONFIGURED_LIB_ID != lib_id:
        _CONFIGURED_LIB_ID = lib_id
        _FUNCS = {}
        _bind_symbols(lib)
    return _FUNCS.get(name)


def _bind_symbols(lib: ctypes.CDLL) -> None:
    specs: dict[str, tuple[list[Any], Any]] = {
        "cb_oklab_harmonize_f32": (
            [
                _C_F32_P,
                _C_F32_P,
                _C_F32_P,
                _C_F32_P,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_float,
                ctypes.c_float,
                _C_F32_P,
            ],
            ctypes.c_int32,
        ),
        "cb_uv_dilate_f32": (
            [
                _C_F32_P,
                _C_F32_P,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                _C_F32_P,
            ],
            ctypes.c_int32,
        ),
        "cb_uv_inpaint_multiscale_f32": (
            [
                _C_F32_P,
                _C_F32_P,
                _C_F32_P,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_float,
                _C_F32_P,
            ],
            ctypes.c_int32,
        ),
        "cb_rnm_blend_f32": (
            [_C_F32_P, _C_F32_P, _C_F32_P, ctypes.c_uint32, _C_F32_P],
            ctypes.c_int32,
        ),
        "cb_hair_card_strip_mesh_f32": (
            [
                _C_F32_P,
                _C_F32_P,
                _C_F32_P,
                _C_I32_P,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_float,
                _C_F32_P,
                _C_I32_P,
                _C_F32_P,
                _C_F32_P,
                _C_F32_P,
                _C_F32_P,
            ],
            ctypes.c_int32,
        ),
    }
    for sym, (argtypes, restype) in specs.items():
        fn = getattr(lib, sym, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype
            _FUNCS[sym] = fn


def has_rust_skin_hair_ops() -> bool:
    """Return True if the loaded `moppet_core` shared library exports all Phase 1 symbols."""
    return all(
        _get_rust_fn(sym) is not None
        for sym in (
            "cb_oklab_harmonize_f32",
            "cb_uv_dilate_f32",
            "cb_uv_inpaint_multiscale_f32",
            "cb_rnm_blend_f32",
            "cb_hair_card_strip_mesh_f32",
        )
    )


# ---------------------------------------------------------------------------
# OKLab color-space utilities (exact match with skin_hair.rs)
# ---------------------------------------------------------------------------


def srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    c = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    c = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def srgb_to_oklab_np(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB float32 `[..., 3]` in `[0, 1]` to OKLab `[..., 3]`."""
    lin = srgb_to_linear_np(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0)
    m = np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0)
    s = np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0)

    l_ = np.cbrt(l)
    m_ = np.cbrt(m)
    s_ = np.cbrt(s)

    big_l = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([big_l, a, b_ok], axis=-1).astype(np.float32)


def _oklab_to_linear_raw_np(big_l: np.ndarray, a: np.ndarray, b_ok: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    l_ = big_l + 0.3963377774 * a + 0.2158037573 * b_ok
    m_ = big_l - 0.1055613458 * a - 0.0638541728 * b_ok
    s_ = big_l - 0.0894841775 * a - 1.2914855480 * b_ok
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return r, g, b


def oklab_to_srgb_np(lab: np.ndarray) -> np.ndarray:
    """Convert OKLab `[..., 3]` to gamut-safe sRGB float32 `[..., 3]` in `[0, 1]`."""
    arr = np.asarray(lab, dtype=np.float32)
    lc = np.clip(np.nan_to_num(arr[..., 0], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    ac = np.nan_to_num(arr[..., 1], nan=0.0, posinf=0.0, neginf=0.0)
    bc = np.nan_to_num(arr[..., 2], nan=0.0, posinf=0.0, neginf=0.0)

    r, g, b = _oklab_to_linear_raw_np(lc, ac, bc)
    oob = (r < 0.0) | (r > 1.0) | (g < 0.0) | (g > 1.0) | (b < 0.0) | (b > 1.0)
    if np.any(oob):
        lo = np.zeros(int(np.sum(oob)), dtype=np.float32)
        hi = np.ones_like(lo)
        l_o = lc[oob]
        a_o = ac[oob]
        b_o = bc[oob]
        br, bg, bb = _oklab_to_linear_raw_np(l_o, np.zeros_like(a_o), np.zeros_like(b_o))
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            cr, cg, cb = _oklab_to_linear_raw_np(l_o, a_o * mid, b_o * mid)
            ok = (cr >= 0.0) & (cr <= 1.0) & (cg >= 0.0) & (cg <= 1.0) & (cb >= 0.0) & (cb <= 1.0)
            br = np.where(ok, cr, br)
            bg = np.where(ok, cg, bg)
            bb = np.where(ok, cb, bb)
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        r = r.copy()
        g = g.copy()
        b = b.copy()
        r[oob] = np.clip(br, 0.0, 1.0)
        g[oob] = np.clip(bg, 0.0, 1.0)
        b[oob] = np.clip(bb, 0.0, 1.0)

    lin = np.stack([r, g, b], axis=-1).astype(np.float32)
    return linear_to_srgb_np(lin)


def _blur5_1ch_np(img: np.ndarray) -> np.ndarray:
    """Separable `[1, 4, 6, 4, 1]/16` binomial filter with edge clamping."""
    p = np.pad(img, ((0, 0), (2, 2)), mode="edge")
    tmp = (p[:, :-4] + 4.0 * p[:, 1:-3] + 6.0 * p[:, 2:-2] + 4.0 * p[:, 3:-1] + p[:, 4:]) * (1.0 / 16.0)
    pv = np.pad(tmp, ((2, 2), (0, 0)), mode="edge")
    out = (pv[:-4, :] + 4.0 * pv[1:-3, :] + 6.0 * pv[2:-2, :] + 4.0 * pv[3:-1, :] + pv[4:, :]) * (1.0 / 16.0)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. oklab_harmonize
# ---------------------------------------------------------------------------


def oklab_harmonize(
    target_rgb: np.ndarray,
    src_mean_lab: np.ndarray | tuple[float, float, float],
    src_std_lab: np.ndarray | tuple[float, float, float],
    *,
    mask: np.ndarray | None = None,
    strength: float = 1.0,
    preserve_grain: float = 0.45,
    force_numpy: bool = False,
) -> np.ndarray:
    """Harmonize `target_rgb` `(H, W, 3)` sRGB float32 to match OKLab `(src_mean_lab, src_std_lab)`."""
    tgt = np.ascontiguousarray(target_rgb, dtype=np.float32)
    if tgt.ndim != 3 or tgt.shape[2] != 3:
        raise ValueError(f"target_rgb must be (H, W, 3), got {tgt.shape}")
    h, w, _ = tgt.shape
    s_mean = np.ascontiguousarray(src_mean_lab, dtype=np.float32).reshape(3)
    s_std = np.ascontiguousarray(src_std_lab, dtype=np.float32).reshape(3)
    msk = None if mask is None else np.ascontiguousarray(mask, dtype=np.float32)
    if msk is not None and msk.shape != (h, w):
        raise ValueError(f"mask shape {msk.shape} != {(h, w)}")

    if not force_numpy:
        fn = _get_rust_fn("cb_oklab_harmonize_f32")
        if fn is not None:
            out = np.empty_like(tgt)
            msk_ptr = None if msk is None else msk.ctypes.data_as(_C_F32_P)
            rc = fn(
                tgt.ctypes.data_as(_C_F32_P),
                msk_ptr,
                s_mean.ctypes.data_as(_C_F32_P),
                s_std.ctypes.data_as(_C_F32_P),
                ctypes.c_uint32(h),
                ctypes.c_uint32(w),
                ctypes.c_float(float(strength)),
                ctypes.c_float(float(preserve_grain)),
                out.ctypes.data_as(_C_F32_P),
            )
            if rc == 0:
                return out

    eff_strength = float(np.clip(strength, 0.0, 1.0))
    eff_grain = float(np.clip(preserve_grain, 0.0, 1.0))
    if eff_strength <= 0.0:
        return tgt.copy()

    lab = srgb_to_oklab_np(tgt)
    mw = np.ones((h, w), dtype=np.float32) if msk is None else np.clip(np.nan_to_num(msk, nan=0.0), 0.0, 1.0)
    w_valid = np.where(mw > 1e-6, mw, 0.0).astype(np.float64)
    w_sum = float(np.sum(w_valid))
    if w_sum <= 1e-6:
        return tgt.copy()

    tgt_mean = np.array(
        [float(np.sum(w_valid * lab[..., c].astype(np.float64)) / w_sum) for c in range(3)],
        dtype=np.float32,
    )
    tgt_std = np.array(
        [
            math.sqrt(
                float(np.sum(w_valid * ((lab[..., c].astype(np.float64) - float(tgt_mean[c])) ** 2)) / w_sum)
            )
            for c in range(3)
        ],
        dtype=np.float32,
    )

    gain = np.ones(3, dtype=np.float32)
    for c in range(3):
        if tgt_std[c] > 1e-4 and s_std[c] > 0.0:
            gain[c] = float(np.clip(s_std[c] / tgt_std[c], 0.55, 1.65))

    if eff_grain > 1e-5:
        lp_l = _blur5_1ch_np(_blur5_1ch_np(lab[..., 0]))
        hp_l = lab[..., 0] - lp_l
        hp_gain = gain[0] * (1.0 - eff_grain) + eff_grain
        l_trans = (lp_l - tgt_mean[0]) * gain[0] + s_mean[0] + hp_l * hp_gain
    else:
        l_trans = (lab[..., 0] - tgt_mean[0]) * gain[0] + s_mean[0]

    a_trans = (lab[..., 1] - tgt_mean[1]) * gain[1] + s_mean[1]
    b_trans = (lab[..., 2] - tgt_mean[2]) * gain[2] + s_mean[2]

    alpha = eff_strength * mw
    l_out = lab[..., 0] + (l_trans - lab[..., 0]) * alpha
    a_out = lab[..., 1] + (a_trans - lab[..., 1]) * alpha
    b_out = lab[..., 2] + (b_trans - lab[..., 2]) * alpha

    rgb_out = oklab_to_srgb_np(np.stack([l_out, a_out, b_out], axis=-1))
    return np.where((alpha <= 1e-6)[..., None], tgt, rgb_out).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. uv_dilate
# ---------------------------------------------------------------------------


def uv_dilate(
    img: np.ndarray,
    valid_mask: np.ndarray,
    *,
    iterations: int = 8,
    force_numpy: bool = False,
) -> np.ndarray:
    """Multi-pass 8-connected UV island boundary bleed fill over float32 `(H, W)` or `(H, W, C)`."""
    arr = np.ascontiguousarray(img, dtype=np.float32)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[..., None]
    if arr.ndim != 3 or arr.shape[2] not in (1, 3, 4):
        raise ValueError(f"img must be (H, W) or (H, W, 1|3|4), got {img.shape}")
    h, w, c = arr.shape
    vm = np.ascontiguousarray(valid_mask, dtype=np.float32)
    if vm.shape != (h, w):
        raise ValueError(f"valid_mask shape {vm.shape} != {(h, w)}")
    iters = max(0, int(iterations))

    if not force_numpy:
        fn = _get_rust_fn("cb_uv_dilate_f32")
        if fn is not None:
            out = np.empty_like(arr)
            rc = fn(
                arr.ctypes.data_as(_C_F32_P),
                vm.ctypes.data_as(_C_F32_P),
                ctypes.c_uint32(h),
                ctypes.c_uint32(w),
                ctypes.c_uint32(c),
                ctypes.c_uint32(iters),
                out.ctypes.data_as(_C_F32_P),
            )
            if rc == 0:
                return out[..., 0] if squeeze else out

    if iters == 0:
        out = arr.copy()
        return out[..., 0] if squeeze else out

    cur = arr.copy()
    cur_v = np.isfinite(vm) & (vm > 0.5)
    diag_w = float(1.0 / math.sqrt(2.0))
    offsets = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, diag_w),
        (-1, 1, diag_w),
        (1, -1, diag_w),
        (1, 1, diag_w),
    )

    # Process in horizontal row slabs with 1-row top/bottom halos so peak temporary memory
    # stays < 12 MiB even at 4096x4096x3 float32 (vs >288 MiB full-frame) while remaining
    # bit-identical (exact Jacobi update) to full-frame 8-connected dilation.
    slab_rows = 64
    acc_buf = np.empty((min(slab_rows, h), w, c), dtype=np.float32)
    wsum_buf = np.empty((min(slab_rows, h), w), dtype=np.float32)
    src_pad_buf = np.empty((min(slab_rows, h) + 2, w, c), dtype=np.float32)
    src_v_pad_buf = np.empty((min(slab_rows, h) + 2, w), dtype=bool)
    prev_row_val = np.empty((w, c), dtype=np.float32)
    prev_row_v = np.empty((w,), dtype=bool)
    next_prev_row_val = np.empty((w, c), dtype=np.float32)
    next_prev_row_v = np.empty((w,), dtype=bool)

    for _ in range(iters):
        any_needed = False
        any_filled = False
        has_prev = False

        for y0 in range(0, h, slab_rows):
            y1 = min(h, y0 + slab_rows)
            sh = y1 - y0
            # Snapshot bottom row before any in-place write to this slab so the next slab's
            # top halo always reads exact pre-iteration Jacobi state.
            np.copyto(next_prev_row_val, cur[y1 - 1])
            np.copyto(next_prev_row_v, cur_v[y1 - 1])

            need_s = ~cur_v[y0:y1]
            if np.any(need_s):
                any_needed = True
                halo_top = 1 if has_prev else 0
                halo_bot = 1 if y1 < h else 0
                halo_h = sh + halo_top + halo_bot

                src_pad = src_pad_buf[:halo_h]
                src_v_pad = src_v_pad_buf[:halo_h]
                if halo_top:
                    src_pad[0] = prev_row_val
                    src_v_pad[0] = prev_row_v
                src_pad[halo_top : halo_top + sh] = cur[y0:y1]
                src_v_pad[halo_top : halo_top + sh] = cur_v[y0:y1]
                if halo_bot:
                    src_pad[halo_top + sh] = cur[y1]
                    src_v_pad[halo_top + sh] = cur_v[y1]

                acc = acc_buf[:sh]
                wsum = wsum_buf[:sh]
                acc.fill(0.0)
                wsum.fill(0.0)

                for oy, ox, ow in offsets:
                    gy0_d = max(y0, -oy)
                    gy1_d = min(y1, h - oy)
                    if gy0_d >= gy1_d:
                        continue
                    x0_d = max(0, -ox)
                    x1_d = min(w, w - ox)
                    if x0_d >= x1_d:
                        continue
                    x0_s = max(0, ox)
                    x1_s = min(w, w + ox)

                    ly0_d = gy0_d - y0
                    ly1_d = gy1_d - y0
                    ly0_s = ly0_d + oy + halo_top
                    ly1_s = ly1_d + oy + halo_top

                    nv = src_v_pad[ly0_s:ly1_s, x0_s:x1_s]
                    wf = np.where(nv, ow, 0.0).astype(np.float32)
                    wsum[ly0_d:ly1_d, x0_d:x1_d] += wf
                    acc[ly0_d:ly1_d, x0_d:x1_d] += src_pad[ly0_s:ly1_s, x0_s:x1_s] * wf[..., None]

                fill_s = need_s & (wsum > 0.0)
                if np.any(fill_s):
                    any_filled = True
                    cur_s = cur[y0:y1]
                    cur_s[fill_s] = acc[fill_s] / np.maximum(wsum[fill_s, None], 1e-8)
                    cur_v[y0:y1] |= fill_s

            np.copyto(prev_row_val, next_prev_row_val)
            np.copyto(prev_row_v, next_prev_row_v)
            has_prev = True

        if not any_needed or not any_filled:
            break

    return cur[..., 0] if squeeze else cur


# ---------------------------------------------------------------------------
# 3. uv_inpaint_multiscale
# ---------------------------------------------------------------------------


def _hash_noise_2d_np(iy: np.ndarray, ix: np.ndarray, seed: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        y_u = iy.astype(np.int32).astype(np.uint32)
        x_u = ix.astype(np.int32).astype(np.uint32)
        s_u = np.uint32(seed)
        h = (
            y_u * np.uint32(374_761_393)
            + x_u * np.uint32(668_265_263)
            + s_u * np.uint32(2_246_822_519)
        )
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1_274_126_177)
        h = h ^ (h >> np.uint32(16))
        return ((h & np.uint32(0x00FF_FFFF)).astype(np.float32) / 8_388_607.5) - 1.0


def _value_noise_2d_np(y: np.ndarray, x: np.ndarray, seed: int) -> np.ndarray:
    iy = np.floor(y).astype(np.int32)
    ix = np.floor(x).astype(np.int32)
    fy = (y - iy).astype(np.float32)
    fx = (x - ix).astype(np.float32)
    sy = fy * fy * (3.0 - 2.0 * fy)
    sx = fx * fx * (3.0 - 2.0 * fx)
    n00 = _hash_noise_2d_np(iy, ix, seed)
    n01 = _hash_noise_2d_np(iy, ix + 1, seed)
    n10 = _hash_noise_2d_np(iy + 1, ix, seed)
    n11 = _hash_noise_2d_np(iy + 1, ix + 1, seed)
    nx0 = n00 + (n01 - n00) * sx
    nx1 = n10 + (n11 - n10) * sx
    return (nx0 + (nx1 - nx0) * sy).astype(np.float32)


def _upsample_bilinear_rgb_np(src: np.ndarray, dh: int, dw: int) -> np.ndarray:
    sh, sw, _ = src.shape
    ys = np.arange(dh, dtype=np.float32) * ((sh - 1.0) / max(dh - 1.0, 1.0)) if dh > 1 else np.zeros(1, dtype=np.float32)
    xs = np.arange(dw, dtype=np.float32) * ((sw - 1.0) / max(dw - 1.0, 1.0)) if dw > 1 else np.zeros(1, dtype=np.float32)
    ys = np.clip(ys, 0.0, sh - 1.0)
    xs = np.clip(xs, 0.0, sw - 1.0)
    iy0 = np.floor(ys).astype(np.int32)
    ix0 = np.floor(xs).astype(np.int32)
    iy1 = np.minimum(iy0 + 1, sh - 1)
    ix1 = np.minimum(ix0 + 1, sw - 1)
    wy = (ys - iy0)[:, None, None]
    wx = (xs - ix0)[None, :, None]
    c00 = src[iy0[:, None], ix0[None, :]]
    c01 = src[iy0[:, None], ix1[None, :]]
    c10 = src[iy1[:, None], ix0[None, :]]
    c11 = src[iy1[:, None], ix1[None, :]]
    return (
        c00 * (1.0 - wy) * (1.0 - wx)
        + c01 * (1.0 - wy) * wx
        + c10 * wy * (1.0 - wx)
        + c11 * wy * wx
    ).astype(np.float32)


def _harmonic_jacobi_np(cur: np.ndarray, known: np.ndarray, valid: np.ndarray, iters: int) -> np.ndarray:
    h, w, _ = cur.shape
    active = (~known) & valid
    if not np.any(active):
        return cur
    nb = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 0.5),
        (-1, 1, 0.5),
        (1, -1, 0.5),
        (1, 1, 0.5),
    )
    out = cur.copy()
    for _ in range(iters):
        acc = np.zeros_like(out)
        wsum = np.zeros((h, w), dtype=np.float32)
        for oy, ox, ow in nb:
            y0_d, y1_d = max(0, -oy), min(h, h - oy)
            x0_d, x1_d = max(0, -ox), min(w, w - ox)
            y0_s, y1_s = max(0, oy), min(h, h + oy)
            x0_s, x1_s = max(0, ox), min(w, w + ox)
            nv = valid[y0_s:y1_s, x0_s:x1_s]
            wf = np.where(nv, ow, 0.0).astype(np.float32)
            wsum[y0_d:y1_d, x0_d:x1_d] += wf
            acc[y0_d:y1_d, x0_d:x1_d] += out[y0_s:y1_s, x0_s:x1_s] * wf[..., None]
        upd = active & (wsum > 0.0)
        out = np.where(upd[..., None], acc / np.maximum(wsum[..., None], 1e-8), out)
    return out


def uv_inpaint_multiscale(
    img: np.ndarray,
    hole_mask: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    detail_preserve: float = 0.35,
    force_numpy: bool = False,
) -> np.ndarray:
    """Multi-scale coarse-to-fine harmonic UV inpainter with skin-ring high-frequency detail transfer."""
    src = np.ascontiguousarray(img, dtype=np.float32)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"img must be (H, W, 3), got {src.shape}")
    h, w, _ = src.shape
    hm = np.ascontiguousarray(hole_mask, dtype=np.float32)
    if hm.shape != (h, w):
        raise ValueError(f"hole_mask shape {hm.shape} != {(h, w)}")
    vm = None if valid_mask is None else np.ascontiguousarray(valid_mask, dtype=np.float32)
    if vm is not None and vm.shape != (h, w):
        raise ValueError(f"valid_mask shape {vm.shape} != {(h, w)}")

    if not force_numpy:
        fn = _get_rust_fn("cb_uv_inpaint_multiscale_f32")
        if fn is not None:
            out = np.empty_like(src)
            vm_ptr = None if vm is None else vm.ctypes.data_as(_C_F32_P)
            rc = fn(
                src.ctypes.data_as(_C_F32_P),
                hm.ctypes.data_as(_C_F32_P),
                vm_ptr,
                ctypes.c_uint32(h),
                ctypes.c_uint32(w),
                ctypes.c_float(float(detail_preserve)),
                out.ctypes.data_as(_C_F32_P),
            )
            if rc == 0:
                return out

    valid0 = np.ones((h, w), dtype=bool) if vm is None else (np.isfinite(vm) & (vm > 0.5))
    hole0 = np.isfinite(hm) & (hm > 0.5)
    known0 = valid0 & (~hole0)
    to_fill = valid0 & hole0
    if not np.any(to_fill) or not np.any(known0):
        return src.copy()

    # Build pyramid (exact match to skin_hair.rs downsample_level)
    levels: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(src, known0, valid0)]
    while max(levels[-1][0].shape[:2]) > 16 and len(levels) < 10:
        p_rgb, p_k, p_v = levels[-1]
        ph, pw = p_rgb.shape[:2]
        nh, nw = (ph + 1) // 2, (pw + 1) // 2
        y0 = np.arange(nh) * 2
        y1 = np.minimum(y0 + 1, ph - 1)
        x0 = np.arange(nw) * 2
        x1 = np.minimum(x0 + 1, pw - 1)
        coords = ((y0, x0), (y0, x1), (y1, x0), (y1, x1))
        acc = np.zeros((nh, nw, 3), dtype=np.float32)
        k_cnt = np.zeros((nh, nw), dtype=np.float32)
        n_v = np.zeros((nh, nw), dtype=bool)
        for cy, cx in coords:
            kv = p_k[cy[:, None], cx[None, :]]
            vv = p_v[cy[:, None], cx[None, :]]
            n_v |= vv
            kf = kv.astype(np.float32)
            k_cnt += kf
            acc += p_rgb[cy[:, None], cx[None, :]] * kf[..., None]
        n_k = k_cnt > 0.0
        n_rgb = np.where(n_k[..., None], acc / np.maximum(k_cnt[..., None], 1.0), 0.0).astype(np.float32)
        levels.append((n_rgb, n_k, n_v))

    c_rgb, c_k, c_v = levels[-1]
    fill_rgb = np.mean(c_rgb[c_k], axis=0).astype(np.float32) if np.any(c_k) else np.array([0.5, 0.5, 0.5], dtype=np.float32)
    cur = np.where(c_k[..., None], c_rgb, fill_rgb[None, None, :]).astype(np.float32)
    cur = _harmonic_jacobi_np(cur, c_k, c_v, 24)

    for lvl_idx in range(len(levels) - 2, -1, -1):
        l_rgb, l_k, l_v = levels[lvl_idx]
        lh, lw = l_rgb.shape[:2]
        up = _upsample_bilinear_rgb_np(cur, lh, lw)
        lock = l_k | (~l_v)
        up = np.where(lock[..., None], l_rgb, up)
        iters = 12 if max(lh, lw) <= 256 else 6
        cur = _harmonic_jacobi_np(up, l_k, l_v, iters)

    dp = float(np.clip(detail_preserve, 0.0, 1.0))
    if dp > 1e-4 and h >= 3 and w >= 3:
        hole_dil = valid0 & (~known0)
        for _ in range(6):
            p = np.pad(hole_dil, ((1, 1), (1, 1)), mode="edge")
            hole_dil = hole_dil | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        inner_k = (
            known0[1:-1, 1:-1]
            & hole_dil[1:-1, 1:-1]
            & known0[:-2, 1:-1]
            & known0[2:, 1:-1]
            & known0[1:-1, :-2]
            & known0[1:-1, 2:]
        )
        if int(np.sum(inner_k)) >= 4:
            avg4 = 0.25 * (src[:-2, 1:-1] + src[2:, 1:-1] + src[1:-1, :-2] + src[1:-1, 2:])
            hp = np.clip(src[1:-1, 1:-1] - avg4, -0.04, 0.04)
            hp_sel = hp[inner_k].astype(np.float64)
            rms = np.minimum(np.sqrt(np.mean(hp_sel * hp_sel, axis=0)).astype(np.float32), 0.035)
            if float(np.sum(rms)) > 1e-5:
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                g_lum = 0.65 * _value_noise_2d_np(yy * 0.45, xx * 0.45, 101) + 0.35 * _value_noise_2d_np(yy * 0.95, xx * 0.95, 211)
                g_r = 0.85 * g_lum + 0.15 * _value_noise_2d_np(yy * 0.55, xx * 0.55, 307)
                g_g = 0.85 * g_lum + 0.15 * _value_noise_2d_np(yy * 0.55, xx * 0.55, 401)
                g_b = 0.85 * g_lum + 0.15 * _value_noise_2d_np(yy * 0.55, xx * 0.55, 503)
                grain = np.stack([g_r * rms[0], g_g * rms[1], g_b * rms[2]], axis=-1) * dp
                cur = np.where(to_fill[..., None], np.clip(cur + grain, 0.0, 1.0), cur)

    return np.clip(np.nan_to_num(cur, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. rnm_blend_fast
# ---------------------------------------------------------------------------


def rnm_blend_fast(
    base_n: np.ndarray,
    detail_n: np.ndarray,
    weight_mask: np.ndarray,
    *,
    force_numpy: bool = False,
) -> np.ndarray:
    """Reoriented Normal Mapping (RNM) blend in tangent space [-1, 1] for arbitrary leading shape `(..., 3)`."""
    b = np.ascontiguousarray(base_n, dtype=np.float32)
    d = np.ascontiguousarray(detail_n, dtype=np.float32)
    w = np.ascontiguousarray(weight_mask, dtype=np.float32)
    if b.shape != d.shape or b.shape[-1] != 3 or w.shape != b.shape[:-1]:
        raise ValueError(f"Mismatched RNM shapes: base={b.shape}, detail={d.shape}, weight={w.shape}")

    n = int(w.size)
    if n == 0:
        return b.copy()

    if not force_numpy:
        fn = _get_rust_fn("cb_rnm_blend_f32")
        if fn is not None:
            out = np.empty_like(b)
            rc = fn(
                b.ctypes.data_as(_C_F32_P),
                d.ctypes.data_as(_C_F32_P),
                w.ctypes.data_as(_C_F32_P),
                ctypes.c_uint32(n),
                out.ctypes.data_as(_C_F32_P),
            )
            if rc == 0:
                return out

    t = b.copy()
    t[..., 2] += 1.0
    u = d.copy()
    u[..., 0] *= -1.0
    u[..., 1] *= -1.0
    dot = np.sum(t * u, axis=-1, keepdims=True)
    blended = t * (dot / np.maximum(t[..., 2:3], 1e-5)) - u
    blended /= np.maximum(np.linalg.norm(blended, axis=-1, keepdims=True), 1e-6)
    wc = np.clip(np.nan_to_num(w, nan=0.0), 0.0, 1.0)[..., None]
    out = b * (1.0 - wc) + blended * wc
    return (out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. build_hair_card_strips_fast
# ---------------------------------------------------------------------------


def _strand_hash_id_np(strand_idx: int) -> float:
    h = ((strand_idx + 1) * 747_796_405) & 0xFFFF_FFFF
    h = ((h ^ (h >> 15)) * 2_246_822_519) & 0xFFFF_FFFF
    h ^= h >> 13
    return float(0.05 + 0.90 * ((h & 0x00FF_FFFF) / 16_777_215.0))


def compute_rolls_from_out_normals(pts: np.ndarray, out_normals: np.ndarray) -> np.ndarray:
    """Convert desired per-station outward normals `(n_strands, n_segs, 3)` into Bishop-frame roll angles."""
    p = np.asarray(pts, dtype=np.float32)
    on = np.asarray(out_normals, dtype=np.float32)
    ns, sn, _ = p.shape
    rolls = np.zeros((ns, sn), dtype=np.float32)

    for s in range(ns):
        sp = p[s]
        # Central-difference tangents (matches skin_hair.rs)
        tangs = np.zeros((sn, 3), dtype=np.float32)
        tangs[0] = sp[1] - sp[0]
        tangs[-1] = sp[-1] - sp[-2]
        if sn > 2:
            tangs[1:-1] = sp[2:] - sp[:-2]
        t_lens = np.linalg.norm(tangs, axis=1, keepdims=True)
        tangs = np.where(t_lens > 1e-8, tangs / np.maximum(t_lens, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))

        t0 = tangs[0]
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(t0[2])) < 0.92 else np.array([0.0, -1.0, 0.0], dtype=np.float32)
        u_f = ref - t0 * float(np.dot(ref, t0))
        u_len = float(np.linalg.norm(u_f))
        u_f = u_f / u_len if u_len > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

        for k in range(sn):
            tk = tangs[k]
            if k > 0:
                proj = u_f - tk * float(np.dot(u_f, tk))
                plen = float(np.linalg.norm(proj))
                if plen > 1e-6:
                    u_f = proj / plen
                else:
                    alt = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(tk[2])) < 0.92 else np.array([0.0, -1.0, 0.0], dtype=np.float32)
                    p2 = alt - tk * float(np.dot(alt, tk))
                    u_f = p2 / max(float(np.linalg.norm(p2)), 1e-8)
            b_f = np.cross(tk, u_f)
            b_len = float(np.linalg.norm(b_f))
            b_f = b_f / b_len if b_len > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
            # Project desired outward normal into (u_f, b_f) plane
            nk = on[s, k]
            rolls[s, k] = float(math.atan2(float(np.dot(nk, b_f)), float(np.dot(nk, u_f))))
    return rolls


def build_hair_card_strips_fast(
    pts: np.ndarray,
    widths: np.ndarray,
    rolls: np.ndarray,
    tile_ids: np.ndarray,
    *,
    n_tiles: int = 8,
    arch_height: float = 0.003,
    force_numpy: bool = False,
) -> dict[str, np.ndarray]:
    """Generate smooth curved hair-card strips with tapered pointed tips, unit normals & tangents, UVs, and attrs.

    Args:
        pts: `(n_strands, n_segs, 3)` float32 guide spline stations (`n_segs >= 2`).
        widths: `(n_strands, n_segs)` float32 ribbon widths.
        rolls: `(n_strands, n_segs)` float32 roll angles (radians) around Bishop frame.
        tile_ids: `(n_strands,)` int32 atlas tile indices in `[0, n_tiles)`.
        n_tiles: Number of horizontal atlas tiles.
        arch_height: Convex outward ridge arch height in meters.
        force_numpy: If True, bypass Rust library and run pure-NumPy implementation.

    Returns:
        Dict with keys `verts (V,3)`, `faces (F,3)`, `normals (V,3)`, `tangents (V,3)`,
        `uvs (V,2)`, `root_tip (V,)`, `strand_id (V,)`.
    """
    p = np.ascontiguousarray(pts, dtype=np.float32)
    w = np.ascontiguousarray(widths, dtype=np.float32)
    r = np.ascontiguousarray(rolls, dtype=np.float32)
    tid = np.ascontiguousarray(tile_ids, dtype=np.int32)

    if p.ndim != 3 or p.shape[2] != 3:
        raise ValueError(f"pts must be (n_strands, n_segs, 3), got {p.shape}")
    ns, sn, _ = p.shape
    if sn < 2 or ns < 1:
        raise ValueError(f"Need n_strands >= 1 and n_segs >= 2, got {(ns, sn)}")
    if w.shape != (ns, sn) or r.shape != (ns, sn) or tid.shape != (ns,):
        raise ValueError("Mismatched strand input shapes")

    v_per = 3 * sn - 2
    f_per = 4 * sn - 6
    total_v = ns * v_per
    total_f = ns * f_per

    if not force_numpy:
        fn = _get_rust_fn("cb_hair_card_strip_mesh_f32")
        if fn is not None:
            out_v = np.empty((total_v, 3), dtype=np.float32)
            out_f = np.empty((total_f, 3), dtype=np.int32)
            out_n = np.empty((total_v, 3), dtype=np.float32)
            out_t = np.empty((total_v, 3), dtype=np.float32)
            out_uv = np.empty((total_v, 2), dtype=np.float32)
            out_attr = np.empty((total_v, 2), dtype=np.float32)
            rc = fn(
                p.ctypes.data_as(_C_F32_P),
                w.ctypes.data_as(_C_F32_P),
                r.ctypes.data_as(_C_F32_P),
                tid.ctypes.data_as(_C_I32_P),
                ctypes.c_uint32(ns),
                ctypes.c_uint32(sn),
                ctypes.c_uint32(int(n_tiles)),
                ctypes.c_float(float(arch_height)),
                out_v.ctypes.data_as(_C_F32_P),
                out_f.ctypes.data_as(_C_I32_P),
                out_n.ctypes.data_as(_C_F32_P),
                out_t.ctypes.data_as(_C_F32_P),
                out_uv.ctypes.data_as(_C_F32_P),
                out_attr.ctypes.data_as(_C_F32_P),
            )
            if rc == 0:
                return {
                    "verts": out_v,
                    "faces": out_f,
                    "normals": out_n,
                    "tangents": out_t,
                    "uvs": out_uv,
                    "root_tip": out_attr[:, 0].copy(),
                    "strand_id": out_attr[:, 1].copy(),
                }

    out_v = np.empty((total_v, 3), dtype=np.float32)
    out_f = np.empty((total_f, 3), dtype=np.int32)
    out_n = np.empty((total_v, 3), dtype=np.float32)
    out_t = np.empty((total_v, 3), dtype=np.float32)
    out_uv = np.empty((total_v, 2), dtype=np.float32)
    out_rt = np.empty(total_v, dtype=np.float32)
    out_sid = np.empty(total_v, dtype=np.float32)
    inv_tiles = 1.0 / float(n_tiles)

    def _norm3(v: np.ndarray) -> np.ndarray:
        ln = float(np.linalg.norm(v))
        return (v / ln).astype(np.float32) if ln > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

    for s in range(ns):
        sp = p[s]
        tangs = np.empty((sn, 3), dtype=np.float32)
        for k in range(sn):
            if k == 0:
                d = sp[1] - sp[0]
            elif k + 1 == sn:
                d = sp[-1] - sp[-2]
            else:
                d = sp[k + 1] - sp[k - 1]
            tangs[k] = _norm3(d)

        t0 = tangs[0]
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(t0[2])) < 0.92 else np.array([0.0, -1.0, 0.0], dtype=np.float32)
        u_f = _norm3(ref - t0 * float(np.dot(ref, t0)))
        out_ns = np.empty((sn, 3), dtype=np.float32)
        sides = np.empty((sn, 3), dtype=np.float32)
        for k in range(sn):
            tk = tangs[k]
            if k > 0:
                proj = u_f - tk * float(np.dot(u_f, tk))
                plen = float(np.linalg.norm(proj))
                if plen > 1e-6:
                    u_f = (proj / plen).astype(np.float32)
                else:
                    alt = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(tk[2])) < 0.92 else np.array([0.0, -1.0, 0.0], dtype=np.float32)
                    u_f = _norm3(alt - tk * float(np.dot(alt, tk)))
            b_f = _norm3(np.cross(tk, u_f))
            rk = float(r[s, k]) if np.isfinite(r[s, k]) else 0.0
            on = _norm3(u_f * math.cos(rk) + b_f * math.sin(rk))
            sd = _norm3(np.cross(tk, on))
            out_ns[k] = on
            sides[k] = sd

        tile = float(int(tid[s]) % int(n_tiles))
        u0 = (tile + 0.03) * inv_tiles
        u1 = (tile + 0.97) * inv_tiles
        um = 0.5 * (u0 + u1)
        sid = _strand_hash_id_np(s)

        vb = s * v_per
        fb = s * f_per
        for k in range(sn - 1):
            t = float(k) / float(sn - 1)
            wk = max(float(w[s, k]), 1e-5) if np.isfinite(w[s, k]) else 1e-3
            arch_k = float(arch_height) * (1.0 - 0.5 * t)
            pk = sp[k]
            v_l = pk - sides[k] * (0.5 * wk)
            v_m = pk + out_ns[k] * arch_k
            v_r = pk + sides[k] * (0.5 * wk)
            i0 = vb + k * 3
            out_v[i0] = v_l
            out_v[i0 + 1] = v_m
            out_v[i0 + 2] = v_r
            out_t[i0 : i0 + 3] = tangs[k]
            out_uv[i0] = (u0, 1.0 - t)
            out_uv[i0 + 1] = (um, 1.0 - t)
            out_uv[i0 + 2] = (u1, 1.0 - t)
            out_rt[i0 : i0 + 3] = t
            out_sid[i0 : i0 + 3] = sid

        tip_i = vb + (sn - 1) * 3
        out_v[tip_i] = sp[sn - 1]
        out_t[tip_i] = tangs[sn - 1]
        out_uv[tip_i] = (um, 0.0)
        out_rt[tip_i] = 1.0
        out_sid[tip_i] = sid

        fi = 0
        n_acc = np.zeros((v_per, 3), dtype=np.float32)

        def _push(a: int, b: int, c: int) -> None:
            nonlocal fi
            out_f[fb + fi] = (vb + a, vb + b, vb + c)
            fn = np.cross(out_v[vb + b] - out_v[vb + a], out_v[vb + c] - out_v[vb + a])
            n_acc[a] += fn
            n_acc[b] += fn
            n_acc[c] += fn
            fi += 1

        for k in range(sn - 2):
            r0 = k * 3
            r1 = (k + 1) * 3
            _push(r0, r1 + 1, r1)
            _push(r0, r0 + 1, r1 + 1)
            _push(r0 + 1, r1 + 2, r1 + 1)
            _push(r0 + 1, r0 + 2, r1 + 2)
        r_last = (sn - 2) * 3
        tip_rel = (sn - 1) * 3
        _push(r_last, r_last + 1, tip_rel)
        _push(r_last + 1, r_last + 2, tip_rel)

        nl = np.linalg.norm(n_acc, axis=1, keepdims=True)
        out_n[vb : vb + v_per] = np.where(nl > 1e-8, n_acc / np.maximum(nl, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    return {
        "verts": out_v,
        "faces": out_f,
        "normals": out_n,
        "tangents": out_t,
        "uvs": out_uv,
        "root_tip": out_rt,
        "strand_id": out_sid,
    }
