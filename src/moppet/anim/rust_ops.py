"""Typed Python ctypes wrappers for Phase 3 Rust `sculpt_anim` kernels with exact NumPy fallbacks.

All functions load lazily from `moppet.core.rust_accel.load_rust_lib()` and fall back
transparently to pure NumPy (matching Rust outputs within `atol <= 1e-4`) whenever the
native shared library is absent, disabled, or lacks Phase 3 symbols.
"""

from __future__ import annotations

import ctypes
from typing import Any, Sequence

import numpy as np

from moppet.core.rust_accel import load_rust_lib

_F32_P = ctypes.POINTER(ctypes.c_float)
_U32_P = ctypes.POINTER(ctypes.c_uint32)

_CONFIGURED_LIB_ID: int | None = None
_FNS: dict[str, Any] = {}


def _get_rust_fn(symbol: str) -> Any | None:
    """Lazily resolve and configure ctypes argtypes/restype for a `sculpt_anim` symbol."""
    global _CONFIGURED_LIB_ID
    lib = load_rust_lib()
    if lib is None:
        return None
    lib_id = id(lib)
    if _CONFIGURED_LIB_ID != lib_id:
        _FNS.clear()
        _CONFIGURED_LIB_ID = lib_id
        _configure_symbols(lib)
    return _FNS.get(symbol)


def _configure_symbols(lib: ctypes.CDLL) -> None:
    specs: dict[str, list[Any]] = {
        "cb_eval_bary_attach_f32": [
            _F32_P,
            ctypes.c_size_t,
            _U32_P,
            ctypes.c_size_t,
            _U32_P,
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            ctypes.c_float,
            _F32_P,
        ],
        "cb_blend_wrinkle_maps_f32": [
            _F32_P,
            _F32_P,
            _F32_P,
            _F32_P,
            _F32_P,
            _F32_P,
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            _F32_P,
        ],
        "cb_mixer_blend_morphs_f32": [
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _F32_P,
            _F32_P,
            ctypes.c_uint32,
            _F32_P,
        ],
        "cb_pointmap_sculpt_step_f32": [
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            _F32_P,
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            ctypes.c_float,
            _F32_P,
        ],
    }
    for name, argtypes in specs.items():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int32
        _FNS[name] = fn


def has_sculpt_anim_rust_ops() -> bool:
    """Return True iff `moppet_core` is loaded and exports all 4 Phase 3 `sculpt_anim` symbols."""
    return all(
        _get_rust_fn(sym) is not None
        for sym in (
            "cb_eval_bary_attach_f32",
            "cb_blend_wrinkle_maps_f32",
            "cb_mixer_blend_morphs_f32",
            "cb_pointmap_sculpt_step_f32",
        )
    )


# ---------------------------------------------------------------------------
# 1. Surface-barycentric attachment evaluator
# ---------------------------------------------------------------------------


def eval_bary_attach(
    host_verts: np.ndarray,
    host_faces: np.ndarray,
    tri_indices: np.ndarray,
    bary: np.ndarray,
    local_offsets: np.ndarray,
    *,
    pull_scale: float = 1.0,
    force_numpy: bool = False,
) -> np.ndarray:
    """Evaluate attachment vertices bound to deformed host mesh triangles.

    Uses each host triangle's right-handed orthonormal frame `(e1, e2, n)`:
      `e1 = normalize(v1 - v0)`
      `n  = normalize(cross(v1 - v0, v2 - v0))`
      `e2 = normalize(cross(n, e1))`
      `p  = b0*v0 + b1*v1 + b2*v2 + off_u*e1 + off_v*e2 + (off_n * pull_scale)*n`
    """
    hv = np.ascontiguousarray(host_verts, dtype=np.float32)
    hf = np.ascontiguousarray(host_faces, dtype=np.uint32)
    ti = np.ascontiguousarray(tri_indices, dtype=np.uint32).ravel()
    ba = np.ascontiguousarray(bary, dtype=np.float32)
    lo = np.ascontiguousarray(local_offsets, dtype=np.float32)

    if hv.ndim != 2 or hv.shape[1] != 3 or len(hv) == 0:
        raise ValueError(f"host_verts must have shape (N, 3) with N > 0, got {hv.shape}")
    if hf.ndim != 2 or hf.shape[1] != 3 or len(hf) == 0:
        raise ValueError(f"host_faces must have shape (F, 3) with F > 0, got {hf.shape}")
    n_attach = int(ti.size)
    if n_attach == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if ba.shape != (n_attach, 3) or lo.shape != (n_attach, 3):
        raise ValueError(
            f"bary {ba.shape} and local_offsets {lo.shape} must both have shape ({n_attach}, 3)"
        )
    ps = float(pull_scale)
    if not np.isfinite(ps):
        raise ValueError(f"pull_scale must be finite, got {pull_scale}")

    if not force_numpy:
        fn = _get_rust_fn("cb_eval_bary_attach_f32")
        if fn is not None:
            out = np.empty((n_attach, 3), dtype=np.float32)
            rc = int(
                fn(
                    hv.ctypes.data_as(_F32_P),
                    len(hv),
                    hf.ctypes.data_as(_U32_P),
                    len(hf),
                    ti.ctypes.data_as(_U32_P),
                    ba.ctypes.data_as(_F32_P),
                    lo.ctypes.data_as(_F32_P),
                    n_attach,
                    ctypes.c_float(ps),
                    out.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_eval_bary_attach_f32 failed with status {rc}")
            return out

    # Pure-NumPy fallback (float64 accumulation matching Rust precision)
    if int(ti.max()) >= len(hf):
        raise IndexError("tri_indices contains out-of-bounds face index")
    tris = hf[ti].astype(np.int64)
    if int(tris.max()) >= len(hv):
        raise IndexError("host_faces references out-of-bounds vertex index")

    hv64 = hv.astype(np.float64, copy=False)
    v0 = hv64[tris[:, 0]]
    v1 = hv64[tris[:, 1]]
    v2 = hv64[tris[:, 2]]

    e1_raw = v1 - v0
    e2_raw = v2 - v0
    e1_len = np.linalg.norm(e1_raw, axis=1, keepdims=True)
    e1 = np.where(e1_len > 1e-12, e1_raw / np.maximum(e1_len, 1e-12), np.array([1.0, 0.0, 0.0]))

    n_raw = np.cross(e1_raw, e2_raw)
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    deg_n = n_len[:, 0] <= 1e-12
    n = np.where(n_len > 1e-12, n_raw / np.maximum(n_len, 1e-12), 0.0)
    if np.any(deg_n):
        e1_d = e1[deg_n]
        ref = np.where(np.abs(e1_d[:, 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
        c = np.cross(e1_d, ref)
        cl = np.linalg.norm(c, axis=1, keepdims=True)
        n[deg_n] = np.where(cl > 1e-12, c / np.maximum(cl, 1e-12), np.array([0.0, 0.0, 1.0]))

    e2_orth = np.cross(n, e1)
    e2_len = np.linalg.norm(e2_orth, axis=1, keepdims=True)
    e2 = np.where(e2_len > 1e-12, e2_orth / np.maximum(e2_len, 1e-12), np.array([0.0, 1.0, 0.0]))

    b64 = ba.astype(np.float64, copy=False)
    o64 = lo.astype(np.float64, copy=False)
    p = (
        b64[:, 0:1] * v0
        + b64[:, 1:2] * v1
        + b64[:, 2:3] * v2
        + o64[:, 0:1] * e1
        + o64[:, 1:2] * e2
        + (o64[:, 2:3] * ps) * n
    )
    return p.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Dynamic 3-region expression wrinkle normal + roughness compositor
# ---------------------------------------------------------------------------


def _normalize3_np(v: np.ndarray) -> np.ndarray:
    c = np.where(np.isfinite(v), v, np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float32)
    lens = np.linalg.norm(c, axis=-1, keepdims=True)
    return np.where(lens > 1e-6, c / np.maximum(lens, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(
        np.float32
    )


def _rnm_step_np(base: np.ndarray, detail: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(np.where(np.isfinite(alpha), alpha, 0.0), 0.0, 1.0).astype(np.float32)
    b = _normalize3_np(base)
    if not np.any(a > 1e-6):
        return b
    d = _normalize3_np(detail)
    t = b.copy()
    t[..., 2] += 1.0
    u = d.copy()
    u[..., 0] *= -1.0
    u[..., 1] *= -1.0
    dot = np.sum(t * u, axis=-1, keepdims=True)
    rnm = _normalize3_np(t * (dot / np.maximum(t[..., 2:3], 1e-5)) - u)
    a3 = a[..., None]
    blended = _normalize3_np(b * (1.0 - a3) + rnm * a3)
    return np.where(a3 > 1e-6, blended, b).astype(np.float32)


def blend_wrinkle_maps(
    base_n: np.ndarray,
    base_rgh: np.ndarray,
    wrinkle_n_1: np.ndarray,
    wrinkle_n_2: np.ndarray,
    wrinkle_n_3: np.ndarray,
    region_masks: np.ndarray,
    weights_3: Sequence[float] | np.ndarray,
    rgh_delta_3: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    *,
    force_numpy: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite 3 anatomical expression wrinkle normal maps (RNM) + roughness deltas.

    Accepts leading spatial shape `(..., 3)` for normals & masks and `(...,)` for roughness.
    Returns `(out_normal, out_roughness)` matching input shapes.
    """
    bn = np.ascontiguousarray(base_n, dtype=np.float32)
    br = np.ascontiguousarray(base_rgh, dtype=np.float32)
    w1 = np.ascontiguousarray(wrinkle_n_1, dtype=np.float32)
    w2 = np.ascontiguousarray(wrinkle_n_2, dtype=np.float32)
    w3 = np.ascontiguousarray(wrinkle_n_3, dtype=np.float32)
    rm = np.ascontiguousarray(region_masks, dtype=np.float32)
    wt = np.ascontiguousarray(weights_3, dtype=np.float32).ravel()
    rd = np.ascontiguousarray(rgh_delta_3, dtype=np.float32).ravel()

    lead_shape = br.shape
    vec_shape = lead_shape + (3,)
    if (
        bn.shape != vec_shape
        or w1.shape != vec_shape
        or w2.shape != vec_shape
        or w3.shape != vec_shape
        or rm.shape != vec_shape
    ):
        raise ValueError(
            f"Wrinkle map shapes mismatch: base_rgh={br.shape}, expected normal/mask shape {vec_shape}"
        )
    if wt.size != 3 or rd.size != 3:
        raise ValueError("weights_3 and rgh_delta_3 must each have 3 elements")
    if not (np.all(np.isfinite(wt)) and np.all(wt >= 0.0)):
        raise ValueError(f"weights_3 must be finite and >= 0, got {wt}")
    if not np.all(np.isfinite(rd)):
        raise ValueError(f"rgh_delta_3 must be finite, got {rd}")

    n_px = int(br.size)
    if n_px == 0:
        return bn.copy(), br.copy()

    if not force_numpy:
        fn = _get_rust_fn("cb_blend_wrinkle_maps_f32")
        if fn is not None:
            out_n = np.empty_like(bn)
            out_r = np.empty_like(br)
            rc = int(
                fn(
                    bn.ctypes.data_as(_F32_P),
                    br.ctypes.data_as(_F32_P),
                    w1.ctypes.data_as(_F32_P),
                    w2.ctypes.data_as(_F32_P),
                    w3.ctypes.data_as(_F32_P),
                    rm.ctypes.data_as(_F32_P),
                    wt.ctypes.data_as(_F32_P),
                    rd.ctypes.data_as(_F32_P),
                    n_px,
                    out_n.ctypes.data_as(_F32_P),
                    out_r.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_blend_wrinkle_maps_f32 failed with status {rc}")
            return out_n, out_r

    m_safe = np.clip(np.where(np.isfinite(rm), rm, 0.0), 0.0, 1.0).astype(np.float32)
    a0 = np.clip(m_safe[..., 0] * wt[0], 0.0, 1.0)
    a1 = np.clip(m_safe[..., 1] * wt[1], 0.0, 1.0)
    a2 = np.clip(m_safe[..., 2] * wt[2], 0.0, 1.0)

    cur = _normalize3_np(bn)
    cur = _rnm_step_np(cur, w1, a0)
    cur = _rnm_step_np(cur, w2, a1)
    cur = _rnm_step_np(cur, w3, a2)

    br_safe = np.where(np.isfinite(br), br, 0.5).astype(np.float32)
    out_r = np.clip(br_safe + a0 * rd[0] + a1 * rd[1] + a2 * rd[2], 0.0, 1.0).astype(np.float32)
    return cur, out_r


# ---------------------------------------------------------------------------
# 3. Multi-preset ActorMIXER weighted morph accumulation
# ---------------------------------------------------------------------------


def mixer_blend_morphs(
    preset_weights: np.ndarray,
    preset_mix_weights: Sequence[float] | np.ndarray,
    *,
    min_bounds: Sequence[float] | np.ndarray | None = None,
    max_bounds: Sequence[float] | np.ndarray | None = None,
    normalize_sum: bool = True,
    force_numpy: bool = False,
) -> np.ndarray:
    """Blend `n_presets` morph weight rows `(n_presets, n_morphs)` with optional normalization & clamping."""
    mat = np.ascontiguousarray(preset_weights, dtype=np.float32)
    mix = np.ascontiguousarray(preset_mix_weights, dtype=np.float32).ravel()
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"preset_weights must have shape (P, M) with P,M > 0, got {mat.shape}")
    n_presets, n_morphs = mat.shape
    if mix.size != n_presets:
        raise ValueError(f"preset_mix_weights length ({mix.size}) != n_presets ({n_presets})")
    if not np.all(np.isfinite(mix)):
        raise ValueError("preset_mix_weights must be finite")

    lo_arr: np.ndarray | None = None
    hi_arr: np.ndarray | None = None
    if min_bounds is not None:
        lo_arr = np.ascontiguousarray(min_bounds, dtype=np.float32).ravel()
        if lo_arr.size != n_morphs or not np.all(np.isfinite(lo_arr)):
            raise ValueError(f"min_bounds must be finite of length {n_morphs}")
    if max_bounds is not None:
        hi_arr = np.ascontiguousarray(max_bounds, dtype=np.float32).ravel()
        if hi_arr.size != n_morphs or not np.all(np.isfinite(hi_arr)):
            raise ValueError(f"max_bounds must be finite of length {n_morphs}")
    if lo_arr is not None and hi_arr is not None and np.any(lo_arr > hi_arr):
        raise ValueError("min_bounds must be <= max_bounds everywhere")

    if not force_numpy:
        fn = _get_rust_fn("cb_mixer_blend_morphs_f32")
        if fn is not None:
            out = np.empty((n_morphs,), dtype=np.float32)
            lo_ptr = lo_arr.ctypes.data_as(_F32_P) if lo_arr is not None else _F32_P()
            hi_ptr = hi_arr.ctypes.data_as(_F32_P) if hi_arr is not None else _F32_P()
            rc = int(
                fn(
                    mat.ctypes.data_as(_F32_P),
                    mix.ctypes.data_as(_F32_P),
                    n_presets,
                    n_morphs,
                    lo_ptr,
                    hi_ptr,
                    ctypes.c_uint32(1 if normalize_sum else 0),
                    out.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_mixer_blend_morphs_f32 failed with status {rc}")
            return out

    mix64 = mix.astype(np.float64)
    if normalize_sum:
        sum_w = float(np.sum(mix64))
        if abs(sum_w) > 1e-8:
            eff_mix = mix64 / sum_w
        else:
            sum_abs = float(np.sum(np.abs(mix64)))
            eff_mix = mix64 / sum_abs if sum_abs > 1e-8 else np.zeros_like(mix64)
    else:
        eff_mix = mix64

    safe_mat = np.where(np.isfinite(mat), mat, 0.0).astype(np.float64)
    out = (eff_mix @ safe_mat).astype(np.float32)
    if lo_arr is not None:
        out = np.maximum(out, lo_arr)
    if hi_arr is not None:
        out = np.minimum(out, hi_arr)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Pointmap 3D displacement kernel
# ---------------------------------------------------------------------------


def pointmap_sculpt_step(
    verts: np.ndarray,
    anchor_pos: np.ndarray,
    anchor_delta: np.ndarray,
    anchor_radius: np.ndarray | float,
    anchor_weight: np.ndarray | float | None = None,
    *,
    region_mask: np.ndarray | None = None,
    max_step_m: float = 0.0,
    force_numpy: bool = False,
) -> np.ndarray:
    """Apply region-masked Wendland-C2 probabilistic-union pointmap 3D deltas with L2 clamping."""
    v = np.ascontiguousarray(verts, dtype=np.float32)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise ValueError(f"verts must have shape (N, 3) with N > 0, got {v.shape}")
    n_verts = len(v)

    ap = np.ascontiguousarray(anchor_pos, dtype=np.float32).reshape(-1, 3)
    ad = np.ascontiguousarray(anchor_delta, dtype=np.float32).reshape(-1, 3)
    n_anchors = len(ap)
    if len(ad) != n_anchors:
        raise ValueError(f"anchor_delta rows ({len(ad)}) != anchor_pos rows ({n_anchors})")
    if n_anchors == 0:
        return v.copy()

    if np.ndim(anchor_radius) == 0:
        ar = np.full((n_anchors,), float(anchor_radius), dtype=np.float32)
    else:
        ar = np.ascontiguousarray(anchor_radius, dtype=np.float32).ravel()
    if ar.size != n_anchors or not (np.all(np.isfinite(ar)) and np.all(ar > 0.0)):
        raise ValueError("anchor_radius must be finite positive values matching n_anchors")

    if anchor_weight is None:
        aw = np.ones((n_anchors,), dtype=np.float32)
    elif np.ndim(anchor_weight) == 0:
        aw = np.full((n_anchors,), float(anchor_weight), dtype=np.float32)
    else:
        aw = np.ascontiguousarray(anchor_weight, dtype=np.float32).ravel()
    if aw.size != n_anchors or not (np.all(np.isfinite(aw)) and np.all(aw >= 0.0)):
        raise ValueError("anchor_weight must be finite non-negative values matching n_anchors")

    rm: np.ndarray | None = None
    if region_mask is not None:
        rm = np.ascontiguousarray(region_mask, dtype=np.float32).ravel()
        if rm.size != n_verts:
            raise ValueError(f"region_mask length ({rm.size}) != n_verts ({n_verts})")

    cap = float(max_step_m)
    if not np.isfinite(cap) or cap < 0.0:
        raise ValueError(f"max_step_m must be finite and >= 0, got {max_step_m}")

    if not force_numpy:
        fn = _get_rust_fn("cb_pointmap_sculpt_step_f32")
        if fn is not None:
            out = np.empty_like(v)
            rm_ptr = rm.ctypes.data_as(_F32_P) if rm is not None else _F32_P()
            rc = int(
                fn(
                    v.ctypes.data_as(_F32_P),
                    n_verts,
                    ap.ctypes.data_as(_F32_P),
                    ad.ctypes.data_as(_F32_P),
                    ar.ctypes.data_as(_F32_P),
                    aw.ctypes.data_as(_F32_P),
                    n_anchors,
                    rm_ptr,
                    ctypes.c_float(cap),
                    out.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_pointmap_sculpt_step_f32 failed with status {rc}")
            return out

    # Pure-NumPy fallback (chunked over vertices to bound peak memory on 50k+ meshes)
    v64 = v.astype(np.float64, copy=False)
    ap64 = ap.astype(np.float64, copy=False)
    ad64 = ad.astype(np.float64, copy=False)
    ar64 = ar.astype(np.float64, copy=False)
    aw64 = aw.astype(np.float64, copy=False)
    aw_cap = np.minimum(aw64, 1.0)
    m64 = (
        np.clip(np.where(np.isfinite(rm), rm, 0.0), 0.0, 1.0).astype(np.float64)
        if rm is not None
        else np.ones((n_verts,), dtype=np.float64)
    )

    out64 = v64.copy()
    chunk_size = max(256, min(4096, max(1, 2_000_000 // max(n_anchors, 1))))
    for start in range(0, n_verts, chunk_size):
        end = min(n_verts, start + chunk_size)
        vc = v64[start:end]  # (B, 3)
        mc = m64[start:end]  # (B,)
        active = mc > 1e-8
        if not np.any(active):
            continue
        va = vc[active]
        diff = va[:, None, :] - ap64[None, :, :]  # (Ba, A, 3)
        dist = np.linalg.norm(diff, axis=2)  # (Ba, A)
        q = dist / ar64[None, :]
        inside = (q < 1.0) & (aw64[None, :] > 0.0)
        t = np.where(inside, 1.0 - q, 0.0)
        phi = np.where(inside, (t * t) * (t * t) * (4.0 * q + 1.0), 0.0)
        w = phi * aw64[None, :]
        w = np.where(w > 1e-12, w, 0.0)
        den = np.sum(w, axis=1)  # (Ba,)
        num = w @ ad64  # (Ba, 3)

        p_eff = np.clip(phi * aw_cap[None, :], 0.0, 1.0)
        p_eff = np.where(w > 1e-12, p_eff, 0.0)
        comp_prod = np.prod(1.0 - p_eff, axis=1)
        blend = (1.0 - comp_prod) * mc[active]

        disp = np.zeros_like(va)
        has = den > 1e-12
        if np.any(has):
            disp[has] = num[has] * (blend[has] / den[has])[:, None]

        if cap > 0.0:
            norms = np.linalg.norm(disp, axis=1)
            over = norms > cap
            if np.any(over):
                disp[over] *= (cap / norms[over])[:, None]

        block = vc.copy()
        block[active] = va + disp
        out64[start:end] = block

    return out64.astype(np.float32)
