//! Phase 3 native kernels: surface-barycentric eye/lash/tearline/blink attachment solver,
//! dynamic 3-region expression wrinkle normal/roughness blender, ActorMIXER weighted morph
//! accumulation, and 5-cycle pointmap sculpt displacement kernel.
//!
//! Pure Rust `std` only (zero external crates, zero C dependencies).
//! All exported C ABI entrypoints validate pointers, dimensions, and indices
//! without panicking and return `0` on success or a negative error code:
//! - `-1`: required pointer is null
//! - `-2`: invalid / zero dimension
//! - `-3`: out-of-bounds triangle or vertex index
//! - `-4`: invalid numeric parameter (non-finite, negative weight/step, non-positive radius, inverted bounds)

use std::slice;
use std::thread;

const ERR_NULL_PTR: i32 = -1;
const ERR_INVALID_DIM: i32 = -2;
const ERR_INVALID_INDEX: i32 = -3;
const ERR_INVALID_PARAM: i32 = -4;

fn worker_count(work_items: usize, min_per_thread: usize) -> usize {
    if work_items < min_per_thread.saturating_mul(2) {
        return 1;
    }
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let max_useful = (work_items / min_per_thread.max(1)).max(1);
    avail.min(max_useful).max(1)
}

#[inline]
fn sub3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3_f64(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn scale3_f64(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn normalize3_f32(v: [f32; 3]) -> [f32; 3] {
    let x = if v[0].is_finite() { v[0] } else { 0.0 };
    let y = if v[1].is_finite() { v[1] } else { 0.0 };
    let z = if v[2].is_finite() { v[2] } else { 1.0 };
    let len = (x * x + y * y + z * z).sqrt();
    if len > 1e-6 {
        [x / len, y / len, z / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn rnm_blend_step_f32(base: [f32; 3], detail: [f32; 3], alpha: f32) -> [f32; 3] {
    let a = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let b = normalize3_f32(base);
    if a <= 1e-6 {
        return b;
    }
    let d = normalize3_f32(detail);
    let tx = b[0];
    let ty = b[1];
    let tz = b[2] + 1.0;
    let ux = -d[0];
    let uy = -d[1];
    let uz = d[2];
    let dot = tx * ux + ty * uy + tz * uz;
    let inv_tz = 1.0 / tz.max(1e-5);
    let rnm = normalize3_f32([
        tx * (dot * inv_tz) - ux,
        ty * (dot * inv_tz) - uy,
        tz * (dot * inv_tz) - uz,
    ]);
    normalize3_f32([
        b[0] * (1.0 - a) + rnm[0] * a,
        b[1] * (1.0 - a) + rnm[1] * a,
        b[2] * (1.0 - a) + rnm[2] * a,
    ])
}

/// Evaluate `n_attach` attachment vertices bound to host mesh triangles via barycentric
/// coordinates plus local `(tangent_u, tangent_v, normal_offset)` offsets in each host
/// triangle's right-handed orthonormal frame `(e1, e2, n)`.
///
/// Frame definition:
/// - `e1 = normalize(v1 - v0)`
/// - `n  = normalize(cross(v1 - v0, v2 - v0))`
/// - `e2 = normalize(cross(n, e1))`
/// - `p  = b0*v0 + b1*v1 + b2*v2 + off_u*e1 + off_v*e2 + (off_n * pull_scale)*n`
#[no_mangle]
pub extern "C" fn cb_eval_bary_attach_f32(
    host_verts: *const f32,
    n_host: usize,
    host_faces: *const u32,
    n_faces: usize,
    tri_indices: *const u32,
    bary: *const f32,
    local_offsets: *const f32,
    n_attach: usize,
    pull_scale: f32,
    out_verts: *mut f32,
) -> i32 {
    if n_host == 0 || n_faces == 0 || n_attach == 0 {
        return ERR_INVALID_DIM;
    }
    if host_verts.is_null()
        || host_faces.is_null()
        || tri_indices.is_null()
        || bary.is_null()
        || local_offsets.is_null()
        || out_verts.is_null()
    {
        return ERR_NULL_PTR;
    }
    if !pull_scale.is_finite() {
        return ERR_INVALID_PARAM;
    }

    let Some(n_host_3) = n_host.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(n_faces_3) = n_faces.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(n_attach_3) = n_attach.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };

    // SAFETY: Caller guarantees buffers match stated lengths; non-null validated above.
    let host_v = unsafe { slice::from_raw_parts(host_verts, n_host_3) };
    let host_f = unsafe { slice::from_raw_parts(host_faces, n_faces_3) };
    let tri_idx = unsafe { slice::from_raw_parts(tri_indices, n_attach) };
    let bary_s = unsafe { slice::from_raw_parts(bary, n_attach_3) };
    let off_s = unsafe { slice::from_raw_parts(local_offsets, n_attach_3) };
    let out_s = unsafe { slice::from_raw_parts_mut(out_verts, n_attach_3) };

    // Up-front index validation so parallel evaluation is guaranteed panic-free.
    for &fi_u32 in tri_idx {
        let fi = fi_u32 as usize;
        if fi >= n_faces {
            return ERR_INVALID_INDEX;
        }
        let f_off = fi * 3;
        let i0 = host_f[f_off] as usize;
        let i1 = host_f[f_off + 1] as usize;
        let i2 = host_f[f_off + 2] as usize;
        if i0 >= n_host || i1 >= n_host || i2 >= n_host {
            return ERR_INVALID_INDEX;
        }
    }

    let pull = pull_scale as f64;

    let eval_chunk = |a_start: usize, out_chunk: &mut [f32]| {
        let count = out_chunk.len() / 3;
        for local_a in 0..count {
            let a = a_start + local_a;
            let fi = tri_idx[a] as usize;
            let f_off = fi * 3;
            let i0 = (host_f[f_off] as usize) * 3;
            let i1 = (host_f[f_off + 1] as usize) * 3;
            let i2 = (host_f[f_off + 2] as usize) * 3;

            let v0 = [host_v[i0] as f64, host_v[i0 + 1] as f64, host_v[i0 + 2] as f64];
            let v1 = [host_v[i1] as f64, host_v[i1 + 1] as f64, host_v[i1 + 2] as f64];
            let v2 = [host_v[i2] as f64, host_v[i2 + 1] as f64, host_v[i2 + 2] as f64];

            let e1_raw = sub3_f64(v1, v0);
            let e2_raw = sub3_f64(v2, v0);
            let e1_len = len3_f64(e1_raw);
            let e1 = if e1_len > 1e-12 {
                scale3_f64(e1_raw, 1.0 / e1_len)
            } else {
                [1.0, 0.0, 0.0]
            };

            let n_raw = cross3_f64(e1_raw, e2_raw);
            let n_len = len3_f64(n_raw);
            let n = if n_len > 1e-12 {
                scale3_f64(n_raw, 1.0 / n_len)
            } else {
                let ref_v = if e1[2].abs() < 0.9 {
                    [0.0, 0.0, 1.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let c = cross3_f64(e1, ref_v);
                let cl = len3_f64(c);
                if cl > 1e-12 {
                    scale3_f64(c, 1.0 / cl)
                } else {
                    [0.0, 0.0, 1.0]
                }
            };

            let e2_orth = cross3_f64(n, e1);
            let e2_len = len3_f64(e2_orth);
            let e2 = if e2_len > 1e-12 {
                scale3_f64(e2_orth, 1.0 / e2_len)
            } else {
                [0.0, 1.0, 0.0]
            };

            let a3 = a * 3;
            let b0 = bary_s[a3] as f64;
            let b1 = bary_s[a3 + 1] as f64;
            let b2 = bary_s[a3 + 2] as f64;

            let off_u = off_s[a3] as f64;
            let off_v = off_s[a3 + 1] as f64;
            let off_n = (off_s[a3 + 2] as f64) * pull;

            let px = b0 * v0[0] + b1 * v1[0] + b2 * v2[0] + off_u * e1[0] + off_v * e2[0] + off_n * n[0];
            let py = b0 * v0[1] + b1 * v1[1] + b2 * v2[1] + off_u * e1[1] + off_v * e2[1] + off_n * n[1];
            let pz = b0 * v0[2] + b1 * v1[2] + b2 * v2[2] + off_u * e1[2] + off_v * e2[2] + off_n * n[2];

            let o_off = local_a * 3;
            out_chunk[o_off] = px as f32;
            out_chunk[o_off + 1] = py as f32;
            out_chunk[o_off + 2] = pz as f32;
        }
    };

    let threads = worker_count(n_attach, 512);
    if threads == 1 {
        eval_chunk(0, out_s);
    } else {
        let items_per = (n_attach + threads - 1) / threads;
        let floats_per = items_per * 3;
        thread::scope(|s| {
            for (t_idx, chunk) in out_s.chunks_mut(floats_per).enumerate() {
                let start = t_idx * items_per;
                s.spawn(move || eval_chunk(start, chunk));
            }
        });
    }

    0
}

/// Dynamic 3-region expression wrinkle normal (RNM) + roughness compositor.
///
/// `region_masks [n_px * 3]` encodes `(R, G, B)` anatomical region weights for
/// `(wrinkle_n_1, wrinkle_n_2, wrinkle_n_3)`.
#[no_mangle]
pub extern "C" fn cb_blend_wrinkle_maps_f32(
    base_n: *const f32,
    base_rgh: *const f32,
    wrinkle_n_1: *const f32,
    wrinkle_n_2: *const f32,
    wrinkle_n_3: *const f32,
    region_masks: *const f32,
    weights_3: *const f32,
    rgh_delta_3: *const f32,
    n_px: usize,
    out_n: *mut f32,
    out_rgh: *mut f32,
) -> i32 {
    if n_px == 0 {
        return ERR_INVALID_DIM;
    }
    if base_n.is_null()
        || base_rgh.is_null()
        || wrinkle_n_1.is_null()
        || wrinkle_n_2.is_null()
        || wrinkle_n_3.is_null()
        || region_masks.is_null()
        || weights_3.is_null()
        || rgh_delta_3.is_null()
        || out_n.is_null()
        || out_rgh.is_null()
    {
        return ERR_NULL_PTR;
    }

    let Some(n_px_3) = n_px.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };

    // SAFETY: Caller guarantees buffers match stated lengths; non-null validated above.
    let base_ns = unsafe { slice::from_raw_parts(base_n, n_px_3) };
    let base_rs = unsafe { slice::from_raw_parts(base_rgh, n_px) };
    let w1_ns = unsafe { slice::from_raw_parts(wrinkle_n_1, n_px_3) };
    let w2_ns = unsafe { slice::from_raw_parts(wrinkle_n_2, n_px_3) };
    let w3_ns = unsafe { slice::from_raw_parts(wrinkle_n_3, n_px_3) };
    let masks_s = unsafe { slice::from_raw_parts(region_masks, n_px_3) };
    let w3_s = unsafe { slice::from_raw_parts(weights_3, 3) };
    let rd3_s = unsafe { slice::from_raw_parts(rgh_delta_3, 3) };
    let out_ns = unsafe { slice::from_raw_parts_mut(out_n, n_px_3) };
    let out_rs = unsafe { slice::from_raw_parts_mut(out_rgh, n_px) };

    for &v in w3_s {
        if !v.is_finite() || v < 0.0 {
            return ERR_INVALID_PARAM;
        }
    }
    for &v in rd3_s {
        if !v.is_finite() {
            return ERR_INVALID_PARAM;
        }
    }

    let wg = [w3_s[0], w3_s[1], w3_s[2]];
    let rd = [rd3_s[0], rd3_s[1], rd3_s[2]];

    let eval_chunk = |px_start: usize, n_chunk: &mut [f32], r_chunk: &mut [f32]| {
        let count = r_chunk.len();
        for local_i in 0..count {
            let idx = px_start + local_i;
            let o3 = idx * 3;
            let l3 = local_i * 3;

            let m0 = if masks_s[o3].is_finite() { masks_s[o3].clamp(0.0, 1.0) } else { 0.0 };
            let m1 = if masks_s[o3 + 1].is_finite() { masks_s[o3 + 1].clamp(0.0, 1.0) } else { 0.0 };
            let m2 = if masks_s[o3 + 2].is_finite() { masks_s[o3 + 2].clamp(0.0, 1.0) } else { 0.0 };

            let a0 = (m0 * wg[0]).clamp(0.0, 1.0);
            let a1 = (m1 * wg[1]).clamp(0.0, 1.0);
            let a2 = (m2 * wg[2]).clamp(0.0, 1.0);

            let mut cur = normalize3_f32([base_ns[o3], base_ns[o3 + 1], base_ns[o3 + 2]]);
            if a0 > 1e-6 {
                cur = rnm_blend_step_f32(cur, [w1_ns[o3], w1_ns[o3 + 1], w1_ns[o3 + 2]], a0);
            }
            if a1 > 1e-6 {
                cur = rnm_blend_step_f32(cur, [w2_ns[o3], w2_ns[o3 + 1], w2_ns[o3 + 2]], a1);
            }
            if a2 > 1e-6 {
                cur = rnm_blend_step_f32(cur, [w3_ns[o3], w3_ns[o3 + 1], w3_ns[o3 + 2]], a2);
            }

            n_chunk[l3] = cur[0];
            n_chunk[l3 + 1] = cur[1];
            n_chunk[l3 + 2] = cur[2];

            let br = if base_rs[idx].is_finite() { base_rs[idx] } else { 0.5 };
            r_chunk[local_i] = (br + a0 * rd[0] + a1 * rd[1] + a2 * rd[2]).clamp(0.0, 1.0);
        }
    };

    let threads = worker_count(n_px, 4096);
    if threads == 1 {
        eval_chunk(0, out_ns, out_rs);
    } else {
        let items_per = (n_px + threads - 1) / threads;
        let n_floats_per = items_per * 3;
        thread::scope(|s| {
            for (t_idx, (nc, rc)) in out_ns
                .chunks_mut(n_floats_per)
                .zip(out_rs.chunks_mut(items_per))
                .enumerate()
            {
                let start = t_idx * items_per;
                s.spawn(move || eval_chunk(start, nc, rc));
            }
        });
    }

    0
}

/// Multi-preset ActorMIXER weighted morph accumulation with optional normalization and per-morph clamping.
///
/// `preset_weights` is row-major `[n_presets * n_morphs]`.
/// `min_bounds` and `max_bounds` are optional (nullable) `[n_morphs]` arrays.
#[no_mangle]
pub extern "C" fn cb_mixer_blend_morphs_f32(
    preset_weights: *const f32,
    preset_mix_weights: *const f32,
    n_presets: usize,
    n_morphs: usize,
    min_bounds: *const f32,
    max_bounds: *const f32,
    normalize_sum: u32,
    out_morph_weights: *mut f32,
) -> i32 {
    if n_presets == 0 || n_morphs == 0 {
        return ERR_INVALID_DIM;
    }
    if preset_weights.is_null() || preset_mix_weights.is_null() || out_morph_weights.is_null() {
        return ERR_NULL_PTR;
    }

    let Some(total_mat) = n_presets.checked_mul(n_morphs) else {
        return ERR_INVALID_DIM;
    };

    // SAFETY: Caller guarantees buffer lengths; non-null validated above.
    let mat_s = unsafe { slice::from_raw_parts(preset_weights, total_mat) };
    let mix_s = unsafe { slice::from_raw_parts(preset_mix_weights, n_presets) };
    let min_s: Option<&[f32]> = if min_bounds.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(min_bounds, n_morphs) })
    };
    let max_s: Option<&[f32]> = if max_bounds.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(max_bounds, n_morphs) })
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out_morph_weights, n_morphs) };

    for &w in mix_s {
        if !w.is_finite() {
            return ERR_INVALID_PARAM;
        }
    }
    if let (Some(lo), Some(hi)) = (min_s, max_s) {
        for m in 0..n_morphs {
            if !lo[m].is_finite() || !hi[m].is_finite() || lo[m] > hi[m] {
                return ERR_INVALID_PARAM;
            }
        }
    } else if let Some(lo) = min_s {
        for &v in lo {
            if !v.is_finite() {
                return ERR_INVALID_PARAM;
            }
        }
    } else if let Some(hi) = max_s {
        for &v in hi {
            if !v.is_finite() {
                return ERR_INVALID_PARAM;
            }
        }
    }

    let norm_scale: f64 = if normalize_sum != 0 {
        let sum_w: f64 = mix_s.iter().map(|&w| w as f64).sum();
        if sum_w.abs() > 1e-8 {
            1.0 / sum_w
        } else {
            let sum_abs: f64 = mix_s.iter().map(|&w| (w as f64).abs()).sum();
            if sum_abs > 1e-8 {
                1.0 / sum_abs
            } else {
                0.0
            }
        }
    } else {
        1.0
    };

    let eff_mix: Vec<f64> = mix_s.iter().map(|&w| (w as f64) * norm_scale).collect();

    for m in 0..n_morphs {
        let mut acc = 0.0_f64;
        for p in 0..n_presets {
            let w_p = eff_mix[p];
            if w_p == 0.0 {
                continue;
            }
            let val = mat_s[p * n_morphs + m];
            if val.is_finite() {
                acc += w_p * (val as f64);
            }
        }
        let mut out_val = acc as f32;
        if let Some(lo) = min_s {
            if out_val < lo[m] {
                out_val = lo[m];
            }
        }
        if let Some(hi) = max_s {
            if out_val > hi[m] {
                out_val = hi[m];
            }
        }
        out_s[m] = out_val;
    }

    0
}

/// Fast multi-core region-masked 3D displacement kernel from `n_anchors` render-to-reference
/// pointmap 3D deltas using probabilistic-union Shepard Wendland-C2 weights (zero overshoot
/// when dense anchors overlap, exact interpolation at isolated anchors, C2 smooth support).
///
/// `region_mask` may be null (treated as 1.0 everywhere). `max_step_m == 0.0` disables L2 clamping.
#[no_mangle]
pub extern "C" fn cb_pointmap_sculpt_step_f32(
    verts: *const f32,
    n_verts: usize,
    anchor_pos: *const f32,
    anchor_delta: *const f32,
    anchor_radius: *const f32,
    anchor_weight: *const f32,
    n_anchors: usize,
    region_mask: *const f32,
    max_step_m: f32,
    out_verts: *mut f32,
) -> i32 {
    if n_verts == 0 {
        return ERR_INVALID_DIM;
    }
    if verts.is_null() || out_verts.is_null() {
        return ERR_NULL_PTR;
    }
    if !max_step_m.is_finite() || max_step_m < 0.0 {
        return ERR_INVALID_PARAM;
    }
    if n_anchors > 0
        && (anchor_pos.is_null()
            || anchor_delta.is_null()
            || anchor_radius.is_null()
            || anchor_weight.is_null())
    {
        return ERR_NULL_PTR;
    }

    let Some(n_verts_3) = n_verts.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(n_anchors_3) = n_anchors.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };

    // SAFETY: Caller guarantees buffers match stated lengths; non-null validated above.
    let verts_s = unsafe { slice::from_raw_parts(verts, n_verts_3) };
    let out_s = unsafe { slice::from_raw_parts_mut(out_verts, n_verts_3) };

    if n_anchors == 0 {
        out_s.copy_from_slice(verts_s);
        return 0;
    }

    let pos_s = unsafe { slice::from_raw_parts(anchor_pos, n_anchors_3) };
    let dlt_s = unsafe { slice::from_raw_parts(anchor_delta, n_anchors_3) };
    let rad_s = unsafe { slice::from_raw_parts(anchor_radius, n_anchors) };
    let wt_s = unsafe { slice::from_raw_parts(anchor_weight, n_anchors) };
    let mask_s: Option<&[f32]> = if region_mask.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(region_mask, n_verts) })
    };

    for j in 0..n_anchors {
        if !rad_s[j].is_finite() || rad_s[j] <= 0.0 {
            return ERR_INVALID_PARAM;
        }
        if !wt_s[j].is_finite() || wt_s[j] < 0.0 {
            return ERR_INVALID_PARAM;
        }
    }

    // Precompute squared radii and inverse radii for tight inner loops.
    let mut inv_rad = Vec::with_capacity(n_anchors);
    let mut rad_sq = Vec::with_capacity(n_anchors);
    for j in 0..n_anchors {
        let r = rad_s[j] as f64;
        inv_rad.push(1.0 / r);
        rad_sq.push(r * r);
    }

    let cap_m = max_step_m as f64;
    let cap_sq = cap_m * cap_m;

    let eval_chunk = |v_start: usize, out_chunk: &mut [f32]| {
        let count = out_chunk.len() / 3;
        for local_i in 0..count {
            let vi = v_start + local_i;
            let v3 = vi * 3;
            let o3 = local_i * 3;

            let vx = verts_s[v3] as f64;
            let vy = verts_s[v3 + 1] as f64;
            let vz = verts_s[v3 + 2] as f64;

            let m_scale = match mask_s {
                Some(ms) => {
                    let mv = ms[vi];
                    if mv.is_finite() {
                        (mv as f64).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                }
                None => 1.0,
            };

            if m_scale <= 1e-8 {
                out_chunk[o3] = vx as f32;
                out_chunk[o3 + 1] = vy as f32;
                out_chunk[o3 + 2] = vz as f32;
                continue;
            }

            let mut num_x = 0.0_f64;
            let mut num_y = 0.0_f64;
            let mut num_z = 0.0_f64;
            let mut den = 0.0_f64;
            let mut comp_prod = 1.0_f64;

            for j in 0..n_anchors {
                let aw = wt_s[j] as f64;
                if aw <= 0.0 {
                    continue;
                }
                let j3 = j * 3;
                let dx = vx - (pos_s[j3] as f64);
                let dy = vy - (pos_s[j3 + 1] as f64);
                let dz = vz - (pos_s[j3 + 2] as f64);
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 >= rad_sq[j] {
                    continue;
                }
                let q = d2.sqrt() * inv_rad[j];
                let t = 1.0 - q;
                let t2 = t * t;
                // Wendland C2 kernel: (1 - q)^4 * (4q + 1)
                let phi = t2 * t2 * (4.0 * q + 1.0);
                let w = aw * phi;
                if w <= 1e-12 {
                    continue;
                }
                num_x += w * (dlt_s[j3] as f64);
                num_y += w * (dlt_s[j3 + 1] as f64);
                num_z += w * (dlt_s[j3 + 2] as f64);
                den += w;

                let p_eff = (aw.min(1.0) * phi).clamp(0.0, 1.0);
                comp_prod *= 1.0 - p_eff;
            }

            let (mut ux, mut uy, mut uz) = if den > 1e-12 {
                let blend = (1.0 - comp_prod) * m_scale;
                let inv_den = blend / den;
                (num_x * inv_den, num_y * inv_den, num_z * inv_den)
            } else {
                (0.0, 0.0, 0.0)
            };

            if cap_m > 0.0 {
                let norm2 = ux * ux + uy * uy + uz * uz;
                if norm2 > cap_sq {
                    let s = cap_m / norm2.sqrt();
                    ux *= s;
                    uy *= s;
                    uz *= s;
                }
            }

            out_chunk[o3] = (vx + ux) as f32;
            out_chunk[o3 + 1] = (vy + uy) as f32;
            out_chunk[o3 + 2] = (vz + uz) as f32;
        }
    };

    let threads = worker_count(n_verts, 256);
    if threads == 1 {
        eval_chunk(0, out_s);
    } else {
        let items_per = (n_verts + threads - 1) / threads;
        let floats_per = items_per * 3;
        let inv_rad_ref = &inv_rad;
        let rad_sq_ref = &rad_sq;
        let _ = (inv_rad_ref, rad_sq_ref);
        thread::scope(|s| {
            for (t_idx, chunk) in out_s.chunks_mut(floats_per).enumerate() {
                let start = t_idx * items_per;
                s.spawn(move || eval_chunk(start, chunk));
            }
        });
    }

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bary_attach_exact_and_rotation_invariant() {
        // Right triangle in XY plane, normal = +Z
        let host_v: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let host_f: [u32; 3] = [0, 1, 2];
        let tri_idx: [u32; 2] = [0, 0];
        let bary: [f32; 6] = [0.5, 0.25, 0.25, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        let offs: [f32; 6] = [0.01, -0.02, 0.005, 0.0, 0.0, 0.01];
        let mut out = [0.0_f32; 6];

        let rc = cb_eval_bary_attach_f32(
            host_v.as_ptr(),
            3,
            host_f.as_ptr(),
            1,
            tri_idx.as_ptr(),
            bary.as_ptr(),
            offs.as_ptr(),
            2,
            1.0,
            out.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        // Point 0: (0.25, 0.25, 0) + (0.01, -0.02, 0.005) = (0.26, 0.23, 0.005)
        assert!((out[0] - 0.26).abs() < 1e-6);
        assert!((out[1] - 0.23).abs() < 1e-6);
        assert!((out[2] - 0.005).abs() < 1e-6);

        // Rotate host triangle 90 deg around X -> (x, y, z) -> (x, -z, y), normal becomes -Y
        let host_rot: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let mut out_rot = [0.0_f32; 6];
        let rc2 = cb_eval_bary_attach_f32(
            host_rot.as_ptr(),
            3,
            host_f.as_ptr(),
            1,
            tri_idx.as_ptr(),
            bary.as_ptr(),
            offs.as_ptr(),
            2,
            2.0,
            out_rot.as_mut_ptr(),
        );
        assert_eq!(rc2, 0);
        // e1=(1,0,0), n=cross((1,0,0),(0,0,1))=(0,-1,0), e2=cross((0,-1,0),(1,0,0))=(0,0,1)
        // Point 0: (0.25, 0, 0.25) + 0.01*(1,0,0) - 0.02*(0,0,1) + (0.005*2)*(0,-1,0)
        //        = (0.26, -0.01, 0.23)
        assert!((out_rot[0] - 0.26).abs() < 1e-6);
        assert!((out_rot[1] - (-0.01)).abs() < 1e-6);
        assert!((out_rot[2] - 0.23).abs() < 1e-6);

        // Bad triangle index -> ERR_INVALID_INDEX
        let bad_tri: [u32; 1] = [5];
        let rc_bad = cb_eval_bary_attach_f32(
            host_v.as_ptr(),
            3,
            host_f.as_ptr(),
            1,
            bad_tri.as_ptr(),
            bary.as_ptr(),
            offs.as_ptr(),
            1,
            1.0,
            out.as_mut_ptr(),
        );
        assert_eq!(rc_bad, ERR_INVALID_INDEX);
    }

    #[test]
    fn blend_wrinkle_maps_selects_regions_and_preserves_unit_normals() {
        let n_px = 3;
        let base_n: [f32; 9] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let base_rgh: [f32; 3] = [0.5, 0.5, 0.5];
        let w1: [f32; 9] = [0.4, 0.0, 0.9165151, 0.4, 0.0, 0.9165151, 0.4, 0.0, 0.9165151];
        let w2: [f32; 9] = [0.0, 0.5, 0.8660254, 0.0, 0.5, 0.8660254, 0.0, 0.5, 0.8660254];
        let w3: [f32; 9] = [-0.3, 0.3, 0.9055385, -0.3, 0.3, 0.9055385, -0.3, 0.3, 0.9055385];
        // Pixel 0 = R only, Pixel 1 = G only, Pixel 2 = B only
        let masks: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let weights: [f32; 3] = [1.0, 0.0, 0.8];
        let rgh_d: [f32; 3] = [-0.1, -0.05, 0.15];
        let mut out_n = [0.0_f32; 9];
        let mut out_r = [0.0_f32; 3];

        let rc = cb_blend_wrinkle_maps_f32(
            base_n.as_ptr(),
            base_rgh.as_ptr(),
            w1.as_ptr(),
            w2.as_ptr(),
            w3.as_ptr(),
            masks.as_ptr(),
            weights.as_ptr(),
            rgh_d.as_ptr(),
            n_px,
            out_n.as_mut_ptr(),
            out_r.as_mut_ptr(),
        );
        assert_eq!(rc, 0);

        // Pixel 0 activates w1 (+X normal tilt, -0.1 roughness)
        assert!(out_n[0] > 0.35);
        assert!((out_r[0] - 0.4).abs() < 1e-6);
        // Pixel 1 has weight 0 -> unchanged base normal & roughness
        assert!((out_n[3]).abs() < 1e-6);
        assert!((out_n[4]).abs() < 1e-6);
        assert!((out_n[5] - 1.0).abs() < 1e-6);
        assert!((out_r[1] - 0.5).abs() < 1e-6);
        // Pixel 2 activates w3 at 0.8 (-X, +Y tilt, +0.12 roughness)
        assert!(out_n[6] < -0.15 && out_n[7] > 0.15);
        assert!((out_r[2] - 0.62).abs() < 1e-5);

        // Every output normal is unit length
        for i in 0..n_px {
            let l = (out_n[i * 3].powi(2) + out_n[i * 3 + 1].powi(2) + out_n[i * 3 + 2].powi(2)).sqrt();
            assert!((l - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn mixer_blend_morphs_normalizes_and_clamps() {
        // 2 presets x 3 morphs
        let presets: [f32; 6] = [1.0, -0.8, 0.2, 0.0, 0.8, 1.5];
        let mix: [f32; 2] = [3.0, 1.0]; // normalized => [0.75, 0.25]
        let min_b: [f32; 3] = [-0.5, -0.5, 0.0];
        let max_b: [f32; 3] = [0.6, 0.5, 0.5];
        let mut out = [0.0_f32; 3];

        let rc = cb_mixer_blend_morphs_f32(
            presets.as_ptr(),
            mix.as_ptr(),
            2,
            3,
            min_b.as_ptr(),
            max_b.as_ptr(),
            1,
            out.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        // Raw: [0.75, -0.4, 0.525] -> clamped: [0.6, -0.4, 0.5]
        assert!((out[0] - 0.6).abs() < 1e-6);
        assert!((out[1] - (-0.4)).abs() < 1e-6);
        assert!((out[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn pointmap_sculpt_step_no_overshoot_and_clamps_mask() {
        // 3 vertices: v0 at anchor, v1 far away, v2 at anchor but masked out
        let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // Two overlapping identical anchors at origin requesting +0.01 in X
        let a_pos: [f32; 6] = [0.0, 0.0, 0.0, 0.001, 0.0, 0.0];
        let a_dlt: [f32; 6] = [0.01, 0.0, 0.0, 0.01, 0.0, 0.0];
        let a_rad: [f32; 2] = [0.05, 0.05];
        let a_wt: [f32; 2] = [1.0, 1.0];
        let mask: [f32; 3] = [1.0, 1.0, 0.0];
        let mut out = [0.0_f32; 9];

        let rc = cb_pointmap_sculpt_step_f32(
            verts.as_ptr(),
            3,
            a_pos.as_ptr(),
            a_dlt.as_ptr(),
            a_rad.as_ptr(),
            a_wt.as_ptr(),
            2,
            mask.as_ptr(),
            0.006, // L2 clamp at 6 mm
            out.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        // v0 wants +0.01 (no 2x overshoot), clamped to 0.006
        assert!((out[0] - 0.006).abs() < 1e-6);
        assert!(out[1].abs() < 1e-6 && out[2].abs() < 1e-6);
        // v1 outside radius -> untouched
        assert!((out[3] - 1.0).abs() < 1e-6);
        // v2 masked to 0 -> untouched
        assert!(out[6].abs() < 1e-6);

        // Without clamp (max_step_m = 0.0): v0 moves exactly +0.01 (NOT +0.02!)
        let rc2 = cb_pointmap_sculpt_step_f32(
            verts.as_ptr(),
            3,
            a_pos.as_ptr(),
            a_dlt.as_ptr(),
            a_rad.as_ptr(),
            a_wt.as_ptr(),
            2,
            mask.as_ptr(),
            0.0,
            out.as_mut_ptr(),
        );
        assert_eq!(rc2, 0);
        assert!((out[0] - 0.01).abs() < 1e-6);
    }

    #[test]
    fn invalid_inputs_return_negative_error_codes() {
        let mut out = [0.0_f32; 3];
        assert_eq!(
            cb_mixer_blend_morphs_f32(
                std::ptr::null(),
                std::ptr::null(),
                1,
                1,
                std::ptr::null(),
                std::ptr::null(),
                0,
                out.as_mut_ptr(),
            ),
            ERR_NULL_PTR
        );
        let v = [0.0_f32; 3];
        let r = [-0.01_f32];
        let w = [1.0_f32];
        assert_eq!(
            cb_pointmap_sculpt_step_f32(
                v.as_ptr(),
                1,
                v.as_ptr(),
                v.as_ptr(),
                r.as_ptr(),
                w.as_ptr(),
                1,
                std::ptr::null(),
                0.01,
                out.as_mut_ptr(),
            ),
            ERR_INVALID_PARAM
        );
    }
}
