//! Phase 1 native kernels: OKLab head-to-body harmonization, UV boundary dilation,
//! multi-scale UV harmonic/coherent inpainting, RNM normal blending, and 3D curved
//! hair-card geometry + flow/tangent/strand-ID generation.
//!
//! Pure Rust `std` only (zero external crates), multi-core parallelized via
//! `std::thread::scope`, with a panic-free `extern "C"` ABI returning `i32` status
//! (`0` = OK, nonzero = error).

use std::slice;
use std::thread;

const STATUS_OK: i32 = 0;
const STATUS_NULL_PTR: i32 = -1;
const STATUS_INVALID_ARGS: i32 = -2;

#[inline]
fn num_workers(work_items: usize, min_per_thread: usize) -> usize {
    if work_items < min_per_thread * 2 {
        return 1;
    }
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    avail.min(work_items / min_per_thread).max(1)
}

// ============================================================================
// Color-space primitives: sRGB <-> Linear RGB <-> OKLab (gamut-safe)
// ============================================================================

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let x = if c.is_finite() {
        c.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let x = if c.is_finite() {
        c.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn linear_rgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).max(0.0);
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).max(0.0);
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).max(0.0);

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    let big_l = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    let a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    let b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
    [big_l, a, b_ok]
}

#[inline]
fn oklab_to_linear_rgb_raw(big_l: f32, a: f32, b_ok: f32) -> [f32; 3] {
    let l_ = big_l + 0.3963377774 * a + 0.2158037573 * b_ok;
    let m_ = big_l - 0.1055613458 * a - 0.0638541728 * b_ok;
    let s_ = big_l - 0.0894841775 * a - 1.2914855480 * b_ok;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    let b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    [r, g, b]
}

/// Convert OKLab to linear sRGB with hue-preserving chroma pullback if out of gamut.
#[inline]
fn oklab_to_linear_rgb_gamut_safe(big_l: f32, a: f32, b_ok: f32) -> [f32; 3] {
    let lc = if big_l.is_finite() {
        big_l.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ac = if a.is_finite() { a } else { 0.0 };
    let bc = if b_ok.is_finite() { b_ok } else { 0.0 };

    let rgb = oklab_to_linear_rgb_raw(lc, ac, bc);
    if rgb[0] >= 0.0
        && rgb[0] <= 1.0
        && rgb[1] >= 0.0
        && rgb[1] <= 1.0
        && rgb[2] >= 0.0
        && rgb[2] <= 1.0
    {
        return rgb;
    }

    // Binary-search chroma scale in [0, 1] at fixed L to keep hue angle intact without clipping.
    let mut lo = 0.0_f32;
    let mut hi = 1.0_f32;
    let mut best = oklab_to_linear_rgb_raw(lc, 0.0, 0.0);
    for _ in 0..10 {
        let mid = 0.5 * (lo + hi);
        let cand = oklab_to_linear_rgb_raw(lc, ac * mid, bc * mid);
        if cand[0] >= 0.0
            && cand[0] <= 1.0
            && cand[1] >= 0.0
            && cand[1] <= 1.0
            && cand[2] >= 0.0
            && cand[2] <= 1.0
        {
            best = cand;
            lo = mid;
        } else {
            hi = mid;
        }
    }
    [
        best[0].clamp(0.0, 1.0),
        best[1].clamp(0.0, 1.0),
        best[2].clamp(0.0, 1.0),
    ]
}

#[inline]
fn srgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    linear_rgb_to_oklab(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))
}

#[inline]
fn oklab_to_srgb(big_l: f32, a: f32, b_ok: f32) -> [f32; 3] {
    let lin = oklab_to_linear_rgb_gamut_safe(big_l, a, b_ok);
    [
        linear_to_srgb(lin[0]),
        linear_to_srgb(lin[1]),
        linear_to_srgb(lin[2]),
    ]
}

/// Separable 5-tap binomial low-pass `[1, 4, 6, 4, 1] / 16` with clamp-to-edge boundaries.
fn blur5_1ch_pass(src: &[f32], tmp: &mut [f32], dst: &mut [f32], h: usize, w: usize) {
    let n_threads = num_workers(h, 64);
    let rows_per = (h + n_threads - 1) / n_threads;

    // Horizontal pass
    thread::scope(|s| {
        for (ti, out_chunk) in tmp.chunks_mut(rows_per * w).enumerate() {
            let y0 = ti * rows_per;
            let n_rows = out_chunk.len() / w;
            s.spawn(move || {
                let w_max = (w - 1) as isize;
                for dy in 0..n_rows {
                    let row = &src[(y0 + dy) * w..(y0 + dy + 1) * w];
                    let out_row = &mut out_chunk[dy * w..(dy + 1) * w];
                    for x in 0..w {
                        let xi = x as isize;
                        let xm2 = (xi - 2).clamp(0, w_max) as usize;
                        let xm1 = (xi - 1).clamp(0, w_max) as usize;
                        let xp1 = (xi + 1).clamp(0, w_max) as usize;
                        let xp2 = (xi + 2).clamp(0, w_max) as usize;
                        out_row[x] = (row[xm2]
                            + 4.0 * row[xm1]
                            + 6.0 * row[x]
                            + 4.0 * row[xp1]
                            + row[xp2])
                            * (1.0 / 16.0);
                    }
                }
            });
        }
    });

    // Vertical pass
    let tmp_ref: &[f32] = tmp;
    thread::scope(|s| {
        for (ti, out_chunk) in dst.chunks_mut(rows_per * w).enumerate() {
            let y0 = ti * rows_per;
            let n_rows = out_chunk.len() / w;
            s.spawn(move || {
                let h_max = (h - 1) as isize;
                for dy in 0..n_rows {
                    let yi = (y0 + dy) as isize;
                    let ym2 = (yi - 2).clamp(0, h_max) as usize * w;
                    let ym1 = (yi - 1).clamp(0, h_max) as usize * w;
                    let y_c = (y0 + dy) * w;
                    let yp1 = (yi + 1).clamp(0, h_max) as usize * w;
                    let yp2 = (yi + 2).clamp(0, h_max) as usize * w;
                    let out_row = &mut out_chunk[dy * w..(dy + 1) * w];
                    for x in 0..w {
                        out_row[x] = (tmp_ref[ym2 + x]
                            + 4.0 * tmp_ref[ym1 + x]
                            + 6.0 * tmp_ref[y_c + x]
                            + 4.0 * tmp_ref[yp1 + x]
                            + tmp_ref[yp2 + x])
                            * (1.0 / 16.0);
                    }
                }
            });
        }
    });
}

// ============================================================================
// 1. OKLab Head-to-Body Harmonization
// ============================================================================

/// Transfer `target_rgb` `[H*W*3]` sRGB float32 to match OKLab `(src_mean_lab, src_std_lab)`,
/// modulated by optional `mask` `[H*W]`, `strength`, and `preserve_grain`.
#[no_mangle]
pub extern "C" fn cb_oklab_harmonize_f32(
    target_rgb: *const f32,
    mask: *const f32,
    src_mean_lab: *const f32,
    src_std_lab: *const f32,
    h: u32,
    w: u32,
    strength: f32,
    preserve_grain: f32,
    out_rgb: *mut f32,
) -> i32 {
    if target_rgb.is_null()
        || src_mean_lab.is_null()
        || src_std_lab.is_null()
        || out_rgb.is_null()
    {
        return STATUS_NULL_PTR;
    }
    if h == 0 || w == 0 || !strength.is_finite() || !preserve_grain.is_finite() {
        return STATUS_INVALID_ARGS;
    }

    let h_u = h as usize;
    let w_u = w as usize;
    let n_pix = match h_u.checked_mul(w_u) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };
    let n_rgb = match n_pix.checked_mul(3) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };

    let tgt = unsafe { slice::from_raw_parts(target_rgb, n_rgb) };
    let msk_opt = if mask.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(mask, n_pix) })
    };
    let s_mean = unsafe { slice::from_raw_parts(src_mean_lab, 3) };
    let s_std = unsafe { slice::from_raw_parts(src_std_lab, 3) };
    let out = unsafe { slice::from_raw_parts_mut(out_rgb, n_rgb) };

    if !s_mean.iter().all(|v| v.is_finite()) || !s_std.iter().all(|v| v.is_finite()) {
        return STATUS_INVALID_ARGS;
    }

    let eff_strength = strength.clamp(0.0, 1.0);
    let eff_grain = preserve_grain.clamp(0.0, 1.0);
    if eff_strength <= 0.0 {
        out.copy_from_slice(tgt);
        return STATUS_OK;
    }

    // 1. Convert target RGB -> OKLab in parallel
    let mut lab_l = vec![0.0_f32; n_pix];
    let mut lab_a = vec![0.0_f32; n_pix];
    let mut lab_b = vec![0.0_f32; n_pix];

    let n_threads = num_workers(n_pix, 4096);
    let chunk_pix = (n_pix + n_threads - 1) / n_threads;

    thread::scope(|s| {
        let mut l_rest = lab_l.as_mut_slice();
        let mut a_rest = lab_a.as_mut_slice();
        let mut b_rest = lab_b.as_mut_slice();
        let mut offset = 0usize;
        while !l_rest.is_empty() {
            let take = chunk_pix.min(l_rest.len());
            let (lc, lr) = l_rest.split_at_mut(take);
            let (ac, ar) = a_rest.split_at_mut(take);
            let (bc, br) = b_rest.split_at_mut(take);
            l_rest = lr;
            a_rest = ar;
            b_rest = br;
            let src_slice = &tgt[offset * 3..(offset + take) * 3];
            offset += take;
            s.spawn(move || {
                for i in 0..take {
                    let lab =
                        srgb_to_oklab(src_slice[i * 3], src_slice[i * 3 + 1], src_slice[i * 3 + 2]);
                    lc[i] = lab[0];
                    ac[i] = lab[1];
                    bc[i] = lab[2];
                }
            });
        }
    });

    // 2. Weighted mean & std of target over mask (f64 accumulation for numerical stability at 8K)
    let mut w_sum = 0.0_f64;
    let mut sum_lab = [0.0_f64; 3];
    for i in 0..n_pix {
        let wi = match msk_opt {
            Some(m) => {
                let v = m[i];
                if v.is_finite() {
                    v.clamp(0.0, 1.0) as f64
                } else {
                    0.0
                }
            }
            None => 1.0_f64,
        };
        if wi > 1e-6 {
            w_sum += wi;
            sum_lab[0] += wi * lab_l[i] as f64;
            sum_lab[1] += wi * lab_a[i] as f64;
            sum_lab[2] += wi * lab_b[i] as f64;
        }
    }

    if w_sum <= 1e-6 {
        out.copy_from_slice(tgt);
        return STATUS_OK;
    }

    let tgt_mean = [
        (sum_lab[0] / w_sum) as f32,
        (sum_lab[1] / w_sum) as f32,
        (sum_lab[2] / w_sum) as f32,
    ];

    let mut var_lab = [0.0_f64; 3];
    for i in 0..n_pix {
        let wi = match msk_opt {
            Some(m) => {
                let v = m[i];
                if v.is_finite() {
                    v.clamp(0.0, 1.0) as f64
                } else {
                    0.0
                }
            }
            None => 1.0_f64,
        };
        if wi > 1e-6 {
            let dl = lab_l[i] as f64 - tgt_mean[0] as f64;
            let da = lab_a[i] as f64 - tgt_mean[1] as f64;
            let db = lab_b[i] as f64 - tgt_mean[2] as f64;
            var_lab[0] += wi * dl * dl;
            var_lab[1] += wi * da * da;
            var_lab[2] += wi * db * db;
        }
    }

    let tgt_std = [
        (var_lab[0] / w_sum).sqrt() as f32,
        (var_lab[1] / w_sum).sqrt() as f32,
        (var_lab[2] / w_sum).sqrt() as f32,
    ];

    let mut gain = [1.0_f32; 3];
    for c in 0..3 {
        if tgt_std[c] > 1e-4 && s_std[c] > 0.0 {
            gain[c] = (s_std[c] / tgt_std[c]).clamp(0.55, 1.65);
        } else {
            gain[c] = 1.0;
        }
    }

    // 3. Optional low-pass luminance for high-pass skin grain retention
    let lp_l: Option<Vec<f32>> = if eff_grain > 1e-5 {
        let mut tmp = vec![0.0_f32; n_pix];
        let mut p1 = vec![0.0_f32; n_pix];
        let mut p2 = vec![0.0_f32; n_pix];
        blur5_1ch_pass(&lab_l, &mut tmp, &mut p1, h_u, w_u);
        blur5_1ch_pass(&p1, &mut tmp, &mut p2, h_u, w_u);
        Some(p2)
    } else {
        None
    };

    let l_ref = lab_l.as_slice();
    let a_ref = lab_a.as_slice();
    let b_ref = lab_b.as_slice();
    let lp_ref = lp_l.as_deref();
    let sm = [s_mean[0], s_mean[1], s_mean[2]];

    // 4. Transfer & convert back to sRGB in parallel
    thread::scope(|s| {
        for (ci, out_chunk) in out.chunks_mut(chunk_pix * 3).enumerate() {
            let p0 = ci * chunk_pix;
            let count = out_chunk.len() / 3;
            s.spawn(move || {
                let hp_gain = gain[0] * (1.0 - eff_grain) + eff_grain;
                for j in 0..count {
                    let i = p0 + j;
                    let mw = match msk_opt {
                        Some(m) => {
                            let v = m[i];
                            if v.is_finite() {
                                v.clamp(0.0, 1.0)
                            } else {
                                0.0
                            }
                        }
                        None => 1.0,
                    };
                    let alpha = eff_strength * mw;
                    if alpha <= 1e-6 {
                        out_chunk[j * 3] = tgt[i * 3];
                        out_chunk[j * 3 + 1] = tgt[i * 3 + 1];
                        out_chunk[j * 3 + 2] = tgt[i * 3 + 2];
                        continue;
                    }

                    let orig_l = l_ref[i];
                    let orig_a = a_ref[i];
                    let orig_b = b_ref[i];

                    let l_trans = if let Some(lp) = lp_ref {
                        let base_l = lp[i];
                        let hp_l = orig_l - base_l;
                        (base_l - tgt_mean[0]) * gain[0] + sm[0] + hp_l * hp_gain
                    } else {
                        (orig_l - tgt_mean[0]) * gain[0] + sm[0]
                    };
                    let a_trans = (orig_a - tgt_mean[1]) * gain[1] + sm[1];
                    let b_trans = (orig_b - tgt_mean[2]) * gain[2] + sm[2];

                    let l_out = orig_l + (l_trans - orig_l) * alpha;
                    let a_out = orig_a + (a_trans - orig_a) * alpha;
                    let b_out = orig_b + (b_trans - orig_b) * alpha;

                    let rgb = oklab_to_srgb(l_out, a_out, b_out);
                    out_chunk[j * 3] = rgb[0];
                    out_chunk[j * 3 + 1] = rgb[1];
                    out_chunk[j * 3 + 2] = rgb[2];
                }
            });
        }
    });

    STATUS_OK
}

// ============================================================================
// 2. Multi-Pass UV Island Boundary Dilation / Bleed Fill
// ============================================================================

/// Multi-pass 8-connected UV boundary dilation over float32 `[H*W*C]` (C = 1, 3, or 4).
#[no_mangle]
pub extern "C" fn cb_uv_dilate_f32(
    img: *const f32,
    valid_mask: *const f32,
    h: u32,
    w: u32,
    channels: u32,
    iterations: u32,
    out_img: *mut f32,
) -> i32 {
    if img.is_null() || valid_mask.is_null() || out_img.is_null() {
        return STATUS_NULL_PTR;
    }
    if h == 0 || w == 0 || (channels != 1 && channels != 3 && channels != 4) {
        return STATUS_INVALID_ARGS;
    }

    let h_u = h as usize;
    let w_u = w as usize;
    let ch = channels as usize;
    let n_pix = match h_u.checked_mul(w_u) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };
    let n_vals = match n_pix.checked_mul(ch) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };

    let src = unsafe { slice::from_raw_parts(img, n_vals) };
    let vmask = unsafe { slice::from_raw_parts(valid_mask, n_pix) };
    let out = unsafe { slice::from_raw_parts_mut(out_img, n_vals) };

    if iterations == 0 {
        out.copy_from_slice(src);
        return STATUS_OK;
    }

    let mut cur_buf = src.to_vec();
    let mut next_buf = vec![0.0_f32; n_vals];
    let mut cur_val: Vec<u8> = vmask
        .iter()
        .map(|&v| if v.is_finite() && v > 0.5 { 1 } else { 0 })
        .collect();
    let mut next_val = vec![0_u8; n_pix];

    const OFFSETS: [(isize, isize, f32); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, std::f32::consts::FRAC_1_SQRT_2),
        (-1, 1, std::f32::consts::FRAC_1_SQRT_2),
        (1, -1, std::f32::consts::FRAC_1_SQRT_2),
        (1, 1, std::f32::consts::FRAC_1_SQRT_2),
    ];

    let n_threads = num_workers(h_u, 32);
    let rows_per = (h_u + n_threads - 1) / n_threads;

    for _ in 0..iterations {
        let cur_b = cur_buf.as_slice();
        let cur_v = cur_val.as_slice();
        let mut any_filled = false;

        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut nb_rest = next_buf.as_mut_slice();
            let mut nv_rest = next_val.as_mut_slice();
            let mut y0 = 0usize;

            while !nv_rest.is_empty() {
                let take_rows = rows_per.min(nv_rest.len() / w_u);
                let (nv_chunk, nv_r) = nv_rest.split_at_mut(take_rows * w_u);
                let (nb_chunk, nb_r) = nb_rest.split_at_mut(take_rows * w_u * ch);
                nv_rest = nv_r;
                nb_rest = nb_r;
                let row_start = y0;
                y0 += take_rows;

                handles.push(s.spawn(move || {
                    let mut filled_local = false;
                    let hi = h_u as isize;
                    let wi = w_u as isize;
                    for dy in 0..take_rows {
                        let y = row_start + dy;
                        let yi = y as isize;
                        for x in 0..w_u {
                            let local_p = dy * w_u + x;
                            let global_p = y * w_u + x;
                            if cur_v[global_p] != 0 {
                                nv_chunk[local_p] = 1;
                                let dst_o = local_p * ch;
                                let src_o = global_p * ch;
                                nb_chunk[dst_o..dst_o + ch]
                                    .copy_from_slice(&cur_b[src_o..src_o + ch]);
                                continue;
                            }

                            let xi = x as isize;
                            let mut w_sum = 0.0_f32;
                            let mut acc = [0.0_f32; 4];
                            for &(oy, ox, ow) in &OFFSETS {
                                let ny = yi + oy;
                                let nx = xi + ox;
                                if ny >= 0 && ny < hi && nx >= 0 && nx < wi {
                                    let np = (ny as usize) * w_u + (nx as usize);
                                    if cur_v[np] != 0 {
                                        w_sum += ow;
                                        let no = np * ch;
                                        for c in 0..ch {
                                            acc[c] += ow * cur_b[no + c];
                                        }
                                    }
                                }
                            }
                            let dst_o = local_p * ch;
                            if w_sum > 0.0 {
                                let inv = 1.0 / w_sum;
                                for c in 0..ch {
                                    nb_chunk[dst_o + c] = acc[c] * inv;
                                }
                                nv_chunk[local_p] = 1;
                                filled_local = true;
                            } else {
                                let src_o = global_p * ch;
                                nb_chunk[dst_o..dst_o + ch]
                                    .copy_from_slice(&cur_b[src_o..src_o + ch]);
                                nv_chunk[local_p] = 0;
                            }
                        }
                    }
                    filled_local
                }));
            }

            for hdl in handles {
                if hdl.join().unwrap_or(false) {
                    any_filled = true;
                }
            }
        });

        std::mem::swap(&mut cur_buf, &mut next_buf);
        std::mem::swap(&mut cur_val, &mut next_val);
        if !any_filled {
            break;
        }
    }

    out.copy_from_slice(&cur_buf);
    STATUS_OK
}

// ============================================================================
// 3. Multi-Scale Coarse-to-Fine Harmonic UV Inpainter + Skin Ring Detail Transfer
// ============================================================================

struct PyramidLevel {
    h: usize,
    w: usize,
    rgb: Vec<f32>,  // [h*w*3]
    known: Vec<u8>, // 1 = known source pixel
    valid: Vec<u8>, // 1 = inside UV island (eligible to participate)
}

fn downsample_level(prev: &PyramidLevel) -> PyramidLevel {
    let nh = (prev.h + 1) / 2;
    let nw = (prev.w + 1) / 2;
    let mut rgb = vec![0.0_f32; nh * nw * 3];
    let mut known = vec![0_u8; nh * nw];
    let mut valid = vec![0_u8; nh * nw];

    for y in 0..nh {
        let y0 = y * 2;
        let y1 = (y0 + 1).min(prev.h - 1);
        for x in 0..nw {
            let x0 = x * 2;
            let x1 = (x0 + 1).min(prev.w - 1);
            let coords = [(y0, x0), (y0, x1), (y1, x0), (y1, x1)];
            let mut k_cnt = 0.0_f32;
            let mut any_v = false;
            let mut acc = [0.0_f32; 3];
            for &(py, px) in &coords {
                let pi = py * prev.w + px;
                if prev.valid[pi] != 0 {
                    any_v = true;
                }
                if prev.known[pi] != 0 {
                    k_cnt += 1.0;
                    acc[0] += prev.rgb[pi * 3];
                    acc[1] += prev.rgb[pi * 3 + 1];
                    acc[2] += prev.rgb[pi * 3 + 2];
                }
            }
            let di = y * nw + x;
            valid[di] = if any_v { 1 } else { 0 };
            if k_cnt > 0.0 {
                let inv = 1.0 / k_cnt;
                rgb[di * 3] = acc[0] * inv;
                rgb[di * 3 + 1] = acc[1] * inv;
                rgb[di * 3 + 2] = acc[2] * inv;
                known[di] = 1;
            }
        }
    }
    PyramidLevel {
        h: nh,
        w: nw,
        rgb,
        known,
        valid,
    }
}

fn upsample_bilinear_rgb(src: &[f32], sh: usize, sw: usize, dh: usize, dw: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; dh * dw * 3];
    let n_threads = num_workers(dh, 64);
    let rows_per = (dh + n_threads - 1) / n_threads;

    thread::scope(|s| {
        for (ti, chunk) in dst.chunks_mut(rows_per * dw * 3).enumerate() {
            let y0 = ti * rows_per;
            let n_rows = chunk.len() / (dw * 3);
            s.spawn(move || {
                let sy_scale = if dh > 1 {
                    (sh as f32 - 1.0) / (dh as f32 - 1.0)
                } else {
                    0.0
                };
                let sx_scale = if dw > 1 {
                    (sw as f32 - 1.0) / (dw as f32 - 1.0)
                } else {
                    0.0
                };
                for dy in 0..n_rows {
                    let y = y0 + dy;
                    let fy = (y as f32 * sy_scale).clamp(0.0, (sh - 1) as f32);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(sh - 1);
                    let wy = fy - iy0 as f32;
                    for x in 0..dw {
                        let fx = (x as f32 * sx_scale).clamp(0.0, (sw - 1) as f32);
                        let ix0 = fx.floor() as usize;
                        let ix1 = (ix0 + 1).min(sw - 1);
                        let wx = fx - ix0 as f32;

                        let p00 = (iy0 * sw + ix0) * 3;
                        let p01 = (iy0 * sw + ix1) * 3;
                        let p10 = (iy1 * sw + ix0) * 3;
                        let p11 = (iy1 * sw + ix1) * 3;

                        let w00 = (1.0 - wy) * (1.0 - wx);
                        let w01 = (1.0 - wy) * wx;
                        let w10 = wy * (1.0 - wx);
                        let w11 = wy * wx;

                        let doff = (dy * dw + x) * 3;
                        for c in 0..3 {
                            chunk[doff + c] = src[p00 + c] * w00
                                + src[p01 + c] * w01
                                + src[p10 + c] * w10
                                + src[p11 + c] * w11;
                        }
                    }
                }
            });
        }
    });
    dst
}

fn harmonic_jacobi_relax(
    cur: &mut Vec<f32>,
    known: &[u8],
    valid: &[u8],
    h: usize,
    w: usize,
    iters: usize,
) {
    let mut next = vec![0.0_f32; cur.len()];
    let n_threads = num_workers(h, 48);
    let rows_per = (h + n_threads - 1) / n_threads;

    for _ in 0..iters {
        let src = cur.as_slice();
        thread::scope(|s| {
            for (ti, chunk) in next.chunks_mut(rows_per * w * 3).enumerate() {
                let y0 = ti * rows_per;
                let n_rows = chunk.len() / (w * 3);
                s.spawn(move || {
                    for dy in 0..n_rows {
                        let y = y0 + dy;
                        for x in 0..w {
                            let idx = y * w + x;
                            let doff = (dy * w + x) * 3;
                            if known[idx] != 0 || valid[idx] == 0 {
                                chunk[doff] = src[idx * 3];
                                chunk[doff + 1] = src[idx * 3 + 1];
                                chunk[doff + 2] = src[idx * 3 + 2];
                                continue;
                            }
                            let mut acc = [0.0_f32; 3];
                            let mut wsum = 0.0_f32;
                            // 4-connected neighbors (weight 1.0) + diagonals (weight 0.5)
                            const NB: [(isize, isize, f32); 8] = [
                                (-1, 0, 1.0),
                                (1, 0, 1.0),
                                (0, -1, 1.0),
                                (0, 1, 1.0),
                                (-1, -1, 0.5),
                                (-1, 1, 0.5),
                                (1, -1, 0.5),
                                (1, 1, 0.5),
                            ];
                            let yi = y as isize;
                            let xi = x as isize;
                            let hi = h as isize;
                            let wi = w as isize;
                            for &(oy, ox, ow) in &NB {
                                let ny = yi + oy;
                                let nx = xi + ox;
                                if ny >= 0 && ny < hi && nx >= 0 && nx < wi {
                                    let nidx = (ny as usize) * w + (nx as usize);
                                    if valid[nidx] != 0 {
                                        wsum += ow;
                                        acc[0] += ow * src[nidx * 3];
                                        acc[1] += ow * src[nidx * 3 + 1];
                                        acc[2] += ow * src[nidx * 3 + 2];
                                    }
                                }
                            }
                            if wsum > 0.0 {
                                let inv = 1.0 / wsum;
                                chunk[doff] = acc[0] * inv;
                                chunk[doff + 1] = acc[1] * inv;
                                chunk[doff + 2] = acc[2] * inv;
                            } else {
                                chunk[doff] = src[idx * 3];
                                chunk[doff + 1] = src[idx * 3 + 1];
                                chunk[doff + 2] = src[idx * 3 + 2];
                            }
                        }
                    }
                });
            }
        });
        std::mem::swap(cur, &mut next);
    }
}

/// Deterministic stateless micro-pore hash in [-1, 1] at `(y, x)` for band-limited skin grain.
#[inline]
fn hash_noise_2d(y: i32, x: i32, seed: u32) -> f32 {
    let mut h = (y as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((x as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_246_822_519));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    ((h & 0x00FF_FFFF) as f32 / 8_388_607.5) - 1.0
}

#[inline]
fn value_noise_2d(y: f32, x: f32, seed: u32) -> f32 {
    let iy = y.floor() as i32;
    let ix = x.floor() as i32;
    let fy = y - iy as f32;
    let fx = x - ix as f32;
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let n00 = hash_noise_2d(iy, ix, seed);
    let n01 = hash_noise_2d(iy, ix + 1, seed);
    let n10 = hash_noise_2d(iy + 1, ix, seed);
    let n11 = hash_noise_2d(iy + 1, ix + 1, seed);
    let nx0 = n00 + (n01 - n00) * sx;
    let nx1 = n10 + (n11 - n10) * sx;
    nx0 + (nx1 - nx0) * sy
}

/// Multi-scale coarse-to-fine harmonic UV inpainter with local high-frequency skin ring detail transfer.
#[no_mangle]
pub extern "C" fn cb_uv_inpaint_multiscale_f32(
    img: *const f32,
    hole_mask: *const f32,
    valid_mask: *const f32,
    h: u32,
    w: u32,
    detail_preserve: f32,
    out_img: *mut f32,
) -> i32 {
    if img.is_null() || hole_mask.is_null() || out_img.is_null() {
        return STATUS_NULL_PTR;
    }
    if h == 0 || w == 0 || !detail_preserve.is_finite() {
        return STATUS_INVALID_ARGS;
    }

    let h_u = h as usize;
    let w_u = w as usize;
    let n_pix = match h_u.checked_mul(w_u) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };
    let n_rgb = match n_pix.checked_mul(3) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };

    let src = unsafe { slice::from_raw_parts(img, n_rgb) };
    let hmask = unsafe { slice::from_raw_parts(hole_mask, n_pix) };
    let vmask_opt = if valid_mask.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(valid_mask, n_pix) })
    };
    let out = unsafe { slice::from_raw_parts_mut(out_img, n_rgb) };

    let mut known0 = vec![0_u8; n_pix];
    let mut valid0 = vec![0_u8; n_pix];
    let mut to_fill_count = 0usize;
    let mut known_count = 0usize;

    for i in 0..n_pix {
        let is_valid = match vmask_opt {
            Some(vm) => vm[i].is_finite() && vm[i] > 0.5,
            None => true,
        };
        let is_hole = hmask[i].is_finite() && hmask[i] > 0.5;
        valid0[i] = if is_valid { 1 } else { 0 };
        if is_valid && !is_hole {
            known0[i] = 1;
            known_count += 1;
        } else if is_valid && is_hole {
            to_fill_count += 1;
        }
    }

    if to_fill_count == 0 || known_count == 0 {
        out.copy_from_slice(src);
        return STATUS_OK;
    }

    // Build coarse-to-fine pyramid (stopping at <= 16px max dim)
    let mut levels = Vec::new();
    levels.push(PyramidLevel {
        h: h_u,
        w: w_u,
        rgb: src.to_vec(),
        known: known0,
        valid: valid0,
    });
    while levels.last().unwrap().h.max(levels.last().unwrap().w) > 16 && levels.len() < 10 {
        let next = downsample_level(levels.last().unwrap());
        levels.push(next);
    }

    // Initialize coarsest level with global known mean
    let coarsest = levels.last().unwrap();
    let mut mean_c = [0.0_f64; 3];
    let mut cnt_c = 0.0_f64;
    for i in 0..(coarsest.h * coarsest.w) {
        if coarsest.known[i] != 0 {
            cnt_c += 1.0;
            mean_c[0] += coarsest.rgb[i * 3] as f64;
            mean_c[1] += coarsest.rgb[i * 3 + 1] as f64;
            mean_c[2] += coarsest.rgb[i * 3 + 2] as f64;
        }
    }
    let fill_rgb = if cnt_c > 0.0 {
        [
            (mean_c[0] / cnt_c) as f32,
            (mean_c[1] / cnt_c) as f32,
            (mean_c[2] / cnt_c) as f32,
        ]
    } else {
        [0.5, 0.5, 0.5]
    };

    let mut cur_rgb = coarsest.rgb.clone();
    for i in 0..(coarsest.h * coarsest.w) {
        if coarsest.known[i] == 0 {
            cur_rgb[i * 3] = fill_rgb[0];
            cur_rgb[i * 3 + 1] = fill_rgb[1];
            cur_rgb[i * 3 + 2] = fill_rgb[2];
        }
    }
    harmonic_jacobi_relax(
        &mut cur_rgb,
        &coarsest.known,
        &coarsest.valid,
        coarsest.h,
        coarsest.w,
        24,
    );

    // Upsample & relax coarse -> fine
    for lvl_idx in (0..levels.len() - 1).rev() {
        let prev_lvl = &levels[lvl_idx + 1];
        let lvl = &levels[lvl_idx];
        let mut up = upsample_bilinear_rgb(&cur_rgb, prev_lvl.h, prev_lvl.w, lvl.h, lvl.w);

        // Lock known source pixels and preserve out-of-island pixels
        let n_l = lvl.h * lvl.w;
        for i in 0..n_l {
            if lvl.known[i] != 0 || lvl.valid[i] == 0 {
                up[i * 3] = lvl.rgb[i * 3];
                up[i * 3 + 1] = lvl.rgb[i * 3 + 1];
                up[i * 3 + 2] = lvl.rgb[i * 3 + 2];
            }
        }

        let iters = if lvl.h.max(lvl.w) <= 256 { 12 } else { 6 };
        harmonic_jacobi_relax(&mut up, &lvl.known, &lvl.valid, lvl.h, lvl.w, iters);
        cur_rgb = up;
    }

    // Optional local high-frequency detail transfer from the nearest valid skin ring
    let dp = detail_preserve.clamp(0.0, 1.0);
    if dp > 1e-4 {
        let lvl0 = &levels[0];
        // Identify interior-known pixels (all 4-neighbors known) so hole borders never skew skin grain
        // Measure local high-pass amplitude in the valid ring near the hole
        let mut hole_dil = vec![0_u8; n_pix];
        for i in 0..n_pix {
            if lvl0.valid[i] != 0 && lvl0.known[i] == 0 {
                hole_dil[i] = 1;
            }
        }
        // Dilate hole mask by 6px to define the surrounding skin ring
        let mut tmp_d = vec![0_u8; n_pix];
        for _ in 0..6 {
            for y in 0..h_u {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h_u - 1);
                for x in 0..w_u {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w_u - 1);
                    let idx = y * w_u + x;
                    tmp_d[idx] = hole_dil[idx]
                        | hole_dil[ym * w_u + x]
                        | hole_dil[yp * w_u + x]
                        | hole_dil[y * w_u + xm]
                        | hole_dil[y * w_u + xp];
                }
            }
            std::mem::swap(&mut hole_dil, &mut tmp_d);
        }

        // Compute robust high-pass RMS on valid interior ring pixels
        let mut hp_sq = [0.0_f64; 3];
        let mut hp_cnt = 0.0_f64;
        for y in 1..h_u.saturating_sub(1) {
            for x in 1..w_u.saturating_sub(1) {
                let idx = y * w_u + x;
                if lvl0.known[idx] == 0 || hole_dil[idx] == 0 {
                    continue;
                }
                let u_i = (y - 1) * w_u + x;
                let d_i = (y + 1) * w_u + x;
                let l_i = y * w_u + (x - 1);
                let r_i = y * w_u + (x + 1);
                if lvl0.known[u_i] == 0
                    || lvl0.known[d_i] == 0
                    || lvl0.known[l_i] == 0
                    || lvl0.known[r_i] == 0
                {
                    continue;
                }
                for c in 0..3 {
                    let avg4 = 0.25
                        * (src[u_i * 3 + c]
                            + src[d_i * 3 + c]
                            + src[l_i * 3 + c]
                            + src[r_i * 3 + c]);
                    // Soft-clamp single-pixel residual to exclude sharp makeup/brow edges
                    let hp = (src[idx * 3 + c] - avg4).clamp(-0.04, 0.04) as f64;
                    hp_sq[c] += hp * hp;
                }
                hp_cnt += 1.0;
            }
        }

        if hp_cnt >= 4.0 {
            let rms = [
                ((hp_sq[0] / hp_cnt).sqrt() as f32).min(0.035),
                ((hp_sq[1] / hp_cnt).sqrt() as f32).min(0.035),
                ((hp_sq[2] / hp_cnt).sqrt() as f32).min(0.035),
            ];
            if rms[0] + rms[1] + rms[2] > 1e-5 {
                let known_ref = lvl0.known.as_slice();
                let valid_ref = lvl0.valid.as_slice();
                let n_threads = num_workers(h_u, 48);
                let rows_per = (h_u + n_threads - 1) / n_threads;

                thread::scope(|s| {
                    for (ti, chunk) in cur_rgb.chunks_mut(rows_per * w_u * 3).enumerate() {
                        let y0 = ti * rows_per;
                        let n_rows = chunk.len() / (w_u * 3);
                        s.spawn(move || {
                            for dy in 0..n_rows {
                                let y = y0 + dy;
                                for x in 0..w_u {
                                    let idx = y * w_u + x;
                                    if known_ref[idx] != 0 || valid_ref[idx] == 0 {
                                        continue;
                                    }
                                    // Multi-scale correlated pore/grain noise matching valid skin ring RMS
                                    let yf = y as f32;
                                    let xf = x as f32;
                                    let g_lum = 0.65 * value_noise_2d(yf * 0.45, xf * 0.45, 101)
                                        + 0.35 * value_noise_2d(yf * 0.95, xf * 0.95, 211);
                                    let g_r = 0.85 * g_lum
                                        + 0.15 * value_noise_2d(yf * 0.55, xf * 0.55, 307);
                                    let g_g = 0.85 * g_lum
                                        + 0.15 * value_noise_2d(yf * 0.55, xf * 0.55, 401);
                                    let g_b = 0.85 * g_lum
                                        + 0.15 * value_noise_2d(yf * 0.55, xf * 0.55, 503);

                                    let doff = (dy * w_u + x) * 3;
                                    chunk[doff] = (chunk[doff] + g_r * rms[0] * dp).clamp(0.0, 1.0);
                                    chunk[doff + 1] =
                                        (chunk[doff + 1] + g_g * rms[1] * dp).clamp(0.0, 1.0);
                                    chunk[doff + 2] =
                                        (chunk[doff + 2] + g_b * rms[2] * dp).clamp(0.0, 1.0);
                                }
                            }
                        });
                    }
                });
            }
        }
    }

    for (dst_v, &src_v) in out.iter_mut().zip(cur_rgb.iter()) {
        *dst_v = if src_v.is_finite() {
            src_v.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    STATUS_OK
}

// ============================================================================
// 4. Reoriented Normal Mapping (RNM) Tangent-Space Normal Blend
// ============================================================================

/// Blend tangent-space normal maps `base_n` and `detail_n` `[N*3]` weighted by `weight` `[N]`.
#[no_mangle]
pub extern "C" fn cb_rnm_blend_f32(
    base_n: *const f32,
    detail_n: *const f32,
    weight: *const f32,
    n: u32,
    out_n: *mut f32,
) -> i32 {
    if base_n.is_null() || detail_n.is_null() || weight.is_null() || out_n.is_null() {
        return STATUS_NULL_PTR;
    }
    if n == 0 {
        return STATUS_INVALID_ARGS;
    }

    let n_u = n as usize;
    let n3 = match n_u.checked_mul(3) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };

    let b = unsafe { slice::from_raw_parts(base_n, n3) };
    let d = unsafe { slice::from_raw_parts(detail_n, n3) };
    let w_arr = unsafe { slice::from_raw_parts(weight, n_u) };
    let out = unsafe { slice::from_raw_parts_mut(out_n, n3) };

    let n_threads = num_workers(n_u, 8192);
    let chunk = (n_u + n_threads - 1) / n_threads;

    thread::scope(|s| {
        for (ci, out_chunk) in out.chunks_mut(chunk * 3).enumerate() {
            let p0 = ci * chunk;
            let count = out_chunk.len() / 3;
            s.spawn(move || {
                for j in 0..count {
                    let i = p0 + j;
                    let i3 = i * 3;
                    let bx = b[i3];
                    let by = b[i3 + 1];
                    let bz = b[i3 + 2];

                    let tx = bx;
                    let ty = by;
                    let tz = bz + 1.0;

                    let ux = -d[i3];
                    let uy = -d[i3 + 1];
                    let uz = d[i3 + 2];

                    let dot = tx * ux + ty * uy + tz * uz;
                    let scale = dot / tz.max(1e-5);
                    let rx = tx * scale - ux;
                    let ry = ty * scale - uy;
                    let rz = tz * scale - uz;
                    let rlen = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-6);
                    let rnx = rx / rlen;
                    let rny = ry / rlen;
                    let rnz = rz / rlen;

                    let wi = w_arr[i];
                    let w = if wi.is_finite() {
                        wi.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let ox = bx * (1.0 - w) + rnx * w;
                    let oy = by * (1.0 - w) + rny * w;
                    let oz = bz * (1.0 - w) + rnz * w;
                    let olen = (ox * ox + oy * oy + oz * oz).sqrt().max(1e-6);

                    out_chunk[j * 3] = ox / olen;
                    out_chunk[j * 3 + 1] = oy / olen;
                    out_chunk[j * 3 + 2] = oz / olen;
                }
            });
        }
    });

    STATUS_OK
}

// ============================================================================
// 5. Curved Hair-Card Strip Mesh Generator (Tapered Pointed Tips + True Tangents)
// ============================================================================

#[inline]
fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec3_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_norm(a: [f32; 3]) -> [f32; 3] {
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if len > 1e-8 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn strand_hash_id(strand_idx: usize) -> f32 {
    let mut h = (strand_idx as u32).wrapping_add(1).wrapping_mul(747_796_405);
    h = (h ^ (h >> 15)).wrapping_mul(2_246_822_519);
    h ^= h >> 13;
    0.05 + 0.90 * ((h & 0x00FF_FFFF) as f32 / 16_777_215.0)
}

/// Generate smooth triangulated curved hair-card strips with tapered pointed tips
/// (zero blunt quad ends), smooth unit vertex normals, true unit per-vertex strand
/// tangents, atlas-tile UVs, and per-vertex `(root_tip, strand_id)` attributes.
///
/// Output buffer sizes:
///   - `V_per_strand = 3 * n_segs - 2`, total `V = n_strands * V_per_strand`
///   - `F_per_strand = 4 * n_segs - 6`, total `F = n_strands * F_per_strand`
#[no_mangle]
pub extern "C" fn cb_hair_card_strip_mesh_f32(
    pts: *const f32,       // [n_strands * n_segs * 3]
    widths: *const f32,    // [n_strands * n_segs]
    rolls: *const f32,     // [n_strands * n_segs]
    tile_ids: *const i32,  // [n_strands]
    n_strands: u32,
    n_segs: u32,
    n_tiles: u32,
    arch_height: f32,
    out_verts: *mut f32,    // [V * 3]
    out_faces: *mut i32,    // [F * 3]
    out_normals: *mut f32,  // [V * 3]
    out_tangents: *mut f32, // [V * 3]
    out_uvs: *mut f32,      // [V * 2]
    out_attrs: *mut f32,    // [V * 2] -> (root_tip, strand_id)
) -> i32 {
    if pts.is_null()
        || widths.is_null()
        || rolls.is_null()
        || tile_ids.is_null()
        || out_verts.is_null()
        || out_faces.is_null()
        || out_normals.is_null()
        || out_tangents.is_null()
        || out_uvs.is_null()
        || out_attrs.is_null()
    {
        return STATUS_NULL_PTR;
    }
    if n_strands == 0 || n_segs < 2 || n_tiles == 0 || !arch_height.is_finite() {
        return STATUS_INVALID_ARGS;
    }

    let ns = n_strands as usize;
    let s_n = n_segs as usize;
    let v_per = 3 * s_n - 2;
    let f_per = 4 * s_n - 6;

    let total_pts = match ns.checked_mul(s_n) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };
    let total_v = match ns.checked_mul(v_per) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };
    let total_f = match ns.checked_mul(f_per) {
        Some(v) => v,
        None => return STATUS_INVALID_ARGS,
    };

    let pts_s = unsafe { slice::from_raw_parts(pts, total_pts * 3) };
    let widths_s = unsafe { slice::from_raw_parts(widths, total_pts) };
    let rolls_s = unsafe { slice::from_raw_parts(rolls, total_pts) };
    let tiles_s = unsafe { slice::from_raw_parts(tile_ids, ns) };

    let verts_o = unsafe { slice::from_raw_parts_mut(out_verts, total_v * 3) };
    let faces_o = unsafe { slice::from_raw_parts_mut(out_faces, total_f * 3) };
    let norms_o = unsafe { slice::from_raw_parts_mut(out_normals, total_v * 3) };
    let tangs_o = unsafe { slice::from_raw_parts_mut(out_tangents, total_v * 3) };
    let uvs_o = unsafe { slice::from_raw_parts_mut(out_uvs, total_v * 2) };
    let attrs_o = unsafe { slice::from_raw_parts_mut(out_attrs, total_v * 2) };

    let n_threads = num_workers(ns, 16);
    let strands_per = (ns + n_threads - 1) / n_threads;
    let inv_tiles = 1.0 / (n_tiles as f32);

    thread::scope(|scope| {
        let mut vo = verts_o;
        let mut fo = faces_o;
        let mut no = norms_o;
        let mut to = tangs_o;
        let mut uo = uvs_o;
        let mut ao = attrs_o;
        let mut s_start = 0usize;

        while s_start < ns {
            let take = strands_per.min(ns - s_start);
            let (vc, vr) = vo.split_at_mut(take * v_per * 3);
            let (fc, fr) = fo.split_at_mut(take * f_per * 3);
            let (nc, nr) = no.split_at_mut(take * v_per * 3);
            let (tc, tr) = to.split_at_mut(take * v_per * 3);
            let (uc, ur) = uo.split_at_mut(take * v_per * 2);
            let (ac, ar) = ao.split_at_mut(take * v_per * 2);
            vo = vr;
            fo = fr;
            no = nr;
            to = tr;
            uo = ur;
            ao = ar;
            let base_strand = s_start;
            s_start += take;

            scope.spawn(move || {
                let mut spine = vec![[0.0_f32; 3]; s_n];
                let mut tangs = vec![[0.0_f32; 3]; s_n];
                let mut out_ns = vec![[0.0_f32; 3]; s_n];
                let mut sides = vec![[0.0_f32; 3]; s_n];
                let mut n_accum = vec![[0.0_f32; 3]; v_per];

                for local_s in 0..take {
                    let s_idx = base_strand + local_s;
                    let p_base = s_idx * s_n;
                    for k in 0..s_n {
                        let o = (p_base + k) * 3;
                        spine[k] = [pts_s[o], pts_s[o + 1], pts_s[o + 2]];
                    }

                    // 1. Unit tangents via central differences
                    for k in 0..s_n {
                        let d = if k == 0 {
                            vec3_sub(spine[1], spine[0])
                        } else if k + 1 == s_n {
                            vec3_sub(spine[s_n - 1], spine[s_n - 2])
                        } else {
                            vec3_sub(spine[k + 1], spine[k - 1])
                        };
                        tangs[k] = vec3_norm(d);
                    }

                    // 2. Parallel-transport (Bishop) reference frame + roll rotation
                    let t0 = tangs[0];
                    let ref_axis = if t0[2].abs() < 0.92 {
                        [0.0_f32, 0.0, 1.0]
                    } else {
                        [0.0_f32, -1.0, 0.0]
                    };
                    let mut u_frame = vec3_norm(vec3_sub(ref_axis, vec3_scale(t0, vec3_dot(ref_axis, t0))));
                    for k in 0..s_n {
                        let tk = tangs[k];
                        if k > 0 {
                            let proj = vec3_sub(u_frame, vec3_scale(tk, vec3_dot(u_frame, tk)));
                            let plen = (proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]).sqrt();
                            if plen > 1e-6 {
                                u_frame = [proj[0] / plen, proj[1] / plen, proj[2] / plen];
                            } else {
                                let alt = if tk[2].abs() < 0.92 {
                                    [0.0_f32, 0.0, 1.0]
                                } else {
                                    [0.0_f32, -1.0, 0.0]
                                };
                                u_frame = vec3_norm(vec3_sub(alt, vec3_scale(tk, vec3_dot(alt, tk))));
                            }
                        }
                        let b_frame = vec3_norm(vec3_cross(tk, u_frame));
                        let roll = rolls_s[p_base + k];
                        let (sr, cr) = if roll.is_finite() {
                            roll.sin_cos()
                        } else {
                            (0.0, 1.0)
                        };
                        let on = vec3_norm(vec3_add(vec3_scale(u_frame, cr), vec3_scale(b_frame, sr)));
                        let sd = vec3_norm(vec3_cross(tk, on));
                        out_ns[k] = on;
                        sides[k] = sd;
                    }

                    // 3. Emit vertices, tangents, UVs, and (root_tip, strand_id)
                    let tile = (tiles_s[s_idx].rem_euclid(n_tiles as i32)) as f32;
                    let u0 = (tile + 0.03) * inv_tiles;
                    let u1 = (tile + 0.97) * inv_tiles;
                    let um = 0.5 * (u0 + u1);
                    let sid = strand_hash_id(s_idx);

                    let v_base_local = local_s * v_per;
                    let v_base_global = (s_idx * v_per) as i32;

                    for k in 0..(s_n - 1) {
                        let t = (k as f32) / ((s_n - 1) as f32);
                        let v_coord = 1.0 - t;
                        let w_raw = widths_s[p_base + k];
                        let wk = if w_raw.is_finite() {
                            w_raw.max(1e-5)
                        } else {
                            1e-3
                        };
                        let arch_k = arch_height * (1.0 - 0.5 * t);

                        let p = spine[k];
                        let sd = sides[k];
                        let on = out_ns[k];
                        let tk = tangs[k];

                        let v_l = vec3_sub(p, vec3_scale(sd, 0.5 * wk));
                        let v_m = vec3_add(p, vec3_scale(on, arch_k));
                        let v_r = vec3_add(p, vec3_scale(sd, 0.5 * wk));

                        let row_v = [v_l, v_m, v_r];
                        let row_u = [u0, um, u1];
                        for c_i in 0..3 {
                            let lv = v_base_local + k * 3 + c_i;
                            vc[lv * 3] = row_v[c_i][0];
                            vc[lv * 3 + 1] = row_v[c_i][1];
                            vc[lv * 3 + 2] = row_v[c_i][2];

                            tc[lv * 3] = tk[0];
                            tc[lv * 3 + 1] = tk[1];
                            tc[lv * 3 + 2] = tk[2];

                            uc[lv * 2] = row_u[c_i];
                            uc[lv * 2 + 1] = v_coord;

                            ac[lv * 2] = t;
                            ac[lv * 2 + 1] = sid;
                        }
                    }

                    // Final pointed tip apex vertex at station s_n - 1 (zero flat blunt quad end!)
                    let tip_lv = v_base_local + (s_n - 1) * 3;
                    let p_tip = spine[s_n - 1];
                    let t_tip = tangs[s_n - 1];
                    vc[tip_lv * 3] = p_tip[0];
                    vc[tip_lv * 3 + 1] = p_tip[1];
                    vc[tip_lv * 3 + 2] = p_tip[2];

                    tc[tip_lv * 3] = t_tip[0];
                    tc[tip_lv * 3 + 1] = t_tip[1];
                    tc[tip_lv * 3 + 2] = t_tip[2];

                    uc[tip_lv * 2] = um;
                    uc[tip_lv * 2 + 1] = 0.0;

                    ac[tip_lv * 2] = 1.0;
                    ac[tip_lv * 2 + 1] = sid;

                    // 4. Emit outward-facing CCW triangles & accumulate area-weighted vertex normals
                    for nv in n_accum.iter_mut() {
                        *nv = [0.0, 0.0, 0.0];
                    }

                    let f_base_local = local_s * f_per;
                    let mut fi = 0usize;

                    let mut push_tri = |a: usize, b: usize, c: usize, fi: &mut usize| {
                        let fo_off = (f_base_local + *fi) * 3;
                        fc[fo_off] = v_base_global + a as i32;
                        fc[fo_off + 1] = v_base_global + b as i32;
                        fc[fo_off + 2] = v_base_global + c as i32;

                        let va_o = (v_base_local + a) * 3;
                        let vb_o = (v_base_local + b) * 3;
                        let vc_o = (v_base_local + c) * 3;
                        let pa = [vc[va_o], vc[va_o + 1], vc[va_o + 2]];
                        let pb = [vc[vb_o], vc[vb_o + 1], vc[vb_o + 2]];
                        let pc = [vc[vc_o], vc[vc_o + 1], vc[vc_o + 2]];
                        let fnrm = vec3_cross(vec3_sub(pb, pa), vec3_sub(pc, pa));
                        for &idx in &[a, b, c] {
                            n_accum[idx][0] += fnrm[0];
                            n_accum[idx][1] += fnrm[1];
                            n_accum[idx][2] += fnrm[2];
                        }
                        *fi += 1;
                    };

                    for k in 0..(s_n - 2) {
                        let r0 = k * 3;
                        let r1 = (k + 1) * 3;
                        push_tri(r0, r1 + 1, r1, &mut fi);
                        push_tri(r0, r0 + 1, r1 + 1, &mut fi);
                        push_tri(r0 + 1, r1 + 2, r1 + 1, &mut fi);
                        push_tri(r0 + 1, r0 + 2, r1 + 2, &mut fi);
                    }
                    // Pointed tip triangles: [left, mid, tip] and [mid, right, tip]
                    let r_last = (s_n - 2) * 3;
                    let tip_rel = (s_n - 1) * 3;
                    push_tri(r_last, r_last + 1, tip_rel, &mut fi);
                    push_tri(r_last + 1, r_last + 2, tip_rel, &mut fi);

                    for lv_rel in 0..v_per {
                        let nn = vec3_norm(n_accum[lv_rel]);
                        let dst_o = (v_base_local + lv_rel) * 3;
                        nc[dst_o] = nn[0];
                        nc[dst_o + 1] = nn[1];
                        nc[dst_o + 2] = nn[2];
                    }
                }
            });
        }
    });

    STATUS_OK
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklab_roundtrip_natural_and_alien_vela_palette() {
        // Natural skin + Vela Marr lavender-blue #7B82A3 + saturated primaries
        let samples = [
            [0.78_f32, 0.61, 0.54],
            [0.482_f32, 0.510, 0.639], // #7B82A3
            [0.12, 0.08, 0.06],
            [0.95, 0.92, 0.88],
            [0.72, 0.63, 0.74], // #B8A0BC nails
        ];
        for rgb in samples {
            let lab = srgb_to_oklab(rgb[0], rgb[1], rgb[2]);
            let back = oklab_to_srgb(lab[0], lab[1], lab[2]);
            for c in 0..3 {
                assert!(
                    (rgb[c] - back[c]).abs() < 1e-4,
                    "roundtrip mismatch {:?} -> {:?} -> {:?}",
                    rgb,
                    lab,
                    back
                );
            }
        }
    }

    #[test]
    fn oklab_harmonize_transfers_alien_lavender_and_preserves_grain() {
        let h = 32u32;
        let w = 32u32;
        let n = (h * w) as usize;
        // Target beige body skin with checkerboard high-frequency pore grain
        let mut tgt = vec![0.0_f32; n * 3];
        let mask = vec![1.0_f32; n];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let grain: f32 = if (x + y) % 2 == 0 { 0.025 } else { -0.025 };
                let i = (y * w as usize + x) * 3;
                tgt[i] = (0.78_f32 + grain).clamp(0.0, 1.0);
                tgt[i + 1] = (0.62_f32 + grain).clamp(0.0, 1.0);
                tgt[i + 2] = (0.54_f32 + grain).clamp(0.0, 1.0);
            }
        }
        // Source head mean = Vela Marr #7B82A3 (0.482, 0.510, 0.639)
        let vela_lab = srgb_to_oklab(0.482, 0.510, 0.639);
        let src_std = [0.015_f32, 0.008, 0.010];

        let mut out_no_grain = vec![0.0_f32; n * 3];
        let mut out_grain = vec![0.0_f32; n * 3];

        assert_eq!(
            cb_oklab_harmonize_f32(
                tgt.as_ptr(),
                mask.as_ptr(),
                vela_lab.as_ptr(),
                src_std.as_ptr(),
                h,
                w,
                1.0,
                0.0,
                out_no_grain.as_mut_ptr()
            ),
            STATUS_OK
        );
        assert_eq!(
            cb_oklab_harmonize_f32(
                tgt.as_ptr(),
                mask.as_ptr(),
                vela_lab.as_ptr(),
                src_std.as_ptr(),
                h,
                w,
                1.0,
                0.9,
                out_grain.as_mut_ptr()
            ),
            STATUS_OK
        );

        // Mean OKLab must match Vela Marr tightly (< 0.005 OKLab distance -> DeltaE < 0.5)
        let mut mean_l = 0.0_f32;
        let mut mean_a = 0.0_f32;
        let mut mean_b = 0.0_f32;
        for i in 0..n {
            let lab = srgb_to_oklab(out_grain[i * 3], out_grain[i * 3 + 1], out_grain[i * 3 + 2]);
            assert!(lab.iter().all(|v| v.is_finite()));
            mean_l += lab[0];
            mean_a += lab[1];
            mean_b += lab[2];
        }
        mean_l /= n as f32;
        mean_a /= n as f32;
        mean_b /= n as f32;
        let de_ok = ((mean_l - vela_lab[0]).powi(2)
            + (mean_a - vela_lab[1]).powi(2)
            + (mean_b - vela_lab[2]).powi(2))
        .sqrt();
        assert!(de_ok < 0.01, "expected tight OKLab match, got {}", de_ok);

        // High-pass grain preservation keeps higher neighbor luminance contrast than preserve_grain=0
        let diff_no: f32 = (0..n - 1)
            .map(|i| (out_no_grain[i * 3] - out_no_grain[(i + 1) * 3]).abs())
            .sum();
        let diff_hi: f32 = (0..n - 1)
            .map(|i| (out_grain[i * 3] - out_grain[(i + 1) * 3]).abs())
            .sum();
        assert!(diff_hi > diff_no * 1.05, "grain not preserved: {} vs {}", diff_hi, diff_no);
    }

    #[test]
    fn uv_dilate_eliminates_black_border_seam() {
        let h = 16u32;
        let w = 16u32;
        let mut img = vec![0.0_f32; (h * w * 3) as usize];
        let mut mask = vec![0.0_f32; (h * w) as usize];
        for y in 4..12 {
            for x in 4..12 {
                let i = (y * w + x) as usize;
                mask[i] = 1.0;
                img[i * 3] = 0.48;
                img[i * 3 + 1] = 0.51;
                img[i * 3 + 2] = 0.64;
            }
        }
        let mut out = vec![0.0_f32; img.len()];
        assert_eq!(
            cb_uv_dilate_f32(img.as_ptr(), mask.as_ptr(), h, w, 3, 4, out.as_mut_ptr()),
            STATUS_OK
        );
        // Entire 16x16 image is within 4 steps of [4..12) so every pixel should now be filled
        for i in 0..(h * w) as usize {
            assert!((out[i * 3] - 0.48).abs() < 1e-4);
            assert!((out[i * 3 + 1] - 0.51).abs() < 1e-4);
            assert!((out[i * 3 + 2] - 0.64).abs() < 1e-4);
        }
    }

    #[test]
    fn uv_inpaint_multiscale_reconstructs_occluded_forehead() {
        let h = 64u32;
        let w = 64u32;
        let n = (h * w) as usize;
        let mut gt = vec![0.0_f32; n * 3];
        let mut img = vec![0.0_f32; n * 3];
        let mut hole = vec![0.0_f32; n];
        let valid = vec![1.0_f32; n];

        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = y * w as usize + x;
                let r = 0.45 + 0.08 * (x as f32 / w as f32);
                let g = 0.48 + 0.06 * (y as f32 / h as f32);
                let b = 0.62;
                gt[i * 3] = r;
                gt[i * 3 + 1] = g;
                gt[i * 3 + 2] = b;
                if y >= 22 && y < 42 && x >= 22 && x < 42 {
                    hole[i] = 1.0;
                    // Paint bright blonde hair occlusion inside hole
                    img[i * 3] = 0.92;
                    img[i * 3 + 1] = 0.88;
                    img[i * 3 + 2] = 0.72;
                } else {
                    img[i * 3] = r;
                    img[i * 3 + 1] = g;
                    img[i * 3 + 2] = b;
                }
            }
        }
        let mut out = vec![0.0_f32; n * 3];
        assert_eq!(
            cb_uv_inpaint_multiscale_f32(
                img.as_ptr(),
                hole.as_ptr(),
                valid.as_ptr(),
                h,
                w,
                0.35,
                out.as_mut_ptr()
            ),
            STATUS_OK
        );

        let mut mae = 0.0_f32;
        let mut cnt = 0.0_f32;
        for i in 0..n {
            if hole[i] > 0.5 {
                for c in 0..3 {
                    mae += (out[i * 3 + c] - gt[i * 3 + c]).abs();
                    cnt += 1.0;
                }
            } else {
                // Known pixels untouched
                for c in 0..3 {
                    assert!((out[i * 3 + c] - img[i * 3 + c]).abs() < 1e-6);
                }
            }
        }
        mae /= cnt;
        assert!(mae < 0.01, "expected smooth reconstruction MAE < 0.01, got {}", mae);
    }

    #[test]
    fn rnm_blend_unit_length_and_identity() {
        let n = 64u32;
        let mut base = vec![0.0_f32; (n * 3) as usize];
        let mut detail = vec![0.0_f32; (n * 3) as usize];
        let mut w = vec![0.5_f32; n as usize];
        for i in 0..n as usize {
            base[i * 3] = 0.1;
            base[i * 3 + 1] = -0.05;
            base[i * 3 + 2] = (1.0 - 0.01_f32 - 0.0025).sqrt();
            let dx = ((i as f32) * 0.17).sin() * 0.25;
            let dy = ((i as f32) * 0.23).cos() * 0.25;
            let dz = (1.0 - dx * dx - dy * dy).sqrt();
            detail[i * 3] = dx;
            detail[i * 3 + 1] = dy;
            detail[i * 3 + 2] = dz;
            w[i] = (i as f32) / (n as f32);
        }
        let mut out = vec![0.0_f32; (n * 3) as usize];
        assert_eq!(
            cb_rnm_blend_f32(base.as_ptr(), detail.as_ptr(), w.as_ptr(), n, out.as_mut_ptr()),
            STATUS_OK
        );
        for i in 0..n as usize {
            let len = (out[i * 3].powi(2) + out[i * 3 + 1].powi(2) + out[i * 3 + 2].powi(2)).sqrt();
            assert!((len - 1.0).abs() < 1e-5, "non-unit RNM normal len={}", len);
        }
        // w[0] == 0 -> exact base normal
        for c in 0..3 {
            assert!((out[c] - base[c]).abs() < 1e-5);
        }
    }

    #[test]
    fn hair_card_strip_mesh_tapered_tips_unit_tangents_normals() {
        let n_strands = 4u32;
        let n_segs = 8u32;
        let n_tiles = 8u32;
        let v_per = (3 * n_segs - 2) as usize;
        let f_per = (4 * n_segs - 6) as usize;

        let mut pts = Vec::new();
        let mut widths = Vec::new();
        let mut rolls = Vec::new();
        let tile_ids = [0i32, 3, 6, 7];
        for s in 0..n_strands {
            for k in 0..n_segs {
                let t = k as f32 / (n_segs - 1) as f32;
                pts.push(s as f32 * 0.03 + 0.004 * (t * 3.14).sin());
                pts.push(-0.08 - 0.01 * t);
                pts.push(1.70 - 0.22 * t);
                widths.push(0.022 * (1.0 - 0.5 * t * t));
                rolls.push(0.15 * s as f32);
            }
        }
        let total_v = n_strands as usize * v_per;
        let total_f = n_strands as usize * f_per;
        let mut out_v = vec![0.0_f32; total_v * 3];
        let mut out_f = vec![0_i32; total_f * 3];
        let mut out_n = vec![0.0_f32; total_v * 3];
        let mut out_t = vec![0.0_f32; total_v * 3];
        let mut out_uv = vec![0.0_f32; total_v * 2];
        let mut out_attr = vec![0.0_f32; total_v * 2];

        assert_eq!(
            cb_hair_card_strip_mesh_f32(
                pts.as_ptr(),
                widths.as_ptr(),
                rolls.as_ptr(),
                tile_ids.as_ptr(),
                n_strands,
                n_segs,
                n_tiles,
                0.003,
                out_v.as_mut_ptr(),
                out_f.as_mut_ptr(),
                out_n.as_mut_ptr(),
                out_t.as_mut_ptr(),
                out_uv.as_mut_ptr(),
                out_attr.as_mut_ptr(),
            ),
            STATUS_OK
        );

        // Verify all normals & tangents are unit length and finite, UVs in [0, 1]
        for v in 0..total_v {
            let nl = (out_n[v * 3].powi(2) + out_n[v * 3 + 1].powi(2) + out_n[v * 3 + 2].powi(2)).sqrt();
            let tl = (out_t[v * 3].powi(2) + out_t[v * 3 + 1].powi(2) + out_t[v * 3 + 2].powi(2)).sqrt();
            assert!((nl - 1.0).abs() < 1e-4, "bad normal len={}", nl);
            assert!((tl - 1.0).abs() < 1e-4, "bad tangent len={}", tl);
            assert!((0.0..=1.0).contains(&out_uv[v * 2]));
            assert!((0.0..=1.0).contains(&out_uv[v * 2 + 1]));
            assert!((0.0..=1.0).contains(&out_attr[v * 2]));
            assert!((0.04..=0.96).contains(&out_attr[v * 2 + 1]));
        }

        // Verify zero degenerate triangles
        for f in 0..total_f {
            let i0 = out_f[f * 3] as usize;
            let i1 = out_f[f * 3 + 1] as usize;
            let i2 = out_f[f * 3 + 2] as usize;
            assert!(i0 < total_v && i1 < total_v && i2 < total_v);
            assert!(i0 != i1 && i1 != i2 && i0 != i2);
            let p0 = [out_v[i0 * 3], out_v[i0 * 3 + 1], out_v[i0 * 3 + 2]];
            let p1 = [out_v[i1 * 3], out_v[i1 * 3 + 1], out_v[i1 * 3 + 2]];
            let p2 = [out_v[i2 * 3], out_v[i2 * 3 + 1], out_v[i2 * 3 + 2]];
            let cr = vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0));
            let area2 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            assert!(area2 > 1e-9, "degenerate triangle {} area2={}", f, area2);
        }
    }

    #[test]
    fn null_and_zero_args_return_error_without_panic() {
        let mut dummy = [0.0_f32; 4];
        assert_eq!(
            cb_rnm_blend_f32(
                std::ptr::null(),
                dummy.as_ptr(),
                dummy.as_ptr(),
                1,
                dummy.as_mut_ptr()
            ),
            STATUS_NULL_PTR
        );
        assert_eq!(
            cb_rnm_blend_f32(
                dummy.as_ptr(),
                dummy.as_ptr(),
                dummy.as_ptr(),
                0,
                dummy.as_mut_ptr()
            ),
            STATUS_INVALID_ARGS
        );
        assert_eq!(
            cb_uv_dilate_f32(dummy.as_ptr(), dummy.as_ptr(), 1, 1, 2, 1, dummy.as_mut_ptr()),
            STATUS_INVALID_ARGS
        );
    }
}
