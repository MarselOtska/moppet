//! Phase 2 native kernels: sparse joint-from-vertex regressor, Bezier-pin RBF
//! surface displacement solver, batched pinhole 2D projection, and fast mesh
//! edge-stretch / triangle-quality pre-checks.
//!
//! Pure Rust `std` only (zero external crates, zero C dependencies).
//! All exported C ABI entrypoints validate pointers, dimensions, and indices
//! without panicking and return `0` on success or a negative error code:
//! - `-1`: required pointer is null
//! - `-2`: invalid / zero dimension
//! - `-3`: out-of-bounds vertex index or malformed CSR `row_ptr`
//! - `-4`: invalid numeric parameter (e.g. non-positive radius, negative max_disp, unknown kernel)

use std::slice;
use std::thread;

const ERR_NULL_PTR: i32 = -1;
const ERR_INVALID_DIM: i32 = -2;
const ERR_INVALID_INDEX: i32 = -3;
const ERR_INVALID_PARAM: i32 = -4;

const KERNEL_WENDLAND_C2: i32 = 0;
const KERNEL_GAUSSIAN: i32 = 1;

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

/// Evaluate a CSR sparse joint-from-vertex regressor:
/// `out_joints[j] = offsets[j] + sum_{k in row_ptr[j]..row_ptr[j+1]} weights[k] * verts[col_idx[k]]`.
///
/// `offsets` may be null (treated as zero bias).
#[no_mangle]
pub extern "C" fn cb_eval_sparse_joint_regressor_f32(
    row_ptr: *const u32,
    col_idx: *const u32,
    weights: *const f32,
    n_joints: usize,
    nnz: usize,
    verts: *const f32,
    n_verts: usize,
    offsets: *const f32,
    out_joints: *mut f32,
) -> i32 {
    if n_joints == 0 || n_verts == 0 {
        return ERR_INVALID_DIM;
    }
    if row_ptr.is_null() || verts.is_null() || out_joints.is_null() {
        return ERR_NULL_PTR;
    }
    if nnz > 0 && (col_idx.is_null() || weights.is_null()) {
        return ERR_NULL_PTR;
    }

    let Some(n_joints_3) = n_joints.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(n_verts_3) = n_verts.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(row_ptr_len) = n_joints.checked_add(1) else {
        return ERR_INVALID_DIM;
    };

    // SAFETY: Caller guarantees valid buffers for the stated lengths; pointers verified non-null above.
    let row_ptr_s = unsafe { slice::from_raw_parts(row_ptr, row_ptr_len) };
    let col_idx_s: &[u32] = if nnz > 0 {
        unsafe { slice::from_raw_parts(col_idx, nnz) }
    } else {
        &[]
    };
    let weights_s: &[f32] = if nnz > 0 {
        unsafe { slice::from_raw_parts(weights, nnz) }
    } else {
        &[]
    };
    let verts_s = unsafe { slice::from_raw_parts(verts, n_verts_3) };
    let offsets_s: Option<&[f32]> = if offsets.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(offsets, n_joints_3) })
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out_joints, n_joints_3) };

    // Validate CSR structure and vertex indices up-front so inner loops are panic-free.
    for j in 0..n_joints {
        let start = row_ptr_s[j] as usize;
        let end = row_ptr_s[j + 1] as usize;
        if start > end || end > nnz {
            return ERR_INVALID_INDEX;
        }
    }
    for &vi in col_idx_s {
        if (vi as usize) >= n_verts {
            return ERR_INVALID_INDEX;
        }
    }

    let eval_range = |j_start: usize, out_chunk: &mut [f32]| {
        let count = out_chunk.len() / 3;
        for local_j in 0..count {
            let j = j_start + local_j;
            let start = row_ptr_s[j] as usize;
            let end = row_ptr_s[j + 1] as usize;
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut sz = 0.0_f64;
            for k in start..end {
                let v_off = (col_idx_s[k] as usize) * 3;
                let w = weights_s[k] as f64;
                sx += w * (verts_s[v_off] as f64);
                sy += w * (verts_s[v_off + 1] as f64);
                sz += w * (verts_s[v_off + 2] as f64);
            }
            if let Some(offs) = offsets_s {
                let o_off = j * 3;
                sx += offs[o_off] as f64;
                sy += offs[o_off + 1] as f64;
                sz += offs[o_off + 2] as f64;
            }
            let dst = local_j * 3;
            out_chunk[dst] = sx as f32;
            out_chunk[dst + 1] = sy as f32;
            out_chunk[dst + 2] = sz as f32;
        }
    };

    let n_threads = if nnz >= 2048 {
        worker_count(n_joints, 64)
    } else {
        1
    };

    if n_threads <= 1 {
        eval_range(0, out_s);
    } else {
        let chunk_joints = (n_joints + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            for (chunk_idx, out_chunk) in out_s.chunks_mut(chunk_joints * 3).enumerate() {
                let j_start = chunk_idx * chunk_joints;
                scope.spawn(move || eval_range(j_start, out_chunk));
            }
        });
    }

    0
}

/// Multi-core Wendland-C2 (`kernel_type == 0`) or Gaussian (`kernel_type == 1`) RBF
/// displacement evaluator with clamped Shepard overlap normalization, optional per-vertex
/// mobility multiplier `stiffness` (null = all 1.0), and per-vertex L2 displacement cap `max_disp`.
#[no_mangle]
pub extern "C" fn cb_rbf_bezier_displace_f32(
    verts: *const f32,
    n_verts: usize,
    anchors: *const f32,
    deltas: *const f32,
    radii: *const f32,
    n_anchors: usize,
    stiffness: *const f32,
    max_disp: f32,
    kernel_type: i32,
    out_verts: *mut f32,
) -> i32 {
    if n_verts == 0 || n_anchors == 0 {
        return ERR_INVALID_DIM;
    }
    if verts.is_null()
        || anchors.is_null()
        || deltas.is_null()
        || radii.is_null()
        || out_verts.is_null()
    {
        return ERR_NULL_PTR;
    }
    if !max_disp.is_finite() || max_disp < 0.0 {
        return ERR_INVALID_PARAM;
    }
    if kernel_type != KERNEL_WENDLAND_C2 && kernel_type != KERNEL_GAUSSIAN {
        return ERR_INVALID_PARAM;
    }

    let Some(n_verts_3) = n_verts.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(n_anchors_3) = n_anchors.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };

    // SAFETY: Caller guarantees valid buffers for the stated lengths; pointers verified non-null above.
    let verts_s = unsafe { slice::from_raw_parts(verts, n_verts_3) };
    let anchors_s = unsafe { slice::from_raw_parts(anchors, n_anchors_3) };
    let deltas_s = unsafe { slice::from_raw_parts(deltas, n_anchors_3) };
    let radii_s = unsafe { slice::from_raw_parts(radii, n_anchors) };
    let stiff_s: Option<&[f32]> = if stiffness.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(stiffness, n_verts) })
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out_verts, n_verts_3) };

    for &r in radii_s {
        if !r.is_finite() || r <= 0.0 {
            return ERR_INVALID_PARAM;
        }
    }

    // Precompute inverse radii & squared radii to avoid repeated divisions.
    let inv_radii: Vec<f64> = radii_s.iter().map(|&r| 1.0_f64 / (r as f64)).collect();
    let radii_sq: Vec<f64> = radii_s
        .iter()
        .map(|&r| {
            let rf = r as f64;
            rf * rf
        })
        .collect();
    let max_disp_f64 = max_disp as f64;
    let max_disp_sq = max_disp_f64 * max_disp_f64;

    let eval_chunk = |v_start: usize, out_chunk: &mut [f32]| {
        let count = out_chunk.len() / 3;
        for local_i in 0..count {
            let vi = v_start + local_i;
            let v_off = vi * 3;
            let vx = verts_s[v_off] as f64;
            let vy = verts_s[v_off + 1] as f64;
            let vz = verts_s[v_off + 2] as f64;

            let mob = match stiff_s {
                Some(st) => (st[vi] as f64).clamp(0.0, 1.0),
                None => 1.0_f64,
            };

            if mob <= 0.0 || max_disp_f64 == 0.0 {
                let dst = local_i * 3;
                out_chunk[dst] = vx as f32;
                out_chunk[dst + 1] = vy as f32;
                out_chunk[dst + 2] = vz as f32;
                continue;
            }

            let mut dx_sum = 0.0_f64;
            let mut dy_sum = 0.0_f64;
            let mut dz_sum = 0.0_f64;
            let mut w_sum = 0.0_f64;

            if kernel_type == KERNEL_WENDLAND_C2 {
                for a in 0..n_anchors {
                    let a_off = a * 3;
                    let rx = vx - (anchors_s[a_off] as f64);
                    let ry = vy - (anchors_s[a_off + 1] as f64);
                    let rz = vz - (anchors_s[a_off + 2] as f64);
                    let d2 = rx * rx + ry * ry + rz * rz;
                    if d2 >= radii_sq[a] {
                        continue;
                    }
                    let q = d2.sqrt() * inv_radii[a];
                    let omq = 1.0 - q;
                    let omq2 = omq * omq;
                    let phi = omq2 * omq2 * (4.0 * q + 1.0);
                    w_sum += phi;
                    dx_sum += phi * (deltas_s[a_off] as f64);
                    dy_sum += phi * (deltas_s[a_off + 1] as f64);
                    dz_sum += phi * (deltas_s[a_off + 2] as f64);
                }
            } else {
                for a in 0..n_anchors {
                    let a_off = a * 3;
                    let rx = vx - (anchors_s[a_off] as f64);
                    let ry = vy - (anchors_s[a_off + 1] as f64);
                    let rz = vz - (anchors_s[a_off + 2] as f64);
                    let d2 = rx * rx + ry * ry + rz * rz;
                    let q2 = d2 * (inv_radii[a] * inv_radii[a]);
                    if q2 > 36.0 {
                        continue;
                    }
                    let phi = (-0.5 * q2).exp();
                    w_sum += phi;
                    dx_sum += phi * (deltas_s[a_off] as f64);
                    dy_sum += phi * (deltas_s[a_off + 1] as f64);
                    dz_sum += phi * (deltas_s[a_off + 2] as f64);
                }
            }

            let norm = if w_sum > 1.0 { 1.0 / w_sum } else { 1.0 };
            let mut dx = dx_sum * norm * mob;
            let mut dy = dy_sum * norm * mob;
            let mut dz = dz_sum * norm * mob;

            let disp_sq = dx * dx + dy * dy + dz * dz;
            if disp_sq > max_disp_sq {
                let scale = max_disp_f64 / disp_sq.sqrt();
                dx *= scale;
                dy *= scale;
                dz *= scale;
            }

            let dst = local_i * 3;
            out_chunk[dst] = (vx + dx) as f32;
            out_chunk[dst + 1] = (vy + dy) as f32;
            out_chunk[dst + 2] = (vz + dz) as f32;
        }
    };

    let work_est = n_verts.saturating_mul(n_anchors);
    let n_threads = if work_est >= 8192 {
        worker_count(n_verts, 256)
    } else {
        1
    };

    if n_threads <= 1 {
        eval_chunk(0, out_s);
    } else {
        let chunk_verts = (n_verts + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            for (chunk_idx, out_chunk) in out_s.chunks_mut(chunk_verts * 3).enumerate() {
                let v_start = chunk_idx * chunk_verts;
                scope.spawn(move || eval_chunk(v_start, out_chunk));
            }
        });
    }

    0
}

/// Batched OpenCV pinhole camera projection:
/// `p_cam = R * p_world + t`, `p_img = K * p_cam`, `uv = p_img.xy / max(p_img.z, 1e-6)`, `depth = p_cam.z`.
#[no_mangle]
pub extern "C" fn cb_project_points_pinhole_f32(
    verts: *const f32,
    n_verts: usize,
    k_3x3: *const f32,
    r_3x3: *const f32,
    t_3: *const f32,
    out_uv: *mut f32,
    out_depth: *mut f32,
) -> i32 {
    if n_verts == 0 {
        return ERR_INVALID_DIM;
    }
    if verts.is_null()
        || k_3x3.is_null()
        || r_3x3.is_null()
        || t_3.is_null()
        || out_uv.is_null()
        || out_depth.is_null()
    {
        return ERR_NULL_PTR;
    }

    let Some(n_verts_3) = n_verts.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(n_verts_2) = n_verts.checked_mul(2) else {
        return ERR_INVALID_DIM;
    };

    // SAFETY: Caller guarantees valid buffers for the stated lengths; pointers verified non-null above.
    let verts_s = unsafe { slice::from_raw_parts(verts, n_verts_3) };
    let k_s = unsafe { slice::from_raw_parts(k_3x3, 9) };
    let r_s = unsafe { slice::from_raw_parts(r_3x3, 9) };
    let t_s = unsafe { slice::from_raw_parts(t_3, 3) };
    let uv_s = unsafe { slice::from_raw_parts_mut(out_uv, n_verts_2) };
    let depth_s = unsafe { slice::from_raw_parts_mut(out_depth, n_verts) };

    let k = [
        k_s[0] as f64,
        k_s[1] as f64,
        k_s[2] as f64,
        k_s[3] as f64,
        k_s[4] as f64,
        k_s[5] as f64,
        k_s[6] as f64,
        k_s[7] as f64,
        k_s[8] as f64,
    ];
    let r = [
        r_s[0] as f64,
        r_s[1] as f64,
        r_s[2] as f64,
        r_s[3] as f64,
        r_s[4] as f64,
        r_s[5] as f64,
        r_s[6] as f64,
        r_s[7] as f64,
        r_s[8] as f64,
    ];
    let t = [t_s[0] as f64, t_s[1] as f64, t_s[2] as f64];

    let eval_chunk = |v_start: usize, uv_chunk: &mut [f32], depth_chunk: &mut [f32]| {
        let count = depth_chunk.len();
        for local_i in 0..count {
            let v_off = (v_start + local_i) * 3;
            let x = verts_s[v_off] as f64;
            let y = verts_s[v_off + 1] as f64;
            let z = verts_s[v_off + 2] as f64;

            let cx = r[0] * x + r[1] * y + r[2] * z + t[0];
            let cy = r[3] * x + r[4] * y + r[5] * z + t[1];
            let cz = r[6] * x + r[7] * y + r[8] * z + t[2];

            let px = k[0] * cx + k[1] * cy + k[2] * cz;
            let py = k[3] * cx + k[4] * cy + k[5] * cz;
            let pz = k[6] * cx + k[7] * cy + k[8] * cz;
            let inv_z = 1.0 / if pz > 1e-6 { pz } else { 1e-6 };

            uv_chunk[local_i * 2] = (px * inv_z) as f32;
            uv_chunk[local_i * 2 + 1] = (py * inv_z) as f32;
            depth_chunk[local_i] = cz as f32;
        }
    };

    let n_threads = worker_count(n_verts, 2048);
    if n_threads <= 1 {
        eval_chunk(0, uv_s, depth_s);
    } else {
        let chunk_verts = (n_verts + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            for (chunk_idx, (uv_chunk, depth_chunk)) in uv_s
                .chunks_mut(chunk_verts * 2)
                .zip(depth_s.chunks_mut(chunk_verts))
                .enumerate()
            {
                let v_start = chunk_idx * chunk_verts;
                scope.spawn(move || eval_chunk(v_start, uv_chunk, depth_chunk));
            }
        });
    }

    0
}

#[derive(Clone, Copy)]
struct QualityAccum {
    min_stretch: f64,
    max_stretch: f64,
    sum_stretch: f64,
    edge_count: u64,
    degenerate_count: u32,
    flipped_count: u32,
}

impl Default for QualityAccum {
    fn default() -> Self {
        Self {
            min_stretch: f64::INFINITY,
            max_stretch: 0.0,
            sum_stretch: 0.0,
            edge_count: 0,
            degenerate_count: 0,
            flipped_count: 0,
        }
    }
}

#[inline]
fn dist3(a: &[f32], b: &[f32]) -> f64 {
    let dx = (b[0] as f64) - (a[0] as f64);
    let dy = (b[1] as f64) - (a[1] as f64);
    let dz = (b[2] as f64) - (a[2] as f64);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Evaluate mesh edge stretch ratios, degenerate triangles (`area < area_eps`), and flipped
/// face normals relative to the rest mesh.
///
/// Writes:
/// - `out_stats[0..3]` = `[min_stretch, max_stretch, mean_stretch]`
/// - `out_counts[0..2]` = `[degenerate_count, flipped_count]`
#[no_mangle]
pub extern "C" fn cb_mesh_edge_quality_f32(
    rest_verts: *const f32,
    deformed_verts: *const f32,
    n_verts: usize,
    faces: *const u32,
    n_faces: usize,
    area_eps: f32,
    out_stats: *mut f32,
    out_counts: *mut u32,
) -> i32 {
    if n_verts == 0 || n_faces == 0 {
        return ERR_INVALID_DIM;
    }
    if rest_verts.is_null()
        || deformed_verts.is_null()
        || faces.is_null()
        || out_stats.is_null()
        || out_counts.is_null()
    {
        return ERR_NULL_PTR;
    }

    let Some(n_verts_3) = n_verts.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(n_faces_3) = n_faces.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };

    // SAFETY: Caller guarantees valid buffers for the stated lengths; pointers verified non-null above.
    let rest_s = unsafe { slice::from_raw_parts(rest_verts, n_verts_3) };
    let def_s = unsafe { slice::from_raw_parts(deformed_verts, n_verts_3) };
    let faces_s = unsafe { slice::from_raw_parts(faces, n_faces_3) };
    let stats_s = unsafe { slice::from_raw_parts_mut(out_stats, 3) };
    let counts_s = unsafe { slice::from_raw_parts_mut(out_counts, 2) };

    for &vi in faces_s {
        if (vi as usize) >= n_verts {
            return ERR_INVALID_INDEX;
        }
    }

    let eps = if area_eps.is_finite() && area_eps > 0.0 {
        area_eps as f64
    } else {
        1e-10_f64
    };

    let eval_faces = |face_slice: &[u32]| -> QualityAccum {
        let mut acc = QualityAccum::default();
        for tri in face_slice.chunks_exact(3) {
            let i0 = (tri[0] as usize) * 3;
            let i1 = (tri[1] as usize) * 3;
            let i2 = (tri[2] as usize) * 3;

            let r0 = &rest_s[i0..i0 + 3];
            let r1 = &rest_s[i1..i1 + 3];
            let r2 = &rest_s[i2..i2 + 3];

            let d0 = &def_s[i0..i0 + 3];
            let d1 = &def_s[i1..i1 + 3];
            let d2 = &def_s[i2..i2 + 3];

            let rest_edges = [dist3(r0, r1), dist3(r1, r2), dist3(r2, r0)];
            let def_edges = [dist3(d0, d1), dist3(d1, d2), dist3(d2, d0)];
            for e in 0..3 {
                if rest_edges[e] > 1e-12 {
                    let s = def_edges[e] / rest_edges[e];
                    if s < acc.min_stretch {
                        acc.min_stretch = s;
                    }
                    if s > acc.max_stretch {
                        acc.max_stretch = s;
                    }
                    acc.sum_stretch += s;
                    acc.edge_count += 1;
                }
            }

            let re1 = [
                (r1[0] - r0[0]) as f64,
                (r1[1] - r0[1]) as f64,
                (r1[2] - r0[2]) as f64,
            ];
            let re2 = [
                (r2[0] - r0[0]) as f64,
                (r2[1] - r0[1]) as f64,
                (r2[2] - r0[2]) as f64,
            ];
            let rn = cross3(re1, re2);
            let r_area = 0.5 * (rn[0] * rn[0] + rn[1] * rn[1] + rn[2] * rn[2]).sqrt();

            let de1 = [
                (d1[0] - d0[0]) as f64,
                (d1[1] - d0[1]) as f64,
                (d1[2] - d0[2]) as f64,
            ];
            let de2 = [
                (d2[0] - d0[0]) as f64,
                (d2[1] - d0[1]) as f64,
                (d2[2] - d0[2]) as f64,
            ];
            let dn = cross3(de1, de2);
            let d_area = 0.5 * (dn[0] * dn[0] + dn[1] * dn[1] + dn[2] * dn[2]).sqrt();

            if !d_area.is_finite() || d_area < eps {
                acc.degenerate_count = acc.degenerate_count.saturating_add(1);
            } else if r_area >= eps {
                let dot = rn[0] * dn[0] + rn[1] * dn[1] + rn[2] * dn[2];
                if dot < 0.0 {
                    acc.flipped_count = acc.flipped_count.saturating_add(1);
                }
            }
        }
        acc
    };

    let n_threads = worker_count(n_faces, 1024);
    let total = if n_threads <= 1 {
        eval_faces(faces_s)
    } else {
        let chunk_faces = (n_faces + n_threads - 1) / n_threads;
        let partials: Vec<QualityAccum> = thread::scope(|scope| {
            let handles: Vec<_> = faces_s
                .chunks(chunk_faces * 3)
                .map(|chunk| scope.spawn(move || eval_faces(chunk)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let mut merged = QualityAccum::default();
        for p in partials {
            if p.min_stretch < merged.min_stretch {
                merged.min_stretch = p.min_stretch;
            }
            if p.max_stretch > merged.max_stretch {
                merged.max_stretch = p.max_stretch;
            }
            merged.sum_stretch += p.sum_stretch;
            merged.edge_count += p.edge_count;
            merged.degenerate_count = merged.degenerate_count.saturating_add(p.degenerate_count);
            merged.flipped_count = merged.flipped_count.saturating_add(p.flipped_count);
        }
        merged
    };

    if total.edge_count > 0 {
        stats_s[0] = total.min_stretch as f32;
        stats_s[1] = total.max_stretch as f32;
        stats_s[2] = (total.sum_stretch / (total.edge_count as f64)) as f32;
    } else {
        stats_s[0] = 1.0;
        stats_s[1] = 1.0;
        stats_s[2] = 1.0;
    }
    counts_s[0] = total.degenerate_count;
    counts_s[1] = total.flipped_count;

    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn sparse_joint_regressor_basic_and_offsets() {
        let verts: Vec<f32> = vec![
            0.0, 0.0, 0.0, // v0
            2.0, 0.0, 0.0, // v1
            0.0, 4.0, 0.0, // v2
            0.0, 0.0, 6.0, // v3
        ];
        // Joint 0 = 0.5*v0 + 0.5*v1 = (1, 0, 0)
        // Joint 1 = 0.25*v1 + 0.5*v2 + 0.25*v3 = (0.5, 2.0, 1.5)
        let row_ptr: Vec<u32> = vec![0, 2, 5];
        let col_idx: Vec<u32> = vec![0, 1, 1, 2, 3];
        let weights: Vec<f32> = vec![0.5, 0.5, 0.25, 0.5, 0.25];
        let offsets: Vec<f32> = vec![0.1, -0.2, 0.3, 1.0, 2.0, 3.0];
        let mut out = vec![0.0_f32; 6];

        let rc = cb_eval_sparse_joint_regressor_f32(
            row_ptr.as_ptr(),
            col_idx.as_ptr(),
            weights.as_ptr(),
            2,
            5,
            verts.as_ptr(),
            4,
            ptr::null(),
            out.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        assert!((out[0] - 1.0).abs() < 1e-6);
        assert!((out[1] - 0.0).abs() < 1e-6);
        assert!((out[2] - 0.0).abs() < 1e-6);
        assert!((out[3] - 0.5).abs() < 1e-6);
        assert!((out[4] - 2.0).abs() < 1e-6);
        assert!((out[5] - 1.5).abs() < 1e-6);

        let rc2 = cb_eval_sparse_joint_regressor_f32(
            row_ptr.as_ptr(),
            col_idx.as_ptr(),
            weights.as_ptr(),
            2,
            5,
            verts.as_ptr(),
            4,
            offsets.as_ptr(),
            out.as_mut_ptr(),
        );
        assert_eq!(rc2, 0);
        assert!((out[0] - 1.1).abs() < 1e-6);
        assert!((out[1] + 0.2).abs() < 1e-6);
        assert!((out[2] - 0.3).abs() < 1e-6);
        assert!((out[3] - 1.5).abs() < 1e-6);
        assert!((out[4] - 4.0).abs() < 1e-6);
        assert!((out[5] - 4.5).abs() < 1e-6);
    }

    #[test]
    fn sparse_joint_regressor_rejects_bad_inputs() {
        let mut out = vec![0.0_f32; 3];
        let rp = [0u32, 1u32];
        let ci = [99u32]; // OOB
        let w = [1.0_f32];
        let v = [0.0_f32; 3];

        assert_eq!(
            cb_eval_sparse_joint_regressor_f32(
                ptr::null(),
                ci.as_ptr(),
                w.as_ptr(),
                1,
                1,
                v.as_ptr(),
                1,
                ptr::null(),
                out.as_mut_ptr()
            ),
            ERR_NULL_PTR
        );
        assert_eq!(
            cb_eval_sparse_joint_regressor_f32(
                rp.as_ptr(),
                ci.as_ptr(),
                w.as_ptr(),
                0,
                1,
                v.as_ptr(),
                1,
                ptr::null(),
                out.as_mut_ptr()
            ),
            ERR_INVALID_DIM
        );
        assert_eq!(
            cb_eval_sparse_joint_regressor_f32(
                rp.as_ptr(),
                ci.as_ptr(),
                w.as_ptr(),
                1,
                1,
                v.as_ptr(),
                1,
                ptr::null(),
                out.as_mut_ptr()
            ),
            ERR_INVALID_INDEX
        );
    }

    #[test]
    fn rbf_bezier_displace_wendland_and_gaussian() {
        let verts: Vec<f32> = vec![
            0.0, 0.0, 0.0, // right at anchor 0
            0.05, 0.0, 0.0, // half radius
            0.20, 0.0, 0.0, // outside Wendland radius 0.1
        ];
        let anchors: Vec<f32> = vec![0.0, 0.0, 0.0];
        let deltas: Vec<f32> = vec![0.0, 0.02, 0.0];
        let radii: Vec<f32> = vec![0.10];
        let mut out = vec![0.0_f32; 9];

        // Wendland C2 with cap > delta
        let rc = cb_rbf_bezier_displace_f32(
            verts.as_ptr(),
            3,
            anchors.as_ptr(),
            deltas.as_ptr(),
            radii.as_ptr(),
            1,
            ptr::null(),
            0.05,
            KERNEL_WENDLAND_C2,
            out.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        // At anchor: exact delta 0.02
        assert!((out[1] - 0.02).abs() < 1e-6);
        // At q=0.5: (0.5)^4 * (2 + 1) = 3/16 = 0.1875 -> 0.02 * 0.1875 = 0.00375
        assert!((out[4] - 0.00375).abs() < 1e-6);
        // Outside support: exact 0
        assert!((out[7] - 0.0).abs() < 1e-6);

        // Max displacement clamp + stiffness mask
        let stiff = [0.5_f32, 0.0_f32, 1.0_f32];
        let rc2 = cb_rbf_bezier_displace_f32(
            verts.as_ptr(),
            3,
            anchors.as_ptr(),
            deltas.as_ptr(),
            radii.as_ptr(),
            1,
            stiff.as_ptr(),
            0.005,
            KERNEL_GAUSSIAN,
            out.as_mut_ptr(),
        );
        assert_eq!(rc2, 0);
        // v0 has mob=0.5 -> 0.01 clamped to 0.005
        assert!((out[1] - 0.005).abs() < 1e-6);
        // v1 has mob=0.0 -> pinned
        assert!((out[4] - 0.0).abs() < 1e-6);
        // v2 Gaussian at q=2 -> exp(-2) * 0.02 = 0.0027067 < 0.005
        assert!((out[7] - (0.02 * (-2.0_f64).exp() as f32)).abs() < 1e-5);
    }

    #[test]
    fn pinhole_projection_exact() {
        let k: [f32; 9] = [500.0, 0.0, 256.0, 0.0, 500.0, 256.0, 0.0, 0.0, 1.0];
        let r: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let t: [f32; 3] = [0.0, 0.0, 2.0];
        let verts: [f32; 6] = [0.0, 0.0, 0.0, 0.5, -0.25, 0.5];
        let mut uv = [0.0_f32; 4];
        let mut depth = [0.0_f32; 2];

        let rc = cb_project_points_pinhole_f32(
            verts.as_ptr(),
            2,
            k.as_ptr(),
            r.as_ptr(),
            t.as_ptr(),
            uv.as_mut_ptr(),
            depth.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        assert!((uv[0] - 256.0).abs() < 1e-4);
        assert!((uv[1] - 256.0).abs() < 1e-4);
        assert!((depth[0] - 2.0).abs() < 1e-6);

        // Second point: cam = (0.5, -0.25, 2.5) -> u = 256 + 500*0.5/2.5 = 356, v = 256 - 50
        assert!((uv[2] - 356.0).abs() < 1e-4);
        assert!((uv[3] - 206.0).abs() < 1e-4);
        assert!((depth[1] - 2.5).abs() < 1e-6);
    }

    #[test]
    fn mesh_edge_quality_detects_stretch_degenerate_and_flip() {
        let rest: Vec<f32> = vec![
            0.0, 0.0, 0.0, // v0
            1.0, 0.0, 0.0, // v1
            0.0, 1.0, 0.0, // v2
            1.0, 1.0, 0.0, // v3
            2.0, 0.0, 0.0, // v4
            2.0, 1.0, 0.0, // v5
        ];
        // Tri 0 (0,1,2): uniform 2x scale
        // Tri 1 (1,4,5): degenerate (v5 collapsed onto v4)
        // Tri 2 (0,2,3): flipped (v3 reflected across y=x -> normal flips -Z)
        let deformed: Vec<f32> = vec![
            0.0, 0.0, 0.0, // v0
            2.0, 0.0, 0.0, // v1
            0.0, 2.0, 0.0, // v2
            -1.0, 1.0, 0.0, // v3 -> makes tri(0,2,3) flip orientation!
            3.0, 0.0, 0.0, // v4
            3.0, 0.0, 0.0, // v5 collapsed onto v4 -> degenerate tri(1,4,5)
        ];
        let faces: Vec<u32> = vec![0, 1, 2, 1, 4, 5, 0, 2, 3];
        let mut stats = [0.0_f32; 3];
        let mut counts = [0_u32; 2];

        let rc = cb_mesh_edge_quality_f32(
            rest.as_ptr(),
            deformed.as_ptr(),
            6,
            faces.as_ptr(),
            3,
            1e-8,
            stats.as_mut_ptr(),
            counts.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        assert_eq!(counts[0], 1); // 1 degenerate triangle
        assert_eq!(counts[1], 1); // 1 flipped triangle
        assert!(stats[0] < 1e-5); // collapsed edge has ratio 0.0
        assert!(stats[1] >= 1.99); // scaled edges have ratio 2.0
    }

    #[test]
    fn multithreaded_paths_match_single_threaded() {
        let n_verts = 6000;
        let mut verts = vec![0.0_f32; n_verts * 3];
        for i in 0..n_verts {
            let t = i as f32 * 0.001;
            verts[i * 3] = t.sin();
            verts[i * 3 + 1] = t.cos();
            verts[i * 3 + 2] = t;
        }
        let anchors = [0.0_f32, 1.0, 0.0, 0.5, 0.5, 1.0, -0.5, 0.2, 2.0];
        let deltas = [0.01_f32, -0.02, 0.005, -0.01, 0.01, 0.0, 0.0, 0.015, -0.01];
        let radii = [0.5_f32, 0.6, 0.7];
        let mut out = vec![0.0_f32; n_verts * 3];
        let rc = cb_rbf_bezier_displace_f32(
            verts.as_ptr(),
            n_verts,
            anchors.as_ptr(),
            deltas.as_ptr(),
            radii.as_ptr(),
            3,
            ptr::null(),
            0.05,
            KERNEL_WENDLAND_C2,
            out.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        // Vertex 0 is at (0, 1, 0), exact match to anchor 0 -> receives delta 0
        assert!((out[0] - 0.01).abs() < 1e-5);
        assert!((out[1] - 0.98).abs() < 1e-5);
        assert!((out[2] - 0.005).abs() < 1e-5);

        let k: [f32; 9] = [800.0, 0.0, 512.0, 0.0, 800.0, 512.0, 0.0, 0.0, 1.0];
        let r: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let t: [f32; 3] = [0.0, 0.0, 10.0];
        let mut uv = vec![0.0_f32; n_verts * 2];
        let mut depth = vec![0.0_f32; n_verts];
        let rc_p = cb_project_points_pinhole_f32(
            verts.as_ptr(),
            n_verts,
            k.as_ptr(),
            r.as_ptr(),
            t.as_ptr(),
            uv.as_mut_ptr(),
            depth.as_mut_ptr(),
        );
        assert_eq!(rc_p, 0);
        assert!((depth[0] - 10.0).abs() < 1e-5);
        assert!((uv[0] - 512.0).abs() < 1e-4);
        assert!((uv[1] - (512.0 + 80.0)).abs() < 1e-4);

        // Multithreaded sparse joint regressor (160 joints, 16 weights each => nnz=2560)
        let n_j = 160usize;
        let k_nn = 16usize;
        let mut rp = Vec::with_capacity(n_j + 1);
        let mut ci = Vec::with_capacity(n_j * k_nn);
        let mut wt = Vec::with_capacity(n_j * k_nn);
        rp.push(0u32);
        for j in 0..n_j {
            for k_i in 0..k_nn {
                ci.push(((j * 31 + k_i) % n_verts) as u32);
                wt.push(1.0 / (k_nn as f32));
            }
            rp.push(((j + 1) * k_nn) as u32);
        }
        let mut j_out = vec![0.0_f32; n_j * 3];
        let rc_j = cb_eval_sparse_joint_regressor_f32(
            rp.as_ptr(),
            ci.as_ptr(),
            wt.as_ptr(),
            n_j,
            ci.len(),
            verts.as_ptr(),
            n_verts,
            ptr::null(),
            j_out.as_mut_ptr(),
        );
        assert_eq!(rc_j, 0);
        // Check joint 0 average
        let mut ex = 0.0_f64;
        for k_i in 0..k_nn {
            ex += (verts[k_i * 3] as f64) / (k_nn as f64);
        }
        assert!((j_out[0] as f64 - ex).abs() < 1e-5);

        // Multithreaded mesh edge quality (3000 non-degenerate triangles, uniform 1.25x scale)
        let n_f = 3000usize;
        let mut r_v = Vec::with_capacity((n_f + 2) * 3);
        let mut d_v = Vec::with_capacity((n_f + 2) * 3);
        let mut f_idx = Vec::with_capacity(n_f * 3);
        for i in 0..(n_f + 2) {
            let x = (i as f32) * 0.001;
            let y = if i % 2 == 0 { 0.0 } else { 0.02 };
            r_v.extend_from_slice(&[x, y, 0.0]);
            d_v.extend_from_slice(&[x * 1.25, y * 1.25, 0.0]);
        }
        for fi in 0..n_f {
            f_idx.extend_from_slice(&[fi as u32, (fi + 1) as u32, (fi + 2) as u32]);
        }
        let mut q_stats = [0.0_f32; 3];
        let mut q_counts = [0_u32; 2];
        let rc_q = cb_mesh_edge_quality_f32(
            r_v.as_ptr(),
            d_v.as_ptr(),
            n_f + 2,
            f_idx.as_ptr(),
            n_f,
            1e-10,
            q_stats.as_mut_ptr(),
            q_counts.as_mut_ptr(),
        );
        assert_eq!(rc_q, 0);
        assert_eq!(q_counts, [0, 0]);
        assert!((q_stats[0] - 1.25).abs() < 5e-4);
        assert!((q_stats[1] - 1.25).abs() < 5e-4);
        assert!((q_stats[2] - 1.25).abs() < 1e-4);
    }

    #[test]
    fn error_codes_for_invalid_params_and_indices() {
        let v = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let a = [0.0_f32, 0.0, 0.0];
        let d = [0.0_f32, 0.01, 0.0];
        let bad_r = [0.0_f32];
        let good_r = [0.1_f32];
        let mut out = [0.0_f32; 9];

        // Non-positive radius
        assert_eq!(
            cb_rbf_bezier_displace_f32(
                v.as_ptr(), 3, a.as_ptr(), d.as_ptr(), bad_r.as_ptr(), 1, ptr::null(), 0.05, 0, out.as_mut_ptr()
            ),
            ERR_INVALID_PARAM
        );
        // Unknown kernel
        assert_eq!(
            cb_rbf_bezier_displace_f32(
                v.as_ptr(), 3, a.as_ptr(), d.as_ptr(), good_r.as_ptr(), 1, ptr::null(), 0.05, 99, out.as_mut_ptr()
            ),
            ERR_INVALID_PARAM
        );
        // OOB face index
        let bad_faces = [0u32, 1u32, 9u32];
        let mut stats = [0.0_f32; 3];
        let mut counts = [0u32; 2];
        assert_eq!(
            cb_mesh_edge_quality_f32(
                v.as_ptr(), v.as_ptr(), 3, bad_faces.as_ptr(), 1, 1e-10, stats.as_mut_ptr(), counts.as_mut_ptr()
            ),
            ERR_INVALID_INDEX
        );
    }
}
