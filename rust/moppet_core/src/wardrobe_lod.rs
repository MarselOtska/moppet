//! Phase 4 native kernels: barycentric garment cage conformer, multi-layer capsule/mesh
//! collision push-out, kNN 4-bone skin-weight transfer, proximity hidden-body-face culler,
//! and feature-preserving QEM edge-collapse LOD decimator.
//!
//! Pure Rust `std` only (zero external crates, zero C dependencies).
//! All exported C ABI entrypoints validate pointers, dimensions, and indices without
//! panicking and return `0` on success or a negative error code:
//! - `-1`: required pointer is null
//! - `-2`: invalid / zero dimension or overflow
//! - `-3`: out-of-bounds mesh/face index
//! - `-4`: invalid numeric parameter (non-finite, negative radius/clearance, etc.)

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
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
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = norm3(a);
    if len > 1e-12 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        fallback
    }
}

#[inline]
fn read_v3(buf: &[f32], idx: usize) -> [f64; 3] {
    let off = idx * 3;
    [buf[off] as f64, buf[off + 1] as f64, buf[off + 2] as f64]
}

/// Compute area-weighted unit vertex normals and unit face normals for a triangle mesh.
fn compute_mesh_normals(verts: &[f32], n_v: usize, faces: &[u32], n_f: usize) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let mut vn = vec![[0.0_f64; 3]; n_v];
    let mut fn_unit = vec![[0.0_f64, 0.0, 1.0]; n_f];

    for f in 0..n_f {
        let i0 = faces[f * 3] as usize;
        let i1 = faces[f * 3 + 1] as usize;
        let i2 = faces[f * 3 + 2] as usize;
        let v0 = read_v3(verts, i0);
        let v1 = read_v3(verts, i1);
        let v2 = read_v3(verts, i2);
        let cr = cross3(sub3(v1, v0), sub3(v2, v0));
        vn[i0] = add3(vn[i0], cr);
        vn[i1] = add3(vn[i1], cr);
        vn[i2] = add3(vn[i2], cr);
        fn_unit[f] = normalize3(cr, [0.0, 0.0, 1.0]);
    }

    for n in &mut vn {
        *n = normalize3(*n, [0.0, 0.0, 1.0]);
    }
    (vn, fn_unit)
}

/// Simple deterministic uniform 3D spatial hash grid for exact radius & kNN queries.
struct SpatialGrid {
    cell_size: f64,
    inv_cell: f64,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl SpatialGrid {
    fn build(verts: &[f32], n_v: usize, cell_size: f64) -> Self {
        let cs = cell_size.max(1e-4);
        let inv = 1.0 / cs;
        let mut cells: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(n_v / 2 + 16);
        for i in 0..n_v {
            let p = read_v3(verts, i);
            let key = (
                (p[0] * inv).floor() as i32,
                (p[1] * inv).floor() as i32,
                (p[2] * inv).floor() as i32,
            );
            cells.entry(key).or_default().push(i);
        }
        Self {
            cell_size: cs,
            inv_cell: inv,
            cells,
        }
    }

    #[inline]
    fn cell_of(&self, p: [f64; 3]) -> (i32, i32, i32) {
        (
            (p[0] * self.inv_cell).floor() as i32,
            (p[1] * self.inv_cell).floor() as i32,
            (p[2] * self.inv_cell).floor() as i32,
        )
    }

    /// Exact nearest vertex within Euclidean distance `<= radius` (requires `cell_size >= radius`).
    /// Tie-breaks deterministically by smaller vertex index.
    fn nearest_within(&self, verts: &[f32], p: [f64; 3], radius: f64) -> Option<(usize, f64)> {
        let r2 = radius * radius;
        let (cx, cy, cz) = self.cell_of(p);
        let span = ((radius / self.cell_size).ceil() as i32).max(1);
        let mut best_idx = usize::MAX;
        let mut best_d2 = r2;

        for dx in -span..=span {
            for dy in -span..=span {
                for dz in -span..=span {
                    if let Some(bucket) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &idx in bucket {
                            let q = read_v3(verts, idx);
                            let d = sub3(p, q);
                            let d2 = dot3(d, d);
                            if d2 < best_d2 - 1e-15 || ((d2 - best_d2).abs() <= 1e-15 && idx < best_idx) {
                                if d2 <= r2 {
                                    best_d2 = d2;
                                    best_idx = idx;
                                }
                            }
                        }
                    }
                }
            }
        }

        if best_idx == usize::MAX {
            None
        } else {
            Some((best_idx, best_d2))
        }
    }
}

// ============================================================================
// 1. Barycentric Garment Cage Conformer
// ============================================================================

/// Warp `n_garment` garment vertices bound via `(tri_idx, bary, signed_normal_offset)`
/// onto a deformed body mesh `(body_verts, body_faces)` with configurable `offset_scale`.
#[no_mangle]
pub extern "C" fn cb_bary_cage_conform_f32(
    body_verts: *const f32,
    n_body_verts: usize,
    body_faces: *const u32,
    n_body_faces: usize,
    tri_idx: *const u32,
    bary: *const f32,
    signed_normal_offset: *const f32,
    n_garment: usize,
    offset_scale: f32,
    out_verts: *mut f32,
) -> i32 {
    if n_body_verts == 0 || n_body_faces == 0 || n_garment == 0 {
        return ERR_INVALID_DIM;
    }
    if body_verts.is_null()
        || body_faces.is_null()
        || tri_idx.is_null()
        || bary.is_null()
        || signed_normal_offset.is_null()
        || out_verts.is_null()
    {
        return ERR_NULL_PTR;
    }
    if !offset_scale.is_finite() {
        return ERR_INVALID_PARAM;
    }

    let Some(nb3) = n_body_verts.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(nf3) = n_body_faces.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(ng3) = n_garment.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };

    // SAFETY: Caller guarantees valid slices for the stated sizes; checked non-null above.
    let bv = unsafe { slice::from_raw_parts(body_verts, nb3) };
    let bf = unsafe { slice::from_raw_parts(body_faces, nf3) };
    let ti = unsafe { slice::from_raw_parts(tri_idx, n_garment) };
    let ba = unsafe { slice::from_raw_parts(bary, ng3) };
    let off_s = unsafe { slice::from_raw_parts(signed_normal_offset, n_garment) };
    let out_s = unsafe { slice::from_raw_parts_mut(out_verts, ng3) };

    for &vi in bf {
        if (vi as usize) >= n_body_verts {
            return ERR_INVALID_INDEX;
        }
    }
    for &fi in ti {
        if (fi as usize) >= n_body_faces {
            return ERR_INVALID_INDEX;
        }
    }

    let (vn, fn_unit) = compute_mesh_normals(bv, n_body_verts, bf, n_body_faces);
    let scale = offset_scale as f64;

    let eval_chunk = |g_start: usize, out_chunk: &mut [f32]| {
        let count = out_chunk.len() / 3;
        for local_i in 0..count {
            let i = g_start + local_i;
            let f = ti[i] as usize;
            let i0 = bf[f * 3] as usize;
            let i1 = bf[f * 3 + 1] as usize;
            let i2 = bf[f * 3 + 2] as usize;

            let b0 = ba[i * 3] as f64;
            let b1 = ba[i * 3 + 1] as f64;
            let b2 = ba[i * 3 + 2] as f64;

            let v0 = read_v3(bv, i0);
            let v1 = read_v3(bv, i1);
            let v2 = read_v3(bv, i2);

            let px = b0 * v0[0] + b1 * v1[0] + b2 * v2[0];
            let py = b0 * v0[1] + b1 * v1[1] + b2 * v2[1];
            let pz = b0 * v0[2] + b1 * v1[2] + b2 * v2[2];

            let n_raw = [
                b0 * vn[i0][0] + b1 * vn[i1][0] + b2 * vn[i2][0],
                b0 * vn[i0][1] + b1 * vn[i1][1] + b2 * vn[i2][1],
                b0 * vn[i0][2] + b1 * vn[i1][2] + b2 * vn[i2][2],
            ];
            let n = normalize3(n_raw, fn_unit[f]);
            let d = (off_s[i] as f64) * scale;

            let dst = local_i * 3;
            out_chunk[dst] = (px + n[0] * d) as f32;
            out_chunk[dst + 1] = (py + n[1] * d) as f32;
            out_chunk[dst + 2] = (pz + n[2] * d) as f32;
        }
    };

    let n_threads = worker_count(n_garment, 256);
    if n_threads <= 1 {
        eval_chunk(0, out_s);
    } else {
        let chunk_g = (n_garment + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            for (ci, out_chunk) in out_s.chunks_mut(chunk_g * 3).enumerate() {
                let g_start = ci * chunk_g;
                let vn_ref = &vn;
                let fn_ref = &fn_unit;
                scope.spawn(move || {
                    let count = out_chunk.len() / 3;
                    for local_i in 0..count {
                        let i = g_start + local_i;
                        let f = ti[i] as usize;
                        let i0 = bf[f * 3] as usize;
                        let i1 = bf[f * 3 + 1] as usize;
                        let i2 = bf[f * 3 + 2] as usize;

                        let b0 = ba[i * 3] as f64;
                        let b1 = ba[i * 3 + 1] as f64;
                        let b2 = ba[i * 3 + 2] as f64;

                        let v0 = read_v3(bv, i0);
                        let v1 = read_v3(bv, i1);
                        let v2 = read_v3(bv, i2);

                        let px = b0 * v0[0] + b1 * v1[0] + b2 * v2[0];
                        let py = b0 * v0[1] + b1 * v1[1] + b2 * v2[1];
                        let pz = b0 * v0[2] + b1 * v1[2] + b2 * v2[2];

                        let n_raw = [
                            b0 * vn_ref[i0][0] + b1 * vn_ref[i1][0] + b2 * vn_ref[i2][0],
                            b0 * vn_ref[i0][1] + b1 * vn_ref[i1][1] + b2 * vn_ref[i2][1],
                            b0 * vn_ref[i0][2] + b1 * vn_ref[i1][2] + b2 * vn_ref[i2][2],
                        ];
                        let n = normalize3(n_raw, fn_ref[f]);
                        let d = (off_s[i] as f64) * scale;

                        let dst = local_i * 3;
                        out_chunk[dst] = (px + n[0] * d) as f32;
                        out_chunk[dst + 1] = (py + n[1] * d) as f32;
                        out_chunk[dst + 2] = (pz + n[2] * d) as f32;
                    }
                });
            }
        });
    }

    0
}

// ============================================================================
// 2. Multi-Layer Collision Push-Out (Mesh + Capsules + Tangent Smoothing)
// ============================================================================

#[inline]
fn push_point_outside(
    mut p: [f64; 3],
    gn: [f64; 3],
    c_verts: &[f32],
    c_normals: &[f32],
    grid: Option<&SpatialGrid>,
    cap_a: &[f32],
    cap_b: &[f32],
    cap_r: &[f32],
    n_cap: usize,
    min_clearance: f64,
    local_thresh: f64,
) -> [f64; 3] {
    for _sub in 0..3 {
        // Push outside bone collision capsules first, then resolve against inner surface mesh
        // so concave joint regions (neck/shoulder, armpit) converge cleanly with zero mesh poke-through.
        for k in 0..n_cap {
            let a = read_v3(cap_a, k);
            let b = read_v3(cap_b, k);
            let r = cap_r[k] as f64;
            let ab = sub3(b, a);
            let ab_len2 = dot3(ab, ab);
            let t = if ab_len2 > 1e-12 {
                (dot3(sub3(p, a), ab) / ab_len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest = add3(a, scale3(ab, t));
            let diff = sub3(p, closest);
            let dist = norm3(diff);
            let target_r = r + min_clearance;
            if dist < target_r {
                let dir = if dist > 1e-8 {
                    scale3(diff, 1.0 / dist)
                } else {
                    normalize3(gn, [0.0, 1.0, 0.0])
                };
                p = add3(closest, scale3(dir, target_r));
            }
        }
        if let Some(g) = grid {
            if let Some((cj, _d2)) = g.nearest_within(c_verts, p, local_thresh) {
                let q = read_v3(c_verts, cj);
                let nc = normalize3(read_v3(c_normals, cj), gn);
                let d = sub3(p, q);
                let sd = dot3(d, nc);
                if sd < min_clearance {
                    let push = min_clearance - sd;
                    p = add3(p, scale3(nc, push));
                }
            }
        }
    }
    p
}

/// Multi-layer collision push-out against an inner collider mesh `(c_verts, c_normals)`
/// AND optional bone collision capsules `(cap_a, cap_b, cap_r)`, with iterative
/// tangent-plane Laplacian smoothing (`smooth_iters`) and re-projection so zero
/// poke-through remains.
#[no_mangle]
pub extern "C" fn cb_layer_collision_pushout_f32(
    g_verts: *const f32,
    g_normals: *const f32,
    n_g: usize,
    g_faces: *const u32,
    n_g_faces: usize,
    c_verts: *const f32,
    c_normals: *const f32,
    n_c: usize,
    cap_a: *const f32,
    cap_b: *const f32,
    cap_r: *const f32,
    n_cap: usize,
    min_clearance_m: f32,
    smooth_iters: u32,
    out_verts: *mut f32,
) -> i32 {
    if n_g == 0 {
        return ERR_INVALID_DIM;
    }
    if g_verts.is_null() || out_verts.is_null() {
        return ERR_NULL_PTR;
    }
    if n_c > 0 && (c_verts.is_null() || c_normals.is_null()) {
        return ERR_NULL_PTR;
    }
    if n_cap > 0 && (cap_a.is_null() || cap_b.is_null() || cap_r.is_null()) {
        return ERR_NULL_PTR;
    }
    if n_g_faces > 0 && g_faces.is_null() {
        return ERR_NULL_PTR;
    }
    if !min_clearance_m.is_finite() || min_clearance_m < 0.0 {
        return ERR_INVALID_PARAM;
    }

    let Some(ng3) = n_g.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(nc3) = n_c.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(ncap3) = n_cap.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(ngf3) = n_g_faces.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };

    let gv = unsafe { slice::from_raw_parts(g_verts, ng3) };
    let gn_opt: Option<&[f32]> = if g_normals.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(g_normals, ng3) })
    };
    let gf: &[u32] = if n_g_faces > 0 {
        unsafe { slice::from_raw_parts(g_faces, ngf3) }
    } else {
        &[]
    };
    let cv: &[f32] = if n_c > 0 {
        unsafe { slice::from_raw_parts(c_verts, nc3) }
    } else {
        &[]
    };
    let cn: &[f32] = if n_c > 0 {
        unsafe { slice::from_raw_parts(c_normals, nc3) }
    } else {
        &[]
    };
    let ca: &[f32] = if n_cap > 0 {
        unsafe { slice::from_raw_parts(cap_a, ncap3) }
    } else {
        &[]
    };
    let cb: &[f32] = if n_cap > 0 {
        unsafe { slice::from_raw_parts(cap_b, ncap3) }
    } else {
        &[]
    };
    let cr: &[f32] = if n_cap > 0 {
        unsafe { slice::from_raw_parts(cap_r, n_cap) }
    } else {
        &[]
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out_verts, ng3) };

    for &vi in gf {
        if (vi as usize) >= n_g {
            return ERR_INVALID_INDEX;
        }
    }
    for &r in cr {
        if !r.is_finite() || r < 0.0 {
            return ERR_INVALID_PARAM;
        }
    }

    if n_c == 0 && n_cap == 0 {
        out_s.copy_from_slice(gv);
        return 0;
    }

    let min_clear = min_clearance_m as f64;
    let local_thresh = (min_clear * 8.0).max(0.08);
    let grid = if n_c > 0 {
        Some(SpatialGrid::build(cv, n_c, local_thresh))
    } else {
        None
    };

    let mut gn_vec = vec![[0.0_f64, 0.0, 1.0]; n_g];
    if let Some(gn_s) = gn_opt {
        for i in 0..n_g {
            gn_vec[i] = normalize3(read_v3(gn_s, i), [0.0, 0.0, 1.0]);
        }
    } else if n_g_faces > 0 {
        let (vn, _) = compute_mesh_normals(gv, n_g, gf, n_g_faces);
        gn_vec = vn;
    }

    // Step 1: Initial push-out (parallelized)
    let mut cur = vec![[0.0_f64; 3]; n_g];
    let n_threads = worker_count(n_g, 128);
    if n_threads <= 1 {
        for i in 0..n_g {
            cur[i] = push_point_outside(
                read_v3(gv, i),
                gn_vec[i],
                cv,
                cn,
                grid.as_ref(),
                ca,
                cb,
                cr,
                n_cap,
                min_clear,
                local_thresh,
            );
        }
    } else {
        let chunk = (n_g + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            for (ci, out_slice) in cur.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let gn_ref = &gn_vec;
                let grid_ref = grid.as_ref();
                scope.spawn(move || {
                    for (local_i, slot) in out_slice.iter_mut().enumerate() {
                        let i = start + local_i;
                        *slot = push_point_outside(
                            read_v3(gv, i),
                            gn_ref[i],
                            cv,
                            cn,
                            grid_ref,
                            ca,
                            cb,
                            cr,
                            n_cap,
                            min_clear,
                            local_thresh,
                        );
                    }
                });
            }
        });
    }

    // Step 2: Optional tangent-plane Laplacian smoothing + re-projection
    if smooth_iters > 0 && n_g_faces > 0 {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_g];
        for f in 0..n_g_faces {
            let a = gf[f * 3] as usize;
            let b = gf[f * 3 + 1] as usize;
            let c = gf[f * 3 + 2] as usize;
            adj[a].push(b);
            adj[a].push(c);
            adj[b].push(a);
            adj[b].push(c);
            adj[c].push(a);
            adj[c].push(b);
        }
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
        }

        let mut next = vec![[0.0_f64; 3]; n_g];
        let lambda = 0.35_f64;
        for _ in 0..smooth_iters {
            for i in 0..n_g {
                let p = cur[i];
                let nbrs = &adj[i];
                let p_sm = if nbrs.is_empty() {
                    p
                } else {
                    let mut mean = [0.0_f64; 3];
                    for &j in nbrs {
                        mean = add3(mean, cur[j]);
                    }
                    let inv = 1.0 / (nbrs.len() as f64);
                    mean = scale3(mean, inv);
                    let lap = sub3(mean, p);
                    let n = gn_vec[i];
                    let lap_tan = sub3(lap, scale3(n, dot3(lap, n)));
                    add3(p, scale3(lap_tan, lambda))
                };
                next[i] = push_point_outside(
                    p_sm,
                    gn_vec[i],
                    cv,
                    cn,
                    grid.as_ref(),
                    ca,
                    cb,
                    cr,
                    n_cap,
                    min_clear,
                    local_thresh,
                );
            }
            std::mem::swap(&mut cur, &mut next);
        }
    }

    for i in 0..n_g {
        out_s[i * 3] = cur[i][0] as f32;
        out_s[i * 3 + 1] = cur[i][1] as f32;
        out_s[i * 3 + 2] = cur[i][2] as f32;
    }

    0
}

// ============================================================================
// 3. Inverse-Distance kNN 4-Bone Skin-Weight Transfer
// ============================================================================

fn exact_knn_bruteforce(src_verts: &[f32], n_src: usize, p: [f64; 3], k: usize, buf: &mut Vec<(f64, usize)>) {
    buf.clear();
    for j in 0..n_src {
        let q = read_v3(src_verts, j);
        let d = sub3(p, q);
        let d2 = dot3(d, d);
        if buf.len() < k {
            buf.push((d2, j));
            if buf.len() == k {
                buf.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            }
        } else {
            let worst = buf[k - 1];
            if d2 < worst.0 || (d2 == worst.0 && j < worst.1) {
                buf[k - 1] = (d2, j);
                // Insertion bubble down to keep sorted
                let mut m = k - 1;
                while m > 0 {
                    let prev = buf[m - 1];
                    let curr = buf[m];
                    if curr.0 < prev.0 || (curr.0 == prev.0 && curr.1 < prev.1) {
                        buf.swap(m - 1, m);
                        m -= 1;
                    } else {
                        break;
                    }
                }
            }
        }
    }
    if buf.len() < k {
        buf.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }
}

fn exact_knn_grid(
    grid: &SpatialGrid,
    src_verts: &[f32],
    n_src: usize,
    p: [f64; 3],
    k: usize,
    max_shell: i32,
    buf: &mut Vec<(f64, usize)>,
) {
    buf.clear();
    let (cx, cy, cz) = grid.cell_of(p);
    let cs = grid.cell_size;
    // Distance from p to cell boundary faces
    let fx = p[0] - (cx as f64) * cs;
    let fy = p[1] - (cy as f64) * cs;
    let fz = p[2] - (cz as f64) * cs;
    let min_face_margin = fx
        .min(cs - fx)
        .min(fy.min(cs - fy))
        .min(fz.min(cs - fz))
        .max(0.0);

    for r in 0..=max_shell {
        for dx in -r..=r {
            for dy in -r..=r {
                for dz in -r..=r {
                    if r > 0 && dx.abs() != r && dy.abs() != r && dz.abs() != r {
                        continue;
                    }
                    if let Some(bucket) = grid.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &j in bucket {
                            let q = read_v3(src_verts, j);
                            let d = sub3(p, q);
                            let d2 = dot3(d, d);
                            if buf.len() < k {
                                buf.push((d2, j));
                                if buf.len() == k {
                                    buf.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                                }
                            } else {
                                let worst = buf[k - 1];
                                if d2 < worst.0 || (d2 == worst.0 && j < worst.1) {
                                    buf[k - 1] = (d2, j);
                                    let mut m = k - 1;
                                    while m > 0 {
                                        let prev = buf[m - 1];
                                        let curr = buf[m];
                                        if curr.0 < prev.0 || (curr.0 == prev.0 && curr.1 < prev.1) {
                                            buf.swap(m - 1, m);
                                            m -= 1;
                                        } else {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if buf.len() == k {
            // Exact stopping condition: minimum possible distance to any point in shell r+1
            let next_shell_min_dist = (r as f64) * cs + min_face_margin;
            if buf[k - 1].0 <= next_shell_min_dist * next_shell_min_dist {
                return;
            }
        }
    }
    // Fallback guarantees 100% exactness even for far outlier garment vertices
    exact_knn_bruteforce(src_verts, n_src, p, k, buf);
}

/// Transfer 4-bone skinning weights from `src` body mesh onto `dst` garment vertices
/// via inverse-distance kNN blending, keeping strict top-4 normalized influences (`sum == 1.0`).
#[no_mangle]
pub extern "C" fn cb_transfer_skin_weights_f32(
    src_verts: *const f32,
    src_joint_idx: *const u16,
    src_weights: *const f32,
    n_src: usize,
    dst_verts: *const f32,
    n_dst: usize,
    k_neighbors: u32,
    out_joint_idx: *mut u16,
    out_weights: *mut f32,
) -> i32 {
    if n_src == 0 || n_dst == 0 {
        return ERR_INVALID_DIM;
    }
    if k_neighbors == 0 {
        return ERR_INVALID_PARAM;
    }
    if src_verts.is_null()
        || src_joint_idx.is_null()
        || src_weights.is_null()
        || dst_verts.is_null()
        || out_joint_idx.is_null()
        || out_weights.is_null()
    {
        return ERR_NULL_PTR;
    }

    let Some(ns3) = n_src.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(ns4) = n_src.checked_mul(4) else {
        return ERR_INVALID_DIM;
    };
    let Some(nd3) = n_dst.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(nd4) = n_dst.checked_mul(4) else {
        return ERR_INVALID_DIM;
    };

    let sv = unsafe { slice::from_raw_parts(src_verts, ns3) };
    let sj = unsafe { slice::from_raw_parts(src_joint_idx, ns4) };
    let sw = unsafe { slice::from_raw_parts(src_weights, ns4) };
    let dv = unsafe { slice::from_raw_parts(dst_verts, nd3) };
    let out_j = unsafe { slice::from_raw_parts_mut(out_joint_idx, nd4) };
    let out_w = unsafe { slice::from_raw_parts_mut(out_weights, nd4) };

    let k = (k_neighbors as usize).min(n_src);

    // Choose grid cell size from source bbox extent
    let use_grid = n_src > 256;
    let grid = if use_grid {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for i in 0..n_src {
            let p = read_v3(sv, i);
            for a in 0..3 {
                if p[a] < bmin[a] {
                    bmin[a] = p[a];
                }
                if p[a] > bmax[a] {
                    bmax[a] = p[a];
                }
            }
        }
        let diag = norm3(sub3(bmax, bmin)).max(0.05);
        let cell = (diag / (n_src as f64).cbrt().max(2.0)).clamp(0.01, 0.25);
        Some(SpatialGrid::build(sv, n_src, cell))
    } else {
        None
    };

    let process_chunk = |d_start: usize, oj_chunk: &mut [u16], ow_chunk: &mut [f32], grid_ref: Option<&SpatialGrid>| {
        let count = oj_chunk.len() / 4;
        let mut knn_buf: Vec<(f64, usize)> = Vec::with_capacity(k);
        let mut accum: Vec<(u16, f64)> = Vec::with_capacity(k * 4);

        for local_i in 0..count {
            let i = d_start + local_i;
            let p = read_v3(dv, i);
            if let Some(g) = grid_ref {
                exact_knn_grid(g, sv, n_src, p, k, 6, &mut knn_buf);
            } else {
                exact_knn_bruteforce(sv, n_src, p, k, &mut knn_buf);
            }

            accum.clear();
            for &(d2, src_idx) in &knn_buf {
                let inv_d = 1.0 / (d2.sqrt() + 1e-6);
                let base = src_idx * 4;
                for slot in 0..4 {
                    let w = sw[base + slot] as f64;
                    if w <= 0.0 || !w.is_finite() {
                        continue;
                    }
                    let jid = sj[base + slot];
                    let contrib = inv_d * w;
                    if let Some(entry) = accum.iter_mut().find(|e| e.0 == jid) {
                        entry.1 += contrib;
                    } else {
                        accum.push((jid, contrib));
                    }
                }
            }

            accum.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let dst_base = local_i * 4;
            let mut sum_top4 = 0.0_f64;
            let take = accum.len().min(4);
            for slot in 0..take {
                sum_top4 += accum[slot].1;
            }

            if sum_top4 > 1e-12 {
                let inv_sum = 1.0 / sum_top4;
                for slot in 0..4 {
                    if slot < take {
                        oj_chunk[dst_base + slot] = accum[slot].0;
                        ow_chunk[dst_base + slot] = (accum[slot].1 * inv_sum) as f32;
                    } else {
                        oj_chunk[dst_base + slot] = 0;
                        ow_chunk[dst_base + slot] = 0.0;
                    }
                }
            } else {
                let fallback_joint = if let Some(&(_, src_idx)) = knn_buf.first() {
                    sj[src_idx * 4]
                } else {
                    0
                };
                oj_chunk[dst_base] = fallback_joint;
                ow_chunk[dst_base] = 1.0;
                for slot in 1..4 {
                    oj_chunk[dst_base + slot] = 0;
                    ow_chunk[dst_base + slot] = 0.0;
                }
            }
        }
    };

    let n_threads = worker_count(n_dst, 128);
    if n_threads <= 1 {
        process_chunk(0, out_j, out_w, grid.as_ref());
    } else {
        let chunk = (n_dst + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            for (ci, (oj_c, ow_c)) in out_j
                .chunks_mut(chunk * 4)
                .zip(out_w.chunks_mut(chunk * 4))
                .enumerate()
            {
                let d_start = ci * chunk;
                let g_ref = grid.as_ref();
                scope.spawn(move || process_chunk(d_start, oj_c, ow_c, g_ref));
            }
        });
    }

    0
}

// ============================================================================
// 4. Hidden Body Face Culler
// ============================================================================

/// Detect body triangles completely occluded behind an opaque garment surface.
/// Writes `out_keep_mask[f] = 1` (keep) or `0` (culled).
#[no_mangle]
pub extern "C" fn cb_cull_hidden_body_faces_f32(
    body_verts: *const f32,
    n_body_verts: usize,
    body_faces: *const u32,
    n_body_faces: usize,
    garment_verts: *const f32,
    garment_normals: *const f32,
    n_g_verts: usize,
    max_dist_m: f32,
    margin_m: f32,
    out_keep_mask: *mut u8,
) -> i32 {
    if n_body_verts == 0 || n_body_faces == 0 {
        return ERR_INVALID_DIM;
    }
    if body_verts.is_null() || body_faces.is_null() || out_keep_mask.is_null() {
        return ERR_NULL_PTR;
    }
    if n_g_verts > 0 && (garment_verts.is_null() || garment_normals.is_null()) {
        return ERR_NULL_PTR;
    }
    if !max_dist_m.is_finite() || max_dist_m <= 0.0 || !margin_m.is_finite() {
        return ERR_INVALID_PARAM;
    }

    let Some(nb3) = n_body_verts.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(nf3) = n_body_faces.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(ng3) = n_g_verts.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };

    let bv = unsafe { slice::from_raw_parts(body_verts, nb3) };
    let bf = unsafe { slice::from_raw_parts(body_faces, nf3) };
    let out_m = unsafe { slice::from_raw_parts_mut(out_keep_mask, n_body_faces) };

    for &vi in bf {
        if (vi as usize) >= n_body_verts {
            return ERR_INVALID_INDEX;
        }
    }

    if n_g_verts == 0 {
        out_m.fill(1);
        return 0;
    }

    let gv = unsafe { slice::from_raw_parts(garment_verts, ng3) };
    let gn = unsafe { slice::from_raw_parts(garment_normals, ng3) };

    let (body_vn, _) = compute_mesh_normals(bv, n_body_verts, bf, n_body_faces);
    let max_d = max_dist_m as f64;
    let margin = margin_m as f64;
    let grid = SpatialGrid::build(gv, n_g_verts, max_d);

    let mut occluded = vec![false; n_body_verts];
    let n_threads = worker_count(n_body_verts, 256);
    if n_threads <= 1 {
        for i in 0..n_body_verts {
            let v = read_v3(bv, i);
            if let Some((gj, _d2)) = grid.nearest_within(gv, v, max_d) {
                let gp = read_v3(gv, gj);
                let ng = normalize3(read_v3(gn, gj), [0.0, 0.0, 1.0]);
                let sd = dot3(sub3(v, gp), ng);
                let align = dot3(body_vn[i], ng);
                if sd <= -margin && align > 0.15 {
                    occluded[i] = true;
                }
            }
        }
    } else {
        let chunk = (n_body_verts + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            for (ci, occ_chunk) in occluded.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let bvn_ref = &body_vn;
                let grid_ref = &grid;
                scope.spawn(move || {
                    for (local_i, slot) in occ_chunk.iter_mut().enumerate() {
                        let i = start + local_i;
                        let v = read_v3(bv, i);
                        if let Some((gj, _d2)) = grid_ref.nearest_within(gv, v, max_d) {
                            let gp = read_v3(gv, gj);
                            let ng = normalize3(read_v3(gn, gj), [0.0, 0.0, 1.0]);
                            let sd = dot3(sub3(v, gp), ng);
                            let align = dot3(bvn_ref[i], ng);
                            if sd <= -margin && align > 0.15 {
                                *slot = true;
                            }
                        }
                    }
                });
            }
        });
    }

    for f in 0..n_body_faces {
        let i0 = bf[f * 3] as usize;
        let i1 = bf[f * 3 + 1] as usize;
        let i2 = bf[f * 3 + 2] as usize;
        out_m[f] = if occluded[i0] && occluded[i1] && occluded[i2] {
            0
        } else {
            1
        };
    }

    0
}

// ============================================================================
// 5. Feature-Preserving QEM Edge-Collapse Decimator
// ============================================================================

/// Compact symmetric 4x4 Quadric matrix `[a00, a01, a02, a03, a11, a12, a13, a22, a23, a33]`.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn from_plane(a: f64, b: f64, c: f64, d: f64, weight: f64) -> Self {
        Self([
            a * a * weight,
            a * b * weight,
            a * c * weight,
            a * d * weight,
            b * b * weight,
            b * c * weight,
            b * d * weight,
            c * c * weight,
            c * d * weight,
            d * d * weight,
        ])
    }

    fn add_assign(&mut self, other: &Self) {
        for i in 0..10 {
            self.0[i] += other.0[i];
        }
    }

    fn sum(&self, other: &Self) -> Self {
        let mut out = [0.0_f64; 10];
        for i in 0..10 {
            out[i] = self.0[i] + other.0[i];
        }
        Self(out)
    }

    fn eval(&self, p: [f64; 3]) -> f64 {
        let q = &self.0;
        let x = p[0];
        let y = p[1];
        let z = p[2];
        let v = q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9];
        if v > 0.0 { v } else { 0.0 }
    }

    /// Solve 3x3 linear system `A * p = -b` via Cramer's rule if well-conditioned.
    fn solve_optimal(&self) -> Option<[f64; 3]> {
        let q = &self.0;
        let a00 = q[0];
        let a01 = q[1];
        let a02 = q[2];
        let a11 = q[4];
        let a12 = q[5];
        let a22 = q[7];
        let b0 = -q[3];
        let b1 = -q[6];
        let b2 = -q[8];

        let det = a00 * (a11 * a22 - a12 * a12)
            - a01 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * a12 - a11 * a02);
        if det.abs() < 1e-10 {
            return None;
        }
        let inv_det = 1.0 / det;
        let dx = b0 * (a11 * a22 - a12 * a12)
            - a01 * (b1 * a22 - a12 * b2)
            + a02 * (b1 * a12 - a11 * b2);
        let dy = a00 * (b1 * a22 - a12 * b2)
            - b0 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * b2 - b1 * a02);
        let dz = a00 * (a11 * b2 - b1 * a12)
            - a01 * (a01 * b2 - b1 * a02)
            + b0 * (a01 * a12 - a11 * a02);
        let p = [dx * inv_det, dy * inv_det, dz * inv_det];
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            Some(p)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct CollapseCandidate {
    cost: f64,
    u: usize,
    v: usize,
    ver_u: u32,
    ver_v: u32,
    opt_pos: [f64; 3],
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.u == other.u && self.v == other.v
    }
}

impl Eq for CollapseCandidate {}

// Reverse ordering so Rust BinaryHeap acts as a deterministic min-heap on `(cost, u, v)`.
impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
            .then_with(|| other.ver_u.cmp(&self.ver_u))
            .then_with(|| other.ver_v.cmp(&self.ver_v))
    }
}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn eval_edge_candidate(
    u: usize,
    v: usize,
    pos: &[[f64; 3]],
    quadrics: &[Quadric],
    protect: &[f64],
    ver: &[u32],
) -> CollapseCandidate {
    let q = quadrics[u].sum(&quadrics[v]);
    let pu = pos[u];
    let pv = pos[v];
    let pm = [
        0.5 * (pu[0] + pv[0]),
        0.5 * (pu[1] + pv[1]),
        0.5 * (pu[2] + pv[2]),
    ];
    let edge_len = norm3(sub3(pv, pu)).max(1e-6);

    let (opt_pos, raw_err) = if protect[u] > protect[v] * 1.5 {
        (pu, q.eval(pu))
    } else if protect[v] > protect[u] * 1.5 {
        (pv, q.eval(pv))
    } else {
        let mut best_p = pm;
        let mut best_e = q.eval(pm);
        for cand in [pu, pv] {
            let e = q.eval(cand);
            if e < best_e {
                best_e = e;
                best_p = cand;
            }
        }
        if let Some(p_sol) = q.solve_optimal() {
            if norm3(sub3(p_sol, pm)) <= edge_len * 1.5 {
                let e = q.eval(p_sol);
                if e < best_e {
                    best_e = e;
                    best_p = p_sol;
                }
            }
        }
        (best_p, best_e)
    };

    let pw_del = protect[u].min(protect[v]).max(1e-3);
    let pw_max = protect[u].max(protect[v]).max(1e-3);
    // Additive protection barrier on pw_del guarantees protected vertices are never deleted
    // while unprotected edges remain; pw_max gently defers border collapses until interior settles.
    let del_barrier = (pw_del - 1.0).max(0.0) * 1e-3;
    let cost = (raw_err + del_barrier + 1e-12 * edge_len * edge_len) * pw_del * pw_max;
    CollapseCandidate {
        cost,
        u,
        v,
        ver_u: ver[u],
        ver_v: ver[v],
        opt_pos,
    }
}

/// Feature-preserving QEM edge-collapse mesh decimator.
///
/// Outputs compacted `out_verts`, `out_faces`, `out_vert_map` (mapping each compacted vertex
/// to its original vertex index for UV/skin-weight transfer), and `out_counts = [out_v, out_f]`.
#[no_mangle]
pub extern "C" fn cb_decimate_mesh_qem_f32(
    verts: *const f32,
    n_v: usize,
    faces: *const u32,
    n_f: usize,
    protect_weights: *const f32,
    target_faces: usize,
    out_verts: *mut f32,
    out_faces: *mut u32,
    out_vert_map: *mut u32,
    out_counts: *mut u32,
) -> i32 {
    if n_v == 0 || n_f == 0 {
        return ERR_INVALID_DIM;
    }
    if verts.is_null()
        || faces.is_null()
        || out_verts.is_null()
        || out_faces.is_null()
        || out_vert_map.is_null()
        || out_counts.is_null()
    {
        return ERR_NULL_PTR;
    }

    let Some(nv3) = n_v.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };
    let Some(nf3) = n_f.checked_mul(3) else {
        return ERR_INVALID_DIM;
    };

    let v_in = unsafe { slice::from_raw_parts(verts, nv3) };
    let f_in = unsafe { slice::from_raw_parts(faces, nf3) };
    let pw_opt: Option<&[f32]> = if protect_weights.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(protect_weights, n_v) })
    };
    let out_v_s = unsafe { slice::from_raw_parts_mut(out_verts, nv3) };
    let out_f_s = unsafe { slice::from_raw_parts_mut(out_faces, nf3) };
    let out_map_s = unsafe { slice::from_raw_parts_mut(out_vert_map, n_v) };
    let out_cnt_s = unsafe { slice::from_raw_parts_mut(out_counts, 2) };

    for &vi in f_in {
        if (vi as usize) >= n_v {
            return ERR_INVALID_INDEX;
        }
    }
    let mut protect = vec![1.0_f64; n_v];
    if let Some(pw_s) = pw_opt {
        for i in 0..n_v {
            let w = pw_s[i] as f64;
            if !w.is_finite() || w < 0.0 {
                return ERR_INVALID_PARAM;
            }
            protect[i] = w.max(1e-3);
        }
    }

    // No decimation needed
    if target_faces >= n_f {
        out_v_s.copy_from_slice(v_in);
        out_f_s.copy_from_slice(f_in);
        for i in 0..n_v {
            out_map_s[i] = i as u32;
        }
        out_cnt_s[0] = n_v as u32;
        out_cnt_s[1] = n_f as u32;
        return 0;
    }

    let mut pos: Vec<[f64; 3]> = (0..n_v).map(|i| read_v3(v_in, i)).collect();
    let mut tris: Vec<[usize; 3]> = (0..n_f)
        .map(|f| {
            [
                f_in[f * 3] as usize,
                f_in[f * 3 + 1] as usize,
                f_in[f * 3 + 2] as usize,
            ]
        })
        .collect();
    let mut face_alive = vec![true; n_f];
    let mut vert_alive = vec![true; n_v];
    let mut vert_ver = vec![0_u32; n_v];
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); n_v];
    let mut quadrics = vec![Quadric::default(); n_v];
    let mut edge_face_counts: HashMap<(usize, usize), u32> = HashMap::with_capacity(n_f * 2);

    // Initialize face quadrics, adjacency, and edge counts
    for f in 0..n_f {
        let [i0, i1, i2] = tris[f];
        if i0 == i1 || i1 == i2 || i2 == i0 {
            face_alive[f] = false;
            continue;
        }
        vert_faces[i0].push(f);
        vert_faces[i1].push(f);
        vert_faces[i2].push(f);

        let v0 = pos[i0];
        let v1 = pos[i1];
        let v2 = pos[i2];
        let cr = cross3(sub3(v1, v0), sub3(v2, v0));
        let len = norm3(cr);
        if len > 1e-12 {
            let n = scale3(cr, 1.0 / len);
            let d = -dot3(n, v0);
            let q = Quadric::from_plane(n[0], n[1], n[2], d, 1.0);
            quadrics[i0].add_assign(&q);
            quadrics[i1].add_assign(&q);
            quadrics[i2].add_assign(&q);
        }

        for &(a, b) in &[(i0, i1), (i1, i2), (i2, i0)] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_face_counts.entry(key).or_insert(0) += 1;
        }
    }

    // Add perpendicular boundary preservation planes on open borders
    for f in 0..n_f {
        if !face_alive[f] {
            continue;
        }
        let [i0, i1, i2] = tris[f];
        let cr = cross3(sub3(pos[i1], pos[i0]), sub3(pos[i2], pos[i0]));
        let fn_u = normalize3(cr, [0.0, 0.0, 1.0]);
        for &(a, b) in &[(i0, i1), (i1, i2), (i2, i0)] {
            let key = if a < b { (a, b) } else { (b, a) };
            if edge_face_counts.get(&key).copied().unwrap_or(0) == 1 {
                let edge_vec = sub3(pos[b], pos[a]);
                let edge_len = norm3(edge_vec);
                if edge_len > 1e-12 {
                    let bn = normalize3(cross3(edge_vec, fn_u), [0.0, 0.0, 1.0]);
                    let d = -dot3(bn, pos[a]);
                    let bq = Quadric::from_plane(bn[0], bn[1], bn[2], d, 10.0 * edge_len);
                    quadrics[a].add_assign(&bq);
                    quadrics[b].add_assign(&bq);
                }
            }
        }
    }

    // Push all unique edges into deterministic min-heap
    let mut edges_sorted: Vec<(usize, usize)> = edge_face_counts.keys().copied().collect();
    edges_sorted.sort_unstable();
    let mut heap: BinaryHeap<CollapseCandidate> = BinaryHeap::with_capacity(edges_sorted.len() * 2);
    for (u, v) in edges_sorted {
        heap.push(eval_edge_candidate(u, v, &pos, &quadrics, &protect, &vert_ver));
    }

    let mut alive_faces: usize = face_alive.iter().filter(|&&a| a).count();
    let mut nbrs_u: Vec<usize> = Vec::new();
    let mut nbrs_v: Vec<usize> = Vec::new();
    let mut new_edges: Vec<usize> = Vec::new();

    while alive_faces > target_faces {
        let Some(cand) = heap.pop() else {
            break;
        };
        let mut u = cand.u;
        let mut v = cand.v;
        if u == v || !vert_alive[u] || !vert_alive[v] {
            continue;
        }
        if vert_ver[u] != cand.ver_u || vert_ver[v] != cand.ver_v {
            continue;
        }

        // Verify edge (u, v) still exists in at least one live triangle & count shared faces
        let mut shared_faces = 0usize;
        for &f in &vert_faces[u] {
            if !face_alive[f] {
                continue;
            }
            let t = tris[f];
            if t[0] == v || t[1] == v || t[2] == v {
                shared_faces += 1;
            }
        }
        if shared_faces == 0 {
            continue;
        }

        // Hoppe link condition: prevents non-manifold pinch-offs
        if alive_faces > 4 {
            nbrs_u.clear();
            for &f in &vert_faces[u] {
                if !face_alive[f] {
                    continue;
                }
                for &w in &tris[f] {
                    if w != u && w != v {
                        nbrs_u.push(w);
                    }
                }
            }
            nbrs_u.sort_unstable();
            nbrs_u.dedup();

            nbrs_v.clear();
            for &f in &vert_faces[v] {
                if !face_alive[f] {
                    continue;
                }
                for &w in &tris[f] {
                    if w != u && w != v {
                        nbrs_v.push(w);
                    }
                }
            }
            nbrs_v.sort_unstable();
            nbrs_v.dedup();

            // Count intersection of sorted nbrs_u and nbrs_v
            let mut common = 0usize;
            let (mut iu, mut iv) = (0usize, 0usize);
            while iu < nbrs_u.len() && iv < nbrs_v.len() {
                match nbrs_u[iu].cmp(&nbrs_v[iv]) {
                    Ordering::Equal => {
                        common += 1;
                        iu += 1;
                        iv += 1;
                    }
                    Ordering::Less => iu += 1,
                    Ordering::Greater => iv += 1,
                }
            }
            if common != shared_faces {
                continue;
            }
        }

        // Normal-flip prevention check on all non-shared incident faces of u and v
        let mut flips = false;
        let p_new = cand.opt_pos;
        for &endpoint in &[u, v] {
            let other = if endpoint == u { v } else { u };
            for &f in &vert_faces[endpoint] {
                if !face_alive[f] {
                    continue;
                }
                let t = tris[f];
                if t[0] == other || t[1] == other || t[2] == other {
                    continue;
                }
                let old_cr = cross3(sub3(pos[t[1]], pos[t[0]]), sub3(pos[t[2]], pos[t[0]]));
                let old_len = norm3(old_cr);
                if old_len <= 1e-12 {
                    continue;
                }
                let p0 = if t[0] == endpoint { p_new } else { pos[t[0]] };
                let p1 = if t[1] == endpoint { p_new } else { pos[t[1]] };
                let p2 = if t[2] == endpoint { p_new } else { pos[t[2]] };
                let new_cr = cross3(sub3(p1, p0), sub3(p2, p0));
                let new_len = norm3(new_cr);
                if new_len <= 1e-12 || dot3(old_cr, new_cr) < 0.2 * old_len * new_len {
                    flips = true;
                    break;
                }
            }
            if flips {
                break;
            }
        }
        if flips {
            continue;
        }

        // Keep the higher-protection vertex as survivor so vert_map preserves protected indices
        if protect[v] > protect[u] {
            std::mem::swap(&mut u, &mut v);
        }

        // Commit collapse v -> u
        pos[u] = p_new;
        let qv = quadrics[v];
        quadrics[u].add_assign(&qv);
        protect[u] = protect[u].max(protect[v]);
        vert_alive[v] = false;
        vert_ver[u] = vert_ver[u].wrapping_add(1);

        let v_faces_taken = std::mem::take(&mut vert_faces[v]);
        for f in v_faces_taken {
            if !face_alive[f] {
                continue;
            }
            let t = &mut tris[f];
            if t[0] == u || t[1] == u || t[2] == u {
                face_alive[f] = false;
                alive_faces = alive_faces.saturating_sub(1);
            } else {
                for slot in t.iter_mut() {
                    if *slot == v {
                        *slot = u;
                    }
                }
                vert_faces[u].push(f);
            }
        }
        // Compact dead faces out of vert_faces[u]
        vert_faces[u].retain(|&f| face_alive[f]);

        // Re-enqueue updated incident edges of u
        new_edges.clear();
        for &f in &vert_faces[u] {
            for &w in &tris[f] {
                if w != u && vert_alive[w] {
                    new_edges.push(w);
                }
            }
        }
        new_edges.sort_unstable();
        new_edges.dedup();
        for &w in &new_edges {
            let (ea, eb) = if u < w { (u, w) } else { (w, u) };
            heap.push(eval_edge_candidate(ea, eb, &pos, &quadrics, &protect, &vert_ver));
        }
    }

    // Compact live vertices & faces
    let mut old_to_new = vec![u32::MAX; n_v];
    let mut out_v_count = 0usize;
    let mut out_f_count = 0usize;

    for f in 0..n_f {
        if !face_alive[f] {
            continue;
        }
        let t = tris[f];
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            continue;
        }
        let mut mapped = [0u32; 3];
        for k in 0..3 {
            let ov = t[k];
            let nv = if old_to_new[ov] == u32::MAX {
                let idx = out_v_count as u32;
                old_to_new[ov] = idx;
                out_v_s[out_v_count * 3] = pos[ov][0] as f32;
                out_v_s[out_v_count * 3 + 1] = pos[ov][1] as f32;
                out_v_s[out_v_count * 3 + 2] = pos[ov][2] as f32;
                out_map_s[out_v_count] = ov as u32;
                out_v_count += 1;
                idx
            } else {
                old_to_new[ov]
            };
            mapped[k] = nv;
        }
        out_f_s[out_f_count * 3] = mapped[0];
        out_f_s[out_f_count * 3 + 1] = mapped[1];
        out_f_s[out_f_count * 3 + 2] = mapped[2];
        out_f_count += 1;
    }

    out_cnt_s[0] = out_v_count as u32;
    out_cnt_s[1] = out_f_count as u32;
    0
}

// ============================================================================
// Unit Tests (`rustc --test --edition 2021 wardrobe_lod.rs`)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_uv_sphere(radius: f32, n_lat: usize, n_lon: usize) -> (Vec<f32>, Vec<u32>) {
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        // Top pole
        verts.extend_from_slice(&[0.0, 0.0, radius]);
        for i in 1..n_lat {
            let theta = std::f32::consts::PI * (i as f32) / (n_lat as f32);
            let st = theta.sin();
            let ct = theta.cos();
            for j in 0..n_lon {
                let phi = 2.0 * std::f32::consts::PI * (j as f32) / (n_lon as f32);
                verts.push(radius * st * phi.cos());
                verts.push(radius * st * phi.sin());
                verts.push(radius * ct);
            }
        }
        let bottom_idx = (verts.len() / 3) as u32;
        verts.extend_from_slice(&[0.0, 0.0, -radius]);

        // Top cap
        for j in 0..n_lon {
            let a = 1 + j;
            let b = 1 + (j + 1) % n_lon;
            faces.extend_from_slice(&[0, a as u32, b as u32]);
        }
        // Middle quads
        for i in 0..(n_lat - 2) {
            let r0 = 1 + i * n_lon;
            let r1 = 1 + (i + 1) * n_lon;
            for j in 0..n_lon {
                let jn = (j + 1) % n_lon;
                let a = (r0 + j) as u32;
                let b = (r1 + j) as u32;
                let c = (r1 + jn) as u32;
                let d = (r0 + jn) as u32;
                faces.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        // Bottom cap
        let last_ring = 1 + (n_lat - 2) * n_lon;
        for j in 0..n_lon {
            let a = (last_ring + j) as u32;
            let b = (last_ring + (j + 1) % n_lon) as u32;
            faces.extend_from_slice(&[a, bottom_idx, b]);
        }
        (verts, faces)
    }

    #[test]
    fn test_bary_cage_conform_tracks_deformed_surface() {
        let body_v: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let body_f: [u32; 3] = [0, 1, 2];
        let tri_idx: [u32; 2] = [0, 0];
        let bary: [f32; 6] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.5, 0.5, 0.0];
        let offsets: [f32; 2] = [0.01, 0.02];
        let mut out = [0.0_f32; 6];

        let rc = cb_bary_cage_conform_f32(
            body_v.as_ptr(),
            3,
            body_f.as_ptr(),
            1,
            tri_idx.as_ptr(),
            bary.as_ptr(),
            offsets.as_ptr(),
            2,
            2.0,
            out.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        assert!((out[0] - 1.0 / 3.0).abs() < 1e-5);
        assert!((out[1] - 1.0 / 3.0).abs() < 1e-5);
        assert!((out[2] - 0.02).abs() < 1e-5);
        assert!((out[3] - 0.5).abs() < 1e-5);
        assert!((out[4] - 0.0).abs() < 1e-5);
        assert!((out[5] - 0.04).abs() < 1e-5);

        // Null pointer check
        assert_eq!(
            cb_bary_cage_conform_f32(
                std::ptr::null(),
                3,
                body_f.as_ptr(),
                1,
                tri_idx.as_ptr(),
                bary.as_ptr(),
                offsets.as_ptr(),
                2,
                1.0,
                out.as_mut_ptr()
            ),
            ERR_NULL_PTR
        );
    }

    #[test]
    fn test_layer_collision_pushout_mesh_and_capsule() {
        // Collider plane at z=0 with +Z normal
        let c_verts: [f32; 12] = [0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.05, 0.05, 0.0];
        let c_norms: [f32; 12] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        // Garment vertices penetrating below z=0 and inside capsule
        let g_verts: [f32; 9] = [0.0, 0.0, -0.005, 0.02, 0.0, 0.001, 0.0, 0.02, 0.05];
        let g_norms: [f32; 9] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let g_faces: [u32; 3] = [0, 1, 2];

        // Capsule centered at (0, 0.02, 0.05) along X with radius 0.03
        let cap_a: [f32; 3] = [-0.05, 0.02, 0.05];
        let cap_b: [f32; 3] = [0.05, 0.02, 0.05];
        let cap_r: [f32; 1] = [0.03];
        let mut out = [0.0_f32; 9];

        let rc = cb_layer_collision_pushout_f32(
            g_verts.as_ptr(),
            g_norms.as_ptr(),
            3,
            g_faces.as_ptr(),
            1,
            c_verts.as_ptr(),
            c_norms.as_ptr(),
            4,
            cap_a.as_ptr(),
            cap_b.as_ptr(),
            cap_r.as_ptr(),
            1,
            0.004,
            2,
            out.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        // Vertex 0 & 1 pushed >= 0.004 above collider plane
        assert!(out[2] >= 0.00399, "out[2]={}", out[2]);
        assert!(out[5] >= 0.00399, "out[5]={}", out[5]);
        // Vertex 2 pushed outside capsule radius 0.03 + 0.004 = 0.034
        let dy = out[7] - 0.02;
        let dz = out[8] - 0.05;
        let dist = (dy * dy + dz * dz).sqrt();
        assert!(dist >= 0.03399, "capsule dist={}", dist);
    }

    #[test]
    fn test_transfer_skin_weights_normalized_top4() {
        let src_v: [f32; 12] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let src_j: [u16; 16] = [
            1, 2, 0, 0,
            2, 3, 0, 0,
            4, 5, 0, 0,
            5, 6, 0, 0,
        ];
        let src_w: [f32; 16] = [
            0.7, 0.3, 0.0, 0.0,
            0.6, 0.4, 0.0, 0.0,
            0.8, 0.2, 0.0, 0.0,
            0.5, 0.5, 0.0, 0.0,
        ];
        let dst_v: [f32; 6] = [0.01, 0.0, 0.0, 0.5, 0.5, 0.0];
        let mut out_j = [0_u16; 8];
        let mut out_w = [0.0_f32; 8];

        let rc = cb_transfer_skin_weights_f32(
            src_v.as_ptr(),
            src_j.as_ptr(),
            src_w.as_ptr(),
            4,
            dst_v.as_ptr(),
            2,
            4,
            out_j.as_mut_ptr(),
            out_w.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        // Closest to src 0 -> dominant joint must be 1
        assert_eq!(out_j[0], 1);
        let sum0: f32 = out_w[0..4].iter().sum();
        let sum1: f32 = out_w[4..8].iter().sum();
        assert!((sum0 - 1.0).abs() < 1e-5);
        assert!((sum1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_cull_hidden_body_faces_inner_vs_outer_sphere() {
        let (body_v, body_f) = make_uv_sphere(0.10, 12, 16);
        let (garment_v, garment_f) = make_uv_sphere(0.11, 12, 16);
        let n_bv = body_v.len() / 3;
        let n_bf = body_f.len() / 3;
        let n_gv = garment_v.len() / 3;
        let n_gf = garment_f.len() / 3;

        // Keep only lower half of garment (z < 0.02) so upper body faces stay kept
        let (g_vn, _) = compute_mesh_normals(&garment_v, n_gv, &garment_f, n_gf);
        let mut sub_gv = Vec::new();
        let mut sub_gn = Vec::new();
        for i in 0..n_gv {
            if garment_v[i * 3 + 2] < 0.02 {
                sub_gv.extend_from_slice(&garment_v[i * 3..i * 3 + 3]);
                sub_gn.push(g_vn[i][0] as f32);
                sub_gn.push(g_vn[i][1] as f32);
                sub_gn.push(g_vn[i][2] as f32);
            }
        }
        let mut keep = vec![1_u8; n_bf];
        let rc = cb_cull_hidden_body_faces_f32(
            body_v.as_ptr(),
            n_bv,
            body_f.as_ptr(),
            n_bf,
            sub_gv.as_ptr(),
            sub_gn.as_ptr(),
            sub_gv.len() / 3,
            0.03,
            0.001,
            keep.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        let culled = keep.iter().filter(|&&k| k == 0).count();
        let kept = keep.iter().filter(|&&k| k == 1).count();
        assert!(culled > n_bf / 4, "expected significant culling, got {culled}/{n_bf}");
        assert!(kept > n_bf / 4, "expected exposed top hemisphere kept, got {kept}/{n_bf}");
    }

    #[test]
    fn test_decimate_mesh_qem_respects_budget_and_protection() {
        let (verts, faces) = make_uv_sphere(0.5, 16, 24);
        let n_v = verts.len() / 3;
        let n_f = faces.len() / 3;
        // Strongly protect upper hemisphere vertices (z > 0.35)
        let mut protect = vec![1.0_f32; n_v];
        let mut protected_indices = Vec::new();
        for i in 0..n_v {
            if verts[i * 3 + 2] > 0.35 {
                protect[i] = 100.0;
                protected_indices.push(i as u32);
            }
        }
        let target = n_f / 2;
        let mut out_v = vec![0.0_f32; verts.len()];
        let mut out_f = vec![0_u32; faces.len()];
        let mut out_map = vec![0_u32; n_v];
        let mut out_cnt = [0_u32; 2];

        let rc = cb_decimate_mesh_qem_f32(
            verts.as_ptr(),
            n_v,
            faces.as_ptr(),
            n_f,
            protect.as_ptr(),
            target,
            out_v.as_mut_ptr(),
            out_f.as_mut_ptr(),
            out_map.as_mut_ptr(),
            out_cnt.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        let ov = out_cnt[0] as usize;
        let of = out_cnt[1] as usize;
        assert!(of <= target, "decimated faces {of} > target {target}");
        assert!(of >= target / 2, "decimated faces {of} too low");
        // Verify all protected vertices survived in out_map
        let survived_set: std::collections::HashSet<u32> = out_map[0..ov].iter().copied().collect();
        let survived_prot = protected_indices
            .iter()
            .filter(|idx| survived_set.contains(idx))
            .count();
        assert_eq!(
            survived_prot,
            protected_indices.len(),
            "protected vertices should survive decimation"
        );
        // Verify all output face indices are strictly in-bounds
        for &idx in &out_f[0..of * 3] {
            assert!((idx as usize) < ov);
        }
    }
}
