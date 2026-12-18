"""WP 2 (FT-2): Fixed-topology MPFB2 head non-rigid wrapper & biharmonic transfer.

Wraps the fixed-topology MPFB2 HD head mesh (preserving 100% vertex order, face
connectivity, and UVs) onto any external 3D prior mesh (.glb, .obj, .ply, .npz)
such as Pixal3D SV/MV, TRELLIS.2, or Hunyuan3D-2.1.

Key improvements over legacy `stages/nricp_wrap.py`:
  1. Full scene-graph node-transform GLB loading via `trimesh` (Y-up -> Z-up).
  2. Automatic landmark alignment (MediaPipe 468 on rendered front view) with
     fallback to multi-yaw geometric Sim(3) ICP for untextured or non-human meshes.
  3. Full cranial/jaw/face coverage instead of cropping strictly to the central
     landmark box (preserving 1-view and 0-view forehead/cranium/jaw shape).
  4. Optional multi-view hair/skin back-projection classification so scalp vertices
     never pull outward into sculpted hair volume, while still respecting hair
     clearance (push-in only if scalp would poke through hair shell).
  5. Sliding point-to-plane + point-to-point + barycentric landmark + biharmonic
     regularization solved with shared (M x M) sparse LU per iteration (~3-6s total).
  6. No forced bilateral symmetry or artificial 14 mm clamp by default.
  7. Optional Sumner & Popovic morph transfer + rest-mesh untangling.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from moppet.core.mesh_io import compute_vertex_normals
from moppet.stages.nricp_wrap import build_uniform_laplacian, umeyama_similarity


def load_target_mesh(path: str | pathlib.Path, *, gltf_y_up_to_z_up: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Load any target 3D prior mesh (.glb/.gltf/.obj/.ply/.npz) into moppet Z-up coords.

    Returns (verts [N, 3] float64, faces [F, 3] int64).
    """
    p = pathlib.Path(path)
    ext = p.suffix.lower()
    if ext == ".npz":
        z = np.load(p, allow_pickle=True)
        v = np.asarray(z["verts"], dtype=np.float64)
        f = np.asarray(z["faces"], dtype=np.int64)
        return v, f

    import trimesh

    loaded = trimesh.load(str(p), force="scene")
    if isinstance(loaded, trimesh.Scene):
        meshes = []
        for node_name in loaded.graph.nodes_geometry:
            T, geom_name = loaded.graph[node_name]
            geom = loaded.geometry.get(geom_name)
            if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0 and len(geom.faces) > 0:
                m = geom.copy()
                m.apply_transform(T)
                meshes.append(m)
        if not meshes:
            raise ValueError(f"No triangle meshes found in scene {p}")
        mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    else:
        mesh = loaded

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if gltf_y_up_to_z_up and ext in (".glb", ".gltf"):
        # glTF Y-up (+Z forward) -> Blender/moppet Z-up (-Y forward): (x, y, z) -> (x, -z, y)
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=-1)
    return v, f


def _rot_z(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def align_prior_icp_sim3(
    target_verts: np.ndarray,
    base_head_verts: np.ndarray,
    *,
    yaw_candidates_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
    icp_iters: int = 20,
    subsample: int = 4000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Robust multi-yaw geometric Sim(3) ICP aligning target_verts -> base_head_verts."""
    rng = np.random.default_rng(42)
    b_pts = base_head_verts
    if len(b_pts) > subsample:
        b_pts = b_pts[rng.choice(len(b_pts), subsample, replace=False)]
    t_sub_idx = rng.choice(len(target_verts), min(subsample, len(target_verts)), replace=False)

    b_min, b_max = b_pts.min(0), b_pts.max(0)
    b_center = 0.5 * (b_min + b_max)
    b_span = np.maximum(b_max - b_min, 1e-5)

    t_min, t_max = target_verts.min(0), target_verts.max(0)
    t_center = 0.5 * (t_min + t_max)
    t_span = np.maximum(t_max - t_min, 1e-5)
    init_scale = float(np.median(b_span / t_span))

    b_tree = cKDTree(b_pts)
    best_err = float("inf")
    best_params = None

    for yaw in yaw_candidates_deg:
        R0 = _rot_z(yaw)
        t_cur = ((target_verts[t_sub_idx] - t_center) @ R0.T) * init_scale + b_center
        s_acc, R_acc, t_acc = init_scale, R0.copy(), b_center - init_scale * (R0 @ t_center)

        for it in range(icp_iters):
            d_tb, nn_tb = b_tree.query(t_cur, k=1)
            thresh = np.percentile(d_tb, 75 if it < 6 else 85)
            ok = d_tb <= max(thresh, 0.005)
            if ok.sum() < 50:
                break
            ds, dR, dt = umeyama_similarity(t_cur[ok], b_pts[nn_tb[ok]])
            t_cur = (ds * (t_cur @ dR.T)) + dt[None, :]
            s_acc = ds * s_acc
            R_acc = dR @ R_acc
            t_acc = ds * (dR @ t_acc) + dt

        # Bidirectional trimmed Chamfer score for candidate yaw selection
        d_tb, _ = b_tree.query(t_cur, k=1)
        d_bt, _ = cKDTree(t_cur).query(b_pts, k=1)
        score = float(np.mean(np.minimum(d_tb, 0.04)) + np.mean(np.minimum(d_bt, 0.04)))
        if score < best_err:
            best_err = score
            best_params = (s_acc, R_acc, t_acc, yaw)

    assert best_params is not None
    s_acc, R_acc, t_acc, best_yaw = best_params
    aligned = (s_acc * (target_verts @ R_acc.T)) + t_acc[None, :]
    info = {
        "method": "icp_sim3",
        "best_yaw_deg": float(best_yaw),
        "scale": float(s_acc),
        "R": R_acc.tolist(),
        "t": t_acc.tolist(),
        "trimmed_chamfer_m": float(best_err),
    }
    return aligned, info


def align_prior_to_base(
    target_path: str | pathlib.Path | None,
    target_verts: np.ndarray,
    target_faces: np.ndarray,
    base_verts: np.ndarray,
    base_faces: np.ndarray,
    head_weight: np.ndarray,
    *,
    landmark_map: dict | None = None,
    work_dir: pathlib.Path | None = None,
    allow_blender_lm: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align prior mesh to base MPFB2 head via MediaPipe 468 landmarks, falling back to Sim(3) ICP.

    Returns (aligned_target_verts, align_info).
    When landmarks succeed, align_info includes:
      - 'lm_base_idx': (K,) indices into base landmark_map
      - 'lm_target_3d': (K, 3) aligned 3D landmark positions on the target mesh
    """
    head_mask = head_weight > 0.1
    base_head = base_verts[head_mask] if head_mask.sum() > 200 else base_verts

    if (
        allow_blender_lm
        and target_path is not None
        and pathlib.Path(target_path).suffix.lower() in (".glb", ".gltf")
        and landmark_map is not None
        and landmark_map.get("count", 0) >= 468
        and work_dir is not None
    ):
        try:
            from moppet.base.landmark_map import (
                detect_mediapipe_landmarks_2d,
                project_2d_landmarks_to_barycentrics,
            )
            from moppet.core.blender_runner import run_blender_script
            from moppet.core.paths import find_mediapipe_face_model

            mp_model = find_mediapipe_face_model()
            if mp_model is not None:
                work_dir = work_dir.resolve()
                work_dir.mkdir(parents=True, exist_ok=True)
                # Try 0 deg first; if prior GLB faces +Y/+X/-X instead of -Y, try 180/90/270 deg via rotated temp GLB!
                import trimesh

                src_glb = pathlib.Path(target_path).resolve()
                for yaw_deg in (0.0, 180.0, 90.0, 270.0):
                    render_img = work_dir / f"_prior_front_{int(yaw_deg)}.png"
                    if yaw_deg == 0.0:
                        glb_use = src_glb
                        tv_rot = target_verts
                        R_yaw = np.eye(3, dtype=np.float64)
                    else:
                        R_yaw = _rot_z(yaw_deg)
                        tv_rot = target_verts @ R_yaw.T
                        # Save lightweight Z-rotated GLB in glTF Y-up coords: (x, y, z)_zup -> (x, z, -y)_gltf
                        v_gltf = np.stack([tv_rot[:, 0], tv_rot[:, 2], -tv_rot[:, 1]], axis=-1)
                        glb_use = work_dir / f"_rot_{int(yaw_deg)}.glb"
                        trimesh.Trimesh(vertices=v_gltf, faces=target_faces, process=False).export(str(glb_use))

                    res = run_blender_script(
                        "render_target_glb_front.py",
                        {
                            "glb_path": str(glb_use.resolve()),
                            "out_image": str(render_img.resolve()),
                            "resolution": 768,
                        },
                        work_dir,
                        factory_startup=True,
                        timeout_s=120,
                    )
                    lm_2d = detect_mediapipe_landmarks_2d(render_img, mp_model)
                    if lm_2d is not None and len(lm_2d) >= 468:
                        cam = res.payload
                        K = np.asarray(cam["K"], dtype=np.float64)
                        R_w2c = np.asarray(cam["R_world_to_cam"], dtype=np.float64)
                        t_w2c = np.asarray(cam["t_world_to_cam"], dtype=np.float64)
                        R_c2w = R_w2c.T
                        cam_origin = -R_c2w @ t_w2c

                        t_bary = project_2d_landmarks_to_barycentrics(
                            lm_2d[:468], tv_rot, target_faces, K, R_c2w, cam_origin
                        )
                        t_f = np.asarray(t_bary["face_idx"], dtype=np.int64)
                        t_b = np.asarray(t_bary["bary"], dtype=np.float64)
                        t_hits = np.asarray(t_bary["ray_hit"], dtype=bool)

                        b_f = np.asarray(landmark_map["face_idx"][:468], dtype=np.int64)
                        b_b = np.asarray(landmark_map["bary"][:468], dtype=np.float64)
                        b_hits = np.asarray(landmark_map.get("ray_hit", [True] * 468)[:468], dtype=bool)

                        ok = t_hits & b_hits
                        if int(ok.sum()) >= 60:
                            src_lm = (tv_rot[target_faces[t_f[ok]]] * t_b[ok, :, None]).sum(axis=1)
                            dst_lm = (base_verts[base_faces[b_f[ok]]] * b_b[ok, :, None]).sum(axis=1)
                            # Trimmed Umeyama (3 rounds dropping worst 15% outliers)
                            A_, B_ = src_lm.copy(), dst_lm.copy()
                            for _ in range(3):
                                s, R, t = umeyama_similarity(A_, B_)
                                err = np.linalg.norm((s * (A_ @ R.T)) + t[None, :] - B_, axis=1)
                                keep = err <= np.percentile(err, 85)
                                if keep.sum() < 40:
                                    break
                                A_, B_ = A_[keep], B_[keep]
                            s, R, t = umeyama_similarity(A_, B_)
                            R_total = R @ R_yaw
                            aligned = (s * (target_verts @ R_total.T)) + t[None, :]
                            src_aligned = (s * (src_lm @ R.T)) + t[None, :]
                            res_mm = np.linalg.norm(src_aligned - dst_lm, axis=1) * 1000.0
                            return aligned, {
                                "method": "mediapipe_468_umeyama",
                                "yaw_deg": float(yaw_deg),
                                "scale": float(s),
                                "R": R_total.tolist(),
                                "t": t.tolist(),
                                "n_lm": int(ok.sum()),
                                "lm_median_mm": float(np.median(res_mm)),
                                "lm_mean_mm": float(np.mean(res_mm)),
                                "lm_base_idx": np.flatnonzero(ok),
                                "lm_target_3d": src_aligned,
                            }
        except Exception as exc:
            print(f"[wrap_mpfb2] landmark align fallback ({exc}); running Sim(3) ICP", flush=True)

    return align_prior_icp_sim3(target_verts, base_head)


def classify_target_skin_multiview(
    target_verts: np.ndarray,
    target_faces: np.ndarray,
    views: list[dict[str, Any]],
) -> np.ndarray:
    """Classify each target vertex as 0=skin, 1=hair, 2=unknown using calibrated 2D hair/skin masks.

    Each view dict should have 'K', 'R', 't', and optional 'hair_mask' / 'skin_mask' (H, W bool)
    and 'width', 'height'. Uses per-view z-buffer visibility so back-of-head vertices are never
    misclassified by front-view masks.
    """
    n_v = len(target_verts)
    skin_votes = np.zeros(n_v, dtype=np.float32)
    hair_votes = np.zeros(n_v, dtype=np.float32)
    t_normals = compute_vertex_normals(target_verts, target_faces)

    for v in views:
        K = np.asarray(v["K"], dtype=np.float64)
        R = np.asarray(v["R"], dtype=np.float64)
        t = np.asarray(v["t"], dtype=np.float64)
        hair_m = v.get("hair_mask")
        skin_m = v.get("skin_mask")
        if hair_m is None and skin_m is None:
            continue
        H, W = (hair_m if hair_m is not None else skin_m).shape[:2]

        vc = (target_verts @ R.T) + t[None, :]
        z = vc[:, 2]
        nc = t_normals @ R.T
        # Camera looks along +Z; front-facing vertices have nc[:, 2] < -0.15
        u = K[0, 0] * (vc[:, 0] / np.maximum(z, 1e-6)) + K[0, 2]
        vv = K[1, 1] * (vc[:, 1] / np.maximum(z, 1e-6)) + K[1, 2]
        in_f = (z > 0.05) & (nc[:, 2] < -0.15) & (u >= 0) & (u < W - 1) & (vv >= 0) & (vv < H - 1)
        idx = np.flatnonzero(in_f)
        if len(idx) == 0:
            continue

        # Coarse z-buffer at 4x downsampled grid to reject occluded vertices
        scale = 4
        hs, ws = max(1, H // scale), max(1, W // scale)
        ui = np.clip((u[idx] / scale).astype(np.int32), 0, ws - 1)
        vi = np.clip((vv[idx] / scale).astype(np.int32), 0, hs - 1)
        zbuf = np.full((hs, ws), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (vi, ui), z[idx])
        vis = z[idx] <= (zbuf[vi, ui] + 0.012)
        idx = idx[vis]
        if len(idx) == 0:
            continue

        px = np.clip(np.round(u[idx]).astype(np.int32), 0, W - 1)
        py = np.clip(np.round(vv[idx]).astype(np.int32), 0, H - 1)
        w_view = np.clip(-nc[idx, 2], 0.15, 1.0).astype(np.float32)
        if hair_m is not None:
            hair_votes[idx] += w_view * hair_m[py, px].astype(np.float32)
        if skin_m is not None:
            skin_votes[idx] += w_view * skin_m[py, px].astype(np.float32)

    cls = np.full(n_v, 2, dtype=np.int32)
    cls[(skin_votes > hair_votes) & (skin_votes > 0.2)] = 0
    cls[(hair_votes >= skin_votes) & (hair_votes > 0.2)] = 1
    return cls


def _build_barycentric_lm_matrix(
    base_faces: np.ndarray,
    landmark_map: dict,
    lm_base_idx: np.ndarray,
    global_to_local: np.ndarray,
    n_local: int,
) -> tuple[sparse.csc_matrix, np.ndarray]:
    """Build sparse matrix B (K x n_local) mapping local active verts -> 3D landmark positions."""
    bf = np.asarray(landmark_map["face_idx"], dtype=np.int64)[lm_base_idx]
    bb = np.asarray(landmark_map["bary"], dtype=np.float64)[lm_base_idx]
    rows, cols, vals = [], [], []
    valid_rows = []
    out_r = 0
    for k in range(len(lm_base_idx)):
        tri = base_faces[bf[k]]
        loc = global_to_local[tri]
        if np.any(loc < 0):
            continue
        for c in range(3):
            rows.append(out_r)
            cols.append(int(loc[c]))
            vals.append(float(bb[k, c]))
        valid_rows.append(k)
        out_r += 1
    B = sparse.csc_matrix((vals, (rows, cols)), shape=(out_r, n_local))
    return B, np.asarray(valid_rows, dtype=np.int64)


def wrap_mpfb2_head(
    base_verts: np.ndarray,
    base_faces: np.ndarray,
    head_weight: np.ndarray,
    stiffness: np.ndarray,
    target_verts: np.ndarray,
    target_faces: np.ndarray,
    *,
    align_info: dict[str, Any] | None = None,
    landmark_map: dict | None = None,
    target_cls: np.ndarray | None = None,
    iterations: int = 12,
    max_corr_dist_m: float = 0.035,
    normal_cos_min: float = 0.25,
    lap_start: float = 30.0,
    lap_end: float = 0.35,
    anchor_weight: float = 0.003,
    landmark_weight: float = 4.0,
    pt2plane_blend: float = 0.75,
    max_disp_m: float = 0.045,
    symmetry_weight: float = 0.0,
    scalp_hair_gap_m: float = 0.004,
    clean_self_intersections: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Coarse-to-fine biharmonic + sliding point-to-plane Non-Rigid ICP wrap of MPFB2 head.

    Preserves 100% vertex order, face topology, and UV layout.
    """
    t0 = time.time()
    verts = np.asarray(base_verts, dtype=np.float64).copy()
    faces = np.asarray(base_faces, dtype=np.int64)
    hw = np.clip(np.asarray(head_weight, dtype=np.float64), 0.0, 1.0)
    stiff = np.clip(np.asarray(stiffness, dtype=np.float64), 0.0, 1.0)

    active_mask = hw > 0.005
    active_idx = np.flatnonzero(active_mask)
    n_loc = len(active_idx)
    if n_loc == 0:
        return verts.astype(np.float32), {"elapsed_s": 0.0, "n_active": 0}

    global_to_local = np.full(len(verts), -1, dtype=np.int64)
    global_to_local[active_idx] = np.arange(n_loc, dtype=np.int64)
    f_in = active_mask[faces[:, 0]] & active_mask[faces[:, 1]] & active_mask[faces[:, 2]]
    sub_faces = global_to_local[faces[f_in]]

    sub_v0 = verts[active_idx].copy()
    sub_v = sub_v0.copy()
    sub_hw = hw[active_idx]
    sub_stiff = stiff[active_idx]

    # Target geometry: restrict to plausible head envelope around base_head (rejects torso/bust/stand!)
    t_v = np.asarray(target_verts, dtype=np.float64)
    t_f = np.asarray(target_faces, dtype=np.int64)
    t_n = compute_vertex_normals(t_v, t_f)

    env_min = sub_v0.min(0) - np.array([0.045, 0.045, 0.025])
    env_max = sub_v0.max(0) + np.array([0.045, 0.055, 0.055])
    in_env = np.all((t_v >= env_min[None, :]) & (t_v <= env_max[None, :]), axis=1)
    if in_env.sum() < 200:
        in_env = np.ones(len(t_v), dtype=bool)

    if target_cls is not None:
        skin_mask = in_env & (target_cls != 1)
        hair_mask = in_env & (target_cls == 1)
    else:
        skin_mask = in_env
        hair_mask = np.zeros(len(t_v), dtype=bool)

    if skin_mask.sum() < 200:
        skin_mask = in_env

    skin_v = t_v[skin_mask]
    skin_n = t_n[skin_mask]
    skin_tree = cKDTree(skin_v)
    hair_tree = cKDTree(t_v[hair_mask]) if hair_mask.sum() > 50 else None
    hair_v = t_v[hair_mask] if hair_mask.sum() > 50 else None
    hair_n = t_n[hair_mask] if hair_mask.sum() > 50 else None

    # Regularizers: biharmonic L^T L + gentle membrane L (in displacement delta = v - v0!)
    # Solving in displacement space (delta = sub_v - sub_v0) preserves ALL fine base MPFB2 details
    # (eyelid crease, nostrils, lip borders, ear cartilage) wherever target data is absent!
    L = build_uniform_laplacian(n_loc, sub_faces)
    LtL = (L.T @ L).tocsc()

    # Optional barycentric 3D landmark constraints from MediaPipe alignment
    B_lm = None
    lm_target_delta = None
    if (
        landmark_weight > 0.0
        and align_info is not None
        and "lm_base_idx" in align_info
        and landmark_map is not None
    ):
        B_lm, valid_rows = _build_barycentric_lm_matrix(
            faces, landmark_map, np.asarray(align_info["lm_base_idx"]), global_to_local, n_loc
        )
        if B_lm.shape[0] >= 20:
            lm_dst = np.asarray(align_info["lm_target_3d"], dtype=np.float64)[valid_rows]
            lm_src0 = B_lm @ sub_v0
            # Reject extreme landmark outliers (>25mm)
            lm_err = np.linalg.norm(lm_dst - lm_src0, axis=1)
            keep_lm = lm_err < 0.025
            if keep_lm.sum() >= 20:
                B_lm = B_lm[keep_lm]
                lm_target_delta = lm_dst[keep_lm] - lm_src0[keep_lm]

    # Neck-boundary anchor: lock seam vertices where head_weight -> 0 cleanly to 0 displacement.
    # Do NOT anchor stiff vertices (ears/lids/lips) back to stale v0 — instead let biharmonic L^T L
    # carry them smoothly with their surroundings!
    seam_lock = 80.0 * ((1.0 - sub_hw) ** 2)
    anchor_base = anchor_weight + seam_lock

    lap_schedule = np.geomspace(lap_start, lap_end, max(iterations, 1))
    dist_schedule = np.linspace(max_corr_dist_m * 1.35, max_corr_dist_m * 0.75, max(iterations, 1))
    lm_schedule = np.geomspace(landmark_weight, max(landmark_weight * 0.15, 0.2), max(iterations, 1))

    # Symmetry mirror map (only built if symmetry_weight > 0)
    mir_idx = None
    if symmetry_weight > 0.0:
        mir_q = sub_v0.copy()
        mir_q[:, 0] = -mir_q[:, 0]
        _, mir_idx = cKDTree(sub_v0).query(mir_q, k=1)

    last_med_mm = 0.0
    last_cov = 0.0
    for it in range(iterations):
        cur_n = compute_vertex_normals(sub_v, sub_faces)
        dists, nn_idx = skin_tree.query(sub_v, k=1)
        q_pts = skin_v[nn_idx]
        q_nrm = skin_n[nn_idx]
        cos_n = np.sum(cur_n * q_nrm, axis=1)

        # Signed distance along target normal rejects gross inside-out / ear-to-hair jumps
        valid = (dists < float(dist_schedule[it])) & (cos_n > normal_cos_min) & (sub_stiff < 0.90)

        # Sliding point-to-plane target: slides freely along tangent plane, pulls strictly along surface normal!
        signed_n = np.sum((q_pts - sub_v) * q_nrm, axis=1, keepdims=True)
        q_slide = sub_v + signed_n * q_nrm
        # Gradually increase point-to-plane blend as alignment tightens
        alpha_p2p = pt2plane_blend if it >= 2 else 0.35
        q_eff = alpha_p2p * q_slide + (1.0 - alpha_p2p) * q_pts

        # Reduce pull weight gently only on ultra-delicate zones (stiff > 0.7) and far outliers
        w_dist = 1.0 / (1.0 + (dists / max(float(dist_schedule[it]) * 0.6, 1e-4)) ** 2)
        w_stiff = np.where(sub_stiff > 0.75, 0.25, 1.0)
        w_data = np.where(valid, w_stiff * sub_hw * w_dist, 0.0)
        target_delta = q_eff - sub_v0

        # Optional hair-clearance push-in constraint: scalp under hair NEVER pulls outward,
        # only pushes inward if scalp would poke outside the sculpted hair shell.
        if hair_tree is not None and hair_v is not None and hair_n is not None:
            hd, hi = hair_tree.query(sub_v, k=1)
            hq, hn = hair_v[hi], hair_n[hi]
            # Signed distance outside hair surface (positive = poking out past hair!)
            sd_out = np.sum((sub_v - hq) * hn, axis=1)
            poke = (~valid) & (hd < 0.025) & (sd_out > -scalp_hair_gap_m) & (sub_hw > 0.3)
            if np.any(poke):
                push_target = hq[poke] - hn[poke] * scalp_hair_gap_m
                w_data[poke] = 0.6 * sub_hw[poke]
                target_delta[poke] = push_target - sub_v0[poke]

        W_data = sparse.diags(w_data, format="csc")
        W_anch = sparse.diags(anchor_base, format="csc")
        A = W_data + W_anch + float(lap_schedule[it]) * LtL
        rhs = w_data[:, None] * target_delta

        if B_lm is not None and lm_target_delta is not None:
            w_lm = float(lm_schedule[it])
            A = A + w_lm * (B_lm.T @ B_lm)
            rhs = rhs + w_lm * (B_lm.T @ lm_target_delta)

        lu = splu(A.tocsc())
        delta_sol = np.empty_like(sub_v)
        for c in range(3):
            delta_sol[:, c] = lu.solve(rhs[:, c])

        # Damped update prevents oscillation on thin structures (ears, nostrils, lips)
        step = 0.65 if it < iterations - 2 else 0.85
        sub_v = sub_v0 + (1.0 - step) * (sub_v - sub_v0) + step * delta_sol

        if valid.any():
            last_med_mm = float(np.median(dists[valid]) * 1000.0)
            last_cov = float(valid.mean())

    delta = (sub_v - sub_v0) * sub_hw[:, None]
    if symmetry_weight > 0.0 and mir_idx is not None:
        delta_mir = delta[mir_idx].copy()
        delta_mir[:, 0] = -delta_mir[:, 0]
        sw = float(np.clip(symmetry_weight, 0.0, 1.0))
        delta = (1.0 - sw) * delta + sw * delta_mir

    mag = np.linalg.norm(delta, axis=1, keepdims=True)
    delta *= np.minimum(1.0, max_disp_m / np.maximum(mag, 1e-8))
    verts[active_idx] = sub_v0 + delta

    hygiene_stats = None
    if clean_self_intersections:
        import sys

        eval_dir = pathlib.Path(__file__).resolve().parents[3] / "eval"
        if str(eval_dir) not in sys.path:
            sys.path.insert(0, str(eval_dir))
        import run_hygiene as RH

        verts, hygiene_stats = RH.clean_rest_mesh(verts, base_verts, faces, verbose=False)

    disp_mm = np.linalg.norm(verts[active_idx] - sub_v0, axis=1) * 1000.0
    stats: dict[str, Any] = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_active": int(n_loc),
        "valid_coverage": round(last_cov, 4),
        "final_corr_median_mm": round(last_med_mm, 3),
        "disp_mean_mm": round(float(disp_mm.mean()), 3),
        "disp_p95_mm": round(float(np.percentile(disp_mm, 95)), 3),
        "disp_max_mm": round(float(disp_mm.max()), 3),
    }
    if hygiene_stats is not None:
        stats["hygiene"] = hygiene_stats
    if verbose:
        print(
            f"[wrap_mpfb2] done in {stats['elapsed_s']:.2f}s | cov={stats['valid_coverage']*100:.1f}% "
            f"| corr_med={stats['final_corr_median_mm']:.2f}mm | disp mean/p95/max="
            f"{stats['disp_mean_mm']:.2f}/{stats['disp_p95_mm']:.2f}/{stats['disp_max_mm']:.2f}mm",
            flush=True,
        )
    return verts.astype(np.float32), stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Wrap fixed-topology MPFB2 head onto any 3D prior mesh.")
    ap.add_argument("--base", required=True, help="Path to base_hd_head.npz")
    ap.add_argument("--target", required=True, help="Path to target prior mesh (.glb/.obj/.ply/.npz)")
    ap.add_argument("--out", required=True, help="Output wrapped .npz path")
    ap.add_argument("--landmark-map", default=None, help="Optional landmark_map.json for MediaPipe 468 alignment")
    ap.add_argument("--work-dir", default=None, help="Scratch directory for Blender front render")
    ap.add_argument("--no-blender-lm", action="store_true", help="Skip Blender landmark render and use Sim(3) ICP")
    ap.add_argument("--no-align", action="store_true", help="Target is already aligned to base_hd_head")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--sym", type=float, default=0.0, help="Optional bilateral symmetry weight [0..1]")
    ap.add_argument("--clean-si", action="store_true", help="Untangle any rest-pose self-intersections")
    ap.add_argument("--transfer-morphs", action="store_true", help="Transfer ARKit/viseme morphs via DeformationTransfer")
    args = ap.parse_args()

    base = np.load(args.base, allow_pickle=True)
    V0 = base["verts"].astype(np.float64)
    F = base["faces"].astype(np.int64)
    hw = base["head_weight"].astype(np.float64)
    stiff = base["stiffness"].astype(np.float64) if "stiffness" in base else np.zeros(len(V0), np.float64)

    t_v, t_f = load_target_mesh(args.target)
    lm_map = json.loads(pathlib.Path(args.landmark_map).read_text(encoding="utf-8")) if args.landmark_map else None
    work_dir = pathlib.Path(args.work_dir) if args.work_dir else pathlib.Path(args.out).parent / "_wrap_work"

    if args.no_align:
        t_aligned, align_info = t_v, {"method": "pre_aligned"}
    else:
        t_aligned, align_info = align_prior_to_base(
            args.target,
            t_v,
            t_f,
            V0,
            F,
            hw,
            landmark_map=lm_map,
            work_dir=work_dir,
            allow_blender_lm=not args.no_blender_lm,
        )
    print(f"[wrap_mpfb2] alignment: { {k: v for k, v in align_info.items() if k not in ('lm_base_idx', 'lm_target_3d', 'R', 't')} }", flush=True)

    V_wrap, stats = wrap_mpfb2_head(
        V0,
        F,
        hw,
        stiff,
        t_aligned,
        t_f,
        align_info=align_info,
        landmark_map=lm_map,
        iterations=args.iters,
        symmetry_weight=args.sym,
        clean_self_intersections=args.clean_si,
    )

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, Any] = {
        "verts": V_wrap,
        "faces": base["faces"],
        "head_weight": base["head_weight"],
    }
    if "tri_uvs" in base:
        save_dict["tri_uvs"] = base["tri_uvs"]
    if args.transfer_morphs and "morph_deltas" in base and "morph_names" in base:
        from moppet.stages.deformation_transfer import DeformationTransferSolver

        dt_solver = DeformationTransferSolver(V0, V_wrap, F, anchor_mask=(hw < 0.05).astype(np.float64))
        save_dict["morph_names"] = base["morph_names"]
        save_dict["morph_deltas"] = dt_solver.transfer_all_morphs(base["morph_deltas"])
    np.savez(out_p, **save_dict)

    meta_p = out_p.with_suffix(".wrap.json")
    clean_align = {k: v for k, v in align_info.items() if k not in ("lm_base_idx", "lm_target_3d")}
    meta_p.write_text(json.dumps({"align": clean_align, "stats": stats}, indent=2), encoding="utf-8")
    print(f"[wrap_mpfb2] saved {out_p} and {meta_p}", flush=True)


if __name__ == "__main__":
    main()
