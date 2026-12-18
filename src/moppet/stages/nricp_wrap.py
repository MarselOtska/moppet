"""Stage 2A: Coarse 3D target mesh alignment & stiffness-scheduled Non-Rigid ICP (SciPy sparse solver)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from moppet.core.mesh_io import compute_vertex_normals, read_glb


def load_glb_positions_and_faces(glb_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read merged triangle mesh (verts [N,3], faces [F,3]) directly from any binary glTF (.glb)."""
    gltf, bin_bytes = read_glb(glb_path)
    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])

    comp_dtypes = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def read_accessor(idx: int) -> np.ndarray:
        acc = accessors[idx]
        bv = buffer_views[acc["bufferView"]]
        dtype = comp_dtypes[acc["componentType"]]
        n_comp = type_counts[acc["type"]]
        count = acc["count"]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride")
        item_bytes = np.dtype(dtype).itemsize * n_comp
        if stride and stride != item_bytes:
            arr = np.empty((count, n_comp), dtype=dtype)
            for i in range(count):
                s = offset + i * stride
                arr[i] = np.frombuffer(bin_bytes, dtype=dtype, count=n_comp, offset=s)
            return arr
        raw = np.frombuffer(bin_bytes, dtype=dtype, count=count * n_comp, offset=offset)
        return raw.reshape((count, n_comp)) if n_comp > 1 else raw

    def _node_local_matrix(node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
        M = np.eye(4, dtype=np.float64)
        if "scale" in node:
            sx, sy, sz = node["scale"]
            M = np.diag([sx, sy, sz, 1.0]) @ M
        if "rotation" in node:
            qx, qy, qz, qw = node["rotation"]
            n = max(float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)), 1e-12)
            qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
            R = np.array(
                [
                    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), 0.0],
                    [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), 0.0],
                    [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            M = R @ M
        if "translation" in node:
            tx, ty, tz = node["translation"]
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [tx, ty, tz]
            M = T @ M
        return M

    nodes = gltf.get("nodes", [])
    mesh_world_mats: dict[int, list[np.ndarray]] = {}
    if nodes:
        child_set = {c for nd in nodes for c in nd.get("children", [])}
        scenes = gltf.get("scenes", [])
        if scenes:
            roots = list(scenes[gltf.get("scene", 0)].get("nodes", []))
        else:
            roots = [i for i in range(len(nodes)) if i not in child_set]

        def _walk(ni: int, parent_m: np.ndarray) -> None:
            nd = nodes[ni]
            wm = parent_m @ _node_local_matrix(nd)
            if "mesh" in nd:
                mesh_world_mats.setdefault(int(nd["mesh"]), []).append(wm)
            for ci in nd.get("children", []):
                _walk(int(ci), wm)

        for ri in roots:
            _walk(int(ri), np.eye(4, dtype=np.float64))

    all_v = []
    all_f = []
    v_offset = 0
    for mesh_idx, mesh in enumerate(gltf.get("meshes", [])):
        world_mats = mesh_world_mats.get(mesh_idx, [np.eye(4, dtype=np.float64)])
        for wm in world_mats:
            for prim in mesh.get("primitives", []):
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                v = read_accessor(attrs["POSITION"]).astype(np.float64)
                # W-435: apply glTF node world transform before converting Y-up -> Z-up
                v = (v @ wm[:3, :3].T) + wm[:3, 3][None, :]
                # Convert glTF Y-up -> moppet/Blender Z-up: (x, y, z)_gltf -> (x, -z, y)_zup
                v_zup = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=-1)
                if "indices" in prim:
                    f = read_accessor(prim["indices"]).astype(np.int64).reshape(-1, 3) + v_offset
                else:
                    f = np.arange(v_offset, v_offset + len(v), dtype=np.int64).reshape(-1, 3)
                all_v.append(v_zup)
                all_f.append(f)
                v_offset += len(v)

    if not all_v:
        raise ValueError(f"No mesh primitives found in {glb_path}")
    return np.concatenate(all_v, axis=0), np.concatenate(all_f, axis=0)


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute optimal similarity transform (scale s, rotation R, translation t) mapping src -> dst."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float(np.mean(np.sum(xs ** 2, axis=1)))
    cov = (xd.T @ xs) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    s = float(np.sum(D * np.diag(S)) / max(var_s, 1e-12))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def build_uniform_laplacian(n_verts: int, faces: np.ndarray) -> sparse.csc_matrix:
    """Build sparse graph Laplacian matrix L (N x N) over mesh edges."""
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    edges = np.vstack([edges, edges[:, ::-1]])
    rows, cols = edges[:, 0], edges[:, 1]
    adj = sparse.coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_verts, n_verts)).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = 1.0 / np.maximum(deg, 1.0)
    L = sparse.eye(n_verts, format="csc") - sparse.diags(inv_deg) @ adj.tocsc()
    return L


def align_target_head_to_base(
    target_verts: np.ndarray,
    base_head_verts: np.ndarray,
) -> np.ndarray:
    """Roughly align a 3D target head mesh to the base head bounding box before N-RICP."""
    t_min, t_max = target_verts.min(axis=0), target_verts.max(axis=0)
    b_min, b_max = base_head_verts.min(axis=0), base_head_verts.max(axis=0)
    t_span = np.maximum(t_max - t_min, 1e-5)
    b_span = np.maximum(b_max - b_min, 1e-5)
    scale = float(np.median(b_span / t_span))
    t_center = 0.5 * (t_min + t_max)
    b_center = 0.5 * (b_min + b_max)
    return (target_verts - t_center) * scale + b_center


def align_target_head_by_landmarks(
    target_glb_path: str | Path,
    target_verts: np.ndarray,
    target_faces: np.ndarray,
    base_verts: np.ndarray,
    base_faces: np.ndarray,
    landmark_map: dict | None,
    work_dir: Path,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Align a Pixal3D/TRELLIS.2 head GLB onto the base head via MediaPipe 478 Umeyama similarity.

    Returns (aligned_target_verts, skin_only_vertex_mask) so hair & shoulder geometry on Pixal3D
    NEVER pulls skin vertices during N-RICP!
    """
    from moppet.base.landmark_map import detect_mediapipe_landmarks_2d, project_2d_landmarks_to_barycentrics
    from moppet.core.blender_runner import run_blender_script
    from moppet.core.paths import find_mediapipe_face_model

    mp_model = find_mediapipe_face_model()
    if landmark_map is None or mp_model is None or landmark_map.get("count", 0) < 468:
        return align_target_head_to_base(target_verts, base_verts), None

    render_img = work_dir / "_pixal3d_front.png"
    res = run_blender_script(
        "render_target_glb_front.py",
        {"glb_path": str(Path(target_glb_path).resolve()), "out_image": str(render_img), "resolution": 768},
        work_dir,
        factory_startup=True,
        timeout_s=120,
    )
    lm_2d = detect_mediapipe_landmarks_2d(render_img, mp_model)
    if lm_2d is None or len(lm_2d) < 468:
        return align_target_head_to_base(target_verts, base_verts), None

    cam = res.payload
    K = np.asarray(cam["K"], dtype=np.float64)
    R_w2c = np.asarray(cam["R_world_to_cam"], dtype=np.float64)
    t_w2c = np.asarray(cam["t_world_to_cam"], dtype=np.float64)
    R_c2w = R_w2c.T
    cam_origin = -R_c2w @ t_w2c

    t_bary = project_2d_landmarks_to_barycentrics(lm_2d[:468], target_verts, target_faces, K, R_c2w, cam_origin)
    t_f = np.asarray(t_bary["face_idx"], dtype=np.int64)
    t_b = np.asarray(t_bary["bary"], dtype=np.float64)
    t_hits = np.asarray(t_bary["ray_hit"], dtype=bool)

    b_f = np.asarray(landmark_map["face_idx"][:468], dtype=np.int64)
    b_b = np.asarray(landmark_map["bary"][:468], dtype=np.float64)
    b_hits = np.asarray(landmark_map.get("ray_hit", [True] * 468)[:468], dtype=bool)

    ok = t_hits & b_hits
    if np.sum(ok) < 40:
        return align_target_head_to_base(target_verts, base_verts), None

    src_lm = (target_verts[target_faces[t_f[ok]]] * t_b[ok, :, None]).sum(axis=1)
    dst_lm = (base_verts[base_faces[b_f[ok]]] * b_b[ok, :, None]).sum(axis=1)
    s, R, t = umeyama_similarity(src_lm, dst_lm)
    aligned = (s * (target_verts @ R.T)) + t[None, :]

    # Keep only clean central face-region vertices (strictly excluding Pixal3D's noisy ears, hair clumps, and shirt!)
    # Ear/temple hair overlap on Pixal3D starts around |x| > 0.068 -> clamp margin tightly so zero bulbous lumps transfer!
    lm_min = dst_lm.min(axis=0) - np.array([0.012, 0.025, 0.016])
    lm_max = dst_lm.max(axis=0) + np.array([0.012, 0.032, 0.018])
    face_skin_mask = np.all((aligned >= lm_min[None, :]) & (aligned <= lm_max[None, :]), axis=1)
    return aligned, face_skin_mask


def non_rigid_icp_wrap(
    base_verts: np.ndarray,
    base_faces: np.ndarray,
    target_verts: np.ndarray,
    target_faces: np.ndarray,
    stiffness: np.ndarray,
    head_weight: np.ndarray,
    *,
    target_valid_mask: np.ndarray | None = None,
    iterations: int = 6,
    max_corr_dist_m: float = 0.018,
    normal_cos_min: float = 0.55,
) -> np.ndarray:
    """Coarse-to-fine stiffness-scheduled 3D Non-Rigid ICP on the head sub-mesh."""
    verts = base_verts.astype(np.float64).copy()
    active_mask = head_weight > 0.01
    active_idx = np.nonzero(active_mask)[0]
    if len(active_idx) == 0:
        return verts.astype(np.float32)

    global_to_local = np.full(len(verts), -1, dtype=np.int64)
    global_to_local[active_idx] = np.arange(len(active_idx))
    f_in = active_mask[base_faces[:, 0]] & active_mask[base_faces[:, 1]] & active_mask[base_faces[:, 2]]
    sub_faces = global_to_local[base_faces[f_in]]

    sub_v = verts[active_idx].copy()
    sub_stiff = np.clip(stiffness[active_idx].astype(np.float64), 0.0, 1.0)
    sub_hw = np.clip(head_weight[active_idx].astype(np.float64), 0.0, 1.0)

    if np.linalg.norm(target_verts.mean(axis=0) - sub_v.mean(axis=0)) > 0.25:
        target_verts = align_target_head_to_base(target_verts, sub_v)

    t_normals = compute_vertex_normals(target_verts, target_faces)
    if target_valid_mask is not None and np.sum(target_valid_mask) > 200:
        t_v_use = target_verts[target_valid_mask]
        t_n_use = t_normals[target_valid_mask]
    else:
        t_v_use = target_verts
        t_n_use = t_normals

    tree = cKDTree(t_v_use)
    L = build_uniform_laplacian(len(sub_v), sub_faces)
    LtL = (L.T @ L).tocsc()

    # Coarse-to-fine Laplacian schedule acting on DISPLACEMENTS (preserves template fine curvature; W-414)
    from scipy.sparse.linalg import splu
    lap_weights = np.geomspace(60.0, 14.0, max(iterations, 1))
    anchor_base = 0.45 + 6.0 * (sub_stiff ** 2)
    x0_sub = verts[active_idx].copy()
    LtL_x0 = LtL @ x0_sub

    for it in range(iterations):
        cur_normals = compute_vertex_normals(sub_v, sub_faces)
        dists, nn_idx = tree.query(sub_v, k=1)
        cos_n = np.sum(cur_normals * t_n_use[nn_idx], axis=1)
        valid = (dists < max_corr_dist_m) & (cos_n > normal_cos_min) & (sub_stiff < 0.70)

        w_data = np.where(valid, (1.0 - sub_stiff) * sub_hw, 0.0)
        W_data = sparse.diags(w_data, format="csc")
        W_anch = sparse.diags(anchor_base, format="csc")
        lam_it = float(lap_weights[it])
        A = W_data + W_anch + lam_it * LtL

        rhs = (w_data[:, None] * t_v_use[nn_idx]) + (anchor_base[:, None] * x0_sub) + (lam_it * LtL_x0)
        lu = splu(A)
        solved = lu.solve(rhs)
        sub_v = 0.40 * sub_v + 0.60 * solved

    delta = (sub_v - verts[active_idx]) * sub_hw[:, None]
    # Enforce strict bilateral symmetry on N-RICP delta (kills asymmetric hair/cheek lumps from Pixal3D!)
    base_sub = verts[active_idx]
    sym_tree = cKDTree(base_sub)
    mir_query = base_sub.copy()
    mir_query[:, 0] = -mir_query[:, 0]
    _, mir_idx = sym_tree.query(mir_query, k=1)
    delta_mir = delta[mir_idx].copy()
    delta_mir[:, 0] = -delta_mir[:, 0]
    delta = 0.5 * (delta + delta_mir)

    for _ in range(2):
        delta = delta - 0.28 * (L @ delta)
    mag = np.linalg.norm(delta, axis=1, keepdims=True)
    delta *= np.minimum(1.0, 0.014 / np.maximum(mag, 1e-8))
    verts[active_idx] += delta
    return verts.astype(np.float32)
