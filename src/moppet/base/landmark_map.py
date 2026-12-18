"""One-time per-base-topology 478 MediaPipe landmark -> barycentric face map builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from moppet.core.blender_runner import run_blender_script
from moppet.schema import BaseTopologyManifest


def ray_triangles_intersect(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> tuple[int, tuple[float, float, float]] | None:
    """Vectorized Moller-Trumbore ray-mesh intersection returning nearest hit (face_idx, (u, v, w))."""
    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(ray_dir[None, :], e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    valid = np.abs(det) > 1e-9
    if not np.any(valid):
        return None

    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]
    tvec = ray_origin[None, :] - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    v = np.einsum("ij,ij->i", ray_dir[None, :], qvec) * inv_det
    t = np.einsum("ij,ij->i", e2, qvec) * inv_det

    hit = valid & (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.0 + 1e-5) & (t > 1e-5)
    if not np.any(hit):
        return None

    hit_indices = np.nonzero(hit)[0]
    best_local = int(np.argmin(t[hit_indices]))
    fidx = int(hit_indices[best_local])
    bu = float(np.clip(u[fidx], 0.0, 1.0))
    bv = float(np.clip(v[fidx], 0.0, 1.0))
    bw = float(max(0.0, 1.0 - bu - bv))
    s = bu + bv + bw
    # Note: point = w*v0 + u*v1 + v*v2 -> return (w, u, v) aligned with (v0, v1, v2)
    return fidx, (bw / s, bu / s, bv / s)


def _nearest_surface_bary(
    pt: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
) -> tuple[int, tuple[float, float, float]]:
    """Fallback: snap point to nearest triangle centroid / vertex barycentric."""
    d2 = np.sum((verts - pt[None, :]) ** 2, axis=1)
    v_idx = int(np.argmin(d2))
    hits = np.nonzero(faces == v_idx)
    if len(hits[0]) == 0:
        return 0, (1.0, 0.0, 0.0)
    fidx = int(hits[0][0])
    corner = int(hits[1][0])
    bary = [0.0, 0.0, 0.0]
    bary[corner] = 1.0
    return fidx, (bary[0], bary[1], bary[2])


def project_2d_landmarks_to_barycentrics(
    landmarks_2d: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R_cam_to_world: np.ndarray,
    cam_origin_world: np.ndarray,
) -> dict[str, Any]:
    """Ray-cast (N, 2) pixel landmarks through a calibrated camera onto (verts, faces)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    K_inv = np.linalg.inv(K)

    face_indices: list[int] = []
    bary_coords: list[list[float]] = []
    hit_flags: list[bool] = []

    # Precompute head centroid (top 25cm) so missed eye/mouth aperture rays snap to the eyelid/lip rim,
    # never the full-body pelvis mean!
    z_top = float(verts[:, 2].max())
    head_mask = verts[:, 2] > (z_top - 0.26)
    head_c = verts[head_mask].mean(axis=0) if np.any(head_mask) else verts.mean(axis=0)
    # Front-most head face plane depth for aperture snaps
    head_verts_idx = np.flatnonzero(head_mask) if np.any(head_mask) else np.arange(len(verts))
    front_y = float(np.percentile(verts[head_verts_idx, 1], 12))
    eye_plane_pt = np.array([head_c[0], front_y, head_c[2]], dtype=np.float64)

    for px, py in landmarks_2d:
        ray_cam = K_inv @ np.array([float(px), float(py), 1.0], dtype=np.float64)
        ray_world = R_cam_to_world @ ray_cam
        ray_world /= np.linalg.norm(ray_world) + 1e-12
        hit = ray_triangles_intersect(cam_origin_world, ray_world, v0, v1, v2)
        if hit is not None:
            fidx, bary = hit
            face_indices.append(fidx)
            bary_coords.append([float(bary[0]), float(bary[1]), float(bary[2])])
            hit_flags.append(True)
        else:
            # Project onto anterior head plane depth and snap to nearest front-head vertex (e.g. eyelid rim)
            depth = float(np.dot(eye_plane_pt - cam_origin_world, ray_world))
            pt = cam_origin_world + max(depth, 0.1) * ray_world
            fidx, bary = _nearest_surface_bary(pt, verts, faces)
            face_indices.append(fidx)
            bary_coords.append([float(bary[0]), float(bary[1]), float(bary[2])])
            hit_flags.append(False)

    return {
        "count": len(face_indices),
        "face_idx": face_indices,
        "bary": bary_coords,
        "ray_hit": hit_flags,
        "hit_rate": float(np.mean(hit_flags)) if hit_flags else 0.0,
    }


def detect_mediapipe_landmarks_2d(image_path: Path, model_path: Path | None = None) -> np.ndarray | None:
    """Detect 478 MediaPipe landmarks if mediapipe + model_asset are available, else return None."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except Exception:
        return None

    if model_path is None or not Path(model_path).exists():
        return None

    base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
    opts = mp_vision.FaceLandmarkerOptions(base_options=base_opts, num_faces=1)
    detector = mp_vision.FaceLandmarker.create_from_options(opts)
    mp_img = mp.Image.create_from_file(str(image_path))
    res = detector.detect(mp_img)
    if not res.face_landmarks:
        return None
    h, w = mp_img.height, mp_img.width
    return np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], dtype=np.float32)


def generate_canonical_anatomical_landmarks_2d(
    verts: np.ndarray,
    eye_left: np.ndarray,
    eye_right: np.ndarray,
    K: np.ndarray,
    R_world_to_cam: np.ndarray,
    t_world_to_cam: np.ndarray,
) -> np.ndarray:
    """Deterministic 68-point canonical facial anchor projection when MediaPipe model is absent.

    Produces repeatable eye rings, brows, nose bridge/tip/alae, lip contours, and jawline points
    anchored to the head bounding anatomy so pipelines & unit tests remain 100% functional offline.
    """
    ipd = float(np.linalg.norm(eye_left - eye_right))
    eye_mid = 0.5 * (eye_left + eye_right)
    # Character faces -Y, left is +X, up is +Z
    pts_3d: list[np.ndarray] = []

    # Jawline (17 points from right ear to chin to left ear)
    for k in range(17):
        ang = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 17)[k]
        x = np.sin(ang) * ipd * 1.05
        z = eye_mid[2] - ipd * (0.25 + 1.12 * np.cos(ang))
        y = eye_mid[1] + ipd * (0.55 - 0.50 * np.cos(ang))
        pts_3d.append(np.array([x, y, z]))

    # Right & left brows (5 + 5)
    for sign in (-1.0, 1.0):
        for k in range(5):
            u = k / 4.0
            x = sign * ipd * (0.18 + 0.52 * u)
            z = eye_mid[2] + ipd * (0.26 + 0.08 * np.sin(u * np.pi))
            y = eye_mid[1] - ipd * 0.25
            pts_3d.append(np.array([x, y, z]))

    # Nose bridge (4) + base (5)
    for k in range(4):
        u = k / 3.0
        pts_3d.append(np.array([0.0, eye_mid[1] - ipd * (0.22 + 0.25 * u), eye_mid[2] - ipd * 0.45 * u]))
    for k in range(5):
        u = (k - 2) / 2.0
        pts_3d.append(np.array([u * ipd * 0.28, eye_mid[1] - ipd * 0.32, eye_mid[2] - ipd * 0.56]))

    # Right & left eye rings (6 + 6)
    for eye_c, sign in ((eye_right, -1.0), (eye_left, 1.0)):
        for k in range(6):
            ang = 2.0 * np.pi * k / 6.0
            pts_3d.append(
                eye_c
                + np.array([
                    np.cos(ang) * ipd * 0.22 * sign,
                    -ipd * 0.14,
                    np.sin(ang) * ipd * 0.09,
                ])
            )

    # Outer & inner lips (12 + 8)
    mouth_c = np.array([0.0, eye_mid[1] - ipd * 0.28, eye_mid[2] - ipd * 0.90])
    for n, rx, rz in ((12, 0.42, 0.14), (8, 0.30, 0.06)):
        for k in range(n):
            ang = 2.0 * np.pi * k / n
            pts_3d.append(mouth_c + np.array([np.cos(ang) * ipd * rx, -ipd * 0.04, np.sin(ang) * ipd * rz]))

    arr3 = np.asarray(pts_3d, dtype=np.float64)
    cam_pts = (arr3 @ R_world_to_cam.T) + t_world_to_cam[None, :]
    proj = cam_pts @ K.T
    uv = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-6)
    return uv.astype(np.float32)


def build_base_landmark_map(
    manifest: BaseTopologyManifest,
    out_path: Path,
    mediapipe_model_path: Path | None = None,
) -> Path:
    """Render neutral base head from calibrated front camera and bake landmark barycentric JSON."""
    out_path = Path(out_path).resolve()
    work_dir = out_path.parent
    work_dir.mkdir(parents=True, exist_ok=True)

    # The MPFB2 HD topology is fixed (same vertex/face ids for every subject), and the head template is identical across subjects. Re-detecting MediaPipe on a
    # render of each build is fragile (drooped lashes shifted the eyelid rays onto the inner socket, and inner-lip rays passed through the mouth slit onto the neck),
    # so a canonical, validated (face_idx, bary) map is reused whenever the topology matches. Validated by eval/blendshape_checks.py (eyeBlink/mouth closure).
    canon = Path(__file__).resolve().parents[3] / "assets" / "landmark_map_mpfb2_hd_canonical.json"
    if canon.exists():
        _hd = np.load(manifest.head_npz_path)
        _c = json.loads(canon.read_text(encoding="utf-8"))
        if int(len(_hd["verts"])) == int(_c.get("vertex_count", -1)) and int(len(_hd["faces"])) == int(_c.get("face_count", -1)):
            _c["source"] = "canonical_reuse"; _c["adapter_id"] = manifest.adapter_id
            out_path.write_text(json.dumps(_c, indent=2), encoding="utf-8")
            return out_path

    render_path = work_dir / "_neutral_front_ref.png"
    res = run_blender_script(
        "render_neutral_head.py",
        {
            "blend_path": manifest.blend_path,
            "out_image": str(render_path),
            "resolution": 1024,
        },
        work_dir,
        factory_startup=True,
        timeout_s=120,
    )
    cam = res.payload
    K = np.asarray(cam["K"], dtype=np.float64)
    R_w2c = np.asarray(cam["R_world_to_cam"], dtype=np.float64)
    t_w2c = np.asarray(cam["t_world_to_cam"], dtype=np.float64)
    R_c2w = R_w2c.T
    cam_origin = -R_c2w @ t_w2c

    head_data = np.load(manifest.head_npz_path)
    verts = head_data["verts"].astype(np.float64)
    faces = head_data["faces"].astype(np.int64)

    lm_2d = detect_mediapipe_landmarks_2d(render_path, mediapipe_model_path)
    source = "mediapipe_478"
    if lm_2d is None:
        source = "canonical_68"
        eye_l = np.asarray(manifest.eye_sockets["left"].center, dtype=np.float64)
        eye_r = np.asarray(manifest.eye_sockets["right"].center, dtype=np.float64)
        lm_2d = generate_canonical_anatomical_landmarks_2d(verts, eye_l, eye_r, K, R_w2c, t_w2c)

    bary_map = project_2d_landmarks_to_barycentrics(lm_2d, verts, faces, K, R_c2w, cam_origin)
    bary_map["source"] = source
    bary_map["adapter_id"] = manifest.adapter_id
    bary_map["vertex_count"] = int(len(verts))
    bary_map["face_count"] = int(len(faces))

    out_path.write_text(json.dumps(bary_map, indent=2), encoding="utf-8")
    return out_path
