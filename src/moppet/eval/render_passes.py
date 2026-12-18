"""Multi-Pass ControlNet / ComfyUI Renderer (CPU deterministic software rasterizer + Blender backend).

Produces pixel-aligned passes per camera view:
  - `beauty`: 3-point studio lit RGBA PNG
  - `normal`: OpenGL camera-space normal map PNG (`+X right, +Y up, +Z toward viewer`)
  - `depth16`: 16-bit unsigned single-channel PNG (`uint16`)
  - `canny`: Combined beauty + depth + normal edge pass PNG
  - `openpose`: COCO-18 2D keypoint & colored limb PNG + ControlNet-format `openpose.json`
  - `material_id`: Distinct high-contrast flat ID mask PNG
  - `silhouette_xor`: Green=match, Red=ref-only, Blue=mesh-only XOR comparison PNG + exact IoU
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

from moppet.core.blender_runner import run_blender_script
from moppet.core.mesh_io import compute_vertex_normals
from moppet.rig.rust_ops import project_points_pinhole

RENDER_PASS_KINDS: tuple[str, ...] = (
    "beauty",
    "normal",
    "depth16",
    "canny",
    "openpose",
    "material_id",
    "silhouette_xor",
)

# Canonical OpenPose COCO-18 keypoint names
COCO18_JOINT_NAMES: tuple[str, ...] = (
    "nose",
    "neck",
    "r_shoulder",
    "r_elbow",
    "r_wrist",
    "l_shoulder",
    "l_elbow",
    "l_wrist",
    "r_hip",
    "r_knee",
    "r_ankle",
    "l_hip",
    "l_knee",
    "l_ankle",
    "r_eye",
    "l_eye",
    "r_ear",
    "l_ear",
)

# OpenPose COCO-18 limb connectivity & official RGB colors
COCO18_LIMBS: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (1, 2, (255, 0, 0)),
    (1, 5, (255, 85, 0)),
    (2, 3, (255, 170, 0)),
    (3, 4, (255, 255, 0)),
    (5, 6, (170, 255, 0)),
    (6, 7, (85, 255, 0)),
    (1, 8, (0, 255, 0)),
    (8, 9, (0, 255, 85)),
    (9, 10, (0, 255, 170)),
    (1, 11, (0, 255, 255)),
    (11, 12, (0, 170, 255)),
    (12, 13, (0, 85, 255)),
    (1, 0, (0, 0, 255)),
    (0, 14, (85, 0, 255)),
    (14, 16, (170, 0, 255)),
    (0, 15, (255, 0, 255)),
    (15, 17, (255, 0, 170)),
)

# Distinct high-contrast material ID RGB palette
_MATERIAL_ID_PALETTE: tuple[tuple[int, int, int], ...] = (
    (230, 85, 85),
    (75, 195, 115),
    (75, 135, 235),
    (235, 190, 65),
    (195, 95, 225),
    (65, 205, 210),
    (240, 135, 60),
    (150, 215, 70),
    (235, 105, 175),
    (115, 120, 240),
    (185, 155, 110),
    (110, 195, 170),
)

_COCO18_JOINT_ALIASES: dict[str, tuple[str, ...]] = {
    "nose": ("nose", "head_nose"),
    "neck": ("neck", "neck_01", "neck1"),
    "r_shoulder": ("r_shoulder", "upperarm_r", "shoulder_r", "rightarm"),
    "r_elbow": ("r_elbow", "forearm_r", "lowerarm_r", "rightforearm"),
    "r_wrist": ("r_wrist", "hand_r", "wrist_r", "righthand"),
    "l_shoulder": ("l_shoulder", "upperarm_l", "shoulder_l", "leftarm"),
    "l_elbow": ("l_elbow", "forearm_l", "lowerarm_l", "leftforearm"),
    "l_wrist": ("l_wrist", "hand_l", "wrist_l", "lefthand"),
    "r_hip": ("r_hip", "thigh_r", "upperleg_r", "rightupleg"),
    "r_knee": ("r_knee", "calf_r", "lowerleg_r", "rightleg"),
    "r_ankle": ("r_ankle", "foot_r", "ankle_r", "rightfoot"),
    "l_hip": ("l_hip", "thigh_l", "upperleg_l", "leftupleg"),
    "l_knee": ("l_knee", "calf_l", "lowerleg_l", "leftleg"),
    "l_ankle": ("l_ankle", "foot_l", "ankle_l", "leftfoot"),
    "r_eye": ("r_eye", "eye_r", "righteye"),
    "l_eye": ("l_eye", "eye_l", "lefteye"),
    "r_ear": ("r_ear", "ear_r"),
    "l_ear": ("l_ear", "ear_l"),
}


def make_orbit_camera(
    target: Sequence[float] | np.ndarray,
    *,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    distance: float = 2.6,
    fov_deg: float = 36.0,
    res: tuple[int, int] = (512, 512),
) -> dict[str, Any]:
    """Build an OpenCV pinhole camera dict `(K, R, t, width, height)` orbiting `target` in Z-up world.

    `azimuth_deg = 0` sits at `-Y` looking toward `+Y` (canonical front view in moppet).
    """
    w, h = int(res[0]), int(res[1])
    tgt = np.asarray(target, dtype=np.float64).ravel()[:3]
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)

    # Camera position in Z-up world (az=0 -> -Y front; az=+90 -> +X side)
    cam_pos = tgt + distance * np.array(
        [
            math.cos(el) * math.sin(az),
            -math.cos(el) * math.cos(az),
            math.sin(el),
        ],
        dtype=np.float64,
    )

    z_cam = tgt - cam_pos
    z_cam /= max(float(np.linalg.norm(z_cam)), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_cam, world_up))) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    x_cam = np.cross(z_cam, world_up)
    x_cam /= max(float(np.linalg.norm(x_cam)), 1e-12)
    y_cam = np.cross(z_cam, x_cam)  # points downward in OpenCV image space
    y_cam /= max(float(np.linalg.norm(y_cam)), 1e-12)

    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ cam_pos
    fy = 0.5 * h / math.tan(math.radians(fov_deg) * 0.5)
    fx = fy
    K = np.array(
        [
            [fx, 0.0, 0.5 * w],
            [0.0, fy, 0.5 * h],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return {
        "K": K.tolist(),
        "R": R.tolist(),
        "t": t.tolist(),
        "width": w,
        "height": h,
    }


def default_turnaround_cameras(
    verts: np.ndarray,
    *,
    res: tuple[int, int] = (512, 512),
    views: Sequence[str] = ("front", "three_quarter_right", "profile_right", "back"),
    fov_deg: float = 36.0,
) -> dict[str, dict[str, Any]]:
    """Build standard turnaround OpenCV cameras cleanly framing `verts`."""
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    center = 0.5 * (bmin + bmax)
    span = float(np.max(bmax - bmin))
    dist = max(span / (2.0 * math.tan(math.radians(fov_deg) * 0.5)) * 1.28, 0.35)

    az_map = {
        "front": 0.0,
        "three_quarter_right": 35.0,
        "three_quarter_left": -35.0,
        "profile_right": 90.0,
        "profile_left": -90.0,
        "back": 180.0,
    }
    cams: dict[str, dict[str, Any]] = {}
    for vn in views:
        az = az_map.get(vn, 0.0)
        cams[vn] = make_orbit_camera(center, azimuth_deg=az, elevation_deg=0.0, distance=dist, fov_deg=fov_deg, res=res)
    return cams


def _scale_camera_to_res(cam: Mapping[str, Any], res: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w_t, h_t = int(res[0]), int(res[1])
    K = np.asarray(cam["K"], dtype=np.float64).reshape(3, 3).copy()
    R = np.asarray(cam["R"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(cam["t"], dtype=np.float64).ravel()[:3]
    cw = float(cam.get("width", w_t))
    ch = float(cam.get("height", h_t))
    if cw > 0 and ch > 0 and (abs(cw - w_t) > 1e-3 or abs(ch - h_t) > 1e-3):
        sx = w_t / cw
        sy = h_t / ch
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
    return K, R, t


def _rasterize_buffers(
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    res: tuple[int, int],
    *,
    vert_colors: np.ndarray | None = None,
    material_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Deterministic per-pixel Z-buffered barycentric software rasterizer."""
    w, h = int(res[0]), int(res[1])
    v = np.ascontiguousarray(verts, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.uint32)
    n_v = len(v)
    n_f = len(f)

    vn_world = compute_vertex_normals(v, f).astype(np.float64)
    # Camera-space normals converted to OpenGL view frame (+X right, +Y up, +Z toward camera)
    vn_cam = vn_world @ R.T
    vn_gl = np.column_stack([vn_cam[:, 0], -vn_cam[:, 1], -vn_cam[:, 2]])
    n_len = np.linalg.norm(vn_gl, axis=1, keepdims=True)
    vn_gl = np.where(n_len > 1e-12, vn_gl / np.maximum(n_len, 1e-12), np.array([0.0, 0.0, 1.0]))

    uv, depth = project_points_pinhole(v, K, R, t)
    uv64 = uv.astype(np.float64)
    z64 = depth.astype(np.float64)

    if vert_colors is not None:
        vc = np.asarray(vert_colors, dtype=np.float64).reshape(n_v, 3)
        if vc.max() > 1.5:
            vc = vc / 255.0
        vc = np.clip(vc, 0.0, 1.0)
    else:
        vc = np.tile(np.array([[0.76, 0.72, 0.70]], dtype=np.float64), (n_v, 1))

    if material_ids is not None:
        mid = np.asarray(material_ids, dtype=np.int32).ravel()
        if mid.size == n_v:
            face_mid = mid[f[:, 0]]
        elif mid.size == n_f:
            face_mid = mid
        else:
            raise ValueError(f"material_ids length ({mid.size}) must match n_verts ({n_v}) or n_faces ({n_f})")
    else:
        face_mid = np.zeros(n_f, dtype=np.int32)

    zbuf = np.full((h, w), np.inf, dtype=np.float64)
    normal_buf = np.zeros((h, w, 3), dtype=np.float64)
    normal_buf[..., 2] = 1.0
    albedo_buf = np.zeros((h, w, 3), dtype=np.float64)
    mat_buf = np.full((h, w), -1, dtype=np.int32)
    mask_buf = np.zeros((h, w), dtype=bool)

    xs_grid = np.arange(w, dtype=np.float64) + 0.5
    ys_grid = np.arange(h, dtype=np.float64) + 0.5

    # Extract per-triangle screen coords
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    z0, z1, z2 = z64[i0], z64[i1], z64[i2]
    p0, p1, p2 = uv64[i0], uv64[i1], uv64[i2]

    for fi in range(n_f):
        za, zb, zc = float(z0[fi]), float(z1[fi]), float(z2[fi])
        if za <= 1e-4 or zb <= 1e-4 or zc <= 1e-4:
            continue

        x0, y0 = float(p0[fi, 0]), float(p0[fi, 1])
        x1, y1 = float(p1[fi, 0]), float(p1[fi, 1])
        x2, y2 = float(p2[fi, 0]), float(p2[fi, 1])

        area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area2) < 1e-6:
            continue

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(w - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(h - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        px = xs_grid[min_x : max_x + 1][None, :]
        py = ys_grid[min_y : max_y + 1][:, None]

        inv_a = 1.0 / area2
        w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_a
        w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(inside):
            continue

        z_sub = w0 * za + w1 * zb + w2 * zc
        zb_slice = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        closer = inside & (z_sub < zb_slice)
        if not np.any(closer):
            continue

        zb_slice[closer] = z_sub[closer]
        mask_buf[min_y : max_y + 1, min_x : max_x + 1][closer] = True
        mat_buf[min_y : max_y + 1, min_x : max_x + 1][closer] = int(face_mid[fi])

        a_idx, b_idx, c_idx = int(i0[fi]), int(i1[fi]), int(i2[fi])
        w0c = w0[closer][:, None]
        w1c = w1[closer][:, None]
        w2c = w2[closer][:, None]

        n_interp = w0c * vn_gl[a_idx] + w1c * vn_gl[b_idx] + w2c * vn_gl[c_idx]
        nl = np.linalg.norm(n_interp, axis=1, keepdims=True)
        n_interp = np.where(nl > 1e-12, n_interp / np.maximum(nl, 1e-12), np.array([0.0, 0.0, 1.0]))
        # Ensure front-visible shading normal faces viewer if winding was inverted
        flip = n_interp[:, 2:3] < -0.15
        n_interp = np.where(flip, -n_interp, n_interp)
        normal_buf[min_y : max_y + 1, min_x : max_x + 1][closer] = n_interp

        c_interp = w0c * vc[a_idx] + w1c * vc[b_idx] + w2c * vc[c_idx]
        albedo_buf[min_y : max_y + 1, min_x : max_x + 1][closer] = c_interp

    return {
        "zbuf": zbuf,
        "normal": normal_buf,
        "albedo": albedo_buf,
        "mat_id": mat_buf,
        "mask": mask_buf,
    }


def _synthesize_coco18_joints(
    verts: np.ndarray,
    joints_3d: Mapping[str, Sequence[float] | np.ndarray] | None,
) -> dict[str, np.ndarray]:
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    h = max(float(bmax[2] - bmin[2]), 0.1)
    cx = float(0.5 * (bmin[0] + bmax[0]))
    cy = float(0.5 * (bmin[1] + bmax[1]))
    z0 = float(bmin[2])

    # Default anatomical COCO-18 keypoints from bounding box
    fallback = {
        "nose": np.array([cx, cy - 0.06 * h, z0 + 0.93 * h]),
        "neck": np.array([cx, cy, z0 + 0.83 * h]),
        "r_shoulder": np.array([cx - 0.11 * h, cy, z0 + 0.80 * h]),
        "r_elbow": np.array([cx - 0.17 * h, cy, z0 + 0.64 * h]),
        "r_wrist": np.array([cx - 0.21 * h, cy, z0 + 0.50 * h]),
        "l_shoulder": np.array([cx + 0.11 * h, cy, z0 + 0.80 * h]),
        "l_elbow": np.array([cx + 0.17 * h, cy, z0 + 0.64 * h]),
        "l_wrist": np.array([cx + 0.21 * h, cy, z0 + 0.50 * h]),
        "r_hip": np.array([cx - 0.055 * h, cy, z0 + 0.51 * h]),
        "r_knee": np.array([cx - 0.06 * h, cy, z0 + 0.27 * h]),
        "r_ankle": np.array([cx - 0.06 * h, cy, z0 + 0.06 * h]),
        "l_hip": np.array([cx + 0.055 * h, cy, z0 + 0.51 * h]),
        "l_knee": np.array([cx + 0.06 * h, cy, z0 + 0.27 * h]),
        "l_ankle": np.array([cx + 0.06 * h, cy, z0 + 0.06 * h]),
        "r_eye": np.array([cx - 0.022 * h, cy - 0.05 * h, z0 + 0.945 * h]),
        "l_eye": np.array([cx + 0.022 * h, cy - 0.05 * h, z0 + 0.945 * h]),
        "r_ear": np.array([cx - 0.048 * h, cy, z0 + 0.935 * h]),
        "l_ear": np.array([cx + 0.048 * h, cy, z0 + 0.935 * h]),
    }

    if not joints_3d:
        return fallback

    low_map = {k.lower(): np.asarray(val, dtype=np.float64).ravel()[:3] for k, val in joints_3d.items()}
    resolved: dict[str, np.ndarray] = {}
    head_pt = low_map.get("head") or low_map.get("head_01")
    for cname in COCO18_JOINT_NAMES:
        found = None
        for alias in _COCO18_JOINT_ALIASES.get(cname, (cname,)):
            if alias in low_map:
                found = low_map[alias]
                break
        if found is not None:
            resolved[cname] = found
        elif head_pt is not None and cname in ("nose", "r_eye", "l_eye", "r_ear", "l_ear"):
            # Place facial keypoints anatomically relative to head joint
            rel_offsets = {
                "nose": np.array([0.0, -0.06 * h, 0.04 * h]),
                "r_eye": np.array([-0.022 * h, -0.05 * h, 0.055 * h]),
                "l_eye": np.array([0.022 * h, -0.05 * h, 0.055 * h]),
                "r_ear": np.array([-0.048 * h, 0.0, 0.045 * h]),
                "l_ear": np.array([0.048 * h, 0.0, 0.045 * h]),
            }
            resolved[cname] = head_pt + rel_offsets[cname]
        else:
            resolved[cname] = fallback[cname]
    return resolved


def _load_ref_silhouette(ref_item: np.ndarray | str | Path, res: tuple[int, int]) -> np.ndarray:
    w, h = int(res[0]), int(res[1])
    if isinstance(ref_item, (str, Path)):
        im = Image.open(ref_item)
        arr = np.array(im)
        if arr.ndim == 3 and arr.shape[2] == 4:
            mask = arr[..., 3] > 20
        elif arr.ndim == 3:
            mask = arr.mean(axis=2) > 127
        else:
            mask = arr > 127
    else:
        arr = np.asarray(ref_item)
        if arr.ndim == 3 and arr.shape[2] == 4:
            mask = arr[..., 3] > 20
        elif arr.ndim == 3:
            mask = arr.mean(axis=2) > 0.5 if arr.dtype.kind == "f" else arr.mean(axis=2) > 127
        else:
            mask = arr > 0.5 if arr.dtype.kind == "f" else arr > 0

    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return mask.astype(bool)


def render_multipass_cpu(
    verts: np.ndarray,
    faces: np.ndarray,
    cameras: Mapping[str, Mapping[str, Any]],
    out_dir: str | Path,
    *,
    vert_colors: np.ndarray | None = None,
    material_ids: np.ndarray | None = None,
    joints_3d: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    ref_silhouettes: Mapping[str, np.ndarray | str | Path] | None = None,
    passes: Sequence[str] = RENDER_PASS_KINDS,
    res: tuple[int, int] = (512, 512),
) -> dict[str, Any]:
    """Render pixel-aligned multi-pass ControlNet outputs on CPU via deterministic rasterization."""
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    w, h = int(res[0]), int(res[1])
    req_passes = [p.strip().lower() for p in passes]
    for p in req_passes:
        if p not in RENDER_PASS_KINDS:
            raise ValueError(f"Unknown render pass '{p}'. Expected one of {RENDER_PASS_KINDS}")

    v = np.ascontiguousarray(verts, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.uint32)
    coco18_3d = _synthesize_coco18_joints(v, joints_3d) if "openpose" in req_passes else {}

    # 3-point studio lighting vectors in OpenGL camera space (+X right, +Y up, +Z toward viewer)
    key_dir = np.array([0.45, 0.55, 0.70], dtype=np.float64)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.65, 0.25, 0.72], dtype=np.float64)
    fill_dir /= np.linalg.norm(fill_dir)
    rim_dir = np.array([0.05, 0.65, -0.75], dtype=np.float64)
    rim_dir /= np.linalg.norm(rim_dir)
    half_key = key_dir + np.array([0.0, 0.0, 1.0])
    half_key /= np.linalg.norm(half_key)

    manifest: dict[str, Any] = {
        "backend": "cpu_software_zbuffer",
        "resolution": [w, h],
        "passes": req_passes,
        "views": {},
    }

    for view_name, cam in cameras.items():
        vdir = out_root / view_name
        vdir.mkdir(parents=True, exist_ok=True)
        K, R, t = _scale_camera_to_res(cam, (w, h))
        bufs = _rasterize_buffers(v, f, K, R, t, (w, h), vert_colors=vert_colors, material_ids=material_ids)

        mask = bufs["mask"]
        zbuf = bufs["zbuf"]
        n_gl = bufs["normal"]
        albedo = bufs["albedo"]
        mat_id = bufs["mat_id"]

        view_entry: dict[str, Any] = {"passes": {}, "foreground_pixels": int(np.sum(mask))}

        # Compute shaded beauty (also reused for canny)
        nd_key = np.clip(np.sum(n_gl * key_dir[None, None, :], axis=-1), 0.0, 1.0)
        nd_fill = np.clip(np.sum(n_gl * fill_dir[None, None, :], axis=-1), 0.0, 1.0)
        nd_rim = np.clip(1.0 - np.abs(n_gl[..., 2]), 0.0, 1.0) ** 2.2 * np.clip(
            np.sum(n_gl * rim_dir[None, None, :], axis=-1) + 0.5, 0.0, 1.0
        )
        spec = np.clip(np.sum(n_gl * half_key[None, None, :], axis=-1), 0.0, 1.0) ** 28.0 * 0.16

        lit = albedo * (0.24 + 0.72 * nd_key[..., None] + 0.28 * nd_fill[..., None]) + (0.22 * nd_rim + spec)[..., None]
        lit_srgb = np.clip(lit, 0.0, 1.0) ** (1.0 / 2.2)

        beauty_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        beauty_rgba[..., :3] = np.where(
            mask[..., None],
            np.round(lit_srgb * 255.0).astype(np.uint8),
            np.array([34, 37, 44], dtype=np.uint8),
        )
        beauty_rgba[..., 3] = np.where(mask, 255, 0).astype(np.uint8)

        if "beauty" in req_passes:
            p_beauty = vdir / "beauty.png"
            Image.fromarray(beauty_rgba, mode="RGBA").save(p_beauty)
            view_entry["passes"]["beauty"] = str(p_beauty)

        # Normal pass (OpenGL camera-space RGB)
        norm_rgb = np.round(np.clip(n_gl * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
        norm_rgb[~mask] = np.array([128, 128, 255], dtype=np.uint8)
        if "normal" in req_passes:
            p_norm = vdir / "normal.png"
            Image.fromarray(norm_rgb, mode="RGB").save(p_norm)
            view_entry["passes"]["normal"] = str(p_norm)

        # Depth16 pass (16-bit uint16 PNG: near=65535, far=8192, bg=0)
        depth_u16 = np.zeros((h, w), dtype=np.uint16)
        if np.any(mask):
            z_fg = zbuf[mask]
            z_min = float(z_fg.min())
            z_max = float(z_fg.max())
            z_span = max(z_max - z_min, 1e-4)
            z_norm = 1.0 - np.clip((zbuf[mask] - z_min) / z_span, 0.0, 1.0)
            depth_u16[mask] = np.round(8192.0 + z_norm * (65535.0 - 8192.0)).astype(np.uint16)
            view_entry["depth_range_m"] = [round(z_min, 6), round(z_max, 6)]
        else:
            view_entry["depth_range_m"] = [0.0, 0.0]

        if "depth16" in req_passes:
            p_depth = vdir / "depth16.png"
            cv2.imwrite(str(p_depth), depth_u16)
            view_entry["passes"]["depth16"] = str(p_depth)

        # Canny pass (edges from beauty + depth8 + normal)
        if "canny" in req_passes:
            gray_b = cv2.cvtColor(beauty_rgba[..., :3], cv2.COLOR_RGB2GRAY)
            depth_u8 = (depth_u16 >> 8).astype(np.uint8)
            norm_g = cv2.cvtColor(norm_rgb, cv2.COLOR_RGB2GRAY)
            e_b = cv2.Canny(gray_b, 55, 140)
            e_d = cv2.Canny(depth_u8, 25, 80)
            e_n = cv2.Canny(norm_g, 45, 120)
            canny_img = np.maximum(np.maximum(e_b, e_d), e_n)
            p_canny = vdir / "canny.png"
            Image.fromarray(canny_img, mode="L").save(p_canny)
            view_entry["passes"]["canny"] = str(p_canny)

        # OpenPose COCO-18 PNG + JSON
        if "openpose" in req_passes:
            pts_3d = np.vstack([coco18_3d[k] for k in COCO18_JOINT_NAMES]).astype(np.float32)
            pts_2d, pts_z = project_points_pinhole(pts_3d, K, R, t)
            pose_canvas = np.zeros((h, w, 3), dtype=np.uint8)

            flat_kpts: list[float] = []
            named_kpts: dict[str, list[float]] = {}
            valid_kp = []
            for idx, kname in enumerate(COCO18_JOINT_NAMES):
                px_f, py_f, pz_f = float(pts_2d[idx, 0]), float(pts_2d[idx, 1]), float(pts_z[idx])
                in_view = (pz_f > 1e-3) and (0.0 <= px_f < w) and (0.0 <= py_f < h)
                conf = 1.0 if in_view else 0.0
                valid_kp.append(in_view)
                flat_kpts.extend([round(px_f, 2), round(py_f, 2), conf])
                named_kpts[kname] = [round(px_f, 2), round(py_f, 2), conf]

            thick = max(2, int(round(min(w, h) / 140.0)))
            rad = max(3, int(round(min(w, h) / 110.0)))
            for j0, j1, rgb_col in COCO18_LIMBS:
                if valid_kp[j0] and valid_kp[j1]:
                    pt0 = (int(round(pts_2d[j0, 0])), int(round(pts_2d[j0, 1])))
                    pt1 = (int(round(pts_2d[j1, 0])), int(round(pts_2d[j1, 1])))
                    cv2.line(pose_canvas, pt0, pt1, rgb_col, thickness=thick, lineType=cv2.LINE_AA)
            for idx in range(len(COCO18_JOINT_NAMES)):
                if valid_kp[idx]:
                    pt = (int(round(pts_2d[idx, 0])), int(round(pts_2d[idx, 1])))
                    col = _MATERIAL_ID_PALETTE[idx % len(_MATERIAL_ID_PALETTE)]
                    cv2.circle(pose_canvas, pt, rad, col, thickness=-1, lineType=cv2.LINE_AA)

            p_op_png = vdir / "openpose.png"
            p_op_json = vdir / "openpose.json"
            Image.fromarray(pose_canvas, mode="RGB").save(p_op_png)
            p_op_json.write_text(
                json.dumps(
                    {
                        "version": 1.3,
                        "canvas_width": w,
                        "canvas_height": h,
                        "people": [{"pose_keypoints_2d": flat_kpts}],
                        "keypoints_named": named_kpts,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            view_entry["passes"]["openpose"] = str(p_op_png)
            view_entry["passes"]["openpose_json"] = str(p_op_json)

        # Material ID pass
        if "material_id" in req_passes:
            mat_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            uniq_ids = np.unique(mat_id[mask]) if np.any(mask) else []
            for uid in uniq_ids:
                col = _MATERIAL_ID_PALETTE[int(uid) % len(_MATERIAL_ID_PALETTE)]
                mat_rgb[mat_id == uid] = np.array(col, dtype=np.uint8)
            p_mat = vdir / "material_id.png"
            Image.fromarray(mat_rgb, mode="RGB").save(p_mat)
            view_entry["passes"]["material_id"] = str(p_mat)

        # Silhouette XOR pass (Green=match, Red=ref-only, Blue=mesh-only) + exact IoU
        if "silhouette_xor" in req_passes:
            if ref_silhouettes and view_name in ref_silhouettes:
                ref_m = _load_ref_silhouette(ref_silhouettes[view_name], (w, h))
            else:
                ref_m = mask.copy()

            match = ref_m & mask
            ref_only = ref_m & (~mask)
            mesh_only = (~ref_m) & mask
            union = int(np.sum(ref_m | mask))
            inter = int(np.sum(match))
            iou = float(inter / union) if union > 0 else 1.0

            xor_rgb = np.full((h, w, 3), np.array([18, 20, 26], dtype=np.uint8), dtype=np.uint8)
            xor_rgb[match] = np.array([0, 220, 80], dtype=np.uint8)
            xor_rgb[ref_only] = np.array([235, 50, 50], dtype=np.uint8)
            xor_rgb[mesh_only] = np.array([50, 110, 240], dtype=np.uint8)

            p_xor = vdir / "silhouette_xor.png"
            Image.fromarray(xor_rgb, mode="RGB").save(p_xor)
            view_entry["passes"]["silhouette_xor"] = str(p_xor)
            view_entry["silhouette_iou"] = round(iou, 6)

        manifest["views"][view_name] = view_entry

    manifest_path = out_root / "render_passes_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def render_multipass_blender(
    blend_or_glb: str | Path,
    cameras: Mapping[str, Mapping[str, Any]],
    out_dir: str | Path,
    *,
    passes: Sequence[str] = ("beauty", "normal", "depth16", "material_id"),
    res: tuple[int, int] = (512, 512),
    engine: str = "EEVEE",
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Invoke headless Blender `blender/render_passes.py` for aligned beauty/normal/depth16/material_id passes."""
    asset_p = Path(blend_or_glb).resolve()
    if not asset_p.exists():
        raise FileNotFoundError(f"Blender/GLB asset not found: {asset_p}")
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = {
        "asset_path": str(asset_p),
        "cameras": {k: dict(v) for k, v in cameras.items()},
        "out_dir": str(out_root),
        "passes": [p.strip().lower() for p in passes],
        "resolution": [int(res[0]), int(res[1])],
        "engine": engine,
    }
    res_bl = run_blender_script(
        "render_passes.py",
        cfg,
        out_root,
        factory_startup=True,
        timeout_s=timeout_s,
    )
    return res_bl.payload


# Physical cinema/DSLR sensor film-back presets (width_mm, height_mm) for optical reference-photo matching
CAMERA_FILM_BACK_PRESETS: dict[str, tuple[float, float]] = {
    "full_frame_35mm": (36.0, 24.0),
    "aps_c_canon": (22.3, 14.9),
    "super_35mm": (24.892, 18.669),
    "arri_alexa": (23.76, 13.37),
    "arri_alexa_65": (54.1, 25.6),
    "red_epic_dragon": (30.7, 15.8),
    "sony_f5": (22.6, 12.7),
    "vistavision": (37.719, 25.171),
    "imax_70mm": (70.409, 52.629),
}


def focal_mm_to_vfov_deg(focal_mm: float, film_back: str = "full_frame_35mm") -> float:
    """Convert a physical lens focal length (mm) and film-back sensor preset to vertical FOV in degrees."""
    _, sensor_h_mm = CAMERA_FILM_BACK_PRESETS.get(film_back, (36.0, 24.0))
    return float(2.0 * math.degrees(math.atan(0.5 * sensor_h_mm / max(float(focal_mm), 1.0))))
