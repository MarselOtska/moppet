"""Phase 2 unit tests: joint-from-vertex auto-re-rigging, dual face landmarks v2,
canonical CC0 morph bank, Stage-2 Bezier contour pinning, parametric body regressor,
and Rust-vs-NumPy parity for all 4 `geom_rig` kernels.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from moppet.base.morph_bank import (
    CANONICAL_CATEGORIES,
    MorphBank,
    classify_morph_category,
    discover_vitruvian_morphs,
    load_preset_json,
    save_preset_json,
)
from moppet.fit3d.bezier_pin_fit import (
    BezierContourPin,
    fast_reproject_uv_patch,
    sample_cubic_bezier,
    solve_bezier_pin_deformation,
)
from moppet.fit3d.body_cam import look_at
from moppet.fit3d.body_regressor import (
    BodyRegressorConfig,
    BodyViewObservation,
    rasterize_silhouette_mask,
    solve_parametric_body,
)
from moppet.ingest.face_landmarks_v2 import (
    MEDIAPIPE_EYELID_INDICES,
    DualLandmarkDetector,
    align_face_ffhq,
    compute_landmark_visibility,
    estimate_head_yaw_deg,
    extract_profile_silhouette_landmarks,
    transform_points,
)
from moppet.rig.joint_from_vert import (
    JointSpec,
    build_joint_regressor_from_mesh,
    fix_eye_elements,
    load_joint_regressor_json,
    recompute_rig_from_mesh,
    save_joint_regressor_json,
)
from moppet.rig.rust_ops import (
    eval_sparse_joint_regressor,
    has_geom_rig_rust_kernels,
    mesh_edge_quality,
    project_points_pinhole,
    rbf_bezier_displace,
)


# ---------------------------------------------------------------------------
# Synthetic geometry helpers
# ---------------------------------------------------------------------------

def _make_sphere_mesh(center: tuple[float, float, float], radius: float, n_lat: int = 12, n_lon: int = 20):
    """Build a closed triangulated UV sphere `(verts, faces, uvs)`."""
    cx, cy, cz = center
    verts = []
    uvs = []
    for i in range(n_lat + 1):
        v = i / n_lat
        phi = math.pi * v  # 0 (top +Z) to pi (bottom -Z)
        for j in range(n_lon + 1):
            u = j / n_lon
            theta = 2.0 * math.pi * u
            x = cx + radius * math.sin(phi) * math.cos(theta)
            y = cy + radius * math.sin(phi) * math.sin(theta)
            z = cz + radius * math.cos(phi)
            verts.append((x, y, z))
            uvs.append((u, 1.0 - v))
    faces = []
    stride = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * stride + j
            b = a + 1
            c = a + stride
            d = c + 1
            if i > 0:
                faces.append((a, c, b))
            if i < n_lat - 1:
                faces.append((b, c, d))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        np.asarray(uvs, dtype=np.float32),
    )


def _make_ring(center: tuple[float, float, float], radius: float, n_pts: int = 16, plane: str = "xz") -> np.ndarray:
    cx, cy, cz = center
    ang = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    if plane == "xz":
        return np.stack(
            [cx + radius * np.cos(ang), np.full_like(ang, cy), cz + radius * np.sin(ang)],
            axis=-1,
        ).astype(np.float32)
    return np.stack(
        [cx + radius * np.cos(ang), cy + radius * np.sin(ang), np.full_like(ang, cz)],
        axis=-1,
    ).astype(np.float32)


def _make_synthetic_humanoid_rig_mesh():
    """Create a synthetic humanoid mesh (head, jaw, eye rings, torso, arms, legs) + JointSpecs."""
    parts: list[np.ndarray] = []
    offsets: dict[str, tuple[int, int]] = {}

    def _add(tag: str, arr: np.ndarray) -> np.ndarray:
        start = sum(len(p) for p in parts)
        parts.append(arr.astype(np.float32))
        offsets[tag] = (start, start + len(arr))
        return np.arange(start, start + len(arr), dtype=np.int64)

    # Head sphere at (0, 0, 1.62)
    head_v, _, _ = _make_sphere_mesh((0.0, 0.0, 1.62), 0.10, n_lat=10, n_lon=16)
    _add("head", head_v)

    # Jaw cluster centered around (0, -0.02, 1.54)
    jaw_v, _, _ = _make_sphere_mesh((0.0, -0.02, 1.54), 0.045, n_lat=6, n_lon=12)
    _add("jaw", jaw_v)

    # Left (+X) and right (-X) eye orbital socket rings centered at eye centers
    eye_l_c = (0.032, -0.082, 1.635)
    eye_r_c = (-0.032, -0.082, 1.635)
    eye_l_ring = _add("eye_l_ring", _make_ring(eye_l_c, 0.014, n_pts=16, plane="xz"))
    eye_r_ring = _add("eye_r_ring", _make_ring(eye_r_c, 0.014, n_pts=16, plane="xz"))

    # Torso / pelvis rings (neck sits anatomically below jaw at z=1.42..1.48)
    for z, r, tag in ((0.95, 0.14, "pelvis"), (1.20, 0.13, "spine"), (1.38, 0.15, "chest"), (1.45, 0.050, "neck")):
        for dz in (-0.02, 0.0, 0.02):
            _add(f"{tag}_{dz:.2f}", _make_ring((0.0, 0.0, z + dz), r, n_pts=16, plane="xy"))

    # Left & right arms (shoulder, elbow, wrist cages)
    for side, sx in (("l", 1.0), ("r", -1.0)):
        for jtag, pos in (
            (f"upperarm_{side}", (sx * 0.20, 0.0, 1.40)),
            (f"lowerarm_{side}", (sx * 0.25, 0.0, 1.14)),
            (f"hand_{side}", (sx * 0.28, 0.0, 0.88)),
        ):
            sv, _, _ = _make_sphere_mesh(pos, 0.045, n_lat=6, n_lon=10)
            _add(jtag, sv)

    # Left & right legs (thigh, calf, foot cages)
    for side, sx in (("l", 1.0), ("r", -1.0)):
        for jtag, pos in (
            (f"thigh_{side}", (sx * 0.10, 0.0, 0.90)),
            (f"calf_{side}", (sx * 0.10, 0.0, 0.48)),
            (f"foot_{side}", (sx * 0.10, 0.0, 0.08)),
        ):
            sv, _, _ = _make_sphere_mesh(pos, 0.055, n_lat=6, n_lon=10)
            _add(jtag, sv)

    verts = np.concatenate(parts, axis=0)

    joints = [
        JointSpec("pelvis", None, (0.0, 0.0, 0.95), (0.0, 0.0, 1.20)),
        JointSpec("spine_01", "pelvis", (0.0, 0.0, 1.20), (0.0, 0.0, 1.42)),
        JointSpec("neck_01", "spine_01", (0.0, 0.0, 1.42), (0.0, 0.0, 1.52)),
        JointSpec("head", "neck_01", (0.0, 0.0, 1.52), (0.0, 0.0, 1.72)),
        JointSpec("jaw", "head", (0.0, -0.02, 1.54), (0.0, -0.08, 1.51)),
        JointSpec("eye_l", "head", eye_l_c, (0.032, -0.105, 1.635)),
        JointSpec("eye_r", "head", eye_r_c, (-0.032, -0.105, 1.635)),
        JointSpec("upperarm_l", "spine_01", (0.20, 0.0, 1.40), (0.25, 0.0, 1.14)),
        JointSpec("lowerarm_l", "upperarm_l", (0.25, 0.0, 1.14), (0.28, 0.0, 0.88)),
        JointSpec("upperarm_r", "spine_01", (-0.20, 0.0, 1.40), (-0.25, 0.0, 1.14)),
        JointSpec("lowerarm_r", "upperarm_r", (-0.25, 0.0, 1.14), (-0.28, 0.0, 0.88)),
        JointSpec("thigh_l", "pelvis", (0.10, 0.0, 0.90), (0.10, 0.0, 0.48)),
        JointSpec("calf_l", "thigh_l", (0.10, 0.0, 0.48), (0.10, 0.0, 0.08)),
        JointSpec("thigh_r", "pelvis", (-0.10, 0.0, 0.90), (-0.10, 0.0, 0.48)),
        JointSpec("calf_r", "thigh_r", (-0.10, 0.0, 0.48), (-0.10, 0.0, 0.08)),
    ]

    eye_sockets = {"left": eye_l_ring.tolist(), "right": eye_r_ring.tolist()}
    return verts, joints, eye_sockets, offsets


def _make_parametric_body_mesh():
    """Build a closed triangulated humanoid-like tubular body mesh (0..1.72 m) with parametric morphs."""
    n_rings = 32
    n_seg = 24
    zs = np.linspace(0.02, 1.70, n_rings)
    verts = []
    # Anatomical cross-section profile (width rx, depth ry) along height z
    for z in zs:
        if z < 0.80:
            # Lower body / legs envelope
            rx = 0.11 + 0.04 * (z / 0.80)
            ry = 0.085 + 0.025 * (z / 0.80)
        elif z < 1.02:
            # Hips / pelvis bulge
            t = (z - 0.80) / 0.22
            rx = 0.15 + 0.045 * math.sin(t * math.pi)
            ry = 0.11 + 0.03 * math.sin(t * math.pi)
        elif z < 1.24:
            # Waist taper
            t = (z - 1.02) / 0.22
            rx = 0.15 - 0.035 * math.sin(t * math.pi)
            ry = 0.105 - 0.02 * math.sin(t * math.pi)
        elif z < 1.48:
            # Chest / shoulders
            t = (z - 1.24) / 0.24
            rx = 0.15 + 0.055 * math.sin(t * math.pi)
            ry = 0.11 + 0.025 * math.sin(t * math.pi)
        elif z < 1.56:
            # Neck
            rx = 0.055
            ry = 0.055
        else:
            # Head oval
            t = (z - 1.56) / 0.14
            s = math.sqrt(max(1.0 - (2.0 * t - 1.0) ** 2, 0.04))
            rx = 0.085 * s
            ry = 0.095 * s
        for j in range(n_seg):
            ang = 2.0 * math.pi * j / n_seg
            verts.append((rx * math.cos(ang), ry * math.sin(ang), z))

    # Bottom and top cap centers
    bot_idx = len(verts)
    verts.append((0.0, 0.0, float(zs[0])))
    top_idx = len(verts)
    verts.append((0.0, 0.0, float(zs[-1])))

    faces = []
    for i in range(n_rings - 1):
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            a = i * n_seg + j
            b = i * n_seg + jn
            c = (i + 1) * n_seg + j
            d = (i + 1) * n_seg + jn
            faces.append((a, b, d))
            faces.append((a, d, c))
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append((bot_idx, jn, j))
        top_ring = (n_rings - 1) * n_seg
        faces.append((top_idx, top_ring + j, top_ring + jn))

    V = np.asarray(verts, dtype=np.float32)
    F = np.asarray(faces, dtype=np.int32)

    # Smooth orthogonal CC0-like body morphs
    z = V[:, 2]
    hip_band = np.exp(-0.5 * ((z - 0.91) / 0.10) ** 2)
    waist_band = np.exp(-0.5 * ((z - 1.13) / 0.09) ** 2)
    torso_mask = np.clip((z - 0.85) / 0.65, 0.0, 1.0)

    d_hips = np.zeros_like(V)
    d_hips[:, 0] = 0.35 * V[:, 0] * hip_band
    d_hips[:, 1] = 0.30 * V[:, 1] * hip_band

    d_waist = np.zeros_like(V)
    d_waist[:, 0] = 0.32 * V[:, 0] * waist_band
    d_waist[:, 1] = 0.28 * V[:, 1] * waist_band

    d_height = np.zeros_like(V)
    d_height[:, 2] = 0.12 * torso_mask

    morphs = {
        "hips_width": d_hips,
        "waist_width": d_waist,
        "torso_height": d_height,
    }
    joints = [
        JointSpec("pelvis", None, (0.0, 0.0, 0.91), (0.0, 0.0, 1.13)),
        JointSpec("waist", "pelvis", (0.0, 0.0, 1.13), (0.0, 0.0, 1.38)),
        JointSpec("chest", "waist", (0.0, 0.0, 1.38), (0.0, 0.0, 1.52)),
        JointSpec("head", "chest", (0.0, 0.0, 1.52), (0.0, 0.0, 1.70)),
    ]
    return V, F, morphs, joints


# ---------------------------------------------------------------------------
# 1. Joint-from-Vertex Auto-Re-Rigging Tests
# ---------------------------------------------------------------------------

def test_joint_from_vert_tracks_head_eyes_jaw_limbs_and_json_roundtrip(tmp_path: Path):
    rest_v, joints, eye_sockets, offsets = _make_synthetic_humanoid_rig_mesh()
    reg = build_joint_regressor_from_mesh(rest_v, joints, eye_socket_verts=eye_sockets, k_neighbors=16, sigma_m=0.04)

    # Rest pose reproduction must be exact
    rest_rig = recompute_rig_from_mesh(rest_v, reg, joints)
    for i, js in enumerate(joints):
        np.testing.assert_allclose(rest_rig.heads[i], js.head, atol=1e-4)
        np.testing.assert_allclose(rest_rig.tails[i], js.tail, atol=1e-4)

    # Apply distinct piecewise-affine deformations:
    # 1) Scale + lift head & jaw & eye sockets
    # 2) Translate eye sockets additionally outward/upward
    # 3) Elongate arms and legs
    def_v = rest_v.copy().astype(np.float64)
    head_shift = np.array([0.004, -0.008, 0.035])
    head_scale = np.array([1.10, 1.05, 1.12])
    head_pivot = np.array([0.0, 0.0, 1.52])

    for tag in ("head", "jaw"):
        s, e = offsets[tag]
        def_v[s:e] = head_pivot + (def_v[s:e] - head_pivot) * head_scale + head_shift

    eye_extra_l = np.array([0.006, -0.003, 0.005])
    eye_extra_r = np.array([-0.006, -0.003, 0.005])
    eye_scale = 1.15
    for tag, extra, orig_c in (
        ("eye_l_ring", eye_extra_l, np.array([0.032, -0.082, 1.635])),
        ("eye_r_ring", eye_extra_r, np.array([-0.032, -0.082, 1.635])),
    ):
        s, e = offsets[tag]
        new_c = head_pivot + (orig_c - head_pivot) * head_scale + head_shift + extra
        def_v[s:e] = new_c + (rest_v[s:e] - orig_c) * eye_scale

    # Elongate left & right legs downward by -0.06m at knee, -0.14m at ankle
    for side in ("l", "r"):
        s, e = offsets[f"calf_{side}"]
        def_v[s:e, 2] -= 0.06
        s, e = offsets[f"foot_{side}"]
        def_v[s:e, 2] -= 0.14
        # Elongate arms outward by +0.05m at elbow, +0.10m at wrist
        sx = 1.0 if side == "l" else -1.0
        s, e = offsets[f"lowerarm_{side}"]
        def_v[s:e, 0] += sx * 0.05
        s, e = offsets[f"hand_{side}"]
        def_v[s:e, 0] += sx * 0.10

    updated = recompute_rig_from_mesh(def_v.astype(np.float32), reg, joints)
    jidx = {n: i for i, n in enumerate(updated.joint_names)}

    # Expected exact deformed positions
    exp_eye_l = head_pivot + (np.array([0.032, -0.082, 1.635]) - head_pivot) * head_scale + head_shift + eye_extra_l
    exp_eye_r = head_pivot + (np.array([-0.032, -0.082, 1.635]) - head_pivot) * head_scale + head_shift + eye_extra_r
    exp_jaw = head_pivot + (np.array([0.0, -0.02, 1.54]) - head_pivot) * head_scale + head_shift

    assert np.linalg.norm(updated.heads[jidx["eye_l"]] - exp_eye_l) < 1e-4
    assert np.linalg.norm(updated.heads[jidx["eye_r"]] - exp_eye_r) < 1e-4
    assert np.linalg.norm(updated.eye_centers["left"] - exp_eye_l) < 1e-4
    assert np.linalg.norm(updated.eye_centers["right"] - exp_eye_r) < 1e-4
    assert abs(updated.eye_radii["left"] - 0.014 * eye_scale) < 1e-4
    assert np.linalg.norm(updated.heads[jidx["jaw"]] - exp_jaw) < 1e-4
    assert np.linalg.norm(updated.heads[jidx["calf_l"]] - np.array([0.10, 0.0, 0.42])) < 1e-4
    assert np.linalg.norm(updated.tails[jidx["calf_l"]] - np.array([0.10, 0.0, -0.06])) < 1e-4
    assert np.linalg.norm(updated.heads[jidx["lowerarm_l"]] - np.array([0.30, 0.0, 1.14])) < 1e-4
    assert np.linalg.norm(updated.tails[jidx["lowerarm_l"]] - np.array([0.38, 0.0, 0.88])) < 1e-4

    # Inverse-bind matrices satisfy world @ inv_bind == I and parent @ local == world
    eye4 = np.eye(4, dtype=np.float32)
    for i, js in enumerate(joints):
        prod = updated.world_transforms_4x4[i] @ updated.inv_bind_matrices_4x4[i]
        np.testing.assert_allclose(prod, eye4, atol=1e-5)
        assert np.linalg.norm(updated.tails[i] - updated.heads[i]) > 1e-3
        if js.parent is not None:
            p_i = jidx[js.parent]
            recon = updated.world_transforms_4x4[p_i] @ updated.local_transforms_4x4[i]
            np.testing.assert_allclose(recon, updated.world_transforms_4x4[i], atol=1e-5)

    # FixEyeElement aligns eyeball mesh cleanly to moved/scaled orbital socket
    eyeball_v, _, _ = _make_sphere_mesh((0.032, -0.082, 1.635), 0.012, n_lat=8, n_lon=12)
    eye_fix = fix_eye_elements(
        def_v,
        eye_sockets["left"],
        eyeball_v,
        (0.032, -0.082, 1.635),
        rest_verts=rest_v,
    )
    assert np.linalg.norm(eye_fix.socket_center - exp_eye_l) < 1e-4
    assert abs(eye_fix.scale_factor - eye_scale) < 1e-4
    eye_bbox_center = 0.5 * (eye_fix.eyeball_verts.min(axis=0) + eye_fix.eyeball_verts.max(axis=0))
    assert np.linalg.norm(eye_bbox_center - exp_eye_l) < 1e-4
    assert abs(eye_fix.eyeball_radius - 0.012 * eye_scale) < 1e-4

    # Zero bone-length collapse guard: collapse jaw tail onto jaw head vertices -> bone stays non-zero
    collapsed_v = rest_v.copy()
    collapsed_v[:] = np.array([0.0, 0.0, 1.50], dtype=np.float32)
    safe_rig = recompute_rig_from_mesh(collapsed_v, reg, joints, min_bone_length=1e-3)
    bone_lens = np.linalg.norm(safe_rig.tails - safe_rig.heads, axis=1)
    assert float(bone_lens.min()) >= 1e-3 - 1e-6

    # JSON round-trip preserves exact recomputed output
    reg_json = tmp_path / "joint_from_vert.json"
    save_joint_regressor_json(reg, reg_json)
    reg_loaded = load_joint_regressor_json(reg_json)
    updated_rt = recompute_rig_from_mesh(def_v.astype(np.float32), reg_loaded, joints)
    np.testing.assert_allclose(updated_rt.heads, updated.heads, atol=1e-6)
    np.testing.assert_allclose(updated_rt.tails, updated.tails, atol=1e-6)
    np.testing.assert_allclose(updated_rt.inv_bind_matrices_4x4, updated.inv_bind_matrices_4x4, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Dual Face Landmark Engine & FFHQ Alignment Tests
# ---------------------------------------------------------------------------

def _project_synthetic_mp478(yaw_deg: float, cx: float = 256.0, cy: float = 256.0, scale: float = 120.0) -> np.ndarray:
    """Project a canonical 3D 478-pt face template rotated by `yaw_deg` (+ = facing image right)."""
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)

    # Canonical 3D coordinates: x in [-1, 1] (subject-right < 0, subject-left > 0), y_fwd in [0, 1.05], z_up
    pts3 = np.zeros((478, 3), dtype=np.float64)
    # Default hemisphere distribution across right (3..249) and left (250..467)
    for i in range(478):
        if i < 250:
            pts3[i] = (-0.55, 0.50, ((i % 25) / 24.0 - 0.5) * 1.2)
        elif i < 468:
            pts3[i] = (0.55, 0.50, ((i % 25) / 24.0 - 0.5) * 1.2)
        else:
            pts3[i] = (-0.34 if i < 473 else 0.34, 0.72, 0.15)

    # Exact canonical key landmarks matching projective facial anatomy
    pts3[1] = (0.0, 1.05, -0.05)  # nose tip
    pts3[152] = (0.0, 0.85, -0.78)  # chin
    pts3[10] = (0.0, 0.75, 0.78)  # forehead
    pts3[234] = (-0.90, 0.15, 0.0)  # subject-right / viewer-left cheek
    pts3[454] = (0.90, 0.15, 0.0)  # subject-left / viewer-right cheek
    pts3[61] = (-0.30, 0.80, -0.42)  # right mouth corner
    pts3[291] = (0.30, 0.80, -0.42)  # left mouth corner
    for k, idx in enumerate(MEDIAPIPE_EYELID_INDICES[:16]):
        ang = 2.0 * math.pi * k / 16.0
        pts3[idx] = (-0.34 + 0.10 * math.cos(ang), 0.74, 0.16 + 0.04 * math.sin(ang))
    for k, idx in enumerate(MEDIAPIPE_EYELID_INDICES[16:]):
        ang = 2.0 * math.pi * k / 16.0
        pts3[idx] = (0.34 + 0.10 * math.cos(ang), 0.74, 0.16 + 0.04 * math.sin(ang))

    # Orthographic projection rotated by yaw_deg around vertical Z axis
    x_proj = pts3[:, 0] * c + pts3[:, 1] * s
    y_proj = -pts3[:, 2]
    uv = np.stack([cx + scale * x_proj, cy + scale * y_proj], axis=-1)
    return uv.astype(np.float32)


def test_face_landmarks_v2_eyelids_ffhq_yaw_visibility_and_profile():
    # Exact 32 unique MediaPipe eyelid indices
    assert len(MEDIAPIPE_EYELID_INDICES) == 32
    assert len(set(MEDIAPIPE_EYELID_INDICES)) == 32

    # FFHQ alignment round-trip (< 0.1 px) on tilted synthetic face
    img = np.full((640, 640, 3), 180, dtype=np.uint8)
    pts5 = np.array(
        [
            [250.0, 260.0],  # left-in-image eye
            [370.0, 290.0],  # right-in-image eye (tilted)
            [305.0, 340.0],  # nose
            [260.0, 405.0],  # mouth left
            [340.0, 425.0],  # mouth right
        ],
        dtype=np.float64,
    )
    ffhq = align_face_ffhq(img, pts5, output_size=512)
    assert ffhq.aligned_rgb.shape == (512, 512, 3)

    aligned_pts = transform_points(pts5, ffhq.M_2x3)
    roundtrip_pts = transform_points(aligned_pts, ffhq.M_inv_2x3)
    assert float(np.max(np.abs(roundtrip_pts - pts5))) < 0.1
    # Eye line should be leveled horizontally and mouth strictly below eyes
    assert abs(aligned_pts[0, 1] - aligned_pts[1, 1]) < 3.0
    assert aligned_pts[3, 1] > aligned_pts[0, 1] + 40.0

    # Yaw estimation across 0°, ±45°, ±85°
    for true_yaw in (0.0, 45.0, -45.0, 85.0, -85.0):
        lm = _project_synthetic_mp478(true_yaw)
        est = estimate_head_yaw_deg(lm)
        assert abs(est - true_yaw) < 12.0, f"true={true_yaw}, est={est}"

    # Degenerate landmarks fall back cleanly to profile view hints
    assert estimate_head_yaw_deg(np.zeros((5, 2)), view_kind="profile_right") == 90.0
    assert estimate_head_yaw_deg(np.zeros((5, 2)), view_kind="profile_left") == -90.0

    # Yaw visibility gating: all active at 0°, far side zeroed at ±80° while near side stays 1.0
    lm0 = _project_synthetic_mp478(0.0)
    vis0 = compute_landmark_visibility(lm0, 0.0, view_kind="front")
    assert float(vis0.min()) == 1.0

    # Facing image right (+80°): subject-left (362..382, 454, 291) is FAR/occluded -> 0.0;
    # subject-right (33..7, 234, 61) is NEAR -> 1.0; midline (1, 152) -> 1.0
    lm_pr = _project_synthetic_mp478(80.0)
    vis_pr = compute_landmark_visibility(lm_pr, 80.0, view_kind="profile_right")
    far_left_eye = vis_pr[list(MEDIAPIPE_EYELID_INDICES[16:])]
    near_right_eye = vis_pr[list(MEDIAPIPE_EYELID_INDICES[:16])]
    assert float(far_left_eye.max()) == 0.0
    assert float(vis_pr[454]) == 0.0
    assert float(vis_pr[291]) == 0.0
    assert float(near_right_eye.min()) == 1.0
    assert float(vis_pr[234]) == 1.0
    assert float(vis_pr[1]) == 1.0
    assert float(vis_pr[152]) == 1.0

    # Mirror check: facing image left (-80°): subject-right is FAR -> 0.0, subject-left is NEAR -> 1.0
    lm_pl = _project_synthetic_mp478(-80.0)
    vis_pl = compute_landmark_visibility(lm_pl, -80.0, view_kind="profile_left")
    assert float(vis_pl[list(MEDIAPIPE_EYELID_INDICES[:16])].max()) == 0.0
    assert float(vis_pl[234]) == 0.0
    assert float(vis_pl[list(MEDIAPIPE_EYELID_INDICES[16:])].min()) == 1.0
    assert float(vis_pl[454]) == 1.0

    # Synthetic profile silhouette mask (right-facing) with known exact nose tip & chin pogonion
    H, W = 400, 400
    mask_r = np.zeros((H, W), dtype=np.uint8)
    y_top, y_bot = 60, 340
    gt_nose_y, gt_nose_x = 195, 305
    gt_chin_y, gt_chin_x = 290, 272
    for y in range(y_top, y_bot + 1):
        t = (y - y_top) / float(y_bot - y_top)
        # Smooth anatomical profile curve x_right(y)
        base_x = 248.0
        # Forehead bulge around t=0.20, nasion dip around t=0.33, nose peak at y=195 (t=0.482),
        # subnasale dip at y=220 (t=0.571), upper lip y=240, lower lip y=258, chin pogonion at y=290 (t=0.821)
        forehead = 18.0 * math.exp(-0.5 * ((y - 115.0) / 22.0) ** 2)
        nasion_dip = -10.0 * math.exp(-0.5 * ((y - 150.0) / 10.0) ** 2)
        nose = 57.0 * math.exp(-0.5 * ((y - gt_nose_y) / 11.0) ** 2)
        sub_dip = -12.0 * math.exp(-0.5 * ((y - 220.0) / 7.0) ** 2)
        ulip = 24.0 * math.exp(-0.5 * ((y - 238.0) / 7.0) ** 2)
        llip = 21.0 * math.exp(-0.5 * ((y - 258.0) / 7.0) ** 2)
        chin = 24.0 * math.exp(-0.5 * ((y - gt_chin_y) / 10.0) ** 2)
        neck_drop = -35.0 / (1.0 + math.exp(-(y - 314.0) / 4.0))
        xr = int(round(base_x + forehead + nasion_dip + nose + sub_dip + ulip + llip + chin + neck_drop))
        xl = int(round(125.0 + 18.0 * ((t - 0.45) ** 2)))
        mask_r[y, xl : xr + 1] = 255

    # Measure exact ground-truth pixel on the rasterized mask
    gt_nose_x_exact = float(np.nonzero(mask_r[gt_nose_y])[0][-1])
    gt_chin_x_exact = float(np.nonzero(mask_r[gt_chin_y])[0][-1])

    prof_r = extract_profile_silhouette_landmarks(mask_r, (100, 50, 340, 350), side="right")
    expected_keys = {
        "forehead_glabella",
        "nasion",
        "nose_tip",
        "subnasale",
        "upper_lip_protrusion",
        "lower_lip_protrusion",
        "chin_pogonion",
        "chin_menton",
    }
    assert set(prof_r.keys()) == expected_keys
    assert math.hypot(prof_r["nose_tip"][0] - gt_nose_x_exact, prof_r["nose_tip"][1] - gt_nose_y) < 2.0
    assert math.hypot(prof_r["chin_pogonion"][0] - gt_chin_x_exact, prof_r["chin_pogonion"][1] - gt_chin_y) < 2.0
    # Strict anatomical top-to-bottom ordering
    assert prof_r["forehead_glabella"][1] < prof_r["nasion"][1] < prof_r["nose_tip"][1] < prof_r["subnasale"][1]
    assert prof_r["subnasale"][1] < prof_r["upper_lip_protrusion"][1] < prof_r["lower_lip_protrusion"][1] < prof_r["chin_pogonion"][1]

    # Mirror mask for left-facing profile check
    mask_l = mask_r[:, ::-1].copy()
    prof_l = extract_profile_silhouette_landmarks(mask_l, (60, 50, 300, 350), side="left")
    gt_nose_x_l = float(np.nonzero(mask_l[gt_nose_y])[0][0])
    assert math.hypot(prof_l["nose_tip"][0] - gt_nose_x_l, prof_l["nose_tip"][1] - gt_nose_y) < 2.0

    # DualLandmarkDetector runs cleanly offline with profile silhouette fallback & provenance
    det = DualLandmarkDetector()
    res = det.detect(
        np.stack([mask_r, mask_r, mask_r], axis=-1),
        view_kind="profile_right",
        foreground_mask=mask_r,
        mediapipe_model=Path("__nonexistent__.task"),
    )
    assert res.eyelid_only_mediapipe is False
    assert res.yaw_deg >= 75.0
    assert "nose_tip" in res.profile_landmarks
    assert res.visibility.shape == (len(res.landmarks_2d),)


# ---------------------------------------------------------------------------
# 3. Canonical CC0 Morph Bank Tests
# ---------------------------------------------------------------------------

def test_morph_bank_synthetic_and_real_vitruvian_cc0(tmp_path: Path):
    base = np.zeros((10, 3), dtype=np.float32)
    d_nose = np.zeros((10, 3), dtype=np.float32)
    d_nose[0] = (0.0, -0.01, 0.0)
    d_jaw = np.zeros((10, 3), dtype=np.float32)
    d_jaw[1] = (0.02, 0.0, 0.0)
    d_hips = np.zeros((10, 3), dtype=np.float32)
    d_hips[2] = (0.04, 0.0, 0.0)

    bank = MorphBank.from_arrays(
        {
            "Nose_BridgeProminence": d_nose,
            "Jaw_Width": d_jaw,
            "Waist_Hips_Width": d_hips,
        },
        bounds={
            "Nose_BridgeProminence": (0.0, 1.0),
            "Jaw_Width": (-1.0, 1.0),
            "Waist_Hips_Width": (-0.5, 1.0),
        },
    )
    assert len(bank) == 3
    assert set(bank.categories()) == {"nose", "jaw", "torso"}
    assert all(c in CANONICAL_CATEGORIES for c in bank.categories())
    assert [e.name for e in bank.search(category="nose")] == ["Nose_BridgeProminence"]
    assert [e.name for e in bank.search(query="jaw")] == ["Jaw_Width"]
    assert classify_morph_category("Smile_Lips_Closed", level="L3") == "expression"

    # Clamping
    clamped = bank.clamp_weights({"Nose_BridgeProminence": 5.0, "Jaw_Width": -3.0, "Unknown_Morph": 1.0})
    assert clamped == {"Nose_BridgeProminence": 1.0, "Jaw_Width": -1.0}

    # Batched apply
    deformed = bank.apply_morphs(base, {"Nose_BridgeProminence": 2.0, "Jaw_Width": 0.5, "Waist_Hips_Width": -1.0})
    np.testing.assert_allclose(deformed[0], (0.0, -0.01, 0.0), atol=1e-6)  # clamped to 1.0
    np.testing.assert_allclose(deformed[1], (0.01, 0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(deformed[2], (-0.02, 0.0, 0.0), atol=1e-6)  # clamped to -0.5

    # Preset JSON round-trip
    preset_path = tmp_path / "preset.json"
    bank.save_preset_json({"Nose_BridgeProminence": 0.75, "Jaw_Width": -0.25}, preset_path)
    loaded_w = load_preset_json(preset_path)
    assert loaded_w == {"Nose_BridgeProminence": 0.75, "Jaw_Width": -0.25}
    save_preset_json({"custom": 0.4}, tmp_path / "preset2.json")
    assert MorphBank.load_preset_json(tmp_path / "preset2.json") == {"custom": 0.4}

    # Real cached CC0 Vitruvian discovery when present on disk
    vit_dir = Path(__file__).resolve().parents[2] / ".cache" / "vitruvian_cc0"
    if (vit_dir / "morphs").is_dir():
        real_bank = discover_vitruvian_morphs(vit_dir)
        assert len(real_bank) >= 100
        assert real_bank.vertex_count == 37436
        assert "nose" in real_bank.categories()
        assert "torso" in real_bank.categories()
        assert "expression" in real_bank.categories()
        # Lazy loading before apply
        assert sum(e.is_delta_loaded for e in real_bank.entries.values()) == 0
        default_npy = vit_dir / "morphs" / "L1" / "Default.npy"
        if default_npy.is_file():
            v0 = np.load(default_npy)
            v1 = real_bank.apply_morphs(v0, {"Nose_BridgeProminence": 0.6, "Age_Old": 0.2})
            assert v1.shape == v0.shape
            assert float(np.linalg.norm(v1 - v0, axis=1).max()) > 1e-4
            assert sum(e.is_delta_loaded for e in real_bank.entries.values()) == 2


# ---------------------------------------------------------------------------
# 4. Stage-2 Bezier Contour Pinning & Fast UV Reprojection Tests
# ---------------------------------------------------------------------------

def test_bezier_pin_fit_reduces_rms_preserves_manifold_symmetry_and_reprojects():
    # Cubic & multi-segment Bezier sampling sanity
    c4 = sample_cubic_bezier([[0, 0], [10, 20], [30, 20], [40, 0]], n_samples=17)
    assert c4.shape == (17, 2)
    np.testing.assert_allclose(c4[0], [0, 0], atol=1e-5)
    np.testing.assert_allclose(c4[-1], [40, 0], atol=1e-5)
    c7 = sample_cubic_bezier([[0, 0], [5, 10], [15, 10], [20, 0], [25, -10], [35, -10], [40, 0]], n_samples=25)
    assert c7.shape == (25, 2)
    np.testing.assert_allclose(c7[-1], [40, 0], atol=1e-5)

    # Build a smooth synthetic head sphere facing -Y with front & right-profile cameras
    verts, faces, uvs = _make_sphere_mesh((0.0, 0.0, 0.0), 0.10, n_lat=18, n_lon=28)
    K = np.array([[900.0, 0.0, 256.0], [0.0, 900.0, 256.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_front, t_front = look_at(np.array([0.0, -0.60, 0.0]), (0.0, 0.0, 0.0))
    R_prof, t_prof = look_at(np.array([0.60, 0.0, 0.0]), (0.0, 0.0, 0.0))
    cameras = {
        "front": {"K": K, "R": R_front, "t": t_front},
        "profile_right": {"K": K, "R": R_prof, "t": t_prof},
    }

    # Select nose-bridge vertices (near x=0, y < -0.07, z in [-0.03, 0.04])
    nose_idx = np.flatnonzero((np.abs(verts[:, 0]) < 0.015) & (verts[:, 1] < -0.07) & (verts[:, 2] >= -0.03) & (verts[:, 2] <= 0.04))
    nose_idx = nose_idx[np.argsort(-verts[nose_idx, 2])]
    # Select right-jawline vertices (x > 0.055, y < 0.02, z in [-0.08, -0.01])
    jaw_idx = np.flatnonzero((verts[:, 0] > 0.055) & (verts[:, 1] < 0.02) & (verts[:, 2] >= -0.08) & (verts[:, 2] <= -0.01))
    jaw_idx = jaw_idx[np.argsort(-verts[jaw_idx, 2])]
    assert len(nose_idx) >= 3 and len(jaw_idx) >= 3

    # Create target Bezier curves shifted cleanly from rest projections:
    # Nose bridge pushed +12 px forward (-Y -> +u in right-profile camera where +X looks toward -X)
    uv_nose_rest, _ = project_points_pinhole(verts[nose_idx], K, R_prof, t_prof)
    nose_ctrl = uv_nose_rest[np.linspace(0, len(uv_nose_rest) - 1, 4).astype(int)] + np.array([12.0, 0.0])

    # Jawline tapered inward by -11 px in front view (symmetric across X=0!)
    uv_jaw_rest, _ = project_points_pinhole(verts[jaw_idx], K, R_front, t_front)
    jaw_ctrl = uv_jaw_rest[np.linspace(0, len(uv_jaw_rest) - 1, 4).astype(int)] + np.array([-11.0, 0.0])

    pins = [
        BezierContourPin("profile_right", "nose_bridge", nose_ctrl, nose_idx, weight=1.0, support_radius_m=0.035, symmetric=False),
        BezierContourPin("front", "jawline_l", jaw_ctrl, jaw_idx, weight=1.0, support_radius_m=0.035, symmetric=True),
    ]

    res = solve_bezier_pin_deformation(
        verts,
        faces,
        pins,
        cameras,
        max_disp_m=0.020,
        n_iters=6,
        reg_lambda=0.12,
    )
    assert res.rms_px_before > 8.0
    assert res.rms_px_after < res.rms_px_before * 0.30, (
        f"Expected >70% RMS reduction, got {res.rms_px_before:.2f} -> {res.rms_px_after:.2f} px"
    )
    assert res.quality_report["degenerate_count"] == 0
    assert res.quality_report["flipped_count"] == 0
    assert 0.5 < res.quality_report["min_stretch"] <= res.quality_report["max_stretch"] < 2.0

    # Verify symmetry: jaw vertices on opposite side (-X) should also move inward symmetrically
    opp_jaw_idx = np.flatnonzero((verts[:, 0] < -0.055) & (verts[:, 1] < 0.02) & (verts[:, 2] >= -0.08) & (verts[:, 2] <= -0.01))
    disp = res.deformed_verts - verts
    assert float(np.mean(disp[jaw_idx, 0])) < -0.002  # +X side moved inward (-X)
    assert float(np.mean(disp[opp_jaw_idx, 0])) > 0.002  # -X side moved inward (+X)

    # Verify MorphBank pre-solve + stiffness_mask freezing work together cleanly
    nose_morph = np.zeros_like(verts)
    nose_morph[:, 1] = -0.012 * np.exp(-0.5 * (np.linalg.norm(verts - np.array([0.0, -0.10, 0.0]), axis=1) / 0.04) ** 2)
    mb = MorphBank.from_arrays({"Nose_Potrusion": nose_morph}, bounds={"Nose_Potrusion": (-1.0, 1.5)})
    stiff = np.zeros((len(verts),), dtype=np.float32)
    frozen_mask = verts[:, 1] > 0.05  # back of head completely frozen (stiffness=1.0)
    stiff[frozen_mask] = 1.0
    res_mb = solve_bezier_pin_deformation(
        verts,
        faces,
        [pins[0]],
        cameras,
        stiffness_mask=stiff,
        morph_bank=mb,
        max_disp_m=0.020,
        n_iters=4,
    )
    assert res_mb.rms_px_after < res_mb.rms_px_before * 0.30
    assert "Nose_Potrusion" in res_mb.morph_weights
    assert float(np.linalg.norm(res_mb.deformed_verts[frozen_mask] - verts[frozen_mask], axis=1).max()) < 1e-4

    # Fast localized UV patch reprojection
    base_tex = np.full((256, 256, 3), 120, dtype=np.uint8)
    front_img = np.zeros((512, 512, 3), dtype=np.uint8)
    front_img[..., 0] = 210
    front_img[..., 1] = 150
    front_img[..., 2] = 175
    changed_mask = np.linalg.norm(disp, axis=1) > 1e-4
    reproj = fast_reproject_uv_patch(
        res.deformed_verts,
        faces,
        uvs,
        cameras,
        {"front": front_img},
        base_tex,
        changed_vert_mask=changed_mask,
        tex_size=256,
    )
    assert reproj.shape == (256, 256, 3)
    assert reproj.dtype == np.uint8
    # Patched texels should move clearly toward front_img color while untouched texels remain base_tex
    diff_px = np.abs(reproj.astype(np.int32) - base_tex.astype(np.int32)).sum(axis=-1)
    assert int((diff_px > 10).sum()) > 100
    assert int((diff_px == 0).sum()) > 1000


# ---------------------------------------------------------------------------
# 5. Parametric Photo-to-Body Regressor Tests
# ---------------------------------------------------------------------------

def test_body_regressor_recovers_morphs_distance_iou_and_updates_rig():
    V0, F, morphs, rest_joints = _make_parametric_body_mesh()
    reg = build_joint_regressor_from_mesh(V0, rest_joints, k_neighbors=16, sigma_m=0.06)

    # Ground-truth deformed body: wider hips (+0.85), narrower waist (-0.75), taller torso (+0.70)
    gt_w = {"hips_width": 0.85, "waist_width": -0.75, "torso_height": 0.70}
    V_gt = V0.astype(np.float64).copy()
    for k, val in gt_w.items():
        V_gt += val * morphs[k]

    H, W = 320, 240
    K = np.array([[420.0, 0.0, W * 0.5], [0.0, 420.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    # True cameras at distance 2.65 m; initial cameras perturbed by +0.35 m (3.00 m -> too far!)
    R_front, t_front_gt = look_at(np.array([0.0, -2.65, 0.88]), (0.0, 0.0, 0.88))
    R_prof, t_prof_gt = look_at(np.array([2.65, 0.0, 0.88]), (0.0, 0.0, 0.88))

    sil_front = rasterize_silhouette_mask(V_gt, F, K, R_front, t_front_gt, H, W)
    sil_prof = rasterize_silhouette_mask(V_gt, F, K, R_prof, t_prof_gt, H, W)

    # Perturb initial camera distance (+0.35 m along optical Z)
    t_front_init = t_front_gt + np.array([0.0, 0.0, 0.35])
    t_prof_init = t_prof_gt + np.array([0.0, 0.0, 0.35])

    views = [
        BodyViewObservation("body_front", sil_front, K, R_front, t_front_init),
        BodyViewObservation("body_profile", sil_prof, K, R_prof, t_prof_init),
    ]
    cfg = BodyRegressorConfig(
        max_iters=30,
        optimize_focal=False,
        optimize_distance=True,
        reg_lambda=0.05,
        silhouette_weight=1.5,
    )
    res = solve_parametric_body(
        V0,
        F,
        morphs,
        views,
        joint_regressor=reg,
        rest_joints=rest_joints,
        config=cfg,
    )

    # Mean silhouette IoU improves dramatically and exceeds 0.94
    assert res.iou_after > res.iou_before + 0.12
    assert res.iou_after > 0.94

    # Ground-truth morph weights & camera distance shift recovered accurately
    assert abs(res.morph_weights["hips_width"] - gt_w["hips_width"]) < 0.22
    assert abs(res.morph_weights["waist_width"] - gt_w["waist_width"]) < 0.22
    assert abs(res.morph_weights["torso_height"] - gt_w["torso_height"]) < 0.25
    assert abs(res.updated_cameras["body_front"]["delta_z"] - (-0.35)) < 0.12

    # Rig auto-updated to match solved body
    assert res.updated_rig is not None
    gt_rig = recompute_rig_from_mesh(V_gt.astype(np.float32), reg, rest_joints)
    jidx = {n: i for i, n in enumerate(res.updated_rig.joint_names)}
    assert np.linalg.norm(res.updated_rig.heads[jidx["head"]] - gt_rig.heads[jidx["head"]]) < 0.025

    # Also verify joint optimization with 2D pose keypoints + optimize_focal=True
    kp_front, _ = project_points_pinhole(gt_rig.heads, K, R_front, t_front_gt)
    kp_prof, _ = project_points_pinhole(gt_rig.heads, K, R_prof, t_prof_gt)
    views_kp = [
        BodyViewObservation("body_front", sil_front, K, R_front, t_front_init, pose_keypoints_2d=kp_front, pose_conf=np.ones(len(kp_front))),
        BodyViewObservation("body_profile", sil_prof, K, R_prof, t_prof_init, pose_keypoints_2d=kp_prof, pose_conf=np.ones(len(kp_prof))),
    ]
    res_kp = solve_parametric_body(
        V0,
        F,
        morphs,
        views_kp,
        joint_regressor=reg,
        rest_joints=rest_joints,
        config=BodyRegressorConfig(max_iters=30, optimize_focal=True, optimize_distance=True, keypoint_weight=1.0),
    )
    assert res_kp.iou_after > 0.94
    assert res_kp.updated_rig is not None


# ---------------------------------------------------------------------------
# 6. Rust-vs-NumPy Parity & Fallback Verification for All 4 `geom_rig` Kernels
# ---------------------------------------------------------------------------

def _make_kernel_fixtures():
    rng = np.random.default_rng(42)
    verts = rng.uniform(-0.5, 0.5, size=(512, 3)).astype(np.float32)

    # CSR sparse joint regressor (32 joints x 8 weights each)
    n_j, k = 32, 8
    row_ptr = np.arange(0, (n_j + 1) * k, k, dtype=np.uint32)
    col_idx = rng.integers(0, len(verts), size=(n_j * k,), dtype=np.uint32)
    w_raw = rng.uniform(0.1, 1.0, size=(n_j, k)).astype(np.float32)
    w_raw /= w_raw.sum(axis=1, keepdims=True)
    weights = w_raw.ravel()
    offsets = rng.uniform(-0.02, 0.02, size=(n_j, 3)).astype(np.float32)

    # RBF anchors
    anchors = rng.uniform(-0.4, 0.4, size=(12, 3)).astype(np.float32)
    deltas = rng.uniform(-0.03, 0.03, size=(12, 3)).astype(np.float32)
    radii = rng.uniform(0.08, 0.25, size=(12,)).astype(np.float32)
    stiffness = rng.uniform(0.0, 1.0, size=(len(verts),)).astype(np.float32)

    # Camera
    K = np.array([[850.0, 0.0, 256.0], [0.0, 850.0, 256.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    R, t = look_at(np.array([0.3, -1.8, 0.2]), (0.0, 0.0, 0.0))

    # Mesh for quality check
    rest_m, faces_m, _ = _make_sphere_mesh((0.0, 0.0, 0.0), 0.25, n_lat=10, n_lon=14)
    def_m = rest_m.copy()
    def_m[:, 0] *= 1.15
    def_m[:, 2] *= 0.90
    return (verts, row_ptr, col_idx, weights, offsets, anchors, deltas, radii, stiffness, K, R, t, rest_m, def_m, faces_m)


def test_geom_rig_numpy_fallback_kernels():
    verts, row_ptr, col_idx, weights, offsets, anchors, deltas, radii, stiffness, K, R, t, rest_m, def_m, faces_m = (
        _make_kernel_fixtures()
    )
    j_np = eval_sparse_joint_regressor(row_ptr, col_idx, weights, verts, offsets=offsets, force_numpy=True)
    assert j_np.shape == (32, 3)

    r_wend = rbf_bezier_displace(verts, anchors, deltas, radii, stiffness=stiffness, max_disp=0.015, kernel="wendland_c2", force_numpy=True)
    r_gaus = rbf_bezier_displace(verts, anchors, deltas, radii, stiffness=stiffness, max_disp=0.015, kernel="gaussian", force_numpy=True)
    assert float(np.linalg.norm(r_wend - verts, axis=1).max()) <= 0.015 + 1e-5
    assert float(np.linalg.norm(r_gaus - verts, axis=1).max()) <= 0.015 + 1e-5

    uv_np, d_np = project_points_pinhole(verts, K, R, t, force_numpy=True)
    assert uv_np.shape == (len(verts), 2) and d_np.shape == (len(verts),)
    assert np.all(d_np > 0.5)

    q_np = mesh_edge_quality(rest_m, def_m, faces_m, force_numpy=True)
    assert q_np["degenerate_count"] == 0 and q_np["flipped_count"] == 0
    assert 0.85 <= q_np["min_stretch"] <= q_np["max_stretch"] <= 1.20


@pytest.mark.skipif(
    not has_geom_rig_rust_kernels(),
    reason="moppet_core native library has not been rebuilt with Phase 2 geom_rig symbols yet",
)
def test_geom_rig_rust_vs_numpy_parity():
    verts, row_ptr, col_idx, weights, offsets, anchors, deltas, radii, stiffness, K, R, t, rest_m, def_m, faces_m = (
        _make_kernel_fixtures()
    )

    # 1. Sparse joint regressor parity
    j_rs = eval_sparse_joint_regressor(row_ptr, col_idx, weights, verts, offsets=offsets, force_numpy=False)
    j_np = eval_sparse_joint_regressor(row_ptr, col_idx, weights, verts, offsets=offsets, force_numpy=True)
    np.testing.assert_allclose(j_rs, j_np, atol=1e-4)

    # 2. Wendland-C2 and Gaussian RBF displacement parity
    for kern in ("wendland_c2", "gaussian"):
        d_rs = rbf_bezier_displace(verts, anchors, deltas, radii, stiffness=stiffness, max_disp=0.015, kernel=kern, force_numpy=False)
        d_np = rbf_bezier_displace(verts, anchors, deltas, radii, stiffness=stiffness, max_disp=0.015, kernel=kern, force_numpy=True)
        np.testing.assert_allclose(d_rs, d_np, atol=1e-4)

    # 3. Batched pinhole projection parity
    uv_rs, dep_rs = project_points_pinhole(verts, K, R, t, force_numpy=False)
    uv_np, dep_np = project_points_pinhole(verts, K, R, t, force_numpy=True)
    np.testing.assert_allclose(uv_rs, uv_np, atol=1e-4)
    np.testing.assert_allclose(dep_rs, dep_np, atol=1e-4)

    # 4. Mesh edge quality parity
    q_rs = mesh_edge_quality(rest_m, def_m, faces_m, force_numpy=False)
    q_np = mesh_edge_quality(rest_m, def_m, faces_m, force_numpy=True)
    assert q_rs["degenerate_count"] == q_np["degenerate_count"]
    assert q_rs["flipped_count"] == q_np["flipped_count"]
    for key in ("min_stretch", "max_stretch", "mean_stretch"):
        assert abs(float(q_rs[key]) - float(q_np[key])) < 1e-4
