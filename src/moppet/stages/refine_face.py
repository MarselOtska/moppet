"""Stage 2B + 2C: Multi-view PnP camera solve, PyTorch differentiable normal/landmark/silhouette refinement,
semantic sculpt nudges, and Sumner & Popovic Deformation Transfer."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import os

import torch

from moppet.core.blender_runner import run_blender_script
from moppet.core.mesh_io import patch_glb_moppet_materials
from moppet.base.mpfb2_hd_adapter import default_base_material_extras
from moppet.schema import BaseTopologyManifest, FaceFitParams, IngestAudit, ReferenceView
from moppet.stages.deformation_transfer import DeformationTransferSolver
from moppet.stages.diff_raster import (
    chamfer_silhouette_loss,
    project_opencv,
    render_differentiable_marigold_normals,
)
from moppet.stages.features import (
    FEATURE_GROUPS,
    feature_landmark_weights,
    sanitize_landmark_map,
)
from moppet.stages.ingest import _load_neural_normals
from moppet.stages.nricp_wrap import (
    align_target_head_by_landmarks,
    load_glb_positions_and_faces,
    non_rigid_icp_wrap,
)


def _refine_camera_inliers(
    xyz: np.ndarray,
    pixels: np.ndarray,
    intrinsics: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine a fixed consensus in the face frame, then restore the original world frame.

    The head is offset from the rig origin. Rotating around that origin makes a small
    rotation nearly interchangeable with a translation. OpenCV's LM solvers across
    versions can then select different focal lengths for identical inliers.
    """
    from scipy.optimize import least_squares

    center = xyz.mean(axis=0)
    local = xyz - center
    r0 = rotation.reshape(3)
    t0 = translation.reshape(3) + cv2.Rodrigues(r0)[0] @ center
    initial = np.concatenate((r0, t0))

    def residual(pose: np.ndarray) -> np.ndarray:
        projected, _ = cv2.projectPoints(local, pose[:3], pose[3:], intrinsics, None)
        return (projected.reshape(-1, 2) - pixels).ravel()

    def jacobian(pose: np.ndarray) -> np.ndarray:
        _, jac = cv2.projectPoints(local, pose[:3], pose[3:], intrinsics, None)
        return jac[:, :6]

    try:
        result = least_squares(
            residual, initial, jac=jacobian, method="trf", max_nfev=50, ftol=1e-12, xtol=1e-10
        )
    except (cv2.error, ValueError, np.linalg.LinAlgError, FloatingPointError):
        return rotation, translation
    if not result.success or not np.isfinite(result.x).all():
        return rotation, translation
    rot = result.x[:3]
    matrix, _ = cv2.Rodrigues(rot)
    if np.any(local @ matrix[2] + result.x[5] <= 0):
        return rotation, translation
    restored = result.x[3:] - matrix @ center
    return rot.reshape(3, 1), restored.reshape(3, 1)


def solve_camera_pnp(
    pts_3d: np.ndarray,
    pts_2d: np.ndarray,
    img_w: int,
    img_h: int,
    focal_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve perspective (R_w2c, t_w2c, K) by RANSAC and fixed-inlier focal search."""
    p3 = pts_3d.astype(np.float64)
    p2 = pts_2d.astype(np.float64)
    scales = [focal_scale] if focal_scale is not None else [1.75, 2.0, 2.35, 2.7]

    best_err = float("inf")
    best_sol: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    for fs in scales:
        focal = max(img_w, img_h) * float(fs)
        K = np.array(
            [[focal, 0.0, img_w * 0.5], [0.0, focal, img_h * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            p3, p2, K, None, reprojectionError=max(img_w, img_h) * 0.015, flags=cv2.SOLVEPNP_EPNP
        )
        if not ok or inliers is None or len(inliers) < 6:
            ok, rvec, tvec = cv2.solvePnP(p3, p2, K, None, flags=cv2.SOLVEPNP_EPNP)
            if not ok:
                continue
            inl_idx = np.arange(len(p3))
        else:
            inl_idx = inliers.ravel()

        rvec, tvec = _refine_camera_inliers(p3[inl_idx], p2[inl_idx], K, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape(3)
        proj, _ = cv2.projectPoints(p3, rvec, tvec, K, None)
        err = float(np.median(np.linalg.norm(proj.reshape(-1, 2) - p2, axis=1)))
        if err < best_err:
            best_err = err
            best_sol = (R.astype(np.float64), t.astype(np.float64), K)

    if best_sol is None:
        raise RuntimeError("OpenCV solvePnP failed to converge")
    return best_sol


def _landmark_pixels(
    points: np.ndarray, width: int, height: int, supported: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Use the same finite, uncropped image support in the camera and displacement fits."""
    xy = np.array(points[:, :2], dtype=np.float64, copy=True)
    ok = supported & np.isfinite(xy).all(axis=1)
    if ok.any() and float(xy[ok].max()) <= 1.5:
        xy *= (width, height)
    ok &= (xy >= 16.0).all(axis=1) & (xy <= (width - 16, height - 16)).all(axis=1)
    return xy, ok


def _landmark_camera(
    view: ReferenceView,
    mapping: dict[str, Any] | None,
    vertices: np.ndarray,
    faces: np.ndarray,
    landmarks: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The initial and post-fit cameras must agree on which correspondences can be used."""
    if (
        view.kind not in ("front", "three_quarter_left", "three_quarter_right")
        or landmarks is None or mapping is None or len(landmarks) != mapping["count"]
    ):
        return None
    hits = np.array(mapping.get("ray_hit", [True] * len(landmarks)), dtype=bool, copy=True)
    hits[468:] = False  # Iris position is gaze-dependent.
    face_ids = np.asarray(mapping["face_idx"], dtype=np.int64)
    bary = np.asarray(mapping["bary"], dtype=np.float64)
    hits &= (face_ids >= 0) & (face_ids < len(faces)) & np.isfinite(bary).all(axis=1)
    pixels, usable = _landmark_pixels(landmarks, view.width, view.height, hits)
    if usable.sum() < 20:
        return None
    xyz = (vertices[faces[face_ids[usable]]] * bary[usable, :, None]).sum(axis=1)
    return solve_camera_pnp(xyz, pixels[usable], view.width, view.height)


def estimate_canonical_view_camera(
    head_verts: np.ndarray,
    view_kind: str,
    img_w: int,
    img_h: int,
    focal_scale: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fallback calibrated portrait camera for views without detected 2D landmarks (e.g. profile/back)."""
    center = head_verts.mean(axis=0)
    span_z = float(head_verts[:, 2].max() - head_verts[:, 2].min())
    dist = max(span_z * 2.6, 0.65)

    yaw_deg = {
        "front": 0.0,
        "three_quarter_left": 38.0,
        "three_quarter_right": -38.0,
        "profile_left": 90.0,
        "profile_right": -90.0,
        "back": 180.0,
        "three_quarter_back_left": 140.0,
        "three_quarter_back_right": -140.0,
    }.get(view_kind, 0.0)

    ang = np.radians(yaw_deg)
    # Front camera is at -Y looking toward +Y; positive yaw moves camera toward +X (subject's left)
    cam_pos = center + np.array([np.sin(ang) * dist, -np.cos(ang) * dist, 0.0], dtype=np.float64)
    z_axis = center - cam_pos
    z_axis /= np.linalg.norm(z_axis) + 1e-12
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up_world)
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    y_axis = np.cross(z_axis, x_axis)  # OpenCV +Y points downward

    # Rows of R_w2c are camera axes expressed in world coords
    R_w2c = np.vstack([x_axis, y_axis, z_axis])
    t_w2c = -R_w2c @ cam_pos
    focal = max(img_w, img_h) * focal_scale
    K = np.array([[focal, 0.0, img_w * 0.5], [0.0, focal, img_h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return R_w2c, t_w2c, K


def _extract_contour_points(
    mask_path: str | Path,
    max_pts: int = 384,
    y_max_px: float | None = None,
    shirt_mask_path: str | Path | None = None,
) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros((0, 2), dtype=np.float32)
    bin_m = (mask > 127).astype(np.uint8)
    if shirt_mask_path is not None and Path(shirt_mask_path).exists():
        sm = cv2.imread(str(shirt_mask_path), cv2.IMREAD_GRAYSCALE)
        if sm is not None:
            if sm.shape != bin_m.shape:
                sm = cv2.resize(sm, (bin_m.shape[1], bin_m.shape[0]), interpolation=cv2.INTER_NEAREST)
            sm_dil = cv2.dilate((sm > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            bin_m[sm_dil > 0] = 0
    if y_max_px is not None:
        y_cut = max(1, min(bin_m.shape[0], int(round(y_max_px))))
        bin_m[y_cut:, :] = 0
    contours, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    largest = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    # Drop the artificial flat horizontal bottom cut segment at y_max_px so it doesn't pull neck verts!
    if y_max_px is not None:
        keep = largest[:, 1] < (float(y_max_px) - 3.0)
        if np.sum(keep) >= 32:
            largest = largest[keep]
    if len(largest) > max_pts:
        idx = np.linspace(0, len(largest) - 1, max_pts).astype(np.int64)
        largest = largest[idx]
    return largest


def _extract_exposed_skin_contour(
    masks_dir: str | Path,
    max_pts: int = 360,
    y_max_px: float | None = None,
) -> np.ndarray:
    """Extract ONLY exposed skin-vs-background boundary points (strictly excluding hair & shirt borders!).

    On hair-bearing reference portraits without bare-head silhouettes, using `head_silhouette.png`
    pulls the bare skull, cheeks, and chin outward/downward toward hanging hair. Extracting only the
    exposed skin-vs-background border gives razor-clean profile/3-4 nose, lips, chin, submental
    underside, and lower-jaw contours with zero hair contamination.
    """
    mdir = Path(masks_dir)
    sk_p = mdir / "skin.png"
    if not sk_p.exists():
        return np.zeros((0, 2), dtype=np.float32)
    sk_img = cv2.imread(str(sk_p), cv2.IMREAD_GRAYSCALE)
    if sk_img is None:
        return np.zeros((0, 2), dtype=np.float32)
    ih, iw = sk_img.shape[:2]
    sk = sk_img > 127
    hr_p = mdir / "hair.png"
    sh_p = mdir / "shirt.png"
    hr = np.zeros_like(sk)
    sh = np.zeros_like(sk)
    if hr_p.exists():
        hm = cv2.imread(str(hr_p), cv2.IMREAD_GRAYSCALE)
        if hm is not None:
            if hm.shape[:2] != (ih, iw):
                hm = cv2.resize(hm, (iw, ih), interpolation=cv2.INTER_NEAREST)
            hr = hm > 127
    if sh_p.exists():
        sm = cv2.imread(str(sh_p), cv2.IMREAD_GRAYSCALE)
        if sm is not None:
            if sm.shape[:2] != (ih, iw):
                sm = cv2.resize(sm, (iw, ih), interpolation=cv2.INTER_NEAREST)
            sh = sm > 127

    bg = ~(sk | hr | sh)
    bg_dil = cv2.dilate(bg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    hr_dil = cv2.dilate(hr.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    sh_dil = cv2.dilate(sh.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    sk_er = cv2.erode(sk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    exposed = sk & (~sk_er) & bg_dil & (~hr_dil) & (~sh_dil)
    if y_max_px is not None:
        y_cut = max(1, min(ih, int(round(y_max_px)) - 3))
        exposed[y_cut:, :] = False
    ys, xs = np.nonzero(exposed)
    if len(xs) < 24:
        return np.zeros((0, 2), dtype=np.float32)
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, max_pts).astype(np.int64)
        pts = pts[idx]
    return pts


def _build_laplacian_edges_torch(faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = torch.cat([e01, e12, e20], dim=0)
    return edges[:, 0], edges[:, 1]


def apply_semantic_sculpt_nudges(
    verts: np.ndarray,
    manifest: BaseTopologyManifest,
    params: FaceFitParams,
    *,
    head_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Apply smooth, bounded semantic sculpt nudges (in mm) for agent-driven likeness polishing."""
    out = verts.astype(np.float64).copy()
    eye_l = np.asarray(manifest.eye_sockets["left"].center, dtype=np.float64)
    eye_r = np.asarray(manifest.eye_sockets["right"].center, dtype=np.float64)
    eye_mid = 0.5 * (eye_l + eye_r)
    ipd = float(np.linalg.norm(eye_l - eye_r))
    head_idx = np.asarray(manifest.region_masks.get("head", []), dtype=np.int64)
    if len(head_idx) == 0:
        return out.astype(np.float32)

    hv = out[head_idx]
    if head_weight is not None and len(head_weight) == len(out):
        t_hw = np.clip((np.asarray(head_weight[head_idx], dtype=np.float64) - 0.08) / 0.35, 0.0, 1.0)
        hw_fade = t_hw * t_hw * (3.0 - 2.0 * t_hw)
    else:
        hw_fade = np.ones(len(head_idx), dtype=np.float64)

    def gaussian_bump(center: np.ndarray, sigma: np.ndarray, delta_xyz: np.ndarray, *, use_hw_fade: bool = False):
        d = (hv - center[None, :]) / np.maximum(sigma[None, :], 1e-4)
        w = np.exp(-0.5 * np.sum(d * d, axis=1))
        if use_hw_fade:
            w = w * hw_fade
        hv[:] += w[:, None] * delta_xyz[None, :]

    # Cheekbone prominence (bilateral outward/forward adjustment)
    if abs(params.cheekbone_prominence_mm) > 1e-4:
        amt = params.cheekbone_prominence_mm * 0.001
        for sign in (-1.0, 1.0):
            c = eye_mid + np.array([sign * ipd * 0.72, -ipd * 0.12, -ipd * 0.34])
            gaussian_bump(c, np.array([ipd * 0.35, ipd * 0.35, ipd * 0.28]), np.array([sign * amt, -0.4 * amt, 0.0]))

    # Jaw taper (positive = narrower, softer V-jawline; smoothly faded by head_weight to prevent neck step!)
    if abs(params.jaw_taper_mm) > 1e-4:
        amt = params.jaw_taper_mm * 0.001
        for sign in (-1.0, 1.0):
            c = eye_mid + np.array([sign * ipd * 0.78, ipd * 0.20, -ipd * 1.05])
            gaussian_bump(c, np.array([ipd * 0.38, ipd * 0.45, ipd * 0.38]), np.array([-sign * amt, 0.0, 0.0]), use_hw_fade=True)

    # Chin projection
    if abs(params.chin_projection_mm) > 1e-4:
        amt = params.chin_projection_mm * 0.001
        c = eye_mid + np.array([0.0, -ipd * 0.26, -ipd * 1.38])
        gaussian_bump(c, np.array([ipd * 0.32, ipd * 0.30, ipd * 0.22]), np.array([0.0, -amt, 0.0]), use_hw_fade=True)

    # Submental tightening (positive = lifts & tucks under-chin sac + sharpens cervicomental angle!)
    submental_mm = float(getattr(params, "submental_tighten_mm", 0.0))
    if abs(submental_mm) > 1e-4:
        amt = submental_mm * 0.001
        # Lift and draw back the submental triangle directly behind/below the chin tip (never moves front lips!)
        c_sub = eye_mid + np.array([0.0, ipd * 0.14, -ipd * 1.56])
        d_s = (hv - c_sub[None, :]) / np.maximum(np.array([ipd * 0.52, ipd * 0.44, ipd * 0.26])[None, :], 1e-4)
        w_s = np.exp(-0.5 * np.sum(d_s * d_s, axis=1)) * hw_fade
        # Guard front anterior chin tip so tightening lifts strictly behind the menton
        back_guard = np.clip((hv[:, 1] - (eye_mid[1] - ipd * 0.14)) / max(ipd * 0.18, 1e-4), 0.0, 1.0)
        hv[:, 2] += w_s * back_guard * amt
        hv[:, 1] += w_s * back_guard * (0.45 * amt)
        # Subtle bilateral mandibular border definition + sub-malar hollow
        for sign in (-1.0, 1.0):
            c_jaw = eye_mid + np.array([sign * ipd * 0.62, ipd * 0.08, -ipd * 1.18])
            gaussian_bump(
                c_jaw,
                np.array([ipd * 0.32, ipd * 0.38, ipd * 0.26]),
                np.array([-sign * 0.42 * amt, 0.18 * amt, 0.30 * amt]),
                use_hw_fade=True,
            )

    # Almond eye tilt (positive = gently lifts outer lateral canthus & brow tail into crisp feline almond shape)
    tilt_mm = float(getattr(params, "almond_eye_tilt_mm", 0.0))
    if abs(tilt_mm) > 1e-4:
        amt = tilt_mm * 0.001
        for sign, ec_side in ((1.0, eye_l), (-1.0, eye_r)):
            c_lat = ec_side + np.array([sign * ipd * 0.22, -ipd * 0.06, ipd * 0.04])
            gaussian_bump(
                c_lat,
                np.array([ipd * 0.18, ipd * 0.18, ipd * 0.14]),
                np.array([sign * 0.28 * amt, 0.0, amt]),
            )
            c_brow = ec_side + np.array([sign * ipd * 0.16, -ipd * 0.10, ipd * 0.27])
            gaussian_bump(
                c_brow,
                np.array([ipd * 0.24, ipd * 0.18, ipd * 0.13]),
                np.array([sign * 0.15 * amt, 0.0, 0.85 * amt]),
            )

    # Nose bridge height (positive = straighter/higher dorsum outward along -Y)
    if abs(params.nose_bridge_height_mm) > 1e-4:
        amt = params.nose_bridge_height_mm * 0.001
        c = eye_mid + np.array([0.0, -ipd * 0.35, -ipd * 0.20])
        gaussian_bump(c, np.array([ipd * 0.15, ipd * 0.22, ipd * 0.28]), np.array([0.0, -amt, 0.0]))

    # Nose tip drop / length (positive = lowers & lengthens nasal tip/columella along -Z and subtle -Y)
    tip_drop_mm = float(getattr(params, "nose_tip_drop_mm", 0.0))
    if abs(tip_drop_mm) > 1e-4:
        amt = tip_drop_mm * 0.001
        c_tip = eye_mid + np.array([0.0, -ipd * 0.56, -ipd * 0.46])
        gaussian_bump(c_tip, np.array([ipd * 0.20, ipd * 0.22, ipd * 0.18]), np.array([0.0, -0.35 * amt, -amt]))

    # Nose alar width (positive = broader masculine nostrils/alar base bilaterally along +-X)
    nose_w_mm = float(getattr(params, "nose_width_mm", 0.0))
    if abs(nose_w_mm) > 1e-4:
        amt = nose_w_mm * 0.001
        for sign in (-1.0, 1.0):
            c_ala = eye_mid + np.array([sign * ipd * 0.22, -ipd * 0.38, -ipd * 0.52])
            gaussian_bump(c_ala, np.array([ipd * 0.16, ipd * 0.18, ipd * 0.15]), np.array([sign * amt, -0.20 * amt, 0.0]))

    # Upper / lower lip volume: plump vermilion outward (-Y) without tearing open the center lip seam!
    z_lip_mid = eye_mid[2] - ipd * 0.89
    if abs(params.upper_lip_volume_mm) > 1e-4:
        amt = params.upper_lip_volume_mm * 0.001
        c = eye_mid + np.array([0.0, -ipd * 0.35, -ipd * 0.82])
        d = (hv - c[None, :]) / np.maximum(np.array([ipd * 0.28, ipd * 0.16, ipd * 0.09])[None, :], 1e-4)
        w = np.exp(-0.5 * np.sum(d * d, axis=1))
        # Fade vertical lift to 0 near the center mouth seam so lips never part open!
        seam_guard = np.clip((hv[:, 2] - (z_lip_mid + 0.0025)) / 0.005, 0.0, 1.0)
        hv[:, 1] -= w * amt
        hv[:, 2] += w * seam_guard * (0.25 * amt)
    if abs(params.lower_lip_volume_mm) > 1e-4:
        amt = params.lower_lip_volume_mm * 0.001
        c = eye_mid + np.array([0.0, -ipd * 0.33, -ipd * 0.96])
        d = (hv - c[None, :]) / np.maximum(np.array([ipd * 0.26, ipd * 0.16, ipd * 0.09])[None, :], 1e-4)
        w = np.exp(-0.5 * np.sum(d * d, axis=1))
        seam_guard = np.clip(((z_lip_mid - 0.0025) - hv[:, 2]) / 0.005, 0.0, 1.0)
        hv[:, 1] -= w * amt
        hv[:, 2] -= w * seam_guard * (0.25 * amt)

    out[head_idx] = hv
    return out.astype(np.float32)


def _is_neutral_reference(rv: ReferenceView) -> bool:
    """Use the camera-fit exclusions for all neutral face measurements."""
    low_n = rv.name.lower()
    # Exclude full-body views (02-*), non-neutral expressions (04-*), open-jaw/viseme shots (05-* such as
    # `05-01-AH jaw dropped` which otherwise pull the neutral lower jaw & submental chin downward!),
    # macro detail shots (06-*), and duplicate "- Copy" files from neutral face geometry solving.
    return not (
        rv.kind in ("body_front", "body_profile", "expression", "eye_closeup", "unknown")
        or low_n.startswith(("02-", "04-", "05-", "06-"))
        or any(
            tok in low_n
            for tok in (
                "body",
                "standing",
                "leaving",
                " - copy",
                "jaw dropped",
                "mouth open",
                "lips stretched",
                "lips rounded",
                "lips pressed",
                "upper teeth",
                "teeth",
                "smil",
                "laugh",
                "surpris",
                "annoy",
                "concern",
                "skept",
                "sketp",
                "eyes-closed",
                "hand",
                "palm",
                "nail",
                "lef eye",
                "right eye",
            )
        )
    )


def _neutral_front_pixels(audit: IngestAudit, indices: tuple[int, ...]) -> np.ndarray | None:
    """Select one usable front view. Unrelated misses cannot affect units or support."""
    for view in reversed(audit.views):
        if view.kind != "front" or not _is_neutral_reference(view) or not view.landmarks_path:
            continue
        if not Path(view.landmarks_path).is_file():
            continue
        points = np.load(view.landmarks_path, allow_pickle=False)
        if points.ndim != 2 or len(points) < 400 or points.shape[1] < 2:
            continue
        used = np.zeros(len(points), dtype=bool)
        used[list(indices)] = True
        pixels, valid = _landmark_pixels(points, view.width, view.height, used)
        if valid[used].all():
            # Preserve native float32 rounding for already calibrated pixel landmarks.
            return pixels.astype(np.result_type(points.dtype, np.float32), copy=False)
    return None


def _seal_center_lip_seam(
    verts: np.ndarray,
    faces: np.ndarray,
    manifest: BaseTopologyManifest,
    landmark_map: dict[str, Any] | None,
    audit: IngestAudit,
) -> np.ndarray:
    """Smoothly close MPFB2's tiny central inner-lip gap when the front reference photo has closed lips,
    eliminating dark center mouth-cavity artifacts without moving the jaw or outer lip contour."""
    if landmark_map is None or not manifest.region_masks.get("lips"):
        return verts
    # Only the two lip anchors are gathered in 3D. The canthi set the scale
    # in the reference image even when the corresponding template rays miss.
    lip_ids = [13, 14]
    face_ids = np.asarray(landmark_map["face_idx"], dtype=np.int64)
    hits = np.asarray(landmark_map.get("ray_hit", np.ones(len(face_ids))), dtype=bool)
    bary = np.asarray(landmark_map["bary"], dtype=np.float64)
    if len(face_ids) <= max(lip_ids) or hits.shape != face_ids.shape or bary.shape != (len(face_ids), 3):
        return verts
    if not hits[lip_ids].all():
        return verts
    tri = face_ids[lip_ids]
    weights = bary[lip_ids]
    if (tri < 0).any() or (tri >= len(faces)).any() or not np.isfinite(weights).all():
        return verts
    lm2d = _neutral_front_pixels(audit, (13, 14, 33, 263))
    if lm2d is None:
        return verts
    ipd_px = float(np.linalg.norm(lm2d[263] - lm2d[33]))
    if ipd_px < 1.0:
        return verts
    ref_gap_mm = abs(lm2d[14, 1] - lm2d[13, 1]) * (63.0 / ipd_px)
    if ref_gap_mm > 2.4:
        return verts

    # Never gather the fallback faces of unrelated rays, even transiently.
    upper, lower = (verts[faces[tri]].astype(np.float64) * weights[:, :, None]).sum(axis=1)
    if not (np.isfinite(upper).all() and np.isfinite(lower).all()):
        return verts
    z_up, z_lo = float(upper[2]), float(lower[2])
    gap = z_up - z_lo
    if gap <= 0.00035:
        return verts

    z_mid = 0.5 * (z_up + z_lo)
    x_mid = 0.5 * (float(upper[0]) + float(lower[0]))
    out = verts.astype(np.float64).copy()
    lip_idx = np.asarray(manifest.region_masks["lips"], dtype=np.int64)
    lip_v = out[lip_idx]
    # Smooth closure strictly in central lip parting band (|x| < 22mm, |z - z_mid| < 6.5mm), never crossing z_mid!
    wx = np.exp(-0.5 * ((lip_v[:, 0] - x_mid) / 0.013) ** 2)
    dz = lip_v[:, 2] - z_mid
    wz = np.exp(-0.5 * (dz / 0.0038) ** 2)
    pull = np.clip(gap * 0.42, 0.0, 0.0012)
    shift_z = -np.sign(dz) * np.minimum(np.abs(dz) - 0.00012, pull * wx * wz)
    shift_z = np.where(np.abs(dz) > 0.00015, shift_z, 0.0)
    lip_v[:, 2] += shift_z
    out[lip_idx] = lip_v
    return out.astype(np.float32)


def refine_face_differentiable(
    verts_init: np.ndarray,
    faces: np.ndarray,
    stiffness: np.ndarray,
    head_weight: np.ndarray,
    landmark_map: dict[str, Any] | None,
    view_targets: list[dict[str, Any]],
    params: FaceFitParams,
    *,
    device: str | None = None,
    raster_size: int = 256,
) -> tuple[np.ndarray, dict[str, float]]:
    """Stage 2B: Multi-view PyTorch differentiable optimization on the active head sub-mesh.

    Optimizes regularized vertex offsets against:
      - 2D MediaPipe landmarks (478 pts)
      - Multi-view Marigold surface normals (masked to skin & ~hair)
      - Multi-view silhouette contours (front, 3/4, profile)
      - Laplacian smoothness + edge length + L2 anchor
    """
    dev = device or os.environ.get("MOPPET_FIT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if os.environ.get("MOPPET_DETERMINISTIC") == "1":
        # Plan V4 A01/A02: reproducible fits. Off by default (changes numerics, may be slower).
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True, warn_only=True)

    # Work on active head subgraph for speed (~12k-20k verts even at subdiv L1)
    active_mask = head_weight > 0.02
    active_idx = np.nonzero(active_mask)[0]
    if len(active_idx) == 0 or not view_targets:
        return verts_init.astype(np.float32), {"steps": 0, "final_loss": 0.0}

    g2l = np.full(len(verts_init), -1, dtype=np.int64)
    g2l[active_idx] = np.arange(len(active_idx))
    f_in = active_mask[faces[:, 0]] & active_mask[faces[:, 1]] & active_mask[faces[:, 2]]
    sub_faces_np = g2l[faces[f_in]]

    verts_base_t = torch.tensor(verts_init[active_idx], dtype=torch.float32, device=dev)
    faces_t = torch.tensor(sub_faces_np, dtype=torch.int64, device=dev)
    free_w = torch.tensor(
        (1.0 - np.clip(stiffness[active_idx], 0.0, 1.0)) * np.clip(head_weight[active_idx], 0.0, 1.0),
        dtype=torch.float32,
        device=dev,
    ).unsqueeze(-1)

    edge_u, edge_v = _build_laplacian_edges_torch(faces_t)
    rest_edge_len = torch.linalg.norm(verts_base_t[edge_u] - verts_base_t[edge_v], dim=-1).detach()
    # Build sparse row-normalized 1-ring neighbor averaging matrix for smooth HD-mesh displacement preconditioning!
    # Eliminates point-pinch spikes & self-folding creases on 4x-denser SubSurf-1 meshes while keeping exact landmarks.
    n_act = len(active_idx)
    e_src = torch.cat([edge_u, edge_v], dim=0)
    e_dst = torch.cat([edge_v, edge_u], dim=0)
    deg = torch.zeros(n_act, dtype=torch.float32, device=dev)
    deg.scatter_add_(0, e_src, torch.ones_like(e_src, dtype=torch.float32))
    inv_deg = (1.0 / deg.clamp(min=1.0)).unsqueeze(-1)
    smooth_passes = 5 if n_act > 12000 else 1

    def _smooth_disp(d: torch.Tensor) -> torch.Tensor:
        out = d
        for _ in range(smooth_passes):
            acc = torch.zeros_like(out)
            acc.index_add_(0, e_src, out[e_dst])
            out = 0.35 * out + 0.65 * (acc * inv_deg)
        return out

    # Precompute unit rest face normals for differentiable anti-folding barrier (prevents lip/lid/ear triangle flips!)
    _rv0 = verts_base_t[faces_t[:, 0]]
    _rv1 = verts_base_t[faces_t[:, 1]]
    _rv2 = verts_base_t[faces_t[:, 2]]
    rest_face_n = torch.nn.functional.normalize(torch.linalg.cross(_rv1 - _rv0, _rv2 - _rv0, dim=-1), dim=-1, eps=1e-8).detach()

    # Precompute exact bilateral mirror correspondence on active head subgraph (kills unilateral 3/4 yaw twist!)
    from scipy.spatial import cKDTree as _cKDTree
    sub_base_np = verts_init[active_idx].astype(np.float64)
    mir_q = sub_base_np.copy()
    mir_q[:, 0] = -mir_q[:, 0]
    _, mir_local_idx = _cKDTree(sub_base_np).query(mir_q, k=1)
    mirror_idx_t = torch.tensor(mir_local_idx, dtype=torch.long, device=dev)
    mirror_flip_t = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float32, device=dev)

    # Map landmarks into local active subgraph
    lm_tri_v = None
    lm_bary_t = None
    lm_valid_mask = None
    if landmark_map is not None:
        lm_f_global = np.asarray(landmark_map["face_idx"], dtype=np.int64)
        lm_b_np = np.asarray(landmark_map["bary"], dtype=np.float32)
        mapped = (lm_f_global >= 0) & (lm_f_global < len(faces))
        tri_l = np.full((len(lm_f_global), 3), -1, dtype=np.int64)
        tri_l[mapped] = g2l[faces[lm_f_global[mapped]]]
        lm_valid_mask = np.all(tri_l >= 0, axis=1) & np.isfinite(lm_b_np).all(axis=1)
        if "ray_hit" in landmark_map:
            lm_valid_mask &= np.asarray(landmark_map["ray_hit"], dtype=bool)
        if np.any(lm_valid_mask):
            lm_tri_v = torch.tensor(tri_l[lm_valid_mask], dtype=torch.int64, device=dev)
            lm_bary_t = torch.tensor(lm_b_np[lm_valid_mask], dtype=torch.float32, device=dev)

    # Per-landmark feature weights emphasizing cheekbones, jaw, eyelids, nose & lips
    lm_weights_t = None
    if lm_valid_mask is not None and np.any(lm_valid_mask):
        w_all = feature_landmark_weights(len(lm_valid_mask))
        lm_weights_t = torch.tensor(w_all[lm_valid_mask], dtype=torch.float32, device=dev).unsqueeze(-1)
    # Prepare scaled per-view tensors
    prep_views = []
    for vt in view_targets:
        ih, iw = int(vt["height"]), int(vt["width"])
        scale = float(raster_size) / max(ih, iw)
        rh, rw = max(32, int(round(ih * scale))), max(32, int(round(iw * scale)))
        K_s = vt["K"].copy()
        K_s[0, :] *= rw / float(iw)
        K_s[1, :] *= rh / float(ih)

        entry: dict[str, Any] = {
            "kind": vt["kind"],
            "rh": rh,
            "rw": rw,
            "K_full": torch.tensor(vt["K"], dtype=torch.float32, device=dev),
            "K_rast": torch.tensor(K_s, dtype=torch.float32, device=dev),
            "R": torch.tensor(vt["R"], dtype=torch.float32, device=dev),
            "t": torch.tensor(vt["t"], dtype=torch.float32, device=dev),
            "iw": float(iw),
            "cached_rast": None,
        }
        if vt.get("landmarks_2d") is not None and lm_valid_mask is not None and len(vt["landmarks_2d"]) == len(lm_valid_mask):
            pixels, visible = _landmark_pixels(np.asarray(vt["landmarks_2d"]), iw, ih, lm_valid_mask)
            if vt.get("lm_vis_mask") is not None and len(vt["lm_vis_mask"]) == len(lm_valid_mask):
                visible &= np.asarray(vt["lm_vis_mask"], dtype=bool)
                entry["lm_view_weight"] = float(vt.get("lm_view_weight", 0.75))
            else:
                entry["lm_view_weight"] = float(vt.get("lm_view_weight", 1.0))
            if visible.any():
                entry["lm_2d"] = torch.tensor(pixels[visible], dtype=torch.float32, device=dev)
                usable = np.flatnonzero(visible[lm_valid_mask])
                entry["lm_rows"] = torch.tensor(usable, dtype=torch.long, device=dev)
        if vt.get("normal_map") is not None:
            n_rs = cv2.resize(vt["normal_map"], (rw, rh), interpolation=cv2.INTER_LINEAR)
            n_rs /= np.maximum(np.linalg.norm(n_rs, axis=-1, keepdims=True), 1e-6)
            entry["normal_t"] = torch.tensor(n_rs, dtype=torch.float32, device=dev)
        if vt.get("skin_mask") is not None:
            sm_rs = cv2.resize(vt["skin_mask"], (rw, rh), interpolation=cv2.INTER_NEAREST) > 127
            entry["skin_mask_t"] = torch.tensor(sm_rs, dtype=torch.bool, device=dev)
        if vt.get("contour_2d") is not None and len(vt["contour_2d"]) > 8:
            c_scaled = vt["contour_2d"].copy()
            c_scaled[:, 0] *= rw / float(iw)
            c_scaled[:, 1] *= rh / float(ih)
            entry["contour_t"] = torch.tensor(c_scaled, dtype=torch.float32, device=dev)
            entry["is_partial_skin"] = bool(vt.get("is_partial_skin", False))
            if vt.get("sil_y_max_px") is not None:
                entry["sil_y_max_rast"] = int(round(float(vt["sil_y_max_px"]) * rh / float(ih)))
        prep_views.append(entry)

    # Precompute submental region mask directly behind/below the chin tip (kills double-chin droop!)
    submental_idx_t = None
    chin_lm_local_pos = None
    if lm_valid_mask is not None and len(lm_valid_mask) > 152 and bool(lm_valid_mask[152]):
        chin_lm_local_pos = int(np.sum(lm_valid_mask[:152]))
        chin_rest = (verts_base_t[lm_tri_v[chin_lm_local_pos]] * lm_bary_t[chin_lm_local_pos].unsqueeze(-1)).sum(dim=0)
        sub_mask = (
            (verts_base_t[:, 0].abs() < 0.044)
            & (verts_base_t[:, 1] > chin_rest[1] + 0.003)
            & (verts_base_t[:, 1] < chin_rest[1] + 0.062)
            & (verts_base_t[:, 2] < chin_rest[2] + 0.012)
            & (verts_base_t[:, 2] > chin_rest[2] - 0.032)
        )
        sub_ids = torch.nonzero(sub_mask, as_tuple=False).squeeze(-1)
        if len(sub_ids) >= 8:
            submental_idx_t = sub_ids

    # Uniform smooth displacement envelope (24mm with bare silhouettes, 16mm standard for cross-phenotype nose/jaw!)
    max_disp_val = 0.024 if any(vt.get("is_bare_sil") for vt in view_targets) else 0.016
    max_disp_t = torch.full((len(active_idx), 1), max_disp_val, dtype=torch.float32, device=dev)

    delta_v = torch.zeros_like(verts_base_t, requires_grad=True)
    eff_lr = params.learning_rate * (0.65 if n_act > 12000 else 1.0)
    opt = torch.optim.Adam([delta_v], lr=eff_lr)

    last_metrics: dict[str, float] = {}
    for step in range(params.refine_steps):
        opt.zero_grad()
        disp_smooth = _smooth_disp(delta_v) * free_w
        verts = verts_base_t + disp_smooth

        loss_lm = verts.new_tensor(0.0)
        loss_norm = verts.new_tensor(0.0)
        loss_sil = verts.new_tensor(0.0)
        n_lm_v = n_norm_v = n_sil_v = 0

        for pv in prep_views:
            # 1. Feature-weighted 478 2D Landmark reprojection loss (eyes, lips, jaw, brows, cheekbones, nose)
            if "lm_2d" in pv and lm_tri_v is not None and lm_bary_t is not None:
                lm_3d = (verts[lm_tri_v] * lm_bary_t.unsqueeze(-1)).sum(dim=1)
                visible = pv["lm_rows"]
                lm_proj, _ = project_opencv(lm_3d[visible], pv["K_full"], pv["R"], pv["t"])
                per_lm = torch.nn.functional.smooth_l1_loss(lm_proj, pv["lm_2d"], reduction="none")
                if lm_weights_t is not None:
                    per_lm = per_lm * lm_weights_t[visible]
                loss_lm = loss_lm + float(pv.get("lm_view_weight", 1.0)) * per_lm.mean() / pv["iw"]
                n_lm_v += 1

            # 2. Screen-space rasterization for Marigold normals AND/OR bare-head silhouettes (refresh every 15 steps)
            need_norm = "normal_t" in pv and params.w_normal > 0.0
            need_sil = "contour_t" in pv and params.w_silhouette > 0.0
            if need_norm or need_sil:
                if step % 15 == 0:
                    pv["cached_rast"] = None
                pred_n, valid, pv["cached_rast"] = render_differentiable_marigold_normals(
                    verts,
                    faces_t,
                    pv["K_rast"],
                    pv["R"],
                    pv["t"],
                    pv["rh"],
                    pv["rw"],
                    cached_rast=pv["cached_rast"],
                )
                if need_norm:
                    mask = valid & pv["skin_mask_t"] if "skin_mask_t" in pv else valid
                    if mask.any():
                        cos_s = (pred_n * pv["normal_t"]).sum(dim=-1)
                        loss_norm = loss_norm + (1.0 - cos_s[mask]).mean()
                        n_norm_v += 1

                # 3. Bidirectional Chamfer silhouette boundary loss (cranium, ears, sharp lower jawline & chin profile!)
                if need_sil and pv["cached_rast"] is not None:
                    f_buf = pv["cached_rast"][0]
                    v_b = (f_buf >= 0).float().unsqueeze(0).unsqueeze(0)
                    eroded = -torch.nn.functional.max_pool2d(-v_b, kernel_size=3, stride=1, padding=1)
                    edge_pix = ((v_b - eroded) > 0.5)[0, 0]
                    if "sil_y_max_rast" in pv:
                        y_cut_r = max(1, min(pv["rh"], pv["sil_y_max_rast"] - 3))
                        edge_pix[y_cut_r:, :] = False
                    b_faces = f_buf[edge_pix]
                    if len(b_faces) > 8:
                        b_verts = torch.unique(faces_t[b_faces].reshape(-1))
                        if len(b_verts) > 512:
                            b_verts = b_verts[:: max(1, len(b_verts) // 512)]
                        loss_sil = loss_sil + chamfer_silhouette_loss(
                            verts,
                            b_verts,
                            pv["K_rast"],
                            pv["R"],
                            pv["t"],
                            pv["contour_t"],
                            float(pv["rw"]),
                            partial_skin_only=bool(pv.get("is_partial_skin", False)),
                        )
                        n_sil_v += 1

        if n_lm_v:
            loss_lm = loss_lm / n_lm_v
        if n_norm_v:
            loss_norm = loss_norm / n_norm_v
        if n_sil_v:
            loss_sil = loss_sil / n_sil_v

        # Coarse-to-fine regularization schedule + TRUE bilateral symmetry:
        # First 45% of steps keep strong Laplacian/edge coupling so cranium, jawline, and ears move as smooth
        # coherent anatomy (zero pinch wrinkles!); final 55% relax to lock razor-sharp jawlines, eyes & lips!
        prog = float(step) / max(float(params.refine_steps - 1), 1.0)
        if prog < 0.45:
            lap_mult = 3.6
            edge_mult = 2.0
        else:
            t_c = (prog - 0.45) / 0.55
            c_ramp = 0.5 * (1.0 + float(np.cos(np.pi * t_c)))
            lap_mult = 1.35 + (3.6 - 1.35) * c_ramp
            edge_mult = 1.15 + (2.0 - 1.15) * c_ramp

        disp = disp_smooth
        loss_lap = ((disp[edge_u] - disp[edge_v]) ** 2).mean()
        cur_edge_len = torch.linalg.norm(verts[edge_u] - verts[edge_v], dim=-1)
        loss_edge = ((cur_edge_len - rest_edge_len) ** 2).mean()
        loss_reg = (disp ** 2).mean()
        disp_mir = disp[mirror_idx_t] * mirror_flip_t
        loss_sym = ((disp - disp_mir) ** 2).mean()

        # Differentiable anti-folding barrier: blocks triangle inversion (eyelids, tear ducts, lips, chin, ears!)
        _cv0 = verts[faces_t[:, 0]]
        _cv1 = verts[faces_t[:, 1]]
        _cv2 = verts[faces_t[:, 2]]
        cur_face_n = torch.nn.functional.normalize(torch.linalg.cross(_cv1 - _cv0, _cv2 - _cv0, dim=-1), dim=-1, eps=1e-8)
        cos_fn = (cur_face_n * rest_face_n).sum(dim=-1)
        loss_fold = torch.relu(0.55 - cos_fn).pow(2).mean()

        # Submental anti-sagging guard: underside of chin behind menton (lm 152) must NEVER droop below
        # the chin tip or rest cervicomental plane into a double-chin lobe!
        loss_submental = verts.new_tensor(0.0)
        if submental_idx_t is not None and chin_lm_local_pos is not None and lm_tri_v is not None and lm_bary_t is not None:
            chin_cur = (verts[lm_tri_v[chin_lm_local_pos]] * lm_bary_t[chin_lm_local_pos].unsqueeze(-1)).sum(dim=0)
            sub_v = verts[submental_idx_t]
            sub_rest = verts_base_t[submental_idx_t]
            dy_back = torch.clamp(sub_v[:, 1] - chin_cur[1], min=0.0)
            # Taut cervicomental floor rising gently backward from the chin tip
            z_floor = torch.minimum(sub_rest[:, 2], chin_cur[2] + 0.0010 + 0.05 * dy_back)
            droop = torch.relu(z_floor - sub_v[:, 2])
            # Also prevent submental bulge pushing forward (-Y) past rest surface
            bulge_fwd = torch.relu((sub_rest[:, 1] - sub_v[:, 1]) - 0.0018)
            loss_submental = (droop.pow(2).mean() + 0.5 * bulge_fwd.pow(2).mean()) * 1.4e5

        # Scale Laplacian/edge energy cleanly with active head mesh density so 43k-tri HD meshes retain
        # identical physical bending stiffness to 5k-tri base meshes.
        density_scale = max(1.0, (float(len(active_idx)) / 8000.0) ** 1.5)
        loss = (
            params.w_landmark * 5.0 * loss_lm
            + params.w_normal * 1.4 * loss_norm
            + params.w_silhouette * 2.0 * loss_sil
            + params.w_laplacian * lap_mult * density_scale * loss_lap * 2.6e4
            + params.w_edge * edge_mult * density_scale * loss_edge * 2.2e4
            + params.w_symmetry * loss_sym * 1.1e5
            + params.w_anchor * loss_reg * 3.5e2
            + 420.0 * loss_fold
            + loss_submental
        )
        loss.backward()
        opt.step()

        # Hard clamp vertex offsets smoothly (12mm face core, up to 19mm on ears/scalp/jaw with bare silhouettes)
        with torch.no_grad():
            nrm = torch.linalg.norm(delta_v, dim=-1, keepdim=True)
            delta_v.mul_(torch.clamp(max_disp_t / nrm.clamp(min=1e-8), max=1.0))

        last_metrics = {
            "steps": float(step + 1),
            "final_loss": float(loss.item()),
            "loss_lm": float(loss_lm.item()),
            "loss_norm": float(loss_norm.item()),
            "loss_sil": float(loss_sil.item()),
            "loss_sym": float(loss_sym.item()),
        }

    # Enforce bilateral symmetry scaled by `params.w_symmetry` (preserves 0.94 at default 0.4, allows real asymmetry when lowered; W-412)
    with torch.no_grad():
        final_disp = (_smooth_disp(delta_v) * free_w).detach().cpu().numpy()
    final_disp_mir = final_disp[mir_local_idx].copy()
    final_disp_mir[:, 0] = -final_disp_mir[:, 0]
    sym_blend = min(1.0, max(0.0, float(params.w_symmetry)) / 0.4) * 0.94
    final_disp = sym_blend * (0.5 * (final_disp + final_disp_mir)) + (1.0 - sym_blend) * final_disp

    from moppet.stages.nricp_wrap import build_uniform_laplacian
    L_sub = build_uniform_laplacian(len(active_idx), sub_faces_np)
    for _ in range(3 if n_act > 12000 else 1):
        final_disp = final_disp - 0.25 * (L_sub @ final_disp)

    out_verts = verts_init.astype(np.float32).copy()
    out_verts[active_idx] = (verts_base_t.detach().cpu().numpy() + final_disp).astype(np.float32)
    if torch.cuda.is_available():
        del verts_base_t, faces_t, free_w, delta_v, opt
        torch.cuda.empty_cache()
    return out_verts, last_metrics


def _align_ears_to_bare_refs(
    verts: np.ndarray,
    neutral_verts: np.ndarray,
    solved_cameras: dict[str, dict[str, Any]],
    params: FaceFitParams,
    A_norm: Any = None,
    ear_region_indices: list[int] | None = None,
) -> np.ndarray:
    """Rigid-plateau anatomical ear placement + graph-diffused mastoid collar (ZERO ear shear, ZERO elf-spike, ZERO flips!)."""
    bare_sils = params.bare_silhouettes or {}
    bare_imgs = params.bare_images or {}
    if not bare_sils:
        return verts

    # Use FULL anatomical ear region from manifest (includes entire root, helix, antihelix & lobe -> ZERO partial-pinna shear!)
    ear_all_mask = np.zeros(len(neutral_verts), dtype=bool)
    if ear_region_indices:
        valid_e = [int(i) for i in ear_region_indices if 0 <= int(i) < len(neutral_verts)]
        ear_all_mask[valid_e] = True
    if int(ear_all_mask.sum()) < 80:
        ear_all_mask = (
            (np.abs(neutral_verts[:, 0]) > 0.056)
            & (neutral_verts[:, 1] > -0.105)
            & (neutral_verts[:, 1] < 0.025)
            & (neutral_verts[:, 2] > 1.518)
            & (neutral_verts[:, 2] < 1.662)
        )
    ear_r_mask = ear_all_mask & (neutral_verts[:, 0] < 0.0)
    if int(np.sum(ear_r_mask)) < 40:
        return verts

    er_pts = verts[ear_r_mask].astype(np.float64)
    # Use core outer pinna (x < -0.068) for concha/silhouette projection measurements so ear-root skin doesn't bias center
    er_outer = er_pts[er_pts[:, 0] < -0.066] if int(np.sum(er_pts[:, 0] < -0.066)) >= 30 else er_pts
    er_c = er_outer.mean(axis=0)
    dy_ear = 0.0
    dz_ear = 0.0
    dx_flare = 0.0

    # 1. Depth (+Y) from bare profile view
    prof_entry = next(
        (
            (n, c)
            for n, c in solved_cameras.items()
            if c.get("kind") in ("profile_right", "profile_left") and n in bare_sils
        ),
        None,
    )
    if prof_entry is not None:
        pname, pc = prof_entry
        img_p = bare_imgs.get(pname) or pc.get("image_path")
        sil_p = bare_sils.get(pname)
        if img_p and Path(img_p).exists() and sil_p and Path(sil_p).exists():
            im_g = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
            sil_g = cv2.imread(str(sil_p), cv2.IMREAD_GRAYSCALE)
            if im_g is not None and sil_g is not None:
                ih, iw = int(pc["height"]), int(pc["width"])
                if im_g.shape[:2] != (ih, iw):
                    im_g = cv2.resize(im_g, (iw, ih), interpolation=cv2.INTER_AREA)
                if sil_g.shape[:2] != (ih, iw):
                    sil_g = cv2.resize(sil_g, (iw, ih), interpolation=cv2.INTER_NEAREST)
                K = np.asarray(pc["K"], dtype=np.float64)
                R = np.asarray(pc["R"], dtype=np.float64)
                t = np.asarray(pc["t"], dtype=np.float64)
                # Guard: only estimate posterior +Y ear depth from a true near-profile view (|yaw| >= 72 deg)!
                # If the "profile" photo is actually an oblique ~50 deg three-quarter turn, dark-pixel X offset
                # confuses foreshortened cheek/jaw with posterior ear depth and shoves the ear backward.
                cam_fwd_w = R[2, :]  # OpenCV +Z camera look direction in world (+Y is front-to-back)
                yaw_abs_deg = float(np.degrees(np.arctan2(abs(float(cam_fwd_w[0])), abs(float(cam_fwd_w[1])) + 1e-9)))
                c_use = er_c.copy()
                if pc["kind"] == "profile_left":
                    c_use[0] = -c_use[0]
                p_cam = R @ c_use + t
                u3d = float((K[0, 0] * p_cam[0] / max(p_cam[2], 1e-4)) + K[0, 2])
                v3d = float((K[1, 1] * p_cam[1] / max(p_cam[2], 1e-4)) + K[1, 2])
                m_per_px = float(p_cam[2] / max(K[0, 0], 1.0))

                sil_in = cv2.erode((sil_g > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))) > 0
                y0, y1 = max(0, int(v3d - 0.11 * ih)), min(ih, int(v3d + 0.11 * ih))
                if pc["kind"] == "profile_right":
                    x0, x1 = max(0, int(u3d - 0.19 * iw)), min(iw, int(u3d + 0.08 * iw))
                else:
                    x0, x1 = max(0, int(u3d - 0.08 * iw)), min(iw, int(u3d + 0.19 * iw))
                roi_g = im_g[y0:y1, x0:x1]
                roi_m = sil_in[y0:y1, x0:x1]
                if yaw_abs_deg >= 72.0 and roi_m.sum() > 200:
                    vals = roi_g[roi_m]
                    dark = roi_m & (roi_g <= float(np.percentile(vals, 18)))
                    if dark.sum() > 50:
                        yy, xx = np.nonzero(dark)
                        u_ref = float(xx.mean() + x0)
                        v_ref = float(yy.mean() + y0)
                        du = (u3d - u_ref) if pc["kind"] == "profile_right" else (u_ref - u3d)
                        # Pure rigid translation depth alignment (up to +22mm places round human ear dead-on Profile concha!)
                        dy_ear = float(np.clip(du * m_per_px * 0.85, -0.005, 0.022))
                        # Refine ear vertical height directly from profile concha (OpenCV -Y is up -> +Z)
                        dz_prof = float(np.clip((v3d - v_ref) * m_per_px * 0.78, -0.008, 0.005))
                        dz_ear = dz_prof

    # 2. Vertical height (+Z), ear-span height (top helix -> bottom earlobe!), & 10-pin lateral contour from front bare silhouette!
    front_entry = next(
        ((n, c) for n, c in solved_cameras.items() if c.get("kind") == "front" and n in bare_sils),
        None,
    )
    pin_z_profile = None
    pin_dx_profile = None
    top_helix_lift_m = 0.0
    lobe_drop_m = 0.0
    if front_entry is not None:
        fname, fc = front_entry
        fsil = cv2.imread(str(bare_sils[fname]), cv2.IMREAD_GRAYSCALE)
        if fsil is not None:
            ih, iw = int(fc["height"]), int(fc["width"])
            if fsil.shape[:2] != (ih, iw):
                fsil = cv2.resize(fsil, (iw, ih), interpolation=cv2.INTER_NEAREST)
            Kf = np.asarray(fc["K"], dtype=np.float64)
            Rf = np.asarray(fc["R"], dtype=np.float64)
            tf = np.asarray(fc["t"], dtype=np.float64)
            p_cam = Rf @ er_c + tf
            v3d_f = float((Kf[1, 1] * p_cam[1] / max(p_cam[2], 1e-4)) + Kf[1, 2])
            m_per_px_f = float(p_cam[2] / max(Kf[0, 0], 1.0))

            p_all = (er_outer @ Rf.T) + tf[None, :]
            u_all = (p_all[:, 0] * Kf[0, 0] / np.maximum(p_all[:, 2], 1e-4)) + Kf[0, 2]
            v_all = (p_all[:, 1] * Kf[1, 1] / np.maximum(p_all[:, 2], 1e-4)) + Kf[1, 2]
            # Use true outer-pinna bounds (p8..p98, excluding high temple transition) so helix_lift is accurate!
            v3d_top = float(np.percentile(v_all, 8))
            v3d_bot = float(np.percentile(v_all, 98))
            u3d_outer = float(np.percentile(u_all, 3))

            # Detect exact ear protrusion span (top helix apex -> bottom hanging earlobe!) on BOTH front ears
            ear_spans_ref = []
            ear_edge_profiles = []
            for side_s in ("right", "left"):
                y_lo = max(4, int(v3d_f - 0.16 * ih))
                y_hi = min(ih - 4, int(v3d_f + 0.16 * ih))
                ey_list, ex_list = [], []
                for y in range(y_lo, y_hi):
                    xs = np.nonzero(fsil[y] > 127)[0]
                    if len(xs) > 30:
                        ey_list.append(y)
                        ex_list.append(int(xs.min()) if side_s == "right" else int(xs.max()))
                if len(ey_list) >= 24:
                    ey_a = np.asarray(ey_list, dtype=np.float64)
                    ex_a = np.asarray(ex_list, dtype=np.float64)
                    nb = max(6, len(ex_a) // 10)
                    base_line = np.interp(ey_a, [ey_a[0], ey_a[-1]], [float(np.median(ex_a[:nb])), float(np.median(ex_a[-nb:]))])
                    prot = (base_line - ex_a) if side_s == "right" else (ex_a - base_line)
                    pk = float(prot.max())
                    if pk >= 5.0:
                        in_e = prot >= max(3.5, 0.16 * pk)
                        ys_e = ey_a[in_e]
                        ear_spans_ref.append((float(ys_e.min()), float(ys_e.max())))
                        # Measure 10-bin horizontal outer edge from top helix to bottom earlobe
                        q_ys = np.linspace(float(ys_e.min()), float(ys_e.max()), 10)
                        q_xs = np.interp(q_ys, ey_a, ex_a)
                        ear_edge_profiles.append((side_s, q_ys, q_xs))

            if ear_spans_ref:
                v_ref_top = float(np.mean([s[0] for s in ear_spans_ref]))
                v_ref_bot = float(np.mean([s[1] for s in ear_spans_ref]))
                v_ref_mid = 0.5 * (v_ref_top + v_ref_bot)
                dz_front = float(np.clip((v3d_f - v_ref_mid) * m_per_px_f * 0.65, -0.006, 0.006))
                dz_ear = float(np.clip(0.55 * dz_ear + 0.45 * dz_front, -0.007, 0.005))
                # Explicit top-helix arch lift & hanging-earlobe drop relative to 3D outer pinna!
                # Never squash superior helix down (clamp >= 0.0); lift & round upper helix into arched dome!
                top_helix_lift_m = float(np.clip(((v3d_top - v_ref_top) * m_per_px_f - dz_ear) * 0.72, 0.0, 0.0075))
                lobe_drop_m = float(np.clip(((v_ref_bot - v3d_bot) * m_per_px_f + dz_ear) * 0.85, 0.0015, 0.0085))

                # Build smooth bilateral 10-pin outward lateral contour correction (meters per vertical height t in [0,1])!
                # t=0 -> top helix apex, t=0.5 -> mid helix, t=1.0 -> bottom hanging earlobe!
                dx_bins_list = []
                for side_s, q_ys, q_xs in ear_edge_profiles:
                    # Compare ref outer ear X against 3D ear outer X at each of the 10 height slices
                    if side_s == "left":
                        er_l = verts[ear_all_mask & (neutral_verts[:, 0] > 0.066)].astype(np.float64)
                        p_l = (er_l @ Rf.T) + tf[None, :]
                        u_s = (p_l[:, 0] * Kf[0, 0] / np.maximum(p_l[:, 2], 1e-4)) + Kf[0, 2]
                        v_s = (p_l[:, 1] * Kf[1, 1] / np.maximum(p_l[:, 2], 1e-4)) + Kf[1, 2]
                    else:
                        u_s, v_s = u_all, v_all
                    bin_h = max(6.0, (v_ref_bot - v_ref_top) / 8.0)
                    d_arr = np.zeros(10, dtype=np.float64)
                    for bi in range(10):
                        sel = np.abs(v_s - q_ys[bi]) <= bin_h
                        if np.sum(sel) >= 4:
                            u_mod = float(np.percentile(u_s[sel], 4 if side_s == "right" else 96))
                            out_need_px = (u_mod - q_xs[bi]) if side_s == "right" else (q_xs[bi] - u_mod)
                            d_arr[bi] = float(np.clip(out_need_px * m_per_px_f * 0.78, -0.004, 0.0085))
                    # Smooth 10-pin curve so ear contour stays silky continuous!
                    d_arr = cv2.GaussianBlur(d_arr.reshape(1, -1).astype(np.float32), (1, 5), 1.1).ravel().astype(np.float64)
                    dx_bins_list.append(d_arr)
                if dx_bins_list:
                    pin_dx_profile = np.mean(dx_bins_list, axis=0)
                    pin_z_profile = np.linspace(float(er_outer[:, 2].max()), float(er_outer[:, 2].min()), 10)
                    dx_flare = float(np.clip(np.median(pin_dx_profile), -0.002, 0.0055))

    if abs(dy_ear) < 5e-4 and abs(dz_ear) < 5e-4 and abs(dx_flare) < 5e-4 and abs(lobe_drop_m) < 5e-4:
        return verts

    print(
        f"[refine_face] 10-pin anatomical ear+lobe sculpt: dy={dy_ear*1000:+.1f}mm dz={dz_ear*1000:+.1f}mm "
        f"flare={dx_flare*1000:+.1f}mm helix_lift={top_helix_lift_m*1000:+.1f}mm lobe_drop={lobe_drop_m*1000:+.1f}mm",
        flush=True,
    )
    out = verts.astype(np.float64).copy()
    for sign_x in (-1.0, 1.0):
        # Strictly rigid plateau (w=1.0) on the ENTIRE anatomical ear region + 64-pass harmonic collar -> ZERO flips!
        pinna = ear_all_mask & (neutral_verts[:, 0] * sign_x > 0.0)
        face_lock = (neutral_verts[:, 1] < -0.102) | (neutral_verts[:, 0] * sign_x < 0.036)
        w = pinna.astype(np.float64)
        if A_norm is not None:
            for _ in range(64):
                w = A_norm @ w
                w[pinna] = 1.0
                w[face_lock] = 0.0

        # Smooth anatomical shape sculpting inside pinna:
        #   - 10-pin vertical contour match (rounds upper helix, fills mid-ear & fleshy hanging earlobe!)
        #   - Smooth hanging earlobe drop (-Z) & round lobule volume at bottom 35% of ear
        #   - Smooth superior helix arch lift (+Z) at top 30% of ear
        p_out = out[pinna & (neutral_verts[:, 0] * sign_x > 0.066)]
        if len(p_out) < 20:
            p_out = out[pinna]
        z_hi = float(np.percentile(p_out[:, 2], 97))
        z_lo = float(np.percentile(p_out[:, 2], 3))
        z_span = max(z_hi - z_lo, 0.035)
        c_side = p_out.mean(axis=0)
        # Normalized vertical position along ear: 0 = bottom earlobe, 1 = top helix apex
        t_z = np.clip((out[:, 2] - z_lo) / z_span, 0.0, 1.0)
        # Smooth outer-pinna weight (fades smoothly to 0 at ear root |x|<=0.064 so skull junction stays silky smooth!)
        w_outer = np.clip((out[:, 0] * sign_x - 0.062) / 0.014, 0.0, 1.0)
        w_outer = w_outer * w_outer * (3.0 - 2.0 * w_outer)

        # Evaluate 10-pin lateral contour delta smoothly along Z (pin 0 = top t_z=1, pin 9 = lobe t_z=0)
        if pin_dx_profile is not None:
            dx_local = np.interp(1.0 - t_z, np.linspace(0.0, 1.0, len(pin_dx_profile)), pin_dx_profile)
        else:
            dx_local = np.full(len(out), dx_flare, dtype=np.float64)

        # Rounded hanging earlobe (lobule) fullness & downward drop (peaks smoothly at bottom 32% of ear!)
        w_lobe = np.exp(-0.5 * ((t_z - 0.14) / 0.24) ** 2)
        # Smooth rounded superior helix dome arch: lift inner-top helix dome gently (+3.2mm) while tucking
        # any sharp outer-top point smoothly inward (-3.5mm) & rounding it down into a natural C-curve!
        w_helix_dome = np.exp(-0.5 * ((t_z - 0.90) / 0.18) ** 2) * np.exp(-0.5 * ((out[:, 0] * sign_x - 0.074) / 0.009) ** 2)
        w_corner_tuck = np.exp(-0.5 * ((t_z - 0.92) / 0.12) ** 2) * np.clip((out[:, 0] * sign_x - 0.075) / 0.008, 0.0, 1.0)

        rel = out - c_side[None, :]
        # Sculpt full rounded hanging earlobe (+lobe drop -Z, +fleshy roundness) + smooth rounded top helix arch!
        d_x = sign_x * (
            0.40 * dx_flare
            + 0.55 * dx_local * w_outer
            + w_lobe * w_outer * (0.0020 + max(lobe_drop_m, 0.0) * 0.42)
            - w_corner_tuck * 0.0042
        )
        d_y = dy_ear + rel[:, 1] * 0.03 + w_lobe * w_outer * 0.0020
        d_z = (
            dz_ear
            + w_helix_dome * np.clip(top_helix_lift_m, 0.0, 0.0045)
            - w_corner_tuck * 0.0018
            - w_lobe * w_outer * (lobe_drop_m + 0.0014)
        )

        out[:, 0] += w * d_x
        out[:, 1] += w * d_y
        out[:, 2] += w * d_z
    return out.astype(np.float32)


def run_fit_face(
    manifest: BaseTopologyManifest,
    audit: IngestAudit,
    params: FaceFitParams,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Execute Stage 2A (N-RICP) -> Stage 2B (Differentiable Refine) -> Stage 2C (Deformation Transfer) -> Blender Export."""
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    npz = np.load(manifest.head_npz_path)
    neutral_verts = npz["verts"].astype(np.float32)
    faces = npz["faces"].astype(np.int64)
    head_weight = npz["head_weight"].astype(np.float32)
    stiffness = npz["stiffness"].astype(np.float32)
    morph_names = [str(x) for x in npz["morph_names"]]
    morph_deltas = npz["morph_deltas"].astype(np.float32)

    landmark_map = None
    original_hits = None
    if manifest.landmark_map_path and Path(manifest.landmark_map_path).exists():
        landmark_map = json.loads(Path(manifest.landmark_map_path).read_text(encoding="utf-8"))
        original_hits = landmark_map.get("ray_hit")
        # In monocular/real mode, repair ray-through-socket eyelid outliers & asymmetric cheek/temple pairs!
        if not (params.known_cameras and Path(params.known_cameras).exists()):
            landmark_map = sanitize_landmark_map(landmark_map, neutral_verts, faces)

    # Stage 2A: Coarse 3D N-RICP wrap onto MIT Pixal3D / TRELLIS.2 head mesh (aligned by 478 facial landmarks!)
    verts_cur = neutral_verts.copy()
    if params.enable_nricp and params.coarse_target_mesh and Path(params.coarse_target_mesh).exists():
        t_v, t_f = load_glb_positions_and_faces(params.coarse_target_mesh)
        t_v_aligned, skin_mask_t = align_target_head_by_landmarks(
            params.coarse_target_mesh, t_v, t_f, verts_cur, faces, landmark_map, out_path
        )
        verts_cur = non_rigid_icp_wrap(
            verts_cur,
            faces,
            t_v_aligned,
            t_f,
            stiffness,
            head_weight,
            target_valid_mask=skin_mask_t,
            iterations=params.nricp_iterations,
        )

    # Solve per-view cameras & prepare view targets for Stage 2B & Stage 3 reuse
    head_v = verts_cur[head_weight > 0.3]
    known_cams: dict[str, Any] = {}
    if params.known_cameras and Path(params.known_cameras).exists():
        known_cams = json.loads(Path(params.known_cameras).read_text(encoding="utf-8"))
    prediction_keys: dict[bool, str | None] = {}
    normal_inputs: dict[str, str] = {}
    view_targets: list[dict[str, Any]] = []
    solved_cameras: dict[str, dict[str, Any]] = {}

    for rv in audit.views:
        if not _is_neutral_reference(rv):
            continue
        if rv.kind not in ("front", "three_quarter_left", "three_quarter_right", "profile_left", "profile_right", "back"):
            continue
        lm_2d = np.load(rv.landmarks_path) if (rv.landmarks_path and Path(rv.landmarks_path).exists()) else None

        # MediaPipe 478 hallucinates far-side occluded landmarks on true 90-deg profiles; use PnP for front & 3/4 only
        camera = _landmark_camera(rv, landmark_map, verts_cur, faces, lm_2d)
        if camera is not None:
            R, t, K = camera
            cam_method = "pnp_landmarks"
        else:
            R, t, K = estimate_canonical_view_camera(head_v, rv.kind, rv.width, rv.height)
            # Align pure profile camera 1:1 with reference photo nose-tip & vertical face scale (using visible profile landmarks!)
            if (
                rv.kind in ("profile_left", "profile_right")
                and lm_2d is not None
                and landmark_map is not None
                and len(lm_2d) >= 160
            ):
                lm_f = np.asarray(landmark_map["face_idx"], dtype=np.int64)
                lm_b = np.asarray(landmark_map["bary"], dtype=np.float64)
                lm_3d = (verts_cur[faces[lm_f]] * lm_b[:, :, None]).sum(axis=1)
                mid_ids = [4, 6, 10, 13, 152]
                p3_mid = lm_3d[mid_ids]
                p2_mid = lm_2d[mid_ids].astype(np.float64)
                f_cur = float(K[0, 0])
                # When a bare-head silhouette is available, measure true crown-top to chin-bottom vertical span
                # so the profile camera matches exact skull height (MediaPipe forehead 10 sits too low on 90-deg profiles!)
                bare_p_map = params.bare_silhouettes or {}
                h_3d = max(float(p3_mid[:, 2].max() - p3_mid[:, 2].min()), 0.08)
                h_2d = max(float(p2_mid[:, 1].max() - p2_mid[:, 1].min()), 40.0)
                if rv.name in bare_p_map and Path(bare_p_map[rv.name]).exists():
                    bs_m = cv2.imread(str(bare_p_map[rv.name]), cv2.IMREAD_GRAYSCALE)
                    if bs_m is not None and (bs_m > 127).sum() > 500:
                        if bs_m.shape[:2] != (rv.height, rv.width):
                            bs_m = cv2.resize(bs_m, (rv.width, rv.height), interpolation=cv2.INTER_NEAREST)
                        y_crown_2d = float(np.nonzero(bs_m > 127)[0].min())
                        y_chin_2d = float(p2_mid[4, 1])  # lm 152 chin
                        z_crown_3d = float(head_v[:, 2].max())
                        z_chin_3d = float(p3_mid[4, 2])
                        if (y_chin_2d - y_crown_2d) > 80.0 and (z_crown_3d - z_chin_3d) > 0.14:
                            h_3d = z_crown_3d - z_chin_3d
                            h_2d = y_chin_2d - y_crown_2d
                dist_fit = float(np.clip(f_cur * h_3d / h_2d, 0.45, 2.5))
                p_cam_rot = (p3_mid @ R.T)
                t_z = dist_fit - float(np.mean(p_cam_rot[:, 2]))
                z_m = p_cam_rot[:, 2] + t_z
                # Anchor X horizontally on nose tip/lip/chin midline (ids 4, 13, 152 -> indices 0, 3, 4)
                target_cx = float(np.mean((p2_mid[[0, 3, 4], 0] - K[0, 2]) * z_m[[0, 3, 4]] / f_cur))
                target_cy = float(np.mean((p2_mid[[0, 3, 4], 1] - K[1, 2]) * z_m[[0, 3, 4]] / f_cur))
                t = np.array(
                    [
                        target_cx - float(np.mean(p_cam_rot[[0, 3, 4], 0])),
                        target_cy - float(np.mean(p_cam_rot[[0, 3, 4], 1])),
                        t_z,
                    ],
                    dtype=np.float64,
                )
                cam_method = "profile_calibrated"
            else:
                cam_method = "canonical_portrait"

        solved_cameras[rv.name] = {
            "name": rv.name,
            "kind": rv.kind,
            "image_path": rv.image_path,
            "width": rv.width,
            "height": rv.height,
            "K": K.tolist(),
            "R": R.tolist(),
            "t": t.tolist(),
            "method": cam_method,
            "masks_dir": rv.masks_dir,
            "iid_albedo_path": rv.iid_albedo_path,
            "iid_roughness_path": rv.iid_roughness_path,
            "normal_path": rv.normal_path,
        }

        if rv.kind in ("front", "three_quarter_left", "three_quarter_right", "profile_left", "profile_right"):
            # MediaPipe 478 hallucinates far-side landmarks on 90-deg profiles; use profile silhouette + normals instead!
            is_prof = rv.kind in ("profile_left", "profile_right")
            if cam_method == "canonical_portrait" and rv.name not in known_cams and not is_prof:
                # A guessed portrait still works for preview. It cannot place pixels on skin.
                normal_inputs[rv.name] = "unregistered view"
                logging.getLogger(__name__).warning(
                    "%s: no calibrated camera, excluding image targets from face refinement", rv.name
                )
                continue
            vt: dict[str, Any] = {
                "name": rv.name,
                "kind": rv.kind,
                "width": rv.width,
                "height": rv.height,
                "K": K,
                "R": R,
                "t": t,
                "landmarks_2d": None if is_prof else lm_2d,
            }
            if params.w_normal > 0.0 and params.enable_diff_refine:
                normals = _load_neural_normals(rv, memo=prediction_keys, decisions=normal_inputs)
                if normals is not None:
                    vt["normal_map"] = normals
            else:
                normal_inputs[rv.name] = "disabled by fit settings"

            # Check for explicit bare-head silhouette (e.g. Nano Banana bald-diffuse ref -> exact ears, cranium, sharp jaw!)
            bare_sil_map = params.bare_silhouettes or {}
            bare_sil_p = Path(bare_sil_map[rv.name]) if rv.name in bare_sil_map else None
            if (bare_sil_p is None or not bare_sil_p.exists()) and rv.masks_dir:
                cand_bare = Path(rv.masks_dir) / "bare_head_silhouette.png"
                if cand_bare.exists():
                    bare_sil_p = cand_bare

            shirt_p = (Path(rv.masks_dir) / "shirt.png") if rv.masks_dir else None
            # Clip silhouette cleanly above collar/shoulders so t-shirt never distorts neck or jaw!
            y_cut_px = float(rv.height) * 0.85
            if lm_2d is not None and len(lm_2d) >= 160:
                chin_y = float(lm_2d[152, 1]) * (float(rv.height) if float(lm_2d.max()) <= 1.5 else 1.0)
                top_y = float(lm_2d[10, 1]) * (float(rv.height) if float(lm_2d.max()) <= 1.5 else 1.0)
                face_h = max(chin_y - top_y, float(rv.height) * 0.20)
                y_cut_px = min(float(rv.height) * 0.86, chin_y + 0.36 * face_h)

            if rv.masks_dir:
                sm_p = Path(rv.masks_dir) / "skin.png"
                if sm_p.exists():
                    vt["skin_mask"] = cv2.imread(str(sm_p), cv2.IMREAD_GRAYSCALE)
            # R01 fix: NEVER pull 3D geometry against an uncalibrated `canonical_portrait` silhouette!
            # Only calibrated cameras (pnp_landmarks, profile_calibrated, known_camera, silhouette_orbit+landmarks)
            # have valid pixel-to-world registration for silhouette contour constraints.
            if cam_method != "canonical_portrait":
                if bare_sil_p is not None and bare_sil_p.exists():
                    vt["contour_2d"] = _extract_contour_points(
                        bare_sil_p, max_pts=448, y_max_px=y_cut_px, shirt_mask_path=shirt_p
                    )
                    vt["sil_y_max_px"] = y_cut_px
                    vt["is_bare_sil"] = True
                elif rv.masks_dir:
                    # CRITICAL: Never fit a bare-head mesh against hair-bearing `head_silhouette.png`!
                    # Extract ONLY exposed skin-vs-background contour (forehead, nose, lips, chin,
                    # taut submental underside & lower jaw) so hanging bob hair NEVER pulls jaw/chin down!
                    skin_c = _extract_exposed_skin_contour(rv.masks_dir, max_pts=360, y_max_px=y_cut_px)
                    if len(skin_c) >= 24:
                        vt["contour_2d"] = skin_c
                        vt["sil_y_max_px"] = y_cut_px
                        vt["is_partial_skin"] = True
            if vt.get("landmarks_2d") is not None or vt.get("contour_2d") is not None or vt.get("normal_map") is not None:
                view_targets.append(vt)

    cameras_path = out_path / "cameras.json"
    cameras_path.write_text(json.dumps(solved_cameras, indent=2), encoding="utf-8")

    # Pre-Stage-2B profile camera solve: solve true non-90-deg profile yaw/roll/dist BEFORE Stage 2B
    # differentiable optimization so Stage 2B uses the exact profile camera for exposed nose/chin contours,
    # Marigold normals, AND (for near-profile yaw < 76 deg) visible midline + near-side landmarks!
    known_cams_pre = bool(params.known_cameras and Path(params.known_cameras).exists())
    if getattr(params, "solve_profile_camera", True) and not known_cams_pre and landmark_map is not None:
        from moppet.fit3d.profile_cam import solve_profile_camera

        front_cands_pre = [
            ((10 if n_f.lower().startswith("03-") else 0), c_f)
            for n_f, c_f in solved_cameras.items()
            if c_f.get("kind") == "front"
        ]
        front_ref_pre = max(front_cands_pre, key=lambda x: x[0])[1] if front_cands_pre else None
        front_f_ratio_pre = (
            float(front_ref_pre["K"][0][0]) / max(float(front_ref_pre["width"]), 1.0)
            if front_ref_pre is not None
            else None
        )
        vt_by_name = {vt.get("name"): vt for vt in view_targets if vt.get("name")}
        # Strictly visible midline nose/lips/chin + rigid near-side landmarks for 45..76 deg near-profiles.
        # Exclude forehead/brow landmarks (10, 151, 9, 8, 300..334, 70..105) which MediaPipe projects onto
        # hair bangs on side profiles (preventing forehead brow-ridge protrusion!).
        midline_prof_ids = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 0, 17, 18, 200, 199, 175, 152]
        near_left_ids = [263, 362, 291, 358, 327, 344]
        near_right_ids = [33, 133, 61, 129, 98, 115]
        for rv in audit.views:
            if rv.name not in vt_by_name or rv.kind not in ("profile_left", "profile_right"):
                continue
            if not (rv.landmarks_path and Path(rv.landmarks_path).exists() and rv.masks_dir):
                continue
            md_p = Path(rv.masks_dir)
            fg_p = md_p / "head_silhouette.png"
            sk_p = md_p / "skin.png"
            if not (fg_p.exists() and sk_p.exists()):
                continue
            lm_p = np.load(rv.landmarks_path)
            fg_m = cv2.imread(str(fg_p), cv2.IMREAD_GRAYSCALE)
            sk_m = cv2.imread(str(sk_p), cv2.IMREAD_GRAYSCALE)
            if fg_m is None or sk_m is None:
                continue
            f_ov_pre = (front_f_ratio_pre * float(rv.width)) if front_f_ratio_pre is not None else None
            sol_pre = solve_profile_camera(
                verts_cur,
                faces,
                head_weight,
                landmark_map,
                width=rv.width,
                height=rv.height,
                landmarks_2d=lm_p,
                fg_mask=fg_m,
                skin_mask=sk_m,
                init_cam=solved_cameras[rv.name],
                focal_override=f_ov_pre,
            )
            if sol_pre is not None:
                vt_p = vt_by_name[rv.name]
                vt_p["K"] = np.asarray(sol_pre["K"], dtype=np.float64)
                vt_p["R"] = np.asarray(sol_pre["R"], dtype=np.float64)
                vt_p["t"] = np.asarray(sol_pre["t"], dtype=np.float64)
                # Keep solved_cameras in sync so pre-postprocess utilities (e.g. bare ear alignment) see true yaw!
                solved_cameras[rv.name]["K"] = sol_pre["K"]
                solved_cameras[rv.name]["R"] = sol_pre["R"]
                solved_cameras[rv.name]["t"] = sol_pre["t"]
                yaw_pre = abs(float(sol_pre["solve"]["yaw_deg"]))
                if yaw_pre < 76.0 and len(lm_p) == landmark_map["count"]:
                    vis_m = np.zeros(landmark_map["count"], dtype=bool)
                    use_near = near_left_ids if rv.kind == "profile_left" else near_right_ids
                    for lid in midline_prof_ids + use_near:
                        if 0 <= lid < len(vis_m):
                            vis_m[lid] = True
                    vt_p["landmarks_2d"] = lm_p
                    vt_p["lm_vis_mask"] = vis_m
                    vt_p["lm_view_weight"] = 0.80
                print(
                    f"[refine_face] pre-Stage2B profile_cam {rv.name}: yaw={sol_pre['solve']['yaw_deg']:.1f} "
                    f"roll={sol_pre['solve']['roll_deg']:.1f} sil={sol_pre['solve']['silhouette_residual_px']:.2f}px "
                    f"use_midline_lm={vt_p.get('landmarks_2d') is not None}",
                    flush=True,
                )

    # If calibrated `known_cameras` are supplied, inject exact (K, R, t) into view_targets & solved_cameras
    # BEFORE Stage 2B. For dense HD meshes (>12k head verts), run the fast GPU differentiable optimizer
    # with those exact calibrated cameras instead of CPU Laplacian eigendecomposition in sweep_fit!
    if known_cams:
        for vt in view_targets:
            vn = vt.get("name")
            if vn in known_cams:
                kc = known_cams[vn]
                vt["K"] = np.asarray(kc["K"], dtype=np.float64)
                vt["R"] = np.asarray(kc["R"], dtype=np.float64)
                vt["t"] = np.asarray(kc["t"], dtype=np.float64)
                if vn in solved_cameras:
                    solved_cameras[vn]["K"] = kc["K"]
                    solved_cameras[vn]["R"] = kc["R"]
                    solved_cameras[vn]["t"] = kc["t"]
                    solved_cameras[vn]["method"] = "known_camera"
        cameras_path.write_text(json.dumps(solved_cameras, indent=2), encoding="utf-8")

    use_sweep_fit = bool(known_cams) and (int(np.sum(head_weight > 0.3)) <= 12000)
    provenance = {
        "w_normal": params.w_normal,
        "differentiable_fit": bool(params.enable_diff_refine and view_targets and not use_sweep_fit),
        "producer_sha256": prediction_keys.get(True),
        "views": normal_inputs,
    }
    (out_path / "normal_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    if use_sweep_fit:
        import os
        from moppet.fit3d import mv_fit, skin_mask, sweep_fit

        use_n1 = os.environ.get("MOPPET_DISABLE_N1", "0") != "1"
        sw_views = {}
        lm2d_n1: dict[str, np.ndarray] = {}
        for rv in audit.views:
            if rv.name not in known_cams or not rv.image_path:
                continue
            c = known_cams[rv.name]
            im_bgr = cv2.imread(rv.image_path)
            if im_bgr is None:
                continue
            alpha = cv2.imread(str(Path(rv.masks_dir) / "head_silhouette.png"), 0) > 127
            solved_cameras.setdefault(
                rv.name,
                {"name": rv.name, "kind": rv.kind, "image_path": rv.image_path, "masks_dir": rv.masks_dir},
            ).update(
                K=c["K"], R=c["R"], t=c["t"], width=int(c["width"]), height=int(c["height"]), method="known_camera"
            )
            if "back" in rv.name.lower():
                continue
            lm_v = None
            if rv.landmarks_path and Path(rv.landmarks_path).exists():
                lm_v = np.load(rv.landmarks_path)[:478].astype(np.float64)
                if lm_v.max() <= 1.5:
                    lm_v[:, 0] *= im_bgr.shape[1]
                    lm_v[:, 1] *= im_bgr.shape[0]
                if "profile" not in rv.name.lower():
                    lm2d_n1[rv.name] = lm_v
            if use_n1:
                sk_p = Path(rv.masks_dir) / "skin.png"
                hr_p = Path(rv.masks_dir) / "hair.png"
                sk_in = (cv2.imread(str(sk_p), 0) > 127) if sk_p.exists() else None
                hr_in = (cv2.imread(str(hr_p), 0) > 127) if hr_p.exists() else None
                true_skin, _ = skin_mask.build_true_skin_mask(
                    im_bgr, alpha, sk_in, hr_in, lm_v, is_profile=("profile" in rv.name.lower())
                )
                sw_views[rv.name] = sweep_fit.make_view_6ch(
                    im_bgr, alpha, true_skin, np.array(c["K"]), np.array(c["R"]), np.array(c["t"])
                )
            else:
                sw_views[rv.name] = sweep_fit.make_view(
                    im_bgr, alpha, np.array(c["K"]), np.array(c["R"]), np.array(c["t"])
                )

        refs_sw = [n for n in sw_views if "back" not in n.lower()]
        if len(sw_views) >= 2 and refs_sw:
            old_cont: dict[str, np.ndarray] = {}
            for rv in audit.views:
                if rv.name not in sw_views or "back" in rv.name.lower() or not rv.masks_dir:
                    continue
                md = Path(rv.masks_dir)
                hd_im = cv2.imread(str(md / "head_silhouette.png"), 0)
                if hd_im is None:
                    continue
                sk_im = cv2.imread(str(md / "skin.png"), 0)
                hr_im = cv2.imread(str(md / "hair.png"), 0)
                v_dict = dict(
                    name=rv.name,
                    head=(hd_im > 127),
                    skin=(sk_im > 127) if sk_im is not None else np.zeros_like(hd_im, bool),
                    hair=(hr_im > 127) if hr_im is not None else np.zeros_like(hd_im, bool),
                )
                pts = mv_fit._ref_contour_pts(v_dict, max_pts=6000)
                if len(pts) > 50:
                    old_cont[rv.name] = pts.astype(np.float32)

            if use_n1:
                contours: dict[str, np.ndarray] = {}
                for vn, v in sw_views.items():
                    pts_new = skin_mask.extract_true_skin_contours(v["alpha"], v["refmask"], max_pts=6000)
                    if "profile" in vn.lower() and len(pts_new) > 100:
                        contours[vn] = pts_new
                    elif len(pts_new) > 100 and vn in old_cont:
                        contours[vn] = np.concatenate([pts_new, old_cont[vn]], axis=0)
                    elif vn in old_cont:
                        contours[vn] = old_cont[vn]
                    elif len(pts_new) > 50:
                        contours[vn] = pts_new

                # W-416: Use the run's own landmark_map first; only fall back to canonical MPFB2 HD
                # landmark map when the run has no landmark_map and matches mpfb2_hd_v1 topology!
                can_lm_p = Path(__file__).resolve().parents[3] / "assets" / "landmark_map_mpfb2_hd_canonical.json"
                lm_src = landmark_map
                if lm_src is None and can_lm_p.exists() and manifest.adapter_id == "mpfb2_hd_v1":
                    can_lm = json.loads(can_lm_p.read_text(encoding="utf-8"))
                    if can_lm.get("face_idx") and max(can_lm["face_idx"]) < len(faces):
                        lm_src = can_lm
                lfi = lbc = lhit = None
                if lm_src is not None:
                    lfi = np.asarray(lm_src["face_idx"], dtype=np.int64)
                    lbc = np.asarray(lm_src["bary"], dtype=np.float64)
                    lhit = np.asarray(lm_src.get("ray_hit", [True] * len(lfi)), dtype=bool)
                    if len(lhit) >= 478:
                        lhit[468:] = False
                    # Clamp lm2d arrays to len(lfi)
                    lm2d_n1 = {k: arr[:len(lfi)] for k, arr in lm2d_n1.items()}

                verts_cur = sweep_fit.fit_n1(
                    verts_cur.astype(np.float64),
                    faces,
                    head_weight,
                    sw_views,
                    refs_sw,
                    contours=contours or None,
                    lm2d=lm2d_n1 or None,
                    lfi=lfi,
                    lbc=lbc,
                    lhit=lhit,
                ).astype(np.float32)
            else:
                verts_cur = sweep_fit.fit(
                    verts_cur.astype(np.float64), faces, head_weight, sw_views, refs_sw,
                    ncc_min=0.7, sharp_min=0.06, stride=4, basis="rbf", lam_ridge=0.1,
                    contours=old_cont or None, w_contour=3.0, w_contour_v=15.0,
                ).astype(np.float32)
        cameras_path.write_text(json.dumps(solved_cameras, indent=2), encoding="utf-8")

    # Stage 2B: Smooth anatomical ear alignment (when bare refs exist) + Differentiable normal/landmark/silhouette refinement
    opt_metrics: dict[str, float] = {}
    has_bare_sil = any(vt.get("is_bare_sil") for vt in view_targets)

    # Precompute normalized graph-averaging operator A_norm & uniform Laplacian L_sm for C-inf smooth spatial fields
    A_norm = None
    L_sm = None
    if not use_sweep_fit:
        import scipy.sparse as sp
        nv = len(neutral_verts)
        e01, e12, e20 = faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]
        edges_s = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
        Adj = sp.coo_matrix((np.ones(len(edges_s)), (edges_s[:, 0], edges_s[:, 1])), shape=(nv, nv)).tocsr()
        Adj.data[:] = 1.0
        deg = np.maximum(np.asarray(Adj.sum(1)).ravel(), 1.0)
        A_norm = (sp.diags(1.0 / deg) @ Adj).tocsr()
        L_sm = (sp.eye(nv, format="csr") - A_norm).tocsr()

    if has_bare_sil and not use_sweep_fit:
        verts_cur = _align_ears_to_bare_refs(
            verts_cur,
            neutral_verts,
            solved_cameras,
            params,
            A_norm=A_norm,
            ear_region_indices=(manifest.region_masks or {}).get("ears"),
        )

    if params.enable_diff_refine and view_targets and not use_sweep_fit:
        # Build C-inf smooth stiffness field:
        # 1. Free jaw & scalp cleanly for razor-sharp sculpted jawline & cranium dome
        # 2. Protect eyelids/tear-ducts (0.48) & lower-lip border (0.24) AFTER base diffusion with a smooth
        #    3-pass collar so eyelids NEVER collapse/fold into bulbous tear-duct ridges & lips have ZERO fold/crease!
        eff_stiff = stiffness.copy().astype(np.float64)
        rmasks = manifest.region_masks or {}
        # Smooth out any legacy binary scalp-stiffness cliff across the forehead-to-crown transition
        # (prevents a brow-ridge shelf where brow/glabella displacement hits a hard z-wall!)
        if manifest.eye_sockets and "left" in manifest.eye_sockets and "right" in manifest.eye_sockets:
            em_s = 0.5 * (
                np.asarray(manifest.eye_sockets["left"].center, dtype=np.float64)
                + np.asarray(manifest.eye_sockets["right"].center, dtype=np.float64)
            )
            ipd_s = max(
                float(np.linalg.norm(
                    np.asarray(manifest.eye_sockets["left"].center, dtype=np.float64)
                    - np.asarray(manifest.eye_sockets["right"].center, dtype=np.float64)
                )),
                0.045,
            )
            fh_band = (
                (head_weight > 0.5)
                & (neutral_verts[:, 1] < em_s[1] + ipd_s * 0.35)
                & (neutral_verts[:, 2] > em_s[2] + ipd_s * 0.25)
                & (neutral_verts[:, 2] < em_s[2] + ipd_s * 1.35)
            )
            if np.any(fh_band):
                tz_f = np.clip((neutral_verts[fh_band, 2] - (em_s[2] + ipd_s * 0.36)) / max(ipd_s * 0.92, 0.045), 0.0, 1.0)
                eff_stiff[fh_band] = 0.55 * (tz_f * tz_f * (3.0 - 2.0 * tz_f))
        for rk, sval in (("jaw", 0.06), ("lips", 0.22)):
            idxs = [int(i) for i in rmasks.get(rk, []) if 0 <= int(i) < len(eff_stiff)]
            if idxs:
                eff_stiff[idxs] = np.minimum(eff_stiff[idxs], sval)
        if has_bare_sil:
            for rk, sval in (("scalp", 0.16),):
                idxs = [int(i) for i in rmasks.get(rk, []) if 0 <= int(i) < len(eff_stiff)]
                if idxs:
                    eff_stiff[idxs] = np.minimum(eff_stiff[idxs], sval)
            ear_idxs = [int(i) for i in rmasks.get("ears", []) if 0 <= int(i) < len(eff_stiff)]
            if ear_idxs:
                eff_stiff[ear_idxs] = np.maximum(eff_stiff[ear_idxs], 0.88)
            z_chin = float(neutral_verts[rmasks["jaw"], 2].min()) if rmasks.get("jaw") else 1.48
            submental = (neutral_verts[:, 2] >= z_chin - 0.045) & (head_weight > 0.25)
            eff_stiff[submental] = np.minimum(eff_stiff[submental], 0.18)
        if A_norm is not None:
            for _ in range(20):
                eff_stiff = A_norm @ eff_stiff
            # Now enforce smooth firm anatomical inner eyelids/tear-ducts (0.42), flexible outer canthus (0.24)
            # so almond eye corners conform cleanly, and clean lip-border floor (0.20) with 3-pass collar!
            eyelid_idxs = [int(i) for i in rmasks.get("eyelids", []) if 0 <= int(i) < len(eff_stiff)]
            inner_lid_idxs = [i for i in eyelid_idxs if abs(float(neutral_verts[i, 0])) < 0.024]
            outer_lid_idxs = [i for i in eyelid_idxs if abs(float(neutral_verts[i, 0])) >= 0.024]
            lip_idxs = [int(i) for i in rmasks.get("lips", []) if 0 <= int(i) < len(eff_stiff)]
            for _ in range(3):
                if inner_lid_idxs:
                    eff_stiff[inner_lid_idxs] = np.maximum(eff_stiff[inner_lid_idxs], 0.42)
                if outer_lid_idxs:
                    eff_stiff[outer_lid_idxs] = np.maximum(eff_stiff[outer_lid_idxs], 0.24)
                if lip_idxs:
                    eff_stiff[lip_idxs] = np.maximum(eff_stiff[lip_idxs], 0.20)
                if has_bare_sil:
                    ear_idxs = [int(i) for i in rmasks.get("ears", []) if 0 <= int(i) < len(eff_stiff)]
                    if ear_idxs:
                        eff_stiff[ear_idxs] = np.maximum(eff_stiff[ear_idxs], 0.86)
                eff_stiff = A_norm @ eff_stiff

        verts_cur, opt_metrics = refine_face_differentiable(
            verts_cur,
            faces,
            eff_stiff.astype(np.float32),
            head_weight,
            landmark_map,
            view_targets,
            params,
            raster_size=320 if has_bare_sil else 256,
        )

    # Feature-preserving stable Taubin + gentle porcelain finish on displacement field (monocular/real mode only).
    # C-inf diffused weight mask + stable Gabriel Taubin (lam=0.28, mu=-0.29) + gentle high-frequency damping
    # eliminates forehead bumps, ear-back pinches, and sub-lip creases while preserving crisp jawlines, eyes & lips!
    if not known_cams and L_sm is not None and A_norm is not None:
        nv = len(neutral_verts)
        d_field = (verts_cur - neutral_verts).astype(np.float64)
        # Protect strictly eye rims & lip vermilion; smooth cheeks/forehead/sub-lip/jaw/ears cleanly
        core_feat = np.zeros(nv, dtype=np.float64)
        for sp_eye in manifest.eye_sockets.values():
            for idx_e in sp_eye.lid_ring_verts + sp_eye.upper_lid_verts + sp_eye.lower_lid_verts:
                if 0 <= idx_e < nv:
                    core_feat[idx_e] = 1.0
        for rkey in ("lips", "eyelids"):
            for idx_r in (manifest.region_masks or {}).get(rkey, []):
                if 0 <= int(idx_r) < nv:
                    core_feat[int(idx_r)] = 1.0
        # Preserve sculpted nasal dorsum & nostrils through the porcelain Laplacian finish
        for idx_n in (manifest.region_masks or {}).get("nostrils", []):
            if 0 <= int(idx_n) < nv:
                core_feat[int(idx_n)] = max(core_feat[int(idx_n)], 0.78)
        if manifest.eye_sockets and "left" in manifest.eye_sockets and "right" in manifest.eye_sockets:
            em_n = 0.5 * (
                np.asarray(manifest.eye_sockets["left"].center, dtype=np.float64)
                + np.asarray(manifest.eye_sockets["right"].center, dtype=np.float64)
            )
            ipd_n = max(
                float(np.linalg.norm(
                    np.asarray(manifest.eye_sockets["left"].center, dtype=np.float64)
                    - np.asarray(manifest.eye_sockets["right"].center, dtype=np.float64)
                )),
                0.045,
            )
            nose_bridge_m = (
                (np.abs(neutral_verts[:, 0] - em_n[0]) < ipd_n * 0.24)
                & (neutral_verts[:, 2] <= em_n[2] + ipd_n * 0.14)
                & (neutral_verts[:, 2] >= em_n[2] - ipd_n * 0.65)
                & (neutral_verts[:, 1] < em_n[1] - ipd_n * 0.12)
            )
            core_feat[nose_bridge_m] = np.maximum(core_feat[nose_bridge_m], 0.78)
        for _ in range(6):
            core_feat = A_norm @ core_feat

        hw = np.clip(head_weight.astype(np.float64), 0.0, 1.0)
        lam_pos = (0.28 - 0.12 * core_feat) * hw
        lam_neg = -1.035 * lam_pos  # strictly stable Taubin passband (zero ripple amplification!)
        for _ in range(16):
            d_field = d_field - (lam_pos[:, None] * (L_sm @ d_field))
            d_field = d_field - (lam_neg[:, None] * (L_sm @ d_field))
        # Gentle pure-Laplacian porcelain finish (damps any residual sub-lip / forehead / ear creases!)
        lam_fin = (0.34 - 0.24 * core_feat) * hw
        for _ in range(10):
            d_field = d_field - (lam_fin[:, None] * (L_sm @ d_field))

        # Targeted silky smoothing on inner tear-duct corners (kills bulbous tear-duct skin folds!)
        # and lower-lip / mentolabial crease band (kills horizontal lower-lip line & sub-lip fold!)
        eye_l_c = np.asarray(manifest.eye_sockets["left"].center, dtype=np.float64)
        eye_r_c = np.asarray(manifest.eye_sockets["right"].center, dtype=np.float64)
        z_eye_c = 0.5 * (eye_l_c[2] + eye_r_c[2])
        tear_w = (
            np.exp(-0.5 * ((np.abs(neutral_verts[:, 0]) - 0.0145) / 0.0075) ** 2)
            * np.exp(-0.5 * ((neutral_verts[:, 2] - z_eye_c) / 0.012) ** 2)
            * (neutral_verts[:, 1] < -0.105).astype(np.float64)
        )
        lip_idxs_p = (manifest.region_masks or {}).get("lips", [])
        if lip_idxs_p:
            z_lip_lo = float(np.percentile(neutral_verts[lip_idxs_p, 2], 22))
        else:
            z_lip_lo = z_eye_c - 0.068
        mento_w = (
            np.exp(-0.5 * (neutral_verts[:, 0] / 0.028) ** 2)
            * np.exp(-0.5 * ((neutral_verts[:, 2] - (z_lip_lo - 0.004)) / 0.011) ** 2)
            * (neutral_verts[:, 1] < -0.100).astype(np.float64)
        )
        # Extra smooth forehead-to-crown fairing (eliminates any brow-ridge transition shelf above glabella)
        fh_fair_w = (
            np.clip((neutral_verts[:, 2] - (z_eye_c + 0.014)) / 0.020, 0.0, 1.0)
            * np.clip(((z_eye_c + 0.105) - neutral_verts[:, 2]) / 0.025, 0.0, 1.0)
            * (neutral_verts[:, 1] < -0.045).astype(np.float64)
            * (1.0 - core_feat)
            * hw
        )
        local_sm_w = np.clip(np.maximum(np.maximum(tear_w, mento_w) * 0.42, fh_fair_w * 0.48) * hw, 0.0, 0.50)
        for _ in range(18):
            d_field = d_field - (local_sm_w[:, None] * (L_sm @ d_field))

        # Clamp any isolated remaining high-frequency displacement spikes (> 0.30 mm local deviation)
        for _ in range(6):
            lap = L_sm @ d_field
            lmag = np.linalg.norm(lap, axis=1, keepdims=True)
            d_field = d_field - np.where(lmag > 0.00030, lap * 0.68, 0.0)
        verts_cur = (neutral_verts.astype(np.float64) + d_field).astype(np.float32)

    # Apply semantic agent sculpt nudges + smoothly seal any tiny center lip parting on closed-mouth portraits
    verts_cur = apply_semantic_sculpt_nudges(verts_cur, manifest, params, head_weight=head_weight)
    if params.close_lip_seam and not known_cams:
        verts_cur = _seal_center_lip_seam(verts_cur, faces, manifest, landmark_map, audit)

    # Auto-estimate natural relaxed eyelid hood BEFORE final camera re-solve & face_fitted.npz save!
    # Baking hood/wide directly into verts_cur ensures face_fitted.npz, cameras.json, 2K pin-maps,
    # AND Stage 3 4K UV skin projection all use the EXACT same final eyelid margin (ZERO sclera-on-lid bleed!).
    eff_hood = float(params.eyelid_hood_amount)
    if abs(eff_hood) < 1e-4 and not known_cams:
        lm_f0 = _neutral_front_pixels(audit, (33, 133, 145, 159, 263, 362, 374, 386))
        if lm_f0 is not None:
            width_r = np.linalg.norm(lm_f0[133] - lm_f0[33])
            width_l = np.linalg.norm(lm_f0[263] - lm_f0[362])
            if min(width_r, width_l) >= 1.0:
                ear_r = float(np.linalg.norm(lm_f0[159] - lm_f0[145]) / width_r)
                ear_l = float(np.linalg.norm(lm_f0[386] - lm_f0[374]) / width_l)
                ear = 0.5 * (ear_r + ear_l)
                # R04 calibration against Vitruvian's open rest aperture (~0.36)
                # and relaxed reference eye aspect ratios of about 0.20 to 0.28.
                eff_hood = float(np.clip((0.35 - ear) * 1.35, -0.10, 0.24))

    hood_baked_in_npz = False
    if abs(eff_hood) > 1e-4 and len(morph_deltas) > 0 and not known_cams:
        m_idx_map = {n: i for i, n in enumerate(morph_names)}
        verts_h = verts_cur.astype(np.float64).copy()
        if eff_hood > 1e-4:
            for bk in ("eyeBlinkLeft", "eyeBlinkRight"):
                if bk in m_idx_map:
                    bi = m_idx_map[bk]
                    verts_h += eff_hood * morph_deltas[bi].astype(np.float64)
                    morph_deltas[bi] = ((1.0 - eff_hood) * morph_deltas[bi]).astype(morph_deltas.dtype)
                    hood_baked_in_npz = True
        else:
            open_amt = min(abs(eff_hood), 0.35)
            for side_s in ("Left", "Right"):
                wk, bk = f"eyeWide{side_s}", f"eyeBlink{side_s}"
                if wk in m_idx_map:
                    verts_h += open_amt * morph_deltas[m_idx_map[wk]].astype(np.float64)
                    hood_baked_in_npz = True
                elif bk in m_idx_map:
                    verts_h -= (0.45 * open_amt) * morph_deltas[m_idx_map[bk]].astype(np.float64)
                    hood_baked_in_npz = True
        if hood_baked_in_npz:
            verts_cur = verts_h.astype(np.float32)

    # Re-solve per-view cameras on the FINAL sculpted verts_cur so Stage 3 4K UV projection & Stage 5 1:1 overlay
    # register sub-pixel to the sculpted eyelids, nose, and lips (zero pre/post-opt projection drift)!
    head_v_final = verts_cur[head_weight > 0.3]
    for rv in audit.views:
        if rv.name not in solved_cameras or rv.name in known_cams:
            continue
        lm_2d = np.load(rv.landmarks_path) if (rv.landmarks_path and Path(rv.landmarks_path).exists()) else None
        camera = _landmark_camera(rv, landmark_map, verts_cur, faces, lm_2d)
        if camera is not None:
            R_f, t_f, K_f = camera
            solved_cameras[rv.name]["K"] = K_f.tolist()
            solved_cameras[rv.name]["R"] = R_f.tolist()
            solved_cameras[rv.name]["t"] = t_f.tolist()
            solved_cameras[rv.name]["method"] = "pnp_landmarks"
        elif rv.kind in ("profile_left", "profile_right") and lm_2d is not None and landmark_map is not None and len(lm_2d) >= 160:
            R_f, t_f, K_f = estimate_canonical_view_camera(head_v_final, rv.kind, rv.width, rv.height)
            lm_f = np.asarray(landmark_map["face_idx"], dtype=np.int64)
            lm_b = np.asarray(landmark_map["bary"], dtype=np.float64)
            lm_3d = (verts_cur[faces[lm_f]] * lm_b[:, :, None]).sum(axis=1)
            mid_ids = [4, 6, 10, 13, 152]
            p3_mid = lm_3d[mid_ids]
            p2_mid = lm_2d[mid_ids].astype(np.float64)
            f_cur = float(K_f[0, 0])
            bare_p_map = params.bare_silhouettes or {}
            h_3d = max(float(p3_mid[:, 2].max() - p3_mid[:, 2].min()), 0.08)
            h_2d = max(float(p2_mid[:, 1].max() - p2_mid[:, 1].min()), 40.0)
            if rv.name in bare_p_map and Path(bare_p_map[rv.name]).exists():
                bs_m = cv2.imread(str(bare_p_map[rv.name]), cv2.IMREAD_GRAYSCALE)
                if bs_m is not None and (bs_m > 127).sum() > 500:
                    if bs_m.shape[:2] != (rv.height, rv.width):
                        bs_m = cv2.resize(bs_m, (rv.width, rv.height), interpolation=cv2.INTER_NEAREST)
                    y_crown_2d = float(np.nonzero(bs_m > 127)[0].min())
                    y_chin_2d = float(p2_mid[4, 1])
                    z_crown_3d = float(head_v_final[:, 2].max())
                    z_chin_3d = float(p3_mid[4, 2])
                    if (y_chin_2d - y_crown_2d) > 80.0 and (z_crown_3d - z_chin_3d) > 0.14:
                        h_3d = z_crown_3d - z_chin_3d
                        h_2d = y_chin_2d - y_crown_2d
            dist_fit = float(np.clip(f_cur * h_3d / h_2d, 0.45, 2.5))
            p_cam_rot = p3_mid @ R_f.T
            t_z = dist_fit - float(np.mean(p_cam_rot[:, 2]))
            z_m = p_cam_rot[:, 2] + t_z
            target_cx = float(np.mean((p2_mid[[0, 3, 4], 0] - K_f[0, 2]) * z_m[[0, 3, 4]] / f_cur))
            target_cy = float(np.mean((p2_mid[[0, 3, 4], 1] - K_f[1, 2]) * z_m[[0, 3, 4]] / f_cur))
            t_f = np.array(
                [
                    target_cx - float(np.mean(p_cam_rot[[0, 3, 4], 0])),
                    target_cy - float(np.mean(p_cam_rot[[0, 3, 4], 1])),
                    t_z,
                ],
                dtype=np.float64,
            )
            solved_cameras[rv.name]["K"] = K_f.tolist()
            solved_cameras[rv.name]["R"] = R_f.tolist()
            solved_cameras[rv.name]["t"] = t_f.tolist()
            solved_cameras[rv.name]["method"] = "profile_calibrated"
    for kn, kc in known_cams.items():     # known-camera mode: the supplied cameras are authoritative, never the PnP re-solve
        if kn in solved_cameras:
            solved_cameras[kn].update(K=kc["K"], R=kc["R"], t=kc["t"], method="known_camera")
    cameras_path.write_text(json.dumps(solved_cameras, indent=2), encoding="utf-8")

    # Optional silhouette-orbit + near-side landmark solve for profile / near-profile views (handles 50..90 deg yaw + roll!)
    profile_cam_reports: dict[str, Any] = {}
    if getattr(params, "solve_profile_camera", True) and not known_cams and landmark_map is not None:
        from moppet.fit3d.profile_cam import solve_profile_camera

        # Prefer 03- turnaround front camera over 01-master portrait for consistent turnaround focal length
        front_cands = [
            ((10 if n_f.lower().startswith("03-") else 0), c_f)
            for n_f, c_f in solved_cameras.items()
            if c_f.get("kind") == "front"
        ]
        front_cam_ref = max(front_cands, key=lambda x: x[0])[1] if front_cands else None
        front_f_ratio = (
            float(front_cam_ref["K"][0][0]) / max(float(front_cam_ref["width"]), 1.0)
            if front_cam_ref is not None
            else None
        )
        pipeline_cams_backup_written = False
        for rv in audit.views:
            if rv.name not in solved_cameras or rv.name in known_cams:
                continue
            if rv.kind not in ("profile_left", "profile_right"):
                continue
            if not (rv.landmarks_path and Path(rv.landmarks_path).exists() and rv.masks_dir):
                continue
            md_p = Path(rv.masks_dir)
            fg_p = md_p / "head_silhouette.png"
            sk_p = md_p / "skin.png"
            if not (fg_p.exists() and sk_p.exists()):
                continue
            lm_p = np.load(rv.landmarks_path)
            fg_m = cv2.imread(str(fg_p), cv2.IMREAD_GRAYSCALE)
            sk_m = cv2.imread(str(sk_p), cv2.IMREAD_GRAYSCALE)
            if fg_m is None or sk_m is None:
                continue
            f_ov = (front_f_ratio * float(rv.width)) if front_f_ratio is not None else None
            sol_p = solve_profile_camera(
                verts_cur,
                faces,
                head_weight,
                landmark_map,
                width=rv.width,
                height=rv.height,
                landmarks_2d=lm_p,
                fg_mask=fg_m,
                skin_mask=sk_m,
                init_cam=solved_cameras[rv.name],
                focal_override=f_ov,
                out_json=out_path / f"profile_cam_solved_{rv.name}.json",
            )
            if sol_p is not None:
                if not pipeline_cams_backup_written:
                    (out_path / "cameras.pipeline.json").write_text(json.dumps(solved_cameras, indent=2), encoding="utf-8")
                    pipeline_cams_backup_written = True
                # Only switch kind to three_quarter_* if no other view already owns that kind (avoids Stage 3 dedup collision!)
                sugg_kind = str(sol_p.get("suggested_kind", rv.kind))
                other_kinds = {c.get("kind") for k_n, c in solved_cameras.items() if k_n != rv.name}
                final_kind = sugg_kind if sugg_kind not in other_kinds else rv.kind
                solved_cameras[rv.name].update(
                    K=sol_p["K"],
                    R=sol_p["R"],
                    t=sol_p["t"],
                    kind=final_kind,
                    method=sol_p["method"],
                    method_detail=sol_p["method_detail"],
                    solve=sol_p["solve"],
                )
                profile_cam_reports[rv.name] = sol_p["solve"]
                s_p = sol_p["solve"]
                print(
                    f"[refine_face] profile_cam {rv.name}: kind={final_kind} yaw={s_p['yaw_deg']:.1f} "
                    f"elev={s_p['elev_deg']:.1f} roll={s_p['roll_deg']:.1f} sil={s_p['silhouette_residual_px']:.2f}px "
                    f"kp={s_p['near_side_landmark_residual_px']:.2f}px",
                    flush=True,
                )
        if pipeline_cams_backup_written:
            cameras_path.write_text(json.dumps(solved_cameras, indent=2), encoding="utf-8")

    # Stage 2C: Sumner & Popovic Deformation Transfer for all 67 morph targets (on active head subgraph)
    new_morph_deltas = morph_deltas.copy()
    if len(morph_deltas) > 0:
        if params.use_deformation_transfer:
            active_mask = head_weight > 0.01
            active_idx = np.nonzero(active_mask)[0]
            g2l = np.full(len(neutral_verts), -1, dtype=np.int64)
            g2l[active_idx] = np.arange(len(active_idx))
            f_in = active_mask[faces[:, 0]] & active_mask[faces[:, 1]] & active_mask[faces[:, 2]]
            sub_faces = g2l[faces[f_in]]
            seam_anchor = (head_weight[active_idx] < 0.15).astype(np.float64)

            solver = DeformationTransferSolver(
                neutral_verts[active_idx],
                verts_cur[active_idx],
                sub_faces,
                anchor_weight=1e-3,
                anchor_mask=seam_anchor,
            )
            sub_deltas = morph_deltas[:, active_idx, :]
            transferred = solver.transfer_all_morphs(sub_deltas)
            new_morph_deltas[:, active_idx, :] = transferred
        # Note: additive transfer is implicitly preserving morph_deltas unchanged (relative to new basis)

    # Scale baked eyeWide/eyeBlink morph deltas proportionally when hood was already baked into verts_cur
    if hood_baked_in_npz and len(new_morph_deltas) > 0:
        m_idx_map = {n: i for i, n in enumerate(morph_names)}
        if eff_hood > 1e-4:
            for bk in ("eyeBlinkLeft", "eyeBlinkRight"):
                if bk in m_idx_map:
                    new_morph_deltas[m_idx_map[bk]] *= (1.0 - eff_hood)
        else:
            open_amt = min(abs(eff_hood), 0.35)
            for side_s in ("Left", "Right"):
                wk, bk = f"eyeWide{side_s}", f"eyeBlink{side_s}"
                if wk in m_idx_map:
                    new_morph_deltas[m_idx_map[wk]] *= (1.0 - open_amt)
                elif bk in m_idx_map:
                    new_morph_deltas[m_idx_map[bk]] *= (1.0 + 0.45 * open_amt)

    # Optional 2D frontal-plane neck & shoulder ICP fit (head strictly frozen) + exposed neck bake weight extension
    head_weight_pipeline = head_weight.copy()
    head_weight_bake = head_weight.copy()
    neck_shoulder_report: dict[str, Any] | None = None
    neck_field_path: Path | None = None
    fitted_npz = out_path / "face_fitted.npz"

    if getattr(params, "fit_neck_shoulders", True) and not known_cams:
        front_rv_ns = next(
            (
                v for v in reversed(audit.views)
                if v.name in solved_cameras
                and solved_cameras[v.name].get("kind") == "front"
                and v.masks_dir
                and (Path(v.masks_dir) / "skin.png").exists()
            ),
            None,
        )
        if front_rv_ns is not None:
            from moppet.fit3d.neck_shoulder_fit import fit_neck_shoulders_to_front

            # Save unmodified pipeline face_fitted backup before adapting neck/shoulders
            np.savez_compressed(
                out_path / "face_fitted.pipeline.npz",
                verts=verts_cur.astype(np.float32),
                faces=faces.astype(np.int32),
                tri_uvs=npz["tri_uvs"],
                head_weight=head_weight_pipeline.astype(np.float32),
                stiffness=stiffness,
                morph_names=np.array(morph_names),
                morph_deltas=new_morph_deltas.astype(np.float32),
            )
            md_ns = Path(front_rv_ns.masks_dir)
            sk_ns = cv2.imread(str(md_ns / "skin.png"), cv2.IMREAD_GRAYSCALE)
            hr_ns = cv2.imread(str(md_ns / "hair.png"), cv2.IMREAD_GRAYSCALE) if (md_ns / "hair.png").exists() else None
            sh_ns = cv2.imread(str(md_ns / "shirt.png"), cv2.IMREAD_GRAYSCALE) if (md_ns / "shirt.png").exists() else None
            fg_ns = cv2.imread(str(md_ns / "head_silhouette.png"), cv2.IMREAD_GRAYSCALE) if (md_ns / "head_silhouette.png").exists() else None
            if sk_ns is not None:
                collar_line_opt = None
                cm_p = out_path.parent / "03_skin" / "collar_measure.json"
                if cm_p.exists():
                    try:
                        collar_line_opt = json.loads(cm_p.read_text(encoding="utf-8")).get("collar_line")
                    except Exception:
                        pass
                verts_ns, hw_bake_ns, ns_field, ns_rep = fit_neck_shoulders_to_front(
                    verts_cur,
                    faces,
                    head_weight_pipeline,
                    landmark_map,
                    solved_cameras[front_rv_ns.name],
                    skin_mask=sk_ns,
                    hair_mask=hr_ns,
                    shirt_mask=sh_ns,
                    fg_mask=fg_ns,
                    collar_line=collar_line_opt,
                    tee_mm=float(getattr(params, "neck_tee_allowance_mm", 3.5)),
                )
                verts_cur = verts_ns
                head_weight_bake = hw_bake_ns
                neck_shoulder_report = ns_rep
                if ns_field is not None:
                    neck_field_path = out_path / "neck_shoulder_field.npz"
                    np.savez_compressed(neck_field_path, **ns_field)
                (out_path / "neck_shoulder_fit.json").write_text(json.dumps(ns_rep, indent=2), encoding="utf-8")
                if not ns_rep.get("skipped"):
                    print(
                        f"[refine_face] neck_shoulder_fit: width {ns_rep['neck_width_mm_before_after'][0]} -> "
                        f"{ns_rep['neck_width_mm_before_after'][1]} mm, IoU {ns_rep['front_below_chin_iou_before']} -> "
                        f"{ns_rep['front_below_chin_iou_after']}, head_max={ns_rep['head_max_move_mm']:.3f} mm",
                        flush=True,
                    )

    # G02: Anatomical secondary-form refinement (SCM neck tendons, orbital rim, philtrum),
    # confidence field, region labels, and mesh integrity diagnostics
    from moppet.geometry.anatomy_master import (
        check_mesh_integrity_arrays,
        compute_vertex_confidence_and_regions,
        refine_anatomical_secondary_forms,
    )

    eye_sock_dicts = {k: v.model_dump() for k, v in manifest.eye_sockets.items()}
    anat_strength = float(getattr(params, "anatomy_detail_strength", 0.65))
    if anat_strength > 0.0 and "left" in eye_sock_dicts and "right" in eye_sock_dicts:
        verts_cur = refine_anatomical_secondary_forms(verts_cur, faces, eye_sock_dicts, strength=anat_strength)

    # Pose, neck and eyelid fitting are already fixed. Refine this neutral
    # identity and transport its local shape through the existing morphs.
    brow_profiles: dict[str, Any] = {}
    identity_report = {"applied": False, "reason": "unsupported_fit"}
    if (
        params.enable_diff_refine
        and not known_cams
        and landmark_map is not None
        and original_hits is not None
        and {"left", "right"} <= manifest.eye_sockets.keys()
    ):
        from moppet.fit3d.brow_measure import measure_brows
        from moppet.fit3d.identity_refine import (
            load_observations,
            refine_identity,
            transport_offsets,
        )

        observations = load_observations(audit.views, solved_cameras)
        brow_profiles = measure_brows(observations, audit.views)
        eyes = np.asarray([manifest.eye_sockets[k].center for k in ("left", "right")])
        fitted, identity_report = refine_identity(
            verts_cur, faces, head_weight, landmark_map, original_hits, observations, eyes, new_morph_deltas,
        )
        if identity_report["applied"]:
            new_morph_deltas = transport_offsets(verts_cur, faces, fitted - verts_cur, new_morph_deltas)
            verts_cur = fitted
            # With a supported neutral fit, recover secondary tissue from
            # repeated skin observations. Keep aperture vertices pinned.
            if anat_strength > 0.0:
                from moppet.fit3d.facial_relief import estimate_relief

                ids = np.asarray(landmark_map["face_idx"][:468], dtype=np.int64)
                bary = np.asarray(landmark_map["bary"][:468], dtype=np.float64)
                points = np.einsum("ni,nij->nj", bary, verts_cur[faces[ids]])
                offsets, relief = estimate_relief(
                    verts_cur, faces, head_weight_pipeline, points, eyes, observations, audit.views,
                )
                identity_report["facial_relief"] = relief
                if relief["applied"]:
                    # Transport the displacement actually retained by the float mesh.
                    detailed = (verts_cur + offsets).astype(verts_cur.dtype)
                    new_morph_deltas = transport_offsets(
                        verts_cur, faces, detailed - verts_cur, new_morph_deltas,
                    )
                    verts_cur = detailed

    obs_kinds = [v.kind for v in audit.views]
    conf_field, region_labels, region_legend = compute_vertex_confidence_and_regions(
        verts_cur, faces, eye_sock_dicts, obs_kinds
    )
    integrity_rep = check_mesh_integrity_arrays(verts_cur, faces)
    np.save(out_path / "confidence_field.npy", conf_field)
    np.save(out_path / "region_labels.npy", region_labels)
    (out_path / "anatomy_diagnostics.json").write_text(
        json.dumps(
            {
                "mesh_integrity": integrity_rep,
                "region_legend": region_legend,
                "confidence_mean": round(float(conf_field.mean()), 4),
                "confidence_head_mean": round(float(conf_field[head_weight_pipeline > 0.3].mean()), 4)
                if np.any(head_weight_pipeline > 0.3)
                else round(float(conf_field.mean()), 4),
                "observed_view_kinds": sorted(set(obs_kinds)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save fitted geometry + transferred morphs + G02 confidence & region labels to NPZ
    np.savez_compressed(
        fitted_npz,
        verts=verts_cur.astype(np.float32),
        faces=faces.astype(np.int32),
        tri_uvs=npz["tri_uvs"],
        head_weight=head_weight_bake.astype(np.float32),
        head_weight_pipeline=head_weight_pipeline.astype(np.float32),
        stiffness=stiffness,
        confidence_field=conf_field.astype(np.float32),
        region_labels=region_labels.astype(np.uint8),
        morph_names=np.array(morph_names),
        morph_deltas=new_morph_deltas.astype(np.float32),
        neck_shoulder_fit=np.array([1 if (neck_shoulder_report and not neck_shoulder_report.get("skipped")) else 0], dtype=np.int32),
    )

    # Compute exact sanitized 3D upper & lower eyelid margin curves on final verts_cur for corner-to-corner 3D lashes
    eye_lid_curves: dict[str, dict[str, list[list[float]]]] = {}
    brow_guides: dict[str, list[list[float]]] = {}
    if landmark_map is not None and landmark_map.get("count", 0) >= 468:
        lm_f_e = np.asarray(landmark_map["face_idx"], dtype=np.int64)
        lm_b_e = np.asarray(landmark_map["bary"], dtype=np.float64)
        lm3_final = (verts_cur[faces[lm_f_e]].astype(np.float64) * lm_b_e[:, :, None]).sum(axis=1)
        for side in ("left", "right"):
            brow_guides[side] = lm3_final[FEATURE_GROUPS["brow_" + side]].tolist()
        # Ordered strictly inner medial canthus -> outer lateral canthus!
        eye_lid_curves = {
            "left": {
                "upper": lm3_final[[362, 398, 384, 385, 386, 387, 388, 466, 263]].tolist(),
                "lower": lm3_final[[362, 382, 381, 380, 374, 373, 390, 249, 263]].tolist(),
            },
            "right": {
                "upper": lm3_final[[133, 173, 157, 158, 159, 160, 161, 246, 33]].tolist(),
                "lower": lm3_final[[133, 155, 154, 153, 145, 144, 163, 7, 33]].tolist(),
            },
        }

    # Apply to Blender scene, refit 4-layer eyes / 3D lashes / brows / teeth / tongue, retarget bones, export GLB
    blend_out = out_path / "face_fitted.blend"
    glb_out = out_path / "face_fitted.glb"
    res = run_blender_script(
        "apply_face_fit.py",
        {
            "base_blend": manifest.blend_path,
            "fitted_npz": str(fitted_npz),
            "neck_shoulder_field_npz": str(neck_field_path) if neck_field_path else None,
            "eyelid_hood_amount": 0.0 if hood_baked_in_npz else eff_hood,
            "eye_sockets": {k: v.model_dump() for k, v in manifest.eye_sockets.items()},
            "eye_lid_curves": eye_lid_curves,
            "brow_guides": brow_guides,
            "brow_profiles": brow_profiles,
            "out_blend": str(blend_out),
            "out_glb": str(glb_out),
        },
        out_path,
        factory_startup=True,
        timeout_s=240,
    )
    if glb_out.exists():
        patch_glb_moppet_materials(glb_out, glb_out, default_base_material_extras())

    summary = {
        "fitted_npz": str(fitted_npz),
        "cameras_path": str(cameras_path),
        "blend_path": str(blend_out),
        "glb_path": str(glb_out),
        "opt_metrics": opt_metrics,
        "multiview_identity": identity_report,
        "blender_report": res.payload,
        "profile_cam_solved": profile_cam_reports,
        "neck_shoulder_fit": neck_shoulder_report,
        "mean_vertex_move_mm": float(np.mean(np.linalg.norm(verts_cur - neutral_verts, axis=1)[head_weight_pipeline > 0.3]) * 1000.0),
        "max_vertex_move_mm": float(np.max(np.linalg.norm(verts_cur - neutral_verts, axis=1)) * 1000.0),
    }
    (out_path / "face_fit_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
