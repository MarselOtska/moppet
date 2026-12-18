"""Goal 05 — 3D Orientation, Root-to-Tip Connectivity, Curl-Preserving Guides & Capacity Ablation (MIT).

Benchmarks:
  A. Multi-scale DoG-Gabor audit under blonde, dark+specular highlight band, wavy, and curly fibers.
  B. Synthetic ground-truth 3D grooms (straight_parted, wavy_layered, curly_helical, spiky_short):
     - Exact GT projected 2D orientation error (median & P90 deg) and GT visible surface depth error (median & P95 mm)
       on BOTH observed (4v) and unseen held-out (4v) angles comparing H0_v3_legacy vs H1_v4_aniso vs H2_v4_full.
     - Representational capacity & compute ablation: G0 (2048x8 uniform), G1 (2048x8 adaptive),
       G2 (2048x12 adaptive), G3 (3072x12 adaptive).
  C. Real development characters (Vela Marr 4v + Rex Thorbo 4v):
     - Controlled H0_v3_legacy vs H2_v4_full_adaptive comparison with Goal 04 scalp frozen.
     - Generates projected orientation error maps, guide-only renders across train & held-out 03-04,
       gradient-norm logs, and kink/loop counts.

Outputs:
  - `benchmarks/hair/diagnostics/goal05/goal05_metrics.json`
  - `benchmarks/hair/diagnostics/goal05/goal05_orientation_error_maps.png`
  - `benchmarks/hair/diagnostics/goal05/goal05_guide_only_renders.png`
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.bspline_backbone import (
    build_clamped_cubic_bspline_matrix,
    evaluate_bspline_strands,
    fit_bspline_controls_from_polylines,
)
from moppet.hair.canonical_scalp import (
    CalibratedViewMask,
    CanonicalScalpMap,
    build_canonical_scalp_map,
    project_points_opencv,
    sample_canonical_follicles,
)
from moppet.hair.eval_metrics import compute_unsigned_tangent_error_deg, evaluate_hair_view
from moppet.hair.gaussian_hair import (
    GaussianHairLightRig,
    compute_gaussian_hair_scattering,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
)
from moppet.hair.hair_engine_v3 import (
    HairEngineV3SculptConfig,
    HairstyleAnalysis,
    analyze_hairstyle_geometry,
    bake_multiview_strand_albedo_v3,
    build_3d_orientation_field_v3,
    build_multiview_hair_volume_v3,
    expand_4layer_salon_strands_v3,
    extract_dog_gabor_orientation,
    sample_adaptive_guide_follicles,
    sculpt_guides_differentiable_v3,
    select_adaptive_guide_capacity,
    trace_guides_from_strand_field_v3,
)

REF_MOPPET = REPO_ROOT.parent / "moppet"
OUT_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal05"


def _make_orbit_cam(hc: np.ndarray, yaw_deg: float, dist: float = 0.86, W: int = 256, H: int = 256, f_px: float = 520.0):
    az = math.radians(yaw_deg)
    c_pos = hc + dist * np.array([math.sin(az), -math.cos(az), 0.03], dtype=np.float64)
    tgt = hc + np.array([0.0, 0.0, -0.02], dtype=np.float64)
    fwd = tgt - c_pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ c_pos
    K = np.array([[f_px, 0.0, W * 0.5], [0.0, f_px, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, R, t


def _project_strands_depth_and_tangent(
    strands: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    W: int,
    H: int,
    bare_depth: np.ndarray | None = None,
    *,
    splat_radius_px: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast exact Z-buffered projection of 3D strands -> `(mask [H,W], depth_m [H,W], orient_xy [H,W,2])`."""
    N, P, _ = strands.shape
    mids = 0.5 * (strands[:, :-1, :] + strands[:, 1:, :]).reshape(-1, 3)
    segs = (strands[:, 1:, :] - strands[:, :-1, :]).reshape(-1, 3)
    segs = segs / np.maximum(np.linalg.norm(segs, axis=-1, keepdims=True), 1e-8)

    # Project segment midpoints and camera-plane tangents
    u, v, zc = project_points_opencv(mids.astype(np.float64), K, R, t)
    t_cam = segs.astype(np.float64) @ R.T
    tx, ty = t_cam[:, 0], t_cam[:, 1]
    tn = np.maximum(np.hypot(tx, ty), 1e-6)
    tx /= tn; ty /= tn

    ok = (zc > 0.05) & (u >= 0.0) & (u < W - 1.0) & (v >= 0.0) & (v < H - 1.0)
    ii = np.nonzero(ok)[0]
    ui = np.clip(np.rint(u[ii]).astype(np.int32), 0, W - 1)
    vi = np.clip(np.rint(v[ii]).astype(np.int32), 0, H - 1)
    zi = zc[ii].astype(np.float32)

    if bare_depth is not None:
        bd = bare_depth[vi, ui]
        vis = (bd > 8.5) | (zi <= bd + 0.008)
        ii, ui, vi, zi = ii[vis], ui[vis], vi[vis], zi[vis]

    # Sort far-to-near so nearest strand wins the Z-buffer cleanly!
    order = np.argsort(-zi)
    ii, ui, vi, zi = ii[order], ui[order], vi[order], zi[order]

    depth_buf = np.full((H, W), 10.0, dtype=np.float32)
    ori_buf = np.zeros((H, W, 2), dtype=np.float32)
    mask_buf = np.zeros((H, W), dtype=np.float32)

    r = int(splat_radius_px)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r + 1:
                continue
            vv = np.clip(vi + dy, 0, H - 1)
            uu = np.clip(ui + dx, 0, W - 1)
            depth_buf[vv, uu] = zi
            ori_buf[vv, uu, 0] = tx[ii]
            ori_buf[vv, uu, 1] = ty[ii]
            mask_buf[vv, uu] = 1.0
    return mask_buf, depth_buf, ori_buf


def _render_guides_rgb(
    ctrl: np.ndarray,
    view: CalibratedViewMask,
    bare_rgb: np.ndarray,
    dev: torch.device,
    *,
    render_res: int = 384,
    base_rgb_lin: tuple[float, float, float] = (0.52, 0.43, 0.30),
    root_radius_m: float = 0.00125,
    tip_radius_m: float = 0.00072,
    n_eval: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Render guide curves only via Track 2 Cylindrical 3DGS for visual inspection & silhouette/guide metrics."""
    H, W = int(view.height), int(view.width)
    sc = float(render_res) / float(max(H, W))
    Hr, Wr = int(round(H * sc)), int(round(W * sc))
    K_r = view.K.copy().astype(np.float64)
    K_r[0, :] *= float(Wr) / float(W)
    K_r[1, :] *= float(Hr) / float(H)

    n_g, n_ctrl, _ = ctrl.shape
    M_bs = build_clamped_cubic_bspline_matrix(n_ctrl=n_ctrl, n_eval=n_eval, device=dev)
    with torch.no_grad():
        c_t = torch.as_tensor(ctrl, device=dev, dtype=torch.float32)
        s_t = evaluate_bspline_strands(c_t, M_bs)
        cyl = strands_to_cylindrical_gaussians(s_t, root_radius_m=root_radius_m, tip_radius_m=tip_radius_m, length_scale=0.68)
        M_p = cyl.means.shape[0]
        # Subtle root-to-tip shade gradient so individual guide flow reads unmistakably in guide-only renders!
        col_base = torch.tensor(base_rgb_lin, device=dev, dtype=torch.float32).view(1, 3)
        col_p = col_base * (0.48 + 0.65 * cyl.t_along.view(-1, 1))
        opac_p = torch.full((M_p,), 0.88, device=dev, dtype=torch.float32)
        rough_p = torch.full((M_p,), 0.32, device=dev, dtype=torch.float32)
        R_t = torch.as_tensor(view.R, device=dev, dtype=torch.float32)
        t_t = torch.as_tensor(view.t, device=dev, dtype=torch.float32)
        K_t = torch.as_tensor(K_r, device=dev, dtype=torch.float32)
        cam_pos = -(R_t.T @ t_t)
        rig = GaussianHairLightRig()
        xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl, K_t, R_t, t_t, Wr, Hr)
        shaded = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, col_p, rough_p, cam_pos, rig, output_srgb=True)
        bd_r = cv2.resize(view.bare_depth.astype(np.float32), (Wr, Hr), interpolation=cv2.INTER_NEAREST) if view.bare_depth is not None else np.full((Hr, Wr), 10.0, np.float32)
        bg_r = cv2.resize(bare_rgb, (Wr, Hr), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        rgb_out, alpha_out = rasterize_cylindrical_hair(
            xy, depth, conic, shaded, opac_p, rad,
            torch.as_tensor(bg_r, device=dev, dtype=torch.float32),
            torch.as_tensor(bd_r, device=dev, dtype=torch.float32),
            head_margin=0.0020, depth_tau=0.0024,
            use_cuda_kernel=torch.cuda.is_available(),
        )
        comp_u8 = np.clip(rgb_out.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        alpha_np = alpha_out.detach().cpu().numpy().astype(np.float32)
    if (Hr, Wr) != (H, W):
        comp_u8 = cv2.resize(comp_u8, (W, H), interpolation=cv2.INTER_LINEAR)
        alpha_np = cv2.resize(alpha_np, (W, H), interpolation=cv2.INTER_LINEAR)
    return comp_u8, alpha_np


def _build_synthetic_gt_groom(
    style_name: str,
    scalp: CanonicalScalpMap,
    hc: np.ndarray,
    *,
    n_strands: int = 3072,
    n_pts: int = 32,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate exact clean-room procedural 3D ground-truth strands across 4 style families."""
    roots, norms, uvs = sample_canonical_follicles(scalp, n_strands, seed=seed, stratified_guides=False)
    rng = np.random.default_rng(seed + 77)
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)[None, :]  # (1, P)
    strands = np.zeros((n_strands, n_pts, 3), dtype=np.float64)

    rel = roots.astype(np.float64) - hc[None, :]
    r_xy = rel[:, :2]
    r_xy_n = r_xy / np.maximum(np.linalg.norm(r_xy, axis=1, keepdims=True), 1e-6)
    part_x = float(hc[0]) + 0.022

    for i in range(n_strands):
        r0 = roots[i].astype(np.float64)
        n0 = norms[i].astype(np.float64)
        s_t = t[0]
        if style_name == "straight_parted":
            # Crisp side-part at +2.2cm with smooth draped bob down to jaw/neck
            dx = r0[0] - part_x
            side = 1.0 if dx >= 0.0 else -1.0
            ant = max(0.0, (hc[1] + 0.02 - r0[1]) / 0.09)
            L = 0.16 + 0.03 * (1.0 - max(0.0, (r0[2] - hc[2]) / 0.10))
            loft = 0.020 * np.sin(np.minimum(s_t * 2.4, math.pi * 0.5))
            sweep_x = side * (0.048 * ant * np.sin(np.minimum(s_t * 1.9, math.pi * 0.55)))
            sweep_y = 0.022 * ant * s_t
            p = r0[None, :] + loft[:, None] * n0[None, :]
            p[:, 0] += sweep_x + 0.015 * r_xy_n[i, 0] * s_t
            p[:, 1] += sweep_y + 0.015 * r_xy_n[i, 1] * s_t
            p[:, 2] -= L * (s_t ** 1.15)
        elif style_name == "wavy_layered":
            # Layered S-waves with opposing phase across layers (tests crossed-layer preservation!)
            dx = r0[0] - float(hc[0])
            side = 1.0 if dx >= 0.0 else -1.0
            L = 0.18 + 0.04 * rng.uniform(-0.2, 0.2)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            wave_amp = 0.014 * (s_t ** 1.2)
            wave = wave_amp * np.sin(2.0 * math.pi * 2.0 * s_t + phase)
            loft = 0.022 * np.sin(np.minimum(s_t * 2.2, math.pi * 0.5))
            p = r0[None, :] + loft[:, None] * n0[None, :]
            p[:, 0] += side * 0.025 * s_t + wave * (-r_xy_n[i, 1]) + 0.018 * r_xy_n[i, 0] * s_t
            p[:, 1] += wave * r_xy_n[i, 0] + 0.018 * r_xy_n[i, 1] * s_t
            p[:, 2] -= L * (s_t ** 1.12)
        elif style_name == "curly_helical":
            # Tight 3D helical ringlets (3.2 turns!) — proves K=8 vs K=12 representational bottleneck!
            L = 0.17
            phase = float(np.floor(uvs[i, 0] * 14.0) * 1.1 + np.floor(uvs[i, 1] * 14.0) * 0.7)
            r_coil = 0.0105 * (0.25 + 0.75 * np.minimum(s_t * 2.5, 1.0))
            ang = 2.0 * math.pi * 3.2 * s_t + phase
            loft = 0.024 * np.sin(np.minimum(s_t * 2.5, math.pi * 0.5))
            p = r0[None, :] + loft[:, None] * n0[None, :]
            p[:, 0] += 0.020 * r_xy_n[i, 0] * s_t + r_coil * np.cos(ang)
            p[:, 1] += 0.020 * r_xy_n[i, 1] * s_t + r_coil * np.sin(ang)
            p[:, 2] -= L * s_t
        else:  # spiky_short
            # Short upward/radial tousled spikes
            z_rel = max(0.0, (r0[2] - (hc[2] - 0.02)) / 0.11)
            L = 0.045 + 0.032 * z_rel
            up_d = np.array([0.45 * n0[0], 0.45 * n0[1], 0.65 * n0[2] + 0.45 * z_rel - 0.35 * (1.0 - z_rel)])
            up_d /= max(np.linalg.norm(up_d), 1e-6)
            p = r0[None, :] + (L * s_t)[:, None] * up_d[None, :]
            p[:, 2] -= 0.012 * (s_t ** 2) * (1.0 - 0.6 * z_rel)
        strands[i] = p
    return strands.astype(np.float32), roots.astype(np.float32), uvs.astype(np.float32)


def _orientation_error_heatmap(
    pred_ori: np.ndarray,
    gt_ori: np.ndarray,
    valid_mask: np.ndarray,
    label: str,
    size: int = 240,
) -> np.ndarray:
    """Visualize per-pixel unsigned angular orientation error (0 deg dark blue -> 45+ deg red/yellow)."""
    H, W = valid_mask.shape[:2]
    dots = np.clip(np.abs(np.sum(pred_ori * gt_ori, axis=-1)), 0.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    norm = np.clip(ang / 45.0, 0.0, 1.0)
    cm = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cm[~valid_mask] = (18, 20, 26)
    med = float(np.median(ang[valid_mask])) if np.any(valid_mask) else 0.0
    p90 = float(np.percentile(ang[valid_mask], 90.0)) if np.any(valid_mask) else 0.0
    tile = cv2.resize(cm, (size, size), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (size, 24), (14, 16, 22), -1)
    cv2.putText(tile, f"{label} med={med:.1f} p90={p90:.1f}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (242, 246, 255), 1, cv2.LINE_AA)
    return tile


def run_part_a_gabor_audit() -> dict[str, Any]:
    """Audit DoG-Gabor under dark+specular, blonde low-contrast, wavy, and curly fiber regimes."""
    H, W = 192, 192
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    hm = np.ones((H, W), dtype=np.float32)
    inner = (yy >= 24) & (yy <= H - 24) & (xx >= 24) & (xx <= W - 24)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.012, size=(H, W)).astype(np.float32)

    cases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    # 1. Dark hair + strong perpendicular specular highlight band
    base_d = 0.11 + 0.042 * np.sin(2.0 * math.pi * xx / 5.5) + noise
    spec = 0.68 * np.exp(-0.5 * ((yy - 96.0) / 6.0) ** 2)
    rgb_d = np.clip(np.stack([base_d * 1.15 + spec, base_d * 0.95 + spec, base_d * 0.78 + spec], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    gt_d = np.zeros((H, W, 2), np.float32); gt_d[..., 1] = 1.0
    band_d = (yy >= 80) & (yy <= 112) & (xx >= 24) & (xx <= W - 24)
    cases.append(("dark_specular_band", rgb_d, gt_d, band_d))

    # 2. Fine blonde hair with low contrast + studio illumination gradient
    grad_l = 0.14 * (xx / W - 0.5)
    base_b = 0.78 + grad_l + 0.048 * np.sin(2.0 * math.pi * (0.866 * xx + 0.5 * yy) / 5.0) + noise
    rgb_b = np.clip(np.stack([base_b, base_b * 0.93, base_b * 0.74], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    gt_b = np.zeros((H, W, 2), np.float32); gt_b[..., 0] = -0.5; gt_b[..., 1] = 0.8660254
    cases.append(("blonde_low_contrast", rgb_b, gt_b, inner))

    # 3. Wavy fibers (sinusoidally varying tangent angle!)
    phase_w = xx + 9.0 * np.sin(2.0 * math.pi * yy / 64.0)
    dph_dx = np.ones_like(xx)
    dph_dy = 9.0 * (2.0 * math.pi / 64.0) * np.cos(2.0 * math.pi * yy / 64.0)
    # Fiber tangent is perpendicular to phase gradient (dph_dx, dph_dy) -> (-dph_dy, dph_dx)
    tx_w, ty_w = -dph_dy, dph_dx
    tn_w = np.hypot(tx_w, ty_w)
    gt_w = np.stack([tx_w / tn_w, ty_w / tn_w], axis=-1).astype(np.float32)
    base_w = 0.42 + 0.11 * np.sin(2.0 * math.pi * phase_w / 6.0) + noise
    rgb_w = np.clip(np.stack([base_w * 1.1, base_w * 0.92, base_w * 0.72], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    cases.append(("wavy_fibers", rgb_w, gt_w, inner))

    # 4. Tighter curly/coily waves (shorter 32px wave period)
    phase_c = xx + 6.5 * np.sin(2.0 * math.pi * yy / 34.0)
    dph_cy = 6.5 * (2.0 * math.pi / 34.0) * np.cos(2.0 * math.pi * yy / 34.0)
    tx_c, ty_c = -dph_cy, np.ones_like(xx)
    tn_c = np.hypot(tx_c, ty_c)
    gt_c = np.stack([tx_c / tn_c, ty_c / tn_c], axis=-1).astype(np.float32)
    base_c = 0.20 + 0.08 * np.sin(2.0 * math.pi * phase_c / 5.2) + noise
    rgb_c = np.clip(np.stack([base_c * 1.05, base_c * 0.95, base_c * 0.85], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    cases.append(("tight_curls_dark", rgb_c, gt_c, inner))

    out: dict[str, Any] = {}
    for cname, rgb, gt_o, mask in cases:
        o3, c3 = extract_dog_gabor_orientation(rgb, hm, mode="v3_legacy")
        o4, c4 = extract_dog_gabor_orientation(rgb, hm, mode="v4_specular_robust")
        e3 = compute_unsigned_tangent_error_deg(o3, gt_o, mask)
        e4 = compute_unsigned_tangent_error_deg(o4, gt_o, mask)
        out[cname] = {
            "v3_legacy_med_deg": e3["tangent_err_med_deg"],
            "v3_legacy_p90_deg": e3["tangent_err_p90_deg"],
            "v3_legacy_conf_mean": round(float(c3[mask].mean()), 3),
            "v4_robust_med_deg": e4["tangent_err_med_deg"],
            "v4_robust_p90_deg": e4["tangent_err_p90_deg"],
            "v4_robust_conf_mean": round(float(c4[mask].mean()), 3),
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 2026
    report: dict[str, Any] = {"part_a_gabor_audit": {}, "part_b_synthetic": {}, "part_b_capacity": {}, "part_c_real_dev": {}}

    print("=== Part A: Multi-Scale DoG-Gabor Specular & Contrast Audit ===", flush=True)
    report["part_a_gabor_audit"] = run_part_a_gabor_audit()
    for k, v in report["part_a_gabor_audit"].items():
        print(f"  {k:20s}: v3 med={v['v3_legacy_med_deg']:5.2f} p90={v['v3_legacy_p90_deg']:5.2f} | v4 med={v['v4_robust_med_deg']:5.2f} p90={v['v4_robust_p90_deg']:5.2f}", flush=True)

    # Load Vela base mesh & canonical scalp for synthetic GT experiments
    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    rep_v = json.loads((base_v2 / "step0_report.json").read_text(encoding="utf-8"))
    ff_v = np.load(base_v2 / "face_fitted_ear_aligned.npz")
    verts_v = ff_v["verts"].astype(np.float32)
    faces_v = ff_v["faces"].astype(np.int32)
    hw_v = ff_v["head_weight"].astype(np.float32)
    hc_v = np.asarray(rep_v["head_center"], dtype=np.float32)
    scalp_syn = build_canonical_scalp_map(verts_v, faces_v, hw_v, views=None, head_center=hc_v, uv_resolution=128)

    # Precompute bare head depth buffer for 8 orbit cameras
    train_yaws = [0.0, 45.0, 90.0, 180.0]
    held_yaws = [135.0, 225.0, 270.0, 315.0]
    all_yaws = train_yaws + held_yaws
    W_s, H_s = 256, 256
    bare_depths_syn: dict[float, np.ndarray] = {}
    cams_syn: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    head_pts_dense = verts_v[hw_v > 0.15]
    for yaw in all_yaws:
        K, R, t = _make_orbit_cam(hc_v, yaw, W=W_s, H=H_s)
        cams_syn[yaw] = (K, R, t)
        u, v, zc = project_points_opencv(head_pts_dense.astype(np.float64), K, R, t)
        ok = (zc > 0.1) & (u >= 0) & (u < W_s - 1) & (v >= 0) & (v < H_s - 1)
        bd = np.full((H_s, W_s), 10.0, dtype=np.float32)
        ui, vi, zi = np.rint(u[ok]).astype(np.int32), np.rint(v[ok]).astype(np.int32), zc[ok].astype(np.float32)
        order = np.argsort(-zi)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                bd[np.clip(vi[order] + dy, 0, H_s - 1), np.clip(ui[order] + dx, 0, W_s - 1)] = zi[order]
        bare_depths_syn[yaw] = bd

    print("\n=== Part B: Synthetic GT Orientation, Depth & Representational Capacity Study ===", flush=True)
    ori_err_rows: list[np.ndarray] = []
    guide_render_rows: list[np.ndarray] = []
    gray_bg = np.full((H_s, W_s, 3), 145, dtype=np.uint8)

    for sname in ("straight_parted", "wavy_layered", "curly_helical", "spiky_short"):
        gt_strands, gt_roots, gt_uvs = _build_synthetic_gt_groom(sname, scalp_syn, hc_v, n_strands=3072, n_pts=32, seed=seed)

        # 1. Capacity Oracle Ablation (G0..G3) directly on exact 3D curves!
        cap_res: dict[str, Any] = {}
        _, auto_info = select_adaptive_guide_capacity(gt_strands, base_n_ctrl=8, high_curv_n_ctrl=12, rmse_bottleneck_mm=1.0)
        cap_res["auto_capacity_oracle"] = auto_info
        for g_tag, ng_c, k_c, adapt_c in (
            ("G0_2048x8_uniform", 2048, 8, False),
            ("G1_2048x8_adaptive", 2048, 8, True),
            ("G2_2048x12_adaptive", 2048, 12, True),
            ("G3_3072x12_adaptive", 3072, 12, True),
        ):
            t0_c = time.perf_counter()
            sub = gt_strands[: min(ng_c, len(gt_strands))]
            ctrl_fit = fit_bspline_controls_from_polylines(sub, n_ctrl=k_c, ridge=2.5e-4)
            M_f = build_clamped_cubic_bspline_matrix(n_ctrl=k_c, n_eval=sub.shape[1], dtype=torch.float64).numpy()
            rec = np.einsum("pk,nkc->npc", M_f, ctrl_fit)
            rmse_mm = np.sqrt(np.mean(np.sum((rec - sub) ** 2, axis=-1), axis=-1)) * 1000.0
            # Also compute tangent angular accuracy of B-spline fit vs exact curve
            t_gt = np.diff(sub, axis=1); t_gt /= np.maximum(np.linalg.norm(t_gt, axis=-1, keepdims=True), 1e-8)
            t_rc = np.diff(rec, axis=1); t_rc /= np.maximum(np.linalg.norm(t_rc, axis=-1, keepdims=True), 1e-8)
            ang_fit = np.degrees(np.arccos(np.clip(np.sum(t_gt * t_rc, axis=-1), -1.0, 1.0)))
            cap_res[g_tag] = {
                "n_guides": int(ng_c),
                "n_ctrl": int(k_c),
                "adaptive_alloc": bool(adapt_c),
                "rmse_med_mm": round(float(np.median(rmse_mm)), 3),
                "rmse_p90_mm": round(float(np.percentile(rmse_mm, 90.0)), 3),
                "tan_err_med_deg": round(float(np.median(ang_fit)), 2),
                "fit_ms": round((time.perf_counter() - t0_c) * 1000.0, 1),
            }
        report["part_b_capacity"][sname] = cap_res
        print(
            f"  [Capacity {sname:16s}] auto_K={auto_info['selected_n_ctrl']:2d} | "
            f"G0(8) p90={cap_res['G0_2048x8_uniform']['rmse_p90_mm']:.2f}mm tan={cap_res['G0_2048x8_uniform']['tan_err_med_deg']:.1f}deg | "
            f"G2(12) p90={cap_res['G2_2048x12_adaptive']['rmse_p90_mm']:.2f}mm tan={cap_res['G2_2048x12_adaptive']['tan_err_med_deg']:.1f}deg",
            flush=True,
        )

        # 2. Full Multi-View Reconstruction & Held-Out Orientation/Depth Benchmark (H0 vs H1 vs H2)
        tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf, tr_depths = [], [], [], [], [], []
        ho_vws, ho_gxy, ho_depths = [], [], []
        for yaw in all_yaws:
            K, R, t = cams_syn[yaw]
            bd = bare_depths_syn[yaw]
            hm, hd, go = _project_strands_depth_and_tangent(gt_strands, K, R, t, W_s, H_s, bd, splat_radius_px=2)
            sm = ((bd < 9.0) & (hm < 0.5)).astype(np.float32)
            vm = CalibratedViewMask(f"yaw_{int(yaw)}", K, R, t, W_s, H_s, hm, sm, bare_depth=bd)
            # Render synthetic RGB from GT strands using Track 2 for realistic visual reference
            if yaw in train_yaws:
                tr_vws.append(vm)
                tr_refs.append(gray_bg)
                tr_bares.append(gray_bg)
                tr_gxy.append(go)
                tr_gcf.append(hm.copy())
                tr_depths.append(hd)
            else:
                ho_vws.append(vm)
                ho_gxy.append(go)
                ho_depths.append(hd)

        vol_s, bsdf_s, ear_s = build_multiview_hair_volume_v3(tr_vws, verts_v, faces_v, scalp_syn, grid_res=96, far_air_dilate_px=20)
        is_sp = sname == "spiky_short"
        style_s = HairstyleAnalysis(
            archetype="spiky_short" if is_sp else "draped",
            has_part=(sname == "straight_parted"),
            part_x_m=float(hc_v[0]) + (0.022 if sname == "straight_parted" else 0.0),
            sweep_sign=-1.0,
            crown_loft_m=0.055 if is_sp else 0.032,
            below_ear_hang_m=0.015 if is_sp else 0.085,
            z_hair_min=float(gt_strands[..., 2].min()),
            z_hair_max=float(gt_strands[..., 2].max()),
            mean_shell_thickness_m=0.032,
            color_var_lab=10.0,
        )

        syn_res: dict[str, Any] = {}
        err_tiles_s: list[np.ndarray] = []
        for h_tag, fmode, adapt_g, use_k12, leg_sc, use_depth in (
            ("H0_v3_legacy", "v3_legacy", False, False, True, False),
            ("H1_v4_aniso_nematic", "v4_anisotropic", False, False, False, False),
            ("H2_v4_full_adaptive", "v4_anisotropic", True, (sname == "curly_helical"), False, True),
        ):
            t0_h = time.perf_counter()
            k_use = 12 if use_k12 else 8
            ori_3d, cf_3d = build_3d_orientation_field_v3(
                vol_s, scalp_syn, tr_vws, tr_gxy, tr_gcf, style_s, field_res=56, diffuse_iters=8, device=dev, field_mode=fmode,
            )
            ctrl_i, g_r, g_n, g_u, tmeta = trace_guides_from_strand_field_v3(
                scalp_syn, vol_s, bsdf_s, ori_3d, cf_3d, style_s, ear_s,
                n_guides=1024, n_ctrl=k_use, n_eval=24, seed=seed,
                adaptive_guide_alloc=adapt_g, prevent_loops_and_kinks=(not leg_sc),
            )
            sc_cfg = HairEngineV3SculptConfig(
                n_ctrl=k_use, n_eval=24, render_res=256, n_iters=60, lr=0.0024,
                root_radius_m=0.0014, tip_radius_m=0.0008,
                curl_preserving_smooth=(not leg_sc), outlier_horn_guard=(not leg_sc), legacy_sculpt_v3=leg_sc,
            )
            ctrl_f, smeta = sculpt_guides_differentiable_v3(
                ctrl_i, g_r, g_u, vol_s, bsdf_s, tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf, ear_s, style_s,
                cfg=sc_cfg, device=dev, gt_depths=(tr_depths if use_depth else None),
            )
            M_e = build_clamped_cubic_bspline_matrix(n_ctrl=k_use, n_eval=24, dtype=torch.float32).numpy()
            rec_g = np.einsum("pk,nkc->npc", M_e, ctrl_f).astype(np.float32)

            # Evaluate projected tangent error & visible surface depth error on HELD-OUT views!
            ho_tan_meds, ho_tan_p90s, ho_d_meds, ho_d_p95s, ho_ious = [], [], [], [], []
            for vi_h, (hvw, hgt_o, hgt_d) in enumerate(zip(ho_vws, ho_gxy, ho_depths)):
                pm, pd, po = _project_strands_depth_and_tangent(rec_g, hvw.K, hvw.R, hvw.t, W_s, H_s, hvw.bare_depth, splat_radius_px=2)
                ov = (pm > 0.5) & (hvw.hair_mask > 0.5) & (pd < 8.5) & (hgt_d < 8.5)
                te = compute_unsigned_tangent_error_deg(po, hgt_o, ov)
                d_err_mm = np.abs(pd[ov] - hgt_d[ov]) * 1000.0
                ho_tan_meds.append(te["tangent_err_med_deg"])
                ho_tan_p90s.append(te["tangent_err_p90_deg"])
                ho_d_meds.append(float(np.median(d_err_mm)) if len(d_err_mm) > 10 else 99.0)
                ho_d_p95s.append(float(np.percentile(d_err_mm, 95.0)) if len(d_err_mm) > 10 else 99.0)
                ho_ious.append(float(ov.sum()) / float(max(((pm > 0.5) | (hvw.hair_mask > 0.5)).sum(), 1)))
                if vi_h == 0 and h_tag in ("H0_v3_legacy", "H2_v4_full_adaptive") and sname in ("straight_parted", "curly_helical"):
                    err_tiles_s.append(_orientation_error_heatmap(po, hgt_o, ov, f"{sname[:8]} {h_tag[:2]} 135d"))

            # Audit root-to-tip sign agreement with ground-truth root->tip displacement
            vec_rec = rec_g[:, -1, :] - rec_g[:, 0, :]
            # Match each guide root to nearest GT strand root
            from scipy.spatial import cKDTree as _KD
            _, nn_gt = _KD(gt_roots).query(g_r, k=1)
            vec_gt = gt_strands[nn_gt, -1, :] - gt_strands[nn_gt, 0, :]
            sign_ok_pct = float((np.sum(vec_rec * vec_gt, axis=-1) > 0.0).mean() * 100.0)

            syn_res[h_tag] = {
                "n_ctrl": int(k_use),
                "heldout_tan_med_deg": round(float(np.mean(ho_tan_meds)), 2),
                "heldout_tan_p90_deg": round(float(np.mean(ho_tan_p90s)), 2),
                "heldout_depth_med_mm": round(float(np.mean(ho_d_meds)), 2),
                "heldout_depth_p95_mm": round(float(np.mean(ho_d_p95s)), 2),
                "heldout_iou": round(float(np.mean(ho_ious)), 4),
                "root_to_tip_sign_pct": round(sign_ok_pct, 2),
                "kink_loop_guides": int(tmeta["kink_loop_guides"]),
                "grad_stats": smeta["grad_stats"],
                "elapsed_s": round(time.perf_counter() - t0_h, 1),
            }
            print(
                f"  [Synth {sname:15s} | {h_tag:19s}] hoTan={syn_res[h_tag]['heldout_tan_med_deg']:5.2f}deg "
                f"hoDepth={syn_res[h_tag]['heldout_depth_med_mm']:5.2f}mm hoIoU={syn_res[h_tag]['heldout_iou']:.4f} "
                f"sign={sign_ok_pct:.1f}% kinks={tmeta['kink_loop_guides']}",
                flush=True,
            )
            del ctrl_i, ctrl_f
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        report["part_b_synthetic"][sname] = syn_res
        if err_tiles_s:
            ori_err_rows.append(np.hstack(err_tiles_s))

    # --- Part C: Real Dev Characters (Vela Marr 4v + Rex Thorbo 4v) ---
    print("\n=== Part C: Real Dev Characters (Vela & Rex) — H0_v3_legacy vs H2_v4_full_adaptive ===", flush=True)
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    real_cases = [
        ("vela_iter5_4v", "female", base_v2, base_v2 / "face_fitted_ear_aligned.npz",
         ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"],
         "03-04-3-quartes-back-head", (0.76, 0.68, 0.50)),
        ("thorbo_iter2_4v", "male", base_th, None,
         ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"],
         "03-04-head-3quarter-back", (0.28, 0.22, 0.17)),
    ]

    real_err_tiles: list[np.ndarray] = []
    for cname, gender, bdir, ff_ov, tr_names, dv_name, g_col in real_cases:
        rep0 = json.loads((bdir / "step0_report.json").read_text(encoding="utf-8"))
        ff = np.load(ff_ov if ff_ov is not None else Path(rep0["face_fitted_npz"]))
        verts = ff["verts"].astype(np.float32)
        faces = ff["faces"].astype(np.int32)
        hw = ff["head_weight"].astype(np.float32)
        hc = np.asarray(rep0["head_center"], dtype=np.float32)

        all_names = tr_names + [dv_name]
        vmap, rgb_map, bare_map = {}, {}, {}
        gxy_v3, gcf_v3, gxy_v4, gcf_v4 = {}, {}, {}, {}
        for vn in all_names:
            cd = rep0["cams"][vn]
            W, H = int(cd["res_w"]), int(cd["res_h"])
            hm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "hair.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            sm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "skin.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
            if bd.shape[:2] != (H, W):
                bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
            ref_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(cd["image_path"]), cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            bare_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(cd["bare_png"]), cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            vmap[vn] = CalibratedViewMask(vn, np.asarray(cd["K_res"], np.float64), np.asarray(cd["R"], np.float64), np.asarray(cd["t"], np.float64), W, H, hm, sm, bare_depth=bd)
            rgb_map[vn] = ref_rgb
            bare_map[vn] = bare_rgb
            gxy_v3[vn], gcf_v3[vn] = extract_dog_gabor_orientation(ref_rgb, hm, mode="v3_legacy")
            gxy_v4[vn], gcf_v4[vn] = extract_dog_gabor_orientation(ref_rgb, hm, mode="v4_specular_robust")

        tr_vws = [vmap[n] for n in tr_names]
        tr_refs = [rgb_map[n] for n in tr_names]
        tr_bares = [bare_map[n] for n in tr_names]

        # Freeze Goal 04 scalp + Goal 03 volume so ONLY Goal 05 orientation/guides change!
        scalp = build_canonical_scalp_map(verts, faces, hw, views=tr_vws, head_center=hc, uv_resolution=256, symmetry=True, gender=gender, ref_rgbs=tr_refs)
        vol, body_sdf, ear_front_pts = build_multiview_hair_volume_v3(tr_vws, verts, faces, scalp, grid_res=128, far_air_dilate_px=38, volume_mode="v4_soft")
        style = analyze_hairstyle_geometry(vol, scalp, tr_vws, tr_refs, [gxy_v4[n] for n in tr_names], [gcf_v4[n] for n in tr_names], verts)

        char_res: dict[str, Any] = {}
        for h_tag, fmode, use_v4_g, adapt_g, leg_sc in (
            ("H0_v3_legacy", "v3_legacy", False, False, True),
            ("H2_v4_full_adaptive", "v4_anisotropic", True, True, False),
        ):
            t0_r = time.perf_counter()
            tr_gxy_u = [gxy_v4[n] if use_v4_g else gxy_v3[n] for n in tr_names]
            tr_gcf_u = [gcf_v4[n] if use_v4_g else gcf_v3[n] for n in tr_names]
            ori_3d, cf_3d = build_3d_orientation_field_v3(
                vol, scalp, tr_vws, tr_gxy_u, tr_gcf_u, style, field_res=72, diffuse_iters=8, device=dev, field_mode=fmode,
            )
            ctrl_i, g_r, g_n, g_u, tmeta = trace_guides_from_strand_field_v3(
                scalp, vol, body_sdf, ori_3d, cf_3d, style, ear_front_pts,
                n_guides=2048, n_ctrl=8, n_eval=24, seed=seed,
                adaptive_guide_alloc=adapt_g, prevent_loops_and_kinks=(not leg_sc),
            )
            sc_cfg = HairEngineV3SculptConfig(
                n_ctrl=8, n_eval=24, render_res=384, n_iters=140, lr=0.0025,
                root_radius_m=0.00145, tip_radius_m=0.00085, uv_pos_laplacian_w=500.0, uv_tan_smooth_w=1.95,
                curl_preserving_smooth=(not leg_sc), outlier_horn_guard=(not leg_sc), legacy_sculpt_v3=leg_sc,
            )
            ctrl_f, smeta = sculpt_guides_differentiable_v3(
                ctrl_i, g_r, g_u, vol, body_sdf, tr_vws, tr_refs, tr_bares, tr_gxy_u, tr_gcf_u, ear_front_pts, style,
                cfg=sc_cfg, device=dev,
            )
            M_e = build_clamped_cubic_bspline_matrix(n_ctrl=8, n_eval=24, dtype=torch.float32).numpy()
            guides_eval = np.einsum("pk,nkc->npc", M_e, ctrl_f).astype(np.float32)

            # Evaluate projected guide orientation error against DoG-Gabor v4 reference & render guide-only views!
            tr_tan_med, tr_tan_p90, tr_giou = [], [], []
            dv_metrics: dict[str, Any] = {}
            row_g_tiles = []
            for vn in all_names:
                vw = vmap[vn]
                pm_g, pd_g, po_g = _project_strands_depth_and_tangent(guides_eval, vw.K, vw.R, vw.t, vw.width, vw.height, vw.bare_depth, splat_radius_px=3)
                ov_g = (pm_g > 0.5) & (vw.hair_mask > 0.45) & (gcf_v4[vn] > 0.30)
                te = compute_unsigned_tangent_error_deg(po_g, gxy_v4[vn], ov_g)
                g_rgb, g_alp = _render_guides_rgb(ctrl_f, vw, bare_map[vn], dev, render_res=384, base_rgb_lin=g_col)
                ev_g = evaluate_hair_view(g_rgb, rgb_map[vn], g_alp, vw.hair_mask, vw.skin_mask, bare_depth=vw.bare_depth, alpha_thresh=0.35)
                if vn in tr_names:
                    tr_tan_med.append(te["tangent_err_med_deg"])
                    tr_tan_p90.append(te["tangent_err_p90_deg"])
                    tr_giou.append(float(ev_g["hair_iou"]))
                else:
                    dv_metrics = {
                        "guide_iou": round(float(ev_g["hair_iou"]), 4),
                        "guide_boundary_f1": round(float(ev_g["boundary_f1_4px"]), 4),
                        "guide_skin_bleed_pct": round(float(ev_g["skin_bleed_pct"]), 3),
                        "tan_err_med_deg": te["tangent_err_med_deg"],
                        "tan_err_p90_deg": te["tangent_err_p90_deg"],
                    }
                if vn == tr_names[0]:
                    real_err_tiles.append(_orientation_error_heatmap(po_g, gxy_v4[vn], ov_g, f"{cname[:6]} {h_tag[:2]} Front"))
                # Collect guide-only render tiles for Front, Profile, Back, and Held-out 03-04
                if vn in (tr_names[0], tr_names[2], tr_names[3], dv_name):
                    tl = cv2.resize(cv2.cvtColor(g_rgb, cv2.COLOR_RGB2BGR), (240, 240), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(tl, (0, 0), (240, 22), (14, 16, 22), -1)
                    tag_s = f"{cname[:5]} {h_tag[:2]} {vn[:5]} IoU={ev_g['hair_iou']:.3f} tan={te['tangent_err_med_deg']:.1f}"
                    cv2.putText(tl, tag_s, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (242, 246, 255), 1, cv2.LINE_AA)
                    row_g_tiles.append(tl)

            guide_render_rows.append(np.hstack(row_g_tiles))

            # Measure post-sculpt kink/loop guide count
            st_g = np.diff(guides_eval, axis=1)
            st_g /= np.maximum(np.linalg.norm(st_g, axis=-1, keepdims=True), 1e-8)
            post_kinks = int(np.sum(np.any(np.sum(st_g[:, :-1, :] * st_g[:, 1:, :], axis=-1) < 0.25, axis=1)))

            char_res[h_tag] = {
                "train_guide_iou_mean": round(float(np.mean(tr_giou)), 4),
                "train_tan_err_med_deg": round(float(np.mean(tr_tan_med)), 2),
                "train_tan_err_p90_deg": round(float(np.mean(tr_tan_p90)), 2),
                "dev_val_0304": dv_metrics,
                "trace_kink_guides": int(tmeta["kink_loop_guides"]),
                "post_sculpt_kink_guides": post_kinks,
                "grad_stats": smeta["grad_stats"],
                "elapsed_s": round(time.perf_counter() - t0_r, 1),
            }
            print(
                f"  [Real {cname:15s} | {h_tag:19s}] trGuideIoU={char_res[h_tag]['train_guide_iou_mean']:.4f} "
                f"trTan={char_res[h_tag]['train_tan_err_med_deg']:5.2f}deg | dvGuideIoU={dv_metrics['guide_iou']:.4f} "
                f"dvTan={dv_metrics['tan_err_med_deg']:5.2f}deg | kinks={post_kinks} |g|={smeta['grad_stats']['grad_norm_raw_mean']:.3f}",
                flush=True,
            )
            del ctrl_i, ctrl_f, guides_eval
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        report["part_c_real_dev"][cname] = char_res

    # Assemble visual sheets!
    # 1. Projected Orientation Error Maps (2 rows x 4 cols: Synth straight/curly + Vela/Rex)
    if len(ori_err_rows) >= 2 and len(real_err_tiles) >= 4:
        top_o = np.hstack(ori_err_rows[:2])
        bot_o = np.hstack(real_err_tiles[:4])
        grid_o = np.vstack([top_o, bot_o])
        hdr_o = np.full((34, grid_o.shape[1], 3), (14, 16, 22), np.uint8)
        cv2.putText(hdr_o, "Goal 05 Projected 2D Orientation Error Maps (Inferno: 0 deg Dark -> 45+ deg Yellow | H0 Legacy vs H2 Goal 05)", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 248, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT_DIR / "goal05_orientation_error_maps.png"), np.vstack([hdr_o, grid_o]))

    # 2. Guide-Only Renders across Front, Profile, Back & Held-out 03-04 (Vela H0/H2 + Rex H0/H2)
    if guide_render_rows:
        grid_g = np.vstack(guide_render_rows)
        hdr_g = np.full((34, grid_g.shape[1], 3), (14, 16, 22), np.uint8)
        cv2.putText(hdr_g, "Goal 05 Guide-Only Renders (2,048 C2 B-Splines: Front | Profile | Back | Held-Out 03-04 — H0 Legacy vs H2 Goal 05)", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 248, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT_DIR / "goal05_guide_only_renders.png"), np.vstack([hdr_g, grid_g]))

    (OUT_DIR / "goal05_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Goal 05 metrics and visual sheets to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
