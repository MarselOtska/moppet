"""Goal 03 — Controlled Sparse-View Volume, Visibility, Azimuthal Corner Carving & Narrow-Band SDF Ablation (MIT).

Compares 3 hypotheses on BOTH synthetic ground-truth multi-style volumes AND real dev characters (Vela & Rex):
  - H0 (`v3_legacy`): baseline binary 128^3 visual hull + hard binary skin veto
  - H1 (`v4_soft_no_carve`): soft confidence-weighted occupancy + depth-ordered soft skin veto + narrow-band SDF
  - H2 (`v4_soft`): H1 + limb-confidence periodic azimuthal radial-envelope carving + 3D occluded-quadrant uncertainty

Outputs:
  - `benchmarks/hair/diagnostics/goal03/goal03_ablation_metrics.json`
  - `benchmarks/hair/diagnostics/goal03/goal03_slices_vela.png`
  - `benchmarks/hair/diagnostics/goal03/goal03_slices_thorbo.png`
  - `benchmarks/hair/diagnostics/goal03/goal03_synthetic_depth_sheet.png`
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.canonical_scalp import CalibratedViewMask, CanonicalScalpMap
from moppet.hair.eval_metrics import evaluate_hair_view, project_opencv_exact
from moppet.hair.hair_engine_v3 import build_multiview_hair_volume_v3

REF_MOPPET = REPO_ROOT.parent / "moppet"
OUT_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal03"


def _load_scalp(p: Path) -> CanonicalScalpMap:
    sd = np.load(p, allow_pickle=True)
    uv_g = sd["uv_occupancy_grid"]
    return CanonicalScalpMap(
        head_center=sd["head_center"],
        scalp_verts_world=sd["scalp_verts_world"],
        scalp_normals_world=sd["scalp_normals_world"],
        scalp_uv=sd["scalp_uv"],
        scalp_prob=sd["scalp_prob"],
        scalp_faces=sd["scalp_faces"],
        scalp_tri_weights=sd["scalp_tri_weights"],
        full_vert_is_scalp=sd["full_vert_is_scalp"],
        full_face_is_scalp=sd["full_face_is_scalp"],
        uv_occupancy_grid=uv_g,
        uv_resolution=int(uv_g.shape[0]),
        scalp_surface_area_cm2=float(sd["scalp_surface_area_cm2"]) if "scalp_surface_area_cm2" in sd else 656.4,
        hairline_z_front=float(sd["hairline_z_front"]) if "hairline_z_front" in sd else float(sd["scalp_verts_world"][:, 2].min()),
        ear_pinna_mask=sd["ear_pinna_mask"],
        hairline_feather=sd["hairline_feather"] if "hairline_feather" in sd else np.ones(len(sd["scalp_verts_world"]), np.float32),
        gender=str(sd["gender"]) if "gender" in sd else "female",
    )


def _raycast_volume_view(
    occ_3d: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    W: int,
    H: int,
    bare_depth: np.ndarray | None = None,
    *,
    render_res: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized GPU/CPU raymarch returning exact visible hair silhouette mask & visible surface depth (m)."""
    sc_x = float(render_res) / float(W)
    sc_y = float(render_res) / float(H)
    Hr, Wr = render_res, render_res
    Kr = K.copy().astype(np.float64)
    Kr[0, :] *= sc_x
    Kr[1, :] *= sc_y

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vol_t = torch.from_numpy(np.transpose(occ_3d.astype(np.float32), (2, 1, 0)).copy()).to(dev).unsqueeze(0).unsqueeze(0)
    bmin_t = torch.as_tensor(bbox_min, device=dev, dtype=torch.float32)
    bmax_t = torch.as_tensor(bbox_max, device=dev, dtype=torch.float32)
    span_t = (bmax_t - bmin_t).clamp(min=1e-6)

    yy, xx = torch.meshgrid(torch.arange(Hr, device=dev, dtype=torch.float32), torch.arange(Wr, device=dev, dtype=torch.float32), indexing="ij")
    dirs_cam = torch.stack([(xx - float(Kr[0, 2])) / float(Kr[0, 0]), (yy - float(Kr[1, 2])) / float(Kr[1, 1]), torch.ones_like(xx)], dim=-1)
    R_t = torch.as_tensor(R, device=dev, dtype=torch.float32)
    t_t = torch.as_tensor(t, device=dev, dtype=torch.float32)
    cam_pos = -(R_t.T @ t_t)
    dirs_w = dirs_cam @ R_t  # world directions corresponding to z_cam = 1 step

    # March camera Z from min to max bbox depth in 140 steps (~3mm spacing)
    corners = np.array([[b0, b1, b2] for b0 in (bbox_min[0], bbox_max[0]) for b1 in (bbox_min[1], bbox_max[1]) for b2 in (bbox_min[2], bbox_max[2])])
    z_c_b = (corners @ R.T + t[None, :])[:, 2]
    z_lo = max(0.10, float(z_c_b.min()) - 0.02)
    z_hi = float(z_c_b.max()) + 0.02
    zs = torch.linspace(z_lo, z_hi, 140, device=dev, dtype=torch.float32)

    hit_depth = torch.full((Hr, Wr), 10.0, device=dev, dtype=torch.float32)
    if bare_depth is not None:
        bd_r = cv2.resize(bare_depth.astype(np.float32), (Wr, Hr), interpolation=cv2.INTER_NEAREST)
        bd_t = torch.from_numpy(bd_r).to(dev)
    else:
        bd_t = torch.full((Hr, Wr), 10.0, device=dev, dtype=torch.float32)

    for zk in zs:
        p_w = cam_pos.view(1, 1, 3) + zk * dirs_w  # (Hr, Wr, 3)
        rel = (p_w - bmin_t.view(1, 1, 3)) / span_t.view(1, 1, 3)
        inb = (rel >= 0.0).all(dim=-1) & (rel <= 1.0).all(dim=-1)
        g = (rel * 2.0 - 1.0).clamp(-1.0, 1.0).view(1, 1, Hr, Wr, 3)
        val = torch.nn.functional.grid_sample(vol_t, g, mode="bilinear", padding_mode="zeros", align_corners=True).view(Hr, Wr)
        occ_hit = inb & (val >= 0.45) & (zk <= bd_t + 0.004) & (hit_depth > 9.0)
        hit_depth = torch.where(occ_hit, zk, hit_depth)

    depth_np = hit_depth.cpu().numpy()
    mask_np = (depth_np < 9.0).astype(np.float32)
    if (Hr, Wr) != (H, W):
        mask_np = cv2.resize(mask_np, (W, H), interpolation=cv2.INTER_LINEAR)
        depth_np = cv2.resize(depth_np, (W, H), interpolation=cv2.INTER_NEAREST)
    return mask_np, depth_np


def _make_orbit_camera(hc: np.ndarray, yaw_deg: float, dist: float = 0.88, W: int = 512, H: int = 512, f_px: float = 980.0):
    az = math.radians(yaw_deg)
    c_pos = hc + dist * np.array([math.sin(az), -math.cos(az), 0.02], dtype=np.float64)
    tgt = hc + np.array([0.0, 0.0, -0.02], dtype=np.float64)
    fwd = tgt - c_pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ c_pos
    K = np.array([[f_px, 0.0, W * 0.5], [0.0, f_px, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, R, t


def _build_synthetic_gt_hair(
    style_name: str,
    scalp: CanonicalScalpMap,
    body_sdf: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> np.ndarray:
    """Create exact analytic 3D synthetic ground-truth hair volume around Vela's real bare head mesh."""
    R = body_sdf.shape[0]
    xs = np.linspace(bbox_min[0], bbox_max[0], R, dtype=np.float32)
    ys = np.linspace(bbox_min[1], bbox_max[1], R, dtype=np.float32)
    zs = np.linspace(bbox_min[2], bbox_max[2], R, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    hc = scalp.head_center.astype(np.float32)
    dx, dy, dz = gx - hc[0], gy - hc[1], gz - hc[2]
    phi = np.arctan2(dy, dx)
    r_xy = np.hypot(dx, dy)

    if style_name == "synth_draped_bob":
        # Smooth organic draped bob: thicker on sides/back, tucked behind ear, clean overhang above neck, open face!
        t_thick = 0.026 + 0.012 * np.clip((dy + 0.03) / 0.10, 0.0, 1.0) + 0.006 * np.sin(3.0 * phi)
        in_shell = (body_sdf > 0.001) & (body_sdf <= t_thick)
        # Hanging lower bob curtain (negative space behind jaw/neck preserved!)
        curtain_r = 0.095 + 0.014 * np.cos(2.0 * phi)
        in_curtain = (gz >= hc[2] - 0.145) & (gz <= hc[2] + 0.02) & (body_sdf > 0.003) & (r_xy <= curtain_r) & (r_xy >= 0.058) & (dy > -0.045)
        open_face = (dy < -0.025) & (gz < hc[2] + 0.055) & (np.abs(dx) < 0.068)
        gt = (in_shell | in_curtain) & (~open_face) & (gz >= hc[2] - 0.145)
    elif style_name == "synth_asymmetric_wave":
        # Deliberately asymmetric side-swept wave (left +X is 2.2cm fuller than right -X!)
        asym = 0.022 * np.clip((dx + 0.02) / 0.10, 0.0, 1.0)
        t_thick = 0.022 + asym + 0.007 * np.sin(5.0 * dz * 12.0 + phi)
        in_shell = (body_sdf > 0.001) & (body_sdf <= t_thick)
        open_face = (dy < -0.020) & (gz < hc[2] + 0.052) & (np.abs(dx) < 0.064)
        gt = in_shell & (~open_face) & (gz >= hc[2] - 0.130)
    else:  # synth_spiky_short
        # Short spiky crown with distinct outward tufts and tapered nape
        tufts = 0.012 * np.maximum(0.0, np.sin(6.0 * phi) * np.cos(5.0 * dz * 18.0))
        t_thick = 0.016 + 0.022 * np.clip((dz + 0.01) / 0.10, 0.0, 1.0) + tufts
        in_shell = (body_sdf > 0.001) & (body_sdf <= t_thick)
        open_face = (dy < -0.015) & (gz < hc[2] + 0.058) & (np.abs(dx) < 0.072)
        gt = in_shell & (~open_face) & (gz >= hc[2] - 0.055)
    return gt & (body_sdf > 0.001)


def _cross_section_radial_errors(pred_occ: np.ndarray, gt_occ: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, hc: np.ndarray) -> dict[str, float]:
    """Quantify radial extent error (mm) across 4 anatomical cross sections: crown, temples, occiput, nape."""
    R = pred_occ.shape[0]
    xs = np.linspace(bmin[0], bmax[0], R)
    ys = np.linspace(bmin[1], bmax[1], R)
    zs = np.linspace(bmin[2], bmax[2], R)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    r_cyl = np.hypot(gx - hc[0], gy - hc[1])
    phi = np.arctan2(gy - hc[1], gx - hc[0])

    regions = {
        "crown_mm": (gz >= hc[2] + 0.055) & (gz <= hc[2] + 0.12),
        "temples_mm": (gz >= hc[2] - 0.01) & (gz <= hc[2] + 0.045) & (np.abs(gy - hc[1]) < 0.05),
        "occiput_mm": (gz >= hc[2] - 0.03) & (gz <= hc[2] + 0.04) & (gy > hc[1] + 0.02),
        "nape_mm": (gz >= hc[2] - 0.12) & (gz <= hc[2] - 0.035) & (gy > hc[1] + 0.01),
    }
    out = {}
    for rname, rmask in regions.items():
        errs = []
        for bi in range(24):
            a0 = -math.pi + bi * (2.0 * math.pi / 24.0)
            a1 = a0 + (2.0 * math.pi / 24.0)
            bm = rmask & (phi >= a0) & (phi < a1)
            gp = gt_occ & bm
            pp = pred_occ & bm
            if int(gp.sum()) >= 3 and int(pp.sum()) >= 3:
                errs.append(abs(float(np.percentile(r_cyl[pp], 95.0)) - float(np.percentile(r_cyl[gp], 95.0))) * 1000.0)
        out[rname] = round(float(np.median(errs)) if errs else 0.0, 2)
    return out


def _render_volume_slice_sheet(
    title: str,
    vols: dict[str, Any],
    body_sdf: np.ndarray,
    hc: np.ndarray,
    out_path: Path,
) -> None:
    """Render Axial (Crown, Ear/Temples, Nape) & Sagittal cross-section slices + 3D uncertainty map."""
    v0 = vols["H0_v3_legacy"]
    R = v0.grid_res
    bmin, bmax = v0.bbox_min, v0.bbox_max
    iz_crown = int(np.clip((hc[2] + 0.065 - bmin[2]) / (bmax[2] - bmin[2]) * (R - 1), 0, R - 1))
    iz_ear = int(np.clip((hc[2] - 0.005 - bmin[2]) / (bmax[2] - bmin[2]) * (R - 1), 0, R - 1))
    iz_nape = int(np.clip((hc[2] - 0.075 - bmin[2]) / (bmax[2] - bmin[2]) * (R - 1), 0, R - 1))
    ix_mid = int(np.clip((hc[0] - bmin[0]) / (bmax[0] - bmin[0]) * (R - 1), 0, R - 1))

    S = 240
    rows = []
    for tag, vol in vols.items():
        row_t = []
        slices = [
            (f"{tag}: Axial Crown", vol.occ_hair_only[:, :, iz_crown], body_sdf[:, :, iz_crown] < 0, vol.uncertainty_3d[:, :, iz_crown] if vol.uncertainty_3d is not None else None),
            (f"Axial Ear/Temples", vol.occ_hair_only[:, :, iz_ear], body_sdf[:, :, iz_ear] < 0, vol.uncertainty_3d[:, :, iz_ear] if vol.uncertainty_3d is not None else None),
            (f"Axial Lower Jaw/Nape", vol.occ_hair_only[:, :, iz_nape], body_sdf[:, :, iz_nape] < 0, vol.uncertainty_3d[:, :, iz_nape] if vol.uncertainty_3d is not None else None),
            (f"Sagittal Midline", vol.occ_hair_only[ix_mid, :, :].T[::-1], (body_sdf[ix_mid, :, :] < 0).T[::-1], (vol.uncertainty_3d[ix_mid, :, :].T[::-1] if vol.uncertainty_3d is not None else None)),
        ]
        for lbl, occ_s, body_s, unc_s in slices:
            canvas = np.full((occ_s.shape[0], occ_s.shape[1], 3), (22, 24, 30), np.uint8)
            canvas[body_s] = (170, 120, 80)  # Blue-grey head core
            if unc_s is not None:
                # Tint hair volume from green (certain) to amber-red (occluded quadrant uncertainty!)
                u_c = np.clip(unc_s, 0.0, 1.0)
                h_col = np.stack([
                    (40 + 40 * (1.0 - u_c)).astype(np.uint8),
                    (220 * (1.0 - 0.55 * u_c)).astype(np.uint8),
                    (60 + 195 * u_c).astype(np.uint8),
                ], axis=-1)
                canvas[occ_s] = h_col[occ_s]
            else:
                canvas[occ_s] = (70, 215, 90)
            tl = cv2.resize(canvas, (S, S), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(tl, (0, 0), (S, 22), (14, 16, 22), -1)
            cv2.putText(tl, lbl, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (240, 246, 255), 1, cv2.LINE_AA)
            row_t.append(tl)
        rows.append(np.hstack(row_t))

    grid = np.vstack(rows)
    hdr = np.full((36, grid.shape[1], 3), (14, 16, 22), np.uint8)
    cv2.putText(hdr, f"{title} (Blue=Head, Green=Observed Hair, Orange/Red=Uncertain Occluded Quadrant)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 248, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([hdr, grid]))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"synthetic": {}, "real_dev": {}}

    # Load Vela bare head for synthetic GT experiments
    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    rep_v = json.loads((base_v2 / "step0_report.json").read_text(encoding="utf-8"))
    scalp_v = _load_scalp(base_v2 / "canonical_scalp.npz")
    ff_v = np.load(base_v2 / "face_fitted_ear_aligned.npz")
    verts_v = ff_v["verts"].astype(np.float32)
    faces_v = ff_v["faces"].astype(np.int32)
    hc_v = np.asarray(rep_v["head_center"], dtype=np.float32)

    # Compute bare-body SDF once on Vela head for exact synthetic ground truth construction
    dummy_cam_K, dummy_cam_R, dummy_cam_t = _make_orbit_camera(hc_v, 0.0)
    dummy_vw = CalibratedViewMask("init", dummy_cam_K, dummy_cam_R, dummy_cam_t, 512, 512, np.ones((512, 512), np.float32), np.zeros((512, 512), np.float32))
    v_init, body_sdf_syn, _ = build_multiview_hair_volume_v3([dummy_vw], verts_v, faces_v, scalp_v, grid_res=128, volume_mode="v3_legacy")
    bmin_s, bmax_s = v_init.bbox_min, v_init.bbox_max
    body_occ_s = body_sdf_syn < 0.0

    # 1. Synthetic Ground-Truth Multi-Style Benchmark (4 sparse train views -> 4 unseen held-out views!)
    train_yaws = [0.0, 45.0, 90.0, 180.0]
    heldout_yaws = [135.0, 225.0, 270.0, 315.0]
    depth_sheet_rows = []

    for sname in ("synth_draped_bob", "synth_asymmetric_wave", "synth_spiky_short"):
        gt_occ = _build_synthetic_gt_hair(sname, scalp_v, body_sdf_syn, bmin_s, bmax_s)
        train_views = []
        heldout_gt = []
        for ylist, target_list in ((train_yaws, train_views), (heldout_yaws, heldout_gt)):
            for yaw in ylist:
                K, R, t = _make_orbit_camera(hc_v, yaw, dist=0.88, W=256, H=256, f_px=490.0)
                _, bd = _raycast_volume_view(body_occ_s, bmin_s, bmax_s, K, R, t, 256, 256, None, render_res=256)
                hm, hd_gt = _raycast_volume_view(gt_occ, bmin_s, bmax_s, K, R, t, 256, 256, bd, render_res=256)
                sm = ((bd < 9.0) & (hm < 0.5)).astype(np.float32)
                vm = CalibratedViewMask(f"yaw_{int(yaw)}", K, R, t, 256, 256, hm, sm, bare_depth=bd)
                if target_list is train_views:
                    train_views.append(vm)
                else:
                    heldout_gt.append((vm, hd_gt))

        style_res: dict[str, Any] = {}
        row_panels = []
        for h_tag, vmode, carve, nb, tam, bsdf_env in (
            ("H0_v3_legacy", "v3_legacy", False, False, 0.0, False),
            ("H1_v4_soft_no_carve", "v4_soft", False, True, 0.0, False),
            ("H2_v4_cyl_carve", "v4_soft", True, True, 0.0, False),
            ("H3_v4_tight_air_bodysdf", "v4_soft", True, True, 0.014, True),
        ):
            t0 = time.perf_counter()
            vol, _, _ = build_multiview_hair_volume_v3(
                train_views, verts_v, faces_v, scalp_v, grid_res=128, far_air_dilate_px=24,
                volume_mode=vmode, carve_azimuthal_corners=carve, narrow_band_refine=nb,
                tight_air_margin_m=tam, use_body_sdf_envelope=bsdf_env,
            )
            dt_s = round(time.perf_counter() - t0, 2)
            inter3d = int((vol.occ_hair_only & gt_occ).sum())
            union3d = int((vol.occ_hair_only | gt_occ).sum())
            iou3d = round(float(inter3d) / float(max(union3d, 1)), 4)

            ho_ious, ho_sbs, depth_errs_mm = [], [], []
            vis_err_img = None
            for idx_ho, (vm_ho, hd_gt) in enumerate(heldout_gt):
                pm, pd = _raycast_volume_view(vol.occ_hair_only, vol.bbox_min, vol.bbox_max, vm_ho.K, vm_ho.R, vm_ho.t, 256, 256, vm_ho.bare_depth, render_res=256)
                pb, hb = pm > 0.5, vm_ho.hair_mask > 0.5
                ho_ious.append(float((pb & hb).sum()) / float(max((pb | hb).sum(), 1)))
                sb = vm_ho.skin_mask > 0.5
                ho_sbs.append(float((pb & sb).sum()) / float(max(int(sb.sum()), 1)) * 100.0)
                ov = pb & hb & (pd < 9.0) & (hd_gt < 9.0)
                if np.any(ov):
                    d_mm = np.abs(pd[ov] - hd_gt[ov]) * 1000.0
                    depth_errs_mm.append(d_mm)
                if idx_ho == 0:  # 135-deg rear 3/4 held-out diagnostic panel!
                    err_map = np.zeros((256, 256, 3), np.uint8)
                    err_map[pb & hb] = (60, 200, 80)
                    err_map[(~pb) & hb] = (230, 120, 40)
                    err_map[pb & (~hb)] = (40, 140, 255)
                    err_map[pb & sb] = (255, 0, 255)
                    cv2.rectangle(err_map, (0, 0), (256, 24), (16, 18, 24), -1)
                    d_med_0 = float(np.median(np.abs(pd[ov] - hd_gt[ov]) * 1000.0)) if np.any(ov) else 99.0
                    cv2.putText(err_map, f"{sname[6:14]} {h_tag[:2]} 135d IoU={ho_ious[-1]:.3f} d={d_med_0:.1f}mm", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (245, 248, 255), 1, cv2.LINE_AA)
                    vis_err_img = err_map

            all_d = np.concatenate(depth_errs_mm) if depth_errs_mm else np.array([99.0])
            xsec = _cross_section_radial_errors(vol.occ_hair_only, gt_occ, vol.bbox_min, vol.bbox_max, hc_v)
            style_res[h_tag] = {
                "time_s": dt_s,
                "iou_3d": iou3d,
                "heldout_iou_mean": round(float(np.mean(ho_ious)), 4),
                "heldout_iou_worst": round(float(np.min(ho_ious)), 4),
                "heldout_skin_bleed_mean_pct": round(float(np.mean(ho_sbs)), 3),
                "heldout_depth_med_mm": round(float(np.median(all_d)), 2),
                "heldout_depth_p95_mm": round(float(np.percentile(all_d, 95.0)), 2),
                "cross_sections": xsec,
            }
            if vis_err_img is not None:
                row_panels.append(vis_err_img)
        report["synthetic"][sname] = style_res
        depth_sheet_rows.append(np.hstack(row_panels))

    cv2.imwrite(str(OUT_DIR / "goal03_synthetic_depth_sheet.png"), np.vstack(depth_sheet_rows))

    # 2. Real Dev Characters (Vela Iter 5 4-view + Thorbo Iter 2 4-view) Volume Projections + Slice Sheets!
    real_cases = [
        ("vela_iter5_4v", base_v2, base_v2 / "canonical_scalp.npz", base_v2 / "face_fitted_ear_aligned.npz",
         ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"], "03-04-3-quartes-back-head"),
        ("thorbo_iter2_4v", REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base", None, None,
         ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"], "03-04-head-3quarter-back"),
    ]
    for cname, bdir, sp_ov, ff_ov, tr_names, dv_name in real_cases:
        rep0 = json.loads((bdir / "step0_report.json").read_text(encoding="utf-8"))
        scalp = _load_scalp(sp_ov if sp_ov is not None else Path(rep0["canonical_scalp_npz"]))
        ff = np.load(ff_ov if ff_ov is not None else Path(rep0["face_fitted_npz"]))
        verts = ff["verts"].astype(np.float32)
        faces = ff["faces"].astype(np.int32)
        hc = np.asarray(rep0["head_center"], dtype=np.float32)

        vmap: dict[str, CalibratedViewMask] = {}
        for vn in tr_names + [dv_name]:
            cd = rep0["cams"][vn]
            W, H = int(cd["res_w"]), int(cd["res_h"])
            hm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "hair.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            sm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "skin.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
            if bd.shape[:2] != (H, W):
                bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
            vmap[vn] = CalibratedViewMask(vn, np.asarray(cd["K_res"], np.float64), np.asarray(cd["R"], np.float64), np.asarray(cd["t"], np.float64), W, H, hm, sm, bare_depth=bd)

        tr_vws = [vmap[n] for n in tr_names]
        dv_vw = vmap[dv_name]
        vols_c = {}
        res_c = {}
        body_sdf_c = None
        for h_tag, vmode, carve, nb, tam, bsdf_env in (
            ("H0_v3_legacy", "v3_legacy", False, False, 0.0, False),
            ("H1_v4_soft_no_carve", "v4_soft", False, True, 0.0, False),
            ("H2_v4_cyl_carve", "v4_soft", True, True, 0.0, False),
            ("H3_v4_tight_air_bodysdf", "v4_soft", True, True, 0.014, True),
        ):
            vol, bsdf, _ = build_multiview_hair_volume_v3(
                tr_vws, verts, faces, scalp, grid_res=128, far_air_dilate_px=38,
                volume_mode=vmode, carve_azimuthal_corners=carve, narrow_band_refine=nb,
                tight_air_margin_m=tam, use_body_sdf_envelope=bsdf_env,
            )
            body_sdf_c = bsdf
            vols_c[h_tag] = vol
            # Evaluate volume projection on train views & dev-val 03-04
            tr_ious = []
            for tv in tr_vws:
                pm, _ = _raycast_volume_view(vol.occ_hair_only, vol.bbox_min, vol.bbox_max, tv.K, tv.R, tv.t, tv.width, tv.height, tv.bare_depth, render_res=256)
                pb, hb = pm > 0.5, tv.hair_mask > 0.5
                tr_ious.append(float((pb & hb).sum()) / float(max((pb | hb).sum(), 1)))
            pm_dv, _ = _raycast_volume_view(vol.occ_hair_only, vol.bbox_min, vol.bbox_max, dv_vw.K, dv_vw.R, dv_vw.t, dv_vw.width, dv_vw.height, dv_vw.bare_depth, render_res=256)
            pb_dv, hb_dv = pm_dv > 0.5, dv_vw.hair_mask > 0.5
            sb_dv = (dv_vw.skin_mask > 0.5) & (~hb_dv)
            dv_iou = float((pb_dv & hb_dv).sum()) / float(max((pb_dv | hb_dv).sum(), 1))
            dv_sb = float((pb_dv & sb_dv).sum()) / float(max(int(sb_dv.sum()), 1)) * 100.0
            res_c[h_tag] = {
                "occ_voxels": int(vol.occ_hair_only.sum()),
                "train_vol_iou_mean": round(float(np.mean(tr_ious)), 4),
                "train_vol_iou_worst": round(float(np.min(tr_ious)), 4),
                "dev_val_0304_vol_iou": round(dv_iou, 4),
                "dev_val_0304_vol_skin_bleed_pct": round(dv_sb, 2),
                "mean_uncertainty_3d": round(float(vol.uncertainty_3d[vol.occ_hair_only].mean()), 4) if vol.uncertainty_3d is not None else None,
            }
        report["real_dev"][cname] = res_c
        _render_volume_slice_sheet(f"Goal 03 Volume Slices — {cname}", vols_c, body_sdf_c, hc, OUT_DIR / f"goal03_slices_{cname}.png")

    (OUT_DIR / "goal03_ablation_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
