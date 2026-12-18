"""Goal 00 — Clean-Checkout Baseline Audit, Reproduction & Profiling Harness (MIT).

Reproduces the four baseline Moppet Hair Engine v3 runs using strictly the current
`agy-crybaby` worktree source (`src/moppet/` and `blender/render_studio_hair_cycles.py`)
and read-only baseline inputs from `../moppet/out/`, writing all outputs cleanly into
`agy-crybaby/benchmarks/hair/runs/baseline_<run>/` and compiling:
  - `benchmarks/hair/baseline/environment.json`
  - `benchmarks/hair/baseline/manifest.json`
  - `benchmarks/hair/baseline/metrics.csv`
  - `benchmarks/hair/baseline/commands.txt`
  - `benchmarks/hair/baseline/<run>_proof_sheet.png`
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import moppet
from moppet.core.paths import find_blender
from moppet.hair.admm_cosserat_rod import (
    calibrate_cosserat_config_for_hairstyle,
    measure_motion_realism_metrics,
    simulate_admm_cosserat_guides_torch,
)
from moppet.hair.bspline_backbone import build_clamped_cubic_bspline_matrix, evaluate_bspline_strands
from moppet.hair.canonical_scalp import (
    CalibratedViewMask,
    CanonicalScalpMap,
    build_under_scalp_root_cap_mesh,
    carve_superellipse_acceptance_volume,
    compute_vertex_normals,
    cranial_points_to_canonical_uv,
)
from moppet.hair.facial_hair import generate_3d_beard_strands_from_refs
from moppet.hair.gaussian_hair import (
    GaussianHairLightRig,
    compute_gaussian_hair_scattering,
    compute_hair_transmittance_multi_light,
    compute_ssim_loss,
    export_gaussian_hair_ply,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
)
from moppet.hair.hair_engine_v3 import (
    HairEngineV3SculptConfig,
    analyze_hairstyle_geometry,
    bake_multiview_strand_albedo_v3,
    build_3d_orientation_field_v3,
    build_multiview_hair_volume_v3,
    expand_4layer_salon_strands_v3,
    extract_dog_gabor_orientation,
    sculpt_guides_differentiable_v3,
    trace_guides_from_strand_field_v3,
)
from moppet.hair.hair_mesh import project_strands_to_acceptance_volume_torch
from moppet.hair.hybrid_coupling import (
    AmortizedHairTransmittanceCache,
    build_transverse_neighbor_rest_graph,
    compute_transverse_lock_strain_torch,
    expand_cbhair_guides_to_strands_torch,
    project_bishop_coupled_gaussians,
    save_unified_cbhair_v2,
    strands_to_bishop_coupled_gaussians,
)
from moppet.hair.motion_v2 import synthesize_8regime_locomotion_clip
from moppet.hair.scalp_rectified_flow import export_ue_groom_alembic
from moppet.rig.collision_shapes import CapsuleCollider

# Read-only source workspace holding frozen historical base heads / reference packs
REF_MOPPET = REPO_ROOT.parent / "moppet"
BENCH_ROOT = REPO_ROOT / "benchmarks" / "hair"
BASELINE_DIR = BENCH_ROOT / "baseline"
RUNS_DIR = BENCH_ROOT / "runs"

BLENDER = find_blender()
if BLENDER is None:
    raise RuntimeError("Blender executable not found via moppet.core.paths.find_blender()")

BLENDER_HAIR_SCRIPT = REPO_ROOT / "blender" / "render_studio_hair_cycles.py"
BLENDER_BARE_SCRIPT = REPO_ROOT / "blender" / "render_studio_bare_cams.py"

# Reported baseline values from prompt/brief for transparent reproduced-vs-reported comparison
REPORTED_BASELINES: dict[str, dict[str, dict[str, Any]]] = {
    "vela_iter5": {
        "cycles": {"train_iou": 0.840, "dev_val_iou": 0.767, "skin_bleed_pct": 0.88, "hair_dE_palette": 4.45, "psnr_hair": 17.07},
        "gaussian": {"train_iou": 0.884, "dev_val_iou": 0.740, "skin_bleed_pct": 1.19, "hair_dE_palette": 0.64, "psnr_hair": 24.73},
        "bishop": {"train_iou": 0.882, "dev_val_iou": 0.747, "skin_bleed_pct": 1.07, "hair_dE_palette": 0.74, "psnr_hair": 23.46},
    },
    "thorbo_iter2": {
        "cycles": {"train_iou": 0.882, "dev_val_iou": 0.807, "skin_bleed_pct": 0.18, "hair_dE_palette": 3.84, "psnr_hair": 19.00},
        "gaussian": {"train_iou": 0.940, "dev_val_iou": 0.776, "skin_bleed_pct": 0.48, "hair_dE_palette": 0.82, "psnr_hair": 25.48},
        "bishop": {"train_iou": 0.935, "dev_val_iou": 0.782, "skin_bleed_pct": 0.39, "hair_dE_palette": 0.83, "psnr_hair": 23.48},
    },
    "thorbo_v5_hair_beard": {
        "cycles": {"train_iou": 0.877, "dev_val_iou": 0.752, "skin_bleed_pct": 0.40, "hair_dE_palette": 12.30, "psnr_full": 20.22},
        "gaussian": {"train_iou": 0.9337, "dev_val_iou": 0.741, "skin_bleed_pct": 0.67, "hair_dE_palette": 0.98},
        "bishop": {},
    },
    "vela_iter7_gpt26": {
        "cycles": {"train_iou": 0.8301, "dev_val_iou": None, "skin_bleed_pct": 3.033, "hair_dE_palette": 7.868, "psnr_hair": 16.553},
        "gaussian": {"train_iou": 0.8703, "dev_val_iou": None, "skin_bleed_pct": 3.093, "hair_dE_palette": 0.663, "psnr_hair": 24.937},
        "bishop": {"train_iou": 0.8671, "dev_val_iou": None, "skin_bleed_pct": 2.905, "hair_dE_palette": 0.830, "psnr_hair": 23.887},
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def set_deterministic(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0.0, 1.0), 2.2)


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


def _run_blender_cycles(cfg: dict[str, Any], work_dir: Path, timeout_s: int = 600) -> dict[str, Any]:
    in_j = work_dir / f"_{cfg['prefix']}_in.json"
    out_j = work_dir / f"_{cfg['prefix']}_out.json"
    in_j.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    proc = subprocess.run(
        [str(BLENDER), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(BLENDER_HAIR_SCRIPT), "--", str(in_j), str(out_j)],
        capture_output=True, text=True, timeout=timeout_s,
    )
    if proc.returncode != 0:
        print(proc.stdout[-1500:], flush=True)
        print(proc.stderr[-1500:], flush=True)
        raise RuntimeError(f"Blender Cycles failed (rc={proc.returncode})")
    return json.loads(out_j.read_text(encoding="utf-8")) if out_j.exists() else {}


def _eval_view_legacy(
    pred_rgb_u8: np.ndarray,
    ref_rgb_u8: np.ndarray,
    pred_alpha_f32: np.ndarray,
    hm: np.ndarray,
    sm: np.ndarray,
    fg: np.ndarray,
    bd: np.ndarray,
) -> dict[str, Any]:
    """Exact legacy baseline evaluator PLUS raw numerator/denominator counts for audit reconciliation."""
    H, W = hm.shape[:2]
    pr = cv2.resize(pred_rgb_u8, (W, H), interpolation=cv2.INTER_AREA) if pred_rgb_u8.shape[:2] != (H, W) else pred_rgb_u8
    pa = cv2.resize(pred_alpha_f32, (W, H), interpolation=cv2.INTER_AREA) if pred_alpha_f32.shape[:2] != (H, W) else pred_alpha_f32

    pb = pa > 0.35
    hb = hm > 0.50
    sb = sm > 0.50
    bare_fg = bd < 8.5
    pred_fg = bare_fg | pb
    ref_fg = (fg > 0.50) | hb

    hair_inter = int((pb & hb).sum())
    hair_union = int((pb | hb).sum())
    fg_inter = int((pred_fg & ref_fg).sum())
    fg_union = int((pred_fg | ref_fg).sum())
    skin_fp = int((pb & sb).sum())
    skin_den = int(sb.sum())
    nonhair_fp = int((pb & (~hb)).sum())
    hair_gt_px = int(hb.sum())

    hair_iou = float(hair_inter) / float(max(hair_union, 1))
    fg_iou = float(fg_inter) / float(max(fg_union, 1))
    skin_bleed = float(skin_fp) / float(max(skin_den, 1)) * 100.0
    nonhair_bleed = float(nonhair_fp) / float(max(hair_gt_px, 1)) * 100.0

    ov = pb & hb
    lab_p = cv2.cvtColor(pr, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(ref_rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    cie_p = np.stack([lab_p[..., 0] * (100.0 / 255.0), lab_p[..., 1] - 128.0, lab_p[..., 2] - 128.0], axis=-1)
    cie_r = np.stack([lab_r[..., 0] * (100.0 / 255.0), lab_r[..., 1] - 128.0, lab_r[..., 2] - 128.0], axis=-1)
    if int(ov.sum()) > 100:
        dE_pal = float(np.linalg.norm(np.median(cie_p[ov], axis=0) - np.median(cie_r[ov], axis=0)))
        dE_pix = float(np.median(np.linalg.norm(cie_p[ov] - cie_r[ov], axis=-1)))
        mse_h = float(np.mean(((pr[ov].astype(np.float32) - ref_rgb_u8[ov].astype(np.float32)) / 255.0) ** 2))
        psnr_h = float(-10.0 * math.log10(max(mse_h, 1e-6)))
    else:
        dE_pal, dE_pix, psnr_h = 99.0, 99.0, 0.0
    mse_f = float(np.mean(((pr.astype(np.float32) - ref_rgb_u8.astype(np.float32)) / 255.0) ** 2))
    psnr_f = float(-10.0 * math.log10(max(mse_f, 1e-6)))
    return {
        "hair_iou": round(hair_iou, 4),
        "fg_iou": round(fg_iou, 4),
        "skin_bleed_pct": round(skin_bleed, 3),
        "nonhair_bleed_pct": round(nonhair_bleed, 2),
        "hair_dE_palette": round(dE_pal, 2),
        "hair_dE_pixel_med": round(dE_pix, 2),
        "psnr_full": round(psnr_f, 2),
        "psnr_hair": round(psnr_h, 2),
        "raw_counts": {
            "hair_inter": hair_inter,
            "hair_union": hair_union,
            "fg_inter": fg_inter,
            "fg_union": fg_union,
            "skin_fp": skin_fp,
            "skin_den": skin_den,
            "nonhair_fp": nonhair_fp,
            "hair_gt_px": hair_gt_px,
        },
    }


def _multiscale_perceptual_patch_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p_n = pred.permute(2, 0, 1).unsqueeze(0)
    t_n = target.permute(2, 0, 1).unsqueeze(0)
    m_n = mask.unsqueeze(0).unsqueeze(0)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=pred.device, dtype=pred.dtype).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(2, 3)
    loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
    for sc in (1, 2, 4):
        ps = F.avg_pool2d(p_n, sc) if sc > 1 else p_n
        ts = F.avg_pool2d(t_n, sc) if sc > 1 else t_n
        ms = F.avg_pool2d(m_n, sc) if sc > 1 else m_n
        lp = 0.299 * ps[:, 0:1] + 0.587 * ps[:, 1:2] + 0.114 * ps[:, 2:3]
        lt = 0.299 * ts[:, 0:1] + 0.587 * ts[:, 1:2] + 0.114 * ts[:, 2:3]
        gx_p, gy_p = F.conv2d(lp, kx, padding=1), F.conv2d(lp, ky, padding=1)
        gx_t, gy_t = F.conv2d(lt, kx, padding=1), F.conv2d(lt, ky, padding=1)
        den = ms.sum().clamp(min=1.0)
        loss = loss + (((gx_p - gx_t).abs() + (gy_p - gy_t).abs()) * ms).sum() / den
    return loss / 3.0


def _reparam_uniform_guides(g_pts: np.ndarray, default_dir: tuple[float, float, float] = (0.0, 0.0, -1.0)) -> np.ndarray:
    N, K, _ = g_pts.shape
    out = np.empty_like(g_pts, dtype=np.float32)
    u_dst = np.linspace(0.0, 1.0, K)
    dd = np.asarray(default_dir, dtype=np.float64)
    for i in range(N):
        p = g_pts[i].astype(np.float64)
        segs = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(segs)])
        tot = float(s[-1])
        if tot < 0.008:
            d = p[-1] - p[0]
            dn = float(np.linalg.norm(d))
            d = (d / dn) if dn > 1e-5 else dd
            out[i] = (p[0:1] + u_dst[:, None] * 0.012 * d[None, :]).astype(np.float32)
        else:
            sn = s / tot
            for c in range(3):
                out[i, :, c] = np.interp(u_dst, sn, p[:, c])
    out[:, 0, :] = g_pts[:, 0, :]
    return out


def _build_capsules(hc: np.ndarray, male: bool = False) -> list[CapsuleCollider]:
    c = np.asarray(hc, dtype=np.float32)
    if male:
        return [
            CapsuleCollider(bone_name="head", p0=c + np.array([0.0, -0.005, -0.035], np.float32), p1=c + np.array([0.0, 0.005, 0.048], np.float32), radius_m=0.078),
            CapsuleCollider(bone_name="neck", p0=c + np.array([0.0, 0.005, -0.155], np.float32), p1=c + np.array([0.0, -0.002, -0.055], np.float32), radius_m=0.056),
            CapsuleCollider(bone_name="chest", p0=c + np.array([-0.15, 0.01, -0.21], np.float32), p1=c + np.array([0.15, 0.01, -0.21], np.float32), radius_m=0.076),
        ]
    return [
        CapsuleCollider(bone_name="head", p0=c + np.array([0.0, -0.005, -0.035], np.float32), p1=c + np.array([0.0, 0.005, 0.048], np.float32), radius_m=0.076),
        CapsuleCollider(bone_name="neck", p0=c + np.array([0.0, 0.005, -0.155], np.float32), p1=c + np.array([0.0, -0.002, -0.055], np.float32), radius_m=0.052),
        CapsuleCollider(bone_name="chest", p0=c + np.array([-0.14, 0.01, -0.21], np.float32), p1=c + np.array([0.14, 0.01, -0.21], np.float32), radius_m=0.072),
    ]


def _make_proof_sheet(
    title: str,
    views: list[tuple[str, str, bool]],
    all_vd: dict[str, dict[str, Any]],
    track_rows: list[tuple[str, list[str], tuple[int, int, int], Path, str, dict[str, dict[str, Any]]]],
    out_path: Path,
) -> None:
    S, SW = 360, 240
    rows = []
    # Reference row
    sb = np.full((S, SW, 3), (22, 24, 30), np.uint8)
    cv2.rectangle(sb, (0, 0), (6, S), (130, 190, 255), -1)
    cv2.putText(sb, "Reference Photos", (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (250, 250, 255), 1, cv2.LINE_AA)
    cv2.putText(sb, "Baseline Repro (Goal 00)", (14, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (205, 212, 226), 1, cv2.LINE_AA)
    tiles = [sb]
    for vn, sl, is_ho in views:
        im = cv2.cvtColor(all_vd[vn]["ref"], cv2.COLOR_RGB2BGR)
        tl = cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA)
        bg = (25, 62, 110) if is_ho else (24, 28, 36)
        cv2.rectangle(tl, (0, 0), (S, 24), bg, -1)
        cv2.putText(tl, sl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (242, 246, 255), 1, cv2.LINE_AA)
        if is_ho:
            cv2.rectangle(tl, (0, 0), (S - 1, S - 1), (60, 175, 255), 2)
        tiles.append(tl)
    rows.append(np.hstack(tiles))

    for rtitle, slines, acc, idir, pfx, pv in track_rows:
        sb = np.full((S, SW, 3), (22, 24, 30), np.uint8)
        cv2.rectangle(sb, (0, 0), (6, S), acc, -1)
        cv2.putText(sb, rtitle, (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (250, 250, 255), 1, cv2.LINE_AA)
        y = 74
        for ln in slines:
            cv2.putText(sb, ln, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (205, 212, 226), 1, cv2.LINE_AA)
            y += 24
        tiles = [sb]
        for vn, sl, is_ho in views:
            im = cv2.imread(str(idir / f"{pfx}{vn}.png"), cv2.IMREAD_COLOR)
            m = pv[vn]
            txt = f"IoU={m['hair_iou']:.3f} | dEp={m['hair_dE_palette']:.2f} | SB={m['skin_bleed_pct']:.2f}%"
            bg = (30, 58, 92) if is_ho else (22, 24, 30)
            tl = cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tl, (0, 0), (S, 24), bg, -1)
            cv2.putText(tl, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (242, 246, 255), 1, cv2.LINE_AA)
            if is_ho:
                cv2.rectangle(tl, (0, 0), (S - 1, S - 1), (60, 175, 255), 2)
            tiles.append(tl)
        rows.append(np.hstack(tiles))

    grid = np.vstack(rows)
    hdr = np.full((46, grid.shape[1], 3), (16, 18, 24), np.uint8)
    cv2.putText(hdr, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (246, 248, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([hdr, grid]))


def _summarize_split(per_view: dict[str, dict[str, Any]], names: list[str]) -> dict[str, Any]:
    if not names:
        return {}
    keys = ("hair_iou", "fg_iou", "skin_bleed_pct", "nonhair_bleed_pct", "hair_dE_palette", "hair_dE_pixel_med", "psnr_full", "psnr_hair")
    out = {k: round(float(np.mean([per_view[n][k] for n in names])), 4) for k in keys}
    # Weighted aggregate bleed (sum of numerators / sum of denominators) for audit reconciliation
    tot_sfp = sum(per_view[n]["raw_counts"]["skin_fp"] for n in names)
    tot_sden = sum(per_view[n]["raw_counts"]["skin_den"] for n in names)
    out["skin_bleed_weighted_pct"] = round(float(tot_sfp) / float(max(tot_sden, 1)) * 100.0, 3)
    return out


def _apply_salon_ribbon_clump_and_waves(
    strands: np.ndarray,
    guide_idx: np.ndarray,
    guide_roots: np.ndarray,
    hc: np.ndarray,
    part_x_m: float,
    *,
    n_macro_locks: int = 96,
    clump_gain: float = 0.42,
    wave_amp_back_m: float = 0.0030,
    seed: int = 2026,
) -> np.ndarray:
    N, P, _ = strands.shape
    rng = np.random.default_rng(seed)
    n_g = len(guide_roots)
    pg = guide_idx[:, 0]
    g_pts_mean = np.zeros((n_g, P, 3), dtype=np.float64)
    g_cnt = np.bincount(pg, minlength=n_g).astype(np.float64)
    for k in range(P):
        for c in range(3):
            g_pts_mean[:, k, c] = np.bincount(pg, weights=strands[:, k, c], minlength=n_g) / np.maximum(g_cnt, 1.0)
    g_side = guide_roots[:, 0] >= float(part_x_m)
    feat = np.concatenate([g_pts_mean[:, 0], 1.2 * g_pts_mean[:, P // 2], 1.5 * g_pts_mean[:, -1]], axis=1)
    lock_id = np.zeros(n_g, dtype=np.int32)
    lock_rep = np.zeros(n_g, dtype=np.int32)
    next_lid = 0
    for s_val in (False, True):
        si = np.nonzero(g_side == s_val)[0]
        if len(si) == 0:
            continue
        k_s = min(max(8, int(round(n_macro_locks * len(si) / max(n_g, 1)))), len(si))
        chosen = [int(si[0])]
        f_sub = feat[si]
        d_min = np.linalg.norm(f_sub - f_sub[0:1], axis=1)
        for _ in range(1, k_s):
            nxt = int(np.argmax(d_min))
            chosen.append(int(si[nxt]))
            d_min = np.minimum(d_min, np.linalg.norm(f_sub - f_sub[nxt : nxt + 1], axis=1))
        centers = feat[chosen]
        for _ in range(5):
            assign = np.argmin(np.linalg.norm(f_sub[:, None, :] - centers[None, :, :], axis=2), axis=1)
            for ci in range(k_s):
                mem = f_sub[assign == ci]
                if len(mem) > 0:
                    centers[ci] = mem.mean(axis=0)
        assign = np.argmin(np.linalg.norm(f_sub[:, None, :] - centers[None, :, :], axis=2), axis=1)
        for ci in range(k_s):
            mem_idx = si[assign == ci]
            if len(mem_idx) == 0:
                continue
            rep_local = int(mem_idx[np.argmin(np.linalg.norm(feat[mem_idx] - centers[ci : ci + 1], axis=1))])
            lock_id[mem_idx] = next_lid
            lock_rep[mem_idx] = rep_local
            next_lid += 1
    lock_phase = rng.uniform(0.0, 2.0 * math.pi, size=next_lid + 1).astype(np.float32)
    lock_freq = rng.uniform(1.50, 2.05, size=next_lid + 1).astype(np.float32)
    t_p = np.linspace(0.0, 1.0, P, dtype=np.float32)
    s_cl = np.clip((t_p - 0.08) / 0.80, 0.0, 1.0)
    clump_env = np.power(s_cl * s_cl * (3.0 - 2.0 * s_cl), 1.25).astype(np.float32)
    wave_env = (np.clip((t_p - 0.25) / 0.75, 0.0, 1.0) ** 1.25 * (1.0 - 0.30 * clump_env)).astype(np.float32)
    out = strands.astype(np.float32).copy()
    chunk = 25_000
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        cur = out[s0:s1]
        seg_ref = np.linalg.norm(cur[:, 1:, :] - cur[:, :-1, :], axis=-1, keepdims=True).clip(1e-5, None)
        roots = cur[:, 0:1, :].copy()
        pg_c = pg[s0:s1]
        rep_pts = g_pts_mean[lock_rep[pg_c]].astype(np.float32)
        lid_c = lock_id[pg_c]
        d_cur = cur[:, -1, :] - cur[:, 0, :]
        d_rep = rep_pts[:, -1, :] - rep_pts[:, 0, :]
        cos_a = np.sum(d_cur * d_rep, axis=-1) / np.maximum(np.linalg.norm(d_cur, axis=-1) * np.linalg.norm(d_rep, axis=-1), 1e-6)
        back_w = np.clip((cur[:, 0, 1] - float(hc[1]) + 0.025) / 0.080, 0.0, 1.0).astype(np.float32)
        c_w = (clump_gain * (0.55 + 0.45 * back_w) * np.clip((cos_a - 0.65) / 0.30, 0.0, 1.0))[:, None, None] * clump_env[None, :, None]
        cur = cur * (1.0 - c_w) + rep_pts * c_w
        t0_v = cur[:, 1:2, :] - cur[:, 0:1, :]
        tm_v = cur[:, 2:, :] - cur[:, :-2, :]
        t1_v = cur[:, -1:, :] - cur[:, -2:-1, :]
        tang = np.concatenate([t0_v, tm_v, t1_v], axis=1)
        tang /= np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-6)
        rad = cur - hc[None, None, :]
        rad = rad - np.sum(rad * tang, axis=-1, keepdims=True) * tang
        rad /= np.maximum(np.linalg.norm(rad, axis=-1, keepdims=True), 1e-6)
        across = np.cross(tang, rad)
        across /= np.maximum(np.linalg.norm(across, axis=-1, keepdims=True), 1e-6)
        ph = lock_phase[lid_c][:, None]
        fr = lock_freq[lid_c][:, None]
        amp = (wave_amp_back_m * (0.28 + 0.72 * back_w))[:, None] * wave_env[None, :]
        ang = t_p[None, :] * (2.0 * math.pi * fr) + ph
        cur = cur + amp[:, :, None] * (across * np.sin(ang)[:, :, None] + 0.28 * rad * np.cos(ang * 0.85)[:, :, None])
        dv = cur[:, 1:, :] - cur[:, :-1, :]
        dv /= np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-6)
        out[s0:s1] = np.concatenate([roots, roots + np.cumsum(dv * seg_ref, axis=1)], axis=1)
    return out


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_vela_iter5(seed: int = 2026) -> dict[str, Any]:
    """Reproduce Vela Marr Iter 5 (4-view train + 03-04 dev-val) across Tracks 1, 2, 3 + UE5 .abc."""
    run_name = "vela_iter5"
    out_dir = RUNS_DIR / f"baseline_{run_name}"
    for sub in ("01_backbone", "02_track1_cycles", "03_track2_gaussianhair", "04_track3_hybrid"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    set_deterministic(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    rep0 = json.loads((base_v2 / "step0_report.json").read_text(encoding="utf-8"))
    scalp_p = base_v2 / "canonical_scalp.npz"
    ff_p = base_v2 / "face_fitted_ear_aligned.npz"
    scalp = _load_scalp(scalp_p)
    ff = np.load(ff_p)
    verts = ff["verts"].astype(np.float32)
    faces = ff["faces"].astype(np.int32)
    hc = np.asarray(rep0["head_center"], dtype=np.float32)

    views_spec = [
        ("03-01-front-head", "Front (0 deg)", False),
        ("03-02-45-degree-head", "45 deg (3/4 Front)", False),
        ("03-03-profile-head", "Profile (90 deg)", False),
        ("03-04-3-quartes-back-head", "DEV-VAL 3/4 Back", True),
        ("03-05-back-head", "Back (180 deg)", False),
    ]
    train_names = [vn for vn, _, ho in views_spec if not ho]
    val_names = [vn for vn, _, ho in views_spec if ho]

    all_vd: dict[str, dict[str, Any]] = {}
    train_views, train_refs, train_bares, train_gxy, train_gcf = [], [], [], [], []
    input_files: dict[str, str] = {
        "base_blend": rep0["aligned_blend"],
        "face_fitted_npz": str(ff_p),
        "canonical_scalp_npz": str(scalp_p),
        "studio_render_cfg": rep0["studio_render_cfg"],
    }
    for vn, _, is_ho in views_spec:
        cd = rep0["cams"][vn]
        W, H = int(cd["res_w"]), int(cd["res_h"])
        input_files[f"ref_{vn}"] = cd["image_path"]
        ref_u8 = cv2.cvtColor(cv2.resize(cv2.imread(cd["image_path"], cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        bare_u8 = cv2.cvtColor(cv2.resize(cv2.imread(cd["bare_png"], cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        hm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "hair.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        sm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "skin.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        fg_p = Path(cd["raw_masks_dir"]) / "head_silhouette.png"
        fg = cv2.resize(cv2.imread(str(fg_p), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0 if fg_p.exists() else np.maximum(hm, sm)
        bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
        if bd.shape[:2] != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
        g_xy, g_cf = extract_dog_gabor_orientation(ref_u8, hm)
        vm = CalibratedViewMask(name=vn, K=np.asarray(cd["K_res"], np.float64), R=np.asarray(cd["R"], np.float64), t=np.asarray(cd["t"], np.float64), width=W, height=H, hair_mask=hm, skin_mask=sm, bare_depth=bd)
        all_vd[vn] = {"vm": vm, "ref": ref_u8, "bare": bare_u8, "hm": hm, "sm": sm, "fg": fg, "bd": bd, "g_xy": g_xy, "g_cf": g_cf}
        if not is_ho:
            train_views.append(vm); train_refs.append(ref_u8); train_bares.append(bare_u8); train_gxy.append(g_xy); train_gcf.append(g_cf)

    # Backbone reconstruction
    t0 = time.perf_counter()
    vol, body_sdf, ear_front_pts = build_multiview_hair_volume_v3(train_views, verts, faces, scalp, grid_res=128, far_air_dilate_px=38)
    timings["volume_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    style = analyze_hairstyle_geometry(vol, scalp, train_views, train_refs, train_gxy, train_gcf, verts)
    timings["style_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    orient_3d, conf_3d = build_3d_orientation_field_v3(vol, scalp, train_views, train_gxy, train_gcf, style, field_res=72, device=dev)
    timings["orient3d_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    ctrl_init, g_roots, g_norms, g_uv, trace_meta = trace_guides_from_strand_field_v3(
        scalp, vol, body_sdf, orient_3d, conf_3d, style, ear_front_pts, n_guides=2048, n_ctrl=8, n_eval=24, seed=seed,
    )
    timings["trace_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    sc_cfg = HairEngineV3SculptConfig(
        n_ctrl=8, n_eval=24, render_res=512, n_iters=380, lr=0.0025,
        root_radius_m=0.00145, tip_radius_m=0.00085, uv_pos_laplacian_w=500.0, uv_tan_smooth_w=1.95,
    )
    ctrl_sculpt, sculpt_meta = sculpt_guides_differentiable_v3(
        ctrl_init, g_roots, g_uv, vol, body_sdf, train_views, train_refs, train_bares, train_gxy, train_gcf, ear_front_pts, style, cfg=sc_cfg, device=dev,
    )
    timings["sculpt_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    N_STRANDS, N_KNOTS, N_SEG = 125_000, 16, 15
    strands_init, c_idx_all, c_w_all, layers_all, exp_meta = expand_4layer_salon_strands_v3(
        ctrl_sculpt, g_roots, g_norms, g_uv, scalp, vol, body_sdf, ear_front_pts, style,
        polish_views=train_views, n_strands=N_STRANDS, n_eval=N_KNOTS, n_meso_clumps=600, seed=seed,
    )
    timings["expand_s"] = round(time.perf_counter() - t0, 2)

    # Track 2: 125K Cylindrical 3DGS
    t0 = time.perf_counter()
    t2_dir = out_dir / "03_track2_gaussianhair"
    strand_rgb_init, bake_info = bake_multiview_strand_albedo_v3(
        strands_init, train_views, train_refs, hc, strand_layer=layers_all, gamma_inv_cycles=1.0, fiber_var_strength=0.68, seed=seed,
    )
    gamut_lo_t = torch.as_tensor(bake_info["gamut_lo_lin"], device=dev, dtype=torch.float32).view(1, 1, 3)
    gamut_hi_t = torch.as_tensor(bake_info["gamut_hi_lin"], device=dev, dtype=torch.float32).view(1, 1, 3)
    rgb_mid_np = 0.5 * (strand_rgb_init[:, :-1, :] + strand_rgb_init[:, 1:, :])
    u_gam = ((torch.as_tensor(rgb_mid_np, device=dev) - gamut_lo_t) / (gamut_hi_t - gamut_lo_t).clamp(min=1e-4)).clamp(0.03, 0.97)
    albedo_logit = torch.logit(u_gam).detach().clone().requires_grad_(True)

    t_seg = torch.linspace(0.0, 1.0, N_SEG, device=dev, dtype=torch.float32)
    tip_feath = ((t_seg - 0.76) / 0.24).clamp(0.0, 1.0)
    opac_lo = (0.78 * (1.0 - tip_feath) + 0.22 * tip_feath).view(1, N_SEG)
    opac_hi = (0.98 * (1.0 - 0.08 * tip_feath)).view(1, N_SEG)
    opac_logit = torch.full((N_STRANDS, N_SEG), 1.35, device=dev, dtype=torch.float32, requires_grad=True)
    rad_log = torch.zeros((N_STRANDS, N_SEG), device=dev, dtype=torch.float32, requires_grad=True)
    rough_logit = torch.full((N_STRANDS,), -0.45, device=dev, dtype=torch.float32, requires_grad=True)

    M_g16 = build_clamped_cubic_bspline_matrix(n_ctrl=8, n_eval=N_KNOTS, device=dev)
    c_idx_t = torch.as_tensor(c_idx_all, device=dev, dtype=torch.long)
    c_w_t = torch.as_tensor(c_w_all, device=dev, dtype=torch.float32)
    s_t2_base = torch.as_tensor(strands_init, device=dev, dtype=torch.float32)
    micro_g_delta = torch.zeros((len(g_roots), 7, 3), device=dev, dtype=torch.float32, requires_grad=True)

    _, g_nb_uv = cKDTree(g_uv).query(g_uv, k=7)
    g_side = (g_roots[:, 0] >= float(style.part_x_m)) if style.has_part else np.ones(len(g_roots), dtype=bool)
    ns_l, nd_l, nw_l = [], [], []
    for i in range(len(g_roots)):
        for j in g_nb_uv[i, 1:]:
            ns_l.append(i); nd_l.append(int(j))
            nw_l.append(1.0 if g_side[i] == g_side[int(j)] else 0.25)
    ns_t = torch.as_tensor(ns_l, device=dev, dtype=torch.long)
    nd_t = torch.as_tensor(nd_l, device=dev, dtype=torch.long)
    nw_t = torch.as_tensor(nw_l, device=dev, dtype=torch.float32)

    v_gpu = {}
    for vn, _, _ in views_spec:
        vd = all_vd[vn]; vm = vd["vm"]
        hm_b = (vd["hm"] > 0.40).astype(np.uint8)
        d_out = cv2.distanceTransform(1 - hm_b, cv2.DIST_L2, 5)
        d_in = cv2.distanceTransform(hm_b, cv2.DIST_L2, 5)
        edge_w = (1.0 + 1.8 * np.exp(-0.5 * (np.minimum(d_out, d_in) / 14.0) ** 2)).astype(np.float32)
        air_d_w = np.clip(d_out / 14.0, 0.0, 2.5).astype(np.float32)
        v_gpu[vn] = {
            "W": vm.width, "H": vm.height,
            "K": torch.as_tensor(vm.K, device=dev, dtype=torch.float32),
            "R": torch.as_tensor(vm.R, device=dev, dtype=torch.float32),
            "t": torch.as_tensor(vm.t, device=dev, dtype=torch.float32),
            "cam_pos": torch.as_tensor(-vm.R.T @ vm.t, device=dev, dtype=torch.float32),
            "ref": torch.as_tensor(vd["ref"].astype(np.float32) / 255.0, device=dev),
            "bare": torch.as_tensor(vd["bare"].astype(np.float32) / 255.0, device=dev),
            "hm": torch.as_tensor(vd["hm"], device=dev),
            "sm": torch.as_tensor(vd["sm"], device=dev),
            "bd": torch.as_tensor(vd["bd"], device=dev),
            "edge_w": torch.as_tensor(edge_w, device=dev),
            "air_w": torch.as_tensor(air_d_w, device=dev),
        }

    sdf_body_t = torch.as_tensor(body_sdf, device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    sdf_env_out_t = torch.as_tensor(np.maximum(vol.sdf_m, 0.0).astype(np.float32), device=dev).unsqueeze(0).unsqueeze(0)
    bmin_t = torch.as_tensor(vol.bbox_min, device=dev, dtype=torch.float32)
    bmax_t = torch.as_tensor(vol.bbox_max, device=dev, dtype=torch.float32)
    hc_t = torch.as_tensor(hc, device=dev, dtype=torch.float32)
    g_roots_t = torch.as_tensor(g_roots, device=dev, dtype=torch.float32)
    g_ctrl_free_t = torch.as_tensor(ctrl_sculpt[:, 1:, :], device=dev, dtype=torch.float32)
    c_cran_t = g_roots_t.mean(dim=0, keepdim=True).unsqueeze(1)
    ear_pts_t = torch.as_tensor(ear_front_pts[:: max(1, len(ear_front_pts) // 160)], device=dev, dtype=torch.float32) if len(ear_front_pts) > 0 else None
    light_rig = GaussianHairLightRig()
    MAX_MICRO = 0.019

    def _build_t2_strands() -> torch.Tensor:
        d_cl = micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO)
        d_full = torch.cat([torch.zeros((len(g_roots), 1, 3), device=dev), d_cl], dim=1)
        g_disp = evaluate_bspline_strands(d_full, M_g16)
        c_disp = c_w_t[:, 0:1, None] * g_disp[c_idx_t[:, 0]] + c_w_t[:, 1:2, None] * g_disp[c_idx_t[:, 1]] + c_w_t[:, 2:3, None] * g_disp[c_idx_t[:, 2]]
        return s_t2_base + c_disp

    def _eval_t2_albedo() -> torch.Tensor:
        return (gamut_lo_t + (gamut_hi_t - gamut_lo_t) * torch.sigmoid(albedo_logit)).reshape(-1, 3)

    def _eval_t2_opac() -> torch.Tensor:
        return (opac_lo + (opac_hi - opac_lo) * torch.sigmoid(opac_logit)).reshape(-1)

    opt_t2 = torch.optim.Adam([
        {"params": [albedo_logit], "lr": 0.048},
        {"params": [opac_logit], "lr": 0.036},
        {"params": [rad_log], "lr": 0.018},
        {"params": [rough_logit], "lr": 0.020},
        {"params": [micro_g_delta], "lr": 0.0018},
    ])
    N_IT_T2 = 300
    sched_t2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t2, T_max=N_IT_T2, eta_min=0.0003)
    t_dir, t_ms = compute_hair_transmittance_multi_light(s_t2_base, hc_t, light_rig)
    prev_iou_t2 = {vn: 0.82 for vn in train_names}

    for it in range(N_IT_T2):
        opt_t2.zero_grad(set_to_none=True)
        st_cur = _build_t2_strands()
        if it > 0 and it % 75 == 0:
            with torch.no_grad():
                t_dir, t_ms = compute_hair_transmittance_multi_light(st_cur.detach(), hc_t, light_rig)
        rad_m = torch.exp(rad_log.clamp(-0.32, 0.36))
        cyl = strands_to_cylindrical_gaussians(st_cur, root_radius_m=0.00040, tip_radius_m=0.00017, length_scale=0.64, radius_mult=rad_m, max_radius_m=0.0017)
        col_lin = _eval_t2_albedo(); opac_p = _eval_t2_opac()
        rough_p = (0.14 + 0.42 * torch.sigmoid(rough_logit)).unsqueeze(1).expand(N_STRANDS, N_SEG).reshape(-1)
        batch_vn = [train_names[(it * 2) % len(train_names)], train_names[(it * 2 + 1) % len(train_names)]]
        l_tot = torch.zeros((), device=dev); w_sum = 0.0
        for vn in batch_vn:
            vp = v_gpu[vn]
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, col_lin, rough_p, vp["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, opac_p, rad, vp["bare"], vp["bd"], head_margin=0.0020, depth_tau=0.0024)
            hm, sm, ref = vp["hm"], vp["sm"], vp["ref"]
            h_a = hm.sum().clamp(min=1.0)
            l_l1 = ((img_p - ref).abs().mean(dim=-1) * hm).sum() / h_a
            l_ssim = compute_ssim_loss(img_p * hm.unsqueeze(-1), ref * hm.unsqueeze(-1))
            l_tex = _multiscale_perceptual_patch_loss(img_p, ref, hm)
            vb = float(np.clip(1.0 + 3.0 * max(0.0, 0.92 - prev_iou_t2[vn]), 1.0, 1.85))
            w_sum += vb
            inter = (alp_p * hm).sum()
            union = (alp_p + hm - alp_p * hm).sum().clamp(min=1.0)
            l_recall = (F.relu(hm - alp_p) * vp["edge_w"]).sum() / h_a
            l_sil = (1.0 - inter / union) + 0.95 * ((alp_p - hm).abs() * vp["edge_w"]).mean() + 0.48 * l_recall
            l_skin = (alp_p * sm).sum() / sm.sum().clamp(min=1.0)
            l_air = (alp_p * (1.0 - hm).clamp(0.0, 1.0) * (0.58 + 0.52 * vp["air_w"])).sum() / h_a
            l_tot = l_tot + vb * (3.4 * l_l1 + 0.65 * l_ssim + 0.85 * l_tex + 3.6 * l_sil + 18.0 * l_skin + 7.6 * l_air)
            with torch.no_grad():
                pb = alp_p > 0.35; hb = hm > 0.50
                prev_iou_t2[vn] = 0.7 * prev_iou_t2[vn] + 0.3 * float((pb & hb).sum().item()) / float(max((pb | hb).sum().item(), 1))

        g_cur_free = g_ctrl_free_t + micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO)
        rad_k = torch.linalg.norm(g_cur_free - c_cran_t, dim=-1)
        d2_g = micro_g_delta[:, 2:, :] - 2.0 * micro_g_delta[:, 1:-1, :] + micro_g_delta[:, :-2, :]
        l_reg = (
            (albedo_logit[:, 1:, :] - albedo_logit[:, :-1, :]).pow(2).mean() * 0.035
            + (opac_logit[:, 1:] - opac_logit[:, :-1]).pow(2).mean() * 0.025
            + micro_g_delta.pow(2).mean() * 22.0 + d2_g.pow(2).mean() * 240.0
            + ((micro_g_delta[ns_t] - micro_g_delta[nd_t]).pow(2) * nw_t.view(-1, 1, 1)).mean() * 340.0
            + ((rad_k[ns_t] - rad_k[nd_t]).pow(2) * nw_t.view(-1, 1)).mean() * 300.0
        )
        p_sub = st_cur[::6, 1:, :].reshape(-1, 3)
        rel = (p_sub - bmin_t.view(1, 3)) / (bmax_t - bmin_t).clamp(min=1e-6).view(1, 3)
        g_zyx = torch.stack([rel[:, 2], rel[:, 1], rel[:, 0]], dim=-1) * 2.0 - 1.0
        sdf_b = F.grid_sample(sdf_body_t, g_zyx.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        env_o = F.grid_sample(sdf_env_out_t, g_zyx.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        l_pen = F.relu(0.0020 - sdf_b).pow(2).mean() * 4200.0 + F.relu(env_o - 0.007).pow(2).mean() * 190.0
        g_ref_pts = evaluate_bspline_strands(torch.cat([g_roots_t.unsqueeze(1), g_cur_free], dim=1), M_g16)
        if ear_pts_t is not None:
            d_e = torch.cdist(g_ref_pts[:, 2:, :].reshape(-1, 3), ear_pts_t).min(dim=-1).values
            l_pen = l_pen + F.relu(0.0038 - d_e).pow(2).mean() * 2800.0
        g_seg = g_ref_pts[:, 5:, :] - g_ref_pts[:, 4:-1, :]
        g_tan = g_seg / torch.linalg.norm(g_seg, dim=-1, keepdim=True).clamp(min=1e-5)
        g_mid = 0.5 * (g_ref_pts[:, 4:-1, :] + g_ref_pts[:, 5:, :])
        r_g = g_mid - c_cran_t
        r_gh = r_g / torch.linalg.norm(r_g, dim=-1, keepdim=True).clamp(min=1e-5)
        rel_g = (g_mid.reshape(-1, 3) - bmin_t.view(1, 3)) / (bmax_t - bmin_t).clamp(min=1e-6).view(1, 3)
        g_zyx_g = torch.stack([rel_g[:, 2], rel_g[:, 1], rel_g[:, 0]], dim=-1) * 2.0 - 1.0
        sdf_g = F.grid_sample(sdf_body_t, g_zyx_g.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(g_mid.shape[:2])
        out_p_g = (g_tan * r_gh).sum(dim=-1)
        hi_r_g = ((g_mid[..., 2] > float(g_roots[:, 2].mean()) - 0.02) & (g_mid[..., 1] > float(g_roots[:, 1].mean()))).float()
        l_pen = l_pen + (F.relu(out_p_g - 0.16).pow(2) * (sdf_g > 0.024).float()).mean() * 14.0 + (F.relu(sdf_g - 0.058).pow(2) * hi_r_g).mean() * 900.0

        loss = l_tot / max(w_sum, 1.0) + l_reg + l_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_([micro_g_delta], max_norm=0.20)
        opt_t2.step(); sched_t2.step()

    t2_metrics: dict[str, Any] = {}
    with torch.no_grad():
        st_fin = _build_t2_strands()
        t_dir, t_ms = compute_hair_transmittance_multi_light(st_fin, hc_t, light_rig)
        rad_m = torch.exp(rad_log.clamp(-0.32, 0.36))
        cyl_fin = strands_to_cylindrical_gaussians(st_fin, root_radius_m=0.00040, tip_radius_m=0.00017, length_scale=0.64, radius_mult=rad_m, max_radius_m=0.0017)
        col_fin = _eval_t2_albedo(); opac_fin = _eval_t2_opac()
        rough_fin = (0.14 + 0.42 * torch.sigmoid(rough_logit)).unsqueeze(1).expand(N_STRANDS, N_SEG).reshape(-1)
        for vn, _, _ in views_spec:
            vp = v_gpu[vn]; vd = all_vd[vn]
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl_fin, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(cyl_fin.means, cyl_fin.tangents, col_fin, rough_fin, vp["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, opac_fin, rad, vp["bare"], vp["bd"], head_margin=0.0020, depth_tau=0.0024)
            im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            al_np = alp_p.clamp(0.0, 1.0).cpu().numpy()
            cv2.imwrite(str(t2_dir / f"track2_gaussianhair_{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
            np.save(t2_dir / f"track2_alpha_{vn}.npy", al_np.astype(np.float16))
            t2_metrics[vn] = _eval_view_legacy(im_u8, vd["ref"], al_np, vd["hm"], vd["sm"], vd["fg"], vd["bd"])
        g_ctrl_refined = ctrl_sculpt.copy()
        g_ctrl_refined[:, 1:, :] += micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO).detach().cpu().numpy()
        st_fin_np = st_fin.cpu().numpy().astype(np.float32)
        col_fin_np = col_fin.reshape(N_STRANDS, N_SEG, 3).cpu().numpy().astype(np.float32)
        opac_fin_np = opac_fin.reshape(N_STRANDS, N_SEG).cpu().numpy().astype(np.float32)
        rad_m_np = rad_m.cpu().numpy().astype(np.float32)
        rough_fin_np = rough_fin.reshape(N_STRANDS, N_SEG).cpu().numpy().astype(np.float32)
        rgb_ply = compute_gaussian_hair_scattering(cyl_fin.means, cyl_fin.tangents, col_fin, rough_fin, v_gpu["03-01-front-head"]["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
        ply_p = t2_dir / "vela_iter5_track2_gaussianhair.ply"
        ply_info = export_gaussian_hair_ply(ply_p, cyl_fin, rgb_ply, opac_fin)
    timings["track2_s"] = round(time.perf_counter() - t0, 2)

    # Track 3: 64K Bishop 3DGS + .cbhair + ADMM (before clearing CUDA for Blender)
    t0 = time.perf_counter()
    t3_dir = out_dir / "04_track3_hybrid"
    N_T3 = 64_000
    sel_t3 = np.linspace(0, N_STRANDS - 1, N_T3, dtype=np.int64)
    g_rest_16_np = _reparam_uniform_guides(evaluate_bspline_strands(torch.as_tensor(g_ctrl_refined, device=dev, dtype=torch.float32), M_g16).cpu().numpy())
    g_rest_16 = torch.as_tensor(g_rest_16_np, device=dev, dtype=torch.float32)
    g_albedo = np.zeros((len(g_roots), 3), dtype=np.float32)
    c_al_np = col_fin_np.mean(axis=1); c_rg_np = rough_fin_np.mean(axis=1)
    cnt_g = np.bincount(c_idx_all[:, 0], minlength=len(g_roots)).astype(np.float32)
    for ch in range(3):
        g_albedo[:, ch] = np.bincount(c_idx_all[:, 0], weights=c_al_np[:, ch], minlength=len(g_roots)) / np.maximum(cnt_g, 1.0)
    g_rough = np.bincount(c_idx_all[:, 0], weights=c_rg_np, minlength=len(g_roots)) / np.maximum(cnt_g, 1.0)
    cb_info = save_unified_cbhair_v2(
        t3_dir / "vela_iter5_unified.cbhair",
        guide_ctrl=g_ctrl_refined.astype(np.float32), guide_roots=g_roots, guide_normals=g_norms, guide_uv=g_uv,
        guide_albedo_lin=g_albedo, guide_roughness=g_rough.astype(np.float32), head_center=hc, part_x_m=float(style.part_x_m),
        metadata={"archetype": style.archetype, "version": "baseline_goal00_vela_iter5"},
    )
    t3_metrics: dict[str, Any] = {}
    with torch.no_grad():
        st_t3 = st_fin[sel_t3]; c_idx_t3 = c_idx_t[sel_t3]; c_w_t3 = c_w_t[sel_t3]
        g_interp_t3 = c_w_t3[:, 0:1, None] * g_rest_16[c_idx_t3[:, 0]] + c_w_t3[:, 1:2, None] * g_rest_16[c_idx_t3[:, 1]] + c_w_t3[:, 2:3, None] * g_rest_16[c_idx_t3[:, 2]]
        child_off_t3 = st_t3 - g_interp_t3
        al_t3 = col_fin.reshape(N_STRANDS, N_SEG, 3)[sel_t3].reshape(-1, 3)
        rg_t3 = rough_fin.reshape(N_STRANDS, N_SEG)[sel_t3].reshape(-1)
        op_t3 = opac_fin.reshape(N_STRANDS, N_SEG)[sel_t3]
        rm_t3 = rad_m[sel_t3]
        td3, tm3 = compute_hair_transmittance_multi_light(st_t3, hc_t, light_rig)
        bg_rest = strands_to_bishop_coupled_gaussians(st_t3, root_radius_m=0.00046, tip_radius_m=0.00020, ribbon_aspect=1.30, radius_mult=rm_t3, max_radius_m=0.0019)
        for vn, _, _ in views_spec:
            vp = v_gpu[vn]; vd = all_vd[vn]
            xy, depth, conic, rad, _ = project_bishop_coupled_gaussians(bg_rest, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(bg_rest.means, bg_rest.tangents, al_t3, rg_t3, vp["cam_pos"], light_rig, t_dir_lights=td3, t_ms_lights=tm3, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, op_t3.reshape(-1), rad, vp["bare"], vp["bd"], head_margin=0.0020, depth_tau=0.0024)
            im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            al_np = alp_p.clamp(0.0, 1.0).cpu().numpy()
            cv2.imwrite(str(t3_dir / f"track3_bishop_{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
            np.save(t3_dir / f"track3_alpha_{vn}.npy", al_np.astype(np.float16))
            t3_metrics[vn] = _eval_view_legacy(im_u8, vd["ref"], al_np, vd["hm"], vd["sm"], vd["fg"], vd["bd"])

        g_rest_loc = (g_rest_16_np - hc[None, None, :]).astype(np.float32)
        g_side_i = np.where(g_roots[:, 0] >= float(style.part_x_m), 1, -1).astype(np.int32)
        caps = _build_capsules(hc, male=False)
        c_cfg = calibrate_cosserat_config_for_hairstyle(g_rest_loc, archetype=style.archetype)
        clip_r = synthesize_8regime_locomotion_clip("idle_breathe", n_frames=60, intensity=0.0, seed=1)
        clip_w = synthesize_8regime_locomotion_clip("curl_turbulent_wind", n_frames=60, intensity=1.1, seed=42)
        pos_h, _, _ = simulate_admm_cosserat_guides_torch(g_rest_loc, [clip_r, clip_w], head_center=hc, guide_side=g_side_i, capsules=caps, cfg=c_cfg, device=dev)
        phys_m = measure_motion_realism_metrics(g_rest_loc, pos_h[0].cpu().numpy(), pos_h[1].cpu().numpy())

        nbr_i_np, rest_nd_np = build_transverse_neighbor_rest_graph(g_rest_16_np, k_nbr=4)
        nbr_i_t = torch.as_tensor(nbr_i_np, device=dev, dtype=torch.long)
        rest_nd_t = torch.as_tensor(rest_nd_np, device=dev, dtype=torch.float32)
        tx_cache = AmortizedHairTransmittanceCache(light_rig, ema_alpha=0.65, update_every=2)
        vp_45 = v_gpu["03-02-45-degree-head"]
        ms_list = []
        for fi in range(20):
            f_i = (fi * 3) % 60
            t_f0 = time.perf_counter()
            g_w = pos_h[1, f_i] + hc_t.view(1, 1, 3)
            st_w, q_w = expand_cbhair_guides_to_strands_torch(g_w, g_rest_16, c_idx_t3, c_w_t3, child_off_t3)
            eps_g = compute_transverse_lock_strain_torch(g_w, nbr_i_t, rest_nd_t)
            eps_c = c_w_t3[:, 0:1] * eps_g[c_idx_t3[:, 0]] + c_w_t3[:, 1:2] * eps_g[c_idx_t3[:, 1]] + c_w_t3[:, 2:3] * eps_g[c_idx_t3[:, 2]]
            td_w, tm_w = tx_cache.update(st_w, hc_t)
            bg_w = strands_to_bishop_coupled_gaussians(st_w, q_bishop=q_w, strain_per_seg=eps_c, root_radius_m=0.00046, tip_radius_m=0.00020, ribbon_aspect=1.30, max_strain_widen=0.25, radius_mult=rm_t3, max_radius_m=0.0019)
            xy, d, co, ra, _ = project_bishop_coupled_gaussians(bg_w, vp_45["K"], vp_45["R"], vp_45["t"], vp_45["W"], vp_45["H"])
            rgb_w = compute_gaussian_hair_scattering(bg_w.means, bg_w.tangents, al_t3, rg_t3, vp_45["cam_pos"], light_rig, t_dir_lights=td_w, t_ms_lights=tm_w, output_srgb=True)
            _im, _ = rasterize_cylindrical_hair(xy, d, co, rgb_w, (op_t3 * (1.0 - 0.12 * eps_c)).reshape(-1), ra, vp_45["bare"], vp_45["bd"], head_margin=0.0020, depth_tau=0.0024)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            if fi >= 3:
                ms_list.append((time.perf_counter() - t_f0) * 1000.0)
        fps_768 = round(1000.0 / max(float(np.mean(ms_list)), 1e-3), 2)
    timings["track3_s"] = round(time.perf_counter() - t0, 2)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
    del opt_t2, sched_t2, st_fin, cyl_fin, col_fin, opac_fin, rough_fin, rad_m, s_t2_base, v_gpu
    del albedo_logit, opac_logit, rad_log, rough_logit, micro_g_delta, st_t3, bg_rest, pos_h
    _cleanup_cuda()

    # Track 1: 125K Cycles + UE5 .abc export
    t0 = time.perf_counter()
    t1_dir = out_dir / "02_track1_cycles"
    t2_al_knots = np.empty((N_STRANDS, N_KNOTS, 3), dtype=np.float32)
    t2_al_knots[:, 0, :] = col_fin_np[:, 0, :] * 0.64
    t2_al_knots[:, 1:-1, :] = 0.5 * (col_fin_np[:, :-1, :] + col_fin_np[:, 1:, :])
    t2_al_knots[:, -1, :] = col_fin_np[:, -1, :] * 1.05
    baked_cycles, bake_info2 = bake_multiview_strand_albedo_v3(
        st_fin_np, train_views, train_refs, hc, strand_layer=layers_all, gamma_inv_cycles=0.84, fiber_var_strength=0.62, seed=seed,
    )
    t2_lum = (0.2126 * t2_al_knots[..., 0] + 0.7152 * t2_al_knots[..., 1] + 0.0722 * t2_al_knots[..., 2]).clip(0.01, 0.99)
    t2_cyc = np.clip(t2_al_knots * (np.power(t2_lum, 0.84) / t2_lum)[..., None], 0.015, 0.985)
    strand_rgb_cycles = np.clip(0.65 * t2_cyc + 0.35 * baked_cycles, 0.015, 0.985).astype(np.float32)

    strands_npz = t1_dir / "vela_iter5_track1_125k.npz"
    np.savez_compressed(strands_npz, strands=st_fin_np, strand_rgb_lin=strand_rgb_cycles.astype(np.float16), child_guide_idx=c_idx_all, child_guide_w=c_w_all, strand_layer=layers_all)

    med_lin = bake_info2["median_lin"]
    c_scale = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    base_hmat = {
        "root_rgb_lin": [max(0.04, c * 0.58) for c in med_lin],
        "mid_rgb_lin": med_lin,
        "tip_rgb_lin": [min(0.98, c * 1.12) for c in med_lin],
        "color_scale": c_scale.tolist(),
        "roughness": 0.24, "radial_roughness": 0.34, "coat": 0.05, "cuticle_angle_deg": 2.0,
        "random_color": 0.05, "root_radius_m": 0.000205, "tip_radius_m": 0.000088,
    }
    for cal_step in (1, 2, 3):
        cal_cfg = {
            "in_blend": rep0["aligned_blend"], "studio_cfg_json": rep0["studio_render_cfg"],
            "strands_npz": str(strands_npz), "out_dir": str(t1_dir),
            "res": 384, "samples": 16, "prefix": f"cal_p{cal_step}", "use_point_color": True,
            "view_names": train_names, "hair_material": dict(base_hmat, color_scale=c_scale.tolist()),
        }
        _run_blender_cycles(cal_cfg, t1_dir)
        ratios = []
        for vn in train_names:
            vd = all_vd[vn]; H_v, W_v = vd["hm"].shape[:2]
            pi = cv2.cvtColor(cv2.imread(str(t1_dir / f"cal_p{cal_step}_{vn}.png")), cv2.COLOR_BGR2RGB)
            pm = cv2.imread(str(t1_dir / f"cal_p{cal_step}_mask_{vn}.png"), 0)
            pi_r = cv2.resize(pi, (W_v, H_v), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            pm_r = cv2.resize(pm, (W_v, H_v), interpolation=cv2.INTER_AREA) > 96
            ov = pm_r & (vd["hm"] > 0.65)
            if int(ov.sum()) > 200:
                r_lin = _srgb_to_lin(vd["ref"][ov].astype(np.float32) / 255.0)
                p_lin = _srgb_to_lin(pi_r[ov])
                ratio = np.median(r_lin, axis=0) / np.maximum(np.median(p_lin, axis=0), 0.03)
                ratios.append(np.power(np.clip(ratio, 0.50, 2.0), 0.85))
        if ratios:
            c_scale = np.clip(c_scale * np.mean(ratios, axis=0), 0.40, 2.10)

    fin_cfg = {
        "in_blend": rep0["aligned_blend"], "studio_cfg_json": rep0["studio_render_cfg"],
        "strands_npz": str(strands_npz), "out_dir": str(t1_dir),
        "res": 768, "samples": 64, "prefix": "track1_cycles", "use_point_color": True,
        "view_names": [vn for vn, _, _ in views_spec],
        "out_blend": str(t1_dir / "vela_iter5_track1_125k_cycles.blend"),
        "hair_material": dict(base_hmat, color_scale=c_scale.tolist()),
    }
    _run_blender_cycles(fin_cfg, t1_dir)
    t1_metrics: dict[str, Any] = {}
    for vn, _, _ in views_spec:
        vd = all_vd[vn]
        pr = cv2.cvtColor(cv2.imread(str(t1_dir / f"track1_cycles_{vn}.png")), cv2.COLOR_BGR2RGB)
        pm = cv2.imread(str(t1_dir / f"track1_cycles_mask_{vn}.png"), 0).astype(np.float32) / 255.0
        t1_metrics[vn] = _eval_view_legacy(pr, vd["ref"], pm, vd["hm"], vd["sm"], vd["fg"], vd["bd"])
    timings["track1_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    abc_p = out_dir / "vela_iter5_ue5_groom.abc"
    abc_info = export_ue_groom_alembic(
        abc_p, guide_strands=g_rest_16_np, render_strands=st_fin_np,
        guide_uv=g_uv, render_uv=g_uv[c_idx_all[:, 0]],
        guide_rgb=np.broadcast_to(g_albedo[:, None, :], (len(g_roots), N_KNOTS, 3)),
        render_rgb=strand_rgb_cycles, root_width_m=0.00018, tip_width_m=0.00007,
    )
    timings["export_abc_s"] = round(time.perf_counter() - t0, 2)
    timings["total_s"] = round(time.perf_counter() - t_start, 2)

    m1_tr, m1_va = _summarize_split(t1_metrics, train_names), _summarize_split(t1_metrics, val_names)
    m2_tr, m2_va = _summarize_split(t2_metrics, train_names), _summarize_split(t2_metrics, val_names)
    m3_tr, m3_va = _summarize_split(t3_metrics, train_names), _summarize_split(t3_metrics, val_names)

    sheet_p = out_dir / "proof_sheet.png"
    _make_proof_sheet(
        f"Goal 00 Baseline Repro — Vela Marr Iter 5 (4-View Train + Dev-Val 03-04, seed={seed})",
        views_spec, all_vd,
        [
            ("Track 1: 125K Cycles", [f"Train4 IoU: {m1_tr['hair_iou']:.3f}", f"DevVal IoU: {m1_va['hair_iou']:.3f}", f"Train SB: {m1_tr['skin_bleed_pct']:.2f}%", f"Val SB: {m1_va['skin_bleed_pct']:.1f}%", f"dE_pal: {m1_tr['hair_dE_palette']:.2f}"], (90, 210, 150), t1_dir, "track1_cycles_", t1_metrics),
            ("Track 2: Cyl 3DGS", [f"Train4 IoU: {m2_tr['hair_iou']:.3f}", f"DevVal IoU: {m2_va['hair_iou']:.3f}", f"Train SB: {m2_tr['skin_bleed_pct']:.2f}%", f"Val SB: {m2_va['skin_bleed_pct']:.1f}%", f"dE_pal: {m2_tr['hair_dE_palette']:.2f}"], (240, 175, 70), t2_dir, "track2_gaussianhair_", t2_metrics),
            ("Track 3: Bishop 3DGS", [f"64K @ {fps_768:.1f} FPS", f"Train4 IoU: {m3_tr['hair_iou']:.3f}", f"DevVal IoU: {m3_va['hair_iou']:.3f}", f"Val SB: {m3_va['skin_bleed_pct']:.1f}%", f"LSI={phys_m['lock_separation_index']:.3f}"], (195, 130, 255), t3_dir, "track3_bishop_", t3_metrics),
        ],
        sheet_p,
    )
    shutil.copy2(sheet_p, BASELINE_DIR / f"{run_name}_proof_sheet.png")

    result = {
        "run_name": run_name,
        "character": "vela_marr",
        "seed": seed,
        "n_train_views": len(train_names),
        "train_views": train_names,
        "dev_val_views": val_names,
        "style": style.__dict__,
        "trace_meta": trace_meta,
        "sculpt_meta_best": {"best_per_view_iou": sculpt_meta["best_per_view_iou"], "best_mean_iou": sculpt_meta["best_mean_iou"]},
        "expand_meta": exp_meta,
        "timings": timings,
        "peak_vram_mb": peak_vram_mb,
        "tracks": {
            "cycles": {"train": m1_tr, "dev_val": m1_va, "per_view": t1_metrics, "color_scale": np.round(c_scale, 4).tolist()},
            "gaussian": {"train": m2_tr, "dev_val": m2_va, "per_view": t2_metrics, "ply": ply_info},
            "bishop": {"train": m3_tr, "dev_val": m3_va, "per_view": t3_metrics, "fps_768": fps_768, "cbhair": cb_info, "physics": phys_m},
        },
        "exports": {
            "ue5_abc": abc_info,
            "cbhair_kb": cb_info["size_kb"],
            "ply_mb": round(ply_p.stat().st_size / (1024 * 1024), 2),
        },
        "input_files": input_files,
        "proof_sheet": str(sheet_p),
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[GOAL00 {run_name}] DONE in {timings['total_s']}s | VRAM={peak_vram_mb}MB | T1={m1_tr['hair_iou']}/{m1_va['hair_iou']} T2={m2_tr['hair_iou']}/{m2_va['hair_iou']} T3={m3_tr['hair_iou']}/{m3_va['hair_iou']}", flush=True)
    return result


def run_thorbo_iter2(seed: int = 2026) -> dict[str, Any]:
    """Reproduce Rex Thorbo Iter 2 (4-view train + 03-04 dev-val on rexThorbo_bald) across Tracks 1, 2, 3 + UE5 .abc."""
    run_name = "thorbo_iter2"
    out_dir = RUNS_DIR / f"baseline_{run_name}"
    for sub in ("01_backbone", "02_track1_cycles", "03_track2_gaussianhair", "04_track3_hybrid"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    set_deterministic(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    rep0 = json.loads((base_th / "step0_report.json").read_text(encoding="utf-8"))
    scalp = _load_scalp(Path(rep0["canonical_scalp_npz"]))
    ff = np.load(rep0["face_fitted_npz"])
    verts = ff["verts"].astype(np.float32)
    faces = ff["faces"].astype(np.int32)
    hc = np.asarray(rep0["head_center"], dtype=np.float32)

    views_spec = [
        ("03-01-head-front", "Front (0 deg)", False),
        ("03-02-head-45-degree", "45 deg (3/4 Front)", False),
        ("03-03-head-profile", "Profile (Left)", False),
        ("03-04-head-3quarter-back", "DEV-VAL 3/4 Back", True),
        ("03-05-head-back", "Back (180 deg)", False),
    ]
    train_names = [vn for vn, _, ho in views_spec if not ho]
    val_names = [vn for vn, _, ho in views_spec if ho]

    all_vd: dict[str, dict[str, Any]] = {}
    train_views, train_refs, train_bares, train_gxy, train_gcf = [], [], [], [], []
    input_files: dict[str, str] = {
        "base_blend": rep0["aligned_blend"],
        "face_fitted_npz": rep0["face_fitted_npz"],
        "canonical_scalp_npz": rep0["canonical_scalp_npz"],
        "studio_render_cfg": rep0["studio_render_cfg"],
    }
    for vn, _, is_ho in views_spec:
        cd = rep0["cams"][vn]
        W, H = int(cd["res_w"]), int(cd["res_h"])
        input_files[f"ref_{vn}"] = cd["image_path"]
        ref_u8 = cv2.cvtColor(cv2.resize(cv2.imread(cd["image_path"], cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        bare_u8 = cv2.cvtColor(cv2.resize(cv2.imread(cd["bare_png"], cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        hm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "hair.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        sm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "skin.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        fg = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "head_silhouette.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
        if bd.shape[:2] != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
        g_xy, g_cf = extract_dog_gabor_orientation(ref_u8, hm)
        vm = CalibratedViewMask(name=vn, K=np.asarray(cd["K_res"], np.float64), R=np.asarray(cd["R"], np.float64), t=np.asarray(cd["t"], np.float64), width=W, height=H, hair_mask=hm, skin_mask=sm, bare_depth=bd)
        all_vd[vn] = {"vm": vm, "ref": ref_u8, "bare": bare_u8, "hm": hm, "sm": sm, "fg": fg, "bd": bd, "g_xy": g_xy, "g_cf": g_cf}
        if not is_ho:
            train_views.append(vm); train_refs.append(ref_u8); train_bares.append(bare_u8); train_gxy.append(g_xy); train_gcf.append(g_cf)

    t0 = time.perf_counter()
    vol, body_sdf, ear_front_pts = build_multiview_hair_volume_v3(train_views, verts, faces, scalp, grid_res=128, far_air_dilate_px=26)
    timings["volume_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    style = analyze_hairstyle_geometry(vol, scalp, train_views, train_refs, train_gxy, train_gcf, verts)
    is_spiky = style.archetype == "spiky_short"
    timings["style_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    orient_3d, conf_3d = build_3d_orientation_field_v3(vol, scalp, train_views, train_gxy, train_gcf, style, field_res=72, device=dev)
    timings["orient3d_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    ctrl_init, g_roots, g_norms, g_uv, trace_meta = trace_guides_from_strand_field_v3(
        scalp, vol, body_sdf, orient_3d, conf_3d, style, ear_front_pts, n_guides=2048, n_ctrl=8, n_eval=24, seed=seed,
    )
    timings["trace_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    sc_cfg = HairEngineV3SculptConfig(
        n_ctrl=8, n_eval=24, render_res=512, n_iters=380, lr=0.0026,
        root_radius_m=0.00135 if is_spiky else 0.00145, tip_radius_m=0.00055 if is_spiky else 0.00085,
        uv_pos_laplacian_w=190.0 if is_spiky else 500.0, uv_tan_smooth_w=0.95 if is_spiky else 1.95,
    )
    ctrl_sculpt, sculpt_meta = sculpt_guides_differentiable_v3(
        ctrl_init, g_roots, g_uv, vol, body_sdf, train_views, train_refs, train_bares, train_gxy, train_gcf, ear_front_pts, style, cfg=sc_cfg, device=dev,
    )
    timings["sculpt_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    N_STRANDS, N_KNOTS, N_SEG = 125_000, 16, 15
    strands_init, c_idx_all, c_w_all, layers_all, exp_meta = expand_4layer_salon_strands_v3(
        ctrl_sculpt, g_roots, g_norms, g_uv, scalp, vol, body_sdf, ear_front_pts, style,
        polish_views=train_views, n_strands=N_STRANDS, n_eval=N_KNOTS, n_meso_clumps=720 if is_spiky else 600, seed=seed,
    )
    timings["expand_s"] = round(time.perf_counter() - t0, 2)

    # Track 2
    t0 = time.perf_counter()
    t2_dir = out_dir / "03_track2_gaussianhair"
    strand_rgb_init, bake_info = bake_multiview_strand_albedo_v3(
        strands_init, train_views, train_refs, hc, strand_layer=layers_all, gamma_inv_cycles=1.0, fiber_var_strength=0.82 if is_spiky else 0.68, seed=seed,
    )
    glo = np.minimum(np.asarray(bake_info["gamut_lo_lin"], np.float32), 0.015)
    ghi = np.maximum(np.asarray(bake_info["gamut_hi_lin"], np.float32), 0.68)
    gamut_lo_t = torch.as_tensor(glo, device=dev, dtype=torch.float32).view(1, 1, 3)
    gamut_hi_t = torch.as_tensor(ghi, device=dev, dtype=torch.float32).view(1, 1, 3)
    rgb_mid_np = 0.5 * (strand_rgb_init[:, :-1, :] + strand_rgb_init[:, 1:, :])
    u_gam = ((torch.as_tensor(rgb_mid_np, device=dev) - gamut_lo_t) / (gamut_hi_t - gamut_lo_t).clamp(min=1e-4)).clamp(0.03, 0.97)
    albedo_logit = torch.logit(u_gam).detach().clone().requires_grad_(True)

    t_seg = torch.linspace(0.0, 1.0, N_SEG, device=dev, dtype=torch.float32)
    tip_feath = ((t_seg - 0.68) / 0.32).clamp(0.0, 1.0)
    opac_lo = (0.78 * (1.0 - tip_feath) + 0.18 * tip_feath).view(1, N_SEG)
    opac_hi = (0.98 * (1.0 - 0.08 * tip_feath)).view(1, N_SEG)
    opac_logit = torch.full((N_STRANDS, N_SEG), 1.35, device=dev, dtype=torch.float32, requires_grad=True)
    rad_log = torch.zeros((N_STRANDS, N_SEG), device=dev, dtype=torch.float32, requires_grad=True)
    rough_logit = torch.full((N_STRANDS,), -0.20, device=dev, dtype=torch.float32, requires_grad=True)

    M_g16 = build_clamped_cubic_bspline_matrix(n_ctrl=8, n_eval=N_KNOTS, device=dev)
    c_idx_t = torch.as_tensor(c_idx_all, device=dev, dtype=torch.long)
    c_w_t = torch.as_tensor(c_w_all, device=dev, dtype=torch.float32)
    s_t2_base = torch.as_tensor(strands_init, device=dev, dtype=torch.float32)
    micro_g_delta = torch.zeros((len(g_roots), 7, 3), device=dev, dtype=torch.float32, requires_grad=True)
    _, g_nb_uv = cKDTree(g_uv).query(g_uv, k=7)
    ns_l, nd_l = [], []
    for i in range(len(g_roots)):
        for j in g_nb_uv[i, 1:]:
            ns_l.append(i); nd_l.append(int(j))
    ns_t = torch.as_tensor(ns_l, device=dev, dtype=torch.long)
    nd_t = torch.as_tensor(nd_l, device=dev, dtype=torch.long)

    v_gpu = {}
    for vn, _, _ in views_spec:
        vd = all_vd[vn]; vm = vd["vm"]
        hm_b = (vd["hm"] > 0.40).astype(np.uint8)
        d_out = cv2.distanceTransform(1 - hm_b, cv2.DIST_L2, 5)
        d_in = cv2.distanceTransform(hm_b, cv2.DIST_L2, 5)
        edge_w = (1.0 + 2.0 * np.exp(-0.5 * (np.minimum(d_out, d_in) / 10.0) ** 2)).astype(np.float32)
        air_d_w = np.clip(d_out / 12.0, 0.0, 2.5).astype(np.float32)
        v_gpu[vn] = {
            "W": vm.width, "H": vm.height,
            "K": torch.as_tensor(vm.K, device=dev, dtype=torch.float32),
            "R": torch.as_tensor(vm.R, device=dev, dtype=torch.float32),
            "t": torch.as_tensor(vm.t, device=dev, dtype=torch.float32),
            "cam_pos": torch.as_tensor(-vm.R.T @ vm.t, device=dev, dtype=torch.float32),
            "ref": torch.as_tensor(vd["ref"].astype(np.float32) / 255.0, device=dev),
            "bare": torch.as_tensor(vd["bare"].astype(np.float32) / 255.0, device=dev),
            "hm": torch.as_tensor(vd["hm"], device=dev),
            "sm": torch.as_tensor(vd["sm"], device=dev),
            "bd": torch.as_tensor(vd["bd"], device=dev),
            "edge_w": torch.as_tensor(edge_w, device=dev),
            "air_w": torch.as_tensor(air_d_w, device=dev),
        }

    sdf_body_t = torch.as_tensor(body_sdf, device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    sdf_env_out_t = torch.as_tensor(np.maximum(vol.sdf_m, 0.0).astype(np.float32), device=dev).unsqueeze(0).unsqueeze(0)
    bmin_t = torch.as_tensor(vol.bbox_min, device=dev, dtype=torch.float32)
    bmax_t = torch.as_tensor(vol.bbox_max, device=dev, dtype=torch.float32)
    hc_t = torch.as_tensor(hc, device=dev, dtype=torch.float32)
    light_rig = GaussianHairLightRig()
    MAX_MICRO = 0.018

    def _build_t2_strands() -> torch.Tensor:
        d_cl = micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO)
        d_full = torch.cat([torch.zeros((len(g_roots), 1, 3), device=dev), d_cl], dim=1)
        g_disp = evaluate_bspline_strands(d_full, M_g16)
        c_disp = c_w_t[:, 0:1, None] * g_disp[c_idx_t[:, 0]] + c_w_t[:, 1:2, None] * g_disp[c_idx_t[:, 1]] + c_w_t[:, 2:3, None] * g_disp[c_idx_t[:, 2]]
        return s_t2_base + c_disp

    def _eval_t2_albedo() -> torch.Tensor:
        return (gamut_lo_t + (gamut_hi_t - gamut_lo_t) * torch.sigmoid(albedo_logit)).reshape(-1, 3)

    def _eval_t2_opac() -> torch.Tensor:
        return (opac_lo + (opac_hi - opac_lo) * torch.sigmoid(opac_logit)).reshape(-1)

    opt_t2 = torch.optim.Adam([
        {"params": [albedo_logit], "lr": 0.052},
        {"params": [opac_logit], "lr": 0.036},
        {"params": [rad_log], "lr": 0.018},
        {"params": [rough_logit], "lr": 0.020},
        {"params": [micro_g_delta], "lr": 0.0018},
    ])
    N_IT_T2 = 300
    sched_t2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t2, T_max=N_IT_T2, eta_min=0.0003)
    t_dir, t_ms = compute_hair_transmittance_multi_light(s_t2_base, hc_t, light_rig)
    prev_iou_t2 = {vn: 0.78 for vn in train_names}

    for it in range(N_IT_T2):
        opt_t2.zero_grad(set_to_none=True)
        st_cur = _build_t2_strands()
        if it > 0 and it % 75 == 0:
            with torch.no_grad():
                t_dir, t_ms = compute_hair_transmittance_multi_light(st_cur.detach(), hc_t, light_rig)
        rad_m = torch.exp(rad_log.clamp(-0.36, 0.34))
        cyl = strands_to_cylindrical_gaussians(st_cur, root_radius_m=0.00036 if is_spiky else 0.00040, tip_radius_m=0.00013 if is_spiky else 0.00017, length_scale=0.62, radius_mult=rad_m, max_radius_m=0.0015)
        col_lin = _eval_t2_albedo(); opac_p = _eval_t2_opac()
        rough_p = (0.18 + 0.44 * torch.sigmoid(rough_logit)).unsqueeze(1).expand(N_STRANDS, N_SEG).reshape(-1)
        batch_vn = [train_names[(it * 2) % len(train_names)], train_names[(it * 2 + 1) % len(train_names)]]
        l_tot = torch.zeros((), device=dev); w_sum = 0.0
        for vn in batch_vn:
            vp = v_gpu[vn]
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, col_lin, rough_p, vp["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, opac_p, rad, vp["bare"], vp["bd"], head_margin=0.0018, depth_tau=0.0022)
            hm, sm, ref = vp["hm"], vp["sm"], vp["ref"]
            h_a = hm.sum().clamp(min=1.0)
            l_l1 = ((img_p - ref).abs().mean(dim=-1) * hm).sum() / h_a
            l_ssim = compute_ssim_loss(img_p * hm.unsqueeze(-1), ref * hm.unsqueeze(-1))
            l_tex = _multiscale_perceptual_patch_loss(img_p, ref, hm)
            vb = float(np.clip(1.0 + 3.0 * max(0.0, 0.90 - prev_iou_t2[vn]), 1.0, 1.85))
            w_sum += vb
            inter = (alp_p * hm).sum()
            union = (alp_p + hm - alp_p * hm).sum().clamp(min=1.0)
            l_recall = (F.relu(hm - alp_p) * vp["edge_w"]).sum() / h_a
            l_sil = (1.0 - inter / union) + 0.95 * ((alp_p - hm).abs() * vp["edge_w"]).mean() + 0.48 * l_recall
            l_skin = (alp_p * sm).sum() / sm.sum().clamp(min=1.0)
            l_air = (alp_p * (1.0 - hm).clamp(0.0, 1.0) * (0.55 + 0.45 * vp["air_w"])).sum() / h_a
            l_tot = l_tot + vb * (3.6 * l_l1 + 0.70 * l_ssim + 0.95 * l_tex + 3.6 * l_sil + 22.0 * l_skin + 7.2 * l_air)
            with torch.no_grad():
                pb = alp_p > 0.35; hb = hm > 0.50
                prev_iou_t2[vn] = 0.7 * prev_iou_t2[vn] + 0.3 * float((pb & hb).sum().item()) / float(max((pb | hb).sum().item(), 1))

        d2_g = micro_g_delta[:, 2:, :] - 2.0 * micro_g_delta[:, 1:-1, :] + micro_g_delta[:, :-2, :]
        l_reg = (
            (albedo_logit[:, 1:, :] - albedo_logit[:, :-1, :]).pow(2).mean() * 0.025
            + (opac_logit[:, 1:] - opac_logit[:, :-1]).pow(2).mean() * 0.025
            + micro_g_delta.pow(2).mean() * 24.0 + d2_g.pow(2).mean() * (140.0 if is_spiky else 240.0)
            + (micro_g_delta[ns_t] - micro_g_delta[nd_t]).pow(2).mean() * (110.0 if is_spiky else 320.0)
        )
        p_sub = st_cur[::6, 1:, :].reshape(-1, 3)
        rel = (p_sub - bmin_t.view(1, 3)) / (bmax_t - bmin_t).clamp(min=1e-6).view(1, 3)
        g_zyx = torch.stack([rel[:, 2], rel[:, 1], rel[:, 0]], dim=-1) * 2.0 - 1.0
        sdf_b = F.grid_sample(sdf_body_t, g_zyx.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        env_o = F.grid_sample(sdf_env_out_t, g_zyx.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        l_pen = F.relu(0.0018 - sdf_b).pow(2).mean() * 4200.0 + F.relu(env_o - 0.006).pow(2).mean() * 190.0
        loss = l_tot / max(w_sum, 1.0) + l_reg + l_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_([micro_g_delta], max_norm=0.20)
        opt_t2.step(); sched_t2.step()

    t2_metrics: dict[str, Any] = {}
    with torch.no_grad():
        st_fin = _build_t2_strands()
        t_dir, t_ms = compute_hair_transmittance_multi_light(st_fin, hc_t, light_rig)
        rad_m = torch.exp(rad_log.clamp(-0.36, 0.34))
        cyl_fin = strands_to_cylindrical_gaussians(st_fin, root_radius_m=0.00036 if is_spiky else 0.00040, tip_radius_m=0.00013 if is_spiky else 0.00017, length_scale=0.62, radius_mult=rad_m, max_radius_m=0.0015)
        col_fin = _eval_t2_albedo(); opac_fin = _eval_t2_opac()
        rough_fin = (0.18 + 0.44 * torch.sigmoid(rough_logit)).unsqueeze(1).expand(N_STRANDS, N_SEG).reshape(-1)
        for vn, _, _ in views_spec:
            vp = v_gpu[vn]; vd = all_vd[vn]
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl_fin, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(cyl_fin.means, cyl_fin.tangents, col_fin, rough_fin, vp["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, opac_fin, rad, vp["bare"], vp["bd"], head_margin=0.0018, depth_tau=0.0022)
            im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            al_np = alp_p.clamp(0.0, 1.0).cpu().numpy()
            cv2.imwrite(str(t2_dir / f"track2_gaussianhair_{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
            np.save(t2_dir / f"track2_alpha_{vn}.npy", al_np.astype(np.float16))
            t2_metrics[vn] = _eval_view_legacy(im_u8, vd["ref"], al_np, vd["hm"], vd["sm"], vd["fg"], vd["bd"])
        g_ctrl_refined = ctrl_sculpt.copy()
        g_ctrl_refined[:, 1:, :] += micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO).detach().cpu().numpy()
        st_fin_np = st_fin.cpu().numpy().astype(np.float32)
        col_fin_np = col_fin.reshape(N_STRANDS, N_SEG, 3).cpu().numpy().astype(np.float32)
        opac_fin_np = opac_fin.reshape(N_STRANDS, N_SEG).cpu().numpy().astype(np.float32)
        rad_m_np = rad_m.cpu().numpy().astype(np.float32)
        rough_fin_np = rough_fin.reshape(N_STRANDS, N_SEG).cpu().numpy().astype(np.float32)
        rgb_ply = compute_gaussian_hair_scattering(cyl_fin.means, cyl_fin.tangents, col_fin, rough_fin, v_gpu["03-01-head-front"]["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
        ply_p = t2_dir / "thorbo_iter2_track2_gaussianhair.ply"
        ply_info = export_gaussian_hair_ply(ply_p, cyl_fin, rgb_ply, opac_fin)
    timings["track2_s"] = round(time.perf_counter() - t0, 2)

    # Track 3
    t0 = time.perf_counter()
    t3_dir = out_dir / "04_track3_hybrid"
    N_T3 = 64_000
    sel_t3 = np.linspace(0, N_STRANDS - 1, N_T3, dtype=np.int64)
    g_rest_16_np = _reparam_uniform_guides(evaluate_bspline_strands(torch.as_tensor(g_ctrl_refined, device=dev, dtype=torch.float32), M_g16).cpu().numpy(), default_dir=(0.0, 0.0, 1.0))
    g_rest_16 = torch.as_tensor(g_rest_16_np, device=dev, dtype=torch.float32)
    g_albedo = np.zeros((len(g_roots), 3), dtype=np.float32)
    c_al_np = col_fin_np.mean(axis=1); c_rg_np = rough_fin_np.mean(axis=1)
    cnt_g = np.bincount(c_idx_all[:, 0], minlength=len(g_roots)).astype(np.float32)
    for ch in range(3):
        g_albedo[:, ch] = np.bincount(c_idx_all[:, 0], weights=c_al_np[:, ch], minlength=len(g_roots)) / np.maximum(cnt_g, 1.0)
    g_rough = np.bincount(c_idx_all[:, 0], weights=c_rg_np, minlength=len(g_roots)) / np.maximum(cnt_g, 1.0)
    cb_info = save_unified_cbhair_v2(
        t3_dir / "thorbo_iter2_unified.cbhair",
        guide_ctrl=g_ctrl_refined.astype(np.float32), guide_roots=g_roots, guide_normals=g_norms, guide_uv=g_uv,
        guide_albedo_lin=g_albedo, guide_roughness=g_rough.astype(np.float32), head_center=hc, part_x_m=float(style.part_x_m),
        metadata={"archetype": style.archetype, "version": "baseline_goal00_thorbo_iter2"},
    )
    t3_metrics: dict[str, Any] = {}
    with torch.no_grad():
        st_t3 = st_fin[sel_t3]; c_idx_t3 = c_idx_t[sel_t3]; c_w_t3 = c_w_t[sel_t3]
        g_interp_t3 = c_w_t3[:, 0:1, None] * g_rest_16[c_idx_t3[:, 0]] + c_w_t3[:, 1:2, None] * g_rest_16[c_idx_t3[:, 1]] + c_w_t3[:, 2:3, None] * g_rest_16[c_idx_t3[:, 2]]
        child_off_t3 = st_t3 - g_interp_t3
        al_t3 = col_fin.reshape(N_STRANDS, N_SEG, 3)[sel_t3].reshape(-1, 3)
        rg_t3 = rough_fin.reshape(N_STRANDS, N_SEG)[sel_t3].reshape(-1)
        op_t3 = opac_fin.reshape(N_STRANDS, N_SEG)[sel_t3]
        rm_t3 = rad_m[sel_t3]
        td3, tm3 = compute_hair_transmittance_multi_light(st_t3, hc_t, light_rig)
        bg_rest = strands_to_bishop_coupled_gaussians(st_t3, root_radius_m=0.00042 if is_spiky else 0.00046, tip_radius_m=0.00015 if is_spiky else 0.00020, ribbon_aspect=1.15 if is_spiky else 1.30, radius_mult=rm_t3, max_radius_m=0.0017)
        for vn, _, _ in views_spec:
            vp = v_gpu[vn]; vd = all_vd[vn]
            xy, depth, conic, rad, _ = project_bishop_coupled_gaussians(bg_rest, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(bg_rest.means, bg_rest.tangents, al_t3, rg_t3, vp["cam_pos"], light_rig, t_dir_lights=td3, t_ms_lights=tm3, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, op_t3.reshape(-1), rad, vp["bare"], vp["bd"], head_margin=0.0018, depth_tau=0.0022)
            im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            al_np = alp_p.clamp(0.0, 1.0).cpu().numpy()
            cv2.imwrite(str(t3_dir / f"track3_bishop_{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
            np.save(t3_dir / f"track3_alpha_{vn}.npy", al_np.astype(np.float16))
            t3_metrics[vn] = _eval_view_legacy(im_u8, vd["ref"], al_np, vd["hm"], vd["sm"], vd["fg"], vd["bd"])

        g_rest_loc = (g_rest_16_np - hc[None, None, :]).astype(np.float32)
        g_side_i = np.ones(len(g_roots), dtype=np.int32)
        caps = _build_capsules(hc, male=True)
        c_cfg = calibrate_cosserat_config_for_hairstyle(g_rest_loc, archetype=style.archetype)
        clip_r = synthesize_8regime_locomotion_clip("idle_breathe", n_frames=60, intensity=0.0, seed=1)
        clip_w = synthesize_8regime_locomotion_clip("curl_turbulent_wind", n_frames=60, intensity=1.2, seed=42)
        pos_h, _, _ = simulate_admm_cosserat_guides_torch(g_rest_loc, [clip_r, clip_w], head_center=hc, guide_side=g_side_i, capsules=caps, cfg=c_cfg, device=dev)
        phys_m = measure_motion_realism_metrics(g_rest_loc, pos_h[0].cpu().numpy(), pos_h[1].cpu().numpy())

        nbr_i_np, rest_nd_np = build_transverse_neighbor_rest_graph(g_rest_16_np, k_nbr=4)
        nbr_i_t = torch.as_tensor(nbr_i_np, device=dev, dtype=torch.long)
        rest_nd_t = torch.as_tensor(rest_nd_np, device=dev, dtype=torch.float32)
        tx_cache = AmortizedHairTransmittanceCache(light_rig, ema_alpha=0.65, update_every=2)
        vp_45 = v_gpu["03-02-head-45-degree"]
        ms_list = []
        for fi in range(20):
            f_i = (fi * 3) % 60
            t_f0 = time.perf_counter()
            g_w = pos_h[1, f_i] + hc_t.view(1, 1, 3)
            st_w, q_w = expand_cbhair_guides_to_strands_torch(g_w, g_rest_16, c_idx_t3, c_w_t3, child_off_t3)
            eps_g = compute_transverse_lock_strain_torch(g_w, nbr_i_t, rest_nd_t)
            eps_c = c_w_t3[:, 0:1] * eps_g[c_idx_t3[:, 0]] + c_w_t3[:, 1:2] * eps_g[c_idx_t3[:, 1]] + c_w_t3[:, 2:3] * eps_g[c_idx_t3[:, 2]]
            td_w, tm_w = tx_cache.update(st_w, hc_t)
            bg_w = strands_to_bishop_coupled_gaussians(st_w, q_bishop=q_w, strain_per_seg=eps_c, root_radius_m=0.00042, tip_radius_m=0.00015, ribbon_aspect=1.15, max_strain_widen=0.22, radius_mult=rm_t3, max_radius_m=0.0017)
            xy, d, co, ra, _ = project_bishop_coupled_gaussians(bg_w, vp_45["K"], vp_45["R"], vp_45["t"], vp_45["W"], vp_45["H"])
            rgb_w = compute_gaussian_hair_scattering(bg_w.means, bg_w.tangents, al_t3, rg_t3, vp_45["cam_pos"], light_rig, t_dir_lights=td_w, t_ms_lights=tm_w, output_srgb=True)
            _im, _ = rasterize_cylindrical_hair(xy, d, co, rgb_w, (op_t3 * (1.0 - 0.12 * eps_c)).reshape(-1), ra, vp_45["bare"], vp_45["bd"], head_margin=0.0018, depth_tau=0.0022)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            if fi >= 3:
                ms_list.append((time.perf_counter() - t_f0) * 1000.0)
        fps_768 = round(1000.0 / max(float(np.mean(ms_list)), 1e-3), 2)
    timings["track3_s"] = round(time.perf_counter() - t0, 2)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
    del opt_t2, sched_t2, st_fin, cyl_fin, col_fin, opac_fin, rough_fin, rad_m, s_t2_base, v_gpu
    del albedo_logit, opac_logit, rad_log, rough_logit, micro_g_delta, st_t3, bg_rest, pos_h
    _cleanup_cuda()

    # Track 1 Cycles (matching iter2 THICK + occupancy radius transfer + 2-step recal!)
    t0 = time.perf_counter()
    t1_dir = out_dir / "02_track1_cycles"
    t2_al_knots = np.empty((N_STRANDS, N_KNOTS, 3), dtype=np.float32)
    t2_al_knots[:, 0, :] = col_fin_np[:, 0, :] * 0.65
    t2_al_knots[:, 1:-1, :] = 0.5 * (col_fin_np[:, :-1, :] + col_fin_np[:, 1:, :])
    t2_al_knots[:, -1, :] = col_fin_np[:, -1, :] * 1.10
    baked_cycles, bake_info2 = bake_multiview_strand_albedo_v3(
        st_fin_np, train_views, train_refs, hc, strand_layer=layers_all, gamma_inv_cycles=0.92, fiber_var_strength=0.72, seed=seed,
    )
    strand_rgb_cycles = np.clip(0.58 * t2_al_knots + 0.42 * baked_cycles, 0.012, 0.96).astype(np.float32)
    op_k = np.empty((N_STRANDS, N_KNOTS), dtype=np.float32)
    op_k[:, 0] = opac_fin_np[:, 0]; op_k[:, 1:-1] = 0.5 * (opac_fin_np[:, :-1] + opac_fin_np[:, 1:]); op_k[:, -1] = opac_fin_np[:, -1]
    rm_k = np.empty((N_STRANDS, N_KNOTS), dtype=np.float32)
    rm_k[:, 0] = rad_m_np[:, 0]; rm_k[:, 1:-1] = 0.5 * (rad_m_np[:, :-1] + rad_m_np[:, 1:]); rm_k[:, -1] = rad_m_np[:, -1]
    keep_m = (opac_fin_np.mean(axis=1) >= 0.42) & (opac_fin_np[:, -3:].mean(axis=1) >= 0.22)
    if int(keep_m.sum()) < 30_000:
        keep_m = opac_fin_np.mean(axis=1) >= float(np.percentile(opac_fin_np.mean(axis=1), 20.0))
    rscale_k = np.clip(np.power(op_k / 0.85, 0.85) * rm_k, 0.18, 1.55).astype(np.float16)[keep_m]
    strands_npz = t1_dir / "thorbo_iter2_track1_125k.npz"
    np.savez_compressed(
        strands_npz, strands=st_fin_np[keep_m], strand_rgb_lin=strand_rgb_cycles[keep_m].astype(np.float16),
        strand_radius_scale=rscale_k, child_guide_idx=c_idx_all[keep_m], child_guide_w=c_w_all[keep_m], strand_layer=layers_all[keep_m],
    )
    med_lin = bake_info2["median_lin"]
    c_scale = np.array([0.62, 0.54, 0.44], dtype=np.float64)
    base_hmat = {
        "root_rgb_lin": [max(0.02, c * 0.55) for c in med_lin],
        "mid_rgb_lin": med_lin,
        "tip_rgb_lin": [min(0.92, c * 1.18) for c in med_lin],
        "color_scale": c_scale.tolist(),
        "roughness": 0.27, "radial_roughness": 0.34, "coat": 0.02, "cuticle_angle_deg": 2.0,
        "random_color": 0.06, "root_radius_m": 0.000096, "tip_radius_m": 0.000036,
        "color_saturation": 1.28, "curve_shape": "THICK", "curve_subdivisions": 3,
    }
    for cal_step in (1, 2):
        cal_cfg = {
            "in_blend": rep0["aligned_blend"], "studio_cfg_json": rep0["studio_render_cfg"],
            "strands_npz": str(strands_npz), "out_dir": str(t1_dir),
            "res": 448, "samples": 24, "prefix": f"cal_p{cal_step}", "use_point_color": True,
            "view_names": train_names, "hair_material": dict(base_hmat, color_scale=c_scale.tolist()),
        }
        _run_blender_cycles(cal_cfg, t1_dir)
        ratios = []
        for vn in train_names:
            vd = all_vd[vn]; H_v, W_v = vd["hm"].shape[:2]
            pi = cv2.cvtColor(cv2.imread(str(t1_dir / f"cal_p{cal_step}_{vn}.png")), cv2.COLOR_BGR2RGB)
            pm = cv2.imread(str(t1_dir / f"cal_p{cal_step}_mask_{vn}.png"), 0)
            pi_r = cv2.resize(pi, (W_v, H_v), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            pm_r = cv2.resize(pm, (W_v, H_v), interpolation=cv2.INTER_AREA) > 96
            ov = pm_r & (vd["hm"] > 0.65)
            if int(ov.sum()) > 200:
                r_lin = _srgb_to_lin(vd["ref"][ov].astype(np.float32) / 255.0)
                p_lin = _srgb_to_lin(pi_r[ov])
                ratio = np.median(r_lin, axis=0) / np.maximum(np.median(p_lin, axis=0), 0.015)
                ratios.append(np.power(np.clip(ratio, 0.45, 2.5), 0.85))
        if ratios:
            c_raw = c_scale * np.median(ratios, axis=0)
            c_lum = float(np.mean(c_raw))
            c_scale = np.clip(c_lum * np.clip(c_raw / max(c_lum, 1e-4), 0.82, 1.24), 0.36, 2.40)

    fin_cfg = {
        "in_blend": rep0["aligned_blend"], "studio_cfg_json": rep0["studio_render_cfg"],
        "strands_npz": str(strands_npz), "out_dir": str(t1_dir),
        "res": 768, "samples": 64, "prefix": "track1_cycles", "use_point_color": True,
        "view_names": [vn for vn, _, _ in views_spec],
        "out_blend": str(t1_dir / "thorbo_iter2_track1_125k_cycles.blend"),
        "hair_material": dict(base_hmat, color_scale=np.round(c_scale, 4).tolist()),
    }
    _run_blender_cycles(fin_cfg, t1_dir)
    t1_metrics: dict[str, Any] = {}
    for vn, _, _ in views_spec:
        vd = all_vd[vn]
        pr = cv2.cvtColor(cv2.imread(str(t1_dir / f"track1_cycles_{vn}.png")), cv2.COLOR_BGR2RGB)
        pm = cv2.imread(str(t1_dir / f"track1_cycles_mask_{vn}.png"), 0).astype(np.float32) / 255.0
        t1_metrics[vn] = _eval_view_legacy(pr, vd["ref"], pm, vd["hm"], vd["sm"], vd["fg"], vd["bd"])
    timings["track1_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    abc_p = out_dir / "thorbo_iter2_ue5_groom.abc"
    abc_info = export_ue_groom_alembic(
        abc_p, guide_strands=g_rest_16_np, render_strands=st_fin_np[keep_m],
        guide_uv=g_uv, render_uv=g_uv[c_idx_all[keep_m, 0]],
        guide_rgb=np.broadcast_to(g_albedo[:, None, :], (len(g_roots), N_KNOTS, 3)),
        render_rgb=strand_rgb_cycles[keep_m], root_width_m=0.00014, tip_width_m=0.00004,
    )
    timings["export_abc_s"] = round(time.perf_counter() - t0, 2)
    timings["total_s"] = round(time.perf_counter() - t_start, 2)

    m1_tr, m1_va = _summarize_split(t1_metrics, train_names), _summarize_split(t1_metrics, val_names)
    m2_tr, m2_va = _summarize_split(t2_metrics, train_names), _summarize_split(t2_metrics, val_names)
    m3_tr, m3_va = _summarize_split(t3_metrics, train_names), _summarize_split(t3_metrics, val_names)

    sheet_p = out_dir / "proof_sheet.png"
    _make_proof_sheet(
        f"Goal 00 Baseline Repro — Rex Thorbo Iter 2 (4-View Train + Dev-Val 03-04, seed={seed})",
        views_spec, all_vd,
        [
            ("Track 1: 125K Cycles", [f"Train4 IoU: {m1_tr['hair_iou']:.3f}", f"DevVal IoU: {m1_va['hair_iou']:.3f}", f"Train SB: {m1_tr['skin_bleed_pct']:.2f}%", f"Val SB: {m1_va['skin_bleed_pct']:.1f}%", f"dE_pal: {m1_tr['hair_dE_palette']:.2f}"], (90, 210, 150), t1_dir, "track1_cycles_", t1_metrics),
            ("Track 2: Cyl 3DGS", [f"Train4 IoU: {m2_tr['hair_iou']:.3f}", f"DevVal IoU: {m2_va['hair_iou']:.3f}", f"Train SB: {m2_tr['skin_bleed_pct']:.2f}%", f"Val SB: {m2_va['skin_bleed_pct']:.1f}%", f"dE_pal: {m2_tr['hair_dE_palette']:.2f}"], (240, 175, 70), t2_dir, "track2_gaussianhair_", t2_metrics),
            ("Track 3: Bishop 3DGS", [f"64K @ {fps_768:.1f} FPS", f"Train4 IoU: {m3_tr['hair_iou']:.3f}", f"DevVal IoU: {m3_va['hair_iou']:.3f}", f"Val SB: {m3_va['skin_bleed_pct']:.1f}%", f"LSI={phys_m['lock_separation_index']:.3f}"], (195, 130, 255), t3_dir, "track3_bishop_", t3_metrics),
        ],
        sheet_p,
    )
    shutil.copy2(sheet_p, BASELINE_DIR / f"{run_name}_proof_sheet.png")

    result = {
        "run_name": run_name,
        "character": "rex_thorbo",
        "seed": seed,
        "n_train_views": len(train_names),
        "train_views": train_names,
        "dev_val_views": val_names,
        "style": style.__dict__,
        "trace_meta": trace_meta,
        "sculpt_meta_best": {"best_per_view_iou": sculpt_meta["best_per_view_iou"], "best_mean_iou": sculpt_meta["best_mean_iou"]},
        "expand_meta": exp_meta,
        "kept_strands_t1": int(keep_m.sum()),
        "timings": timings,
        "peak_vram_mb": peak_vram_mb,
        "tracks": {
            "cycles": {"train": m1_tr, "dev_val": m1_va, "per_view": t1_metrics, "color_scale": np.round(c_scale, 4).tolist()},
            "gaussian": {"train": m2_tr, "dev_val": m2_va, "per_view": t2_metrics, "ply": ply_info},
            "bishop": {"train": m3_tr, "dev_val": m3_va, "per_view": t3_metrics, "fps_768": fps_768, "cbhair": cb_info, "physics": phys_m},
        },
        "exports": {
            "ue5_abc": abc_info,
            "cbhair_kb": cb_info["size_kb"],
            "ply_mb": round(ply_p.stat().st_size / (1024 * 1024), 2),
        },
        "input_files": input_files,
        "proof_sheet": str(sheet_p),
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[GOAL00 {run_name}] DONE in {timings['total_s']}s | VRAM={peak_vram_mb}MB | T1={m1_tr['hair_iou']}/{m1_va['hair_iou']} T2={m2_tr['hair_iou']}/{m2_va['hair_iou']} T3={m3_tr['hair_iou']}/{m3_va['hair_iou']}", flush=True)
    return result


def run_thorbo_v5_hair_beard(seed: int = 2026) -> dict[str, Any]:
    """Reproduce Rex Thorbo v5 (ear-registered clean-shaven v5 base + 125K spiky hair + 52K 3D beard)."""
    run_name = "thorbo_v5_hair_beard"
    out_dir = RUNS_DIR / f"baseline_{run_name}"
    for sub in ("02_track1_cycles", "03_track2_gaussianhair", "04_track3_hybrid"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    set_deterministic(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    rex_v5 = REF_MOPPET / "out" / "rexThorbo_bald_clean_v5"
    v5_base = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo_v5_hair_beard" / "00_base"
    rex_refs = Path(r"C:\Users\user\AppData\Local\Comfy-Desktop\ComfyUI-Shared\input\characters\rex_thorbo")
    rcfg_5_p = v5_base / "studio_render_cfg_5view.json"
    rcfg_5 = json.loads(rcfg_5_p.read_text(encoding="utf-8"))
    ff_p = rex_v5 / "02_face" / "face_fitted.npz"
    ff = np.load(ff_p)
    verts = ff["verts"].astype(np.float32)
    faces = ff["faces"].astype(np.int32)
    hw = ff["head_weight"].astype(np.float32)
    hc = np.asarray(rcfg_5["head_center"], dtype=np.float32)

    ms_p = REPO_ROOT / "assets" / "scalp" / "canonical_scalp_male_v2.npz"
    ms = np.load(ms_p, allow_pickle=True)
    full_vert_is_scalp = ms["full_vert_is_scalp"].astype(bool)
    full_face_is_scalp = ms["full_face_is_scalp"].astype(bool)
    ear_pinna_mask = ms["ear_pinna_mask"].astype(bool)
    v_norms = compute_vertex_normals(verts, faces).astype(np.float32)
    sv_idx = np.nonzero(full_vert_is_scalp)[0]
    sv_world = verts[sv_idx].astype(np.float32)
    sn_world = v_norms[sv_idx].astype(np.float32)
    old_to_new = np.full(len(verts), -1, dtype=np.int32)
    old_to_new[sv_idx] = np.arange(len(sv_idx), dtype=np.int32)
    sf_local = old_to_new[faces[full_face_is_scalp]]
    sf_local = sf_local[np.all(sf_local >= 0, axis=1)].astype(np.int32)
    v0, v1, v2 = sv_world[sf_local[:, 0]], sv_world[sf_local[:, 1]], sv_world[sf_local[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).astype(np.float32)
    tri_w = tri_areas / max(float(tri_areas.sum()), 1e-8)
    sv_uv = cranial_points_to_canonical_uv(sv_world, hc)
    sv_prob = ms["scalp_prob"].astype(np.float32) if len(ms["scalp_prob"]) == len(sv_idx) else np.ones(len(sv_idx), np.float32)
    sv_feather = ms["hairline_feather"].astype(np.float32) if len(ms["hairline_feather"]) == len(sv_idx) else np.ones(len(sv_idx), np.float32)
    front_sv = sv_world[sv_world[:, 1] < np.percentile(sv_world[:, 1], 18.0)]
    hl_z_front = float(np.median(front_sv[:, 2])) if len(front_sv) else float(sv_world[:, 2].min())
    scalp = CanonicalScalpMap(
        head_center=hc, scalp_verts_world=sv_world, scalp_normals_world=sn_world,
        scalp_uv=sv_uv, scalp_prob=sv_prob, scalp_faces=sf_local, scalp_tri_weights=tri_w,
        full_vert_is_scalp=full_vert_is_scalp, full_face_is_scalp=full_face_is_scalp,
        uv_occupancy_grid=ms["uv_occupancy_grid"].astype(np.float32),
        uv_resolution=int(ms["uv_occupancy_grid"].shape[0]),
        scalp_surface_area_cm2=float(tri_areas.sum() * 1e4),
        hairline_z_front=hl_z_front, ear_pinna_mask=ear_pinna_mask, hairline_feather=sv_feather, gender="male",
    )

    views_spec = [
        ("03-01-head-front", "Front (0 deg)", False),
        ("03-02-head-45-degree", "45 deg (3/4 Front)", False),
        ("03-03-head-profile", "Profile (Left)", False),
        ("03-04-head-3quarter-back", "DEV-VAL 3/4 Back", True),
        ("03-05-head-back", "Back (180 deg)", False),
    ]
    train_names = [vn for vn, _, ho in views_spec if not ho]
    val_names = [vn for vn, _, ho in views_spec if ho]

    RES = 768
    all_vd: dict[str, dict[str, Any]] = {}
    train_views, train_refs, train_bares, train_gxy, train_gcf = [], [], [], [], []
    beard_views = []
    input_files: dict[str, str] = {
        "base_blend": rcfg_5["in_blend"],
        "face_fitted_npz": str(ff_p),
        "scalp_template_npz": str(ms_p),
        "studio_render_cfg": str(rcfg_5_p),
    }
    for vn, _, is_ho in views_spec:
        cd = rcfg_5["views"][vn]
        sc_f = float(RES) / float(cd["width"])
        K_res = np.asarray(cd["K"], np.float64).copy(); K_res[0, :] *= sc_f; K_res[1, :] *= sc_f
        R_m = np.asarray(cd["R"], np.float64); t_m = np.asarray(cd["t"], np.float64)
        ref_p = rex_refs / f"{vn}.png"
        input_files[f"ref_{vn}"] = str(ref_p)
        ref_u8 = cv2.cvtColor(cv2.resize(cv2.imread(str(ref_p)), (RES, RES), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        bare_u8 = cv2.cvtColor(cv2.imread(str(v5_base / "bare_renders" / f"bare_{vn}.png")), cv2.COLOR_BGR2RGB)
        bd = np.load(v5_base / "bare_renders" / f"bare_{vn}_depth.npy").astype(np.float32)
        mdir = v5_base / "masks_v3" / vn
        hm = cv2.resize(cv2.imread(str(mdir / "hair.png"), 0), (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        sm = cv2.resize(cv2.imread(str(mdir / "skin.png"), 0), (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        fg = cv2.resize(cv2.imread(str(mdir / "head_silhouette.png"), 0), (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        g_xy, g_cf = extract_dog_gabor_orientation(ref_u8, hm)
        vm = CalibratedViewMask(name=vn, K=K_res, R=R_m, t=t_m, width=RES, height=RES, hair_mask=hm, skin_mask=sm, bare_depth=bd)
        all_vd[vn] = {"vm": vm, "ref": ref_u8, "bare": bare_u8, "hm": hm, "sm": sm, "fg": fg, "bd": bd, "g_xy": g_xy, "g_cf": g_cf}
        if not is_ho:
            train_views.append(vm); train_refs.append(ref_u8); train_bares.append(bare_u8); train_gxy.append(g_xy); train_gcf.append(g_cf)
        if vn in ("03-01-head-front", "03-02-head-45-degree", "03-03-head-profile"):
            beard_views.append({"K": K_res, "R": R_m, "t": t_m, "ref_bearded_rgb": ref_u8, "bare_clean_rgb": bare_u8, "bare_depth": bd})

    # 3D Beard (matching 01b script: 52,000 strands)
    t0 = time.perf_counter()
    lm_map = json.loads((rex_v5 / "01_base" / "landmark_map.json").read_text(encoding="utf-8"))
    f_ids = np.asarray(lm_map["face_idx"], dtype=np.int64)
    bary = np.asarray(lm_map["bary"], dtype=np.float64)
    lm_verts_w = (verts[faces[f_ids]] * bary[:, :, None]).sum(axis=1)
    beard_res = generate_3d_beard_strands_from_refs(
        verts, faces, hw, lm_verts_w, beard_views,
        n_strands=52_000, n_pts=6, chin_len_m=0.0105, cheek_len_m=0.0065, neck_len_m=0.0036,
        salt_pepper_boost=1.05, seed=seed,
    )
    beard_npz = out_dir / "02_track1_cycles" / "thorbo_v5_beard_52k.npz"
    np.savez_compressed(beard_npz, strands=beard_res["strands"], strand_rgb_lin=beard_res["strand_rgb_lin"].astype(np.float16))
    timings["beard_s"] = round(time.perf_counter() - t0, 2)

    # Backbone
    t0 = time.perf_counter()
    vol_raw, body_sdf, ear_front_pts = build_multiview_hair_volume_v3(train_views, verts, faces, scalp, grid_res=128, far_air_dilate_px=30)
    vol = carve_superellipse_acceptance_volume(vol_raw, verts, ear_pinna_mask=scalp.ear_pinna_mask, train_views=None, superellipse_p=2.25, center_y_offset_m=+0.025, bilateral_ear_tuck=False)
    timings["volume_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    style = analyze_hairstyle_geometry(vol, scalp, train_views, train_refs, train_gxy, train_gcf, verts)
    timings["style_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    orient_3d, conf_3d = build_3d_orientation_field_v3(vol, scalp, train_views, train_gxy, train_gcf, style, field_res=72, device=dev)
    timings["orient3d_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    ctrl_init, g_roots, g_norms, g_uv, trace_meta = trace_guides_from_strand_field_v3(
        scalp, vol, body_sdf, orient_3d, conf_3d, style, ear_front_pts, n_guides=2048, n_ctrl=8, n_eval=24, seed=seed,
    )
    timings["trace_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    sc_cfg = HairEngineV3SculptConfig(
        n_ctrl=8, n_eval=24, render_res=512, n_iters=320, lr=0.0026,
        root_radius_m=0.00145, tip_radius_m=0.00078, uv_pos_laplacian_w=420.0, uv_tan_smooth_w=1.55,
    )
    ctrl_sculpt, sculpt_meta = sculpt_guides_differentiable_v3(
        ctrl_init, g_roots, g_uv, vol, body_sdf, train_views, train_refs, train_bares, train_gxy, train_gcf, ear_front_pts, style, cfg=sc_cfg, device=dev,
    )
    timings["sculpt_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    N_STRANDS, N_KNOTS, N_SEG = 125_000, 16, 15
    strands_init, c_idx_all, c_w_all, layers_all, exp_meta = expand_4layer_salon_strands_v3(
        ctrl_sculpt, g_roots, g_norms, g_uv, scalp, vol, body_sdf, ear_front_pts, style,
        polish_views=train_views, n_strands=N_STRANDS, n_eval=N_KNOTS, n_meso_clumps=220, seed=seed,
    )
    timings["expand_s"] = round(time.perf_counter() - t0, 2)

    # Track 2
    t0 = time.perf_counter()
    t2_dir = out_dir / "03_track2_gaussianhair"
    strand_rgb_init, bake_info = bake_multiview_strand_albedo_v3(
        strands_init, train_views, train_refs, hc, strand_layer=layers_all, gamma_inv_cycles=1.0, fiber_var_strength=0.72, seed=seed,
    )
    gamut_lo_t = torch.as_tensor(bake_info["gamut_lo_lin"], device=dev, dtype=torch.float32).view(1, 1, 3)
    gamut_hi_t = torch.as_tensor(bake_info["gamut_hi_lin"], device=dev, dtype=torch.float32).view(1, 1, 3)
    rgb_mid_np = 0.5 * (strand_rgb_init[:, :-1, :] + strand_rgb_init[:, 1:, :])
    u_gam = ((torch.as_tensor(rgb_mid_np, device=dev) - gamut_lo_t) / (gamut_hi_t - gamut_lo_t).clamp(min=1e-4)).clamp(0.03, 0.97)
    albedo_logit = torch.logit(u_gam).detach().clone().requires_grad_(True)
    t_seg = torch.linspace(0.0, 1.0, N_SEG, device=dev, dtype=torch.float32)
    tip_feath = ((t_seg - 0.72) / 0.28).clamp(0.0, 1.0)
    opac_lo = (0.78 * (1.0 - tip_feath) + 0.18 * tip_feath).view(1, N_SEG)
    opac_hi = (0.98 * (1.0 - 0.08 * tip_feath)).view(1, N_SEG)
    opac_logit = torch.full((N_STRANDS, N_SEG), 1.35, device=dev, dtype=torch.float32, requires_grad=True)
    rad_log = torch.zeros((N_STRANDS, N_SEG), device=dev, dtype=torch.float32, requires_grad=True)
    rough_logit = torch.full((N_STRANDS,), -0.45, device=dev, dtype=torch.float32, requires_grad=True)

    M_g16 = build_clamped_cubic_bspline_matrix(n_ctrl=8, n_eval=N_KNOTS, device=dev)
    c_idx_t = torch.as_tensor(c_idx_all, device=dev, dtype=torch.long)
    c_w_t = torch.as_tensor(c_w_all, device=dev, dtype=torch.float32)
    s_t2_base = torch.as_tensor(strands_init, device=dev, dtype=torch.float32)
    micro_g_delta = torch.zeros((len(g_roots), 7, 3), device=dev, dtype=torch.float32, requires_grad=True)
    _, g_nb_uv = cKDTree(g_uv).query(g_uv, k=7)
    ns_l, nd_l = [], []
    for i in range(len(g_roots)):
        for j in g_nb_uv[i, 1:]:
            ns_l.append(i); nd_l.append(int(j))
    ns_t = torch.as_tensor(ns_l, device=dev, dtype=torch.long)
    nd_t = torch.as_tensor(nd_l, device=dev, dtype=torch.long)

    v_gpu = {}
    for vn, _, _ in views_spec:
        vd = all_vd[vn]; vm = vd["vm"]
        hm_b = (vd["hm"] > 0.40).astype(np.uint8)
        d_out = cv2.distanceTransform(1 - hm_b, cv2.DIST_L2, 5)
        d_in = cv2.distanceTransform(hm_b, cv2.DIST_L2, 5)
        edge_w = (1.0 + 1.8 * np.exp(-0.5 * (np.minimum(d_out, d_in) / 14.0) ** 2)).astype(np.float32)
        air_d_w = np.clip(d_out / 14.0, 0.0, 2.5).astype(np.float32)
        v_gpu[vn] = {
            "W": vm.width, "H": vm.height,
            "K": torch.as_tensor(vm.K, device=dev, dtype=torch.float32),
            "R": torch.as_tensor(vm.R, device=dev, dtype=torch.float32),
            "t": torch.as_tensor(vm.t, device=dev, dtype=torch.float32),
            "cam_pos": torch.as_tensor(-vm.R.T @ vm.t, device=dev, dtype=torch.float32),
            "ref": torch.as_tensor(vd["ref"].astype(np.float32) / 255.0, device=dev),
            "bare": torch.as_tensor(vd["bare"].astype(np.float32) / 255.0, device=dev),
            "hm": torch.as_tensor(vd["hm"], device=dev),
            "sm": torch.as_tensor(vd["sm"], device=dev),
            "bd": torch.as_tensor(vd["bd"], device=dev),
            "edge_w": torch.as_tensor(edge_w, device=dev),
            "air_w": torch.as_tensor(air_d_w, device=dev),
        }

    sdf_body_t = torch.as_tensor(body_sdf, device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    sdf_env_out_t = torch.as_tensor(np.maximum(vol.sdf_m, 0.0).astype(np.float32), device=dev).unsqueeze(0).unsqueeze(0)
    bmin_t = torch.as_tensor(vol.bbox_min, device=dev, dtype=torch.float32)
    bmax_t = torch.as_tensor(vol.bbox_max, device=dev, dtype=torch.float32)
    hc_t = torch.as_tensor(hc, device=dev, dtype=torch.float32)
    light_rig = GaussianHairLightRig()
    MAX_MICRO = 0.016

    def _build_t2_strands() -> torch.Tensor:
        d_cl = micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO)
        d_full = torch.cat([torch.zeros((len(g_roots), 1, 3), device=dev), d_cl], dim=1)
        g_disp = evaluate_bspline_strands(d_full, M_g16)
        c_disp = c_w_t[:, 0:1, None] * g_disp[c_idx_t[:, 0]] + c_w_t[:, 1:2, None] * g_disp[c_idx_t[:, 1]] + c_w_t[:, 2:3, None] * g_disp[c_idx_t[:, 2]]
        return s_t2_base + c_disp

    def _eval_t2_albedo() -> torch.Tensor:
        return (gamut_lo_t + (gamut_hi_t - gamut_lo_t) * torch.sigmoid(albedo_logit)).reshape(-1, 3)

    def _eval_t2_opac() -> torch.Tensor:
        return (opac_lo + (opac_hi - opac_lo) * torch.sigmoid(opac_logit)).reshape(-1)

    opt_t2 = torch.optim.Adam([
        {"params": [albedo_logit], "lr": 0.048},
        {"params": [opac_logit], "lr": 0.036},
        {"params": [rad_log], "lr": 0.018},
        {"params": [rough_logit], "lr": 0.020},
        {"params": [micro_g_delta], "lr": 0.0018},
    ])
    N_IT_T2 = 240
    sched_t2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t2, T_max=N_IT_T2, eta_min=0.0003)
    t_dir, t_ms = compute_hair_transmittance_multi_light(s_t2_base, hc_t, light_rig)
    prev_iou_t2 = {vn: 0.78 for vn in train_names}

    for it in range(N_IT_T2):
        opt_t2.zero_grad(set_to_none=True)
        st_cur = _build_t2_strands()
        if it > 0 and it % 60 == 0:
            with torch.no_grad():
                t_dir, t_ms = compute_hair_transmittance_multi_light(st_cur.detach(), hc_t, light_rig)
        rad_m = torch.exp(rad_log.clamp(-0.32, 0.36))
        cyl = strands_to_cylindrical_gaussians(st_cur, root_radius_m=0.00038, tip_radius_m=0.00014, length_scale=0.62, radius_mult=rad_m, max_radius_m=0.0016)
        col_lin = _eval_t2_albedo(); opac_p = _eval_t2_opac()
        rough_p = (0.16 + 0.42 * torch.sigmoid(rough_logit)).unsqueeze(1).expand(N_STRANDS, N_SEG).reshape(-1)
        batch_vn = [train_names[(it * 2) % len(train_names)], train_names[(it * 2 + 1) % len(train_names)]]
        l_tot = torch.zeros((), device=dev); w_sum = 0.0
        for vn in batch_vn:
            vp = v_gpu[vn]
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, col_lin, rough_p, vp["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, opac_p, rad, vp["bare"], vp["bd"], head_margin=0.0020, depth_tau=0.0024)
            hm, sm, ref = vp["hm"], vp["sm"], vp["ref"]
            h_a = hm.sum().clamp(min=1.0)
            l_l1 = ((img_p - ref).abs().mean(dim=-1) * hm).sum() / h_a
            l_ssim = compute_ssim_loss(img_p * hm.unsqueeze(-1), ref * hm.unsqueeze(-1))
            l_tex = _multiscale_perceptual_patch_loss(img_p, ref, hm)
            vb = float(np.clip(1.0 + 3.0 * max(0.0, 0.90 - prev_iou_t2[vn]), 1.0, 1.80))
            w_sum += vb
            inter = (alp_p * hm).sum()
            union = (alp_p + hm - alp_p * hm).sum().clamp(min=1.0)
            l_recall = (F.relu(hm - alp_p) * vp["edge_w"]).sum() / h_a
            l_sil = (1.0 - inter / union) + 0.95 * ((alp_p - hm).abs() * vp["edge_w"]).mean() + 0.48 * l_recall
            l_skin = (alp_p * sm).sum() / sm.sum().clamp(min=1.0)
            l_air = (alp_p * (1.0 - hm).clamp(0.0, 1.0) * (0.58 + 0.52 * vp["air_w"])).sum() / h_a
            l_tot = l_tot + vb * (3.4 * l_l1 + 0.65 * l_ssim + 0.85 * l_tex + 3.6 * l_sil + 18.0 * l_skin + 7.4 * l_air)
            with torch.no_grad():
                pb = alp_p > 0.35; hb = hm > 0.50
                prev_iou_t2[vn] = 0.7 * prev_iou_t2[vn] + 0.3 * float((pb & hb).sum().item()) / float(max((pb | hb).sum().item(), 1))

        d2_g = micro_g_delta[:, 2:, :] - 2.0 * micro_g_delta[:, 1:-1, :] + micro_g_delta[:, :-2, :]
        l_reg = (
            (albedo_logit[:, 1:, :] - albedo_logit[:, :-1, :]).pow(2).mean() * 0.035
            + (opac_logit[:, 1:] - opac_logit[:, :-1]).pow(2).mean() * 0.025
            + micro_g_delta.pow(2).mean() * 24.0 + d2_g.pow(2).mean() * 220.0
            + (micro_g_delta[ns_t] - micro_g_delta[nd_t]).pow(2).mean() * 260.0
        )
        p_sub = st_cur[::6, 1:, :].reshape(-1, 3)
        rel = (p_sub - bmin_t.view(1, 3)) / (bmax_t - bmin_t).clamp(min=1e-6).view(1, 3)
        g_zyx = torch.stack([rel[:, 2], rel[:, 1], rel[:, 0]], dim=-1) * 2.0 - 1.0
        sdf_b = F.grid_sample(sdf_body_t, g_zyx.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        env_o = F.grid_sample(sdf_env_out_t, g_zyx.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        l_pen = F.relu(0.0020 - sdf_b).pow(2).mean() * 4200.0 + F.relu(env_o - 0.0065).pow(2).mean() * 220.0
        loss = l_tot / max(w_sum, 1.0) + l_reg + l_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_([micro_g_delta], max_norm=0.20)
        opt_t2.step(); sched_t2.step()

    t2_metrics: dict[str, Any] = {}
    with torch.no_grad():
        st_fin = _build_t2_strands()
        t_dir, t_ms = compute_hair_transmittance_multi_light(st_fin, hc_t, light_rig)
        rad_m = torch.exp(rad_log.clamp(-0.32, 0.36))
        cyl_fin = strands_to_cylindrical_gaussians(st_fin, root_radius_m=0.00038, tip_radius_m=0.00014, length_scale=0.62, radius_mult=rad_m, max_radius_m=0.0016)
        col_fin = _eval_t2_albedo(); opac_fin = _eval_t2_opac()
        rough_fin = (0.16 + 0.42 * torch.sigmoid(rough_logit)).unsqueeze(1).expand(N_STRANDS, N_SEG).reshape(-1)
        for vn, _, _ in views_spec:
            vp = v_gpu[vn]; vd = all_vd[vn]
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl_fin, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(cyl_fin.means, cyl_fin.tangents, col_fin, rough_fin, vp["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, opac_fin, rad, vp["bare"], vp["bd"], head_margin=0.0020, depth_tau=0.0024)
            im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            al_np = alp_p.clamp(0.0, 1.0).cpu().numpy()
            cv2.imwrite(str(t2_dir / f"track2_gaussianhair_{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
            t2_metrics[vn] = _eval_view_legacy(im_u8, vd["ref"], al_np, vd["hm"], vd["sm"], vd["fg"], vd["bd"])
        st_fin_np = st_fin.cpu().numpy().astype(np.float32)
        col_fin_np = col_fin.reshape(N_STRANDS, N_SEG, 3).cpu().numpy().astype(np.float32)
        rough_fin_np = rough_fin.reshape(N_STRANDS, N_SEG).cpu().numpy().astype(np.float32)
        g_ctrl_refined = ctrl_sculpt.copy()
        g_ctrl_refined[:, 1:, :] += micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO).detach().cpu().numpy()
        rgb_ply = compute_gaussian_hair_scattering(cyl_fin.means, cyl_fin.tangents, col_fin, rough_fin, v_gpu["03-01-head-front"]["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
        ply_p = t2_dir / "thorbo_v5_track2_gaussianhair.ply"
        ply_info = export_gaussian_hair_ply(ply_p, cyl_fin, rgb_ply, opac_fin)
    timings["track2_s"] = round(time.perf_counter() - t0, 2)

    # Track 3 Bishop (so all 3 backends are evaluated on Rex v5!)
    t0 = time.perf_counter()
    t3_dir = out_dir / "04_track3_hybrid"
    N_T3 = 64_000
    sel_t3 = np.linspace(0, N_STRANDS - 1, N_T3, dtype=np.int64)
    g_rest_16_np = _reparam_uniform_guides(evaluate_bspline_strands(torch.as_tensor(g_ctrl_refined, device=dev, dtype=torch.float32), M_g16).cpu().numpy(), default_dir=(0.0, 0.0, 1.0))
    g_albedo = np.zeros((len(g_roots), 3), dtype=np.float32)
    c_al_np = col_fin_np.mean(axis=1); c_rg_np = rough_fin_np.mean(axis=1)
    cnt_g = np.bincount(c_idx_all[:, 0], minlength=len(g_roots)).astype(np.float32)
    for ch in range(3):
        g_albedo[:, ch] = np.bincount(c_idx_all[:, 0], weights=c_al_np[:, ch], minlength=len(g_roots)) / np.maximum(cnt_g, 1.0)
    g_rough = np.bincount(c_idx_all[:, 0], weights=c_rg_np, minlength=len(g_roots)) / np.maximum(cnt_g, 1.0)
    cb_info = save_unified_cbhair_v2(
        t3_dir / "thorbo_v5_unified.cbhair",
        guide_ctrl=g_ctrl_refined.astype(np.float32), guide_roots=g_roots, guide_normals=g_norms, guide_uv=g_uv,
        guide_albedo_lin=g_albedo, guide_roughness=g_rough.astype(np.float32), head_center=hc, part_x_m=0.0,
        metadata={"archetype": style.archetype, "version": "baseline_goal00_thorbo_v5", "has_3d_beard": True},
    )
    t3_metrics: dict[str, Any] = {}
    with torch.no_grad():
        st_t3 = st_fin[sel_t3]
        al_t3 = col_fin.reshape(N_STRANDS, N_SEG, 3)[sel_t3].reshape(-1, 3)
        rg_t3 = rough_fin.reshape(N_STRANDS, N_SEG)[sel_t3].reshape(-1)
        op_t3 = opac_fin.reshape(N_STRANDS, N_SEG)[sel_t3]
        rm_t3 = rad_m[sel_t3]
        td3, tm3 = compute_hair_transmittance_multi_light(st_t3, hc_t, light_rig)
        bg_rest = strands_to_bishop_coupled_gaussians(st_t3, root_radius_m=0.00042, tip_radius_m=0.00015, ribbon_aspect=1.15, radius_mult=rm_t3, max_radius_m=0.0017)
        for vn, _, _ in views_spec:
            vp = v_gpu[vn]; vd = all_vd[vn]
            xy, depth, conic, rad, _ = project_bishop_coupled_gaussians(bg_rest, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(bg_rest.means, bg_rest.tangents, al_t3, rg_t3, vp["cam_pos"], light_rig, t_dir_lights=td3, t_ms_lights=tm3, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, op_t3.reshape(-1), rad, vp["bare"], vp["bd"], head_margin=0.0020, depth_tau=0.0024)
            im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            al_np = alp_p.clamp(0.0, 1.0).cpu().numpy()
            cv2.imwrite(str(t3_dir / f"track3_bishop_{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
            t3_metrics[vn] = _eval_view_legacy(im_u8, vd["ref"], al_np, vd["hm"], vd["sm"], vd["fg"], vd["bd"])
    timings["track3_s"] = round(time.perf_counter() - t0, 2)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
    del opt_t2, sched_t2, st_fin, cyl_fin, col_fin, opac_fin, rough_fin, rad_m, s_t2_base, v_gpu
    del albedo_logit, opac_logit, rad_log, rough_logit, micro_g_delta, st_t3, bg_rest
    _cleanup_cuda()

    # Track 1 Cycles + 3D Beard + Root Cap (exact 01b script configuration)
    t0 = time.perf_counter()
    t1_dir = out_dir / "02_track1_cycles"
    t2_al_knots = np.empty((N_STRANDS, N_KNOTS, 3), dtype=np.float32)
    t2_al_knots[:, 0, :] = col_fin_np[:, 0, :] * 0.65
    t2_al_knots[:, 1:-1, :] = 0.5 * (col_fin_np[:, :-1, :] + col_fin_np[:, 1:, :])
    t2_al_knots[:, -1, :] = col_fin_np[:, -1, :] * 1.12
    baked_cyc, bake_info2 = bake_multiview_strand_albedo_v3(
        st_fin_np, train_views, train_refs, hc, strand_layer=layers_all, gamma_inv_cycles=0.88, fiber_var_strength=0.68, seed=seed,
    )
    strand_rgb_cycles = np.clip(0.65 * t2_al_knots + 0.35 * baked_cyc, 0.012, 0.96).astype(np.float32)
    strands_npz = t1_dir / "thorbo_v5_track1_125k.npz"
    np.savez_compressed(strands_npz, strands=st_fin_np, strand_rgb_lin=strand_rgb_cycles.astype(np.float16), strand_layer=layers_all)
    rc_v, rc_f, rc_a = build_under_scalp_root_cap_mesh(scalp, offset_m=0.00035, inset_margin_m=0.008, fade_width_m=0.018)
    rc_npz = t1_dir / "thorbo_v5_root_cap.npz"
    np.savez_compressed(rc_npz, verts=rc_v, faces=rc_f, alpha=rc_a)

    med_lin = bake_info2["median_lin"]
    c_scale = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    hl_gains = {"front": 1.15, "side": 1.05, "back": 1.25, "top": 1.05}
    base_hmat = {
        "root_rgb_lin": [max(0.02, c * 0.55) for c in med_lin],
        "mid_rgb_lin": med_lin,
        "tip_rgb_lin": [min(0.95, c * 1.18) for c in med_lin],
        "root_cap_rgb_lin": [max(0.025, c * 0.60) for c in med_lin],
        "root_cap_opacity": 0.90, "color_scale": c_scale.tolist(),
        "roughness": 0.31, "radial_roughness": 0.42, "coat": 0.04, "cuticle_angle_deg": 2.2,
        "random_color": 0.08, "root_radius_m": 0.000180, "tip_radius_m": 0.000062,
    }
    beard_mat = {
        "color_scale": [1.05, 1.02, 1.00], "root_radius_m": 0.000095, "tip_radius_m": 0.000042,
        "roughness": 0.36, "radial_roughness": 0.46, "coat": 0.03, "random_color": 0.10,
    }
    for cal_step in (1, 2):
        cal_cfg = {
            "in_blend": rcfg_5["in_blend"], "studio_cfg_json": str(rcfg_5_p),
            "strands_npz": str(strands_npz), "beard_strands_npz": str(beard_npz), "root_cap_npz": str(rc_npz),
            "hair_light_gains": dict(hl_gains), "max_bounces": 32, "transmission_bounces": 32, "curve_shape": "ROUNDED",
            "out_dir": str(t1_dir), "res": 384, "samples": 16, "prefix": f"cal_p{cal_step}",
            "use_point_color": True, "view_names": train_names,
            "hair_material": dict(base_hmat, color_scale=c_scale.tolist()), "beard_material": beard_mat,
        }
        _run_blender_cycles(cal_cfg, t1_dir)
        ratios = []
        for vn in train_names:
            vd = all_vd[vn]; H_v, W_v = vd["hm"].shape[:2]
            pi = cv2.cvtColor(cv2.imread(str(t1_dir / f"cal_p{cal_step}_{vn}.png")), cv2.COLOR_BGR2RGB)
            pm = cv2.imread(str(t1_dir / f"cal_p{cal_step}_mask_{vn}.png"), 0)
            pi_r = cv2.resize(pi, (W_v, H_v), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            pm_r = cv2.resize(pm, (W_v, H_v), interpolation=cv2.INTER_AREA) > 96
            ov = pm_r & (vd["hm"] > 0.65)
            if int(ov.sum()) > 200:
                r_lin = _srgb_to_lin(vd["ref"][ov].astype(np.float32) / 255.0)
                p_lin = _srgb_to_lin(pi_r[ov])
                ratios.append(np.power(np.clip(np.median(r_lin, axis=0) / np.maximum(np.median(p_lin, axis=0), 0.02), 0.50, 2.0), 0.75))
        if ratios:
            c_scale = np.clip(c_scale * np.mean(ratios, axis=0), 0.45, 2.0)

    fin_cfg = {
        "in_blend": rcfg_5["in_blend"], "studio_cfg_json": str(rcfg_5_p),
        "strands_npz": str(strands_npz), "beard_strands_npz": str(beard_npz), "root_cap_npz": str(rc_npz),
        "hair_light_gains": dict(hl_gains), "max_bounces": 32, "transmission_bounces": 32, "curve_shape": "ROUNDED",
        "out_dir": str(t1_dir), "res": 768, "samples": 64, "prefix": "track1_cycles",
        "use_point_color": True, "view_names": [vn for vn, _, _ in views_spec],
        "out_blend": str(t1_dir / "thorbo_v5_hair_and_3d_beard.blend"),
        "hair_material": dict(base_hmat, color_scale=c_scale.tolist()), "beard_material": beard_mat,
    }
    _run_blender_cycles(fin_cfg, t1_dir)
    t1_metrics: dict[str, Any] = {}
    for vn, _, _ in views_spec:
        vd = all_vd[vn]
        pr = cv2.cvtColor(cv2.imread(str(t1_dir / f"track1_cycles_{vn}.png")), cv2.COLOR_BGR2RGB)
        pm = cv2.imread(str(t1_dir / f"track1_cycles_mask_{vn}.png"), 0).astype(np.float32) / 255.0
        t1_metrics[vn] = _eval_view_legacy(pr, vd["ref"], pm, vd["hm"], vd["sm"], vd["fg"], vd["bd"])
    timings["track1_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    abc_p = out_dir / "thorbo_v5_ue5_groom.abc"
    abc_info = export_ue_groom_alembic(
        abc_p, guide_strands=g_rest_16_np, render_strands=st_fin_np,
        guide_uv=g_uv, render_uv=g_uv[c_idx_all[:, 0]],
        guide_rgb=np.broadcast_to(g_albedo[:, None, :], (len(g_roots), N_KNOTS, 3)),
        render_rgb=strand_rgb_cycles, root_width_m=0.00018, tip_width_m=0.00006,
    )
    timings["export_abc_s"] = round(time.perf_counter() - t0, 2)
    timings["total_s"] = round(time.perf_counter() - t_start, 2)

    m1_tr, m1_va = _summarize_split(t1_metrics, train_names), _summarize_split(t1_metrics, val_names)
    m2_tr, m2_va = _summarize_split(t2_metrics, train_names), _summarize_split(t2_metrics, val_names)
    m3_tr, m3_va = _summarize_split(t3_metrics, train_names), _summarize_split(t3_metrics, val_names)

    sheet_p = out_dir / "proof_sheet.png"
    _make_proof_sheet(
        f"Goal 00 Baseline Repro — Rex Thorbo v5 + 52K 3D Beard (4-View Train + Dev-Val 03-04, seed={seed})",
        views_spec, all_vd,
        [
            ("Track 1: Cycles+Beard", [f"Train4 IoU: {m1_tr['hair_iou']:.3f}", f"DevVal IoU: {m1_va['hair_iou']:.3f}", f"Train SB: {m1_tr['skin_bleed_pct']:.2f}%", f"Val SB: {m1_va['skin_bleed_pct']:.2f}%", f"dE_pal: {m1_tr['hair_dE_palette']:.2f}"], (90, 210, 150), t1_dir, "track1_cycles_", t1_metrics),
            ("Track 2: Cyl 3DGS", [f"Train4 IoU: {m2_tr['hair_iou']:.3f}", f"DevVal IoU: {m2_va['hair_iou']:.3f}", f"Train SB: {m2_tr['skin_bleed_pct']:.2f}%", f"Val SB: {m2_va['skin_bleed_pct']:.2f}%", f"dE_pal: {m2_tr['hair_dE_palette']:.2f}"], (240, 175, 70), t2_dir, "track2_gaussianhair_", t2_metrics),
            ("Track 3: Bishop 3DGS", [f"Train4 IoU: {m3_tr['hair_iou']:.3f}", f"DevVal IoU: {m3_va['hair_iou']:.3f}", f"Train SB: {m3_tr['skin_bleed_pct']:.2f}%", f"Val SB: {m3_va['skin_bleed_pct']:.2f}%", f"dE_pal: {m3_tr['hair_dE_palette']:.2f}"], (195, 130, 255), t3_dir, "track3_bishop_", t3_metrics),
        ],
        sheet_p,
    )
    shutil.copy2(sheet_p, BASELINE_DIR / f"{run_name}_proof_sheet.png")

    result = {
        "run_name": run_name,
        "character": "rex_thorbo_v5",
        "seed": seed,
        "n_train_views": len(train_names),
        "train_views": train_names,
        "dev_val_views": val_names,
        "audit_note": "Saved script 01b uses 52k beard strands, c_scale clamp [0.45,2.0], hl_gains front=1.15/back=1.25; saved JSON report had post-hoc recalibrated values (42k beard, c_scale=[0.1226,0.05,0.05], hl_gains front=2.2/side=0.283/back=0.214).",
        "style": style.__dict__,
        "beard_stats": beard_res["stats"],
        "trace_meta": trace_meta,
        "sculpt_meta_best": {"best_per_view_iou": sculpt_meta["best_per_view_iou"], "best_mean_iou": sculpt_meta["best_mean_iou"]},
        "expand_meta": exp_meta,
        "timings": timings,
        "peak_vram_mb": peak_vram_mb,
        "tracks": {
            "cycles": {"train": m1_tr, "dev_val": m1_va, "per_view": t1_metrics, "color_scale": np.round(c_scale, 4).tolist()},
            "gaussian": {"train": m2_tr, "dev_val": m2_va, "per_view": t2_metrics, "ply": ply_info},
            "bishop": {"train": m3_tr, "dev_val": m3_va, "per_view": t3_metrics, "cbhair": cb_info},
        },
        "exports": {
            "ue5_abc": abc_info,
            "cbhair_kb": cb_info["size_kb"],
            "ply_mb": round(ply_p.stat().st_size / (1024 * 1024), 2),
        },
        "input_files": input_files,
        "proof_sheet": str(sheet_p),
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[GOAL00 {run_name}] DONE in {timings['total_s']}s | VRAM={peak_vram_mb}MB | T1={m1_tr['hair_iou']}/{m1_va['hair_iou']} T2={m2_tr['hair_iou']}/{m2_va['hair_iou']} T3={m3_tr['hair_iou']}/{m3_va['hair_iou']}", flush=True)
    return result


def run_vela_iter7_gpt26(seed: int = 2026) -> dict[str, Any]:
    """Reproduce Vela Marr Iter 7 (6-view GPT-2.6 refs, ALL 6 views fitted — NOT held-out validation!)."""
    run_name = "vela_iter7_gpt26"
    out_dir = RUNS_DIR / f"baseline_{run_name}"
    for sub in ("01_backbone", "02_track1_cycles", "03_track2_gaussianhair", "04_track3_hybrid"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    set_deterministic(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    ref_root = REF_MOPPET / "out" / "hair_v3_engine" / "vela_gpt26_hair_refs"
    cam_doc = json.loads((ref_root / "cameras_6view.json").read_text(encoding="utf-8"))
    studio_cfg = json.loads((ref_root / "bare_inputs" / "_studio_cfg_local.json").read_text(encoding="utf-8"))
    c_left = cam_doc["cams"]["03-06-left-profile-head"]
    studio_cfg["views"]["03-06-left-profile-head"] = {
        "name": "03-06-left-profile-head", "kind": "profile_left_synthesized",
        "width": int(c_left["width"]), "height": int(c_left["height"]),
        "K": c_left["K_orig"], "R": c_left["R"], "t": c_left["t"],
    }
    studio_cfg_6v_p = out_dir / "_studio_cfg_6view.json"
    studio_cfg_6v_p.write_text(json.dumps(studio_cfg, indent=2), encoding="utf-8")

    scalp_p = ref_root / "canonical_scalp_gpt26.npz"
    ff_p = base_v2 / "face_fitted_ear_aligned.npz"
    aligned_blend = str(base_v2 / "skin_baked_ear_aligned.blend")
    scalp = _load_scalp(scalp_p)
    ff = np.load(ff_p)
    verts = ff["verts"].astype(np.float32)
    faces = ff["faces"].astype(np.int32)
    hc = np.asarray(cam_doc["head_center"], dtype=np.float32)

    views_spec = [
        ("03-01-front-head", "01 Front (0 deg)", False),
        ("03-02-45-degree-head", "02 45-Deg R", False),
        ("03-03-profile-head", "03 Profile R", False),
        ("03-04-3-quartes-back-head", "04 3/4 Back R (TRAIN)", False),
        ("03-05-back-head", "05 Back (180 deg)", False),
        ("03-06-left-profile-head", "06 Profile L", False),
    ]
    train_names = [vn for vn, _, _ in views_spec]

    all_vd: dict[str, dict[str, Any]] = {}
    train_views, train_refs, train_bares, train_gxy, train_gcf = [], [], [], [], []
    input_files: dict[str, str] = {
        "base_blend": aligned_blend,
        "face_fitted_npz": str(ff_p),
        "canonical_scalp_npz": str(scalp_p),
        "cameras_6view": str(ref_root / "cameras_6view.json"),
    }
    for vn, _, _ in views_spec:
        cd = cam_doc["cams"][vn]
        W, H = int(cd["res_w"]), int(cd["res_h"])
        ref_p = ref_root / "gpt26_aligned" / f"gpt26_aligned_{vn}.png"
        input_files[f"ref_{vn}"] = str(ref_p)
        ref_u8 = cv2.cvtColor(cv2.resize(cv2.imread(str(ref_p), cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        bare_u8 = cv2.cvtColor(cv2.resize(cv2.imread(cd["bare_png"], cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        mdir = ref_root / "masks_6view" / vn
        hm = cv2.resize(cv2.imread(str(mdir / "hair.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        sm = cv2.resize(cv2.imread(str(mdir / "skin.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        fg = cv2.resize(cv2.imread(str(mdir / "head_silhouette.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
        if bd.shape[:2] != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
        g_xy, g_cf = extract_dog_gabor_orientation(ref_u8, hm)
        vm = CalibratedViewMask(name=vn, K=np.asarray(cd["K_res"], np.float64), R=np.asarray(cd["R"], np.float64), t=np.asarray(cd["t"], np.float64), width=W, height=H, hair_mask=hm, skin_mask=sm, bare_depth=bd)
        all_vd[vn] = {"vm": vm, "ref": ref_u8, "bare": bare_u8, "hm": hm, "sm": sm, "fg": fg, "bd": bd, "g_xy": g_xy, "g_cf": g_cf}
        train_views.append(vm); train_refs.append(ref_u8); train_bares.append(bare_u8); train_gxy.append(g_xy); train_gcf.append(g_cf)

    t0 = time.perf_counter()
    vol_raw, body_sdf, ear_front_pts = build_multiview_hair_volume_v3(train_views, verts, faces, scalp, grid_res=128, tight_dilate_px=3, far_air_dilate_px=28)
    vol = carve_superellipse_acceptance_volume(vol_raw, verts, ear_pinna_mask=scalp.ear_pinna_mask, train_views=None, superellipse_p=2.35, center_y_offset_m=+0.025, bilateral_ear_tuck=False)
    timings["volume_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    style = analyze_hairstyle_geometry(vol, scalp, train_views, train_refs, train_gxy, train_gcf, verts)
    timings["style_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    orient_3d, conf_3d = build_3d_orientation_field_v3(vol, scalp, train_views, train_gxy, train_gcf, style, field_res=72, device=dev)
    timings["orient3d_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    ctrl_init, g_roots, g_norms, g_uv, trace_meta = trace_guides_from_strand_field_v3(
        scalp, vol, body_sdf, orient_3d, conf_3d, style, ear_front_pts, n_guides=2048, n_ctrl=8, n_eval=24, seed=seed,
    )
    timings["trace_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    sc_cfg = HairEngineV3SculptConfig(
        n_ctrl=8, n_eval=24, render_res=512, n_iters=420, lr=0.0025,
        root_radius_m=0.00145, tip_radius_m=0.00085, uv_pos_laplacian_w=520.0, uv_tan_smooth_w=2.05,
    )
    ctrl_sculpt, sculpt_meta = sculpt_guides_differentiable_v3(
        ctrl_init, g_roots, g_uv, vol, body_sdf, train_views, train_refs, train_bares, train_gxy, train_gcf, ear_front_pts, style, cfg=sc_cfg, device=dev,
    )
    timings["sculpt_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    N_STRANDS, N_KNOTS, N_SEG = 125_000, 16, 15
    strands_raw, c_idx_all, c_w_all, layers_all, exp_meta = expand_4layer_salon_strands_v3(
        ctrl_sculpt, g_roots, g_norms, g_uv, scalp, vol, body_sdf, ear_front_pts, style,
        polish_views=train_views, n_strands=N_STRANDS, n_eval=N_KNOTS, n_meso_clumps=180, seed=seed,
    )
    strands_waved = _apply_salon_ribbon_clump_and_waves(strands_raw, c_idx_all, g_roots, hc, float(style.part_x_m), n_macro_locks=96, clump_gain=0.42, wave_amp_back_m=0.0030, seed=seed)
    sdf_vol_t = vol.to_torch_sdf(dev)
    with torch.no_grad():
        strands_init = project_strands_to_acceptance_volume_torch(
            torch.as_tensor(strands_waved, device=dev, dtype=torch.float32),
            vol, sdf_vol_t, max_out_m=0.0035, n_iters=2, step_scale=0.70, preserve_arc_length=True,
        ).cpu().numpy().astype(np.float32)
    del sdf_vol_t
    timings["expand_s"] = round(time.perf_counter() - t0, 2)

    # Track 2
    t0 = time.perf_counter()
    t2_dir = out_dir / "03_track2_gaussianhair"
    strand_rgb_init, bake_info = bake_multiview_strand_albedo_v3(
        strands_init, train_views, train_refs, hc, strand_layer=layers_all, gamma_inv_cycles=1.0, fiber_var_strength=0.65, seed=seed,
    )
    gamut_lo_t = torch.as_tensor(bake_info["gamut_lo_lin"], device=dev, dtype=torch.float32).view(1, 1, 3)
    gamut_hi_t = torch.as_tensor(bake_info["gamut_hi_lin"], device=dev, dtype=torch.float32).view(1, 1, 3)
    rgb_mid_np = 0.5 * (strand_rgb_init[:, :-1, :] + strand_rgb_init[:, 1:, :])
    u_gam = ((torch.as_tensor(rgb_mid_np, device=dev) - gamut_lo_t) / (gamut_hi_t - gamut_lo_t).clamp(min=1e-4)).clamp(0.03, 0.97)
    albedo_logit = torch.logit(u_gam).detach().clone().requires_grad_(True)
    t_seg = torch.linspace(0.0, 1.0, N_SEG, device=dev, dtype=torch.float32)
    tip_feath = ((t_seg - 0.76) / 0.24).clamp(0.0, 1.0)
    is_halo_t = torch.as_tensor((layers_all == 3).astype(np.float32), device=dev).view(N_STRANDS, 1)
    opac_lo = (0.76 * (1.0 - tip_feath) + 0.18 * tip_feath).view(1, N_SEG) * (1.0 - is_halo_t) + (0.06 * (1.0 - tip_feath) + 0.02 * tip_feath).view(1, N_SEG) * is_halo_t
    opac_hi = (0.98 * (1.0 - 0.08 * tip_feath)).view(1, N_SEG)
    opac_logit = torch.full((N_STRANDS, N_SEG), 1.35, device=dev, dtype=torch.float32, requires_grad=True)
    rad_log = torch.zeros((N_STRANDS, N_SEG), device=dev, dtype=torch.float32, requires_grad=True)
    rough_logit = torch.full((N_STRANDS,), -0.45, device=dev, dtype=torch.float32, requires_grad=True)

    M_g16 = build_clamped_cubic_bspline_matrix(n_ctrl=8, n_eval=N_KNOTS, device=dev)
    c_idx_t = torch.as_tensor(c_idx_all, device=dev, dtype=torch.long)
    c_w_t = torch.as_tensor(c_w_all, device=dev, dtype=torch.float32)
    s_t2_base = torch.as_tensor(strands_init, device=dev, dtype=torch.float32)
    micro_g_delta = torch.zeros((len(g_roots), 7, 3), device=dev, dtype=torch.float32, requires_grad=True)
    _, g_nb_uv = cKDTree(g_uv).query(g_uv, k=7)
    g_side = (g_roots[:, 0] >= float(style.part_x_m)) if style.has_part else np.ones(len(g_roots), dtype=bool)
    ns_l, nd_l, nw_l = [], [], []
    for i in range(len(g_roots)):
        for j in g_nb_uv[i, 1:]:
            ns_l.append(i); nd_l.append(int(j)); nw_l.append(1.0 if g_side[i] == g_side[int(j)] else 0.25)
    ns_t = torch.as_tensor(ns_l, device=dev, dtype=torch.long)
    nd_t = torch.as_tensor(nd_l, device=dev, dtype=torch.long)
    nw_t = torch.as_tensor(nw_l, device=dev, dtype=torch.float32)

    v_gpu = {}
    for vn, _, _ in views_spec:
        vd = all_vd[vn]; vm = vd["vm"]
        hm_b = (vd["hm"] > 0.40).astype(np.uint8)
        d_out = cv2.distanceTransform(1 - hm_b, cv2.DIST_L2, 5)
        d_in = cv2.distanceTransform(hm_b, cv2.DIST_L2, 5)
        edge_w = (1.0 + 1.8 * np.exp(-0.5 * (np.minimum(d_out, d_in) / 14.0) ** 2)).astype(np.float32)
        air_d_w = np.clip(d_out / 14.0, 0.0, 2.5).astype(np.float32)
        v_gpu[vn] = {
            "W": vm.width, "H": vm.height,
            "K": torch.as_tensor(vm.K, device=dev, dtype=torch.float32),
            "R": torch.as_tensor(vm.R, device=dev, dtype=torch.float32),
            "t": torch.as_tensor(vm.t, device=dev, dtype=torch.float32),
            "cam_pos": torch.as_tensor(-vm.R.T @ vm.t, device=dev, dtype=torch.float32),
            "ref": torch.as_tensor(vd["ref"].astype(np.float32) / 255.0, device=dev),
            "bare": torch.as_tensor(vd["bare"].astype(np.float32) / 255.0, device=dev),
            "hm": torch.as_tensor(vd["hm"], device=dev),
            "sm": torch.as_tensor(vd["sm"], device=dev),
            "bd": torch.as_tensor(vd["bd"], device=dev),
            "edge_w": torch.as_tensor(edge_w, device=dev),
            "air_w": torch.as_tensor(air_d_w, device=dev),
        }

    sdf_body_t = torch.as_tensor(body_sdf, device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    sdf_env_out_t = torch.as_tensor(np.maximum(vol.sdf_m, 0.0).astype(np.float32), device=dev).unsqueeze(0).unsqueeze(0)
    bmin_t = torch.as_tensor(vol.bbox_min, device=dev, dtype=torch.float32)
    bmax_t = torch.as_tensor(vol.bbox_max, device=dev, dtype=torch.float32)
    hc_t = torch.as_tensor(hc, device=dev, dtype=torch.float32)
    g_roots_t = torch.as_tensor(g_roots, device=dev, dtype=torch.float32)
    g_ctrl_free_t = torch.as_tensor(ctrl_sculpt[:, 1:, :], device=dev, dtype=torch.float32)
    c_cran_t = g_roots_t.mean(dim=0, keepdim=True).unsqueeze(1)
    ear_pts_t = torch.as_tensor(ear_front_pts[:: max(1, len(ear_front_pts) // 220)], device=dev, dtype=torch.float32) if len(ear_front_pts) > 0 else None
    light_rig = GaussianHairLightRig()
    MAX_MICRO = 0.016

    def _build_t2_strands() -> torch.Tensor:
        d_cl = micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO)
        d_full = torch.cat([torch.zeros((len(g_roots), 1, 3), device=dev), d_cl], dim=1)
        g_disp = evaluate_bspline_strands(d_full, M_g16)
        c_disp = c_w_t[:, 0:1, None] * g_disp[c_idx_t[:, 0]] + c_w_t[:, 1:2, None] * g_disp[c_idx_t[:, 1]] + c_w_t[:, 2:3, None] * g_disp[c_idx_t[:, 2]]
        return s_t2_base + c_disp

    def _eval_t2_albedo() -> torch.Tensor:
        return (gamut_lo_t + (gamut_hi_t - gamut_lo_t) * torch.sigmoid(albedo_logit)).reshape(-1, 3)

    def _eval_t2_opac() -> torch.Tensor:
        return (opac_lo + (opac_hi - opac_lo) * torch.sigmoid(opac_logit)).reshape(-1)

    opt_t2 = torch.optim.Adam([
        {"params": [albedo_logit], "lr": 0.048},
        {"params": [opac_logit], "lr": 0.036},
        {"params": [rad_log], "lr": 0.018},
        {"params": [rough_logit], "lr": 0.020},
        {"params": [micro_g_delta], "lr": 0.0016},
    ])
    N_IT_T2 = 300
    sched_t2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t2, T_max=N_IT_T2, eta_min=0.0003)
    t_dir, t_ms = compute_hair_transmittance_multi_light(s_t2_base, hc_t, light_rig)
    prev_iou_t2 = {vn: 0.85 for vn in train_names}

    for it in range(N_IT_T2):
        opt_t2.zero_grad(set_to_none=True)
        st_cur = _build_t2_strands()
        if it > 0 and it % 75 == 0:
            with torch.no_grad():
                t_dir, t_ms = compute_hair_transmittance_multi_light(st_cur.detach(), hc_t, light_rig)
        rad_m = torch.exp(rad_log.clamp(-0.32, 0.36))
        cyl = strands_to_cylindrical_gaussians(st_cur, root_radius_m=0.00040, tip_radius_m=0.00017, length_scale=0.64, radius_mult=rad_m, max_radius_m=0.0017)
        col_lin = _eval_t2_albedo(); opac_p = _eval_t2_opac()
        rough_p = (0.14 + 0.42 * torch.sigmoid(rough_logit)).unsqueeze(1).expand(N_STRANDS, N_SEG).reshape(-1)
        batch_vn = [train_names[(it * 2) % len(train_names)], train_names[(it * 2 + 1) % len(train_names)]]
        l_tot = torch.zeros((), device=dev); w_sum = 0.0
        for vn in batch_vn:
            vp = v_gpu[vn]
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, col_lin, rough_p, vp["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, opac_p, rad, vp["bare"], vp["bd"], head_margin=0.0020, depth_tau=0.0024)
            hm, sm, ref = vp["hm"], vp["sm"], vp["ref"]
            h_a = hm.sum().clamp(min=1.0)
            l_l1 = ((img_p - ref).abs().mean(dim=-1) * hm).sum() / h_a
            l_ssim = compute_ssim_loss(img_p * hm.unsqueeze(-1), ref * hm.unsqueeze(-1))
            l_tex = _multiscale_perceptual_patch_loss(img_p, ref, hm)
            vb = float(np.clip(1.0 + 3.0 * max(0.0, 0.94 - prev_iou_t2[vn]), 1.0, 1.85))
            w_sum += vb
            inter = (alp_p * hm).sum()
            union = (alp_p + hm - alp_p * hm).sum().clamp(min=1.0)
            l_recall = (F.relu(hm - alp_p) * vp["edge_w"]).sum() / h_a
            l_sil = (1.0 - inter / union) + 0.95 * ((alp_p - hm).abs() * vp["edge_w"]).mean() + 0.52 * l_recall
            l_skin = (alp_p * sm).sum() / sm.sum().clamp(min=1.0)
            l_air = (alp_p * (1.0 - hm).clamp(0.0, 1.0) * (0.62 + 0.55 * vp["air_w"])).sum() / h_a
            l_tot = l_tot + vb * (3.4 * l_l1 + 0.65 * l_ssim + 0.85 * l_tex + 3.8 * l_sil + 18.0 * l_skin + 8.0 * l_air)
            with torch.no_grad():
                pb = alp_p > 0.35; hb = hm > 0.50
                prev_iou_t2[vn] = 0.7 * prev_iou_t2[vn] + 0.3 * float((pb & hb).sum().item()) / float(max((pb | hb).sum().item(), 1))

        g_cur_free = g_ctrl_free_t + micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO)
        rad_k = torch.linalg.norm(g_cur_free - c_cran_t, dim=-1)
        d2_g = micro_g_delta[:, 2:, :] - 2.0 * micro_g_delta[:, 1:-1, :] + micro_g_delta[:, :-2, :]
        l_reg = (
            (albedo_logit[:, 1:, :] - albedo_logit[:, :-1, :]).pow(2).mean() * 0.035
            + (opac_logit[:, 1:] - opac_logit[:, :-1]).pow(2).mean() * 0.025
            + micro_g_delta.pow(2).mean() * 28.0 + d2_g.pow(2).mean() * 280.0
            + ((micro_g_delta[ns_t] - micro_g_delta[nd_t]).pow(2) * nw_t.view(-1, 1, 1)).mean() * 380.0
            + ((rad_k[ns_t] - rad_k[nd_t]).pow(2) * nw_t.view(-1, 1)).mean() * 340.0
        )
        p_sub = st_cur[::6, 1:, :].reshape(-1, 3)
        rel = (p_sub - bmin_t.view(1, 3)) / (bmax_t - bmin_t).clamp(min=1e-6).view(1, 3)
        g_zyx = torch.stack([rel[:, 2], rel[:, 1], rel[:, 0]], dim=-1) * 2.0 - 1.0
        sdf_b = F.grid_sample(sdf_body_t, g_zyx.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        env_o = F.grid_sample(sdf_env_out_t, g_zyx.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        l_pen = F.relu(0.0020 - sdf_b).pow(2).mean() * 4200.0 + F.relu(env_o - 0.0050).pow(2).mean() * 240.0
        g_ref_pts = evaluate_bspline_strands(torch.cat([g_roots_t.unsqueeze(1), g_cur_free], dim=1), M_g16)
        if ear_pts_t is not None:
            d_e = torch.cdist(g_ref_pts[:, 2:, :].reshape(-1, 3), ear_pts_t).min(dim=-1).values
            l_pen = l_pen + F.relu(0.0038 - d_e).pow(2).mean() * 2800.0
        g_seg = g_ref_pts[:, 5:, :] - g_ref_pts[:, 4:-1, :]
        g_tan = g_seg / torch.linalg.norm(g_seg, dim=-1, keepdim=True).clamp(min=1e-5)
        g_mid = 0.5 * (g_ref_pts[:, 4:-1, :] + g_ref_pts[:, 5:, :])
        r_g = g_mid - c_cran_t
        r_gh = r_g / torch.linalg.norm(r_g, dim=-1, keepdim=True).clamp(min=1e-5)
        rel_g = (g_mid.reshape(-1, 3) - bmin_t.view(1, 3)) / (bmax_t - bmin_t).clamp(min=1e-6).view(1, 3)
        g_zyx_g = torch.stack([rel_g[:, 2], rel_g[:, 1], rel_g[:, 0]], dim=-1) * 2.0 - 1.0
        sdf_g = F.grid_sample(sdf_body_t, g_zyx_g.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(g_mid.shape[:2])
        out_p_g = (g_tan * r_gh).sum(dim=-1)
        hi_r_g = ((g_mid[..., 2] > float(g_roots[:, 2].mean()) - 0.02) & (g_mid[..., 1] > float(g_roots[:, 1].mean()))).float()
        l_pen = l_pen + (F.relu(out_p_g - 0.14).pow(2) * (sdf_g > 0.022).float()).mean() * 18.0 + (F.relu(sdf_g - 0.052).pow(2) * hi_r_g).mean() * 1050.0
        loss = l_tot / max(w_sum, 1.0) + l_reg + l_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_([micro_g_delta], max_norm=0.20)
        opt_t2.step(); sched_t2.step()

    t2_metrics: dict[str, Any] = {}
    with torch.no_grad():
        st_fin = _build_t2_strands()
        t_dir, t_ms = compute_hair_transmittance_multi_light(st_fin, hc_t, light_rig)
        rad_m = torch.exp(rad_log.clamp(-0.32, 0.36))
        cyl_fin = strands_to_cylindrical_gaussians(st_fin, root_radius_m=0.00040, tip_radius_m=0.00017, length_scale=0.64, radius_mult=rad_m, max_radius_m=0.0017)
        col_fin = _eval_t2_albedo(); opac_fin = _eval_t2_opac()
        rough_fin = (0.14 + 0.42 * torch.sigmoid(rough_logit)).unsqueeze(1).expand(N_STRANDS, N_SEG).reshape(-1)
        for vn, _, _ in views_spec:
            vp = v_gpu[vn]; vd = all_vd[vn]
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl_fin, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(cyl_fin.means, cyl_fin.tangents, col_fin, rough_fin, vp["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, opac_fin, rad, vp["bare"], vp["bd"], head_margin=0.0020, depth_tau=0.0024)
            im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            al_np = alp_p.clamp(0.0, 1.0).cpu().numpy()
            cv2.imwrite(str(t2_dir / f"track2_gaussianhair_{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
            t2_metrics[vn] = _eval_view_legacy(im_u8, vd["ref"], al_np, vd["hm"], vd["sm"], vd["fg"], vd["bd"])
        g_ctrl_refined = ctrl_sculpt.copy()
        g_ctrl_refined[:, 1:, :] += micro_g_delta.clamp(-MAX_MICRO, MAX_MICRO).detach().cpu().numpy()
        st_fin_np = st_fin.cpu().numpy().astype(np.float32)
        col_fin_np = col_fin.reshape(N_STRANDS, N_SEG, 3).cpu().numpy().astype(np.float32)
        opac_fin_np = opac_fin.reshape(N_STRANDS, N_SEG).cpu().numpy().astype(np.float32)
        rough_fin_np = rough_fin.reshape(N_STRANDS, N_SEG).cpu().numpy().astype(np.float32)
        rgb_ply = compute_gaussian_hair_scattering(cyl_fin.means, cyl_fin.tangents, col_fin, rough_fin, v_gpu["03-01-front-head"]["cam_pos"], light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
        ply_p = t2_dir / "vela_iter7_gpt26_track2_gaussianhair.ply"
        ply_info = export_gaussian_hair_ply(ply_p, cyl_fin, rgb_ply, opac_fin)
    timings["track2_s"] = round(time.perf_counter() - t0, 2)

    # Track 3
    t0 = time.perf_counter()
    t3_dir = out_dir / "04_track3_hybrid"
    N_T3 = 64_000
    sel_t3 = np.linspace(0, N_STRANDS - 1, N_T3, dtype=np.int64)
    g_rest_16_np = _reparam_uniform_guides(evaluate_bspline_strands(torch.as_tensor(g_ctrl_refined, device=dev, dtype=torch.float32), M_g16).cpu().numpy())
    g_rest_16 = torch.as_tensor(g_rest_16_np, device=dev, dtype=torch.float32)
    g_albedo = np.zeros((len(g_roots), 3), dtype=np.float32)
    c_al_np = col_fin_np.mean(axis=1); c_rg_np = rough_fin_np.mean(axis=1)
    cnt_g = np.bincount(c_idx_all[:, 0], minlength=len(g_roots)).astype(np.float32)
    for ch in range(3):
        g_albedo[:, ch] = np.bincount(c_idx_all[:, 0], weights=c_al_np[:, ch], minlength=len(g_roots)) / np.maximum(cnt_g, 1.0)
    g_rough = np.bincount(c_idx_all[:, 0], weights=c_rg_np, minlength=len(g_roots)) / np.maximum(cnt_g, 1.0)
    cb_info = save_unified_cbhair_v2(
        t3_dir / "vela_iter7_gpt26_unified.cbhair",
        guide_ctrl=g_ctrl_refined.astype(np.float32), guide_roots=g_roots, guide_normals=g_norms, guide_uv=g_uv,
        guide_albedo_lin=g_albedo, guide_roughness=g_rough.astype(np.float32), head_center=hc, part_x_m=float(style.part_x_m),
        metadata={"archetype": style.archetype, "version": "baseline_goal00_vela_iter7_gpt26"},
    )
    t3_metrics: dict[str, Any] = {}
    with torch.no_grad():
        st_t3 = st_fin[sel_t3]; c_idx_t3 = c_idx_t[sel_t3]; c_w_t3 = c_w_t[sel_t3]
        g_interp_t3 = c_w_t3[:, 0:1, None] * g_rest_16[c_idx_t3[:, 0]] + c_w_t3[:, 1:2, None] * g_rest_16[c_idx_t3[:, 1]] + c_w_t3[:, 2:3, None] * g_rest_16[c_idx_t3[:, 2]]
        child_off_t3 = st_t3 - g_interp_t3
        al_t3 = col_fin.reshape(N_STRANDS, N_SEG, 3)[sel_t3].reshape(-1, 3)
        rg_t3 = rough_fin.reshape(N_STRANDS, N_SEG)[sel_t3].reshape(-1)
        op_t3 = opac_fin.reshape(N_STRANDS, N_SEG)[sel_t3]
        rm_t3 = rad_m[sel_t3]
        td3, tm3 = compute_hair_transmittance_multi_light(st_t3, hc_t, light_rig)
        bg_rest = strands_to_bishop_coupled_gaussians(st_t3, root_radius_m=0.00046, tip_radius_m=0.00020, ribbon_aspect=1.30, radius_mult=rm_t3, max_radius_m=0.0019)
        for vn, _, _ in views_spec:
            vp = v_gpu[vn]; vd = all_vd[vn]
            xy, depth, conic, rad, _ = project_bishop_coupled_gaussians(bg_rest, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
            rgb_p = compute_gaussian_hair_scattering(bg_rest.means, bg_rest.tangents, al_t3, rg_t3, vp["cam_pos"], light_rig, t_dir_lights=td3, t_ms_lights=tm3, output_srgb=True)
            img_p, alp_p = rasterize_cylindrical_hair(xy, depth, conic, rgb_p, op_t3.reshape(-1), rad, vp["bare"], vp["bd"], head_margin=0.0020, depth_tau=0.0024)
            im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            al_np = alp_p.clamp(0.0, 1.0).cpu().numpy()
            cv2.imwrite(str(t3_dir / f"track3_bishop_{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
            t3_metrics[vn] = _eval_view_legacy(im_u8, vd["ref"], al_np, vd["hm"], vd["sm"], vd["fg"], vd["bd"])

        g_rest_loc = (g_rest_16_np - hc[None, None, :]).astype(np.float32)
        g_side_i = np.where(g_roots[:, 0] >= float(style.part_x_m), 1, -1).astype(np.int32)
        caps = _build_capsules(hc, male=False)
        c_cfg = calibrate_cosserat_config_for_hairstyle(g_rest_loc, archetype=style.archetype)
        clip_r = synthesize_8regime_locomotion_clip("idle_breathe", n_frames=60, intensity=0.0, seed=1)
        clip_w = synthesize_8regime_locomotion_clip("curl_turbulent_wind", n_frames=60, intensity=1.1, seed=42)
        pos_h, _, _ = simulate_admm_cosserat_guides_torch(g_rest_loc, [clip_r, clip_w], head_center=hc, guide_side=g_side_i, capsules=caps, cfg=c_cfg, device=dev)
        phys_m = measure_motion_realism_metrics(g_rest_loc, pos_h[0].cpu().numpy(), pos_h[1].cpu().numpy())

        nbr_i_np, rest_nd_np = build_transverse_neighbor_rest_graph(g_rest_16_np, k_nbr=4)
        nbr_i_t = torch.as_tensor(nbr_i_np, device=dev, dtype=torch.long)
        rest_nd_t = torch.as_tensor(rest_nd_np, device=dev, dtype=torch.float32)
        tx_cache = AmortizedHairTransmittanceCache(light_rig, ema_alpha=0.65, update_every=2)
        vp_45 = v_gpu["03-02-45-degree-head"]
        ms_list = []
        for fi in range(18):
            f_i = (fi * 3) % 60
            t_f0 = time.perf_counter()
            g_w = pos_h[1, f_i] + hc_t.view(1, 1, 3)
            st_w, q_w = expand_cbhair_guides_to_strands_torch(g_w, g_rest_16, c_idx_t3, c_w_t3, child_off_t3)
            eps_g = compute_transverse_lock_strain_torch(g_w, nbr_i_t, rest_nd_t)
            eps_c = c_w_t3[:, 0:1] * eps_g[c_idx_t3[:, 0]] + c_w_t3[:, 1:2] * eps_g[c_idx_t3[:, 1]] + c_w_t3[:, 2:3] * eps_g[c_idx_t3[:, 2]]
            td_w, tm_w = tx_cache.update(st_w, hc_t)
            bg_w = strands_to_bishop_coupled_gaussians(st_w, q_bishop=q_w, strain_per_seg=eps_c, root_radius_m=0.00046, tip_radius_m=0.00020, ribbon_aspect=1.30, max_strain_widen=0.25, radius_mult=rm_t3, max_radius_m=0.0019)
            xy, d, co, ra, _ = project_bishop_coupled_gaussians(bg_w, vp_45["K"], vp_45["R"], vp_45["t"], vp_45["W"], vp_45["H"])
            rgb_w = compute_gaussian_hair_scattering(bg_w.means, bg_w.tangents, al_t3, rg_t3, vp_45["cam_pos"], light_rig, t_dir_lights=td_w, t_ms_lights=tm_w, output_srgb=True)
            _im, _ = rasterize_cylindrical_hair(xy, d, co, rgb_w, (op_t3 * (1.0 - 0.12 * eps_c)).reshape(-1), ra, vp_45["bare"], vp_45["bd"], head_margin=0.0020, depth_tau=0.0024)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            if fi >= 3:
                ms_list.append((time.perf_counter() - t_f0) * 1000.0)
        fps_768 = round(1000.0 / max(float(np.mean(ms_list)), 1e-3), 2)
    timings["track3_s"] = round(time.perf_counter() - t0, 2)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
    del opt_t2, sched_t2, st_fin, cyl_fin, col_fin, opac_fin, rough_fin, rad_m, s_t2_base, v_gpu
    del albedo_logit, opac_logit, rad_log, rough_logit, micro_g_delta, st_t3, bg_rest, pos_h
    _cleanup_cuda()

    # Track 1 Cycles
    t0 = time.perf_counter()
    t1_dir = out_dir / "02_track1_cycles"
    strand_mean_opac = opac_fin_np.mean(axis=1)
    keep_m = (layers_all != 3) | (strand_mean_opac >= 0.28)
    st_t1 = st_fin_np[keep_m]; col_t1_seg = col_fin_np[keep_m]; lay_t1 = layers_all[keep_m]
    c_idx_t1 = c_idx_all[keep_m]; c_w_t1 = c_w_all[keep_m]
    t2_al_knots = np.empty((len(st_t1), N_KNOTS, 3), dtype=np.float32)
    t2_al_knots[:, 0, :] = col_t1_seg[:, 0, :] * 0.68
    t2_al_knots[:, 1:-1, :] = 0.5 * (col_t1_seg[:, :-1, :] + col_t1_seg[:, 1:, :])
    t2_al_knots[:, -1, :] = col_t1_seg[:, -1, :] * 1.05
    baked_cycles, bake_info2 = bake_multiview_strand_albedo_v3(
        st_t1, train_views, train_refs, hc, strand_layer=lay_t1, gamma_inv_cycles=0.84, fiber_var_strength=0.62, seed=seed,
    )
    t2_lum = (0.2126 * t2_al_knots[..., 0] + 0.7152 * t2_al_knots[..., 1] + 0.0722 * t2_al_knots[..., 2]).clip(0.01, 0.99)
    t2_cyc = np.clip(t2_al_knots * (np.power(t2_lum, 0.84) / t2_lum)[..., None], 0.015, 0.985)
    strand_rgb_cycles = np.clip(0.65 * t2_cyc + 0.35 * baked_cycles, 0.015, 0.985).astype(np.float32)
    strands_npz = t1_dir / "vela_iter7_gpt26_track1.npz"
    np.savez_compressed(strands_npz, strands=st_t1, strand_rgb_lin=strand_rgb_cycles.astype(np.float16), child_guide_idx=c_idx_t1, child_guide_w=c_w_t1, strand_layer=lay_t1)
    rc_v, rc_f, rc_a = build_under_scalp_root_cap_mesh(scalp, offset_m=0.00035, inset_margin_m=0.006, fade_width_m=0.016)
    rc_npz = t1_dir / "vela_iter7_gpt26_root_cap.npz"
    np.savez_compressed(rc_npz, verts=rc_v, faces=rc_f, alpha=rc_a)

    med_lin = bake_info2["median_lin"]
    c_scale = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    hl_gains = {"front": 1.18, "side": 1.05, "back": 1.38, "top": 1.05}
    base_hmat = {
        "root_rgb_lin": [max(0.04, c * 0.62) for c in med_lin],
        "mid_rgb_lin": med_lin,
        "tip_rgb_lin": [min(0.98, c * 1.10) for c in med_lin],
        "root_cap_rgb_lin": [max(0.08, c * 0.72) for c in med_lin],
        "root_cap_opacity": 0.90, "color_scale": c_scale.tolist(),
        "roughness": 0.27, "radial_roughness": 0.36, "coat": 0.05, "cuticle_angle_deg": 2.0,
        "random_color": 0.06, "root_radius_m": 0.000185, "tip_radius_m": 0.000072,
    }
    cal_views = ["03-01-front-head", "03-03-profile-head", "03-05-back-head", "03-06-left-profile-head"]
    for cal_step in (1, 2, 3):
        cal_cfg = {
            "in_blend": aligned_blend, "studio_cfg_json": str(studio_cfg_6v_p),
            "strands_npz": str(strands_npz), "root_cap_npz": str(rc_npz),
            "hair_light_gains": dict(hl_gains), "max_bounces": 32, "transmission_bounces": 32, "curve_shape": "ROUNDED",
            "out_dir": str(t1_dir), "res": 384, "samples": 16, "prefix": f"cal_p{cal_step}",
            "use_point_color": True, "view_names": cal_views,
            "hair_material": dict(base_hmat, color_scale=c_scale.tolist()),
        }
        _run_blender_cycles(cal_cfg, t1_dir)
        ratios = {}
        for vn in cal_views:
            vd = all_vd[vn]; H_v, W_v = vd["hm"].shape[:2]
            pi = cv2.cvtColor(cv2.imread(str(t1_dir / f"cal_p{cal_step}_{vn}.png")), cv2.COLOR_BGR2RGB)
            pm = cv2.imread(str(t1_dir / f"cal_p{cal_step}_mask_{vn}.png"), 0)
            pi_r = cv2.resize(pi, (W_v, H_v), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            pm_r = cv2.resize(pm, (W_v, H_v), interpolation=cv2.INTER_AREA) > 96
            ov = pm_r & (vd["hm"] > 0.65)
            if int(ov.sum()) > 200:
                r_lin = _srgb_to_lin(vd["ref"][ov].astype(np.float32) / 255.0)
                p_lin = _srgb_to_lin(pi_r[ov])
                ratios[vn] = np.median(r_lin, axis=0) / np.maximum(np.median(p_lin, axis=0), 0.03)
        if ratios:
            mean_r = np.mean(list(ratios.values()), axis=0)
            c_scale = np.clip(c_scale * np.power(np.clip(mean_r, 0.55, 1.85), 0.72), 0.42, 1.95)
            g_ref = float(c_scale[1])
            c_scale[0] = float(np.clip(c_scale[0], g_ref * 0.96, g_ref * 1.12))
            c_scale[2] = float(np.clip(c_scale[2], g_ref * 0.90, g_ref * 1.06))
            if "03-01-front-head" in ratios and "03-05-back-head" in ratios:
                lf = float(np.mean(ratios["03-01-front-head"])); lb = float(np.mean(ratios["03-05-back-head"]))
                l_avg = 0.5 * (lf + lb)
                hl_gains["front"] = round(float(np.clip(hl_gains["front"] * ((lf / max(l_avg, 0.1)) ** 0.75), 0.55, 2.60)), 3)
                hl_gains["back"] = round(float(np.clip(hl_gains["back"] * ((lb / max(l_avg, 0.1)) ** 0.75), 0.55, 2.80)), 3)
            if "03-03-profile-head" in ratios:
                lp_v = float(np.mean(ratios["03-03-profile-head"]))
                l_avg_all = float(np.mean([np.mean(r) for r in ratios.values()]))
                hl_gains["side"] = round(float(np.clip(hl_gains["side"] * ((lp_v / max(l_avg_all, 0.1)) ** 0.65), 0.55, 2.20)), 3)

    fin_cfg = {
        "in_blend": aligned_blend, "studio_cfg_json": str(studio_cfg_6v_p),
        "strands_npz": str(strands_npz), "root_cap_npz": str(rc_npz),
        "hair_light_gains": dict(hl_gains), "max_bounces": 32, "transmission_bounces": 32, "curve_shape": "ROUNDED",
        "out_dir": str(t1_dir), "res": 768, "samples": 64, "prefix": "track1_cycles",
        "use_point_color": True, "view_names": train_names,
        "out_blend": str(t1_dir / "vela_iter7_gpt26_track1_cycles.blend"),
        "hair_material": dict(base_hmat, color_scale=c_scale.tolist()),
    }
    _run_blender_cycles(fin_cfg, t1_dir)
    t1_metrics: dict[str, Any] = {}
    for vn, _, _ in views_spec:
        vd = all_vd[vn]
        pr = cv2.cvtColor(cv2.imread(str(t1_dir / f"track1_cycles_{vn}.png")), cv2.COLOR_BGR2RGB)
        pm = cv2.imread(str(t1_dir / f"track1_cycles_mask_{vn}.png"), 0).astype(np.float32) / 255.0
        t1_metrics[vn] = _eval_view_legacy(pr, vd["ref"], pm, vd["hm"], vd["sm"], vd["fg"], vd["bd"])
    timings["track1_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    abc_p = out_dir / "vela_iter7_gpt26_ue5_groom.abc"
    abc_info = export_ue_groom_alembic(
        abc_p, guide_strands=g_rest_16_np, render_strands=st_t1,
        guide_uv=g_uv, render_uv=g_uv[c_idx_t1[:, 0]],
        guide_rgb=np.broadcast_to(g_albedo[:, None, :], (len(g_roots), N_KNOTS, 3)),
        render_rgb=strand_rgb_cycles, root_width_m=0.00018, tip_width_m=0.00007,
    )
    timings["export_abc_s"] = round(time.perf_counter() - t0, 2)
    timings["total_s"] = round(time.perf_counter() - t_start, 2)

    m1_tr = _summarize_split(t1_metrics, train_names)
    m2_tr = _summarize_split(t2_metrics, train_names)
    m3_tr = _summarize_split(t3_metrics, train_names)

    sheet_p = out_dir / "proof_sheet.png"
    _make_proof_sheet(
        f"Goal 00 Baseline Repro — Vela Iter 7 GPT-2.6 (ALL 6 VIEWS FITTED — NO HELD-OUT, seed={seed})",
        views_spec, all_vd,
        [
            ("Track 1: 125K Cycles", [f"Train6 IoU: {m1_tr['hair_iou']:.3f}", f"Train6 SB: {m1_tr['skin_bleed_pct']:.2f}%", f"dE_pal: {m1_tr['hair_dE_palette']:.2f}", f"dE_pix: {m1_tr['hair_dE_pixel_med']:.2f}", "NO HELD-OUT"], (90, 210, 150), t1_dir, "track1_cycles_", t1_metrics),
            ("Track 2: Cyl 3DGS", [f"Train6 IoU: {m2_tr['hair_iou']:.3f}", f"Train6 SB: {m2_tr['skin_bleed_pct']:.2f}%", f"dE_pal: {m2_tr['hair_dE_palette']:.2f}", f"dE_pix: {m2_tr['hair_dE_pixel_med']:.2f}", "NO HELD-OUT"], (240, 175, 70), t2_dir, "track2_gaussianhair_", t2_metrics),
            ("Track 3: Bishop 3DGS", [f"64K @ {fps_768:.1f} FPS", f"Train6 IoU: {m3_tr['hair_iou']:.3f}", f"Train6 SB: {m3_tr['skin_bleed_pct']:.2f}%", f"LSI={phys_m['lock_separation_index']:.3f}", "NO HELD-OUT"], (195, 130, 255), t3_dir, "track3_bishop_", t3_metrics),
        ],
        sheet_p,
    )
    shutil.copy2(sheet_p, BASELINE_DIR / f"{run_name}_proof_sheet.png")

    result = {
        "run_name": run_name,
        "character": "vela_marr_gpt26_6view",
        "seed": seed,
        "n_train_views": len(train_names),
        "train_views": train_names,
        "dev_val_views": [],
        "audit_note": "All 6 views are fitted during reconstruction and optimization; zero held-out validation views.",
        "style": style.__dict__,
        "trace_meta": trace_meta,
        "sculpt_meta_best": {"best_per_view_iou": sculpt_meta["best_per_view_iou"], "best_mean_iou": sculpt_meta["best_mean_iou"]},
        "expand_meta": exp_meta,
        "kept_strands_t1": int(keep_m.sum()),
        "timings": timings,
        "peak_vram_mb": peak_vram_mb,
        "tracks": {
            "cycles": {"train": m1_tr, "dev_val": {}, "per_view": t1_metrics, "color_scale": np.round(c_scale, 4).tolist(), "hair_light_gains": hl_gains},
            "gaussian": {"train": m2_tr, "dev_val": {}, "per_view": t2_metrics, "ply": ply_info},
            "bishop": {"train": m3_tr, "dev_val": {}, "per_view": t3_metrics, "fps_768": fps_768, "cbhair": cb_info, "physics": phys_m},
        },
        "exports": {
            "ue5_abc": abc_info,
            "cbhair_kb": cb_info["size_kb"],
            "ply_mb": round(ply_p.stat().st_size / (1024 * 1024), 2),
        },
        "input_files": input_files,
        "proof_sheet": str(sheet_p),
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[GOAL00 {run_name}] DONE in {timings['total_s']}s | VRAM={peak_vram_mb}MB | T1={m1_tr['hair_iou']} T2={m2_tr['hair_iou']} T3={m3_tr['hair_iou']}", flush=True)
    return result


def collect_environment() -> dict[str, Any]:
    git_commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    git_branch = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    blender_ver = subprocess.check_output([str(BLENDER), "--version"], text=True).splitlines()[0].strip()
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    ue_root = Path(r"C:\Users\user\Epic Games\UE_5.9")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(REPO_ROOT),
        "moppet_module": str(Path(moppet.__file__).resolve()),
        "git_commit": git_commit,
        "git_branch": git_branch,
        "os": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": gpu_info,
        "blender_path": str(BLENDER),
        "blender_version": blender_ver,
        "unreal_5_9_path": str(ue_root) if ue_root.exists() else None,
        "unreal_editor_cmd": str(ue_root / "Engine/Binaries/Win64/UnrealEditor-Cmd.exe") if (ue_root / "Engine/Binaries/Win64/UnrealEditor-Cmd.exe").exists() else None,
        "unit_convention": "meters (Z-up, -Y forward in Blender/Moppet; UE5 Alembic exported in cm via (-y, -x, z)*100)",
        "canonical_data_model": {
            "guides": "2048 clamped cubic B-splines (8 control points -> 24 eval knots, 0.0 mm root drift)",
            "strands": "125000 explicit polylines (16 knots, 4 logical layers: undercoat/body/canopy/halo)",
            "scalp": "256x256 canonical Lambert azimuthal UV, 6 anatomical zones, topological ear pinna exclusion",
            "exports": [".blend (Cycles CURVES)", ".ply (3DGS)", ".cbhair v2 (quantized guides ~122KB)", ".abc (Ogawa v1 UE5 Groom v1.5)"],
        },
        "packages": {
            "numpy": np.__version__,
            "cv2": cv2.__version__,
        },
    }


def compile_baseline_artifacts(results: dict[str, dict[str, Any]], seed: int) -> None:
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    env = collect_environment()
    (BASELINE_DIR / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    # Write unified baseline/metrics.csv comparing reported vs reproduced
    csv_rows: list[dict[str, Any]] = []
    for run_name, res in results.items():
        rep_run = REPORTED_BASELINES.get(run_name, {})
        for track in ("cycles", "gaussian", "bishop"):
            tdata = res["tracks"][track]
            rep_t = rep_run.get(track, {})
            tr = tdata.get("train", {})
            va = tdata.get("dev_val", {})
            csv_rows.append({
                "run": run_name,
                "character": res["character"],
                "track": track,
                "split_note": "train4_vs_devval0304" if res["dev_val_views"] else "all_6_views_fitted_no_heldout",
                "seed": seed,
                "repro_train_iou": tr.get("hair_iou"),
                "reported_train_iou": rep_t.get("train_iou"),
                "repro_devval_iou": va.get("hair_iou"),
                "reported_devval_iou": rep_t.get("dev_val_iou"),
                "repro_train_skin_bleed_pct": tr.get("skin_bleed_pct"),
                "reported_train_skin_bleed_pct": rep_t.get("skin_bleed_pct"),
                "repro_devval_skin_bleed_pct": va.get("skin_bleed_pct"),
                "repro_train_skin_bleed_weighted_pct": tr.get("skin_bleed_weighted_pct"),
                "repro_train_dE_palette": tr.get("hair_dE_palette"),
                "reported_dE_palette": rep_t.get("hair_dE_palette"),
                "repro_train_dE_pixel_med": tr.get("hair_dE_pixel_med"),
                "repro_devval_dE_pixel_med": va.get("hair_dE_pixel_med"),
                "repro_train_psnr_hair": tr.get("psnr_hair"),
                "reported_psnr_hair": rep_t.get("psnr_hair"),
                "repro_train_psnr_full": tr.get("psnr_full"),
                "track3_fps_768": tdata.get("fps_768"),
                "total_run_s": res["timings"]["total_s"],
                "peak_vram_mb": res["peak_vram_mb"],
            })
            # Also per-view rows for complete auditability
            for vn, vm in tdata.get("per_view", {}).items():
                is_val = vn in res["dev_val_views"]
                csv_rows.append({
                    "run": run_name,
                    "character": res["character"],
                    "track": track,
                    "split_note": f"view:{'dev_val' if is_val else 'train'}:{vn}",
                    "seed": seed,
                    "repro_train_iou": None if is_val else vm["hair_iou"],
                    "reported_train_iou": None,
                    "repro_devval_iou": vm["hair_iou"] if is_val else None,
                    "reported_devval_iou": None,
                    "repro_train_skin_bleed_pct": None if is_val else vm["skin_bleed_pct"],
                    "reported_train_skin_bleed_pct": None,
                    "repro_devval_skin_bleed_pct": vm["skin_bleed_pct"] if is_val else None,
                    "repro_train_skin_bleed_weighted_pct": None,
                    "repro_train_dE_palette": vm["hair_dE_palette"],
                    "reported_dE_palette": None,
                    "repro_train_dE_pixel_med": vm["hair_dE_pixel_med"],
                    "repro_devval_dE_pixel_med": vm["hair_dE_pixel_med"] if is_val else None,
                    "repro_train_psnr_hair": vm["psnr_hair"],
                    "reported_psnr_hair": None,
                    "repro_train_psnr_full": vm["psnr_full"],
                    "track3_fps_768": None,
                    "total_run_s": None,
                    "peak_vram_mb": None,
                })

    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    with (BASELINE_DIR / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    # Hash key frozen input assets
    input_hashes: dict[str, dict[str, Any]] = {}
    for run_name, res in results.items():
        rh: dict[str, Any] = {}
        for k, pstr in res.get("input_files", {}).items():
            p = Path(pstr)
            rh[k] = {"path": pstr, "exists": p.exists(), "sha256": sha256_file(p) if p.exists() else None, "bytes": p.stat().st_size if p.exists() else None}
        input_hashes[run_name] = rh

    manifest = {
        "goal": "00",
        "baseline_commit": env["git_commit"],
        "branch": env["git_branch"],
        "timestamp_utc": env["timestamp_utc"],
        "deterministic_seed": seed,
        "compute_budget_policy": {
            "default_hypotheses_per_goal": 3,
            "single_run_reference_wall_s": {k: v["timings"]["total_s"] for k, v in results.items()},
            "max_goal_gpu_minutes": 45,
            "stochastic_tolerance_note": "Fixed numpy + torch seeds (2026); CUDA atomicAdd in rasterizer backward introduces <= 0.003 IoU / <= 0.15 dE run-to-run float non-associativity tolerance.",
        },
        "missing_or_divergent_assets": [
            "scalp_rectified_flow.py and spectral_pca_prior.py have NO trained checkpoints (untrained at baseline f8b84fc).",
            "thorbo_v5_hair_beard saved JSON report (42k beard, c_scale=[0.1226,0.05,0.05], hl_gains=2.2/0.283/0.214) diverged from saved script 01b_run_thorbo_v5_hair_and_3d_beard.py (52k beard, c_scale>=0.45, hl_gains=1.15/1.05/1.25); baseline reproduces the verbatim saved script cleanly.",
            "Original reported 'Hair dE' column in brief is per-view MEDIAN palette CIE76 distance (hair_dE_palette), NOT per-pixel CIEDE2000; per-pixel median CIE76 is 3-15x higher and reported explicitly in metrics.csv.",
            "Original reported aggregate 'Skin bleed' averaged only the 4 training views while omitting held-out 03-04 (which had 66.8%-71.6% bleed on Vela Iter 5 due to diagonal visual-hull overhang over small exposed rear skin area).",
            "render_studio_hair_cycles.py assigns root_cap_obj.pass_index = 5 (same as hair_obj), causing hair masks in capped runs (vela_iter7, thorbo_v5) to include the matte root cap.",
        ],
        "runs": results,
        "input_hashes": input_hashes,
        "environment": env,
    }
    (BASELINE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cmd_txt = (
        "# Goal 00 Baseline Reproduction Commands (run from moppet workspace with PYTHONPATH pointing to agy-crybaby/src)\n"
        "$env:PYTHONPATH='C:\\Users\\Public\\Documents\\Github\\model-workflow\\agy-crybaby\\src'\n"
        "C:\\Users\\Public\\Documents\\Github\\model-workflow\\moppet\\.venv\\Scripts\\python.exe "
        "C:\\Users\\Public\\Documents\\Github\\model-workflow\\agy-crybaby\\benchmarks\\hair\\reproduce_baseline.py "
        f"--runs vela_iter5,thorbo_iter2,thorbo_v5_hair_beard,vela_iter7_gpt26 --seed {seed}\n"
    )
    (BASELINE_DIR / "commands.txt").write_text(cmd_txt, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=str, default="vela_iter5,thorbo_iter2,thorbo_v5_hair_beard,vela_iter7_gpt26")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    runners = {
        "vela_iter5": run_vela_iter5,
        "thorbo_iter2": run_thorbo_iter2,
        "thorbo_v5_hair_beard": run_thorbo_v5_hair_beard,
        "vela_iter7_gpt26": run_vela_iter7_gpt26,
    }
    selected = [r.strip() for r in args.runs.split(",") if r.strip()]
    results: dict[str, dict[str, Any]] = {}
    # Load any previously completed baseline runs so partial resumes still compile full manifest
    for name in runners:
        mp = RUNS_DIR / f"baseline_{name}" / "metrics.json"
        if mp.exists() and name not in selected:
            results[name] = json.loads(mp.read_text(encoding="utf-8"))

    for name in selected:
        if name not in runners:
            raise ValueError(f"Unknown baseline run: {name}")
        print(f"\n==================== REPRODUCING BASELINE: {name} ====================", flush=True)
        results[name] = runners[name](seed=args.seed)
        _cleanup_cuda()

    compile_baseline_artifacts(results, seed=args.seed)
    print(f"\n[GOAL 00] Compiled baseline manifest + metrics.csv + environment.json in {BASELINE_DIR}", flush=True)


if __name__ == "__main__":
    main()
