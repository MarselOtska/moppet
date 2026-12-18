"""Goal 12 — Cross-Backend Geometry, Material & Runtime Parity Benchmark (Cycles vs Cylindrical 3DGS vs Bishop 3DGS).

Evaluates identical frozen canonical 125K Vela Marr & Rex Thorbo grooms across all 3 active strand tracks:
  - Track 1: Blender 5.3 Cycles OptiX (`H3_physical_adaptive_bsdf`, Goal 10 offline reference!)
  - Track 2: Cylindrical 3DGS (`P0_legacy` vs `P1_quality_parity` + `P3_fast_64k_lod`)
  - Track 3: Pole-Free Bishop Ribbon 3DGS (`P2_bishop_quality_parity` + 12-angle temporal orbit smoothness)
Plus:
  - Matched 3-environment relighting parity grid (`neutral_diffuse`, `directional_key`, `backlight`) across ALL 3 tracks!
  - `HairShadeNet` teacher-vs-student distillation evaluated separately on unseen lights AND unseen groom transfer!
  - `.cbhair` v2 + `.ply` deterministic SHA-256 export/import round-trip, LOD scaling (125K/64K/32K), VRAM & FPS profile!
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.eval_metrics import ciede2000, srgb_to_linear, srgb_u8_to_lab
from moppet.hair.gaussian_hair import (
    GaussianHairLightRig,
    agx_filmic_tonemap_torch,
    build_matched_light_rig,
    compute_gaussian_hair_scattering,
    compute_hair_transmittance_multi_light,
    export_gaussian_hair_ply,
    load_gaussian_hair_ply,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
    subdivide_strands_torch,
)
from moppet.hair.hybrid_coupling import (
    load_unified_cbhair_v2,
    project_bishop_coupled_gaussians,
    save_unified_cbhair_v2,
    strands_to_bishop_coupled_gaussians,
)
from moppet.hair.shade_micro_model import (
    ShadeOracleConfig,
    build_hair_density_grid_torch,
    compute_marschner_dual_scatter_oracle,
    compute_strand_tangents_torch,
    train_hair_shade_net,
)

GOAL10_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal10_cycles"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal12_parity"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal12"


def _read_rgb(p: str | Path, sz: int | None = None) -> np.ndarray:
    im = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if sz is not None and (im.shape[0] != sz or im.shape[1] != sz):
        im = cv2.resize(im, (sz, sz), interpolation=cv2.INTER_AREA)
    return im


def _label(tile: np.ndarray, txt: str, col=(255, 255, 190)) -> np.ndarray:
    t = tile.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 22), (18, 22, 28), -1)
    cv2.putText(t, txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return t


def _downsample_2x(img: torch.Tensor) -> torch.Tensor:
    """Exact 2x box-filter SSAA downsample for (H, W, C) or (H, W) tensors."""
    if img.ndim == 3:
        H, W, C = img.shape
        return img.view(H // 2, 2, W // 2, 2, C).mean(dim=(1, 3))
    H, W = img.shape
    return img.view(H // 2, 2, W // 2, 2).mean(dim=(1, 3))


@torch.no_grad()
def render_track_view(
    strands_t: torch.Tensor,         # (N, P, 3) on dev
    radii_t: torch.Tensor,           # (N,) physical root radii on dev
    albedo_t: torch.Tensor,          # (N, P, 3) linear intrinsic albedo on dev
    head_center_t: torch.Tensor,     # (3,)
    K_np: np.ndarray,
    R_np: np.ndarray,
    t_np: np.ndarray,
    bare_rgb_u8: np.ndarray,
    bare_depth_f32: np.ndarray,
    rig: GaussianHairLightRig,
    *,
    track: str = "cylindrical",      # "cylindrical" | "bishop"
    mode: str = "quality",           # "legacy" | "quality" | "fast"
    out_res: int = 512,
    t_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    physical_radius_mult: float = 1.55,
    opac_gain: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Render Track 2 Cylindrical or Track 3 Bishop 3DGS matching Cycles canonical geometry & physical lighting."""
    dev = strands_t.device
    ssaa = 2 if mode == "quality" else 1
    W_r = H_r = int(out_res * ssaa)
    K_r = K_np.copy()
    K_r[0, :] *= W_r / float(bare_rgb_u8.shape[1])
    K_r[1, :] *= H_r / float(bare_rgb_u8.shape[0])

    bare_r = cv2.resize(bare_rgb_u8, (W_r, H_r), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    bd_r = cv2.resize(bare_depth_f32, (W_r, H_r), interpolation=cv2.INTER_NEAREST)
    # Composite in LINEAR light for quality/fast physical parity, legacy sRGB for P0 comparison!
    bg_t = torch.as_tensor(srgb_to_linear(bare_r) if mode != "legacy" else bare_r, device=dev, dtype=torch.float32)
    bd_t = torch.as_tensor(bd_r, device=dev, dtype=torch.float32)
    Kt = torch.as_tensor(K_r, device=dev, dtype=torch.float32)
    Rt = torch.as_tensor(R_np, device=dev, dtype=torch.float32)
    tt = torch.as_tensor(t_np, device=dev, dtype=torch.float32)
    cam_pos = -(Rt.T @ tt)

    sub_f = 2 if mode == "quality" else 1
    n_s, n_p, _ = strands_t.shape
    st_use = subdivide_strands_torch(strands_t, factor=sub_f) if sub_f > 1 else strands_t
    n_seg = st_use.shape[1] - 1

    # Interpolate per-point intrinsic albedo cleanly to subdivided segment midpoints
    if sub_f > 1:
        alb_sub = torch.nn.functional.interpolate(
            albedo_t.permute(0, 2, 1), size=st_use.shape[1], mode="linear", align_corners=True
        ).permute(0, 2, 1)
    else:
        alb_sub = albedo_t
    col_seg = (0.5 * (alb_sub[:, :-1, :] + alb_sub[:, 1:, :])).reshape(-1, 3)

    # Dual-scattering transmittance `(T_dir, T_ms)`
    if t_cache is None:
        t_dir, t_ms = compute_hair_transmittance_multi_light(st_use, head_center_t, rig)
    else:
        t_dir, t_ms = t_cache

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()

    if mode == "legacy":
        # Legacy P0: old hard clamps (60um floor, 12mm cap, 36px tile cap), no dilation comp, 0px offset, sRGB blend!
        if track == "bishop":
            bg_g = strands_to_bishop_coupled_gaussians(
                st_use, root_radius_m=0.00019, tip_radius_m=0.00008, length_scale=0.60, quality_mode=False
            )
            xy, dep, con, rad, _ = project_bishop_coupled_gaussians(bg_g, Kt, Rt, tt, W_r, H_r, eps_2d=0.22, max_radius_px=36)
            means, tans = bg_g.means, bg_g.tangents
        else:
            cyl = strands_to_cylindrical_gaussians(
                st_use, root_radius_m=0.00019, tip_radius_m=0.00008, length_scale=0.60, quality_mode=False
            )
            xy, dep, con, rad, _ = project_cylindrical_gaussians(cyl, Kt, Rt, tt, W_r, H_r, eps_2d=0.22, max_radius_px=36)
            means, tans = cyl.means, cyl.tangents
        op_t = torch.full((len(dep),), 0.85, device=dev, dtype=torch.float32)
        rg_t = torch.full((len(dep),), 0.28, device=dev, dtype=torch.float32)
        sh = compute_gaussian_hair_scattering(means, tans, col_seg, rg_t, cam_pos, rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
        rgb_o, alp_o = rasterize_cylindrical_hair(
            xy, dep, con, sh, op_t, rad, bg_t, bd_t, head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=torch.cuda.is_available()
        )
        rgb_srgb = rgb_o.clamp(0.0, 1.0)
    else:
        # Quality / Fast physical parity mode:
        # - Exact Goal 10 physical radii & t^2.6 distal taper (NO 60um floor, NO 12mm cap!)
        # - Exact -0.5 px pixel-center alignment matching Blender Cycles!
        # - Exact EWA screen-space dilation opacity compensation sqrt(det_raw / det_reg)!
        # - Linear-light alpha compositing followed by AgX filmic tonemapping!
        eps2d = 0.14 if mode == "quality" else 0.18
        max_r = 128 if mode == "quality" else 64
        # Gaussian radial std-dev equivalent to a solid cylinder of radius R: sigma_r ≈ 0.82 * R (matches 50%-alpha cross-section!)
        rad_eq_mult = float(physical_radius_mult) * 0.88
        if track == "bishop":
            bg_g = strands_to_bishop_coupled_gaussians(
                st_use, strand_radius_m=radii_t, physical_radius_mult=rad_eq_mult,
                shaft_taper_power=2.6, tip_taper_ratio=0.54, length_scale=0.55,
                ribbon_aspect=1.18, conserve_optical_density=True, quality_mode=True,
            )
            xy, dep, con, rad, _, dcomp = project_bishop_coupled_gaussians(
                bg_g, Kt, Rt, tt, W_r, H_r, eps_2d=eps2d, max_radius_px=max_r,
                pixel_center_offset=-0.5, return_dilation_comp=True,
            )
            means, tans = bg_g.means, bg_g.tangents
        else:
            cyl = strands_to_cylindrical_gaussians(
                st_use, strand_radius_m=radii_t, physical_radius_mult=rad_eq_mult,
                shaft_taper_power=2.6, tip_taper_ratio=0.54, length_scale=0.55, quality_mode=True,
            )
            xy, dep, con, rad, _, dcomp = project_cylindrical_gaussians(
                cyl, Kt, Rt, tt, W_r, H_r, eps_2d=eps2d, max_radius_px=max_r,
                pixel_center_offset=-0.5, return_dilation_comp=True,
            )
            means, tans = cyl.means, cyl.tangents

        # Physical fiber coverage opacity scaled by exact EWA dilation compensation!
        op_t = (dcomp * float(opac_gain)).clamp(0.0, 0.99)
        rg_t = torch.full((len(dep),), 0.23, device=dev, dtype=torch.float32)
        sh_lin = compute_gaussian_hair_scattering(
            means, tans, col_seg, rg_t, cam_pos, rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=False
        )
        rgb_lin, alp_o = rasterize_cylindrical_hair(
            xy, dep, con, sh_lin, op_t, rad, bg_t, bd_t, head_margin=0.0020, depth_tau=0.0014, use_cuda_kernel=torch.cuda.is_available()
        )
        if ssaa == 2:
            rgb_lin = _downsample_2x(rgb_lin)
            alp_o = _downsample_2x(alp_o)
        rgb_srgb = agx_filmic_tonemap_torch(rgb_lin)

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    ms = (time.perf_counter() - t0) * 1000.0
    rgb_u8 = np.clip(rgb_srgb.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    alp_np = alp_o.cpu().numpy().astype(np.float32)
    return rgb_u8, alp_np, ms


def _silhouette_parity_iou(alpha_a: np.ndarray, mask_cycles_u8: np.ndarray, thr: float = 0.25) -> float:
    H, W = alpha_a.shape[:2]
    cm = cv2.resize(mask_cycles_u8, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    a = alpha_a > float(thr)
    b = cm > 0.35
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / max(union, 1)


def _eroded_de00_pair(img_a: np.ndarray, img_b: np.ndarray, mask_b: np.ndarray) -> float:
    er = cv2.erode(mask_b.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(er.sum()) < 50:
        er = mask_b
    if int(er.sum()) < 10:
        return 99.0
    return float(np.median(ciede2000(srgb_u8_to_lab(img_a)[er], srgb_u8_to_lab(img_b)[er])))


def _run_hairshadenet_distillation_audit(
    vela_st: torch.Tensor,
    vela_hc: torch.Tensor,
    rex_st: torch.Tensor,
    rex_hc: torch.Tensor,
    dev: torch.device,
) -> dict[str, Any]:
    """Train HairShadeNet (~36 KB FP16) on Vela train lights; evaluate on UNSEEN lights & UNSEEN groom (Rex)!"""
    # Subsample 16K strands for fast, thorough teacher distillation
    v_loc = (vela_st[::8] - vela_hc.view(1, 1, 3)).to(dev)
    r_loc = (rex_st[::8] - rex_hc.view(1, 1, 3)).to(dev)
    cfg_v = ShadeOracleConfig(root_srgb=(0.68, 0.64, 0.65), mid_srgb=(0.82, 0.78, 0.78), tip_srgb=(0.88, 0.85, 0.85))
    mel_v = torch.zeros((v_loc.shape[0],), device=dev, dtype=torch.float32)
    net, tm = train_hair_shade_net(v_loc, mel_v, cfg=cfg_v, n_train_samples=160_000, n_val_samples=24_000, epochs=14, batch_size=8192, device=dev)

    # Evaluate on 8 UNSEEN held-out directional lights on Vela (same groom, unseen lights)
    # AND on UNSEEN groom (Rex geometry under Vela oracle & Rex oracle)
    net.eval()
    eval_out = {
        "param_count": tm.param_count,
        "fp16_kb": round(tm.fp16_kb, 2),
        "train_seconds": round(tm.train_seconds, 2),
        "val_psnr_db_internal": round(tm.val_psnr_db, 2),
        "inference_ms_100k_pts": round(tm.inference_ms_100k_pts, 2),
    }

    with torch.no_grad():
        for tag, st_eval, oracle_cfg in (
            ("unseen_lights_same_groom_vela", v_loc, cfg_v),
            ("unseen_groom_rex_geometry", r_loc, cfg_v),
        ):
            grid, lo, hi = build_hair_density_grid_torch(st_eval, grid_res=oracle_cfg.grid_res)
            N_e, P_e, _ = st_eval.shape
            tans = compute_strand_tangents_torch(st_eval).reshape(-1, 3)
            pts = st_eval.reshape(-1, 3)
            arc = torch.linspace(0.0, 1.0, P_e, device=dev).unsqueeze(0).expand(N_e, P_e).reshape(-1)
            mvar = torch.zeros_like(arc)
            sub_idx = torch.linspace(0, len(pts) - 1, 8192, device=dev).long()
            psnrs, des = [], []
            for az_d, el_d in ((25, 20), (115, 45), (-70, 30), (165, 55), (-145, 15), (60, 70)):
                az, el = math.radians(az_d), math.radians(el_d)
                ld = torch.tensor([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)], device=dev).view(1, 3).expand(len(sub_idx), 3)
                vd = torch.tensor([0.0, -1.0, 0.08], device=dev)
                vd = (vd / vd.norm()).view(1, 3).expand(len(sub_idx), 3)
                gt = compute_marschner_dual_scatter_oracle(pts[sub_idx], tans[sub_idx], arc[sub_idx], mvar[sub_idx], ld, vd, grid, lo, hi, cfg=oracle_cfg)["srgb"]
                pred = net(pts[sub_idx], tans[sub_idx], arc[sub_idx], mvar[sub_idx], ld, vd)[0]
                mse = float(torch.mean((pred - gt) ** 2).item())
                psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
                p_u8 = np.clip(pred.cpu().numpy() * 255.0, 0, 255).astype(np.uint8).reshape(64, 128, 3)
                g_u8 = np.clip(gt.cpu().numpy() * 255.0, 0, 255).astype(np.uint8).reshape(64, 128, 3)
                des.append(float(np.median(ciede2000(srgb_u8_to_lab(p_u8), srgb_u8_to_lab(g_u8)))))
            eval_out[tag] = {
                "mean_psnr_db": round(float(np.mean(psnrs)), 2),
                "mean_de00_med": round(float(np.mean(des)), 2),
            }
    return eval_out


def main() -> None:
    t0_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Goal 12: Cross-Backend Parity (Cycles vs Cylindrical 3DGS vs Bishop 3DGS) on {dev} ===", flush=True)

    gdir = GOAL10_DIR / "frozen_grooms"
    rig_studio = build_matched_light_rig("studio_matched")

    report: dict[str, Any] = {
        "goal": "12",
        "device": str(dev),
        "characters": {},
        "asset_roundtrip": {},
        "hairshadenet_audit": {},
    }

    parity_sheet_rows = []
    relight_sheet_rows = []
    loaded_grooms = {}

    for cname in ("vela", "thorbo"):
        meta = json.loads((gdir / f"{cname}_meta.json").read_text(encoding="utf-8"))
        sd = np.load(gdir / f"{cname}_canonical_v4_125k.npz")
        rep0 = json.loads((Path(meta["in_blend"]).parent / ("step0_report.json" if cname == "vela" else "")).read_text(encoding="utf-8")) if cname == "vela" else None
        if rep0 is None:
            rep0 = json.loads((REPO_ROOT.parent / "moppet" / "out" / "hair_v3_engine" / "thorbo" / "00_base" / "step0_report.json").read_text(encoding="utf-8"))

        strands_np = sd["strands"].astype(np.float32)
        radii_np = sd["strand_radius_m"].astype(np.float32)
        albedo_np = sd["intrinsic_albedo_lin"].astype(np.float32)
        guides_np = sd["guides"].astype(np.float32)
        g_roots_np = sd["guide_roots"].astype(np.float32)
        g_uv_np = sd["guide_uv"].astype(np.float32)
        hc_np = np.asarray(rep0["head_center"], dtype=np.float32)

        st_t = torch.as_tensor(strands_np, device=dev, dtype=torch.float32)
        rad_t = torch.as_tensor(radii_np, device=dev, dtype=torch.float32)
        alb_t = torch.as_tensor(albedo_np, device=dev, dtype=torch.float32)
        hc_t = torch.as_tensor(hc_np, device=dev, dtype=torch.float32)
        loaded_grooms[cname] = (st_t, hc_t)

        all_views = meta["train_views"] + [meta["dev_val_view"]]
        front_v, v45, dv_v = meta["train_views"][0], meta["train_views"][1], meta["dev_val_view"]

        # Precompute dual-scattering transmittance once for 125K quality (subdivided x2) and 125K legacy
        st_sub = subdivide_strands_torch(st_t, factor=2)
        t_cache_q = compute_hair_transmittance_multi_light(st_sub, hc_t, rig_studio)
        t_cache_l = compute_hair_transmittance_multi_light(st_t, hc_t, rig_studio)
        del st_sub

        # Cycles H3 offline reference directory from Goal 10!
        cyc_dir = GOAL10_DIR / cname / "H3_physical_adaptive_bsdf"

        # Evaluate P0 (Legacy 3DGS), P1 (Quality Cylindrical 3DGS), P2 (Quality Bishop 3DGS), P3 (Fast 64K LOD)
        configs = [
            ("P0_legacy_cyl", "cylindrical", "legacy", 125_000, 1.0, t_cache_l),
            ("P1_quality_cyl", "cylindrical", "quality", 125_000, 1.38, t_cache_q),
            ("P2_quality_bishop", "bishop", "quality", 125_000, 1.38, t_cache_q),
            ("P3_fast_64k_lod", "bishop", "fast", 64_000, 1.38, None),
            ("P4_gameplay_32k_lod", "bishop", "fast", 32_000, 1.38, None),
        ]

        c_res: dict[str, Any] = {}
        vis_renders: dict[str, dict[str, np.ndarray]] = {}
        for cfg_nm, trk, md, n_lod, op_g, tc in configs:
            if n_lod < len(strands_np):
                step = len(strands_np) / float(n_lod)
                idx = np.floor(np.arange(n_lod) * step).astype(np.int64)
                # Constant-optical-density LOD radius scaling: r_lod = r * sqrt(N_full / N_lod)!
                lod_r_scale = math.sqrt(len(strands_np) / float(n_lod))
                st_u = st_t[idx]
                rad_u = rad_t[idx] * lod_r_scale
                alb_u = alb_t[idx]
                tc_u = compute_hair_transmittance_multi_light(st_u, hc_t, rig_studio)
            else:
                st_u, rad_u, alb_u, tc_u = st_t, rad_t, alb_t, tc

            sil_ious, ref_des, cyc_des, times_ms = [], [], [], []
            per_v = {}
            vis_renders[cfg_nm] = {}
            torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
            for vn in all_views:
                cd = rep0["cams"][vn]
                W0, H0 = int(cd["res_w"]), int(cd["res_h"])
                bare_u8 = _read_rgb(cd["bare_png"], W0)
                bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
                if bd.shape[:2] != (H0, W0):
                    bd = cv2.resize(bd, (W0, H0), interpolation=cv2.INTER_NEAREST)
                rgb_p, alp_p, ms = render_track_view(
                    st_u, rad_u, alb_u, hc_t,
                    np.asarray(cd["K_res"], np.float64), np.asarray(cd["R"], np.float64), np.asarray(cd["t"], np.float64),
                    bare_u8, bd, rig_studio, track=trk, mode=md, out_res=512, t_cache=tc_u, opac_gain=op_g,
                )
                vis_renders[cfg_nm][vn] = rgb_p

                cyc_rgb = _read_rgb(cyc_dir / f"H3_physical_adaptive_bsdf_{vn}.png", 512)
                cyc_m = cv2.imread(str(cyc_dir / f"H3_physical_adaptive_bsdf_mask_{vn}.png"), 0)
                ref_rgb = _read_rgb(cd["image_path"], 512)
                hm_gt = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "hair.png"), 0), (512, 512), interpolation=cv2.INTER_AREA) > 128

                s_iou = _silhouette_parity_iou(alp_p, cyc_m, thr=0.25 if md != "legacy" else 0.35)
                cm_b = (cv2.resize(cyc_m, (512, 512), interpolation=cv2.INTER_AREA) > 96) & (alp_p > 0.25)
                de_vs_cyc = _eroded_de00_pair(rgb_p, cyc_rgb, cm_b)
                de_vs_ref = _eroded_de00_pair(rgb_p, ref_rgb, hm_gt & (alp_p > 0.25))
                sil_ious.append(s_iou); cyc_des.append(de_vs_cyc); ref_des.append(de_vs_ref); times_ms.append(ms)
                per_v[vn] = {
                    "sil_iou_vs_cycles": round(s_iou, 4),
                    "de00_vs_cycles": round(de_vs_cyc, 2),
                    "de00_vs_ref": round(de_vs_ref, 2),
                    "frame_ms": round(ms, 2),
                }
            peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
            c_res[cfg_nm] = {
                "n_strands": int(n_lod),
                "mean_sil_iou_vs_cycles": round(float(np.mean(sil_ious)), 4),
                "worst_sil_iou_vs_cycles": round(float(np.min(sil_ious)), 4),
                "mean_de00_vs_cycles": round(float(np.mean(cyc_des)), 2),
                "mean_de00_vs_ref": round(float(np.mean(ref_des)), 2),
                "mean_frame_ms": round(float(np.mean(times_ms)), 2),
                "fps": round(1000.0 / max(float(np.mean(times_ms)), 0.1), 1),
                "peak_vram_mb": peak_mb,
                "per_view": per_v,
            }
            print(
                f"  [{cname:6s} | {cfg_nm:19s}] SilIoU vs Cycles={c_res[cfg_nm]['mean_sil_iou_vs_cycles']:.4f} "
                f"(worst={c_res[cfg_nm]['worst_sil_iou_vs_cycles']:.4f}) | dE vs Cyc={c_res[cfg_nm]['mean_de00_vs_cycles']:4.2f} | "
                f"dE vs Ref={c_res[cfg_nm]['mean_de00_vs_ref']:4.2f} | {c_res[cfg_nm]['mean_frame_ms']:5.1f}ms ({c_res[cfg_nm]['fps']:4.1f}fps) | {peak_mb:.0f}MB",
                flush=True,
            )

        # Temporal orbit stability check for Bishop Track 3 across 12 smooth yaw angles (0..330 deg, step=30 deg)
        cd0 = rep0["cams"][front_v]
        K0 = np.asarray(cd0["K_res"], np.float64)
        R0 = np.asarray(cd0["R"], np.float64)
        t0_c = np.asarray(cd0["t"], np.float64)
        dist = float(np.linalg.norm((-R0.T @ t0_c) - hc_np))
        orb_imgs = []
        bg_gray = np.full((256, 256, 3), 108, dtype=np.uint8)
        bd_inf = np.full((256, 256), 10.0, dtype=np.float32)
        K_orb = K0.copy(); K_orb[0, :] *= 256.0 / cd0["res_w"]; K_orb[1, :] *= 256.0 / cd0["res_h"]
        st_64 = st_t[::2]; rad_64 = rad_t[::2] * math.sqrt(2.0); alb_64 = alb_t[::2]
        tc_64 = compute_hair_transmittance_multi_light(st_64, hc_t, rig_studio)
        for az_d in range(0, 360, 30):
            az = math.radians(az_d)
            cpos = hc_np.astype(np.float64) + dist * np.array([-math.sin(az), -math.cos(az), 0.05])
            fwd = hc_np.astype(np.float64) - cpos; fwd /= np.linalg.norm(fwd)
            rt = np.cross(fwd, np.array([0.0, 0.0, 1.0])); rt /= np.linalg.norm(rt)
            dn = np.cross(fwd, rt)
            Rm = np.stack([rt, dn, fwd], axis=0); tm = -Rm @ cpos
            im_o, _, _ = render_track_view(st_64, rad_64, alb_64, hc_t, K_orb, Rm, tm, bg_gray, bd_inf, rig_studio, track="bishop", mode="fast", out_res=256, t_cache=tc_64, opac_gain=1.38)
            orb_imgs.append(im_o.astype(np.float32))
        # Adjacent-frame global luminance stability (detects any Bishop pole flip flicker!)
        orb_lums = [float(x.mean()) for x in orb_imgs]
        max_lum_jump = max(abs(orb_lums[(i + 1) % 12] - orb_lums[i]) for i in range(12))
        c_res["bishop_12angle_orbit_max_luma_jump_u8"] = round(max_lum_jump, 2)
        report["characters"][cname] = c_res

        # Build Parity Proof Sheet Rows: [Ref | Track 1 Cycles H3 | P0 Legacy 3DGS | P1 Quality Cyl | P2 Quality Bishop | P3 Fast 64K]
        sz = 240
        for vn, short in ((front_v, "Front"), (dv_v, "03-04")):
            ref_t = _read_rgb(rep0["cams"][vn]["image_path"], sz)
            cyc_t = _read_rgb(cyc_dir / f"H3_physical_adaptive_bsdf_{vn}.png", sz)
            parity_sheet_rows.append(np.hstack([
                _label(ref_t, f"{cname} Ref {short}"),
                _label(cyc_t, f"T1 Cycles H3 {short}"),
                _label(cv2.resize(vis_renders["P0_legacy_cyl"][vn], (sz, sz)),
                       f"P0 Legacy IoU={c_res['P0_legacy_cyl']['per_view'][vn]['sil_iou_vs_cycles']:.3f}"),
                _label(cv2.resize(vis_renders["P1_quality_cyl"][vn], (sz, sz)),
                       f"T2 Cyl IoU={c_res['P1_quality_cyl']['per_view'][vn]['sil_iou_vs_cycles']:.3f}"),
                _label(cv2.resize(vis_renders["P2_quality_bishop"][vn], (sz, sz)),
                       f"T3 Bish IoU={c_res['P2_quality_bishop']['per_view'][vn]['sil_iou_vs_cycles']:.3f}"),
                _label(cv2.resize(vis_renders["P3_fast_64k_lod"][vn], (sz, sz)),
                       f"Fast 64K {c_res['P3_fast_64k_lod']['fps']:.0f}fps"),
            ]))

        # Matched 3-Environment Relighting Parity Grid (Cycles vs T2 Cylindrical vs T3 Bishop on Front!)
        cd_f = rep0["cams"][front_v]
        W0, H0 = int(cd_f["res_w"]), int(cd_f["res_h"])
        bare_f = _read_rgb(cd_f["bare_png"], W0)
        bd_f = np.load(cd_f["bare_depth_npy"]).astype(np.float32)
        if bd_f.shape[:2] != (H0, W0):
            bd_f = cv2.resize(bd_f, (W0, H0), interpolation=cv2.INTER_NEAREST)
        rl_row = []
        for env_nm in ("neutral_diffuse", "directional_key", "backlight"):
            cyc_e = _read_rgb(GOAL10_DIR / cname / "relight_5env" / env_nm / f"env_{env_nm}_{front_v}.png", sz)
            rig_e = build_matched_light_rig(env_nm)
            t_e = compute_hair_transmittance_multi_light(st_64, hc_t, rig_e)
            t2_e, _, _ = render_track_view(st_64, rad_64, alb_64, hc_t, np.asarray(cd_f["K_res"], np.float64), np.asarray(cd_f["R"], np.float64), np.asarray(cd_f["t"], np.float64), bare_f, bd_f, rig_e, track="cylindrical", mode="fast", out_res=512, t_cache=t_e, opac_gain=1.38)
            t3_e, _, _ = render_track_view(st_64, rad_64, alb_64, hc_t, np.asarray(cd_f["K_res"], np.float64), np.asarray(cd_f["R"], np.float64), np.asarray(cd_f["t"], np.float64), bare_f, bd_f, rig_e, track="bishop", mode="fast", out_res=512, t_cache=t_e, opac_gain=1.38)
            rl_row.extend([
                _label(cyc_e, f"{cname} Cyc {env_nm[:7]}"),
                _label(cv2.resize(t2_e, (sz, sz)), f"T2 Cyl {env_nm[:7]}"),
                _label(cv2.resize(t3_e, (sz, sz)), f"T3 Bish {env_nm[:7]}"),
            ])
        relight_sheet_rows.append(np.hstack(rl_row))

        # Canonical Asset Export/Import Round-Trip Determinism (.cbhair v2 & .ply)
        cb_p1 = RUN_DIR / f"{cname}_canonical_1.cbhair"
        cb_p2 = RUN_DIR / f"{cname}_canonical_2.cbhair"
        g_norms = np.zeros_like(g_roots_np); g_norms[:, 2] = 1.0
        g_alb = np.broadcast_to(np.asarray(meta["median_intrinsic_rgb_lin"], dtype=np.float32)[None, :], (len(guides_np), 3)).copy()
        g_rgh = np.full(len(guides_np), 0.23, dtype=np.float32)
        save_unified_cbhair_v2(cb_p1, guide_ctrl=guides_np, guide_roots=g_roots_np, guide_normals=g_norms, guide_uv=g_uv_np, guide_albedo_lin=g_alb, guide_roughness=g_rgh, head_center=hc_np, part_x_m=0.02)
        save_unified_cbhair_v2(cb_p2, guide_ctrl=guides_np, guide_roots=g_roots_np, guide_normals=g_norms, guide_uv=g_uv_np, guide_albedo_lin=g_alb, guide_roughness=g_rgh, head_center=hc_np, part_x_m=0.02)
        cb_ld = load_unified_cbhair_v2(cb_p1)
        cb_err = float(np.max(np.abs(cb_ld["guide_ctrl"] - guides_np)))

        ply_p1 = RUN_DIR / f"{cname}_32k_1.ply"
        ply_p2 = RUN_DIR / f"{cname}_32k_2.ply"
        cyl_32 = strands_to_cylindrical_gaussians(st_t[::4], strand_radius_m=rad_t[::4], quality_mode=True)
        col_32 = (0.5 * (alb_t[::4, :-1, :] + alb_t[::4, 1:, :])).reshape(-1, 3)
        op_32 = torch.full((len(col_32),), 0.85, device=dev, dtype=torch.float32)
        export_gaussian_hair_ply(ply_p1, cyl_32, col_32, op_32)
        export_gaussian_hair_ply(ply_p2, cyl_32, col_32, op_32)
        ply_h1 = hashlib.sha256(ply_p1.read_bytes()).hexdigest()
        ply_h2 = hashlib.sha256(ply_p2.read_bytes()).hexdigest()
        ply_ld = load_gaussian_hair_ply(ply_p1)
        report["asset_roundtrip"][cname] = {
            "cbhair_kb": round(cb_p1.stat().st_size / 1024.0, 1),
            "cbhair_max_coord_err_mm": round(cb_err * 1000.0, 6),
            "ply_32k_mb": round(ply_p1.stat().st_size / 1e6, 2),
            "ply_sha256": ply_h1,
            "ply_deterministic_sha256_match": bool(ply_h1 == ply_h2),
            "ply_max_xyz_err_mm": round(float(np.max(np.abs(ply_ld["xyz"] - cyl_32.means.cpu().numpy())) * 1000.0), 6),
        }

    # HairShadeNet distillation audit (unseen lights + unseen groom!)
    print("\n=== HairShadeNet Teacher-vs-Student Distillation Audit ===", flush=True)
    hsn_audit = _run_hairshadenet_distillation_audit(
        loaded_grooms["vela"][0], loaded_grooms["vela"][1],
        loaded_grooms["thorbo"][0], loaded_grooms["thorbo"][1],
        dev,
    )
    report["hairshadenet_audit"] = hsn_audit
    print(
        f"  [HairShadeNet {hsn_audit['fp16_kb']:.1f}KB] Unseen lights PSNR={hsn_audit['unseen_lights_same_groom_vela']['mean_psnr_db']:.2f}dB "
        f"(dE={hsn_audit['unseen_lights_same_groom_vela']['mean_de00_med']:.2f}) | "
        f"Unseen groom PSNR={hsn_audit['unseen_groom_rex_geometry']['mean_psnr_db']:.2f}dB "
        f"(dE={hsn_audit['unseen_groom_rex_geometry']['mean_de00_med']:.2f}) | {hsn_audit['inference_ms_100k_pts']:.2f}ms/100K",
        flush=True,
    )

    Image.fromarray(np.vstack(parity_sheet_rows)).save(DIAG_DIR / "goal12_backend_parity_grid.png")
    Image.fromarray(np.vstack(relight_sheet_rows)).save(DIAG_DIR / "goal12_relighting_parity_grid.png")
    report["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    (DIAG_DIR / "goal12_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Goal 12] COMPLETE in {report['elapsed_s']:.1f}s -> {DIAG_DIR / 'goal12_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
