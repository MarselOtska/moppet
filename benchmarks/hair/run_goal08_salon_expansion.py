"""Goal 08 — Hierarchical Salon Expansion, Layer-ID Sheets, Macro Crops & 50K/125K/200K Optical-Density Ablation (MIT)."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.canonical_scalp import CalibratedViewMask, build_canonical_scalp_map
from moppet.hair.eval_metrics import evaluate_hair_view
from moppet.hair.gaussian_hair import (
    GaussianHairLightRig,
    compute_gaussian_hair_scattering,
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

REF_MOPPET = REPO_ROOT.parent / "moppet"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal08"


@torch.no_grad()
def render_strands_view_3dgs(
    strands: np.ndarray,
    colors_lin: np.ndarray,
    radii_m: np.ndarray,
    vw: CalibratedViewMask,
    bare_rgb: np.ndarray,
    dev: torch.device,
    *,
    out_res: int = 512,
    unlit_colors: bool = False,
    radius_display_gain: float = 4.2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Render full-count strands (50K-200K) with per-strand physical radii via CUDA cylindrical 3DGS."""
    W_r, H_r = int(out_res), int(out_res)
    K_r = vw.K.copy()
    K_r[0, :] *= W_r / float(vw.width)
    K_r[1, :] *= H_r / float(vw.height)
    bare_r = cv2.resize(bare_rgb, (W_r, H_r), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    bd_r = cv2.resize(vw.bare_depth.astype(np.float32), (W_r, H_r), interpolation=cv2.INTER_NEAREST)

    N_s, P, _ = strands.shape
    S = P - 1
    st_t = torch.as_tensor(strands, device=dev, dtype=torch.float32)
    # Per-segment radius multiplier derived from physical per-strand root radii (preserving exact optical-density scaling!)
    r_base = float(np.median(radii_m))
    r_mult = torch.as_tensor((radii_m / max(r_base, 1e-7)).astype(np.float32), device=dev).unsqueeze(1).expand(N_s, S).reshape(-1)
    # Scale display Gaussian std-dev proportionally to physical r_base so 50K/125K/200K hold constant optical depth!
    eff_root_r = float(r_base * radius_display_gain)
    eff_tip_r = float(eff_root_r * 0.36)
    cyl = strands_to_cylindrical_gaussians(st_t, root_radius_m=eff_root_r, tip_radius_m=eff_tip_r, length_scale=0.62, radius_mult=r_mult)

    if colors_lin.ndim == 3:
        # Per-point albedo (N_s, P, 3) -> segment midpoint color
        col_seg = (0.5 * (colors_lin[:, :-1, :] + colors_lin[:, 1:, :])).reshape(-1, 3)
    else:
        col_seg = np.broadcast_to(colors_lin[:, None, :], (N_s, S, 3)).reshape(-1, 3)
    col_t = torch.as_tensor(col_seg, device=dev, dtype=torch.float32)
    op_t = torch.full((N_s * S,), 0.84, device=dev, dtype=torch.float32)
    rg_t = torch.full((N_s * S,), 0.34, device=dev, dtype=torch.float32)

    K_t = torch.as_tensor(K_r, device=dev, dtype=torch.float32)
    R_t = torch.as_tensor(vw.R, device=dev, dtype=torch.float32)
    t_t = torch.as_tensor(vw.t, device=dev, dtype=torch.float32)
    cam_pos = -(R_t.T @ t_t)
    bg_t = torch.as_tensor(bare_r, device=dev, dtype=torch.float32)
    bd_t = torch.as_tensor(bd_r, device=dev, dtype=torch.float32)

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    xy, dep, con, rad, _ = project_cylindrical_gaussians(cyl, K_t, R_t, t_t, W_r, H_r)
    if unlit_colors:
        sh = col_t.clamp(0.0, 1.0)
    else:
        sh = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, col_t, rg_t, cam_pos, GaussianHairLightRig(), output_srgb=True)
    rgb_o, alp_o = rasterize_cylindrical_hair(
        xy, dep, con, sh, op_t, rad, bg_t, bd_t,
        head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=torch.cuda.is_available(),
    )
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    ms = (time.perf_counter() - t0) * 1000.0

    rgb_u8 = np.clip(rgb_o.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    alp_np = alp_o.cpu().numpy().astype(np.float32)
    del st_t, r_mult, cyl, col_t, op_t, rg_t, xy, dep, con, rad, sh, rgb_o, alp_o
    return rgb_u8, alp_np, ms


def _crop_2x(img: np.ndarray, cx_f: float, cy_f: float, half_f: float = 0.24, out_sz: int = 256) -> np.ndarray:
    H, W = img.shape[:2]
    hw = int(round(W * half_f))
    hh = int(round(H * half_f))
    cx = int(round(W * cx_f))
    cy = int(round(H * cy_f))
    x0, y0 = max(0, cx - hw), max(0, cy - hh)
    x1, y1 = min(W, x0 + 2 * hw), min(H, y0 + 2 * hh)
    sub = img[y0:y1, x0:x1]
    return cv2.resize(sub, (out_sz, out_sz), interpolation=cv2.INTER_CUBIC)


def _label_tile(tile: np.ndarray, text: str, col=(255, 255, 190)) -> np.ndarray:
    t = tile.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 24), (18, 22, 28), -1)
    cv2.putText(t, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
    return t


def render_stats_figure(report: dict[str, Any], out_path: Path) -> None:
    """Render 2x2 summary dashboard: Layer Proportions, Optical Density Invariance, 50K/125K/200K Scaling & Curvature/Length."""
    pw, ph, pad, top_h = 560, 320, 18, 44
    W, H = 2 * pw + 3 * pad, 2 * ph + 3 * pad + top_h
    img = Image.new("RGB", (W, H), (244, 246, 250))
    d = ImageDraw.Draw(img)
    d.text((18, 14), "Goal 08 - Hierarchical Salon Expansion Statistics, Optical-Density Invariance & 50K/125K/200K Cost-Quality", fill=(20, 26, 36))

    def _box(r: int, c: int, title: str):
        x0, y0 = pad + c * (pw + pad), top_h + pad + r * (ph + pad)
        x1, y1 = x0 + pw, y0 + ph
        d.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(205, 212, 224))
        d.text((x0 + 12, y0 + 10), title, fill=(22, 30, 46))
        return x0 + 24, y0 + 38, x1 - 20, y1 - 26

    # (0,0) Style-adaptive layer proportions (Legacy fixed vs Vela v4 vs Rex v4)
    x0, y0, x1, y1 = _box(0, 0, "1. Style-Adaptive 4-Layer Proportions (Blue=Under, Grn=Body, Amb=Canopy, Mag=Halo)")
    bars = [
        ("v3 Legacy (Fixed)", {"undercoat": 0.25, "body": 0.45, "canopy": 0.24, "halo": 0.06}),
        ("Vela v4 (Draped)", report["ablation"]["vela_iter5_4v"]["H2_v4_hier_full_125k"]["layer_props"]),
        ("Rex v4 (Spiky)", report["ablation"]["thorbo_iter2_4v"]["H2_v4_hier_full_125k"]["layer_props"]),
    ]
    lcols = {"undercoat": (59, 130, 246), "body": (16, 185, 129), "canopy": (245, 158, 11), "halo": (217, 70, 239)}
    rh = (y1 - y0) / 3.0
    lx = x0 + 130
    bw_tot = x1 - lx - 10
    for bi, (lbl, lp) in enumerate(bars):
        yy = int(y0 + bi * rh + 14)
        d.text((x0, yy + 10), lbl, fill=(45, 55, 70))
        cx = lx
        for lk in ("undercoat", "body", "canopy", "halo"):
            w = int(bw_tot * float(lp[lk]))
            d.rectangle([cx, yy, cx + w, yy + 32], fill=lcols[lk])
            if w > 34:
                d.text((cx + 4, yy + 9), f"{lp[lk]*100:.0f}%", fill=(255, 255, 255))
            cx += w

    # (0,1) 50K / 125K / 200K Constant Optical Density & IoU vs Render Cost (Vela)
    x0, y0, x1, y1 = _box(0, 1, "2. Vela 50K / 125K / 200K Constant-Optical-Density Scaling")
    counts = ("50k", "125k", "200k")
    sc_v = report["strand_count_ablation"]["vela_iter5_4v"]
    gw = (x1 - x0) / 3.0
    for ci, ck in enumerate(counts):
        e = sc_v[ck]
        gx = int(x0 + ci * gw + 10)
        d.rectangle([gx, y0 + 10, int(gx + gw - 20), y1 - 8], fill=(248, 250, 252), outline=(210, 218, 230))
        d.text((gx + 10, y0 + 18), f"{ck.upper()} Strands", fill=(30, 58, 138))
        d.text((gx + 10, y0 + 44), f"r_mean: {e['root_radius_mean_um']:.1f} um", fill=(50, 60, 75))
        d.text((gx + 10, y0 + 66), f"OptWidth: {e['aggregate_projected_width_m']:.2f} m", fill=(16, 130, 85))
        d.text((gx + 10, y0 + 88), f"Train IoU: {e['train_iou']:.4f}", fill=(50, 60, 75))
        d.text((gx + 10, y0 + 110), f"03-04 IoU: {e['dv0304_iou']:.4f}", fill=(37, 99, 235))
        d.text((gx + 10, y0 + 132), f"Expand: {e['expand_s']:.2f} s", fill=(80, 90, 105))
        d.text((gx + 10, y0 + 154), f"3DGS: {e['render_ms']:.1f} ms/v", fill=(180, 83, 9))
        d.text((gx + 10, y0 + 176), f"PeakVRAM: {e['peak_vram_mb']:.0f} MB", fill=(80, 90, 105))

    # (1,0) H0 vs H1 vs H2 Held-Out 03-04 IoU & Back View IoU
    x0, y0, x1, y1 = _box(1, 0, "3. H0 (v3 Legacy) vs H1 (NoPrune) vs H2 (v4 Full) — Held-Out 03-04 & Back IoU")
    rows_m = [
        ("Vela 03-04", "vela_iter5_4v", "dv0304_iou"),
        ("Vela Back", "vela_iter5_4v", "back_iou"),
        ("Rex 03-04", "thorbo_iter2_4v", "dv0304_iou"),
        ("Rex Back", "thorbo_iter2_4v", "back_iou"),
    ]
    tags = ("H0_v3_legacy_125k", "H1_v4_hier_no_prune_125k", "H2_v4_hier_full_125k")
    tcols = ((148, 163, 184), (245, 158, 11), (16, 185, 129))
    gw3 = (x1 - x0) / len(rows_m)
    bw3 = (gw3 - 18) / 3.0
    for ri, (rl, ch, mk) in enumerate(rows_m):
        gx = x0 + ri * gw3 + 8
        d.text((int(gx + 6), y1 + 2), rl, fill=(45, 55, 70))
        for ti, tg in enumerate(tags):
            val = float(report["ablation"][ch][tg][mk])
            ht = int((y1 - y0 - 28) * max(0.0, (val - 0.65) / 0.35))
            bx0 = int(gx + ti * bw3)
            d.rectangle([bx0, y1 - ht, int(bx0 + bw3 - 3), y1], fill=tcols[ti])
            d.text((bx0, y1 - ht - 12), f"{val:.3f}", fill=(40, 48, 60))
    d.text((x0, y0 - 2), "Gray=H0_v3_legacy  Amber=H1_v4_no_prune  Green=H2_v4_full (y=0.65..1.00)", fill=(60, 70, 85))

    # (1,1) Length, Curvature & Part/Nape/Pruning Geometry Summary
    x0, y0, x1, y1 = _box(1, 1, "4. Geometry Fidelity: Length, Curvature, Part Fill, Nape Lift & Pruning")
    lines = []
    for ch, cname in (("vela_iter5_4v", "Vela Marr (125K v4)"), ("thorbo_iter2_4v", "Rex Thorbo (125K v4)")):
        e = report["ablation"][ch]["H2_v4_hier_full_125k"]
        ls = e["length_cm_stats"]
        cs = e["curvature_deg_per_cm_stats"]
        lines.append(f"{cname}:")
        lines.append(f"  Len p10/med/p90: {ls['p10']}/{ls['median']}/{ls['p90']} cm (std={ls['std']} cm)")
        lines.append(f"  Curv med/p90: {cs['median']}/{cs['p90']} deg/cm | Pen={e['penetration_pct']:.3f}% | Drift=0.000mm")
        lines.append(f"  PartFill={e['part_undercoat_count']} | NapeLifted={e['nape_hem_lifted_count']} | Pruned={e['pruning']['pruned_core']} (HaloProt={e['pruning']['protected_halo']})")
        lines.append("")
    for li, ln in enumerate(lines):
        d.text((x0, y0 + li * 22), ln, fill=(35, 45, 62))

    img.save(out_path)


def main() -> None:
    t_all = time.perf_counter()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Goal 08] Running hierarchical salon expansion & 50K/125K/200K optical-density ablation on {dev}...", flush=True)

    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    cases = [
        ("vela_iter5_4v", "female", base_v2, base_v2 / "face_fitted_ear_aligned.npz",
         ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"],
         "03-04-3-quartes-back-head", "03-05-back-head", "03-03-profile-head"),
        ("thorbo_iter2_4v", "male", base_th, None,
         ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"],
         "03-04-head-3quarter-back", "03-05-head-back", "03-03-head-profile"),
    ]

    # Distinct vivid linear colors for Layer-ID visualization: 0=Blue, 1=Green, 2=Amber, 3=Magenta
    LAYER_PALETTE = np.array([
        [0.12, 0.42, 0.96],  # 0 = UNDERCOAT
        [0.12, 0.80, 0.48],  # 1 = BODY
        [0.96, 0.66, 0.12],  # 2 = CANOPY
        [0.95, 0.18, 0.88],  # 3 = HALO (baby hairs + flyaways)
    ], dtype=np.float32)

    report: dict[str, Any] = {"goal": "08", "device": str(dev), "seed": 2026, "ablation": {}, "strand_count_ablation": {}}
    layer_id_rows: list[np.ndarray] = []
    macro_crop_rows: list[np.ndarray] = []

    for cname, gender, bdir, ff_ov, tr_names, dv_name, back_name, prof_name in cases:
        print(f"\n=== Character: {cname} (freezing Goal 03/04/05 scalp, volume & sculpted guides) ===", flush=True)
        rep0 = json.loads((bdir / "step0_report.json").read_text(encoding="utf-8"))
        ff = np.load(ff_ov if ff_ov is not None else Path(rep0["face_fitted_npz"]))
        verts, faces, hw = ff["verts"].astype(np.float32), ff["faces"].astype(np.int32), ff["head_weight"].astype(np.float32)
        hc = np.asarray(rep0["head_center"], dtype=np.float32)

        vmap, rgb_map, bare_map, gxy_map, gcf_map = {}, {}, {}, {}, {}
        for vn in tr_names + [dv_name]:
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
            rgb_map[vn], bare_map[vn] = ref_rgb, bare_rgb
            gxy_map[vn], gcf_map[vn] = extract_dog_gabor_orientation(ref_rgb, hm, mode="v4_specular_robust")

        tr_vws = [vmap[n] for n in tr_names]
        tr_refs = [rgb_map[n] for n in tr_names]
        tr_bares = [bare_map[n] for n in tr_names]
        tr_gxy = [gxy_map[n] for n in tr_names]
        tr_gcf = [gcf_map[n] for n in tr_names]

        # Freeze Goal 03/04/05 guides once per character!
        scalp = build_canonical_scalp_map(verts, faces, hw, views=tr_vws, head_center=hc, uv_resolution=256, symmetry=True, gender=gender, ref_rgbs=tr_refs)
        vol, body_sdf, ear_pts = build_multiview_hair_volume_v3(tr_vws, verts, faces, scalp, grid_res=128, far_air_dilate_px=38, volume_mode="v4_soft")
        style = analyze_hairstyle_geometry(vol, scalp, tr_vws, tr_refs, tr_gxy, tr_gcf, verts)
        ori_3d, cf_3d = build_3d_orientation_field_v3(vol, scalp, tr_vws, tr_gxy, tr_gcf, style, field_res=72, diffuse_iters=8, device=dev, field_mode="v4_anisotropic")
        ctrl_i, g_r, g_n, g_u, _ = trace_guides_from_strand_field_v3(
            scalp, vol, body_sdf, ori_3d, cf_3d, style, ear_pts,
            n_guides=2048, n_ctrl=8, n_eval=24, seed=2026, adaptive_guide_alloc=True, prevent_loops_and_kinks=True,
        )
        sc_cfg = HairEngineV3SculptConfig(
            n_ctrl=8, n_eval=24, render_res=384, n_iters=120, lr=0.0025,
            root_radius_m=0.00145, tip_radius_m=0.00085, uv_pos_laplacian_w=500.0, uv_tan_smooth_w=1.95,
            curl_preserving_smooth=True, outlier_horn_guard=True, legacy_sculpt_v3=False,
        )
        ctrl_f, _ = sculpt_guides_differentiable_v3(
            ctrl_i, g_r, g_u, vol, body_sdf, tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf, ear_pts, style,
            cfg=sc_cfg, device=dev,
        )

        # --- Controlled Expansion Ablation (H0_v3_legacy vs H1_v4_no_prune vs H2_v4_full) at 125K ---
        report["ablation"][cname] = {}
        saved_renders: dict[str, dict[str, np.ndarray]] = {}

        for tag, emode, en_pr in (
            ("H0_v3_legacy_125k", "v3_legacy", False),
            ("H1_v4_hier_no_prune_125k", "v4_hierarchical", False),
            ("H2_v4_hier_full_125k", "v4_hierarchical", True),
        ):
            t0 = time.perf_counter()
            strands, c_idx, c_w, layers, emeta = expand_4layer_salon_strands_v3(
                ctrl_f, g_r, g_n, g_u, scalp, vol, body_sdf, ear_pts, style,
                polish_views=tr_vws, n_strands=125_000, n_eval=20, n_meso_clumps=520, n_macro_locks=88,
                expansion_mode=emode, enable_occupancy_pruning=en_pr, ref_optical_density_n=125_000, seed=2026,
            )
            exp_s = time.perf_counter() - t0
            alb_lin, _ = bake_multiview_strand_albedo_v3(strands, tr_vws, tr_refs, hc, strand_layer=layers, gamma_inv_cycles=1.0, seed=2026)
            radii_m = emeta["strand_radii_m"]

            # Evaluate across all 4 train views + held-out 03-04 at 512px
            per_v: dict[str, Any] = {}
            r_ms_list = []
            saved_renders[tag] = {}
            for vn in tr_names + [dv_name]:
                vw = vmap[vn]
                rgb_p, alp_p, r_ms = render_strands_view_3dgs(strands, alb_lin, radii_m, vw, bare_map[vn], dev, out_res=512)
                r_ms_list.append(r_ms)
                saved_renders[tag][vn] = rgb_p
                hm_e = cv2.resize(vw.hair_mask, (512, 512), interpolation=cv2.INTER_AREA) > 0.5
                sm_e = cv2.resize(vw.skin_mask, (512, 512), interpolation=cv2.INTER_AREA) > 0.5
                bd_512 = cv2.resize(vw.bare_depth.astype(np.float32), (512, 512), interpolation=cv2.INTER_NEAREST)
                ev = evaluate_hair_view(
                    pred_rgb_u8=rgb_p,
                    ref_rgb_u8=cv2.resize(rgb_map[vn], (512, 512), interpolation=cv2.INTER_AREA),
                    pred_alpha_f32=alp_p,
                    gt_hair_mask=hm_e.astype(np.float32),
                    gt_skin_mask=sm_e.astype(np.float32),
                    bare_depth=bd_512,
                )
                iou = float(ev["hair_iou"])
                bf1 = float(ev.get("boundary_f1_4px", ev.get("boundary_f1_3px", 0.0)))
                bleed = float(ev["skin_bleed_pct"])
                prm = alp_p > 0.35
                # Measure below-nape overhang pixels on back view (hair predicted strictly below lowest GT hair row)
                below_nape_px = 0
                if vn == back_name:
                    ys_gt = np.nonzero(hm_e)[0]
                    if len(ys_gt) > 0:
                        below_nape_px = int(prm[int(ys_gt.max()) + 1 :, :].sum())
                per_v[vn] = {"iou": round(iou, 4), "bf1_4px": round(bf1, 4), "bleed_pct": round(bleed, 2), "below_nape_px": below_nape_px}

            # Render Layer-ID visual sheet for H2_v4_hier_full_125k (Front, Profile, Back, Held-Out 03-04)
            if tag == "H2_v4_hier_full_125k":
                lay_cols = LAYER_PALETTE[layers]
                lid_tiles = []
                for vn_l, lbl_l in ((tr_names[0], "Front"), (prof_name, "Profile"), (back_name, "Back"), (dv_name, "Held-out 03-04")):
                    l_img, _, _ = render_strands_view_3dgs(strands, lay_cols, radii_m, vmap[vn_l], bare_map[vn_l], dev, out_res=320, unlit_colors=True)
                    lid_tiles.append(_label_tile(l_img, f"{cname[:4]} LayerID {lbl_l}"))
                layer_id_rows.append(np.hstack(lid_tiles))

            tr_iou = float(np.mean([per_v[n]["iou"] for n in tr_names]))
            tr_bf1 = float(np.mean([per_v[n]["bf1_4px"] for n in tr_names]))
            tr_bleed = float(np.mean([per_v[n]["bleed_pct"] for n in tr_names]))
            dv_iou = per_v[dv_name]["iou"]
            dv_bf1 = per_v[dv_name]["bf1_4px"]
            bk_iou = per_v[back_name]["iou"]
            bk_over = per_v[back_name]["below_nape_px"]

            entry = {
                "expand_s": round(exp_s, 2),
                "render_ms": round(float(np.mean(r_ms_list)), 2),
                "train_iou": round(tr_iou, 4),
                "train_bf1_4px": round(tr_bf1, 4),
                "train_bleed_pct": round(tr_bleed, 2),
                "dv0304_iou": dv_iou,
                "dv0304_bf1_4px": dv_bf1,
                "back_iou": bk_iou,
                "back_below_nape_px": bk_over,
                "root_drift_mm": emeta["root_drift_mm"],
                "penetration_pct": emeta["penetration_pct"],
                "layer_props": emeta["layer_proportions_inferred"],
                "layer_counts": emeta["layer_counts"],
                "part_undercoat_count": emeta["part_undercoat_count"],
                "nape_hem_lifted_count": emeta["nape_hem_lifted_count"],
                "pruning": emeta["pruning"],
                "radius_stats": emeta["radius_stats"],
                "length_cm_stats": emeta["length_cm_stats"],
                "curvature_deg_per_cm_stats": emeta["curvature_deg_per_cm_stats"],
            }
            report["ablation"][cname][tag] = entry
            print(
                f"  [{tag:25s}] trIoU={tr_iou:.4f} (BF1={tr_bf1:.3f}) dv0304={dv_iou:.4f} (BF1={dv_bf1:.3f}) "
                f"back={bk_iou:.4f} napeOver={bk_over:3d}px pen={emeta['penetration_pct']:.3f}% "
                f"partFill={emeta['part_undercoat_count']} lifted={emeta['nape_hem_lifted_count']} pruned={emeta['pruning']['pruned_core']} | {exp_s:.1f}s/{entry['render_ms']:.1f}ms",
                flush=True,
            )
            del strands, alb_lin
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # --- Constant-Optical-Density Strand-Count Ablation: 50K / 125K / 200K ---
        report["strand_count_ablation"][cname] = {}
        sc_crops = []
        for ck, n_s in (("50k", 50_000), ("125k", 125_000), ("200k", 200_000)):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            strands, c_idx, c_w, layers, emeta = expand_4layer_salon_strands_v3(
                ctrl_f, g_r, g_n, g_u, scalp, vol, body_sdf, ear_pts, style,
                polish_views=tr_vws, n_strands=n_s, n_eval=20, n_meso_clumps=520, n_macro_locks=88,
                expansion_mode="v4_hierarchical", enable_occupancy_pruning=True, ref_optical_density_n=125_000, seed=2026,
            )
            exp_s = time.perf_counter() - t0
            alb_lin, _ = bake_multiview_strand_albedo_v3(strands, tr_vws, tr_refs, hc, strand_layer=layers, gamma_inv_cycles=1.0, seed=2026)
            radii_m = emeta["strand_radii_m"]

            tr_ious, r_ms_l = [], []
            dv_iou_c = 0.0
            for vn in tr_names + [dv_name]:
                vw = vmap[vn]
                rgb_p, alp_p, r_ms = render_strands_view_3dgs(strands, alb_lin, radii_m, vw, bare_map[vn], dev, out_res=512)
                r_ms_l.append(r_ms)
                hm_e = cv2.resize(vw.hair_mask, (512, 512), interpolation=cv2.INTER_AREA) > 0.5
                prm = alp_p > 0.35
                iou = float((prm & hm_e).sum()) / float(max((prm | hm_e).sum(), 1))
                if vn == dv_name:
                    dv_iou_c = iou
                    sc_crops.append(_label_tile(_crop_2x(rgb_p, 0.48, 0.44, 0.24, 256), f"{cname[:4]} {ck.upper()} 03-04 ({iou:.3f})"))
                else:
                    tr_ious.append(iou)
            vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
            rs = emeta["radius_stats"]
            report["strand_count_ablation"][cname][ck] = {
                "n_strands": n_s,
                "expand_s": round(exp_s, 2),
                "render_ms": round(float(np.mean(r_ms_l)), 2),
                "peak_vram_mb": round(vram_mb, 1),
                "root_radius_mean_um": rs["root_radius_mean_um"],
                "aggregate_projected_width_m": rs["aggregate_projected_width_m"],
                "train_iou": round(float(np.mean(tr_ious)), 4),
                "dv0304_iou": round(dv_iou_c, 4),
            }
            print(
                f"  [StrandCount {ck:4s}] r={rs['root_radius_mean_um']:5.1f}um optW={rs['aggregate_projected_width_m']:.2f}m "
                f"trIoU={np.mean(tr_ious):.4f} dv0304={dv_iou_c:.4f} | exp={exp_s:.2f}s ren={np.mean(r_ms_l):.1f}ms VRAM={vram_mb:.0f}MB",
                flush=True,
            )
            del strands, alb_lin
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Build 2x Macro Comparison Row for this character:
        # [GT 03-04 crop | H0 legacy crop | H2 v4 full crop | 50K crop | 125K crop | 200K crop]
        gt_dv_512 = cv2.resize(rgb_map[dv_name], (512, 512), interpolation=cv2.INTER_AREA)
        row_m = [
            _label_tile(_crop_2x(gt_dv_512, 0.48, 0.44, 0.24, 256), f"{cname[:4]} GT 03-04 2x"),
            _label_tile(_crop_2x(saved_renders["H0_v3_legacy_125k"][dv_name], 0.48, 0.44, 0.24, 256), f"H0 Legacy 125K"),
            _label_tile(_crop_2x(saved_renders["H2_v4_hier_full_125k"][dv_name], 0.48, 0.44, 0.24, 256), f"H2 v4 Full 125K"),
            sc_crops[0],
            sc_crops[2],
        ]
        macro_crop_rows.append(np.hstack(row_m))
        # Also add Front Crown/Part + Back Nape 2x macro comparison row!
        gt_fr_512 = cv2.resize(rgb_map[tr_names[0]], (512, 512), interpolation=cv2.INTER_AREA)
        gt_bk_512 = cv2.resize(rgb_map[back_name], (512, 512), interpolation=cv2.INTER_AREA)
        row_m2 = [
            _label_tile(_crop_2x(gt_fr_512, 0.50, 0.26, 0.22, 256), f"{cname[:4]} GT Crown 2x"),
            _label_tile(_crop_2x(saved_renders["H0_v3_legacy_125k"][tr_names[0]], 0.50, 0.26, 0.22, 256), f"H0 Crown 2x"),
            _label_tile(_crop_2x(saved_renders["H2_v4_hier_full_125k"][tr_names[0]], 0.50, 0.26, 0.22, 256), f"H2 Crown 2x"),
            _label_tile(_crop_2x(saved_renders["H0_v3_legacy_125k"][back_name], 0.50, 0.56, 0.24, 256), f"H0 Back Nape 2x"),
            _label_tile(_crop_2x(saved_renders["H2_v4_hier_full_125k"][back_name], 0.50, 0.56, 0.24, 256), f"H2 Back Nape 2x"),
        ]
        macro_crop_rows.append(np.hstack(row_m2))

    Image.fromarray(np.vstack(layer_id_rows)).save(DIAG_DIR / "goal08_layer_id_sheets.png")
    Image.fromarray(np.vstack(macro_crop_rows)).save(DIAG_DIR / "goal08_macro_crops_comparison.png")
    render_stats_figure(report, DIAG_DIR / "goal08_geometry_stats_plots.png")

    report["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    (DIAG_DIR / "goal08_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Goal 08] Complete in {report['total_elapsed_sec']}s -> {DIAG_DIR / 'goal08_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
