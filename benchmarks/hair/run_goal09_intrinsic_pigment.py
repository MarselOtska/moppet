"""Goal 09 — Intrinsic Hair Pigment Recovery, Specular/Illumination Separation & Held-Out Relighting Benchmark (MIT)."""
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
from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.canonical_scalp import CalibratedViewMask, build_canonical_scalp_map
from moppet.hair.eval_metrics import ciede2000, linear_rgb_to_lab, linear_to_srgb, srgb_u8_to_lab
from moppet.hair.gaussian_hair import (
    GaussianHairLightRig,
    StudioLight,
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
from moppet.hair.intrinsic_pigment import (
    compute_specular_and_shadow_weights,
    melanin_params_to_linear_rgb,
    recover_intrinsic_hair_pigment_v4,
)
from moppet.hair.procedural_corpus import generate_procedural_groom, sample_groom_params

REF_MOPPET = REPO_ROOT.parent / "moppet"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal09"


def _make_light_rigs() -> dict[str, tuple[GaussianHairLightRig, tuple[float, float, float]]]:
    """Return `(rig, neutral_backdrop_lin_rgb)` for training light + 4 diverse held-out relighting environments."""
    return {
        # Biased warm-right training light (strong specular highlight + warm tint + 1.25x brighter exposure!)
        "L0_train_warm_right": (
            GaussianHairLightRig(
                lights=[
                    StudioLight((0.78, -0.52, 0.35), (1.18, 0.99, 0.80), 1.05),
                    StudioLight((-0.45, -0.70, 0.45), (1.06, 0.96, 0.86), 0.38),
                    StudioLight((0.15, 0.72, 0.65), (1.10, 0.98, 0.88), 0.45),
                ],
                ambient_color=(1.12, 0.98, 0.85), ambient_intensity=0.32,
            ),
            (0.28, 0.24, 0.20),
        ),
        # Held-out Light 1: Neutral diffuse studio
        "L1_neutral_diffuse": (
            GaussianHairLightRig(
                lights=[
                    StudioLight((0.15, -0.78, 0.60), (1.00, 1.00, 1.00), 0.68),
                    StudioLight((-0.55, -0.62, 0.55), (1.00, 1.00, 1.00), 0.54),
                    StudioLight((0.05, 0.70, 0.70), (1.00, 1.00, 1.00), 0.48),
                ],
                ambient_color=(1.00, 1.00, 1.00), ambient_intensity=0.40,
            ),
            (0.20, 0.20, 0.20),
        ),
        # Held-out Light 2: Cool 7500K grazing left rim
        "L2_cool_left_grazing": (
            GaussianHairLightRig(
                lights=[
                    StudioLight((-0.88, -0.30, 0.36), (0.84, 0.96, 1.18), 0.95),
                    StudioLight((0.45, -0.68, 0.45), (0.90, 0.96, 1.08), 0.28),
                ],
                ambient_color=(0.86, 0.96, 1.12), ambient_intensity=0.28,
            ),
            (0.17, 0.19, 0.23),
        ),
        # Held-out Light 3: Translucent backlight rim (tests blonde TT/TRT!)
        "L3_backlight_rim": (
            GaussianHairLightRig(
                lights=[
                    StudioLight((0.08, 0.88, 0.46), (1.04, 0.99, 0.94), 1.15),
                    StudioLight((-0.30, -0.82, 0.48), (0.96, 0.98, 1.00), 0.34),
                ],
                ambient_color=(0.95, 0.96, 0.98), ambient_intensity=0.26,
            ),
            (0.18, 0.18, 0.19),
        ),
        # Held-out Light 4: Warm overhead key
        "L4_warm_overhead": (
            GaussianHairLightRig(
                lights=[
                    StudioLight((0.10, -0.30, 0.94), (1.08, 0.97, 0.86), 0.96),
                    StudioLight((-0.50, -0.65, 0.40), (0.98, 0.96, 0.94), 0.32),
                ],
                ambient_color=(1.02, 0.97, 0.92), ambient_intensity=0.30,
            ),
            (0.21, 0.20, 0.18),
        ),
    }


@torch.no_grad()
def render_strands_lit(
    strands: np.ndarray,
    albedo_lin: np.ndarray,   # (N_s, P, 3) linear RGB
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    W: int,
    H: int,
    bare_rgb: np.ndarray,
    bare_depth: np.ndarray,
    rig: GaussianHairLightRig,
    dev: torch.device,
    *,
    root_r: float = 0.0018,
    tip_r: float = 0.0008,
    unlit: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render strands under a specific `GaussianHairLightRig` (or unlit intrinsic sRGB)."""
    N_s, P, _ = strands.shape
    S = P - 1
    st_t = torch.as_tensor(strands, device=dev, dtype=torch.float32)
    cyl = strands_to_cylindrical_gaussians(st_t, root_radius_m=root_r, tip_radius_m=tip_r, length_scale=0.64)
    col_seg = (0.5 * (albedo_lin[:, :-1, :] + albedo_lin[:, 1:, :])).reshape(-1, 3)
    col_t = torch.as_tensor(col_seg, device=dev, dtype=torch.float32)
    op_t = torch.full((N_s * S,), 0.86, device=dev)
    rg_t = torch.full((N_s * S,), 0.34, device=dev)
    Kt = torch.as_tensor(K, device=dev, dtype=torch.float32)
    Rt = torch.as_tensor(R, device=dev, dtype=torch.float32)
    tt = torch.as_tensor(t, device=dev, dtype=torch.float32)
    xy, dep, con, rad, _ = project_cylindrical_gaussians(cyl, Kt, Rt, tt, W, H)
    if unlit:
        # Exact IEC sRGB display of linear intrinsic albedo
        sh = torch.as_tensor(linear_to_srgb(col_seg), device=dev, dtype=torch.float32)
    else:
        sh = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, col_t, rg_t, -(Rt.T @ tt), rig, output_srgb=True)
    bg_t = torch.as_tensor(bare_rgb, device=dev, dtype=torch.float32)
    bd_t = torch.as_tensor(bare_depth, device=dev, dtype=torch.float32)
    rgb_o, alp_o = rasterize_cylindrical_hair(
        xy, dep, con, sh, op_t, rad, bg_t, bd_t,
        head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=torch.cuda.is_available(),
    )
    return np.clip(rgb_o.cpu().numpy() * 255.0, 0, 255).astype(np.uint8), alp_o.cpu().numpy().astype(np.float32)


def _label(tile: np.ndarray, txt: str, col=(255, 255, 185)) -> np.ndarray:
    t = tile.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 22), (18, 22, 28), -1)
    cv2.putText(t, txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return t


def _compute_eroded_de00(pred_u8: np.ndarray, gt_u8: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    er = cv2.erode((mask > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(er.sum()) < 30:
        er = mask > 0.5
    if int(er.sum()) < 10:
        return 99.0, 99.0
    de = ciede2000(srgb_u8_to_lab(pred_u8)[er], srgb_u8_to_lab(gt_u8)[er])
    return float(np.median(de)), float(np.percentile(de, 90.0))


def render_error_curves_plot(report: dict[str, Any], out_path: Path) -> None:
    """Render 1x2 summary chart: Held-Out Relighting dE00 by Hair Color + Rotating-Light Pigment Stability."""
    pw, ph, pad, top_h = 560, 340, 18, 44
    W, H = 2 * pw + 3 * pad, ph + 2 * pad + top_h
    img = Image.new("RGB", (W, H), (244, 246, 250))
    d = ImageDraw.Draw(img)
    d.text((18, 14), "Goal 09 - Synthetic Held-Out Relighting Error (CIEDE2000) & Rotating-Light Pigment Stability", fill=(20, 26, 36))

    # Left panel: Held-out relighting median dE00 across 4 hair colors
    x0, y0, x1, y1 = pad, top_h + pad, pad + pw, top_h + pad + ph
    d.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(205, 212, 224))
    d.text((x0 + 12, y0 + 10), "1. Held-Out Light Relighting Median dE00 (Lower = Better)", fill=(22, 30, 46))
    gx0, gy0, gx1, gy1 = x0 + 30, y0 + 44, x1 - 16, y1 - 36
    styles = list(report["synthetic_relighting"].keys())
    methods = ("M0_legacy_rgb_bake", "M1_no_wb_melanin", "M2_intrinsic_melanin_v4")
    cols = ((239, 68, 68), (245, 158, 11), (16, 185, 129))
    max_v = max(report["synthetic_relighting"][s][m]["relight_de00_med"] for s in styles for m in methods) * 1.18
    gw = (gx1 - gx0) / len(styles)
    bw = (gw - 18) / 3.0
    for si, s in enumerate(styles):
        sx = gx0 + si * gw + 8
        d.text((int(sx), gy1 + 6), s[:11], fill=(45, 55, 70))
        for mi, m in enumerate(methods):
            v = report["synthetic_relighting"][s][m]["relight_de00_med"]
            ht = int((gy1 - gy0 - 16) * v / max(max_v, 1.0))
            bx = int(sx + mi * bw)
            d.rectangle([bx, gy1 - ht, int(bx + bw - 3), gy1], fill=cols[mi])
            d.text((bx, gy1 - ht - 12), f"{v:.1f}", fill=(40, 48, 60))
    d.text((gx0, y0 + 28), "Red=LegacyRGB  Amber=NoWB-Melanin  Green=IntrinsicMelanin-v4", fill=(55, 65, 81))

    # Right panel: Rotating-light pigment stability (dE00 drift as train light rotates 0->90->180->270 deg)
    x0, y0, x1, y1 = pad * 2 + pw, top_h + pad, pad * 2 + 2 * pw, top_h + pad + ph
    d.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(205, 212, 224))
    d.text((x0 + 12, y0 + 10), "2. Intrinsic Albedo Drift Under Rotating Light (0 -> 90 -> 180 -> 270 deg)", fill=(22, 30, 46))
    gx0, gy0, gx1, gy1 = x0 + 36, y0 + 44, x1 - 16, y1 - 36
    d.rectangle([gx0, gy0, gx1, gy1], outline=(180, 188, 200))
    stab = report["rotating_light_stability"]
    angs = [0, 90, 180, 270]
    hi_s = max(max(stab["M0_legacy_rgb_bake_curve"]), max(stab["M2_intrinsic_melanin_v4_curve"]), 5.0) * 1.15
    for c_key, col in (("M0_legacy_rgb_bake_curve", (239, 68, 68)), ("M2_intrinsic_melanin_v4_curve", (16, 185, 129))):
        vals = stab[c_key]
        pts = [(int(gx0 + i / 3.0 * (gx1 - gx0)), int(gy1 - v / hi_s * (gy1 - gy0))) for i, v in enumerate(vals)]
        d.line(pts, fill=col, width=3)
        for px, py in pts:
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
    for i, a in enumerate(angs):
        d.text((int(gx0 + i / 3.0 * (gx1 - gx0) - 10), gy1 + 6), f"{a}d", fill=(45, 55, 70))
    d.text((gx0 + 8, gy0 + 8), f"Red: Legacy RGB Bake max drift = {max(stab['M0_legacy_rgb_bake_curve']):.2f} dE00", fill=(185, 28, 28))
    d.text((gx0 + 8, gy0 + 26), f"Green: Intrinsic Melanin v4 max drift = {max(stab['M2_intrinsic_melanin_v4_curve']):.2f} dE00", fill=(16, 130, 85))

    img.save(out_path)


def main() -> None:
    t_all = time.perf_counter()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Goal 09] Running intrinsic hair pigment & held-out relighting benchmark on {dev}...", flush=True)

    rigs = _make_light_rigs()
    train_rig, train_bg = rigs["L0_train_warm_right"]
    heldout_lights = ["L1_neutral_diffuse", "L2_cool_left_grazing", "L3_backlight_rim", "L4_warm_overhead"]

    # ------------------------------------------------------------------
    # Part A: Synthetic GT Inverse-Material & Held-Out Relighting Benchmark
    # ------------------------------------------------------------------
    print("\n=== Part A: Synthetic GT Inverse-Material & Held-Out Relighting (4 Hair Colors x 4 Held-Out Lights) ===", flush=True)
    p_base = sample_groom_params("train", "wavy_shoulder", 100501, "g09_synth")
    g_syn = generate_procedural_groom(p_base, uv_grid_res=28, n_pts=20)
    occ = g_syn["occ_uv"].ravel() > 0.5
    st_syn = g_syn["strands_world"][occ]
    hc_syn = g_syn["head_center"]
    N_syn, P_syn, _ = st_syn.shape

    # Precompute 4 calibrated views (0, 45, 90, 180 deg) @ 224x224
    W_s = H_s = 224
    f_px = 440.0
    K_s = np.array([[f_px, 0.0, W_s * 0.5], [0.0, f_px, H_s * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    syn_cams = []
    for yaw in (0.0, 45.0, 90.0, 180.0):
        az = math.radians(yaw)
        cp = hc_syn.astype(np.float64) + 0.85 * np.array([math.sin(az), -math.cos(az), 0.02])
        fwd = hc_syn.astype(np.float64) - cp; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        syn_cams.append((f"y{int(yaw)}", K_s, R, -R @ cp))
    bd_syn = np.full((H_s, W_s), 10.0, dtype=np.float32)

    synth_profiles = [
        ("platinum_blonde", 0.06, 0.22, np.array([0.95, 0.96, 1.00], np.float32), 0.00),
        ("warm_auburn", 0.38, 0.72, np.array([1.00, 1.00, 1.00], np.float32), 0.00),
        ("chestnut_brown", 0.64, 0.28, np.array([1.00, 1.00, 1.00], np.float32), 0.00),
        ("espresso_salt", 0.86, 0.14, np.array([1.00, 1.00, 1.00], np.float32), 0.28),
    ]

    report: dict[str, Any] = {"goal": "09", "device": str(dev), "seed": 2026, "synthetic_relighting": {}, "real_dev": {}}
    relight_rows: list[np.ndarray] = []

    for pname, gt_mel, gt_red, gt_tint, gt_gray in synth_profiles:
        rng_g = np.random.default_rng(2026)
        gt_base = melanin_params_to_linear_rgb(gt_mel, gt_red, gt_tint, beta_n=0.34)
        gt_albedo = np.broadcast_to(gt_base[None, None, :], (N_syn, P_syn, 3)).copy()
        if gt_gray > 0.0:
            # Regional temple salt-and-pepper + scattered silver strands
            on_temple = np.abs(st_syn[:, 0, 0] - hc_syn[0]) > 0.045
            gp = np.where(on_temple, gt_gray * 1.6, gt_gray * 0.5)
            is_g = rng_g.random(N_syn) < gp
            gt_albedo[is_g] = np.array([0.78, 0.79, 0.81], dtype=np.float32)

        # Render 4 training views under biased Warm-Right Light L0
        bg_tr_srgb = np.broadcast_to(linear_to_srgb(np.array(train_bg, np.float32))[None, None, :], (H_s, W_s, 3)).copy()
        tr_vws, tr_rgbs = [], []
        for nm, K, R, t in syn_cams:
            rgb_u8, alp = render_strands_lit(st_syn, gt_albedo, K, R, t, W_s, H_s, bg_tr_srgb, bd_syn, train_rig, dev)
            tr_vws.append(CalibratedViewMask(nm, K, R, t, W_s, H_s, (alp > 0.35).astype(np.float32), np.zeros((H_s, W_s), np.float32)))
            tr_rgbs.append(rgb_u8)

        # Recover pigment via 3 ablations: M0 (legacy RGB bake), M1 (melanin without WB/exposure), M2 (full intrinsic melanin v4)
        alb_m0, _ = bake_multiview_strand_albedo_v3(st_syn, tr_vws, tr_rgbs, hc_syn, pigment_mode="v3_legacy", gamma_inv_cycles=0.78, seed=2026)
        pig_m1 = recover_intrinsic_hair_pigment_v4(st_syn, tr_vws, tr_rgbs, hc_syn, use_wb_exposure=False, reject_specular_shadows=True, seed=2026)
        pig_m2 = recover_intrinsic_hair_pigment_v4(st_syn, tr_vws, tr_rgbs, hc_syn, use_wb_exposure=True, reject_specular_shadows=True, seed=2026)

        # Render GT + M0 + M1 + M2 under all 4 UNSEEN held-out lights (front 0 deg + 45 deg) and measure CIEDE2000!
        syn_out: dict[str, Any] = {"gt_melanin": gt_mel, "gt_redness": gt_red, "gt_gray_frac": gt_gray}
        vis_tiles_row: list[np.ndarray] = []
        for mtag, alb_m in (("M0_legacy_rgb_bake", alb_m0), ("M1_no_wb_melanin", pig_m1.intrinsic_albedo_lin), ("M2_intrinsic_melanin_v4", pig_m2.intrinsic_albedo_lin)):
            de_meds, de_p90s = [], []
            for li, lk in enumerate(heldout_lights):
                lrig, lbg = rigs[lk]
                bg_l = np.broadcast_to(linear_to_srgb(np.array(lbg, np.float32))[None, None, :], (H_s, W_s, 3)).copy()
                nm, K, R, t = syn_cams[0]
                gt_rel, gt_a = render_strands_lit(st_syn, gt_albedo, K, R, t, W_s, H_s, bg_l, bd_syn, lrig, dev)
                pr_rel, _ = render_strands_lit(st_syn, alb_m, K, R, t, W_s, H_s, bg_l, bd_syn, lrig, dev)
                d_med, d_p90 = _compute_eroded_de00(pr_rel, gt_rel, gt_a > 0.35)
                de_meds.append(d_med); de_p90s.append(d_p90)
                if li == 1 and mtag == "M0_legacy_rgb_bake":  # L2 cool grazing: save GT + M0
                    vis_tiles_row.append(_label(cv2.resize(gt_rel, (176, 176)), f"GT {pname[:8]} L2"))
                    vis_tiles_row.append(_label(cv2.resize(pr_rel, (176, 176)), f"M0 L2 dE={d_med:.1f}"))
                elif li == 1 and mtag == "M2_intrinsic_melanin_v4":
                    vis_tiles_row.append(_label(cv2.resize(pr_rel, (176, 176)), f"M2 L2 dE={d_med:.1f}"))
                elif li == 2 and mtag == "M0_legacy_rgb_bake":  # L3 backlight rim: save GT + M0
                    vis_tiles_row.append(_label(cv2.resize(gt_rel, (176, 176)), f"GT {pname[:8]} L3"))
                    vis_tiles_row.append(_label(cv2.resize(pr_rel, (176, 176)), f"M0 L3 dE={d_med:.1f}"))
                elif li == 2 and mtag == "M2_intrinsic_melanin_v4":
                    vis_tiles_row.append(_label(cv2.resize(pr_rel, (176, 176)), f"M2 L3 dE={d_med:.1f}"))

            # Also direct intrinsic albedo dE00 vs GT intrinsic albedo
            de_int = float(ciede2000(linear_rgb_to_lab(np.median(alb_m.reshape(-1, 3), axis=0)), linear_rgb_to_lab(np.median(gt_albedo.reshape(-1, 3), axis=0))))
            syn_out[mtag] = {
                "relight_de00_med": round(float(np.mean(de_meds)), 2),
                "relight_de00_p90": round(float(np.mean(de_p90s)), 2),
                "intrinsic_median_de00": round(de_int, 2),
                "per_light_de00_med": {lk: round(v, 2) for lk, v in zip(heldout_lights, de_meds)},
            }
        syn_out["M2_recovered_params"] = {
            "melanin": pig_m2.metadata["global_melanin"],
            "melanin_redness": pig_m2.metadata["global_melanin_redness"],
            "discrete_gray_pct": pig_m2.metadata["discrete_gray_fiber_pct"],
        }
        report["synthetic_relighting"][pname] = syn_out
        relight_rows.append(np.hstack(vis_tiles_row))
        print(
            f"  [{pname:16s}] Relight dE00: M0_legacy={syn_out['M0_legacy_rgb_bake']['relight_de00_med']:5.2f} -> "
            f"M1_noWB={syn_out['M1_no_wb_melanin']['relight_de00_med']:5.2f} -> "
            f"M2_intrinsic={syn_out['M2_intrinsic_melanin_v4']['relight_de00_med']:5.2f} "
            f"(mel={pig_m2.metadata['global_melanin']:.2f}/{gt_mel:.2f}, gray={pig_m2.metadata['discrete_gray_fiber_pct']:.1f}%)",
            flush=True,
        )

    # Rotating-light stability test (rotate colored directional key 0 -> 90 -> 180 -> 270 deg on chestnut_brown)
    gt_ch = np.broadcast_to(melanin_params_to_linear_rgb(0.64, 0.28, beta_n=0.34)[None, None, :], (N_syn, P_syn, 3)).copy()
    m0_meds, m2_meds = [], []
    rot_tints = [(1.16, 0.99, 0.82), (0.86, 0.98, 1.15), (1.05, 1.00, 0.94), (0.92, 0.98, 1.08)]
    for ai, (ang_d, t_c) in enumerate(zip((0, 90, 180, 270), rot_tints)):
        la = math.radians(ang_d)
        r_rot = GaussianHairLightRig(
            lights=[StudioLight((math.sin(la) * 0.85, -math.cos(la) * 0.85, 0.40), t_c, 0.98)],
            ambient_color=t_c, ambient_intensity=0.30,
        )
        bg_r = np.broadcast_to(linear_to_srgb(np.array(t_c, np.float32) * 0.20)[None, None, :], (H_s, W_s, 3)).copy()
        v_r, r_r = [], []
        for nm, K, R, t in syn_cams:
            ru, al = render_strands_lit(st_syn, gt_ch, K, R, t, W_s, H_s, bg_r, bd_syn, r_rot, dev)
            v_r.append(CalibratedViewMask(nm, K, R, t, W_s, H_s, (al > 0.35).astype(np.float32), np.zeros((H_s, W_s), np.float32)))
            r_r.append(ru)
        a0, _ = bake_multiview_strand_albedo_v3(st_syn, v_r, r_r, hc_syn, pigment_mode="v3_legacy", gamma_inv_cycles=0.78, seed=2026)
        p2 = recover_intrinsic_hair_pigment_v4(st_syn, v_r, r_r, hc_syn, seed=2026)
        m0_meds.append(np.median(a0.reshape(-1, 3), axis=0))
        m2_meds.append(np.median(p2.intrinsic_albedo_lin.reshape(-1, 3), axis=0))
    m0_drift = [round(float(ciede2000(linear_rgb_to_lab(m0_meds[0]), linear_rgb_to_lab(x))), 2) for x in m0_meds]
    m2_drift = [round(float(ciede2000(linear_rgb_to_lab(m2_meds[0]), linear_rgb_to_lab(x))), 2) for x in m2_meds]
    report["rotating_light_stability"] = {
        "angles_deg": [0, 90, 180, 270],
        "M0_legacy_rgb_bake_curve": m0_drift,
        "M2_intrinsic_melanin_v4_curve": m2_drift,
        "M0_max_drift_de00": max(m0_drift),
        "M2_max_drift_de00": max(m2_drift),
    }
    print(f"  [Rotating Light Stability] M0_legacy max drift={max(m0_drift):.2f} dE00 -> M2_intrinsic max drift={max(m2_drift):.2f} dE00", flush=True)

    # ------------------------------------------------------------------
    # Part B: Real Development Characters (Vela Marr & Rex Thorbo 125K)
    # ------------------------------------------------------------------
    print("\n=== Part B: Real Dev Characters (Vela Marr & Rex Thorbo) — Intrinsic Melanin & Relighting Sheets ===", flush=True)
    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    real_cases = [
        ("vela_iter5_4v", "female", base_v2, base_v2 / "face_fitted_ear_aligned.npz",
         ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"], "03-04-3-quartes-back-head"),
        ("thorbo_iter2_4v", "male", base_th, None,
         ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"], "03-04-head-3quarter-back"),
    ]

    debug_rows: list[np.ndarray] = []
    for cname, gender, bdir, ff_ov, tr_names, dv_name in real_cases:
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

        scalp = build_canonical_scalp_map(verts, faces, hw, views=tr_vws, head_center=hc, uv_resolution=256, symmetry=True, gender=gender, ref_rgbs=tr_refs)
        vol, body_sdf, ear_pts = build_multiview_hair_volume_v3(tr_vws, verts, faces, scalp, grid_res=128, far_air_dilate_px=38, volume_mode="v4_soft")
        style = analyze_hairstyle_geometry(vol, scalp, tr_vws, tr_refs, tr_gxy, tr_gcf, verts)
        ori_3d, cf_3d = build_3d_orientation_field_v3(vol, scalp, tr_vws, tr_gxy, tr_gcf, style, field_res=72, diffuse_iters=8, device=dev, field_mode="v4_anisotropic")
        ctrl_i, g_r, g_n, g_u, _ = trace_guides_from_strand_field_v3(scalp, vol, body_sdf, ori_3d, cf_3d, style, ear_pts, n_guides=2048, n_ctrl=8, n_eval=24, seed=2026)
        sc_cfg = HairEngineV3SculptConfig(n_ctrl=8, n_eval=24, render_res=384, n_iters=110, lr=0.0025, root_radius_m=0.00145, tip_radius_m=0.00085, uv_pos_laplacian_w=500.0, uv_tan_smooth_w=1.95)
        ctrl_f, _ = sculpt_guides_differentiable_v3(ctrl_i, g_r, g_u, vol, body_sdf, tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf, ear_pts, style, cfg=sc_cfg, device=dev)
        strands, _, _, layers, emeta = expand_4layer_salon_strands_v3(
            ctrl_f, g_r, g_n, g_u, scalp, vol, body_sdf, ear_pts, style, polish_views=tr_vws, n_strands=125_000, n_eval=20, seed=2026,
        )

        # Recover Legacy RGB Bake vs Physical Intrinsic Melanin v4
        alb_leg, _ = bake_multiview_strand_albedo_v3(strands, tr_vws, tr_refs, hc, strand_layer=layers, pigment_mode="v3_legacy", gamma_inv_cycles=1.0, seed=2026)
        pig_v4 = recover_intrinsic_hair_pigment_v4(strands, tr_vws, tr_refs, hc, seed=2026)

        # Evaluate matched reference color identity on Front + Held-Out 03-04 (under neutral studio rig)
        vw_f = vmap[tr_names[0]]
        W_r = H_r = 320
        K_f = vw_f.K.copy(); K_f[0, :] *= W_r / vw_f.width; K_f[1, :] *= H_r / vw_f.height
        bare_f = cv2.resize(bare_map[tr_names[0]], (W_r, H_r), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        bd_f = cv2.resize(vw_f.bare_depth.astype(np.float32), (W_r, H_r), interpolation=cv2.INTER_NEAREST)
        ref_f = cv2.resize(rgb_map[tr_names[0]], (W_r, H_r), interpolation=cv2.INTER_AREA)
        hm_f = cv2.resize(vw_f.hair_mask, (W_r, H_r), interpolation=cv2.INTER_AREA) > 0.5

        lit_leg, a_leg = render_strands_lit(strands, alb_leg, K_f, vw_f.R, vw_f.t, W_r, H_r, bare_f, bd_f, GaussianHairLightRig(), dev, root_r=0.00019, tip_r=0.00007)
        lit_v4, a_v4 = render_strands_lit(strands, pig_v4.intrinsic_albedo_lin, K_f, vw_f.R, vw_f.t, W_r, H_r, bare_f, bd_f, GaussianHairLightRig(), dev, root_r=0.00019, tip_r=0.00007)
        unlit_v4, _ = render_strands_lit(strands, pig_v4.intrinsic_albedo_lin, K_f, vw_f.R, vw_f.t, W_r, H_r, bare_f, bd_f, GaussianHairLightRig(), dev, root_r=0.00019, tip_r=0.00007, unlit=True)
        unlit_obs, _ = render_strands_lit(strands, pig_v4.obs_rgb_lin, K_f, vw_f.R, vw_f.t, W_r, H_r, bare_f, bd_f, GaussianHairLightRig(), dev, root_r=0.00019, tip_r=0.00007, unlit=True)

        # Specular/gray debug map on front view
        diff_cf, spec_m, gray_c = compute_specular_and_shadow_weights(ref_f, hm_f.astype(np.float32), np.ones(3, np.float32))
        spec_vis = ref_f.copy()
        spec_vis[spec_m] = [255, 60, 60]     # Red = rejected R-lobe specular glare
        spec_vis[gray_c] = [60, 235, 255]    # Cyan = detected discrete silver fibers!

        de_leg_m, _ = _compute_eroded_de00(lit_leg, ref_f, hm_f & (a_leg > 0.35))
        de_v4_m, _ = _compute_eroded_de00(lit_v4, ref_f, hm_f & (a_v4 > 0.35))

        # Debug row: [Ref | Spec/Gray Detect | Obs RGB Unlit | Intrinsic Albedo Unlit | Lit M0 Legacy | Lit M2 Intrinsic]
        d_sz = 240
        debug_rows.append(np.hstack([
            _label(cv2.resize(ref_f, (d_sz, d_sz)), f"{cname[:4]} Ref"),
            _label(cv2.resize(spec_vis, (d_sz, d_sz)), "Red=Spec Cyan=Silver"),
            _label(cv2.resize(unlit_obs, (d_sz, d_sz)), "Obs RGB Buffer (Unlit)"),
            _label(cv2.resize(unlit_v4, (d_sz, d_sz)), f"Intrinsic mel={pig_v4.metadata['global_melanin']:.2f}"),
            _label(cv2.resize(lit_leg, (d_sz, d_sz)), f"Lit M0 dE={de_leg_m:.1f}"),
            _label(cv2.resize(lit_v4, (d_sz, d_sz)), f"Lit M2 dE={de_v4_m:.1f} g={pig_v4.metadata['discrete_gray_fiber_pct']:.0f}%"),
        ]))

        # Real-character relighting row under 4 held-out environments (L1..L4)
        rl_tiles = [_label(cv2.resize(ref_f, (176, 176)), f"{cname[:4]} Ref")]
        for lk in heldout_lights:
            lrig, _ = rigs[lk]
            rl_im, _ = render_strands_lit(strands, pig_v4.intrinsic_albedo_lin, K_f, vw_f.R, vw_f.t, W_r, H_r, bare_f, bd_f, lrig, dev, root_r=0.00019, tip_r=0.00007)
            rl_tiles.append(_label(cv2.resize(rl_im, (176, 176)), f"M2 {lk[3:12]}"))
        # Add 1 comparison tile of M0 Legacy under L2 cool grazing to match 6 columns!
        rl_leg_l2, _ = render_strands_lit(strands, alb_leg, K_f, vw_f.R, vw_f.t, W_r, H_r, bare_f, bd_f, rigs["L2_cool_left_grazing"][0], dev, root_r=0.00019, tip_r=0.00007)
        rl_tiles.append(_label(cv2.resize(rl_leg_l2, (176, 176)), "M0 cool_left"))
        relight_rows.append(np.hstack(rl_tiles))

        report["real_dev"][cname] = {
            **pig_v4.metadata,
            "matched_ref_front_de00_legacy": round(de_leg_m, 2),
            "matched_ref_front_de00_intrinsic_v4": round(de_v4_m, 2),
        }
        print(
            f"  [{cname:15s}] mel={pig_v4.metadata['global_melanin']:.3f} red={pig_v4.metadata['global_melanin_redness']:.3f} "
            f"tint={pig_v4.metadata['global_tint_lin']} grayFibers={pig_v4.metadata['discrete_gray_fiber_pct']:.1f}% "
            f"rtDelta={pig_v4.metadata['root_to_tip_melanin_delta']:+.3f} | front dE00: M0={de_leg_m:.2f}, M2={de_v4_m:.2f}",
            flush=True,
        )
        del strands, alb_leg, pig_v4
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    Image.fromarray(np.vstack(debug_rows)).save(DIAG_DIR / "goal09_pigment_debug_sheets.png")
    Image.fromarray(np.vstack(relight_rows)).save(DIAG_DIR / "goal09_relighting_grid.png")
    render_error_curves_plot(report, DIAG_DIR / "goal09_relighting_error_curves.png")

    report["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    (DIAG_DIR / "goal09_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Goal 09] Complete in {report['total_elapsed_sec']}s -> {DIAG_DIR / 'goal09_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
