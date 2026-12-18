"""Goal 10 — Bring Cycles to Offline Reference Quality (Clean-Room MIT).

Controlled Cycles OptiX study on frozen Goal 08+09 canonical 125K grooms (Vela Marr & Rex Thorbo)
plus calibrated synthetic hair fiber bundle physics oracle:
  Part A: Synthetic Fiber Bundle Oracle (Blender 5.3 Cycles OptiX)
    - Bounce convergence (`4/8/16/32/64` + legacy `max=32/glossy=8` trap) on Blonde & Dark hair
    - Exact Lobe Isolation (`R`, `TT`, `TRT`, `Full`) verifying dark achromatic R-lobe & blonde TT/TRT
    - Model & Parametrization (`CHIANG COLOR/MELANIN/ABSORPTION` vs `HUANG MELANIN/ABSORPTION`)
    - Physical sweeps: radius, roughness, cuticle tilt, IOR, samples, raw vs OpenImageDenoise
  Part B: Frozen Canonical 125K Grooms (Vela Marr & Rex Thorbo, strictly SHARED scene lighting)
    - H0 (Legacy): CHIANG COLOR + raw baked obs RGB + glossy_bounces=8 + coarse 180um radii
    - H1 (Physical CHIANG): CHIANG ABSORPTION (Goal 09 sigma_a + discrete silver) + physical radii + 32 bounces
    - H2 (Physical HUANG): HUANG (elliptical aspect=0.85) + ABSORPTION + physical radii + 32 bounces
    - Explicit ablations: Cap vs No-Cap, Shared Lighting vs Presentation Light-Linking, Raw vs Denoised + EXR
    - 5 Shared Lighting Environments: neutral_diffuse, directional_key, backlight, grazing_rim, hdr_env (Nishita Sky)
"""
from __future__ import annotations

import gc
import json
import subprocess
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

from moppet.core.paths import find_blender
from moppet.hair.canonical_scalp import CalibratedViewMask, build_canonical_scalp_map
from moppet.hair.eval_metrics import ciede2000, evaluate_hair_view, srgb_u8_to_lab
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
from moppet.hair.intrinsic_pigment import recover_intrinsic_hair_pigment_v4

REF_MOPPET = REPO_ROOT.parent / "moppet"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal10_cycles"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal10"
BLENDER_HAIR_SCRIPT = REPO_ROOT / "blender" / "render_studio_hair_cycles.py"
BLENDER_BUNDLE_SCRIPT = REPO_ROOT / "blender" / "render_synthetic_hair_bundle_study.py"


def _run_blender(script: Path, cfg: dict[str, Any], cfg_path: Path, out_json: Path) -> dict[str, Any]:
    blender = find_blender()
    if blender is None:
        raise RuntimeError("Blender executable not found via find_blender()")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    cmd = [
        str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
        "--python", str(script), "--", str(cfg_path), str(out_json),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Blender failed ({script.name}):\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}")
    return json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}


def _label(tile: np.ndarray, txt: str, col=(255, 255, 190)) -> np.ndarray:
    t = tile.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 22), (18, 22, 28), -1)
    cv2.putText(t, txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return t


def _read_rgb(path: str | Path, size: int | None = None) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Missing render: {path}")
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if size is not None and (rgb.shape[0] != size or rgb.shape[1] != size):
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return rgb


def _crop_2x(img: np.ndarray, cx_f: float, cy_f: float, half_f: float = 0.22, out_sz: int = 256) -> np.ndarray:
    H, W = img.shape[:2]
    hw, hh = int(round(W * half_f)), int(round(H * half_f))
    cx, cy = int(round(W * cx_f)), int(round(H * cy_f))
    x0, y0 = max(0, cx - hw), max(0, cy - hh)
    x1, y1 = min(W, x0 + 2 * hw), min(H, y0 + 2 * hh)
    return cv2.resize(img[y0:y1, x0:x1], (out_sz, out_sz), interpolation=cv2.INTER_CUBIC)


def _build_recessed_root_cap_npz(scalp, out_npz: Path, recess_m: float = 0.0022) -> Path:
    """Build recessed matte under-scalp cap (alpha smoothly feathered to 0 inside hairline, pass_index=7!)."""
    sv = scalp.scalp_verts_world.astype(np.float32)
    sn = scalp.scalp_normals_world.astype(np.float32)
    sf = scalp.scalp_faces.astype(np.int32)
    verts = (sv - float(recess_m) * sn).astype(np.float32)
    if scalp.scalp_density is not None:
        d = np.clip((scalp.scalp_density.astype(np.float32) - 0.35) / 0.55, 0.0, 1.0)
        alpha = (d * d * (3.0 - 2.0 * d)).astype(np.float32)
    else:
        alpha = np.full(len(sv), 0.75, dtype=np.float32)
    np.savez_compressed(out_npz, verts=verts, faces=sf, alpha=alpha)
    return out_npz


def _prepare_frozen_dev_grooms(dev: torch.device) -> dict[str, dict[str, Any]]:
    """Generate (or load cached) frozen Goal 08+09 canonical 125K grooms for Vela Marr and Rex Thorbo."""
    gdir = RUN_DIR / "frozen_grooms"
    gdir.mkdir(parents=True, exist_ok=True)
    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"

    specs = [
        ("vela", "female", base_v2, base_v2 / "face_fitted_ear_aligned.npz",
         ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"],
         "03-04-3-quartes-back-head"),
        ("thorbo", "male", base_th, None,
         ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"],
         "03-04-head-3quarter-back"),
    ]

    frozen: dict[str, dict[str, Any]] = {}
    for cname, gender, bdir, ff_ov, tr_names, dv_name in specs:
        rep0 = json.loads((bdir / "step0_report.json").read_text(encoding="utf-8"))
        npz_p = gdir / f"{cname}_canonical_v4_125k.npz"
        cap_p = gdir / f"{cname}_root_cap.npz"
        meta_p = gdir / f"{cname}_meta.json"

        if not (npz_p.exists() and cap_p.exists() and meta_p.exists()):
            print(f"[Goal 10] Building frozen Goal 08+09 canonical 125K groom for {cname}...", flush=True)
            ff = np.load(ff_ov if ff_ov is not None else Path(rep0["face_fitted_npz"]))
            verts = ff["verts"].astype(np.float32)
            faces = ff["faces"].astype(np.int32)
            hw = ff["head_weight"].astype(np.float32)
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
            strands, c_idx, c_w, layers, emeta = expand_4layer_salon_strands_v3(
                ctrl_f, g_r, g_n, g_u, scalp, vol, body_sdf, ear_pts, style,
                polish_views=tr_vws, n_strands=125_000, n_eval=20, seed=2026,
            )
            radii_m = np.asarray(emeta["strand_radii_m"], dtype=np.float32)

            # Bake BOTH legacy raw RGB (for H0 comparison) AND Goal 09 physical melanin/absorption!
            alb_leg, _ = bake_multiview_strand_albedo_v3(strands, tr_vws, tr_refs, hc, strand_layer=layers, pigment_mode="v3_legacy", gamma_inv_cycles=1.0, seed=2026)
            pig_v4 = recover_intrinsic_hair_pigment_v4(strands, tr_vws, tr_refs, hc, seed=2026)

            # Save complete canonical frozen asset (used by Goal 10, 11, 12, 14, 15, 16, 17!)
            np.savez_compressed(
                npz_p,
                strands=strands.astype(np.float32),
                guides=ctrl_f.astype(np.float32),
                guide_roots=g_r.astype(np.float32),
                guide_uv=g_u.astype(np.float32),
                child_guide_idx=c_idx.astype(np.int32),
                child_guide_w=c_w.astype(np.float32),
                strand_layer=layers.astype(np.uint8),
                strand_radius_m=radii_m.astype(np.float32),
                strand_rgb_lin=alb_leg.astype(np.float16),
                intrinsic_albedo_lin=pig_v4.intrinsic_albedo_lin.astype(np.float16),
                obs_rgb_lin=pig_v4.obs_rgb_lin.astype(np.float16),
                hair_melanin=pig_v4.melanin.astype(np.float16),
                hair_melanin_redness=pig_v4.melanin_redness.astype(np.float16),
                hair_tint_lin=pig_v4.tint_lin.astype(np.float16),
                hair_sigma_a_rgb=pig_v4.sigma_a_rgb.astype(np.float16),
                is_gray_fiber=pig_v4.is_gray_fiber.astype(np.uint8),
            )
            _build_recessed_root_cap_npz(scalp, cap_p)
            med_int = np.median(pig_v4.intrinsic_albedo_lin.reshape(-1, 3), axis=0).tolist()
            meta_d = {
                "character": cname,
                "gender": gender,
                "n_strands": int(len(strands)),
                "n_guides": int(len(ctrl_f)),
                "archetype": str(style.archetype),
                "pigment_meta": pig_v4.metadata,
                "median_intrinsic_rgb_lin": [round(float(x), 4) for x in med_int],
                "mean_radius_um": round(float(radii_m.mean() * 1e6), 2),
                "in_blend": rep0["aligned_blend"],
                "studio_cfg_json": rep0["studio_render_cfg"],
                "train_views": tr_names,
                "dev_val_view": dv_name,
            }
            meta_p.write_text(json.dumps(meta_d, indent=2), encoding="utf-8")
            del ori_3d, cf_3d, ctrl_i, ctrl_f, strands, alb_leg, pig_v4
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        meta_d = json.loads(meta_p.read_text(encoding="utf-8"))
        meta_d["strands_npz"] = str(npz_p)
        meta_d["root_cap_npz"] = str(cap_p)
        meta_d["step0_report"] = rep0
        frozen[cname] = meta_d
    return frozen


def _eval_cycles_renders(rendered: dict[str, dict[str, str]], rep0: dict[str, Any], view_names: list[str]) -> dict[str, Any]:
    """Compute standardized Goal 01 metrics (IoU, bleed, eroded ΔE00 median/P90, highlight chroma) per view."""
    per_v: dict[str, Any] = {}
    for vn in view_names:
        cd = rep0["cams"][vn]
        pred_rgb = _read_rgb(rendered[vn]["rgb"])
        H, W = pred_rgb.shape[:2]
        pred_m = cv2.imread(rendered[vn]["mask"], 0)
        pred_alpha = cv2.resize(pred_m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ref_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(cd["image_path"]), cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        hm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "hair.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        sm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "skin.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
        if bd.shape[:2] != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
        fg_gt = (hm > 0.35) | (sm > 0.35) | (bd < 8.5)
        fg_pred = (pred_alpha > 0.35) | (bd < 8.5)

        ev = evaluate_hair_view(
            pred_rgb_u8=pred_rgb, ref_rgb_u8=ref_rgb, pred_alpha_f32=pred_alpha,
            gt_hair_mask=hm, gt_skin_mask=sm, gt_fg_mask=fg_gt, bare_depth=bd,
        )
        # Also compute eroded common-mask highlight achromaticity & hue error directly
        common = (pred_alpha > 0.5) & (hm > 0.5)
        er = cv2.erode(common.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if int(er.sum()) < 50:
            er = common
        p_lab = srgb_u8_to_lab(pred_rgb)[er]
        r_lab = srgb_u8_to_lab(ref_rgb)[er]
        de_px = ciede2000(p_lab, r_lab)
        # Top-10% brightest highlight chroma (checks achromatic Fresnel R-lobe!)
        hi_sel = p_lab[:, 0] >= np.percentile(p_lab[:, 0], 90.0)
        hi_chroma = float(np.median(np.hypot(p_lab[hi_sel, 1], p_lab[hi_sel, 2])))
        per_v[vn] = {
            "hair_iou": round(float(ev["hair_iou"]), 4),
            "skin_bleed_pct": round(float(ev["skin_bleed_pct"]), 3),
            "boundary_f1_4px_v2": round(float(ev.get("boundary_f1_4px_v2", ev.get("boundary_f1_4px", 0.0))), 4),
            "de00_med": round(float(np.median(de_px)), 2),
            "de00_p90": round(float(np.percentile(de_px, 90.0)), 2),
            "de00_mean": round(float(np.mean(de_px)), 2),
            "pred_med_L": round(float(np.median(p_lab[:, 0])), 2),
            "ref_med_L": round(float(np.median(r_lab[:, 0])), 2),
            "hi_chroma": round(hi_chroma, 2),
            "psnr_hair": round(float(ev["psnr_common_hair"]), 2),
            "ssim_hair": round(float(ev["ssim_common_hair"]), 4),
        }
    return per_v


def _make_bundle_proof_sheet(bundle_data: dict[str, Any], out_path: Path) -> None:
    """Assemble Part A synthetic fiber bundle study into a crisp multi-row proof sheet."""
    sz = 192
    rows = []
    sw = bundle_data["sweeps"]

    # Row 1: Blonde Bounce Convergence (b04 -> b08 -> b32_legacy_glossy8 -> b16 -> b32 -> b64_ref)
    r1 = []
    ref_b = sw["bounces"]["blonde"]["b64_ref"]["mean_lum_lin"]
    for k, lbl in (
        ("b04", "Blonde b=4"), ("b08", "Blonde b=8"), ("b32_legacy_glossy8", "LEGACY m32/g8"),
        ("b16", "Blonde b=16"), ("b32", "Blonde b=32"), ("b64_ref", "Blonde b=64 Ref"),
    ):
        d = sw["bounces"]["blonde"][k]
        pct = 100.0 * d["mean_lum_lin"] / max(ref_b, 1e-6)
        r1.append(_label(_read_rgb(d["png"], sz), f"{lbl} ({pct:.0f}%)", (255, 160, 120) if "LEGACY" in lbl else (220, 255, 220)))
    rows.append(np.hstack(r1))

    # Row 2: Lobe Isolation (Dark Key R/TT/TRT/Full + Blonde Backlit TT/Full)
    r2 = []
    for k, lbl in (("R_only", "Dark R-only"), ("TT_only", "Dark TT-only"), ("TRT_only", "Dark TRT-only"), ("Full_R_TT_TRT", "Dark Full")):
        d = sw["lobes"]["dark_key"][k]
        r2.append(_label(_read_rgb(d["png"], sz), f"{lbl} sat={d['hi_achromatic_sat']:.2f}"))
    for k, lbl in (("TT_only", "Blonde Back TT"), ("Full_R_TT_TRT", "Blonde Back Full")):
        d = sw["lobes"]["blonde_backlit"][k]
        r2.append(_label(_read_rgb(d["png"], sz), f"{lbl} L={d['mean_lum_lin']:.2f}"))
    rows.append(np.hstack(r2))

    # Row 3: Model & Parametrization Comparison (Dark & Auburn: CHIANG COLOR/MEL/ABS vs HUANG MEL/ABS)
    r3 = []
    for k, lbl in (
        ("CHIANG_COLOR", "Dark CHIANG COL"), ("CHIANG_MELANIN", "Dark CHIANG MEL"), ("HUANG_MELANIN", "Dark HUANG MEL"),
        ("CHIANG_COLOR", "Auburn CHIANG COL"), ("CHIANG_ABSORPTION", "Auburn CHIANG ABS"), ("HUANG_ABSORPTION", "Auburn HUANG ABS"),
    ):
        col_g = "dark" if lbl.startswith("Dark") else "auburn"
        d = sw["models"][col_g][k]
        r3.append(_label(_read_rgb(d["png"], sz), f"{lbl} L={d['mean_lum_lin']:.2f}"))
    rows.append(np.hstack(r3))

    # Row 4: Radius / Cuticle Tilt / Denoise Edge Inspection
    r4 = [
        _label(_read_rgb(sw["params"]["radius"]["30um"]["png"], sz), "Radius 30um"),
        _label(_read_rgb(sw["params"]["radius"]["55um"]["png"], sz), "Radius 55um"),
        _label(_read_rgb(sw["params"]["radius"]["160um"]["png"], sz), "Radius 160um (old)"),
        _label(_read_rgb(sw["params"]["cuticle_tilt"]["0deg"]["png"], sz), f"Tilt 0d y={sw['params']['cuticle_tilt']['0deg']['hi_centroid_y_px']:.1f}"),
        _label(_read_rgb(sw["params"]["cuticle_tilt"]["4deg"]["png"], sz), f"Tilt 4.5d y={sw['params']['cuticle_tilt']['4deg']['hi_centroid_y_px']:.1f}"),
        _label(_read_rgb(sw["params"]["denoise_samples"]["oidn_128spp"]["png"], sz), "OIDN 128spp"),
    ]
    rows.append(np.hstack(r4))

    sheet = np.vstack(rows)
    Image.fromarray(sheet).save(out_path)


def main() -> None:
    t_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # PART A: Synthetic Hair Fiber Bundle Physics Oracle (Blender 5.3 OptiX)
    # =========================================================================
    print("=== Goal 10 Part A: Synthetic Fiber Bundle Physics Oracle (Blender 5.3 OptiX) ===", flush=True)
    bundle_dir = RUN_DIR / "partA_bundle"
    bundle_json_p = bundle_dir / "bundle_study.json"
    if bundle_json_p.exists():
        bundle_data = json.loads(bundle_json_p.read_text(encoding="utf-8"))
    else:
        bundle_data = _run_blender(
            BLENDER_BUNDLE_SCRIPT,
            {"out_dir": str(bundle_dir), "res": 224, "samples": 48, "n_strands": 6000},
            bundle_dir / "_bundle_cfg.json",
            bundle_json_p,
        )
    _make_bundle_proof_sheet(bundle_data, DIAG_DIR / "goal10_synthetic_bundle_ablations.png")
    b_bl = bundle_data["sweeps"]["bounces"]["blonde"]
    ref_l = b_bl["b64_ref"]["mean_lum_lin"]
    print(
        f"  [Bounce Convergence Blonde] b4={100*b_bl['b04']['mean_lum_lin']/ref_l:.1f}%, "
        f"b8={100*b_bl['b08']['mean_lum_lin']/ref_l:.1f}%, "
        f"LEGACY_m32_g8={100*b_bl['b32_legacy_glossy8']['mean_lum_lin']/ref_l:.1f}%, "
        f"b16={100*b_bl['b16']['mean_lum_lin']/ref_l:.1f}%, "
        f"b32={100*b_bl['b32']['mean_lum_lin']/ref_l:.1f}%, b64=100.0%",
        flush=True,
    )
    dk_r = bundle_data["sweeps"]["lobes"]["dark_key"]["R_only"]
    bl_tt = bundle_data["sweeps"]["lobes"]["blonde_backlit"]["TT_only"]
    print(
        f"  [Lobe Physics] Dark R-only achromatic sat={dk_r['hi_achromatic_sat']:.3f}, "
        f"Blonde Backlit TT mean_lum={bl_tt['mean_lum_lin']:.4f}",
        flush=True,
    )

    # =========================================================================
    # PART B: Prepare Frozen Goal 08+09 Canonical 125K Grooms (free GPU before Blender!)
    # =========================================================================
    print("\n=== Goal 10 Part B: Frozen Canonical 125K Grooms (Vela Marr & Rex Thorbo) ===", flush=True)
    frozen = _prepare_frozen_dev_grooms(dev)
    # Strictly free PyTorch CUDA memory before launching Blender OptiX!
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "goal": "10",
        "blender_version": bundle_data.get("blender_version", "5.3.0"),
        "backend": bundle_data.get("backend", "CYCLES_OPTIX"),
        "partA_synthetic_bundle": bundle_data["sweeps"],
        "partB_dev_ablations": {},
        "partC_diagnostic_ablations": {},
        "partD_5env_relighting": {},
    }

    # Four strictly paired physical hypotheses on IDENTICAL frozen geometry & SHARED studio lighting (NO light linking!):
    # Note: H3 uses physics-driven BSDF selection from inferred global melanin (CHIANG for mel < 0.30 where infinite
    # multiple-scattering energy conservation is required vs HUANG's 45% blonde loss; HUANG elliptical for mel >= 0.30
    # where p>=3 internal bounces are physically absorbed and near-field fiber separation shines) — zero character branches!
    def _build_hypotheses(mean_mel: float) -> dict[str, dict[str, Any]]:
        adaptive_model = "CHIANG" if float(mean_mel) < 0.30 else "HUANG"
        return {
            "H0_legacy_chiang_color": {
                "max_bounces": 32, "glossy_bounces": 8, "transmission_bounces": 32,
                "neutral_studio_lights": False, "use_point_color": True,
                "hair_material": {
                    "model": "CHIANG", "parametrization": "COLOR",
                    "use_physical_radii": False, "root_radius_m": 0.000180, "tip_radius_m": 0.000075,
                    "roughness": 0.24, "radial_roughness": 0.34, "coat": 0.05,
                    "cuticle_angle_deg": 2.0, "ior": 1.55, "random_color": 0.06, "random_roughness": 0.08,
                },
            },
            "H1_physical_chiang_absorption": {
                "max_bounces": 32, "glossy_bounces": 32, "transmission_bounces": 32,
                "neutral_studio_lights": False, "use_point_color": False,
                "hair_material": {
                    "model": "CHIANG", "parametrization": "ABSORPTION",
                    "use_physical_radii": True, "tip_taper_ratio": 0.44,
                    "roughness": 0.22, "radial_roughness": 0.32, "coat": 0.02,
                    "cuticle_angle_deg": 2.5, "ior": 1.55, "random_color": 0.04, "random_roughness": 0.08,
                },
            },
            "H2_physical_huang_absorption": {
                "max_bounces": 32, "glossy_bounces": 32, "transmission_bounces": 32,
                "neutral_studio_lights": False, "use_point_color": False,
                "hair_material": {
                    "model": "HUANG", "parametrization": "ABSORPTION",
                    "use_physical_radii": True, "tip_taper_ratio": 0.44,
                    "aspect_ratio": 0.85, "roughness": 0.22, "radial_roughness": 0.32, "coat": 0.0,
                    "cuticle_angle_deg": 2.5, "ior": 1.55, "random_color": 0.04, "random_roughness": 0.08,
                },
            },
            "H3_physical_adaptive_bsdf": {
                "max_bounces": 32, "glossy_bounces": 32, "transmission_bounces": 32,
                "neutral_studio_lights": False, "use_point_color": False,
                "hair_material": {
                    "model": adaptive_model, "parametrization": "ABSORPTION",
                    "use_physical_radii": True, "physical_radius_mult": 1.55,
                    "shaft_taper_power": 2.6, "tip_taper_ratio": 0.54,
                    "aspect_ratio": 0.85, "roughness": 0.22, "radial_roughness": 0.33, "coat": 0.0,
                    "cuticle_angle_deg": 2.4, "ior": 1.55, "random_color": 0.04, "random_roughness": 0.08,
                },
            },
        }

    ablation_sheet_rows = []
    diag_sheet_rows = []
    relight_sheet_rows = []

    for cname in ("vela", "thorbo"):
        finfo = frozen[cname]
        rep0 = finfo["step0_report"]
        all_views = finfo["train_views"] + [finfo["dev_val_view"]]
        front_v = finfo["train_views"][0]
        v45 = finfo["train_views"][1]
        dv_v = finfo["dev_val_view"]

        report["partB_dev_ablations"][cname] = {}
        c_dir = RUN_DIR / cname
        c_dir.mkdir(parents=True, exist_ok=True)

        cap_rgb = [round(max(0.02, 0.72 * float(x)), 4) for x in finfo["median_intrinsic_rgb_lin"]]
        mean_mel = float(finfo["pigment_meta"]["global_melanin"])
        hypotheses = _build_hypotheses(mean_mel)
        # Render H0..H3 across all 5 views (Front, 45, Profile, Back, Held-Out Rear 3/4) @ 512px 48 spp
        h_renders: dict[str, dict[str, dict[str, str]]] = {}
        for hname, hspec in hypotheses.items():
            hdir = c_dir / hname
            hmat_c = dict(hspec["hair_material"], root_cap_rgb_lin=cap_rgb)
            hcfg = {
                "in_blend": finfo["in_blend"],
                "studio_cfg_json": finfo["studio_cfg_json"],
                "strands_npz": finfo["strands_npz"],
                "root_cap_npz": finfo["root_cap_npz"],
                "out_dir": str(hdir),
                "res": 512,
                "samples": 48,
                "prefix": hname,
                "view_names": all_views,
                "lighting_env": "studio_matched",
                "save_raw_exr": (hname != "H0_legacy_chiang_color"),
                **{k: v for k, v in hspec.items() if k != "hair_material"},
                "hair_material": hmat_c,
            }
            out_json_h = hdir / f"_{hname}_out.json"
            if hname == "H0_legacy_chiang_color" and out_json_h.exists():
                out_b = json.loads(out_json_h.read_text(encoding="utf-8"))
            else:
                out_b = _run_blender(BLENDER_HAIR_SCRIPT, hcfg, hdir / f"_{hname}_cfg.json", out_json_h)
            h_renders[hname] = out_b["rendered"]
            ev_v = _eval_cycles_renders(out_b["rendered"], rep0, all_views)
            tr_de = float(np.mean([ev_v[v]["de00_med"] for v in finfo["train_views"]]))
            tr_de_p90 = float(np.mean([ev_v[v]["de00_p90"] for v in finfo["train_views"]]))
            tr_iou = float(np.mean([ev_v[v]["hair_iou"] for v in finfo["train_views"]]))
            dv_de = ev_v[dv_v]["de00_med"]
            dv_iou = ev_v[dv_v]["hair_iou"]
            hi_ch = float(np.mean([ev_v[v]["hi_chroma"] for v in finfo["train_views"]]))
            report["partB_dev_ablations"][cname][hname] = {
                "train_mean_de00_med": round(tr_de, 2),
                "train_mean_de00_p90": round(tr_de_p90, 2),
                "dev_val_de00_med": round(dv_de, 2),
                "train_mean_iou": round(tr_iou, 4),
                "dev_val_iou": round(dv_iou, 4),
                "train_mean_hi_chroma": round(hi_ch, 2),
                "per_view": ev_v,
            }
            print(
                f"  [{cname:6s} | {hname:30s}] Train dE00={tr_de:5.2f} (P90={tr_de_p90:5.2f}), "
                f"DevVal dE00={dv_de:5.2f}, IoU={tr_iou:.4f}/{dv_iou:.4f}, HiChroma={hi_ch:.2f}",
                flush=True,
            )

        # Pick best physical hypothesis (H1, H2, H3) by mean matched-ref dE00 (train + dev_val)
        cand_scores = {
            hk: 0.5 * (report["partB_dev_ablations"][cname][hk]["train_mean_de00_med"]
                       + report["partB_dev_ablations"][cname][hk]["dev_val_de00_med"])
            for hk in ("H1_physical_chiang_absorption", "H2_physical_huang_absorption", "H3_physical_adaptive_bsdf")
        }
        win_h = min(cand_scores, key=cand_scores.get)
        report["partB_dev_ablations"][cname]["selected_physical_winner"] = win_h
        win_spec = {k: v for k, v in hypotheses[win_h].items() if k != "hair_material"}
        win_spec["hair_material"] = dict(hypotheses[win_h]["hair_material"], root_cap_rgb_lin=cap_rgb)

        # Build Ablation Comparison Proof Row: [Ref Front | H0 Legacy | H1 CHIANG | H2 HUANG | H3 Adaptive | Win 03-04]
        sz_a = 240
        ref_f = _read_rgb(rep0["cams"][front_v]["image_path"], sz_a)
        ablation_sheet_rows.append(np.hstack([
            _label(ref_f, f"{cname} Ref Front"),
            _label(_read_rgb(h_renders["H0_legacy_chiang_color"][front_v]["rgb"], sz_a),
                   f"H0 Legacy dE={report['partB_dev_ablations'][cname]['H0_legacy_chiang_color']['per_view'][front_v]['de00_med']:.1f}"),
            _label(_read_rgb(h_renders["H1_physical_chiang_absorption"][front_v]["rgb"], sz_a),
                   f"H1 CHIANG dE={report['partB_dev_ablations'][cname]['H1_physical_chiang_absorption']['per_view'][front_v]['de00_med']:.1f}"),
            _label(_read_rgb(h_renders["H2_physical_huang_absorption"][front_v]["rgb"], sz_a),
                   f"H2 HUANG dE={report['partB_dev_ablations'][cname]['H2_physical_huang_absorption']['per_view'][front_v]['de00_med']:.1f}"),
            _label(_read_rgb(h_renders["H3_physical_adaptive_bsdf"][front_v]["rgb"], sz_a),
                   f"H3({hypotheses['H3_physical_adaptive_bsdf']['hair_material']['model'][:3]}) dE={report['partB_dev_ablations'][cname]['H3_physical_adaptive_bsdf']['per_view'][front_v]['de00_med']:.1f}"),
            _label(_read_rgb(h_renders[win_h][dv_v]["rgb"], sz_a),
                   f"Win({win_h[:2]}) 03-04 dE={report['partB_dev_ablations'][cname][win_h]['dev_val_de00_med']:.1f}"),
        ]))

        # =====================================================================
        # PART C: Cap/No-Cap, Shared vs Light-Link, Raw Undenoised vs OIDN + EXR (768px)
        # =====================================================================
        d_dir = c_dir / "diagnostics"
        # C1: No-Cap (shared lighting)
        cfg_nocap = {
            "in_blend": finfo["in_blend"], "studio_cfg_json": finfo["studio_cfg_json"],
            "strands_npz": finfo["strands_npz"], "out_dir": str(d_dir),
            "res": 512, "samples": 48, "prefix": "diag_nocap", "view_names": [front_v, v45],
            "lighting_env": "studio_matched", **win_spec,
        }
        out_nocap = _run_blender(BLENDER_HAIR_SCRIPT, cfg_nocap, d_dir / "_nocap_cfg.json", d_dir / "_nocap_out.json")
        ev_nocap = _eval_cycles_renders(out_nocap["rendered"], rep0, [front_v, v45])

        # C2: Presentation Light-Linking (documented separately, NEVER used for quality gate!)
        cfg_ll = {
            "in_blend": finfo["in_blend"], "studio_cfg_json": finfo["studio_cfg_json"],
            "strands_npz": finfo["strands_npz"], "root_cap_npz": finfo["root_cap_npz"],
            "out_dir": str(d_dir), "res": 512, "samples": 48, "prefix": "diag_lightlink",
            "view_names": [front_v], "lighting_env": "studio_matched",
            "hair_light_gains": {"front": 1.15, "side": 1.05, "back": 1.10, "top": 1.10},
            **win_spec,
        }
        out_ll = _run_blender(BLENDER_HAIR_SCRIPT, cfg_ll, d_dir / "_ll_cfg.json", d_dir / "_ll_out.json")
        ev_ll = _eval_cycles_renders(out_ll["rendered"], rep0, [front_v])

        # C3: 768px 64spp Raw Undenoised vs OIDN Accurate Denoised + Raw 32-bit Linear EXR
        cfg_raw = {
            "in_blend": finfo["in_blend"], "studio_cfg_json": finfo["studio_cfg_json"],
            "strands_npz": finfo["strands_npz"], "root_cap_npz": finfo["root_cap_npz"],
            "out_dir": str(d_dir), "res": 768, "samples": 64, "prefix": "hero_raw_nodenoise",
            "view_names": [front_v], "lighting_env": "studio_matched",
            "use_denoising": False, "save_raw_exr": True, "skip_mask_pass": True, **win_spec,
        }
        out_raw = _run_blender(BLENDER_HAIR_SCRIPT, cfg_raw, d_dir / "_raw_cfg.json", d_dir / "_raw_out.json")

        cfg_den = {
            "in_blend": finfo["in_blend"], "studio_cfg_json": finfo["studio_cfg_json"],
            "strands_npz": finfo["strands_npz"], "root_cap_npz": finfo["root_cap_npz"],
            "out_dir": str(d_dir), "res": 768, "samples": 64, "prefix": "hero_oidn_denoised",
            "view_names": [front_v], "lighting_env": "studio_matched",
            "use_denoising": True, "denoising_prefilter": "ACCURATE", "denoising_input_passes": "RGB_ALBEDO_NORMAL",
            "save_raw_exr": True, "skip_mask_pass": True, **win_spec,
        }
        out_den = _run_blender(BLENDER_HAIR_SCRIPT, cfg_den, d_dir / "_den_cfg.json", d_dir / "_den_out.json")

        img_raw = _read_rgb(out_raw["rendered"][front_v]["rgb"])
        img_den = _read_rgb(out_den["rendered"][front_v]["rgb"])
        den_diff_mae = float(np.abs(img_raw.astype(np.float32) - img_den.astype(np.float32)).mean())
        cap_ev_f = report["partB_dev_ablations"][cname][win_h]["per_view"][front_v]
        report["partC_diagnostic_ablations"][cname] = {
            "winner_used": win_h,
            "cap_on_front": cap_ev_f,
            "cap_off_front": ev_nocap[front_v],
            "cap_iou_delta_pass7_excluded": round(cap_ev_f["hair_iou"] - ev_nocap[front_v]["hair_iou"], 4),
            "presentation_light_link_front": ev_ll[front_v],
            "hero_raw_vs_oidn_mae_u8": round(den_diff_mae, 3),
            "hero_raw_exr": out_raw["rendered"][front_v]["exr"],
            "hero_denoised_exr": out_den["rendered"][front_v]["exr"],
        }
        diag_sheet_rows.append(np.hstack([
            _label(_read_rgb(h_renders[win_h][front_v]["rgb"], sz_a), f"{cname} Cap ON (pass=7)"),
            _label(_read_rgb(out_nocap["rendered"][front_v]["rgb"], sz_a), f"Cap OFF dIoU={cap_ev_f['hair_iou']-ev_nocap[front_v]['hair_iou']:+.4f}"),
            _label(_read_rgb(out_ll["rendered"][front_v]["rgb"], sz_a), f"LightLink(pres) dE={ev_ll[front_v]['de00_med']:.1f}"),
            _label(_crop_2x(img_raw, 0.50, 0.34, 0.22, sz_a), "2x Raw 64spp (NoDen)"),
            _label(_crop_2x(img_den, 0.50, 0.34, 0.22, sz_a), f"2x OIDN (MAE={den_diff_mae:.1f})"),
            _label(_crop_2x(img_den, 0.32, 0.42, 0.20, sz_a), "2x Edge/Temple Crop"),
        ]))

        # =====================================================================
        # PART D: 5 Shared Lighting Environments Relighting Grid (+ Raw 32-bit EXR!)
        # =====================================================================
        rl_dir = c_dir / "relight_5env"
        envs = ["neutral_diffuse", "directional_key", "backlight", "grazing_rim", "hdr_env"]
        report["partD_5env_relighting"][cname] = {}
        rl_tiles = [_label(ref_f, f"{cname} Ref")]
        for env_nm in envs:
            edir = rl_dir / env_nm
            ecfg = {
                "in_blend": finfo["in_blend"], "studio_cfg_json": finfo["studio_cfg_json"],
                "strands_npz": finfo["strands_npz"], "root_cap_npz": finfo["root_cap_npz"],
                "out_dir": str(edir), "res": 512, "samples": 48, "prefix": f"env_{env_nm}",
                "view_names": [front_v, v45], "lighting_env": env_nm,
                "save_raw_exr": True, "skip_mask_pass": True, **win_spec,
            }
            out_e = _run_blender(BLENDER_HAIR_SCRIPT, ecfg, edir / f"_{env_nm}_cfg.json", edir / f"_{env_nm}_out.json")
            # Check stability & NaN-free PNG/EXR existence
            im_e = _read_rgb(out_e["rendered"][front_v]["rgb"])
            exr_p = Path(out_e["rendered"][front_v]["exr"])
            im_45 = _read_rgb(out_e["rendered"][v45]["rgb"])
            report["partD_5env_relighting"][cname][env_nm] = {
                "front_png": out_e["rendered"][front_v]["rgb"],
                "front_exr": str(exr_p),
                "front_exr_bytes": int(exr_p.stat().st_size) if exr_p.exists() else 0,
                "v45_png": out_e["rendered"][v45]["rgb"],
                "front_mean_luma": round(float(im_e.mean()), 2),
                "v45_mean_luma": round(float(im_45.mean()), 2),
            }
            rl_tiles.append(_label(cv2.resize(im_e, (sz_a, sz_a), interpolation=cv2.INTER_AREA), f"{env_nm} (Front)"))
        relight_sheet_rows.append(np.hstack(rl_tiles))

        # Second row for 45-deg view across all 5 lighting environments!
        rl_tiles_45 = [_label(_read_rgb(rep0["cams"][v45]["image_path"], sz_a), f"{cname} Ref 45d")]
        for env_nm in envs:
            im_45 = _read_rgb(report["partD_5env_relighting"][cname][env_nm]["v45_png"], sz_a)
            rl_tiles_45.append(_label(im_45, f"{env_nm} (45d)"))
        relight_sheet_rows.append(np.hstack(rl_tiles_45))

    Image.fromarray(np.vstack(ablation_sheet_rows)).save(DIAG_DIR / "goal10_cycles_ablation_sheet.png")
    Image.fromarray(np.vstack(diag_sheet_rows)).save(DIAG_DIR / "goal10_cap_lightlink_denoise_sheet.png")
    Image.fromarray(np.vstack(relight_sheet_rows)).save(DIAG_DIR / "goal10_5env_relighting_grid.png")

    report["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    (DIAG_DIR / "goal10_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Goal 10] COMPLETE in {report['elapsed_s']:.1f}s -> {DIAG_DIR / 'goal10_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
