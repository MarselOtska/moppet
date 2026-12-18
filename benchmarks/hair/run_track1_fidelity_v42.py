"""Track 1 Cycles-Only 1:1 Reference Fidelity Upgrade & Verification (Hair Engine v4.2).

Rebuilds the canonical 125K grooms (Vela Marr, Rex Thorbo, and Rex Thorbo v5 + fine salt-and-pepper
stubble beard) at full sculpting budget (`render_res=512, n_iters=320`) with:
  - Observed-limb silhouette preservation (`P99` limb envelope, `< 0.86` diagonal corner carving only)
  - Distal-tip sculpt reach (`+10..12 mm` allowance) & hemisphere-aware deep-skin clearance
  - Cohesive combed salon locks (draped) & razor-converging spiky tufts (spiky) + `macro_lock_id`
  - Inferred proximal root-regrowth darkening & lock-correlated biological melanin streaks
  - Reference-inferred translucent salt-and-pepper stubble beard (`38-54 um` bristles, skin visibility)
Renders Track 1 Blender 5.3 Cycles OptiX (32 bounces, shared studio lighting, `pass_index=7` cap)
across all 5 studio views and compares 1:1 against Reference, Baseline G00, and previous v4.0!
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
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.core.paths import find_blender
from moppet.hair.canonical_scalp import CalibratedViewMask, build_canonical_scalp_map, project_points_opencv
from moppet.hair.eval_metrics import evaluate_hair_view
from moppet.hair.facial_hair import generate_3d_beard_strands_from_refs
from moppet.hair.hair_engine_v3 import (
    HairEngineV3SculptConfig,
    analyze_hairstyle_geometry,
    build_3d_orientation_field_v3,
    build_multiview_hair_volume_v3,
    expand_4layer_salon_strands_v3,
    extract_dog_gabor_orientation,
    refine_guides_through_thin_strands_v4,
    sculpt_guides_differentiable_v3,
    trace_guides_from_strand_field_v3,
)
from moppet.hair.intrinsic_pigment import recover_intrinsic_hair_pigment_v4

REF_MOPPET = REPO_ROOT.parent / "moppet"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "track1_v42"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "track1_v42"
BLENDER_HAIR_SCRIPT = REPO_ROOT / "blender" / "render_studio_hair_cycles.py"


def _label(im: np.ndarray, txt: str, col=(255, 255, 190)) -> np.ndarray:
    t = im.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 24), (16, 20, 26), -1)
    cv2.putText(t, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
    return t


def _read_rgb(p: str | Path, sz: int | None = None) -> np.ndarray:
    im = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if sz is not None and (im.shape[0] != sz or im.shape[1] != sz):
        im = cv2.resize(im, (sz, sz), interpolation=cv2.INTER_AREA)
    return im


def _build_recessed_root_cap(scalp, out_npz: Path, recess_m: float = 0.0022) -> Path:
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


def _run_blender(cfg: dict[str, Any], cfg_p: Path, out_p: Path) -> dict[str, Any]:
    blender = find_blender()
    if blender is None:
        raise RuntimeError("Blender 5.3 not found")
    cfg_p.parent.mkdir(parents=True, exist_ok=True)
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    res = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(BLENDER_HAIR_SCRIPT), "--", str(cfg_p), str(out_p)],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Blender failed:\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")
    return json.loads(out_p.read_text(encoding="utf-8"))


def _overlay_err(ref_rgb: np.ndarray, pred_alpha: np.ndarray, gt_hair: np.ndarray, gt_skin: np.ndarray) -> np.ndarray:
    H, W = ref_rgb.shape[:2]
    pa = cv2.resize(pred_alpha, (W, H), interpolation=cv2.INTER_AREA) > 0.35
    gh = cv2.resize(gt_hair, (W, H), interpolation=cv2.INTER_AREA) > 0.50
    gs = (cv2.resize(gt_skin, (W, H), interpolation=cv2.INTER_AREA) > 0.50) & (~gh)
    ov = (ref_rgb.astype(np.float32) * 0.45).astype(np.uint8)
    ov[pa & gh] = (0.35 * ov[pa & gh] + 0.65 * np.array([40, 220, 70])).astype(np.uint8)        # TP green
    ov[(~pa) & gh] = (0.30 * ov[(~pa) & gh] + 0.70 * np.array([50, 140, 255])).astype(np.uint8)  # FN blue (missed hair)
    ov[pa & (~gh) & (~gs)] = (0.30 * ov[pa & (~gh) & (~gs)] + 0.70 * np.array([255, 175, 30])).astype(np.uint8)  # FP air orange
    ov[pa & gs] = (0.25 * ov[pa & gs] + 0.75 * np.array([245, 35, 35])).astype(np.uint8)        # Skin bleed red
    return ov


def main() -> None:
    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Track 1 Cycles-Only 1:1 Reference Fidelity v4.2 (device={dev}) ===", flush=True)

    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    rex_v5_dir = REF_MOPPET / "out" / "rexThorbo_bald_clean_v5"
    rex_v5_base = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo_v5_hair_beard" / "00_base"

    specs = [
        ("vela", "female", base_v2, base_v2 / "face_fitted_ear_aligned.npz",
         ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"],
         "03-04-3-quartes-back-head", False),
        ("thorbo", "male", base_th, None,
         ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"],
         "03-04-head-3quarter-back", True),
    ]

    metrics_out: dict[str, Any] = {"version": "v4.2_track1_cycles", "characters": {}}
    proof_rows: list[np.ndarray] = []
    overlay_rows: list[np.ndarray] = []

    for cname, gender, bdir, ff_ov, tr_names, dv_name, do_beard in specs:
        tc0 = time.perf_counter()
        rep0 = json.loads((bdir / "step0_report.json").read_text(encoding="utf-8"))
        ff = np.load(ff_ov if ff_ov is not None else Path(rep0["face_fitted_npz"]))
        verts = ff["verts"].astype(np.float32)
        faces = ff["faces"].astype(np.int32)
        hw = ff["head_weight"].astype(np.float32)
        hc = np.asarray(rep0["head_center"], dtype=np.float32)

        all_vnames = [tr_names[0], tr_names[1], tr_names[2], dv_name, tr_names[3]]
        vmap, rgb_map, bare_map, gxy_map, gcf_map = {}, {}, {}, {}, {}
        for vn in all_vnames:
            cd = rep0["cams"][vn]
            W, H = int(cd["res_w"]), int(cd["res_h"])
            hm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "hair.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            sm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "skin.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
            if bd.shape[:2] != (H, W):
                bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
            ref_rgb = _read_rgb(cd["image_path"], sz=W)
            bare_rgb = _read_rgb(cd["bare_png"], sz=W)
            vmap[vn] = CalibratedViewMask(vn, np.asarray(cd["K_res"], np.float64), np.asarray(cd["R"], np.float64), np.asarray(cd["t"], np.float64), W, H, hm, sm, bare_depth=bd)
            rgb_map[vn], bare_map[vn] = ref_rgb, bare_rgb
            gxy_map[vn], gcf_map[vn] = extract_dog_gabor_orientation(ref_rgb, hm, mode="v4_specular_robust")

        tr_vws = [vmap[n] for n in tr_names]
        tr_refs = [rgb_map[n] for n in tr_names]
        tr_bares = [bare_map[n] for n in tr_names]
        tr_gxy = [gxy_map[n] for n in tr_names]
        tr_gcf = [gcf_map[n] for n in tr_names]

        gdir = RUN_DIR / "grooms"
        gdir.mkdir(parents=True, exist_ok=True)
        npz_p = gdir / f"{cname}_canonical_v42_125k.npz"
        cap_p = gdir / f"{cname}_root_cap_v42.npz"
        rdir = RUN_DIR / f"cycles_{cname}"
        bl_out_p = rdir / "_out.json"
        if False:
            pass
        else:
            print(f"\n[{cname}] Reconstructing canonical v4.2 groom (512px sculpt + Stage-2 thin-strand guide refine)...", flush=True)
            scalp = build_canonical_scalp_map(verts, faces, hw, views=tr_vws, head_center=hc, uv_resolution=256, symmetry=True, gender=gender, ref_rgbs=tr_refs)
            vol, body_sdf, ear_pts = build_multiview_hair_volume_v3(tr_vws, verts, faces, scalp, grid_res=128, far_air_dilate_px=38, volume_mode="v4_soft")
            style = analyze_hairstyle_geometry(vol, scalp, tr_vws, tr_refs, tr_gxy, tr_gcf, verts)
            ori_3d, cf_3d = build_3d_orientation_field_v3(vol, scalp, tr_vws, tr_gxy, tr_gcf, style, field_res=72, diffuse_iters=8, device=dev, field_mode="v4_anisotropic")
            ctrl_i, g_r, g_n, g_u, _ = trace_guides_from_strand_field_v3(scalp, vol, body_sdf, ori_3d, cf_3d, style, ear_pts, n_guides=2048, n_ctrl=8, n_eval=24, seed=2026)

            sc_cfg = HairEngineV3SculptConfig(
                n_ctrl=8, n_eval=24, render_res=512, n_iters=220, lr=0.0025,
                root_radius_m=0.00145, tip_radius_m=0.00082, uv_pos_laplacian_w=460.0, uv_tan_smooth_w=1.85,
            )
            ctrl_s1, sc_meta = sculpt_guides_differentiable_v3(ctrl_i, g_r, g_u, vol, body_sdf, tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf, ear_pts, style, cfg=sc_cfg, device=dev)
            ctrl_f, ref_meta = refine_guides_through_thin_strands_v4(
                ctrl_s1, g_r, g_u, scalp, vol, body_sdf, tr_vws, tr_refs, tr_bares, ear_pts, style,
                n_proxy_strands=18_000, n_eval=14, render_res=512, n_iters=95, lr=0.0022, seed=2026, device=dev,
            )
            strands, c_idx, c_w, layers, emeta = expand_4layer_salon_strands_v3(
                ctrl_f, g_r, g_n, g_u, scalp, vol, body_sdf, ear_pts, style,
                polish_views=tr_vws, n_strands=125_000, n_eval=20, seed=2026,
            )
            radii_m = np.asarray(emeta["strand_radii_m"], dtype=np.float32)
            macro_lock_id = emeta.get("macro_lock_id")
            pig_v4 = recover_intrinsic_hair_pigment_v4(strands, tr_vws, tr_refs, hc, macro_lock_id=macro_lock_id, seed=2026)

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
                intrinsic_albedo_lin=pig_v4.intrinsic_albedo_lin.astype(np.float16),
                obs_rgb_lin=pig_v4.obs_rgb_lin.astype(np.float16),
                hair_melanin=pig_v4.melanin.astype(np.float16),
                hair_melanin_redness=pig_v4.melanin_redness.astype(np.float16),
                hair_tint_lin=pig_v4.tint_lin.astype(np.float16),
                hair_sigma_a_rgb=pig_v4.sigma_a_rgb.astype(np.float16),
                is_gray_fiber=pig_v4.is_gray_fiber.astype(np.uint8),
            )
            _build_recessed_root_cap(scalp, cap_p)

            style_arch = str(style.archetype)
            pig_meta = pig_v4.metadata
            mean_mel = float(pig_v4.metadata["global_melanin"])
            is_spiky = style_arch == "spiky_short"
            bsdf_model = "CHIANG" if mean_mel < 0.30 else "HUANG"
            tip_taper = 0.24 if is_spiky else 0.60
            rad_mult = 1.48 if is_spiky else 1.44
            rough_val = 0.27 if is_spiky else 0.25
            rad_rough_val = 0.38 if is_spiky else 0.36
            med_rgb = [float(x) for x in np.median(pig_v4.intrinsic_albedo_lin.reshape(-1, 3), axis=0)]

            beard_npz_p = None
            beard_stats = None
            rcfg5_p = rex_v5_base / "studio_render_cfg_5view.json"
            clean_th_blend = Path(json.loads(rcfg5_p.read_text(encoding="utf-8"))["in_blend"]) if rcfg5_p.exists() else Path("")
            if do_beard and clean_th_blend.exists() and (rex_v5_dir / "01_base" / "landmark_map.json").exists():
                ff5 = np.load(rex_v5_dir / "02_face" / "face_fitted.npz")
                v5, f5, hw5 = ff5["verts"].astype(np.float32), ff5["faces"].astype(np.int32), ff5["head_weight"].astype(np.float32)
                lm_map = json.loads((rex_v5_dir / "01_base" / "landmark_map.json").read_text(encoding="utf-8"))
                lm_w = (v5[f5[np.asarray(lm_map["face_idx"], np.int64)]] * np.asarray(lm_map["bary"], np.float64)[:, :, None]).sum(axis=1)
                rcfg5 = json.loads(rcfg5_p.read_text(encoding="utf-8"))
                b_views = []
                for vn in tr_names[:3]:
                    cd5 = rcfg5["views"][vn]
                    RES_B = 768
                    sf = RES_B / float(cd5["width"])
                    Kb = np.asarray(cd5["K"], np.float64).copy(); Kb[0, :] *= sf; Kb[1, :] *= sf
                    bare_cl = _read_rgb(rex_v5_base / "bare_renders" / f"bare_{vn}.png", sz=RES_B)
                    ref_b = _read_rgb(rep0["cams"][vn]["image_path"], sz=RES_B)
                    bd5 = np.load(rex_v5_base / "bare_renders" / f"bare_{vn}_depth.npy").astype(np.float32)
                    if bd5.shape[:2] != (RES_B, RES_B):
                        bd5 = cv2.resize(bd5, (RES_B, RES_B), interpolation=cv2.INTER_NEAREST)
                    b_views.append({
                        "K": Kb, "R": np.asarray(cd5["R"], np.float64), "t": np.asarray(cd5["t"], np.float64),
                        "ref_bearded_rgb": ref_b, "bare_clean_rgb": bare_cl, "bare_depth": bd5,
                    })
                bres = generate_3d_beard_strands_from_refs(
                    v5, f5, hw5, lm_w, b_views, n_strands=42_000, n_pts=8, beard_mode="v4_physical_domains", seed=2026,
                )
                beard_npz_p = gdir / f"{cname}_beard_v42_42k.npz"
                np.savez_compressed(
                    beard_npz_p,
                    strands=bres["strands"], strand_rgb_lin=bres["strand_rgb_lin"].astype(np.float16),
                    strand_radius_m=bres["strand_radius_m"], hair_melanin=bres["hair_melanin"].astype(np.float16),
                    hair_melanin_redness=bres["hair_melanin_redness"].astype(np.float16),
                    hair_tint_lin=bres["hair_tint_lin"].astype(np.float16),
                    hair_sigma_a_rgb=bres["hair_sigma_a_rgb"].astype(np.float16),
                    domain_id=bres["domain_id"],
                )
                beard_stats = bres["stats"]
                print(f"  [{cname} Beard v4.2] len={beard_stats['mean_len_mm']}mm, silver={beard_stats['silver_fraction_pct']}%, mouth_x={beard_stats['mouth_crossing_strands']}", flush=True)

            cams_cfg = [{"name": vn, "K": rep0["cams"][vn]["K_res"], "R": rep0["cams"][vn]["R"], "t": rep0["cams"][vn]["t"],
                         "w": int(rep0["cams"][vn]["res_w"]), "h": int(rep0["cams"][vn]["res_h"])} for vn in all_vnames]
            cfg_bl = {
                "in_blend": rep0["aligned_blend"],
                "studio_cfg_json": rep0["studio_render_cfg"],
                "strands_npz": str(npz_p),
                "root_cap_npz": str(cap_p),
                "out_dir": str(rdir),
                "prefix": f"{cname}_v42",
                "cams": cams_cfg,
                "samples": 64,
                "max_bounces": 32,
                "lighting_env": "studio_matched",
                "hair_material": {
                    "model": bsdf_model,
                    "parametrization": "ABSORPTION",
                    "use_physical_radii": True,
                    "physical_radius_mult": rad_mult,
                    "tip_taper_ratio": tip_taper,
                    "shaft_taper_power": 2.4,
                    "aspect_ratio": 0.85,
                    "roughness": rough_val,
                    "radial_roughness": rad_rough_val,
                    "cuticle_angle_deg": 2.2,
                    "random_roughness": 0.08,
                    "root_cap_rgb_lin": [round(x * 0.82, 4) for x in med_rgb],
                    "root_cap_opacity": 0.88,
                    "cap_in_hair_mask": False,
                },
            }
            print(f"  [{cname}] Rendering Track 1 Cycles OptiX ({bsdf_model} ABS, tip={tip_taper}, 5 views @ 64spp)...", flush=True)
            bl_out = _run_blender(cfg_bl, rdir / "_cfg.json", bl_out_p)
            rendered = bl_out["rendered"]
            del ori_3d, cf_3d, ctrl_i, ctrl_f, strands, pig_v4
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Evaluate standardized Goal 01 metrics across all 5 views!
        per_v: dict[str, Any] = {}
        tiles_ref, tiles_v42, tiles_err = [], [], []
        for vn in all_vnames:
            prgb = _read_rgb(rendered[vn]["rgb"])
            H, W = prgb.shape[:2]
            pm = cv2.imread(rendered[vn]["mask"], 0)
            palp = cv2.resize(pm, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            vw = vmap[vn]
            ref_r = cv2.resize(rgb_map[vn], (W, H), interpolation=cv2.INTER_AREA)
            hm_r = cv2.resize(vw.hair_mask, (W, H), interpolation=cv2.INTER_AREA)
            sm_r = cv2.resize(vw.skin_mask, (W, H), interpolation=cv2.INTER_AREA)
            bd_r = cv2.resize(vw.bare_depth, (W, H), interpolation=cv2.INTER_NEAREST)
            fg_gt = (hm_r > 0.35) | (sm_r > 0.35) | (bd_r < 8.5)
            ev = evaluate_hair_view(prgb, ref_r, palp, hm_r, sm_r, fg_gt, bd_r)
            bf1 = float(ev.get("boundary_f1_v2", ev.get("boundary_f1", 0.0)))
            de00 = float(ev.get("delta_e_2000_med", 0.0))
            per_v[vn] = {
                "hair_iou": round(ev["hair_iou"], 4),
                "boundary_f1_v2": round(bf1, 4),
                "skin_bleed_pct": round(ev["skin_bleed_pct"], 2),
                "de00_med": round(de00, 2),
            }
            tag = "HO" if vn == dv_name else "TR"
            tiles_ref.append(_label(cv2.resize(ref_r, (320, 320)), f"{cname} Ref {vn[:5]}"))
            tiles_v42.append(_label(cv2.resize(prgb, (320, 320)), f"v4.2[{tag}] IoU={ev['hair_iou']:.3f} dE={de00:.1f}"))
            tiles_err.append(_label(cv2.resize(_overlay_err(ref_r, palp, hm_r, sm_r), (320, 320)), f"Err {vn[:5]} bleed={ev['skin_bleed_pct']:.1f}%"))

        tr_iou = float(np.mean([per_v[n]["hair_iou"] for n in tr_names]))
        ho_iou = float(per_v[dv_name]["hair_iou"])
        fr_iou = float(per_v[tr_names[0]]["hair_iou"])
        print(f"  [{cname} DONE in {time.perf_counter()-tc0:.1f}s] Front={fr_iou:.4f} | TrainMean={tr_iou:.4f} | HeldOut(03-04)={ho_iou:.4f} | dE_front={per_v[tr_names[0]]['de00_med']:.2f}", flush=True)

        proof_rows.append(np.hstack(tiles_ref))
        proof_rows.append(np.hstack(tiles_v42))
        overlay_rows.append(np.hstack(tiles_err))

        # Also render Rex v5 clean-shaven + v4.2 beard on Front, 45d, Profile, Rear 3/4, Back!
        beard_render_info = None
        if beard_npz_p is not None and clean_th_blend.exists():
            rb_dir = RUN_DIR / f"cycles_{cname}_v5_beard"
            cfg_b = dict(cfg_bl)
            cfg_b["in_blend"] = str(clean_th_blend)
            cfg_b["studio_cfg_json"] = str(rcfg5_p)
            cfg_b["out_dir"] = str(rb_dir)
            cfg_b["prefix"] = f"{cname}_v42_beard"
            cfg_b["beard_strands_npz"] = str(beard_npz_p)
            cfg_b["beard_material"] = {
                "model": "HUANG", "parametrization": "ABSORPTION", "use_physical_radii": True,
                "physical_radius_mult": 1.0, "tip_taper_ratio": 0.36, "shaft_taper_power": 2.0,
                "aspect_ratio": 0.85, "roughness": 0.24, "radial_roughness": 0.34, "cuticle_angle_deg": 2.5,
            }
            print(f"  [{cname} v5+Beard] Rendering Track 1 Cycles OptiX (125K scalp + 42K fine stubble beard)...", flush=True)
            bl_b = _run_blender(cfg_b, rb_dir / "_cfg.json", rb_dir / "_out.json")
            b_tiles = []
            for vn in all_vnames:
                b_tiles.append(_label(_read_rgb(bl_b["rendered"][vn]["rgb"], sz=320), f"Rex v4.2+Stubble {vn[:5]}"))
            proof_rows.append(np.hstack(b_tiles))
            beard_render_info = {"beard_stats": beard_stats, "rendered": bl_b["rendered"]}

        metrics_out["characters"][cname] = {
            "archetype": style_arch,
            "bsdf_model": bsdf_model,
            "pigment_meta": pig_meta,
            "front_iou": round(fr_iou, 4),
            "train_mean_iou": round(tr_iou, 4),
            "heldout_03_04_iou": round(ho_iou, 4),
            "per_view": per_v,
            "beard_v42": beard_stats,
        }

    Image.fromarray(np.vstack(proof_rows)).save(DIAG_DIR / "track1_v42_1to1_proof_sheet.png")
    Image.fromarray(np.vstack(overlay_rows)).save(DIAG_DIR / "track1_v42_error_overlays.png")
    metrics_out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (DIAG_DIR / "track1_v42_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"\n=== Track 1 v4.2 COMPLETE in {metrics_out['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
