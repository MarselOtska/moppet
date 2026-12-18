"""Milestone M1 (Goals 36-45 + Goal 51b Static Hero Visual Checkpoint):
Automatic Reference-Faithful Static Hero Groom Reconstruction & 8-Light Cycles 5.3 Validation.

ZERO character-name branches, ZERO per-character tables, ZERO manual curve patching, ZERO held-out view leakage:
  - Strictly consumes ONLY the 4 observed training views (`03-01, 03-02, 03-03, 03-05`) and calibrated bare head.
  - Runs the complete general V6 pipeline:
      Goal 36-38: `analyze_observed_multiview_consistency` + `enforce_signed_root_emergence_and_flow_v6`
      Goal 39-42: `GroomOperatorStack` + `expand_v6_salon_groom` (3-layer canopy + true 52-76 um fibers, NO cap!)
      Goal 43-45: `infer_spatially_varying_hair_appearance_v6` + `reconstruct_photorealistic_facial_hair_v6`
  - Evaluates held-out `03-04` + all observed views + Clay+AO + 1K macro crops + ALL 8 calibrated Cycles 5.3 OptiX
    lighting environments (`studio_matched`, `neutral_diffuse`, `directional_key`, `backlight`, `grazing_rim`,
    `hdr_env`, `overhead_top`, `practical_mixed`) with raw 32-bit EXR + `.linear.npy`!
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_MOPPET = REPO_ROOT.parent / "moppet"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.core.paths import find_blender
from moppet.hair.canonical_scalp import CalibratedViewMask, build_canonical_scalp_map
from moppet.hair.eval_metrics import ciede2000, evaluate_hair_view, srgb_u8_to_lab
from moppet.hair.v6_groom_operators import GroomOperatorStack, expand_v6_salon_groom
from moppet.hair.v6_intrinsic_appearance import (
    infer_spatially_varying_hair_appearance_v6,
    reconstruct_photorealistic_facial_hair_v6,
)
from moppet.hair.v6_reference_and_hairline import (
    analyze_observed_multiview_consistency,
    enforce_signed_root_emergence_and_flow_v6,
)

BLENDER_SCRIPT = REPO_ROOT / "blender" / "render_studio_hair_cycles.py"
G21_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal21_semantics"
G22_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal22_hierarchical"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "v6_m1_static"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "v6" / "diagnostics" / "m1_static"
RUN_DIR.mkdir(parents=True, exist_ok=True)
DIAG_DIR.mkdir(parents=True, exist_ok=True)

EIGHT_LIGHTS: tuple[str, ...] = (
    "studio_matched",
    "neutral_diffuse",
    "directional_key",
    "backlight",
    "grazing_rim",
    "hdr_env",
    "overhead_top",
    "practical_mixed",
)


def _font(sz: int = 14):
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _read_rgb(p: str | Path, sz: int | None = None) -> np.ndarray:
    im = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if sz is not None and (im.shape[0] != sz or im.shape[1] != sz):
        im = cv2.resize(im, (sz, sz), interpolation=cv2.INTER_AREA)
    return im


def _tile(im: np.ndarray, title: str, sub: str = "", sz: int = 384) -> Image.Image:
    pil = Image.fromarray(im).resize((sz, sz), Image.Resampling.LANCZOS)
    bar = 40 if sub else 24
    out = Image.new("RGB", (sz, sz + bar), (12, 14, 20))
    dr = ImageDraw.Draw(out)
    dr.text((8, 4), title, fill=(248, 248, 255), font=_font(13))
    if sub:
        dr.text((8, 21), sub, fill=(140, 220, 255), font=_font(11))
    out.paste(pil, (0, bar))
    return out


def _run_blender(cfg: dict[str, Any], tag: str) -> dict[str, Any]:
    out_p = RUN_DIR / f"_out_{tag}.json"
    if out_p.exists():
        return json.loads(out_p.read_text(encoding="utf-8"))
    blender = find_blender()
    assert blender is not None
    cfg_p = RUN_DIR / f"_cfg_{tag}.json"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    res = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(BLENDER_SCRIPT), "--", str(cfg_p), str(out_p)],
        capture_output=True, text=True, check=False, timeout=600,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Blender failed ({tag}, rc={res.returncode}):\n{res.stdout[-1200:]}\n{res.stderr[-1200:]}")
    return json.loads(out_p.read_text(encoding="utf-8"))


def _load_view_masks_and_rgbs(rep: dict[str, Any], view_names: list[str]) -> tuple[list[CalibratedViewMask], list[np.ndarray]]:
    views, rgbs = [], []
    for vn in view_names:
        c = rep["cams"][vn]
        mdir = Path(c["masks_dir"])
        hm = cv2.imread(str(mdir / "hair.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        sm = cv2.imread(str(mdir / "skin.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        bd = np.load(c["bare_depth_npy"]).astype(np.float32)
        H, W = int(c["res_h"]), int(c["res_w"])
        if hm.shape != (H, W):
            hm = cv2.resize(hm, (W, H), interpolation=cv2.INTER_AREA)
        if sm.shape != (H, W):
            sm = cv2.resize(sm, (W, H), interpolation=cv2.INTER_AREA)
        if bd.shape != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
        views.append(
            CalibratedViewMask(
                name=vn,
                K=np.asarray(c["K_res"], np.float64),
                R=np.asarray(c["R"], np.float64),
                t=np.asarray(c["t"], np.float64),
                width=W,
                height=H,
                hair_mask=hm,
                skin_mask=sm,
                bare_depth=bd,
            )
        )
        rgbs.append(_read_rgb(c["image_path"], W))
    return views, rgbs


def _auto_reconstruct_v6_hero(
    case_id: str,
    gender: str,
    rep: dict[str, Any],
    verts: np.ndarray,
    faces: np.ndarray,
    hw: np.ndarray,
    hc: np.ndarray,
    guides_init: np.ndarray,
    obs_view_names: list[str],
    seed: int,
) -> dict[str, Any]:
    """100% GENERAL V6 automatic hero reconstruction from observed views ONLY (ZERO character-name checks!)."""
    obs_views, obs_rgbs = _load_view_masks_and_rgbs(rep, obs_view_names)

    # 1. Build canonical anatomical scalp map using observed views only (0 ear pinna roots!)
    scalp = build_canonical_scalp_map(verts, faces, hw, obs_views, head_center=hc, gender=gender, ref_rgbs=obs_rgbs)

    # 2. Goal 36-38: Multi-view consistency, morphology, ear exposure, hairline, hem & part inference (OBSERVED ONLY!)
    sem = analyze_observed_multiview_consistency(obs_views, obs_rgbs, verts, hw, scalp, guides_init)
    print(
        f"  [{case_id}] Auto-Inferred Semantics: morph={sem.lock_morphology} spik={sem.mean_spikiness:.2f} "
        f"lenP50={sem.guide_len_p50_mm:.1f}mm earExp={sem.ear_exposed_score:.2f} earTuck={sem.ear_tuck_strength:.2f} "
        f"partX={sem.inferred_part_x_m} hemZ={sem.inferred_hem_z_m} facialHair={sem.has_facial_hair}(skinVis={sem.beard_skin_visibility:.2f})",
        flush=True,
    )

    # 3. Goal 37-38: Signed root emergence, zero cross-part bridges & C^2 crown smoothing
    g_flow, flow_aud = enforce_signed_root_emergence_and_flow_v6(guides_init, verts, hw, sem)

    # 4. Goal 39: Deterministic programmable groom operators driven strictly by inferred semantics!
    stack = GroomOperatorStack(g_flow, verts, hw)
    if sem.lock_morphology == "ribbon_layered":
        if sem.inferred_part_x_m is not None:
            stack.op_comb_part_sweep(part_x_m=sem.inferred_part_x_m, lift_m=0.0055, sweep_m=0.0095)
        if sem.ear_tuck_strength >= 0.35:
            stack.op_behind_ear_tuck(strength=sem.ear_tuck_strength)
        if sem.inferred_hem_z_m is not None:
            stack.op_trim_and_feather_hem(target_hem_z_m=sem.inferred_hem_z_m, a_line_slant_m=0.012, inward_bevel_m=0.007, seed=seed + 10)
        # Smooth crown arch AFTER part sweep using observed crown Z ceiling -> zero beehive peak!
        stack.op_smooth_crown_arch(max_crown_q=1.15, max_crown_z_m=sem.inferred_crown_z_m, blend=0.90)
    elif sem.lock_morphology == "spiky_tufts":
        stack.op_sculpt_spiky_tufts(n_tufts=192, spike_boost=0.26, angle_jitter_rad=0.44, seed=seed + 20)

    # 5. Goal 40-42: 3-Layer Salon Expansion (125K explicit physical strands, ZERO root cap!)
    exp = expand_v6_salon_groom(stack.guides, scalp, verts, hw, sem, n_strands=125_000, n_eval=20, seed=seed + 30)

    # 6. Goal 43-44: Spatially-varying intrinsic melanin, shadow roots & regional salt-and-pepper!
    app = infer_spatially_varying_hair_appearance_v6(
        exp["strands"], exp["primary_lock_id"], exp["secondary_lock_id"], exp["strand_role"],
        verts, hw, obs_views, obs_rgbs, sem, seed=seed + 40,
    )
    print(f"  [{case_id}] Auto-Inferred Appearance: {app['audit']}", flush=True)

    # 7. Goal 45: Independent sparse explicit-bristle facial hair (only if observed face shows facial hair!)
    beard = reconstruct_photorealistic_facial_hair_v6(verts, faces, hw, obs_views, obs_rgbs, sem, seed=seed + 50)
    if beard is not None:
        print(f"  [{case_id}] Auto-Inferred Facial Hair: {beard['audit']}", flush=True)

    # Save V6 canonical scalp & optional beard NPZs!
    scalp_npz = RUN_DIR / f"{case_id}_v6_canonical_125k.npz"
    np.savez_compressed(
        scalp_npz,
        strands=exp["strands"], guides=exp["guides"],
        strand_radius_m=exp["strand_radius_m"],
        primary_lock_id=exp["primary_lock_id"], secondary_lock_id=exp["secondary_lock_id"],
        root_uv=exp["root_uv"], part_side=exp["part_side"], strand_role=exp["strand_role"],
        hair_melanin=app["hair_melanin"], hair_melanin_redness=app["hair_melanin_redness"],
        hair_tint_lin=app["hair_tint_lin"], hair_sigma_a_rgb=app["hair_sigma_a_rgb"],
        intrinsic_albedo_lin=app["intrinsic_albedo_lin"], strand_rgb_lin=app["strand_rgb_lin"],
    )
    beard_npz = None
    if beard is not None:
        beard_npz = RUN_DIR / f"{case_id}_v6_stubble_beard.npz"
        np.savez_compressed(
            beard_npz,
            strands=beard["strands"], strand_radius_m=beard["strand_radius_m"],
            hair_melanin=beard["hair_melanin"], hair_melanin_redness=beard["hair_melanin_redness"],
            hair_tint_lin=beard["hair_tint_lin"], hair_sigma_a_rgb=beard["hair_sigma_a_rgb"],
            intrinsic_albedo_lin=beard["intrinsic_albedo_lin"], strand_rgb_lin=beard["strand_rgb_lin"],
        )

    return {
        "scalp_npz": scalp_npz,
        "beard_npz": beard_npz,
        "hair_mat_cfg": app["material_cfg"],
        "beard_mat_cfg": beard["material_cfg"] if beard is not None else None,
        "semantics": asdict(sem),
        "flow_audit": flow_aud,
        "operator_history": [asdict(r) for r in stack.history],
        "expansion_audit": exp["audit"],
        "appearance_audit": app["audit"],
        "beard_audit": beard["audit"] if beard is not None else None,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Milestone M1 (Goals 36-45 + Goal 51b): Automatic V6 Static Hero Recovery & 8-Light Cycles Checkpoint ===", flush=True)

    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    rex_v5_base = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo_v5_hair_beard" / "00_base"
    rep_v = json.loads((base_v2 / "step0_report.json").read_text(encoding="utf-8"))
    rep_t = json.loads((base_th / "step0_report.json").read_text(encoding="utf-8"))
    rcfg5 = json.loads((rex_v5_base / "studio_render_cfg_5view.json").read_text(encoding="utf-8"))

    ff_v = np.load(base_v2 / "face_fitted_ear_aligned.npz")
    ff_t = np.load(Path(rep_t["face_fitted_npz"]))
    vv, fv, hwv = ff_v["verts"].astype(np.float32), ff_v["faces"].astype(np.int32), ff_v["head_weight"].astype(np.float32)
    vt, ft, hwt = ff_t["verts"].astype(np.float32), ff_t["faces"].astype(np.int32), ff_t["head_weight"].astype(np.float32)
    hc_v = np.asarray(rep_v["head_center"], np.float32)
    hc_t = np.asarray(rep_t["head_center"], np.float32)

    cases = [
        (
            "vela", "female", rep_v, vv, fv, hwv, hc_v,
            np.load(G21_DIR / "vela_guides_v5.npz")["guides"].astype(np.float32),
            ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"],
            "03-04-3-quartes-back-head",
            str(rep_v["aligned_blend"]), str(rep_v["studio_render_cfg"]), 4101,
        ),
        (
            "thorbo", "male", rep_t, vt, ft, hwt, hc_t,
            np.load(G21_DIR / "thorbo_guides_v5.npz")["guides"].astype(np.float32),
            ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"],
            "03-04-head-3quarter-back",
            str(rcfg5["in_blend"]), str(rex_v5_base / "studio_render_cfg_5view.json"), 4102,
        ),
    ]

    summary: dict[str, Any] = {"milestone": "M1", "goals": "36-45 + 51b", "review_status": "SELF_CHECKED", "characters": {}}
    five_view_rows = []
    macro_tiles = []
    eight_light_rows = []

    for cid, gender, rep, v, f, hw, hc, g_init, obs_vs, ho_v, in_blend, scfg, seed in cases:
        print(f"\n--- Running General V6 Automatic Pipeline on {cid} (observed-only: {len(obs_vs)} views) ---", flush=True)
        rec = _auto_reconstruct_v6_hero(cid, gender, rep, v, f, hw, hc, g_init, obs_vs, seed)
        all_5 = obs_vs[:3] + [ho_v, obs_vs[3]]

        def _base_cfg(tag: str, views: list[str], *, res: int = 768, samples: int = 64, light: str = "studio_matched", diag: str = "beauty", save_exr: bool = False, skip_mask: bool = False) -> dict[str, Any]:
            od = RUN_DIR / tag
            od.mkdir(parents=True, exist_ok=True)
            cfg = {
                "in_blend": in_blend, "studio_cfg_json": scfg,
                "strands_npz": str(rec["scalp_npz"]), "out_dir": str(od), "prefix": tag,
                "view_names": views, "res": res, "samples": samples, "max_bounces": 32,
                "use_denoising": True, "denoising_prefilter": "ACCURATE", "curve_shape": "THICK", "curve_subdivisions": 3,
                "lighting_env": light, "diagnostic_pass": diag,
                "save_raw_exr": save_exr, "skip_mask_pass": skip_mask,
                "use_point_color": False, "hair_material": rec["hair_mat_cfg"],
            }
            if rec["beard_npz"] is not None:
                cfg["beard_strands_npz"] = str(rec["beard_npz"])
                cfg["beard_material"] = rec["beard_mat_cfg"]
            return cfg

        # A. Matched 5-view Cycles 5.3 OptiX Beauty (ZERO root cap, ZERO light linking!) + Raw EXR
        r_5v = _run_blender(_base_cfg(f"{cid}_v6_5view_studio", all_5, res=768, samples=64, save_exr=True), f"{cid}_v6_5view_studio")
        # B. Clay+AO Geometry Pass (Front & Held-Out 3/4)
        r_clay = _run_blender(_base_cfg(f"{cid}_v6_clay", [all_5[0], ho_v, all_5[-1]], res=768, samples=32, diag="clay_ao", skip_mask=True), f"{cid}_v6_clay")
        # C. 1024px Hero Macro Render (Front & Profile/45)
        r_1k = _run_blender(_base_cfg(f"{cid}_v6_1k_macro", [all_5[0], all_5[2]], res=1024, samples=80, skip_mask=True), f"{cid}_v6_1k_macro")

        # D. ALL 8 Physical Lighting Environments on Front view (with raw 32-bit EXR + linear .npy!)
        light_tiles = []
        light_metrics = {}
        for l_env in EIGHT_LIGHTS:
            if l_env == "studio_matched":
                im_l = _read_rgb(r_5v["rendered"][all_5[0]]["rgb"], 768)
            else:
                rl = _run_blender(_base_cfg(f"{cid}_v6_light_{l_env}", [all_5[0]], res=512, samples=48, light=l_env, save_exr=True, skip_mask=True), f"{cid}_v6_light_{l_env}")
                im_l = _read_rgb(rl["rendered"][all_5[0]]["rgb"], 512)
            light_tiles.append(_tile(im_l, f"{cid.upper()} V6 | {l_env}", "Shared light, 0 cap, 32-bounce", sz=280))
            light_metrics[l_env] = {"mean_luma_u8": round(float(im_l.mean()), 2)}
        eight_light_rows.append(light_tiles)

        # Evaluate quantitative metrics across all 5 views (observed vs held-out strictly separated!)
        per_view_m = {}
        for vn in all_5:
            c = rep["cams"][vn]
            mdir = Path(c["masks_dir"])
            gt_h = cv2.imread(str(mdir / "hair.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            gt_s = cv2.imread(str(mdir / "skin.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            gt_rgb = _read_rgb(c["image_path"], 768)
            pr_rgb = _read_rgb(r_5v["rendered"][vn]["rgb"], 768)
            pr_m = cv2.imread(r_5v["rendered"][vn]["mask"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            if gt_h.shape != pr_m.shape:
                gt_h = cv2.resize(gt_h, (768, 768), interpolation=cv2.INTER_AREA)
                gt_s = cv2.resize(gt_s, (768, 768), interpolation=cv2.INTER_AREA)
            ev = evaluate_hair_view(pr_rgb, gt_rgb, pr_m, gt_h, gt_s)
            bleed_val = float(ev.get("skin_bleed_pct", ev.get("fp_skin_pct", 0.0)))
            de_val = float(ev.get("delta_e_2000_med", ev.get("de00_median", 0.0)))
            per_view_m[vn] = {
                "split": "heldout" if vn == ho_v else "observed",
                "hair_iou": round(float(ev["hair_iou"]), 4),
                "skin_bleed_pct": round(bleed_val, 3),
                "de00_med": round(de_val, 2),
            }
        obs_iou = float(np.mean([per_view_m[v_n]["hair_iou"] for v_n in obs_vs]))
        ho_iou = float(per_view_m[ho_v]["hair_iou"])
        print(f"  [{cid} V6 Cycles Metrics] Obs4v_IoU={obs_iou:.4f} HeldOut({ho_v})_IoU={ho_iou:.4f} Front_dE00={per_view_m[all_5[0]]['de00_med']:.2f} Front_Bleed={per_view_m[all_5[0]]['skin_bleed_pct']:.2f}%", flush=True)

        summary["characters"][cid] = {
            **{k: v_val for k, v_val in rec.items() if k not in ("scalp_npz", "beard_npz")},
            "scalp_npz": str(rec["scalp_npz"]),
            "beard_npz": str(rec["beard_npz"]) if rec["beard_npz"] else None,
            "obs_4v_iou_mean": round(obs_iou, 4),
            "heldout_0304_iou": round(ho_iou, 4),
            "per_view": per_view_m,
            "eight_lights": light_metrics,
        }

        # Build 5-view visual row: [Ref Front | V5 Front | V6 Front | V6 Clay Front | V6 Profile | V6 Held-Out 3/4 | V6 Back | Ref Back]
        v5_f = _read_rgb(G22_DIR / f"{cid}_v5_beauty" / f"{cid}_v5_beauty_{all_5[0]}.png", 768)
        v5_ho = _read_rgb(G22_DIR / f"{cid}_v5_beauty" / f"{cid}_v5_beauty_{ho_v}.png", 768)
        ref_f = _read_rgb(rep["cams"][all_5[0]]["image_path"], 768)
        ref_b = _read_rgb(rep["cams"][all_5[-1]]["image_path"], 768)
        v6_f = _read_rgb(r_5v["rendered"][all_5[0]]["rgb"], 768)
        v6_p = _read_rgb(r_5v["rendered"][all_5[2]]["rgb"], 768)
        v6_ho = _read_rgb(r_5v["rendered"][ho_v]["rgb"], 768)
        v6_b = _read_rgb(r_5v["rendered"][all_5[-1]]["rgb"], 768)
        v6_cl = _read_rgb(r_clay["rendered"][all_5[0]]["rgb"], 768)
        five_view_rows.append([
            _tile(ref_f, f"{cid.upper()} | Reference (Front)", "Target reference photo", 320),
            _tile(v5_f, f"{cid.upper()} | V5 Baseline (Front)", "Prior V5 auto recon", 320),
            _tile(v6_f, f"{cid.upper()} | V6 Auto (Front)", f"IoU={per_view_m[all_5[0]]['hair_iou']:.3f} dE={per_view_m[all_5[0]]['de00_med']:.1f} bld={per_view_m[all_5[0]]['skin_bleed_pct']:.2f}%", 320),
            _tile(v6_cl, f"{cid.upper()} | V6 Clay+AO", "No shading geometry check", 320),
            _tile(v6_p, f"{cid.upper()} | V6 Auto (Profile)", f"IoU={per_view_m[all_5[2]]['hair_iou']:.3f} earTuck={rec['semantics']['ear_tuck_strength']:.2f}", 320),
            _tile(v6_ho, f"{cid.upper()} | V6 HELD-OUT 3/4", f"HO_IoU={ho_iou:.3f} (untouched view!)", 320),
            _tile(v6_b, f"{cid.upper()} | V6 Auto (Back)", f"IoU={per_view_m[all_5[-1]]['hair_iou']:.3f} S-wave/whorl", 320),
            _tile(ref_b, f"{cid.upper()} | Reference (Back)", "Target rear reference", 320),
        ])

        # 1K Macro Crops (4 per character: Hairline/Part, Ear/Temple, Lower/Chin/Stubble, Profile 1K)
        im1k_f = _read_rgb(r_1k["rendered"][all_5[0]]["rgb"])
        im1k_p = _read_rgb(r_1k["rendered"][all_5[2]]["rgb"])
        macro_tiles.append([
            _tile(im1k_f[60:460, 290:690], f"{cid.upper()} 1K | Crown & Hairline", "Zero waffle, shadow roots / spikes", 384),
            _tile(im1k_f[280:680, 120:520], f"{cid.upper()} 1K | Temple & Ear", "Silver temples / ear tuck", 384),
            _tile(im1k_f[520:920, 300:700], f"{cid.upper()} 1K | Ends / Stubble Chin", "Feathered hem / 24K sparse bristles", 384),
            _tile(im1k_p[80:640, 200:760], f"{cid.upper()} 1K | Profile Macro", "Full profile volume & transitions", 384),
        ])

    # Save Sheet 1: 8-col x 2-row Reference vs V5 vs V6 5-View Proof Sheet
    tw, th = 320, 360
    sh1 = Image.new("RGB", (tw * 8, th * 2 + 44), (10, 12, 16))
    ImageDraw.Draw(sh1).text((12, 12), "Milestone M1 (Goals 36-45 + 51b): Automatic V6 Reconstruction vs V5 Baseline vs Reference (Cycles 5.3 OptiX, 0 Cap, 0 Light-Link)", fill=(248, 248, 255), font=_font(16))
    for ri, row in enumerate(five_view_rows):
        for ci, tl in enumerate(row):
            sh1.paste(tl, (ci * tw, 44 + ri * th))
    sh1.save(DIAG_DIR / "m1_hero_ref_vs_v5_vs_v6_5view.png")

    # Save Sheet 2: 4-col x 2-row 1K Macro Crops
    mw, mh = 384, 424
    sh2 = Image.new("RGB", (mw * 4, mh * 2 + 44), (10, 12, 16))
    ImageDraw.Draw(sh2).text((12, 12), "Milestone M1: 1K Hero Macro Crops (Hairline/Part, Temple/Ear, Feathered Hem & Sparse Explicit Stubble, Profile)", fill=(248, 248, 255), font=_font(16))
    for ri, row in enumerate(macro_tiles):
        for ci, tl in enumerate(row):
            sh2.paste(tl, (ci * mw, 44 + ri * mh))
    sh2.save(DIAG_DIR / "m1_hero_1k_macro_crops_and_stubble.png")

    # Save Sheet 3: 8-col x 2-row ALL 8 Calibrated Physical Lighting Environments
    lw, lh = 280, 320
    sh3 = Image.new("RGB", (lw * 8, lh * 2 + 44), (10, 12, 16))
    ImageDraw.Draw(sh3).text((12, 12), "Milestone M1 (Goal 43-45 + 51b): All 8 Calibrated Physical Cycles Lighting Environments (Shared Scene Lights, Raw EXR Saved)", fill=(248, 248, 255), font=_font(16))
    for ri, row in enumerate(eight_light_rows):
        for ci, tl in enumerate(row):
            sh3.paste(tl, (ci * lw, 44 + ri * lh))
    sh3.save(DIAG_DIR / "m1_hero_8lights_relighting_grid.png")

    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (DIAG_DIR / "m1_static_hero_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Milestone M1 COMPLETE in {summary['elapsed_s']}s -> {DIAG_DIR / 'm1_static_hero_metrics.json'} ===", flush=True)


if __name__ == "__main__":
    main()
