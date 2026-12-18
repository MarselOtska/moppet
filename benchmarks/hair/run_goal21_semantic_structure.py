"""Goal 21 (P0) — Semantic Hairstyle Structure, Part-Separated Signed Flow & Multi-View Ambiguity Verification.

Runs controlled A/B comparison (Baseline v4.2 vs Goal 21 Semantic Structure + Part-Separated Signed Flow +
Crown Arch Envelope + Multi-View Consistency Weighting) on BOTH Vela Marr and Rex Thorbo:
  1. Infers complete reusable `HairstyleDefinition` (part/whorl graph, 6 anatomical zones, hairline curve,
     regional root lift, length & density maps with rear-occiput floor, contradiction & uncertainty map).
  2. Saves semantic UV & 3D projection overlays (`goal21_semantic_overlays.png`) + contradiction telemetry.
  3. Re-traces & sculpts 2,048 canonical guides with HARD ZERO cross-part coupling + smooth crown-arch envelope +
     multi-view consistency weights, rendering paired Cycles Guide-Only (Front, +45, Back, Crown) before vs after
     (`goal21_guide_graph_ab.png`) so crown peak elimination, part separation, and rear-side flow are visually proven!
  4. Saves the reusable `HairstyleDefinition` (.npz) and V5 guides under `benchmarks/hair/runs/goal21_semantics/`
     for direct downstream consumption by Goals 22, 23, and 25–27!
"""
from __future__ import annotations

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
from moppet.hair.hair_engine_v3 import (
    HairEngineV3SculptConfig,
    analyze_hairstyle_geometry,
    build_3d_orientation_field_v3,
    build_multiview_hair_volume_v3,
    extract_dog_gabor_orientation,
    sculpt_guides_differentiable_v3,
    trace_guides_from_strand_field_v3,
)
from moppet.hair.hairstyle_semantics import (
    enforce_part_separated_signed_flow_v5,
    infer_hairstyle_definition_v5,
)

REF_MOPPET = REPO_ROOT.parent / "moppet"
V42_GROOMS = REPO_ROOT / "benchmarks" / "hair" / "runs" / "track1_v42" / "grooms"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal21_semantics"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal21"
BLENDER_HAIR_SCRIPT = REPO_ROOT / "blender" / "render_studio_hair_cycles.py"


def _label(im: np.ndarray, txt: str, col=(255, 255, 195)) -> np.ndarray:
    t = im.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 24), (16, 20, 26), -1)
    cv2.putText(t, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return t


def _read_rgb(p: str | Path, sz: int | None = None) -> np.ndarray:
    im = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if sz is not None and (im.shape[0] != sz or im.shape[1] != sz):
        im = cv2.resize(im, (sz, sz), interpolation=cv2.INTER_AREA)
    return im


def _colorize_zones(z_uv: np.ndarray) -> np.ndarray:
    pal = np.array([
        [250, 95, 95],   # 0 hairline_front
        [245, 210, 70],  # 1 crown
        [80, 210, 120],  # 2 left_temple
        [75, 195, 235],  # 3 right_temple
        [155, 115, 240], # 4 side_panels
        [215, 130, 75],  # 5 occiput_nape
    ], dtype=np.uint8)
    return pal[np.clip(z_uv, 0, 5)]


def _run_blender_guides(
    in_blend: str, studio_cfg: str, guides_npz: Path, out_dir: Path, prefix: str, vnames: list[str]
) -> dict[str, Any]:
    blender = find_blender()
    assert blender is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "in_blend": in_blend, "studio_cfg_json": studio_cfg,
        "strands_npz": str(guides_npz), "root_cap_npz": None,
        "hair_material": {"model": "CHIANG", "parametrization": "COLOR"},
        "out_dir": str(out_dir), "prefix": prefix,
        "res": 512, "samples": 24, "max_bounces": 8, "use_denoising": True,
        "diagnostic_pass": "guide_only", "lighting_env": "studio_matched", "neutral_studio_lights": True,
        "view_names": vnames, "skip_mask_pass": True,
    }
    cp = out_dir / f"{prefix}_cfg.json"; op = out_dir / f"{prefix}_out.json"
    cp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    res = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(BLENDER_HAIR_SCRIPT), "--", str(cp), str(op)],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Blender failed:\n{res.stdout[-1000:]}\n{res.stderr[-1000:]}")
    return json.loads(op.read_text(encoding="utf-8"))


def _guide_metrics(ctrl: np.ndarray, roots: np.ndarray, hdef, hc: np.ndarray) -> dict[str, Any]:
    """Measure part-side separation, crown arch excess (mm), and smooth curvature on 2,048 sculpted guides."""
    # 1. Crown peak excess above smooth crown arch envelope (mm)
    rel = ctrl[:, 1:, :] - hc.reshape(1, 1, 3)
    z_w = ctrl[:, 1:, 2]
    in_c = (z_w >= hdef.crown_arch_z_band_m[0]) & (z_w <= hdef.crown_arch_z_band_m[1])
    if np.any(in_c):
        az = np.mod(np.arctan2(rel[..., 0], -rel[..., 1]), 2.0 * np.pi)
        idx = np.clip((az / (2.0 * np.pi) * len(hdef.crown_arch_max_rad_m)).astype(int), 0, len(hdef.crown_arch_max_rad_m) - 1)
        r_max = hdef.crown_arch_max_rad_m[idx]
        r_cur = np.linalg.norm(rel, axis=-1)
        exc_mm = np.maximum(r_cur - r_max, 0.0)[in_c] * 1000.0
        crown_p98_mm = float(np.percentile(exc_mm, 98.0))
        crown_max_mm = float(exc_mm.max())
    else:
        crown_p98_mm = crown_max_mm = 0.0

    # 2. Cross-part bridging count (guides whose mid/tip crosses > 6 mm across the part line into opposite hemisphere!)
    cross_part_n = 0
    if hdef.has_part and len(hdef.part_curve_world) >= 2:
        ord_p = np.argsort(hdef.part_curve_world[:, 1])
        px_r = np.interp(roots[:, 1], hdef.part_curve_world[ord_p, 1], hdef.part_curve_world[ord_p, 0])
        side_r = np.sign(roots[:, 0] - px_r)
        # Check crown guides within 3.5 cm of part line
        near_p = (np.abs(roots[:, 0] - px_r) < 0.035) & (roots[:, 2] > hc[2] + 0.04) & (roots[:, 1] < hc[1] + 0.04)
        mid_x = ctrl[near_p, 3, 0]
        mid_y = ctrl[near_p, 3, 1]
        px_m = np.interp(mid_y, hdef.part_curve_world[ord_p, 1], hdef.part_curve_world[ord_p, 0])
        crossed = ((mid_x - px_m) * side_r[near_p]) < -0.006
        cross_part_n = int(crossed.sum())

    # 3. Guide launch-direction smoothness / sharp kink count (> 65 deg bend between consecutive control segments)
    seg = ctrl[:, 1:, :] - ctrl[:, :-1, :]
    seg /= np.maximum(np.linalg.norm(seg, axis=-1, keepdims=True), 1e-6)
    cos_b = np.sum(seg[:, :-1, :] * seg[:, 1:, :], axis=-1)
    kinks = int((cos_b < 0.42).sum())
    return {
        "crown_peak_p98_mm": round(crown_p98_mm, 2),
        "crown_peak_max_mm": round(crown_max_mm, 2),
        "cross_part_bridging_guides": cross_part_n,
        "sharp_guide_kinks": kinks,
    }


def main() -> None:
    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Goal 21 (P0): Semantic Hairstyle Structure, Signed Flow & Multi-View Ambiguity (device={dev}) ===", flush=True)

    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    rex_v5_base = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo_v5_hair_beard" / "00_base"
    rcfg5 = json.loads((rex_v5_base / "studio_render_cfg_5view.json").read_text(encoding="utf-8"))

    specs = [
        ("vela", "female", base_v2, base_v2 / "face_fitted_ear_aligned.npz", None,
         ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"],
         "03-04-3-quartes-back-head", V42_GROOMS / "vela_canonical_v42_clean_125k.npz"),
        ("thorbo", "male", base_th, None, str(rcfg5["in_blend"]),
         ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"],
         "03-04-head-3quarter-back", V42_GROOMS / "thorbo_canonical_v42_125k.npz"),
    ]

    sem_rows, guide_ab_rows = [], []
    metrics_out: dict[str, Any] = {"goal": "21", "characters": {}}

    for cname, gender, bdir, ff_ov, blend_ov, tr_names, dv_name, base_npz in specs:
        rep0 = json.loads((bdir / "step0_report.json").read_text(encoding="utf-8"))
        ff = np.load(ff_ov if ff_ov is not None else Path(rep0["face_fitted_npz"]))
        verts, faces, hw = ff["verts"].astype(np.float32), ff["faces"].astype(np.int32), ff["head_weight"].astype(np.float32)
        hc = np.asarray(rep0["head_center"], dtype=np.float32)
        in_blend = blend_ov if blend_ov is not None else str(rep0["aligned_blend"])
        studio_cfg = str(rep0["studio_render_cfg"])

        tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf = [], [], [], [], []
        for vn in tr_names:
            cd = rep0["cams"][vn]
            W, H = int(cd["res_w"]), int(cd["res_h"])
            hm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "hair.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            sm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "skin.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
            if bd.shape[:2] != (H, W):
                bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
            ref_rgb = _read_rgb(cd["image_path"], sz=W)
            bare_rgb = _read_rgb(cd["bare_png"], sz=W)
            tr_vws.append(CalibratedViewMask(vn, np.asarray(cd["K_res"], np.float64), np.asarray(cd["R"], np.float64), np.asarray(cd["t"], np.float64), W, H, hm, sm, bare_depth=bd))
            tr_refs.append(ref_rgb); tr_bares.append(bare_rgb)
            gx, gc_f = extract_dog_gabor_orientation(ref_rgb, hm, mode="v4_specular_robust")
            tr_gxy.append(gx); tr_gcf.append(gc_f)

        print(f"\n[{cname}] Inferring V5 HairstyleDefinition + Part-Separated Signed Flow...", flush=True)
        scalp = build_canonical_scalp_map(verts, faces, hw, views=tr_vws, head_center=hc, uv_resolution=256, symmetry=True, gender=gender, ref_rgbs=tr_refs)
        vol, body_sdf, ear_pts = build_multiview_hair_volume_v3(tr_vws, verts, faces, scalp, grid_res=128, far_air_dilate_px=38, volume_mode="v4_soft")
        style = analyze_hairstyle_geometry(vol, scalp, tr_vws, tr_refs, tr_gxy, tr_gcf, verts)
        hdef = infer_hairstyle_definition_v5(vol, scalp, style, tr_vws, tr_refs, verts, uv_res=64)
        hdef_p = RUN_DIR / f"{cname}_hairstyle_def_v5.npz"
        hdef.save(hdef_p)

        # Apply regional density floor from HairstyleDefinition back to scalp vertices so rear-occiput never thins out!
        suv = scalp.scalp_uv.astype(np.float32)
        U = hdef.regional_density_uv.shape[0]
        ux = np.clip(np.rint(suv[:, 0] * (U - 1)).astype(int), 0, U - 1)
        uy = np.clip(np.rint(suv[:, 1] * (U - 1)).astype(int), 0, U - 1)
        scalp.scalp_density = np.maximum(scalp.scalp_density, hdef.regional_density_uv[uy, ux] * 0.85).astype(np.float32)

        ori_raw, cf_raw = build_3d_orientation_field_v3(vol, scalp, tr_vws, tr_gxy, tr_gcf, style, field_res=72, diffuse_iters=8, device=dev, field_mode="v4_anisotropic")
        ori_v5, cf_v5, flow_stats = enforce_part_separated_signed_flow_v5(ori_raw, cf_raw, vol, scalp, hdef)

        ctrl_i, g_r, g_n, g_u, _ = trace_guides_from_strand_field_v3(scalp, vol, body_sdf, ori_v5, cf_v5, style, ear_pts, n_guides=2048, n_ctrl=8, n_eval=24, seed=2026)
        sc_cfg = HairEngineV3SculptConfig(
            n_ctrl=8, n_eval=24, render_res=512, n_iters=220, lr=0.0024,
            root_radius_m=0.00145, tip_radius_m=0.00082, uv_pos_laplacian_w=460.0, uv_tan_smooth_w=1.85,
        )
        ctrl_v5, sc_meta = sculpt_guides_differentiable_v3(
            ctrl_i, g_r, g_u, vol, body_sdf, tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf, ear_pts, style,
            cfg=sc_cfg, device=dev, hairstyle_def=hdef,
        )

        # Save V5 guides + semantic fields for Goal 22!
        g_v5_npz = RUN_DIR / f"{cname}_guides_v5.npz"
        np.savez_compressed(
            g_v5_npz,
            guides=ctrl_v5.astype(np.float32), strands=ctrl_v5.astype(np.float32),
            guide_roots=g_r.astype(np.float32), guide_normals=g_n.astype(np.float32), guide_uv=g_u.astype(np.float32),
        )

        # Compare Baseline v4.2 guides vs Goal 21 V5 guides quantitatively!
        base_d = np.load(base_npz)
        m_base = _guide_metrics(base_d["guides"].astype(np.float32), base_d["guide_roots"].astype(np.float32), hdef, hc)
        m_v5 = _guide_metrics(ctrl_v5.astype(np.float32), g_r.astype(np.float32), hdef, hc)
        print(f"  [{cname}] Contradiction={hdef.multiview_consistency['contradiction_score']:.3f} (F/B ratio={hdef.multiview_consistency['front_vs_back_width_ratio']:.2f}) | Flow={flow_stats}", flush=True)
        print(f"  [{cname}] Guides Base -> V5: CrownP98={m_base['crown_peak_p98_mm']}->{m_v5['crown_peak_p98_mm']}mm | CrossPart={m_base['cross_part_bridging_guides']}->{m_v5['cross_part_bridging_guides']} | Kinks={m_base['sharp_guide_kinks']}->{m_v5['sharp_guide_kinks']} | TrainIoU={sc_meta['best_mean_iou']:.3f}", flush=True)

        # Render semantic overlay tiles (Front ref + projected part/hairline/hem + UV zones + UV density + UV uncertainty!)
        fr_ov = tr_refs[0].copy()
        vw0 = tr_vws[0]
        if len(hdef.hairline_curve_world) >= 4:
            uh, vh, zh = project_points_opencv(hdef.hairline_curve_world.astype(np.float64), vw0.K, vw0.R, vw0.t)
            pts_hl = np.stack([uh, vh], axis=-1)[zh > 0.1]
            for x0, y0 in pts_hl:
                cv2.circle(fr_ov, (int(round(x0)), int(round(y0))), 3, (255, 80, 80), -1)
        if hdef.has_part and len(hdef.part_curve_world) >= 2:
            up, vp, zp = project_points_opencv(hdef.part_curve_world.astype(np.float64), vw0.K, vw0.R, vw0.t)
            pts_p = np.rint(np.stack([up, vp], axis=-1)[zp > 0.1]).astype(np.int32)
            if len(pts_p) >= 2:
                cv2.polylines(fr_ov, [pts_p], False, (40, 255, 255), 3, cv2.LINE_AA)
        if len(hdef.hem_profile_world) >= 4:
            uhe, vhe, zhe = project_points_opencv(hdef.hem_profile_world.astype(np.float64), vw0.K, vw0.R, vw0.t)
            for x0, y0 in np.stack([uhe, vhe], axis=-1)[zhe > 0.1]:
                cv2.circle(fr_ov, (int(round(x0)), int(round(y0))), 3, (80, 255, 110), -1)

        z_im = cv2.resize(_colorize_zones(hdef.anatomical_zone_uv), (256, 256), interpolation=cv2.INTER_NEAREST)
        p_im = cv2.resize(cv2.cvtColor(cv2.applyColorMap(((hdef.part_side_sign_uv * 0.5 + 0.5) * 255).astype(np.uint8), cv2.COLORMAP_COOL), cv2.COLOR_BGR2RGB), (256, 256))
        d_im = cv2.resize(cv2.cvtColor(cv2.applyColorMap((hdef.regional_density_uv * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB), (256, 256))
        u_im = cv2.resize(cv2.cvtColor(cv2.applyColorMap((hdef.uncertainty_uv * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB), (256, 256))
        sem_rows.append(np.hstack([
            _label(cv2.resize(fr_ov, (256, 256)), f"{cname} Part(cyan)/HL(red)/Hem(grn)"),
            _label(z_im, "6 Anatomical Zones UV"),
            _label(p_im, f"Part Side ({hdef.part_type}, div={flow_stats['part_side_mean_cos']:.2f})"),
            _label(d_im, "Regional Density + Rear Floor"),
            _label(u_im, f"Uncertainty (contra={hdef.multiview_consistency['contradiction_score']:.2f})"),
        ]))

        # Render paired Cycles Guide-Only A/B (Front, 45, Back, Held-out 03-04)!
        v_check = [tr_names[0], tr_names[1], tr_names[3], dv_name]
        rb = _run_blender_guides(in_blend, studio_cfg, base_npz, RUN_DIR / f"{cname}_g_base", f"{cname}_gbase", v_check)
        rv = _run_blender_guides(in_blend, studio_cfg, g_v5_npz, RUN_DIR / f"{cname}_g_v5", f"{cname}_gv5", v_check)
        guide_ab_rows.append(np.hstack([_label(_read_rgb(rb["rendered"][vn]["rgb"], sz=256), f"{cname} Base Guides {vn[:5]}") for vn in v_check]))
        guide_ab_rows.append(np.hstack([_label(_read_rgb(rv["rendered"][vn]["rgb"], sz=256), f"{cname} V5 Sem Guides {vn[:5]}") for vn in v_check]))

        metrics_out["characters"][cname] = {
            "hairstyle_def_meta": hdef.to_metadata_dict(),
            "flow_stats": flow_stats,
            "guides_baseline_v42": m_base,
            "guides_v5_semantic": m_v5,
            "sculpt_best_train_iou": round(float(sc_meta.get("best_mean_iou", 0.0)), 4),
            "sculpt_per_view_iou": {k: round(float(v), 4) for k, v in (sc_meta.get("best_per_view_iou") or sc_meta.get("per_view_iou") or {}).items()},
        }

    Image.fromarray(np.vstack(sem_rows)).save(DIAG_DIR / "goal21_semantic_overlays.png")
    Image.fromarray(np.vstack(guide_ab_rows)).save(DIAG_DIR / "goal21_guide_graph_ab.png")
    metrics_out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (DIAG_DIR / "goal21_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"\n=== Goal 21 COMPLETE in {metrics_out['elapsed_s']}s -> {DIAG_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
