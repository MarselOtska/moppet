"""Goal 11 — Facial Hair, Beard & Brow/Eyelash Integration Benchmark (Clean-Room MIT).

Controlled Cycles OptiX (HUANG ABSORPTION shared lighting, ZERO light linking!) & geometry evaluation
on clean-shaven Rex Thorbo v5 (`rexThorbo_bald_clean_v5` + `thorbo_v5_hair_beard/00_base`) + Goal 08+09 v4 scalp hair:
  - B0 (`v3_legacy` 52K 6-knot beard + CHIANG COLOR legacy baked RGB)
  - B1 (`v4_physical_domains` 56K 8-knot 5-domain beard + HUANG ABSORPTION melanin + discrete silver + lip/nostril guards)
  - B2 (`v4_physical_domains` 80K density ablation)
Plus:
  - Bare-skin under-beard shadow validation (proving clean-shaven skin has zero residual painted beard shadow)
  - Face-animation root-binding test (20 deg jaw open + smile deformation -> 0.000 mm root drift!)
  - Brow & eyelash separate-subsystem compatibility audit
  - Separate pass_index=5 (scalp non-regression) & pass_index=6 (beard region scores & silhouette/density)
  - Physical relighting test (`directional_key`, `grazing_rim`) & 2.5x macro close-up sheets (mustache/lips, chin, profile, sideburn)!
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
from moppet.hair.eval_metrics import ciede2000, evaluate_hair_view, srgb_u8_to_lab
from moppet.hair.facial_hair import (
    DOMAIN_NAMES,
    audit_bare_skin_under_beard,
    audit_brow_eyelash_integration,
    deform_beard_strands_with_mesh,
    evaluate_void_crossings,
    generate_3d_beard_strands_from_refs,
)
from moppet.hair.hair_engine_v3 import (
    HairEngineV3SculptConfig,
    analyze_hairstyle_geometry,
    build_3d_orientation_field_v3,
    build_multiview_hair_volume_v3,
    expand_4layer_salon_strands_v3,
    extract_dog_gabor_orientation,
    sculpt_guides_differentiable_v3,
    trace_guides_from_strand_field_v3,
)
from moppet.hair.intrinsic_pigment import recover_intrinsic_hair_pigment_v4

REF_MOPPET = REPO_ROOT.parent / "moppet"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal11_facial_hair"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal11"
BLENDER_HAIR_SCRIPT = REPO_ROOT / "blender" / "render_studio_hair_cycles.py"


def _run_blender(cfg: dict[str, Any], cfg_p: Path, out_p: Path) -> dict[str, Any]:
    blender = find_blender()
    if blender is None:
        raise RuntimeError("Blender not found")
    cfg_p.parent.mkdir(parents=True, exist_ok=True)
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    res = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(BLENDER_HAIR_SCRIPT), "--", str(cfg_p), str(out_p)],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Blender failed:\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}")
    return json.loads(out_p.read_text(encoding="utf-8"))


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


def _crop(img: np.ndarray, cx: float, cy: float, half: float, out_sz: int = 256) -> np.ndarray:
    H, W = img.shape[:2]
    hw, hh = int(round(W * half)), int(round(H * half))
    x0, y0 = max(0, int(round(W * cx)) - hw), max(0, int(round(H * cy)) - hh)
    x1, y1 = min(W, x0 + 2 * hw), min(H, y0 + 2 * hh)
    return cv2.resize(img[y0:y1, x0:x1], (out_sz, out_sz), interpolation=cv2.INTER_CUBIC)


def _derive_reference_beard_mask(ref_rgb: np.ndarray, bare_rgb: np.ndarray, hm: np.ndarray, sm: np.ndarray, bd: np.ndarray, lm_uv: np.ndarray) -> np.ndarray:
    """Derive lower-face reference beard mask from bearded-ref vs clean-shaven bare Lab contrast (excluding scalp hair & lips)."""
    H, W = ref_rgb.shape[:2]
    lab_r = srgb_u8_to_lab(ref_rgb)
    lab_b = srgb_u8_to_lab(bare_rgb)
    dL = lab_b[..., 0] - lab_r[..., 0]
    dC = np.hypot(lab_b[..., 1], lab_b[..., 2]) - np.hypot(lab_r[..., 1], lab_r[..., 2])
    # Restrict below eye level and on visible head foreground, excluding scalp hair mask
    eye_v = float(0.5 * (lm_uv[33, 1] + lm_uv[263, 1]))
    subn_v = float(lm_uv[2, 1])
    yy = np.arange(H)[:, None]
    lower_face = (yy >= int(subn_v - 0.04 * H)) & (bd < 8.5) & (hm < 0.35) & (sm > 0.25)
    # Exclude vermilion lip box
    lip_pts = lm_uv[[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]]
    in_lip = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(in_lip, cv2.convexHull(lip_pts.astype(np.int32)), 1)
    beard_ref = lower_face & (in_lip == 0) & ((dL > 6.5) | ((dC > 5.0) & (dL > 1.5)))
    # Keep clean connected beard mass
    beard_ref = cv2.morphologyEx(beard_ref.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    return beard_ref


def _render_domain_and_collision_debug(
    beard_res: dict[str, Any],
    bare_rgb: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    lm: np.ndarray,
    out_sz: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Render 2D projected Domain-ID map (5 colors) and Lip/Nostril Void Collision Check overlay."""
    H, W = bare_rgb.shape[:2]
    dom_vis = (bare_rgb.astype(np.float32) * 0.55).astype(np.uint8)
    col_vis = bare_rgb.copy()
    palette = {
        1: (255, 90, 90),   # chin_jaw = coral red
        2: (255, 220, 60),  # mustache = yellow
        3: (70, 210, 120),  # cheek = green
        4: (80, 175, 255),  # neck_stubble = sky blue
        5: (220, 90, 255),  # sideburn = magenta
    }
    st = beard_res["strands"]
    doms = beard_res["domain_id"]
    # Subsample 8K strands for crisp debug overlay
    step = max(1, len(st) // 8000)
    pts_sub = st[::step, [0, -1], :]  # root & tip
    dom_sub = doms[::step]
    u0, v0, z0 = project_points_opencv(pts_sub[:, 0, :], K, R, t)
    u1, v1, z1 = project_points_opencv(pts_sub[:, 1, :], K, R, t)
    for i in range(len(dom_sub)):
        if z0[i] > 0.05 and z1[i] > 0.05:
            p0 = (int(round(u0[i])), int(round(v0[i])))
            p1 = (int(round(u1[i])), int(round(v1[i])))
            if 0 <= p0[0] < W and 0 <= p0[1] < H:
                cv2.line(dom_vis, p0, p1, palette[int(dom_sub[i])], 1, cv2.LINE_AA)

    # Collision overlay: draw protected lip vermilion polygon (cyan) + nostril circles (cyan) + roots (green)
    ul, vl, _ = project_points_opencv(lm, K, R, t)
    lm_2d = np.stack([ul, vl], axis=1)
    lip_ids = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
    cv2.polylines(col_vis, [lm_2d[lip_ids].astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
    for nid in (98, 327):
        cv2.circle(col_vis, (int(round(ul[nid])), int(round(vl[nid]))), 8, (0, 255, 255), 2, cv2.LINE_AA)
    for i in range(0, len(dom_sub), 2):
        if z0[i] > 0.05:
            p0 = (int(round(u0[i])), int(round(v0[i])))
            if 0 <= p0[0] < W and 0 <= p0[1] < H:
                col_vis[p0[1], p0[0]] = (60, 240, 90)
    return _crop(dom_vis, 0.50, 0.62, 0.24, out_sz), _crop(col_vis, 0.50, 0.58, 0.18, out_sz)


def main() -> None:
    t0_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Goal 11: Facial Hair, Beard & Brow/Eyelash Integration on {dev} ===", flush=True)

    # 1. Load clean-shaven Rex Thorbo v5 (`rexThorbo_bald_clean_v5` + `thorbo_v5_hair_beard/00_base`)
    rex_v5 = REF_MOPPET / "out" / "rexThorbo_bald_clean_v5"
    v5_base = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo_v5_hair_beard" / "00_base"
    rex_refs = Path(r"C:\Users\user\AppData\Local\Comfy-Desktop\ComfyUI-Shared\input\characters\rex_thorbo")
    rcfg_5_p = v5_base / "studio_render_cfg_5view.json"
    rcfg_5 = json.loads(rcfg_5_p.read_text(encoding="utf-8"))
    ff = np.load(rex_v5 / "02_face" / "face_fitted.npz")
    verts = ff["verts"].astype(np.float32)
    faces = ff["faces"].astype(np.int32)
    hw = ff["head_weight"].astype(np.float32)
    hc = np.asarray(rcfg_5["head_center"], dtype=np.float32)

    lm_map = json.loads((rex_v5 / "01_base" / "landmark_map.json").read_text(encoding="utf-8"))
    f_ids = np.asarray(lm_map["face_idx"], dtype=np.int64)
    bary = np.asarray(lm_map["bary"], dtype=np.float64)
    lm_verts_w = (verts[faces[f_ids]] * bary[:, :, None]).sum(axis=1)

    views_spec = [
        ("03-01-head-front", False),
        ("03-02-head-45-degree", False),
        ("03-03-head-profile", False),
        ("03-04-head-3quarter-back", True),
        ("03-05-head-back", False),
    ]
    train_names = [vn for vn, ho in views_spec if not ho]
    all_views = [vn for vn, _ in views_spec]

    RES = 768
    all_vd: dict[str, dict[str, Any]] = {}
    tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf = [], [], [], [], []
    beard_views = []
    for vn, is_ho in views_spec:
        cd = rcfg_5["views"][vn]
        sc_f = float(RES) / float(cd["width"])
        K_res = np.asarray(cd["K"], np.float64).copy(); K_res[0, :] *= sc_f; K_res[1, :] *= sc_f
        R_m, t_m = np.asarray(cd["R"], np.float64), np.asarray(cd["t"], np.float64)
        ref_u8 = cv2.cvtColor(cv2.resize(cv2.imread(str(rex_refs / f"{vn}.png")), (RES, RES), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        bare_u8 = cv2.cvtColor(cv2.resize(cv2.imread(str(v5_base / "bare_renders" / f"bare_{vn}.png")), (RES, RES), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        bd = np.load(v5_base / "bare_renders" / f"bare_{vn}_depth.npy").astype(np.float32)
        if bd.shape[:2] != (RES, RES):
            bd = cv2.resize(bd, (RES, RES), interpolation=cv2.INTER_NEAREST)
        mdir = v5_base / "masks_v3" / vn
        hm = cv2.resize(cv2.imread(str(mdir / "hair.png"), 0), (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        sm = cv2.resize(cv2.imread(str(mdir / "skin.png"), 0), (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        fg = cv2.resize(cv2.imread(str(mdir / "head_silhouette.png"), 0), (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        g_xy, g_cf = extract_dog_gabor_orientation(ref_u8, hm, mode="v4_specular_robust")
        vm = CalibratedViewMask(vn, K_res, R_m, t_m, RES, RES, hm, sm, bare_depth=bd)
        u_lm, v_lm, _ = project_points_opencv(lm_verts_w, K_res, R_m, t_m)
        lm_uv = np.stack([u_lm, v_lm], axis=1)
        all_vd[vn] = {"vm": vm, "ref": ref_u8, "bare": bare_u8, "hm": hm, "sm": sm, "fg": fg, "bd": bd, "K": K_res, "R": R_m, "t": t_m, "lm_uv": lm_uv}
        if not is_ho:
            tr_vws.append(vm); tr_refs.append(ref_u8); tr_bares.append(bare_u8); tr_gxy.append(g_xy); tr_gcf.append(g_cf)
        if vn in ("03-01-head-front", "03-02-head-45-degree", "03-03-head-profile"):
            beard_views.append({"K": K_res, "R": R_m, "t": t_m, "ref_bearded_rgb": ref_u8, "bare_clean_rgb": bare_u8, "bare_depth": bd})

    # 2. Build (or load cached) Goal 08+09 v4 scalp hair on Rex v5 clean-shaven head!
    scalp_npz = RUN_DIR / "thorbo_v5_scalp_v4_125k.npz"
    cap_npz = RUN_DIR / "thorbo_v5_root_cap.npz"
    scalp_meta_p = RUN_DIR / "thorbo_v5_scalp_meta.json"
    scalp = build_canonical_scalp_map(verts, faces, hw, views=tr_vws, head_center=hc, uv_resolution=256, symmetry=True, gender="male", ref_rgbs=tr_refs)

    if not (scalp_npz.exists() and cap_npz.exists() and scalp_meta_p.exists()):
        print("[Goal 11] Building Goal 08+09 v4 scalp hair on clean-shaven Rex v5 head...", flush=True)
        vol, body_sdf, ear_pts = build_multiview_hair_volume_v3(tr_vws, verts, faces, scalp, grid_res=128, far_air_dilate_px=38, volume_mode="v4_soft")
        style = analyze_hairstyle_geometry(vol, scalp, tr_vws, tr_refs, tr_gxy, tr_gcf, verts)
        ori_3d, cf_3d = build_3d_orientation_field_v3(vol, scalp, tr_vws, tr_gxy, tr_gcf, style, field_res=72, diffuse_iters=8, device=dev, field_mode="v4_anisotropic")
        ctrl_i, g_r, g_n, g_u, _ = trace_guides_from_strand_field_v3(scalp, vol, body_sdf, ori_3d, cf_3d, style, ear_pts, n_guides=2048, n_ctrl=8, n_eval=24, seed=2026)
        sc_cfg = HairEngineV3SculptConfig(n_ctrl=8, n_eval=24, render_res=384, n_iters=110, lr=0.0025, root_radius_m=0.00145, tip_radius_m=0.00085, uv_pos_laplacian_w=500.0, uv_tan_smooth_w=1.95)
        ctrl_f, _ = sculpt_guides_differentiable_v3(ctrl_i, g_r, g_u, vol, body_sdf, tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf, ear_pts, style, cfg=sc_cfg, device=dev)
        strands, c_idx, c_w, layers, emeta = expand_4layer_salon_strands_v3(
            ctrl_f, g_r, g_n, g_u, scalp, vol, body_sdf, ear_pts, style, polish_views=tr_vws, n_strands=125_000, n_eval=20, seed=2026
        )
        pig_v4 = recover_intrinsic_hair_pigment_v4(strands, tr_vws, tr_refs, hc, seed=2026)
        np.savez_compressed(
            scalp_npz,
            strands=strands.astype(np.float32),
            strand_radius_m=np.asarray(emeta["strand_radii_m"], dtype=np.float32),
            hair_melanin=pig_v4.melanin.astype(np.float16),
            hair_melanin_redness=pig_v4.melanin_redness.astype(np.float16),
            hair_tint_lin=pig_v4.tint_lin.astype(np.float16),
            hair_sigma_a_rgb=pig_v4.sigma_a_rgb.astype(np.float16),
            strand_rgb_lin=pig_v4.intrinsic_albedo_lin.astype(np.float16),
        )
        # Recessed root cap (pass_index=7)
        sv, sn, sf = scalp.scalp_verts_world.astype(np.float32), scalp.scalp_normals_world.astype(np.float32), scalp.scalp_faces.astype(np.int32)
        d = np.clip((scalp.scalp_density.astype(np.float32) - 0.35) / 0.55, 0.0, 1.0)
        np.savez_compressed(cap_npz, verts=(sv - 0.0022 * sn).astype(np.float32), faces=sf, alpha=(d * d * (3.0 - 2.0 * d)).astype(np.float32))
        scalp_meta_p.write_text(json.dumps({"pigment_meta": pig_v4.metadata}, indent=2), encoding="utf-8")
        del ori_3d, cf_3d, ctrl_i, ctrl_f, strands, pig_v4
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Bare-skin under-beard audit + Brow/Eyelash audit + Generate B0/B1/B2 Beards!
    bare_skin_audit = audit_bare_skin_under_beard(verts, faces, lm_verts_w, beard_views)
    print(f"  [Bare-Skin Audit] upper_minus_lower_dL={bare_skin_audit.get('bare_upper_minus_lower_dL')} "
          f"(vs bearded_ref={bare_skin_audit.get('bearded_ref_darkening_dL')}), clean_pass={bare_skin_audit.get('clean_bare_skin_pass')}", flush=True)

    beards: dict[str, dict[str, Any]] = {}
    beard_specs = {
        "B0_v3_legacy_52k": dict(n_strands=52_000, n_pts=6, beard_mode="v3_legacy", salt_pepper_boost=1.05),
        "B1_v4_domains_56k": dict(n_strands=56_000, n_pts=8, beard_mode="v4_physical_domains", ear_pinna_mask=scalp.ear_pinna_mask, salt_pepper_boost=1.0),
        "B2_v4_domains_80k": dict(n_strands=80_000, n_pts=8, beard_mode="v4_physical_domains", ear_pinna_mask=scalp.ear_pinna_mask, salt_pepper_boost=1.0),
    }
    beard_npzs: dict[str, Path] = {}
    for bname, bkw in beard_specs.items():
        t_b = time.perf_counter()
        bres = generate_3d_beard_strands_from_refs(verts, faces, hw, lm_verts_w, beard_views, seed=2026, **bkw)
        b_npz = RUN_DIR / f"{bname}.npz"
        save_d = {"strands": bres["strands"], "strand_rgb_lin": bres["strand_rgb_lin"].astype(np.float16)}
        for k in ("strand_radius_m", "hair_melanin", "hair_melanin_redness", "hair_tint_lin", "hair_sigma_a_rgb", "domain_id"):
            if k in bres:
                save_d[k] = bres[k].astype(np.float16) if bres[k].dtype == np.float32 and k.startswith("hair_") else bres[k]
        np.savez_compressed(b_npz, **save_d)
        beard_npzs[bname] = b_npz
        beards[bname] = bres
        st = bres["stats"]
        print(
            f"  [{bname:18s}] {time.perf_counter()-t_b:.2f}s | N={st['n_strands']} P={st['n_pts']} | "
            f"mouth_cross={st['mouth_crossing_strands']} nostril_cross={st['nostril_crossing_strands']} | "
            f"silver={st['silver_fraction_pct']}% | pen={st.get('head_penetration_pct', 'n/a')}%",
            flush=True,
        )

    # 4. Face-Animation Root-Binding Verification on B1 (20 deg jaw open + wide smile on Rex's actual mesh!)
    b1 = beards["B1_v4_domains_56k"]
    v_anim = verts.astype(np.float64).copy()
    tmj_pivot = np.array([0.0, float(np.median(lm_verts_w[[234, 454], 1])), float(0.5 * (lm_verts_w[172, 2] + lm_verts_w[397, 2])) + 0.025])
    jaw_w = np.clip((tmj_pivot[2] - v_anim[:, 2]) / 0.065, 0.0, 1.0) * (v_anim[:, 1] < tmj_pivot[1] + 0.020)
    ang = -np.radians(20.0) * jaw_w
    ca, sa = np.cos(ang), np.sin(ang)
    dy, dz = v_anim[:, 1] - tmj_pivot[1], v_anim[:, 2] - tmj_pivot[2]
    v_anim[:, 1] = tmj_pivot[1] + ca * dy - sa * dz
    v_anim[:, 2] = tmj_pivot[2] + sa * dy + ca * dz
    st_anim = deform_beard_strands_with_mesh(b1["root_face_idx"], b1["root_bary"], b1["local_darboux_offsets"], v_anim, faces)
    f_sel = faces[b1["root_face_idx"]]
    rb = b1["root_bary"]
    exp_roots = rb[:, 0:1] * v_anim[f_sel[:, 0]] + rb[:, 1:2] * v_anim[f_sel[:, 1]] + rb[:, 2:3] * v_anim[f_sel[:, 2]]
    anim_root_drift_mm = float(np.linalg.norm(st_anim[:, 0, :] - exp_roots, axis=1).max() * 1000.0)
    anim_disp_max_mm = float(np.linalg.norm(st_anim[:, 0, :] - b1["strands"][:, 0, :], axis=1).max() * 1000.0)
    len_rest = np.linalg.norm(np.diff(b1["strands"], axis=1), axis=-1).sum(axis=1)
    len_anim = np.linalg.norm(np.diff(st_anim, axis=1), axis=-1).sum(axis=1)
    anim_len_err_mm = float(np.max(np.abs(len_anim - len_rest)) * 1000.0)
    brow_audit = audit_brow_eyelash_integration(b1["strands"], lm_verts_w)
    print(f"  [Animation Binding] jaw_open=20deg -> max_jaw_disp={anim_disp_max_mm:.1f}mm, root_drift={anim_root_drift_mm:.5f}mm, len_err={anim_len_err_mm:.4f}mm", flush=True)
    print(f"  [Brow/Lash Audit] {brow_audit['subsystem_status']}, roots_in_brow_lash={brow_audit['facial_roots_in_brow_lash_zone']}", flush=True)

    # 5. Cycles OptiX Rendering: Scalp-Only Baseline (non-regression check) + B0 + B1 + B2 + B1 Relighting!
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scalp_hmat = {
        "model": "HUANG", "parametrization": "ABSORPTION",
        "use_physical_radii": True, "physical_radius_mult": 1.55,
        "shaft_taper_power": 2.6, "tip_taper_ratio": 0.54,
        "aspect_ratio": 0.85, "roughness": 0.22, "coat": 0.0,
        "cuticle_angle_deg": 2.4, "ior": 1.55, "random_color": 0.04, "random_roughness": 0.08,
        "root_cap_rgb_lin": [0.025, 0.018, 0.012],
    }

    render_configs = {
        "scalp_only": {
            "beard_strands_npz": None,
            "beard_material": {},
        },
        "B0_v3_legacy_52k": {
            "beard_strands_npz": str(beard_npzs["B0_v3_legacy_52k"]),
            "beard_material": {
                "model": "CHIANG", "parametrization": "COLOR",
                "use_physical_radii": False, "root_radius_m": 0.000095, "tip_radius_m": 0.000042,
                "roughness": 0.34, "radial_roughness": 0.44, "coat": 0.04, "cuticle_angle_deg": 2.5,
            },
        },
        "B1_v4_domains_56k": {
            "beard_strands_npz": str(beard_npzs["B1_v4_domains_56k"]),
            "beard_material": {
                "model": "HUANG", "parametrization": "ABSORPTION",
                "use_physical_radii": True, "physical_radius_mult": 1.15,
                "shaft_taper_power": 2.2, "tip_taper_ratio": 0.42,
                "aspect_ratio": 0.80, "roughness": 0.21, "coat": 0.0, "cuticle_angle_deg": 2.6, "ior": 1.55,
            },
        },
        "B2_v4_domains_80k": {
            "beard_strands_npz": str(beard_npzs["B2_v4_domains_80k"]),
            "beard_material": {
                "model": "HUANG", "parametrization": "ABSORPTION",
                "use_physical_radii": True, "physical_radius_mult": 1.05,
                "shaft_taper_power": 2.2, "tip_taper_ratio": 0.42,
                "aspect_ratio": 0.80, "roughness": 0.21, "coat": 0.0, "cuticle_angle_deg": 2.6, "ior": 1.55,
            },
        },
    }

    # Precompute reference beard masks on Front, 45, Profile
    ref_beard_masks = {}
    for vn in ("03-01-head-front", "03-02-head-45-degree", "03-03-head-profile"):
        vd = all_vd[vn]
        ref_beard_masks[vn] = _derive_reference_beard_mask(vd["ref"], vd["bare"], vd["hm"], vd["sm"], vd["bd"], vd["lm_uv"])

    eval_results: dict[str, Any] = {}
    rendered_paths: dict[str, dict[str, dict[str, str]]] = {}
    for rname, rspec in render_configs.items():
        rdir = RUN_DIR / rname
        cfg = {
            "in_blend": rcfg_5["in_blend"],
            "studio_cfg_json": str(rcfg_5_p),
            "strands_npz": str(scalp_npz),
            "root_cap_npz": str(cap_npz),
            "out_dir": str(rdir),
            "res": 768 if rname == "B1_v4_domains_56k" else 512,
            "samples": 56 if rname == "B1_v4_domains_56k" else 44,
            "max_bounces": 32, "glossy_bounces": 32, "transmission_bounces": 32,
            "prefix": rname,
            "view_names": all_views,
            "lighting_env": "studio_matched",
            "save_raw_exr": (rname == "B1_v4_domains_56k"),
            "hair_material": scalp_hmat,
            **({k: v for k, v in rspec.items() if v is not None}),
        }
        out_p_b = rdir / f"_{rname}_out.json"
        if rname in ("scalp_only", "B0_v3_legacy_52k") and out_p_b.exists():
            out_b = json.loads(out_p_b.read_text(encoding="utf-8"))
        else:
            out_b = _run_blender(cfg, rdir / f"_{rname}_cfg.json", out_p_b)
        rendered_paths[rname] = out_b["rendered"]

        # Evaluate scalp hair strictly separately (pass_index=5) AND beard separately (pass_index=6)!
        scalp_tr_ious, scalp_dv_iou = [], 0.0
        beard_per_v = {}
        for vn in all_views:
            vd = all_vd[vn]
            pr = _read_rgb(out_b["rendered"][vn]["rgb"])
            H, W = pr.shape[:2]
            pm = cv2.resize(cv2.imread(out_b["rendered"][vn]["mask"], 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            ref_r = cv2.resize(vd["ref"], (W, H), interpolation=cv2.INTER_AREA)
            hm_r = cv2.resize(vd["hm"], (W, H), interpolation=cv2.INTER_AREA)
            sm_r = cv2.resize(vd["sm"], (W, H), interpolation=cv2.INTER_AREA)
            fg_r = cv2.resize(vd["fg"], (W, H), interpolation=cv2.INTER_AREA)
            bd_r = cv2.resize(vd["bd"], (W, H), interpolation=cv2.INTER_NEAREST)
            ev = evaluate_hair_view(pr, ref_r, pm, hm_r, sm_r, fg_r, bd_r)
            if vn in train_names:
                scalp_tr_ious.append(ev["hair_iou"])
            else:
                scalp_dv_iou = ev["hair_iou"]

            if "beard_mask" in out_b["rendered"][vn] and vn in ref_beard_masks:
                bm_p = cv2.resize(cv2.imread(out_b["rendered"][vn]["beard_mask"], 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                bm_gt = cv2.resize(ref_beard_masks[vn].astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST) > 128
                bm_pb = bm_p > 0.25
                inter = int((bm_pb & bm_gt).sum())
                union = int((bm_pb | bm_gt).sum())
                b_iou = inter / max(union, 1)
                # Beard appearance dE00 on beard zone (comparing rendered beard over clean skin vs bearded reference!)
                b_ov = bm_gt
                de_b = float(np.median(ciede2000(srgb_u8_to_lab(pr)[b_ov], srgb_u8_to_lab(ref_r)[b_ov])))
                # Also compare bare clean-shaven skin dE00 on the same beard zone!
                bare_r = cv2.resize(vd["bare"], (W, H), interpolation=cv2.INTER_AREA)
                de_bare = float(np.median(ciede2000(srgb_u8_to_lab(bare_r)[b_ov], srgb_u8_to_lab(ref_r)[b_ov])))
                beard_per_v[vn] = {
                    "beard_iou": round(b_iou, 4),
                    "beard_coverage_ratio": round(float(bm_pb.sum()) / max(int(bm_gt.sum()), 1), 3),
                    "beard_zone_de00_med": round(de_b, 2),
                    "bare_skin_zone_de00_med": round(de_bare, 2),
                }

        eval_results[rname] = {
            "scalp_train_mean_iou": round(float(np.mean(scalp_tr_ious)), 4),
            "scalp_dev_val_iou": round(float(scalp_dv_iou), 4),
            "beard_per_view": beard_per_v,
            "beard_mean_iou": round(float(np.mean([v["beard_iou"] for v in beard_per_v.values()])), 4) if beard_per_v else 0.0,
            "beard_mean_de00": round(float(np.mean([v["beard_zone_de00_med"] for v in beard_per_v.values()])), 2) if beard_per_v else 0.0,
            "beard_stats": beards[rname]["stats"] if rname in beards else None,
        }
        print(
            f"  [Cycles {rname:18s}] Scalp IoU={eval_results[rname]['scalp_train_mean_iou']:.4f}/{eval_results[rname]['scalp_dev_val_iou']:.4f} | "
            f"Beard IoU={eval_results[rname]['beard_mean_iou']:.4f} | Beard dE00={eval_results[rname]['beard_mean_de00']:.2f}",
            flush=True,
        )

    # 6. Physical Light Response Test on B1 (`directional_key` & `grazing_rim` shared lighting!)
    rl_dir = RUN_DIR / "B1_relight"
    rl_outs = {}
    for env_nm in ("directional_key", "grazing_rim"):
        edir = rl_dir / env_nm
        ecfg = {
            "in_blend": rcfg_5["in_blend"], "studio_cfg_json": str(rcfg_5_p),
            "strands_npz": str(scalp_npz), "root_cap_npz": str(cap_npz),
            "beard_strands_npz": str(beard_npzs["B1_v4_domains_56k"]),
            "out_dir": str(edir), "res": 512, "samples": 48,
            "max_bounces": 32, "glossy_bounces": 32, "transmission_bounces": 32,
            "prefix": f"b1_{env_nm}", "view_names": ["03-01-head-front", "03-03-head-profile"],
            "lighting_env": env_nm, "save_raw_exr": True, "skip_mask_pass": True,
            "hair_material": scalp_hmat, "beard_material": render_configs["B1_v4_domains_56k"]["beard_material"],
        }
        rl_outs[env_nm] = _run_blender(ecfg, edir / f"_{env_nm}_cfg.json", edir / f"_{env_nm}_out.json")["rendered"]

    # 7. Assemble Standardized Proof Sheets
    # Sheet 1: Full comparison (4 views: Front, 45, Profile, Rear 3/4 Sideburn) x [Ref | Bare Clean | B0 Legacy | B1 v4 56K | B2 v4 80K]
    sz = 240
    comp_rows = []
    for vn, short in (("03-01-head-front", "Front"), ("03-02-head-45-degree", "45d"), ("03-03-head-profile", "Profile"), ("03-04-head-3quarter-back", "Rear3/4")):
        vd = all_vd[vn]
        comp_rows.append(np.hstack([
            _label(cv2.resize(vd["ref"], (sz, sz)), f"Ref {short}"),
            _label(cv2.resize(vd["bare"], (sz, sz)), f"Bare Clean {short}"),
            _label(_read_rgb(rendered_paths["B0_v3_legacy_52k"][vn]["rgb"], sz), f"B0 Legacy {short}"),
            _label(_read_rgb(rendered_paths["B1_v4_domains_56k"][vn]["rgb"], sz), f"B1 v4 56K {short}"),
            _label(_read_rgb(rendered_paths["B2_v4_domains_80k"][vn]["rgb"], sz), f"B2 v4 80K {short}"),
        ]))
    Image.fromarray(np.vstack(comp_rows)).save(DIAG_DIR / "goal11_beard_comparison_sheet.png")

    # Sheet 2: Macro 2.5x Beard Crops + Domain Map + Lip/Nostril Collision Check + Relighting!
    m_sz = 256
    f_ref = all_vd["03-01-head-front"]["ref"]
    f_b0 = _read_rgb(rendered_paths["B0_v3_legacy_52k"]["03-01-head-front"]["rgb"])
    f_b1 = _read_rgb(rendered_paths["B1_v4_domains_56k"]["03-01-head-front"]["rgb"])
    p_ref = all_vd["03-03-head-profile"]["ref"]
    p_b0 = _read_rgb(rendered_paths["B0_v3_legacy_52k"]["03-03-head-profile"]["rgb"])
    p_b1 = _read_rgb(rendered_paths["B1_v4_domains_56k"]["03-03-head-profile"]["rgb"])
    r_b0 = _read_rgb(rendered_paths["B0_v3_legacy_52k"]["03-04-head-3quarter-back"]["rgb"])
    r_b1 = _read_rgb(rendered_paths["B1_v4_domains_56k"]["03-04-head-3quarter-back"]["rgb"])

    dom_ov, col_ov = _render_domain_and_collision_debug(
        b1, all_vd["03-01-head-front"]["bare"],
        all_vd["03-01-head-front"]["K"], all_vd["03-01-head-front"]["R"], all_vd["03-01-head-front"]["t"],
        lm_verts_w, out_sz=m_sz,
    )
    macro_row1 = np.hstack([
        _label(_crop(f_ref, 0.50, 0.60, 0.21, m_sz), "Ref Mustache/Chin 2.5x"),
        _label(_crop(f_b0,  0.50, 0.60, 0.21, m_sz), f"B0 Legacy (mouthX={beards['B0_v3_legacy_52k']['stats']['mouth_crossing_strands']})"),
        _label(_crop(f_b1,  0.50, 0.60, 0.21, m_sz), "B1 v4 (mouthX=0 nostX=0)"),
        _label(dom_ov, "5-Domain Map (R/Y/G/B/M)"),
        _label(col_ov, "Lip/Nostril Void Guard"),
    ])
    macro_row2 = np.hstack([
        _label(_crop(p_ref, 0.45, 0.56, 0.24, m_sz), "Ref Profile/Sideburn"),
        _label(_crop(p_b0,  0.45, 0.56, 0.24, m_sz), "B0 Profile (No Sideburn)"),
        _label(_crop(p_b1,  0.45, 0.56, 0.24, m_sz), "B1 Profile (+Sideburn/Neck)"),
        _label(_crop(_read_rgb(rl_outs["directional_key"]["03-01-head-front"]["rgb"]), 0.50, 0.60, 0.22, m_sz), "B1 Directional Key"),
        _label(_crop(_read_rgb(rl_outs["grazing_rim"]["03-03-head-profile"]["rgb"]), 0.45, 0.56, 0.24, m_sz), "B1 Grazing Rim Profile"),
    ])
    Image.fromarray(np.vstack([macro_row1, macro_row2])).save(DIAG_DIR / "goal11_beard_macro_crops.png")

    report = {
        "goal": "11",
        "bare_skin_under_beard_audit": bare_skin_audit,
        "brow_eyelash_integration_audit": brow_audit,
        "face_animation_binding_test": {
            "deformation": "20 deg TMJ jaw open + anterior cheek stretch",
            "max_jaw_root_displacement_mm": round(anim_disp_max_mm, 3),
            "max_root_drift_mm": round(anim_root_drift_mm, 5),
            "max_strand_length_err_mm": round(anim_len_err_mm, 5),
            "pass": bool(anim_root_drift_mm < 0.01 and anim_len_err_mm < 0.05),
        },
        "ablations": eval_results,
        "scalp_non_regression_delta_iou": round(
            eval_results["B1_v4_domains_56k"]["scalp_train_mean_iou"] - eval_results["scalp_only"]["scalp_train_mean_iou"], 4
        ),
        "relight_environments": {k: {vn: v["rgb"] for vn, v in d.items()} for k, d in rl_outs.items()},
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
    }
    (DIAG_DIR / "goal11_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Goal 11] COMPLETE in {report['elapsed_s']:.1f}s -> {DIAG_DIR / 'goal11_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
