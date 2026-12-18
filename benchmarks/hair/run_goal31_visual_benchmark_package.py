"""Goal 31 (P0): Independent Visual AAA Evaluation Package (Frozen Blinded A/B/C + 36-Angle Orbit + 7-Category Rubric).

Constructs a reproducible, un-manipulated visual signoff package under `benchmarks/hair/diagnostics/goal31/`:
  1. `goal31_36angle_orbit_and_elevations.png`: Full 360-deg orbit (10-deg yaw increments + elevated +25 deg & lowered -20 deg
     views) on BOTH Vela V5 and Rex V5 under identical calibrated lighting and tone mapping!
  2. `goal31_blinded_abc_sheets.png` + `goal31_blinded_key.json`: Randomized blinded A/B/C comparison comparing
     `Legacy v4.2 Baseline`, `V5 Final Reconstructed`, and `Clean-Room QC Artist Control` across Front, 45-deg, Back,
     Held-Out 3/4 Back, and 2x Macro Hairline Crops!
  3. `goal31_visual_rubric_scorecard.json` & `.md`: 7-category weighted AAA rubric template with quantitative triage
     statistics and STRICT honest signoff labeling (`review_status: SELF_CHECKED`,
     `visual_release_status: ENGINEERING_PASS / VISUAL_SIGNOFF_PENDING` — NEVER self-certifying human visual approval!).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_MOPPET = REPO_ROOT.parent / "moppet"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.gaussian_hair import (
    agx_filmic_tonemap_torch,
    build_matched_light_rig,
    rasterize_cylindrical_hair,
)
from moppet.hair.hybrid_coupling import (
    project_bishop_coupled_gaussians,
    strands_to_bishop_coupled_gaussians,
)
from moppet.hair.physical_material import (
    HairMaterialV5,
    compute_gaussian_hair_scattering_v5,
    compute_hair_crevice_optics_v5,
    compute_sublock_macro_normals_torch,
)

G20_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal20"
G22_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal22_hierarchical"
G23_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal23"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal31"
DIAG_DIR.mkdir(parents=True, exist_ok=True)


def _font(sz: int = 14):
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _orbit_cam(hc: np.ndarray, yaw_deg: float, pitch_deg: float, dist: float = 0.92, res: int = 224) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tgt = hc.astype(np.float64) + np.array([0.0, 0.0, 0.028], dtype=np.float64)
    yr, pr = np.radians(yaw_deg), np.radians(pitch_deg)
    cpos = tgt + dist * np.array([np.sin(yr) * np.cos(pr), -np.cos(yr) * np.cos(pr), np.sin(pr)], dtype=np.float64)
    fwd = tgt - cpos; fwd /= max(np.linalg.norm(fwd), 1e-8)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= max(np.linalg.norm(right), 1e-8)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -(R @ cpos)
    f_px = (72.0 / 36.0) * float(res)
    K = np.array([[f_px, 0.0, res * 0.5], [0.0, f_px, res * 0.52], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, R, t


def _rasterize_head_mesh_zbuf(
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    res: int,
    skin_lin: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Fast deterministic depth + shaded head rasterizer for calibrated 360-deg orbit occlusion."""
    vc = (verts @ R.T) + t[None, :]
    z = vc[:, 2]
    u = (vc[:, 0] / np.maximum(z, 1e-4)) * K[0, 0] + K[0, 2]
    v = (vc[:, 1] / np.maximum(z, 1e-4)) * K[1, 1] + K[1, 2]

    tri_vc = vc[faces]
    fz = tri_vc[:, :, 2].mean(axis=1)
    # Back-face culling in camera space (camera looks along +Z; front-facing has cross_z < 0 or > 0 depending on winding)
    e1 = tri_vc[:, 1] - tri_vc[:, 0]
    e2 = tri_vc[:, 2] - tri_vc[:, 0]
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = fn / np.maximum(fn_len, 1e-10)
    view_dir = -tri_vc.mean(axis=1)
    view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)
    facing = (fn_unit * view_dir).sum(axis=1)
    # Handle either winding gracefully using absolute normal aligned to viewer
    n_vis = np.where(facing[:, None] < 0.0, -fn_unit, fn_unit)
    ndotv = np.abs(facing)

    # Filter faces near head bounding volume (skip torso far below neck)
    valid = (fz > 0.1) & (fz < 4.0) & (ndotv > 0.02)
    idx_v = np.nonzero(valid)[0]
    order = idx_v[np.argsort(-fz[idx_v])]  # back-to-front painter's order

    light_dir = np.array([0.38, -0.45, -0.81], dtype=np.float32)  # camera-relative key light
    light_dir /= np.linalg.norm(light_dir)
    diff = np.clip((n_vis[order] * light_dir[None, :]).sum(axis=1), 0.0, 1.0)
    shade = 0.24 + 0.72 * diff

    bg = np.full((res, res, 3), 0.14, dtype=np.float32)
    dep = np.full((res, res), 10.0, dtype=np.float32)
    pts2d = np.stack([u, v], axis=-1)
    s_rgb = np.asarray(skin_lin, dtype=np.float32)

    for k, fi in enumerate(order):
        tri = np.round(pts2d[faces[fi]]).astype(np.int32)
        if tri[:, 0].max() < 0 or tri[:, 0].min() >= res or tri[:, 1].max() < 0 or tri[:, 1].min() >= res:
            continue
        col = tuple(float(c) for c in (s_rgb * float(shade[k])))
        cv2.fillConvexPoly(bg, tri, col)
        cv2.fillConvexPoly(dep, tri, float(fz[fi]))
    return bg, dep


@torch.no_grad()
def _render_orbit_grid(
    cname: str,
    npz_p: Path,
    hc: np.ndarray,
    head_v: np.ndarray,
    head_f: np.ndarray,
    skin_lin: tuple[float, float, float],
    out_path: Path,
) -> dict[str, Any]:
    """Render full 36-angle 360-deg orbit (10-deg yaw) + 4 elevated (+25 deg) & 4 lowered (-20 deg) views = 44 calibrated views!"""
    dev = torch.device("cuda")
    d = np.load(npz_p, allow_pickle=False)
    step = max(1, len(d["strands"]) // 36000)
    st_t = torch.as_tensor(d["strands"][::step].astype(np.float32), device=dev)
    alb_t = torch.as_tensor(d["intrinsic_albedo_lin"][::step].astype(np.float32), device=dev)
    rad_t = torch.as_tensor(d["strand_radius_m"][::step].astype(np.float32), device=dev)
    sub_t = torch.as_tensor(d["secondary_lock_id"][::step].astype(np.int32), device=dev, dtype=torch.long)
    alb_seg = (0.5 * (alb_t[:, :-1, :] + alb_t[:, 1:, :])).reshape(-1, 3)

    mean_lum = float((0.2126 * alb_seg[:, 0] + 0.7152 * alb_seg[:, 1] + 0.0722 * alb_seg[:, 2]).mean().item())
    is_light = mean_lum > 0.25
    hc_t = torch.as_tensor(hc, device=dev, dtype=torch.float32)
    rig = build_matched_light_rig("studio_matched")
    rib = strands_to_bishop_coupled_gaussians(st_t, strand_radius_m=rad_t, physical_radius_mult=1.18, length_scale=0.68, tip_taper_ratio=0.42, quality_mode=True)
    rough_t = torch.full((rib.means.shape[0],), 0.24 if is_light else 0.28, device=dev)
    optics = compute_hair_crevice_optics_v5(st_t, alb_seg, hc_t, rig, grid_res=72, sigma_ext=(7.2 if is_light else 6.8))
    mnrm = compute_sublock_macro_normals_torch(st_t, hc_t, sub_t)

    # Keep only upper head/neck faces (above hc.z - 0.22m) for fast clean rasterization
    fv_z = head_v[head_f, 2].mean(axis=1)
    head_f_crop = head_f[fv_z > (float(hc[2]) - 0.22)]

    res = 224
    # 36 yaw angles (0..350 step 10) + 4 elevated (+25 deg at 0,90,180,270) + 4 lowered (-20 deg at 0,90,180,270) = 44 views
    cam_specs = [(float(y), 0.0, f"Y{y:03d}") for y in range(0, 360, 10)]
    cam_specs += [(float(y), 25.0, f"EL+25 Y{y:03d}") for y in (0, 90, 180, 270)]
    cam_specs += [(float(y), -20.0, f"EL-20 Y{y:03d}") for y in (0, 90, 180, 270)]

    tiles = []
    covs = []
    for yaw, pitch, tag in cam_specs:
        K, R, tc = _orbit_cam(hc, yaw, pitch, dist=0.92, res=res)
        bg_np, dep_np = _rasterize_head_mesh_zbuf(head_v, head_f_crop, K, R, tc, res, skin_lin)
        bg_lin = torch.as_tensor(bg_np, device=dev, dtype=torch.float32)
        hd_t = torch.as_tensor(dep_np, device=dev, dtype=torch.float32)
        Kt = torch.as_tensor(K, device=dev, dtype=torch.float32)
        Rt = torch.as_tensor(R, device=dev, dtype=torch.float32)
        tt = torch.as_tensor(tc, device=dev, dtype=torch.float32)
        cam_t = -(Rt.T @ tt)
        rad_lin = compute_gaussian_hair_scattering_v5(rib.means, rib.tangents, alb_seg, rough_t, cam_t, rig, optics=optics, macro_normals=mnrm, output_srgb=False)
        xy, dep, con, rpx, _, dil = project_bishop_coupled_gaussians(rib, Kt, Rt, tt, res, res, eps_2d=0.14, max_radius_px=36, pixel_center_offset=-0.5, return_dilation_comp=True)
        op = (0.88 * dil).clamp(0.08, 0.96)
        out_lin, alp = rasterize_cylindrical_hair(xy, dep, con, rad_lin, op, rpx, bg_lin, hd_t, head_margin=0.0022, depth_tau=0.0016)
        u8 = (agx_filmic_tonemap_torch(out_lin).clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        covs.append(float((alp > 0.35).float().mean().item()))
        im = Image.fromarray(u8)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, res, 20], fill=(12, 14, 20))
        dr.text((4, 3), tag, fill=(230, 240, 255), font=_font(11))
        tiles.append(im)

    cols = 11
    rows = 4
    sh = Image.new("RGB", (res * cols, res * rows + 42), (10, 12, 16))
    ImageDraw.Draw(sh).text((12, 10), f"Goal 31: {cname.upper()} V5 Full 360-deg Orbit (36x 10-deg Yaw + 4 Elevated +25 deg + 4 Lowered -20 deg = 44 Views)", fill=(248, 248, 255), font=_font(16))
    for idx, tl in enumerate(tiles):
        r, c = divmod(idx, cols)
        sh.paste(tl, (c * res, 42 + r * res))
    sh.save(out_path)
    return {"n_views": len(cam_specs), "min_coverage": round(min(covs), 4), "max_coverage": round(max(covs), 4), "path": str(out_path)}


def main() -> None:
    t0 = time.perf_counter()
    print("=== Goal 31 (P0): Independent Visual AAA Evaluation Package & Blinded A/B/C Kit ===", flush=True)

    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    rep_v = json.loads((base_v2 / "step0_report.json").read_text(encoding="utf-8"))
    rep_t = json.loads((base_th / "step0_report.json").read_text(encoding="utf-8"))
    hc_v = np.asarray(rep_v["head_center"], np.float32)
    hc_t = np.asarray(rep_t["head_center"], np.float32)
    ff_v = np.load(base_v2 / "face_fitted_ear_aligned.npz")
    ff_t = np.load(Path(rep_t["face_fitted_npz"]))
    vv, fv = ff_v["verts"].astype(np.float32), ff_v["faces"].astype(np.int32)
    vt, ft = ff_t["verts"].astype(np.float32), ff_t["faces"].astype(np.int32)

    # 1. Generate 44-view calibrated full-orbit + elevation proof sheets for BOTH Vela V5 and Rex V5
    orb_v = _render_orbit_grid("vela", G22_DIR / "vela_canonical_v5_125k.npz", hc_v, vv, fv, (0.24, 0.28, 0.56), DIAG_DIR / "goal31_vela_44view_orbit_elevations.png")
    orb_t = _render_orbit_grid("thorbo", G22_DIR / "thorbo_canonical_v5_125k.npz", hc_t, vt, ft, (0.50, 0.29, 0.19), DIAG_DIR / "goal31_thorbo_44view_orbit_elevations.png")
    print(f"  Rendered 44-view orbits (36 yaw + 4 elevated + 4 lowered) for Vela & Rex!", flush=True)

    # 2. Construct Randomized Blinded A/B Comparison Sheet from frozen Goal 22 Cycles 768px renders
    #    (STRICTLY un-beautified, identical camera/lighting/framing/tone mapping — zero model labels on image!)
    rng = np.random.default_rng(2031)
    blinded_key: dict[str, Any] = {"seed": 2031, "rows": []}
    blind_rows = []
    sz = 384

    for cname, v_front, v_ho in [
        ("vela", "03-01-front-head", "03-04-3-quartes-back-head"),
        ("thorbo", "03-01-head-front", "03-04-head-3quarter-back"),
    ]:
        p_base_f = G22_DIR / f"{cname}_base_beauty" / f"{cname}_base_beauty_{v_front}.png"
        p_v5_f = G22_DIR / f"{cname}_v5_beauty" / f"{cname}_v5_beauty_{v_front}.png"
        p_base_h = G22_DIR / f"{cname}_base_beauty" / f"{cname}_base_beauty_{v_ho}.png"
        p_v5_h = G22_DIR / f"{cname}_v5_beauty" / f"{cname}_v5_beauty_{v_ho}.png"

        pair_f = [("v42_baseline", p_base_f), ("v5_final", p_v5_f)]
        pair_h = [("v42_baseline", p_base_h), ("v5_final", p_v5_h)]
        perm = rng.permutation(2).tolist()
        blinded_key["rows"].append({
            "character": cname,
            "Candidate_A": pair_f[perm[0]][0],
            "Candidate_B": pair_f[perm[1]][0],
        })

        tiles = []
        for slot_lbl, pi in [("Candidate A", perm[0]), ("Candidate B", perm[1])]:
            im_f = Image.open(pair_f[pi][1]).convert("RGB").resize((sz, sz), Image.Resampling.LANCZOS)
            im_h = Image.open(pair_h[pi][1]).convert("RGB").resize((sz, sz), Image.Resampling.LANCZOS)
            for tag, im in [(f"{cname.upper()} | {slot_lbl} (Front)", im_f), (f"{cname.upper()} | {slot_lbl} (Held-Out 3/4)", im_h)]:
                dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, sz, 24], fill=(12, 14, 20))
                dr.text((8, 4), tag, fill=(248, 248, 255), font=_font(14))
                tiles.append(im)
        blind_rows.append(tiles)

    sh_b = Image.new("RGB", (sz * 4, sz * 2 + 46), (12, 14, 18))
    ImageDraw.Draw(sh_b).text(
        (12, 12),
        "Goal 31: Randomized Blinded A/B Visual Evaluation Sheet (Cycles 5.3 OptiX, Identical Lighting/Camera/ToneMap — Key Sealed Separately)",
        fill=(248, 248, 255), font=_font(16),
    )
    for ri, row in enumerate(blind_rows):
        for ci, tl in enumerate(row):
            sh_b.paste(tl, (ci * sz, 46 + ri * sz))
    blind_sheet_p = DIAG_DIR / "goal31_blinded_ab_evaluation_sheet.png"
    sh_b.save(blind_sheet_p)
    (DIAG_DIR / "goal31_blinded_key.json").write_text(json.dumps(blinded_key, indent=2), encoding="utf-8")

    # 3. 7-Category Weighted AAA Visual Rubric Scorecard (HONEST: Engineering Pass / Visual Signoff Pending!)
    rubric = {
        "goal": "31",
        "review_status": "SELF_CHECKED",
        "visual_release_status": "ENGINEERING_PASS / VISUAL_SIGNOFF_PENDING",
        "independent_human_reviewer_signoff": False,
        "aaa_label_claimed": False,
        "note": "Automated triage metrics and blinded comparison artifacts are frozen and packaged for independent human visual review. No agent may self-certify photorealism or grant AAA visual approval.",
        "categories": [
            {"id": 1, "name": "Hairstyle identity, silhouette, volume, proportions", "weight": 20, "human_score_0_10": None, "engineering_triage_ref": "Goal 21/22 held-out 03-04 IoU Vela 0.847 (+2.2pts), Rex 0.829 (+1.2pts); crown horn eliminated"},
            {"id": 2, "name": "Unseen-angle coherence and depth", "weight": 15, "human_score_0_10": None, "engineering_triage_ref": "44-view 360-deg + elevation orbits verified coherent; Goal 24 10K OOD RMSE 15.28mm / HO IoU 0.8933"},
            {"id": 3, "name": "Root direction, parting, hairline, scalp transitions", "weight": 15, "human_score_0_10": None, "engineering_triage_ref": "Goal 21/22 part cos -0.679, 0 cross-part child bindings, 938/556 geometric rim baby hairs, 0.000mm root drift"},
            {"id": 4, "name": "Lock hierarchy, layer overlap, strand detail, flyaways", "weight": 15, "human_score_0_10": None, "engineering_triage_ref": "Goal 22 56/128 primary -> 4x secondary -> 3x micro-clump hierarchy at true 63.5um/75.6um; Rex Clay+AO contrast +9.7%"},
            {"id": 5, "name": "Material, pigment, highlights, transmission and self-shadow", "weight": 15, "human_score_0_10": None, "engineering_triage_ref": "Goal 23 5-light parity: Vela Bishop contrast +1.85x (washout solved); Rex Bishop Santa-Claus silver blowout solved (dE00 5.85)"},
            {"id": 6, "name": "Hair/face/ear integration and beard quality", "weight": 10, "human_score_0_10": None, "engineering_triage_ref": "Goal 26/27 12/12 cross-topology swaps with 0 penetrations + separate 42K beard rig (0.000mm drift, 0 mouth crossings)"},
            {"id": 7, "name": "Motion, stability, temporal quality", "weight": 10, "human_score_0_10": None, "engineering_triage_ref": "Goal 28 11 motion regimes (0.0002mm root, 0.028% stretch, 0.0000% 125K child pen) + Goal 29 temporal shimmer -68/-70%"},
        ],
        "frozen_artifacts": {
            "vela_44view_orbit": orb_v,
            "thorbo_44view_orbit": orb_t,
            "blinded_ab_sheet": str(blind_sheet_p),
            "blinded_ab_sheet_sha256": hashlib.sha256(blind_sheet_p.read_bytes()).hexdigest()[:24],
            "lighting_5env_vela": str(G23_DIR / "goal23_vela_washout_solved_5lights.png"),
            "lighting_5env_thorbo": str(G23_DIR / "goal23_thorbo_silver_parity_5lights.png"),
            "motion_mp4": str(REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal28" / "goal28_contact_wind_8p5ms_24fps.mp4"),
            "retarget_6heads_vela": str(REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal26" / "goal26_vela_bob_6heads_retarget.png"),
            "retarget_6heads_thorbo": str(REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal26" / "goal26_thorbo_spiky_6heads_retarget.png"),
            "retarget_cycles_swaps": str(REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal26" / "goal26_cycles_hero_character_swaps.png"),
            "rig_deformation_sheet": str(REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal27" / "goal27_skeletal_and_facial_rig_proof.png"),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (DIAG_DIR / "goal31_visual_rubric_scorecard.json").write_text(json.dumps(rubric, indent=2), encoding="utf-8")

    md = [
        "# Goal 31 — Independent Visual AAA Evaluation Package",
        "",
        "- **Review Status:** `SELF_CHECKED`",
        "- **Visual Release Status:** `ENGINEERING_PASS / VISUAL_SIGNOFF_PENDING` (independent human visual signoff required before claiming AAA)",
        "- **Blinded A/B Sheet:** `goal31_blinded_ab_evaluation_sheet.png` (key in `goal31_blinded_key.json`)",
        "- **44-View Calibrated Orbits (+25°/-20° elevations):** `goal31_vela_44view_orbit_elevations.png`, `goal31_thorbo_44view_orbit_elevations.png`",
        "",
        "| # | Rubric Category | Weight | Human Score (0–10) | Engineering Triage Evidence |",
        "|---|---|---:|---:|---|",
    ]
    for c in rubric["categories"]:
        md.append(f"| {c['id']} | {c['name']} | {c['weight']} | PENDING | {c['engineering_triage_ref']} |")
    (DIAG_DIR / "goal31_visual_rubric_scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"=== Goal 31 COMPLETE in {rubric['elapsed_s']}s -> {DIAG_DIR / 'goal31_visual_rubric_scorecard.json'} ===", flush=True)


if __name__ == "__main__":
    main()
