"""Goal 02 — Canonical Representation Validation & Cross-Backend Unlit/Shaded Parity Suite (MIT).

Renders IDENTICAL frozen canonical curves across:
  - Track 1: Blender Cycles (thick curves)
  - Track 2: Cylindrical 3DGS (CUDA)
  - Track 3: Bishop-Frame Ribbon 3DGS (CUDA)

Evaluates 4 analytic oracle fixtures:
  1. `oracle_01_straight_fiber`: isolates exact subpixel centroid shift (0.5px bug) & width/radius parity
  2. `oracle_02_crossed_fibers`: isolates depth ordering, alpha compositing & antialiasing
  3. `oracle_03_overlapping_locks`: isolates layered curved lock coverage & transmittance
  4. `oracle_04_known_groom`: isolates head Z-occlusion, root binding (0.0mm), over-ear drape & cap-off vs cap-on

Produces:
  - `benchmarks/hair/diagnostics/goal02/goal02_parity_matrix.json`
  - `benchmarks/hair/diagnostics/goal02/goal02_oracle_comparison_sheet.png`
  - `benchmarks/hair/diagnostics/goal02/goal02_cap_ablation_sheet.png`
"""
from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.core.paths import find_blender
from moppet.hair.bspline_backbone import build_clamped_cubic_bspline_matrix, evaluate_bspline_strands
from moppet.hair.canonical_scalp import sample_canonical_follicles
from moppet.hair.eval_metrics import ciede2000, srgb_u8_to_lab
from moppet.hair.gaussian_hair import (
    GaussianHairLightRig,
    StudioLight,
    compute_gaussian_hair_scattering,
    compute_hair_transmittance_multi_light,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
)
from moppet.hair.hybrid_coupling import (
    project_bishop_coupled_gaussians,
    strands_to_bishop_coupled_gaussians,
)

BLENDER = find_blender()
REF_MOPPET = REPO_ROOT.parent / "moppet"
OUT_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal02"
BLENDER_ORACLE_SCRIPT = REPO_ROOT / "benchmarks" / "hair" / "_render_goal02_cycles_oracle.py"


def _make_camera(W: int = 512, H: int = 512, cam_pos=(0.0, -0.65, 1.56), target=(0.0, 0.0, 1.56), f_px: float = 900.0):
    c = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - c; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ c
    K = np.array([[f_px, 0.0, W * 0.5], [0.0, f_px, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return {"K": K, "R": R, "t": t, "width": W, "height": H, "cam_pos": c}


def _build_oracles() -> dict[str, dict[str, Any]]:
    oracles: dict[str, dict[str, Any]] = {}

    # 1. Single vertical straight fiber (P=16 knots, 14 cm long, radius 2.0 mm -> ~5.5 px wide)
    z1 = np.linspace(1.63, 1.49, 16, dtype=np.float32)
    s1 = np.stack([np.zeros_like(z1), np.zeros_like(z1), z1], axis=-1)[None, :, :]
    oracles["oracle_01_straight_fiber"] = {
        "strands": s1,
        "root_radius_m": 0.0020,
        "tip_radius_m": 0.0020,
        "color_srgb": np.array([0.85, 0.68, 0.42], dtype=np.float32),
        "cam": _make_camera(512, 512, (0.0, -0.65, 1.56), (0.0, 0.0, 1.56), 900.0),
    }

    # 2. Crossed fibers (front horizontal fiber at y=-0.015 red-gold, back vertical fiber at y=+0.015 cool-blue)
    t_lin = np.linspace(-0.07, 0.07, 16, dtype=np.float32)
    f_front = np.stack([t_lin, np.full_like(t_lin, -0.015), np.full_like(t_lin, 1.56)], axis=-1)
    f_back = np.stack([np.zeros_like(t_lin), np.full_like(t_lin, 0.015), 1.56 + t_lin], axis=-1)
    s2 = np.stack([f_front, f_back], axis=0)
    oracles["oracle_02_crossed_fibers"] = {
        "strands": s2,
        "root_radius_m": 0.0022,
        "tip_radius_m": 0.0022,
        "strand_colors_srgb": np.array([[0.90, 0.35, 0.25], [0.25, 0.55, 0.90]], dtype=np.float32),
        "cam": _make_camera(512, 512, (0.0, -0.65, 1.56), (0.0, 0.0, 1.56), 900.0),
    }

    # 3. Overlapping curved locks (64 strands in 2 overlapping wavy ribbons)
    rng = np.random.default_rng(2026)
    n_s, P = 64, 16
    u = np.linspace(0.0, 1.0, P, dtype=np.float32)
    s3 = np.zeros((n_s, P, 3), dtype=np.float32)
    for i in range(n_s):
        lock = i // 32
        x0 = (-0.025 if lock == 0 else 0.015) + rng.normal(0.0, 0.006)
        y0 = (-0.012 if lock == 0 else 0.008) + rng.normal(0.0, 0.003)
        z0 = 1.64 + rng.normal(0.0, 0.004)
        phase = 0.0 if lock == 0 else 1.4
        s3[i, :, 0] = x0 + (0.018 if lock == 0 else -0.020) * u + 0.009 * np.sin(2.0 * math.pi * u + phase)
        s3[i, :, 1] = y0 + 0.004 * np.cos(1.5 * math.pi * u)
        s3[i, :, 2] = z0 - 0.16 * u
    oracles["oracle_03_overlapping_locks"] = {
        "strands": s3,
        "root_radius_m": 0.0008,
        "tip_radius_m": 0.0003,
        "color_srgb": np.array([0.82, 0.72, 0.54], dtype=np.float32),
        "cam": _make_camera(512, 512, (0.0, -0.65, 1.56), (0.0, 0.0, 1.56), 900.0),
    }

    # 4. Known analytic scalp groom on Vela head mesh (2,048 draped strands pinned at d_head=0.0mm)
    scalp_p = REF_MOPPET / "out" / "hair_v2_vela" / "00_base" / "canonical_scalp.npz"
    if scalp_p.exists():
        sd = np.load(str(scalp_p), allow_pickle=True)
        from moppet.hair.canonical_scalp import CanonicalScalpMap
        uv_g = sd["uv_occupancy_grid"]
        scalp = CanonicalScalpMap(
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
            gender="female",
        )
        roots, norms, _ = sample_canonical_follicles(scalp, 2048, seed=2026, stratified_guides=True)
        hc = scalp.head_center
        u = np.linspace(0.0, 1.0, 16, dtype=np.float32)
        s4 = np.zeros((2048, 16, 3), dtype=np.float32)
        for i in range(2048):
            r0 = roots[i]
            n0 = norms[i]
            # Sweep gently outward by 1.2cm then drape straight down past ears cleanly
            side_sign = 1.0 if r0[0] >= hc[0] else -1.0
            lat = np.array([side_sign * 0.015, 0.012, 0.0], dtype=np.float32)
            for k, uk in enumerate(u):
                loft = (1.0 - math.exp(-4.0 * uk)) * (0.014 * n0 + lat)
                drop = np.array([0.0, 0.0, -0.17 * (uk ** 1.25)], dtype=np.float32)
                s4[i, k] = r0 + loft + drop
            s4[i, 0] = r0  # exact 0.000mm root pin
        oracles["oracle_04_known_groom"] = {
            "strands": s4,
            "root_radius_m": 0.00075,
            "tip_radius_m": 0.00030,
            "color_srgb": np.array([0.82, 0.72, 0.56], dtype=np.float32),
            "cam": _make_camera(512, 512, (0.0, -0.85, float(hc[2])), tuple(hc.tolist()), 1100.0),
            "head_center": hc,
        }

    return oracles


def _render_gaussian_tracks(
    oracle: dict[str, Any],
    *,
    unlit: bool = True,
    pixel_center_offset: float = 0.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    strands_np = oracle["strands"].astype(np.float32)
    N, P, _ = strands_np.shape
    n_seg = P - 1
    strands_t = torch.from_numpy(strands_np).to(device)
    cam = oracle["cam"]
    W, H = int(cam["width"]), int(cam["height"])
    K_np = cam["K"].copy()
    # Apply optional pixel-center alignment shift to test exact subpixel alignment with Cycles
    K_np[0, 2] -= pixel_center_offset
    K_np[1, 2] -= pixel_center_offset
    K_t = torch.from_numpy(K_np.astype(np.float32)).to(device)
    R_t = torch.from_numpy(cam["R"].astype(np.float32)).to(device)
    t_t = torch.from_numpy(cam["t"].astype(np.float32)).to(device)
    bg = torch.zeros((H, W, 3), device=device, dtype=torch.float32)
    hd = torch.full((H, W), 10.0, device=device, dtype=torch.float32)

    if "strand_colors_srgb" in oracle:
        c_srgb = torch.from_numpy(oracle["strand_colors_srgb"]).to(device).unsqueeze(1).expand(N, n_seg, 3).reshape(-1, 3)
    else:
        c_srgb = torch.from_numpy(oracle["color_srgb"]).to(device).view(1, 3).expand(N * n_seg, 3)
    c_lin = torch.where(c_srgb <= 0.04045, c_srgb / 12.92, ((c_srgb + 0.055) / 1.055).pow(2.4))

    r_root = float(oracle["root_radius_m"])
    r_tip = float(oracle["tip_radius_m"])

    # Track 2: Cylindrical 3DGS
    cyl = strands_to_cylindrical_gaussians(strands_t, root_radius_m=r_root, tip_radius_m=r_tip, length_scale=0.58)
    xy2, z2, con2, rad2, _ = project_cylindrical_gaussians(cyl, K_t, R_t, t_t, W, H, eps_2d=0.10)
    op2 = torch.full((N * n_seg,), 0.92, device=device, dtype=torch.float32)

    # Track 3: Bishop-Frame Ribbon 3DGS
    bish = strands_to_bishop_coupled_gaussians(strands_t, root_radius_m=r_root, tip_radius_m=r_tip, length_scale=0.58)
    xy3, z3, con3, rad3, _ = project_bishop_coupled_gaussians(bish, K_t, R_t, t_t, W, H, eps_2d=0.10)
    op3 = torch.full((N * n_seg,), 0.92, device=device, dtype=torch.float32)

    if unlit:
        rgb2 = c_srgb
        rgb3 = c_srgb
    else:
        rig = GaussianHairLightRig(
            lights=[StudioLight(direction=(0.35, -0.75, 0.55), color=(1.0, 1.0, 1.0), intensity=1.10)],
            ambient_intensity=0.25,
            exposure=1.0,
        )
        hc_t = torch.from_numpy(oracle.get("head_center", strands_np.mean(axis=(0, 1))).astype(np.float32)).to(device)
        t_dir, t_ms = compute_hair_transmittance_multi_light(strands_t, hc_t, rig)
        cam_pos_t = torch.from_numpy(cam["cam_pos"].astype(np.float32)).to(device)
        rough = torch.full((N * n_seg,), 0.28, device=device, dtype=torch.float32)
        rgb2 = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, c_lin, rough, cam_pos_t, rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
        rgb3 = compute_gaussian_hair_scattering(bish.means, bish.tangents, c_lin, rough, cam_pos_t, rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)

    with torch.no_grad():
        im2, a2 = rasterize_cylindrical_hair(xy2, z2, con2, rgb2, op2, rad2, bg, hd, head_margin=0.002, depth_tau=0.001)
        im3, a3 = rasterize_cylindrical_hair(xy3, z3, con3, rgb3, op3, rad3, bg, hd, head_margin=0.002, depth_tau=0.001)

    return {
        "gaussian": ((im2.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8), a2.clamp(0, 1).cpu().numpy().astype(np.float32)),
        "bishop": ((im3.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8), a3.clamp(0, 1).cpu().numpy().astype(np.float32)),
    }


def _write_blender_oracle_renderer() -> None:
    code = r'''import json, math, sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix

args = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(Path(args[0]).read_text(encoding="utf-8"))
out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type in ("OPTIX", "CUDA"))
except Exception:
    scene.cycles.device = "CPU"
scene.cycles.samples = int(cfg.get("samples", 32))
scene.cycles.use_denoising = False
if hasattr(scene, "cycles_curves"):
    scene.cycles_curves.shape = "THICK"
    scene.cycles_curves.subdivisions = 2
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0

world = bpy.data.worlds.new("OracleWorld")
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
bg.inputs["Strength"].default_value = 0.0
scene.world = world

for item in cfg["oracles"]:
    # Clear objects
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for dt in list(bpy.data.curves):
        bpy.data.curves.remove(dt)
    for m in list(bpy.data.materials):
        bpy.data.materials.remove(m)

    d = np.load(item["npz"])
    strands = d["strands"].astype(np.float32)  # (N, P, 3)
    colors_srgb = d["colors_srgb"].astype(np.float32)  # (N, 3)
    N, P, _ = strands.shape
    r_root = float(item["root_radius_m"])
    r_tip = float(item["tip_radius_m"])

    # Convert sRGB to linear for Blender Emission/Principled Hair
    c_lin = np.where(colors_srgb <= 0.04045, colors_srgb / 12.92, np.power((colors_srgb + 0.055) / 1.055, 2.4))

    cdata = bpy.data.curves.new(item["name"], type="CURVE")
    cdata.dimensions = "3D"
    cdata.bevel_depth = 1.0
    cdata.bevel_resolution = 2
    cdata.resolution_u = 1
    t_lin = np.linspace(0.0, 1.0, P, dtype=np.float32)
    rads = r_root * (1.0 - t_lin ** 1.35) + r_tip * (t_lin ** 1.35)

    for i in range(N):
        sp = cdata.splines.new("POLY")
        sp.points.add(P - 1)
        pts = np.concatenate([strands[i], np.ones((P, 1), np.float32)], axis=1).ravel()
        sp.points.foreach_set("co", pts)
        sp.points.foreach_set("radius", rads)
    cobj = bpy.data.objects.new(item["name"], cdata)
    scene.collection.objects.link(cobj)

    # Material per unique color (supports 2-color crossed fibers cleanly!)
    uniq_cols, inv_idx = np.unique(np.round(c_lin, 4), axis=0, return_inverse=True)
    for ui, col_u in enumerate(uniq_cols):
        mat = bpy.data.materials.new(f"OracleMat_{ui}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        if item["unlit"]:
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = (float(col_u[0]), float(col_u[1]), float(col_u[2]), 1.0)
            em.inputs["Strength"].default_value = 1.0
            nt.links.new(em.outputs["Emission"], out_n.inputs["Surface"])
        else:
            ph = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
            ph.model = "CHIANG"
            ph.parametrization = "COLOR"
            ph.inputs["Color"].default_value = (float(col_u[0]), float(col_u[1]), float(col_u[2]), 1.0)
            ph.inputs["Roughness"].default_value = 0.28
            ph.inputs["Radial Roughness"].default_value = 0.30
            nt.links.new(ph.outputs["BSDF"], out_n.inputs["Surface"])
        cobj.data.materials.append(mat)
    for i, sp in enumerate(cdata.splines):
        sp.material_index = int(inv_idx[i])
    if not item["unlit"]:
        # Shared directional sun light matching GaussianHairLightRig
        ld = bpy.data.lights.new("KeySun", type="SUN")
        ld.energy = 2.5
        lobj = bpy.data.objects.new("KeySun", ld)
        scene.collection.objects.link(lobj)
        from mathutils import Vector
        lobj.rotation_euler = Vector((-0.35, 0.75, -0.55)).to_track_quat("-Z", "Y").to_euler()
        bg.inputs["Color"].default_value = (0.25, 0.25, 0.25, 1.0)
        bg.inputs["Strength"].default_value = 1.0
    else:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs["Strength"].default_value = 0.0

    # Exact OpenCV camera (corner convention matching render_studio_bald.py)
    W, H = int(item["width"]), int(item["height"])
    K = np.asarray(item["K"], dtype=np.float64)
    R = np.asarray(item["R"], dtype=np.float64)
    t = np.asarray(item["t"], dtype=np.float64)
    R_c2w = R.T
    t_c2w = -R_c2w @ t
    R_bl = R_c2w @ np.diag([1.0, -1.0, -1.0])
    M = np.eye(4); M[:3, :3] = R_bl; M[:3, 3] = t_c2w

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = 36.0
    cam_d.lens = float(K[0, 0] * 36.0 / float(W))
    off = 0.5 if item.get("pixel_center_convention", "corner") == "center" else 0.0
    cam_d.shift_x = float((W * 0.5 - (K[0, 2] + off)) / W)
    cam_d.shift_y = float(((K[1, 2] + off) - H * 0.5) / W)
    cam_o = bpy.data.objects.new("Cam", cam_d)
    cam_o.matrix_world = Matrix(M.tolist())
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.filepath = str(out_dir / f"{item['tag']}.png")
    bpy.ops.render.render(write_still=True)
'''
    BLENDER_ORACLE_SCRIPT.write_text(code, encoding="utf-8")


def _compare_pair(rgb_a: np.ndarray, a_a: np.ndarray, rgb_b: np.ndarray, a_b: np.ndarray) -> dict[str, float]:
    ma = a_a > 0.35
    mb = a_b > 0.35
    inter = int((ma & mb).sum())
    union = int((ma | mb).sum())
    iou = float(inter) / float(max(union, 1)) if union > 0 else 1.0
    # Centroid shift in pixels
    ys_a, xs_a = np.nonzero(ma)
    ys_b, xs_b = np.nonzero(mb)
    dx = float(xs_b.mean() - xs_a.mean()) if (len(xs_a) > 0 and len(xs_b) > 0) else 0.0
    dy = float(ys_b.mean() - ys_a.mean()) if (len(ys_a) > 0 and len(ys_b) > 0) else 0.0
    width_ratio = float(mb.sum()) / float(max(ma.sum(), 1))
    ov = ma & mb
    if int(ov.sum()) > 10:
        de00 = float(np.median(ciede2000(srgb_u8_to_lab(rgb_a)[ov], srgb_u8_to_lab(rgb_b)[ov])))
    else:
        de00 = 99.0
    return {
        "silhouette_iou": round(iou, 4),
        "centroid_dx_px": round(dx, 3),
        "centroid_dy_px": round(dy, 3),
        "area_ratio_b_over_a": round(width_ratio, 4),
        "common_dE00_med": round(de00, 3),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_blender_oracle_renderer()
    oracles = _build_oracles()

    # Save oracle NPZs & render Cycles unlit + shaded (both legacy corner & center-aligned!)
    bl_jobs = []
    for name, o in oracles.items():
        strands = o["strands"]
        N = strands.shape[0]
        cols = o["strand_colors_srgb"] if "strand_colors_srgb" in o else np.broadcast_to(o["color_srgb"], (N, 3)).copy()
        npz_p = OUT_DIR / f"{name}.npz"
        np.savez(str(npz_p), strands=strands, colors_srgb=cols)
        cam = o["cam"]
        for mode_tag, unlit, pconv in (
            ("unlit_corner", True, "corner"),
            ("unlit_center", True, "center"),
            ("shaded_center", False, "center"),
        ):
            bl_jobs.append({
                "name": name,
                "tag": f"{name}_cycles_{mode_tag}",
                "npz": str(npz_p),
                "root_radius_m": o["root_radius_m"],
                "tip_radius_m": o["tip_radius_m"],
                "unlit": unlit,
                "pixel_center_convention": pconv,
                "width": cam["width"],
                "height": cam["height"],
                "K": cam["K"].tolist(),
                "R": cam["R"].tolist(),
                "t": cam["t"].tolist(),
            })

    cfg_p = OUT_DIR / "_blender_oracles_in.json"
    cfg_p.write_text(json.dumps({"out_dir": str(OUT_DIR), "samples": 32, "oracles": bl_jobs}, indent=2), encoding="utf-8")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    proc = subprocess.run(
        [str(BLENDER), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(BLENDER_ORACLE_SCRIPT), "--", str(cfg_p)],
        capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0:
        print(proc.stdout[-1500:], proc.stderr[-1500:])
        raise RuntimeError(f"Blender oracle render failed (rc={proc.returncode})")

    # Render Track 2 & Track 3 on exact same frozen curves & build parity matrix + comparison sheet
    parity: dict[str, Any] = {}
    sheet_rows = []
    S = 256
    for name, o in oracles.items():
        g_unlit = _render_gaussian_tracks(o, unlit=True, pixel_center_offset=0.0)
        g_shaded = _render_gaussian_tracks(o, unlit=False, pixel_center_offset=0.0)

        def _load_rgba(tag: str):
            im = cv2.imread(str(OUT_DIR / f"{name}_cycles_{tag}.png"), cv2.IMREAD_UNCHANGED)
            rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
            alp = im[..., 3].astype(np.float32) / 255.0
            # Premultiply onto black bg to match GaussianHair black bg
            rgb_comp = (rgb.astype(np.float32) * alp[..., None]).round().astype(np.uint8)
            return rgb_comp, alp

        c_u_cor_rgb, c_u_cor_a = _load_rgba("unlit_corner")
        c_u_ctr_rgb, c_u_ctr_a = _load_rgba("unlit_center")
        c_sh_rgb, c_sh_a = _load_rgba("shaded_center")

        parity[name] = {
            "unlit_cycles_corner_vs_gaussian": _compare_pair(c_u_cor_rgb, c_u_cor_a, *g_unlit["gaussian"]),
            "unlit_cycles_center_vs_gaussian": _compare_pair(c_u_ctr_rgb, c_u_ctr_a, *g_unlit["gaussian"]),
            "unlit_cycles_center_vs_bishop": _compare_pair(c_u_ctr_rgb, c_u_ctr_a, *g_unlit["bishop"]),
            "unlit_gaussian_vs_bishop": _compare_pair(*g_unlit["gaussian"], *g_unlit["bishop"]),
            "shaded_cycles_vs_gaussian": _compare_pair(c_sh_rgb, c_sh_a, *g_shaded["gaussian"]),
            "shaded_cycles_vs_bishop": _compare_pair(c_sh_rgb, c_sh_a, *g_shaded["bishop"]),
        }

        # Build visual row: Cycles Unlit | Cyl 3DGS Unlit | Bishop 3DGS Unlit | Cycles Shaded | Cyl 3DGS Shaded | Diff(C-G)
        diff_im = np.clip(np.abs(c_u_ctr_rgb.astype(np.int16) - g_unlit["gaussian"][0].astype(np.int16)) * 3, 0, 255).astype(np.uint8)
        panels = [
            (f"{name}: Cycles Unlit", c_u_ctr_rgb),
            (f"Cyl 3DGS Unlit (IoU={parity[name]['unlit_cycles_center_vs_gaussian']['silhouette_iou']:.3f})", g_unlit["gaussian"][0]),
            (f"Bishop Unlit (IoU={parity[name]['unlit_cycles_center_vs_bishop']['silhouette_iou']:.3f})", g_unlit["bishop"][0]),
            (f"Cycles Shaded", c_sh_rgb),
            (f"Cyl Shaded (dE00={parity[name]['shaded_cycles_vs_gaussian']['common_dE00_med']:.2f})", g_shaded["gaussian"][0]),
            (f"3x|C-G| Unlit dx={parity[name]['unlit_cycles_center_vs_gaussian']['centroid_dx_px']:.2f}", diff_im),
        ]
        row_tiles = []
        for lbl, im in panels:
            tl = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (S, S), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tl, (0, 0), (S, 22), (18, 20, 28), -1)
            cv2.putText(tl, lbl[:42], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (240, 246, 255), 1, cv2.LINE_AA)
            row_tiles.append(tl)
        sheet_rows.append(np.hstack(row_tiles))

    grid = np.vstack(sheet_rows)
    hdr = np.full((38, grid.shape[1], 3), (16, 18, 24), np.uint8)
    cv2.putText(hdr, "Goal 02 Canonical Cross-Backend Oracle Parity (Frozen Geometry: Unlit vs Common Shaded)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 248, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT_DIR / "goal02_oracle_comparison_sheet.png"), np.vstack([hdr, grid]))
    (OUT_DIR / "goal02_parity_matrix.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    # 5. Controlled Cap-Off vs Cap-On ablation on frozen Vela Iter 5 125K strands (proving root_cap_obj.pass_index=6 fix!)
    vela_run = REPO_ROOT / "benchmarks" / "hair" / "runs" / "baseline_vela_iter5"
    vela_npz = vela_run / "02_track1_cycles" / "vela_iter5_track1_125k.npz"
    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    if vela_npz.exists() and (base_v2 / "step0_report.json").exists():
        rep0 = json.loads((base_v2 / "step0_report.json").read_text(encoding="utf-8"))
        scalp_d = np.load(str(base_v2 / "canonical_scalp.npz"), allow_pickle=True)
        from moppet.hair.canonical_scalp import CanonicalScalpMap, build_under_scalp_root_cap_mesh
        uv_g = scalp_d["uv_occupancy_grid"]
        sc_obj = CanonicalScalpMap(
            head_center=scalp_d["head_center"], scalp_verts_world=scalp_d["scalp_verts_world"],
            scalp_normals_world=scalp_d["scalp_normals_world"], scalp_uv=scalp_d["scalp_uv"],
            scalp_prob=scalp_d["scalp_prob"], scalp_faces=scalp_d["scalp_faces"],
            scalp_tri_weights=scalp_d["scalp_tri_weights"], full_vert_is_scalp=scalp_d["full_vert_is_scalp"],
            full_face_is_scalp=scalp_d["full_face_is_scalp"], uv_occupancy_grid=uv_g,
            uv_resolution=int(uv_g.shape[0]), scalp_surface_area_cm2=656.4,
            hairline_z_front=float(scalp_d["scalp_verts_world"][:, 2].min()),
            ear_pinna_mask=scalp_d["ear_pinna_mask"],
            hairline_feather=scalp_d["hairline_feather"] if "hairline_feather" in scalp_d else np.ones(len(scalp_d["scalp_verts_world"]), np.float32),
            gender="female",
        )
        cap_v, cap_f, cap_a = build_under_scalp_root_cap_mesh(sc_obj, offset_m=0.0012)
        cap_npz = OUT_DIR / "vela_iter5_root_cap_only.npz"
        np.savez(str(cap_npz), verts=cap_v, faces=cap_f, alpha=cap_a)

        cap_dir = OUT_DIR / "cap_ablation"
        cap_dir.mkdir(parents=True, exist_ok=True)
        bl_hair = REPO_ROOT / "blender" / "render_studio_hair_cycles.py"
        ab_res: dict[str, Any] = {}
        ab_imgs = []
        views_ab = ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head"]
        for tag, use_cap, cap_in_mask in (
            ("no_cap", False, False),
            ("cap_fixed_pass7", True, False),
            ("cap_legacy_pass5", True, True),
        ):
            cfg_ab = {
                "in_blend": rep0["aligned_blend"],
                "studio_cfg_json": rep0["studio_render_cfg"],
                "strands_npz": str(vela_npz),
                "root_cap_npz": str(cap_npz) if use_cap else None,
                "out_dir": str(cap_dir),
                "prefix": f"ab_{tag}",
                "view_names": views_ab,
                "samples": 24,
                "res": 512,
                "max_bounces": 16,
                "use_point_color": True,
                "hair_material": {
                    "root_radius_m": 0.000205,
                    "tip_radius_m": 0.000088,
                    "root_rgb_lin": [0.276, 0.226, 0.223],
                    "mid_rgb_lin": [0.476, 0.389, 0.384],
                    "tip_rgb_lin": [0.533, 0.436, 0.430],
                    "color_scale": [1.0, 1.0, 1.0],
                    "roughness": 0.24,
                    "radial_roughness": 0.34,
                    "coat": 0.05,
                    "cuticle_angle_deg": 2.0,
                    "random_color": 0.05,
                    "cap_in_hair_mask": cap_in_mask,
                },
            }
            in_j = cap_dir / f"_{tag}_in.json"
            out_j = cap_dir / f"_{tag}_out.json"
            in_j.write_text(json.dumps(cfg_ab, indent=2), encoding="utf-8")
            p_ab = subprocess.run(
                [str(BLENDER), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(bl_hair), "--", str(in_j), str(out_j)],
                capture_output=True, text=True, timeout=300,
            )
            if p_ab.returncode != 0:
                print(p_ab.stderr[-800:])
                raise RuntimeError(f"Cap ablation {tag} failed")
            ab_res[tag] = {}
            row_t = []
            for vn in views_ab:
                im = cv2.imread(str(cap_dir / f"ab_{tag}_{vn}.png"), cv2.IMREAD_COLOR)
                mk = cv2.imread(str(cap_dir / f"ab_{tag}_mask_{vn}.png"), 0).astype(np.float32) / 255.0
                ab_res[tag][vn] = {"mask_px_gt_035": int((mk > 0.35).sum()), "mean_alpha": round(float(mk.mean()), 5)}
                tl = cv2.resize(im, (320, 320), interpolation=cv2.INTER_AREA)
                cv2.rectangle(tl, (0, 0), (320, 24), (18, 20, 28), -1)
                cv2.putText(tl, f"{tag} | {vn[:8]} px={ab_res[tag][vn]['mask_px_gt_035']}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 246, 255), 1, cv2.LINE_AA)
                row_t.append(tl)
            ab_imgs.append(np.hstack(row_t))

        # Quantify exact mask inflation from legacy pass_index=5 vs fixed pass_index=7
        for vn in views_ab:
            px_no = ab_res["no_cap"][vn]["mask_px_gt_035"]
            px_p7 = ab_res["cap_fixed_pass7"][vn]["mask_px_gt_035"]
            px_p5 = ab_res["cap_legacy_pass5"][vn]["mask_px_gt_035"]
            ab_res.setdefault("mask_inflation_delta_px", {})[vn] = {
                "legacy_pass5_minus_nocap": px_p5 - px_no,
                "fixed_pass7_minus_nocap": px_p7 - px_no,
            }
        cv2.imwrite(str(OUT_DIR / "goal02_cap_ablation_sheet.png"), np.vstack(ab_imgs))
        parity["vela_iter5_cap_ablation"] = ab_res
        (OUT_DIR / "goal02_parity_matrix.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    print(json.dumps(parity, indent=2), flush=True)


if __name__ == "__main__":
    main()
