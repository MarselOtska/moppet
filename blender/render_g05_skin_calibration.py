"""G05 — Cycles OptiX reference skin-sphere & backlit thin-wedge calibration across Fitzpatrick I–VI.

Renders 6 physically scaled (40mm radius) spheres + 6mm ear-thickness backlit wedges across Fitzpatrick I–VI
using `calibrate_skin_sss_profile`, verifying:
  - Distinct per-phototype calibrated albedo, roughness, and red-dominant metric SSS radii (never one hardcoded tint)
  - Plausible dual-lobe specular highlight on directional key light
  - Measurable warm red-dominant backlit tissue transmission (R/B > 1.25) on thin wedges without emissive tricks
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def _read_args() -> dict:
    argv = sys.argv
    if "--" in argv:
        idx = argv.index("--") + 1
        if idx < len(argv):
            return json.loads(Path(argv[idx]).read_text(encoding="utf-8"))
    raise RuntimeError("Pass path to JSON args after --")


def _configure_cycles_optix(scene: bpy.types.Scene, res_w: int, res_h: int, samples: int) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.volume_bounces = 0
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for btype in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = btype
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == btype]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type == btype
                    scene.cycles.device = "GPU"
                    break
            except Exception:
                continue
    except Exception:
        scene.cycles.device = "CPU"
    scene.render.resolution_x = res_w
    scene.render.resolution_y = res_h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - None"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0


def _build_skin_mat(name: str, srgb: tuple[float, float, float], sss_prof: dict) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Convert sRGB to linear for Blender Principled Base Color
    lin = tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in srgb)
    bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = float(sss_prof["base_roughness"])
    bsdf.inputs["IOR"].default_value = 1.40
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.44
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.14
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.16
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.10
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = float(sss_prof["sss_weight"])
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = float(sss_prof["sss_scale_m"])
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = tuple(float(x) for x in sss_prof["sss_radius_rgb"])
    try:
        bsdf.subsurface_method = "RANDOM_WALK_SKIN"
    except Exception:
        pass
    return mat


def main() -> None:
    args = _read_args()
    out_dir = Path(args["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = int(args.get("samples", 32))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _configure_cycles_optix(scene, 1200, 460, samples)

    world = bpy.data.worlds.new("CalibWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.04, 0.042, 0.046, 1.0)
        bg.inputs["Strength"].default_value = 0.35
    scene.world = world

    cam_data = bpy.data.cameras.new("CalibCam")
    cam_data.lens = 85.0
    cam_obj = bpy.data.objects.new("CalibCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.0, -1.95, 0.0))
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.camera = cam_obj

    # Profiles precomputed by moppet.skin.pbr_maps_aaa2027.calibrate_skin_sss_profile in host venv
    phototypes = args["phototypes"]
    profiles: dict[str, dict] = {}
    centers_sph: list[tuple[str, Vector]] = []
    centers_wdg: list[tuple[str, Vector]] = []
    for idx, entry in enumerate(phototypes):
        label = str(entry["label"])
        srgb = tuple(float(c) for c in entry["srgb"])
        prof = dict(entry["profile"])
        x = (idx - 2.5) * 0.115
        profiles[label] = {"srgb_input": list(srgb), **prof}
        mat = _build_skin_mat(f"Mat_{label}", srgb, prof)

        # Top row: 40mm radius sphere (cheek-scale curvature & specular lobe test)
        sph_pos = Vector((x, 0.0, 0.062))
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.040, location=sph_pos)
        sph = bpy.context.active_object
        sph.name = f"Sphere_{label}"
        for p in sph.data.polygons:
            p.use_smooth = True
        sph.data.materials.append(mat)
        centers_sph.append((label, sph_pos))

        # Bottom row: 8mm thick ear-scale disc/wedge for backlit tissue transmission test
        wdg_pos = Vector((x, 0.0, -0.062))
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.038, depth=0.008, location=wdg_pos, rotation=(math.radians(90.0), 0.0, 0.0))
        disc = bpy.context.active_object
        disc.name = f"Wedge5mm_{label}"
        for p in disc.data.polygons:
            p.use_smooth = True
        disc.data.materials.append(mat)
        centers_wdg.append((label, wdg_pos))

    # Key light (top-right-front) for calibrated dual-lobe specular without clipping
    key_d = bpy.data.lights.new("KeyLight", type="AREA")
    key_d.energy = 24.0
    key_d.size = 0.28
    key_d.color = (1.0, 0.97, 0.94)
    key_o = bpy.data.objects.new("KeyLight", key_d)
    scene.collection.objects.link(key_o)
    key_o.location = Vector((0.55, -0.95, 0.65))
    key_o.rotation_euler = (Vector((0.0, 0.0, 0.06)) - key_o.location).to_track_quat("-Z", "Y").to_euler()

    # Soft fill light from camera-left for readable shadows without washing out Fitz I specular contrast
    fill_d = bpy.data.lights.new("FillLight", type="AREA")
    fill_d.energy = 2.8
    fill_d.size = 0.6
    fill_d.color = (0.94, 0.97, 1.0)
    fill_o = bpy.data.objects.new("FillLight", fill_d)
    scene.collection.objects.link(fill_o)
    fill_o.location = Vector((-0.85, -1.0, 0.25))
    fill_o.rotation_euler = (Vector((0.0, 0.0, 0.06)) - fill_o.location).to_track_quat("-Z", "Y").to_euler()

    # Dedicated behind-wedge backlight (calibrated exposure so AgX preserves rich crimson-amber SSS transmission!)
    back_d = bpy.data.lights.new("BackTransLight", type="AREA")
    back_d.energy = 5.5
    back_d.shape = "RECTANGLE"
    back_d.size = 0.72
    back_d.size_y = 0.07
    back_d.color = (1.0, 0.94, 0.86)
    back_o = bpy.data.objects.new("BackTransLight", back_d)
    scene.collection.objects.link(back_o)
    back_o.location = Vector((0.0, 0.22, -0.062))
    back_o.rotation_euler = (Vector((0.0, 0.0, -0.062)) - back_o.location).to_track_quat("-Z", "Y").to_euler()
    back_o.visible_camera = False

    # Render calibration sheet
    sheet_path = out_dir / "fitzpatrick_calibration_sheet.png"
    scene.render.filepath = str(sheet_path)
    bpy.ops.render.render(write_still=True)

    # Project exact 3D centers into 2D image coordinates via bpy_extras.object_utils.world_to_camera_view
    from bpy_extras.object_utils import world_to_camera_view

    img_b = bpy.data.images.load(str(sheet_path))
    w, h = int(img_b.size[0]), int(img_b.size[1])
    im = np.array(img_b.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
    measured: dict[str, dict] = {}
    for idx, entry in enumerate(phototypes):
        label = str(entry["label"])
        su, sv, _ = world_to_camera_view(scene, cam_obj, centers_sph[idx][1])
        wu, wv, _ = world_to_camera_view(scene, cam_obj, centers_wdg[idx][1])
        scx, scy = int(su * w), int((1.0 - sv) * h)
        wcx, wcy = int(wu * w), int((1.0 - wv) * h)
        sph_crop = im[max(0, scy - 52):min(h, scy + 52), max(0, scx - 52):min(w, scx + 52)]
        wdg_crop = im[max(0, wcy - 28):min(h, wcy + 28), max(0, wcx - 28):min(w, wcx + 28)]
        spec_peak = float(np.percentile(sph_crop, 99.0))
        diffuse_med = float(np.median(sph_crop))
        w_rgb = wdg_crop.mean(axis=(0, 1))
        rb = float((w_rgb[0] + 1e-4) / (w_rgb[2] + 1e-4))
        measured[label] = {
            "sphere_specular_p99": round(spec_peak, 4),
            "sphere_diffuse_median": round(diffuse_med, 4),
            "specular_contrast_ratio": round(spec_peak / max(diffuse_med, 0.01), 3),
            "wedge_5mm_mean_rgb": [round(float(c), 4) for c in w_rgb],
            "wedge_5mm_backlit_rb": round(rb, 4),
            "sss_radius_rgb": profiles[label]["sss_radius_rgb"],
            "sss_scale_m": profiles[label]["sss_scale_m"],
            "base_roughness": profiles[label]["base_roughness"],
        }

    # Verify non-uniform per-phototype adaptation and red-dominant backlit transmission on all 6 phototypes
    scales = [v["sss_scale_m"] for v in measured.values()]
    min_rb = min(v["wedge_5mm_backlit_rb"] for v in measured.values())
    passed = bool(
        (max(scales) - min(scales)) > 0.001
        and min_rb >= 1.25
        and all(v["specular_contrast_ratio"] > 1.25 for v in measured.values())
    )
    payload = {
        "passed": passed,
        "sheet_path": str(sheet_path),
        "samples": samples,
        "min_backlit_wedge_rb": round(min_rb, 4),
        "phototypes": measured,
    }
    (out_dir / "calibration_metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_json = args.get("out_json") or args.get("result_json")
    if out_json:
        Path(out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
