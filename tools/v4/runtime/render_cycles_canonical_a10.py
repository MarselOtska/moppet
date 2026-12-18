"""Plan V4 A10 — Canonical 64-Sample Blender 5.3 Cycles (AgX) Reference Renderer for WebGPU Parity.

Strictly matches `quality/aaa2027/v4/A00/canonical_scene.json`:
  - Renderer: Cycles GPU OptiX/CUDA (CPU fallback recorded explicitly), 64 samples, OpenImageDenoise
  - Color Management: Linear Rec.709 working space, AgX view transform (`AgX - None`), exposure 0.0
  - Camera: 1024x1024, 36 mm HORIZONTAL sensor, 85 mm focal length (23.913 deg HFOV),
    0.85 m portrait distance, target = midpoint(cornea_left, cornea_right) - (0, 0, 0.005) in Z-up.
  - Lighting: Matches Studio WebGPU 5-light positions/colors (`neutral_diffuse`, `hard_side`, `backlight`),
    converting Studio Y-up offsets `(dx, dy, dz)` to Blender Z-up `(dx, -dz, dy)`.

Usage:
  blender -b --factory-startup --python-exit-code 1 --python render_cycles_canonical_a10.py -- cfg.json out.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def _parse_args() -> tuple[Path, Path]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("Expected: render_cycles_canonical_a10.py -- cfg.json out.json")
    return Path(argv[0]), Path(argv[1])


def configure_cycles_canonical(scene: bpy.types.Scene, samples: int = 64, res: int = 1024) -> str:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.volume_bounces = 0
    scene.render.use_persistent_data = True

    backend = "CYCLES_CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dt in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dt
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == dt]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type == dt
                    scene.cycles.device = "GPU"
                    backend = f"CYCLES_{dt}"
                    break
            except Exception:
                continue
    except Exception:
        scene.cycles.device = "CPU"

    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - None"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0
    return backend


def _unlink(nt: bpy.types.NodeTree, sock) -> None:
    for lnk in list(sock.links):
        nt.links.remove(lnk)


def upgrade_imported_materials_for_cycles() -> None:
    """Fix glTF importer defaults (`Metallic=1` on eye overlays, `Sheen=1.0` & linked `Metallic` on skin)
    and configure physically based Cycles Random-Walk Skin SSS, IOR 1.376 cornea, and clean hair-card alpha."""
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        nl = obj.name.lower()
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or not mat.use_nodes:
                continue
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            ml = f"{mat.name} {nl}".lower()
            if "cornea" in ml:
                _unlink(nt, bsdf.inputs["Metallic"])
                _unlink(nt, bsdf.inputs["Roughness"])
                bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
                bsdf.inputs["Metallic"].default_value = 0.0
                bsdf.inputs["Roughness"].default_value = 0.010
                bsdf.inputs["IOR"].default_value = 1.376
                if "Transmission Weight" in bsdf.inputs:
                    bsdf.inputs["Transmission Weight"].default_value = 1.0
                if "Coat Weight" in bsdf.inputs:
                    bsdf.inputs["Coat Weight"].default_value = 0.5
                    bsdf.inputs["Coat Roughness"].default_value = 0.008
                if "Alpha" in bsdf.inputs:
                    bsdf.inputs["Alpha"].default_value = 1.0
                if hasattr(obj, "visible_shadow"):
                    obj.visible_shadow = False
            elif "eye_occlusion" in ml or "tearline" in ml:
                _unlink(nt, bsdf.inputs["Metallic"])
                _unlink(nt, bsdf.inputs["Roughness"])
                bsdf.inputs["Metallic"].default_value = 0.0
                if "occlusion" in ml:
                    bsdf.inputs["Base Color"].default_value = (0.12, 0.08, 0.07, 1.0)
                    bsdf.inputs["Roughness"].default_value = 0.9
                    if "Alpha" in bsdf.inputs:
                        bsdf.inputs["Alpha"].default_value = 0.04
                else:
                    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
                    bsdf.inputs["Roughness"].default_value = 0.02
                    bsdf.inputs["IOR"].default_value = 1.336
                    if "Transmission Weight" in bsdf.inputs:
                        bsdf.inputs["Transmission Weight"].default_value = 0.95
                    if "Alpha" in bsdf.inputs:
                        bsdf.inputs["Alpha"].default_value = 0.25
                if hasattr(obj, "visible_shadow"):
                    obj.visible_shadow = False
            elif "facial_hair" in ml or "brow" in ml or "lash" in ml:
                _unlink(nt, bsdf.inputs["Metallic"])
                bsdf.inputs["Metallic"].default_value = 0.0
                bsdf.inputs["Roughness"].default_value = 0.46
                if hasattr(obj, "visible_shadow"):
                    obj.visible_shadow = False
            elif "skin" in ml or "body" in ml:
                # Unlink glTF Metallic/Specular/Coat/Sheen overrides so skin is true dielectric (Metallic=0, Sheen=0.14)
                _unlink(nt, bsdf.inputs["Metallic"])
                bsdf.inputs["Metallic"].default_value = 0.0
                bsdf.inputs["IOR"].default_value = 1.40
                if "Specular IOR Level" in bsdf.inputs:
                    _unlink(nt, bsdf.inputs["Specular IOR Level"])
                    bsdf.inputs["Specular IOR Level"].default_value = 0.34
                if "Coat Weight" in bsdf.inputs:
                    _unlink(nt, bsdf.inputs["Coat Weight"])
                    bsdf.inputs["Coat Weight"].default_value = 0.06
                    bsdf.inputs["Coat Roughness"].default_value = 0.44
                if "Sheen Weight" in bsdf.inputs:
                    _unlink(nt, bsdf.inputs["Sheen Weight"])
                    bsdf.inputs["Sheen Weight"].default_value = 0.14
                    bsdf.inputs["Sheen Roughness"].default_value = 0.72
                if "Subsurface Weight" in bsdf.inputs:
                    bsdf.inputs["Subsurface Weight"].default_value = 0.26
                if "Subsurface Scale" in bsdf.inputs:
                    bsdf.inputs["Subsurface Scale"].default_value = 0.0085
                if "Subsurface Radius" in bsdf.inputs:
                    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.37, 0.21)
                try:
                    bsdf.subsurface_method = "RANDOM_WALK_SKIN"
                except Exception:
                    pass


def find_cornea_head_center() -> Vector:
    """Exact Studio `studio.js:146` headCenter: cornea midpoint shifted `(0, -0.015, -0.03)` in Y-up
    -> `(0, +0.030, -0.015)` in Blender Z-up (`y_z = -z_y, z_z = y_y`)."""
    centers = []
    for obj in bpy.data.objects:
        if obj.type == "MESH" and "cornea" in obj.name.lower():
            pts = np.array([(obj.matrix_world @ v.co)[:] for v in obj.data.vertices], dtype=np.float64)
            if len(pts):
                centers.append(0.5 * (pts.min(axis=0) + pts.max(axis=0)))
    if len(centers) >= 2:
        mid = np.mean(centers, axis=0)
        return Vector((float(mid[0]), float(mid[1] + 0.030), float(mid[2] - 0.015)))
    raise RuntimeError("Cornea meshes not found for canonical head_center")


def setup_world(scene: bpy.types.Scene, env_rgb: tuple[float, float, float], env_strength: float, bg_rgb: tuple[float, float, float]) -> None:
    if scene.world is None:
        scene.world = bpy.data.worlds.new("A10World")
    w = scene.world
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    mix = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.inputs["Color"].default_value = (*env_rgb, 1.0)
    bg_env.inputs["Strength"].default_value = float(env_strength)
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*bg_rgb, 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def hex_to_lin_rgb(hex_val: int) -> tuple[float, float, float]:
    s = (((hex_val >> 16) & 255) / 255.0, ((hex_val >> 8) & 255) / 255.0, (hex_val & 255) / 255.0)
    return tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in s)


def add_studio_light_zup(
    scene: bpy.types.Scene,
    name: str,
    hc: Vector,
    studio_dx: float,
    studio_dy: float,
    studio_dz: float,
    studio_intensity: float,
    hex_color: int,
    *,
    sun_angle_deg: float = 16.0,
    irrad_scale: float = 0.92,
) -> None:
    """Convert Studio Y-up directional light `(dx, dy, dz)` -> Blender Z-up SUN light (`W/m^2` irradiance)."""
    pos = Vector((hc.x + studio_dx, hc.y - studio_dz, hc.z + studio_dy))
    ld = bpy.data.lights.new(name, type="SUN")
    ld.angle = math.radians(float(sun_angle_deg))
    ld.energy = float(studio_intensity * irrad_scale)
    ld.color = hex_to_lin_rgb(hex_color)
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = pos
    lo.rotation_euler = (hc - pos).to_track_quat("-Z", "Y").to_euler()


def setup_lighting_rig(scene: bpy.types.Scene, rig_name: str, hc: Vector, *, irrad_scale: float = 0.92) -> None:
    for o in list(bpy.data.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)

    if rig_name == "neutral_diffuse":
        setup_world(scene, (0.94, 0.96, 1.0), 0.16, hex_to_lin_rgb(0x525458))
        add_studio_light_zup(scene, "Key", hc, 0.95, 0.65, 1.50, 1.55, 0xFFFCF9, sun_angle_deg=22.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "Fill", hc, -1.15, 0.25, 1.30, 1.12, 0xF7FAFF, sun_angle_deg=28.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "Rim", hc, 0.0, 1.25, -0.45, 0.45, 0xFFFFFF, sun_angle_deg=20.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "BackL", hc, 0.85, 0.45, -1.35, 0.30, 0xFFFAF6, sun_angle_deg=18.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "BackR", hc, -0.85, 0.45, -1.35, 0.30, 0xFFFAF6, sun_angle_deg=18.0, irrad_scale=irrad_scale)
    elif rig_name == "hard_side":
        setup_world(scene, (0.75, 0.82, 0.95), 0.06, hex_to_lin_rgb(0x1B1D22))
        add_studio_light_zup(scene, "Key", hc, 1.80, 0.35, 0.35, 3.20, 0xFFF4E8, sun_angle_deg=5.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "Fill", hc, -1.40, 0.10, 1.10, 0.28, 0xC8DCFF, sun_angle_deg=24.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "Rim", hc, 0.0, 1.00, -1.00, 0.22, 0xFFFFFF, sun_angle_deg=16.0, irrad_scale=irrad_scale)
    elif rig_name == "backlight":
        setup_world(scene, (0.78, 0.84, 0.95), 0.07, hex_to_lin_rgb(0x1F2228))
        add_studio_light_zup(scene, "Key", hc, 0.0, 0.20, 1.60, 0.55, 0xEDF2FF, sun_angle_deg=26.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "Fill", hc, -1.00, 0.10, 1.20, 0.25, 0xDCE6FF, sun_angle_deg=26.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "Rim", hc, 0.0, 1.10, -1.30, 1.60, 0xFFEED8, sun_angle_deg=12.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "BackL", hc, 0.55, 0.25, -1.45, 2.40, 0xFFE6C8, sun_angle_deg=10.0, irrad_scale=irrad_scale)
        add_studio_light_zup(scene, "BackR", hc, -0.55, 0.25, -1.45, 2.40, 0xFFE6C8, sun_angle_deg=10.0, irrad_scale=irrad_scale)
    else:
        raise ValueError(f"Unsupported rig {rig_name}")


def place_canonical_camera(
    scene: bpy.types.Scene,
    hc: Vector,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    dist_m: float = 0.85,
    tx: float = 0.0,
    tz: float = -0.005,
) -> bpy.types.Object:
    cam_obj = scene.camera
    if cam_obj is None:
        cam_d = bpy.data.cameras.new("CanonicalCam85mm")
        cam_d.sensor_fit = "HORIZONTAL"
        cam_d.sensor_width = 36.0
        cam_d.lens = 85.0
        cam_obj = bpy.data.objects.new("CanonicalCam85mm", cam_d)
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj
    # Studio convention: yaw>0 moves camera to +X (character left), front is -Y in Blender Z-up
    tgt = Vector((hc.x + tx, hc.y, hc.z + tz))
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    offset = Vector(
        (
            math.sin(yaw) * math.cos(pitch) * dist_m,
            -math.cos(yaw) * math.cos(pitch) * dist_m,
            math.sin(pitch) * dist_m,
        )
    )
    cam_obj.location = tgt + offset
    cam_obj.rotation_euler = (tgt - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    return cam_obj


def main() -> None:
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    glb_path = Path(cfg["glb_path"]).resolve()
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = int(cfg.get("samples", 64))
    res = int(cfg.get("resolution", 1024))
    irrad_scale = float(cfg.get("irrad_scale", 0.92))

    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    scene = bpy.context.scene
    backend = configure_cycles_canonical(scene, samples=samples, res=res)
    upgrade_imported_materials_for_cycles()
    hc = find_cornea_head_center()

    renders: dict[str, str] = {}
    shots = [
        ("cycles_front_neutral_diffuse", "neutral_diffuse", 0.0, 0.0, 0.85, 0.0, -0.005),
        ("cycles_front_hard_side", "hard_side", 0.0, 0.0, 0.85, 0.0, -0.005),
        ("cycles_front_backlight", "backlight", 0.0, 0.0, 0.85, 0.0, -0.005),
        ("cycles_closeup_eye_left", "neutral_diffuse", 0.0, 1.0, 0.20, 0.032, 0.024),
    ]
    for name, rig, yaw, pitch, dist, tx, tz in shots:
        setup_lighting_rig(scene, rig, hc, irrad_scale=irrad_scale)
        place_canonical_camera(scene, hc, yaw_deg=yaw, pitch_deg=pitch, dist_m=dist, tx=tx, tz=tz)
        fp = out_dir / f"{name}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        renders[name] = str(fp)

    payload = {
        "backend": backend,
        "samples": samples,
        "view_transform": scene.view_settings.view_transform,
        "resolution": [res, res],
        "focal_length_mm": 85.0,
        "sensor_width_mm": 36.0,
        "portrait_distance_m": 0.85,
        "head_center_zup": [round(float(x), 5) for x in hc],
        "renders": renders,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
