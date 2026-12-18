"""Canonical headless Blender 5.3 Cycles OptiX offline reference render suite for AAA 2027 Digital Human QA.

Usage:
  blender -b --factory-startup --python-exit-code 1 --python render_aaa2027_suite.py -- cfg.json out.json

Renders (scalp hair strictly hidden for AAA2027_HEAD_NO_SCALP_HAIR):
  - 5 canonical lighting rigs: neutral_diffuse, hard_side, backlight, daylight, low_light
  - 7 canonical camera angles: front, 45_left, 45_right, profile_left, profile_right, back, closeup_eyes_lips
  - 4 diagnostic passes: clay, normal, albedo, wireframe
  - Optional expression/gaze/neck pose set: neutral, blink, squint, gaze_left, gaze_right,
    smile, frown, brow_raise, jaw_open, neck_turn
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


def _parse_args() -> tuple[Path, Path]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("Expected: render_aaa2027_suite.py -- cfg.json out.json")
    return Path(argv[0]), Path(argv[1])


def enable_cycles_gpu(scene: bpy.types.Scene, samples: int) -> str:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dt in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dt
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == dt]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == dt
                scene.render.engine = "CYCLES"
                scene.cycles.device = "GPU"
                scene.cycles.samples = int(samples)
                scene.cycles.use_denoising = True
                scene.cycles.max_bounces = 6
                scene.cycles.diffuse_bounces = 2
                scene.cycles.glossy_bounces = 3
                scene.cycles.transmission_bounces = 4
                scene.render.use_persistent_data = True
                return f"CYCLES_{dt}"
        except Exception:
            continue
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    return "CYCLES_CPU"


def load_asset(path: Path) -> None:
    if path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(path))


def hide_scalp_hair_and_clean_scene() -> tuple[bpy.types.Object, bpy.types.Object | None, Vector, float]:
    """Hide scalp hair (keeping brows, lashes, eyes, teeth, tongue, skin), clear lights/cameras, find head center."""
    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)
            continue
        nl = o.name.lower()
        is_scalp_hair = (
            o.type == "CURVES"
            or (
                ("hair" in nl or "scalp_groom" in nl or "bob" in nl or "strand" in nl)
                and not any(keep in nl for keep in ("brow", "lash", "vellus", "beard", "stubble", "peach"))
            )
        )
        if is_scalp_hair:
            o.hide_render = True
            o.hide_viewport = True

    meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    if not meshes:
        raise RuntimeError("No visible mesh objects found in asset")

    body = max(
        meshes,
        key=lambda o: (
            1 if any(k in o.name.lower() for k in ("body", "head", "skin", "vitruvian", "base")) else 0,
            len(o.data.vertices),
        ),
    )
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)

    # Compute accurate head center from eye objects if present, else top 14% of body Z
    eye_pts = []
    for o in meshes:
        if "iris" in o.name.lower() or "eye" in o.name.lower():
            if any(k in o.name.lower() for k in ("lash", "brow", "occ", "tear")):
                continue
            pts = np.array([(o.matrix_world @ v.co)[:] for v in o.data.vertices], dtype=np.float64)
            if len(pts):
                eye_pts.append(pts.mean(axis=0))

    b_pts = np.array([(body.matrix_world @ v.co)[:] for v in body.data.vertices], dtype=np.float64)
    z_max = float(b_pts[:, 2].max())
    z_min = float(b_pts[:, 2].min())
    body_h = z_max - z_min

    if eye_pts:
        ec = np.mean(eye_pts, axis=0)
        head_center = Vector((float(ec[0]), float(ec[1] + 0.035), float(ec[2] - 0.015)))
        head_h = max(0.20, min(0.28, (z_max - float(ec[2])) * 2.15))
    else:
        head_z = z_max - min(0.12, body_h * 0.45)
        top_pts = b_pts[b_pts[:, 2] >= z_max - 0.24]
        yc = float(np.median(top_pts[:, 1])) if len(top_pts) else float(np.median(b_pts[:, 1]))
        xc = float(np.median(top_pts[:, 0])) if len(top_pts) else 0.0
        head_center = Vector((xc, yc, head_z))
        head_h = 0.23

    return body, arm, head_center, head_h


def setup_world(scene: bpy.types.Scene, env_rgb: tuple[float, float, float], env_strength: float, bg_rgb: tuple[float, float, float]) -> None:
    if scene.world is None:
        scene.world = bpy.data.worlds.new("AAA2027World")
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


def clear_lights() -> None:
    for o in list(bpy.data.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)


def add_area_light(name: str, loc: Vector, target: Vector, energy: float, size: float, color: tuple[float, float, float]) -> bpy.types.Object:
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = float(energy)
    ld.size = float(size)
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
    return lo


def configure_lighting_rig(scene: bpy.types.Scene, hc: Vector, rig_name: str) -> None:
    clear_lights()
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    if rig_name == "neutral_diffuse":
        setup_world(scene, (0.30, 0.30, 0.31), 0.42, (0.15, 0.15, 0.155))
        add_area_light("Key", hc + Vector((0.55, -0.95, 0.40)), hc, 16.0, 1.00, (1.0, 0.99, 0.98))
        add_area_light("Fill", hc + Vector((-0.70, -0.85, 0.15)), hc, 11.5, 1.25, (0.98, 0.99, 1.0))
        add_area_light("Top", hc + Vector((0.0, -0.10, 0.95)), hc, 14.0, 1.10, (1.0, 1.0, 1.0))
        add_area_light("Clamshell", hc + Vector((0.0, -1.05, -0.25)), hc, 3.0, 1.20, (1.0, 0.99, 0.99))
        add_area_light("BackL", hc + Vector((0.65, 0.95, 0.38)), hc, 26.0, 1.05, (0.99, 0.99, 1.0))
        add_area_light("BackR", hc + Vector((-0.65, 0.95, 0.38)), hc, 26.0, 1.05, (0.99, 0.99, 1.0))
    elif rig_name == "hard_side":
        setup_world(scene, (0.04, 0.045, 0.055), 0.14, (0.04, 0.042, 0.048))
        add_area_light("RakingKey", hc + Vector((1.10, -0.30, 0.25)), hc, 42.0, 0.18, (1.0, 0.96, 0.90))
        add_area_light("WeakFill", hc + Vector((-0.90, -0.75, 0.05)), hc, 1.8, 1.10, (0.82, 0.90, 1.0))
    elif rig_name == "backlight":
        setup_world(scene, (0.06, 0.065, 0.075), 0.16, (0.05, 0.055, 0.065))
        add_area_light("StrongBackL", hc + Vector((0.45, 0.85, 0.20)), hc, 75.0, 0.35, (1.0, 0.94, 0.86))
        add_area_light("StrongBackR", hc + Vector((-0.45, 0.85, 0.20)), hc, 75.0, 0.35, (1.0, 0.94, 0.86))
        add_area_light("FrontFill", hc + Vector((0.0, -1.10, 0.10)), hc, 4.5, 1.20, (0.94, 0.96, 1.0))
    elif rig_name == "daylight":
        setup_world(scene, (0.45, 0.56, 0.78), 0.65, (0.22, 0.28, 0.38))
        add_area_light("SunKey", hc + Vector((0.85, -1.10, 0.95)), hc, 62.0, 0.25, (1.0, 0.95, 0.86))
        add_area_light("SkyFill", hc + Vector((-0.80, -0.60, 0.60)), hc, 14.0, 1.60, (0.78, 0.88, 1.0))
        add_area_light("GroundBounce", hc + Vector((0.0, -0.60, -0.80)), hc, 6.0, 1.50, (0.88, 0.82, 0.74))
    elif rig_name == "low_light":
        setup_world(scene, (0.015, 0.02, 0.03), 0.12, (0.015, 0.018, 0.024))
        add_area_light("WarmPractical", hc + Vector((0.60, -0.75, 0.35)), hc, 8.5, 0.45, (1.0, 0.78, 0.56))
        add_area_light("CoolMoonRim", hc + Vector((-0.75, 0.65, 0.45)), hc, 12.0, 0.60, (0.68, 0.82, 1.0))
        scene.view_settings.exposure = 0.6
    else:
        raise ValueError(f"Unknown lighting rig: {rig_name}")


def setup_camera(scene: bpy.types.Scene, hc: Vector, angle_name: str, res: int) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("AAA2027Cam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = 85.0
    cam_data.clip_start = 0.02
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("AAA2027Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    angle_specs = {
        "front": (0.0, 0.0, 0.82, Vector((0.0, 0.0, -0.01))),
        "45_left": (42.0, 0.0, 0.84, Vector((0.0, 0.0, -0.01))),
        "45_right": (-42.0, 0.0, 0.84, Vector((0.0, 0.0, -0.01))),
        "profile_left": (90.0, 0.0, 0.84, Vector((0.0, 0.0, -0.01))),
        "profile_right": (-90.0, 0.0, 0.84, Vector((0.0, 0.0, -0.01))),
        "back": (180.0, 0.0, 0.84, Vector((0.0, 0.0, -0.01))),
        "closeup_eyes_lips": (0.0, 0.0, 0.42, Vector((0.0, 0.0, -0.005))),
        "closeup_eyes": (8.0, 2.0, 0.34, Vector((0.0, 0.0, 0.022))),
        "closeup_mouth": (-6.0, -4.0, 0.34, Vector((0.0, 0.0, -0.042))),
    }
    yaw_deg, pitch_deg, dist, target_off = angle_specs[angle_name]
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    target = hc + target_off
    pos = target + Vector((
        math.sin(yaw) * math.cos(pitch) * dist,
        -math.cos(yaw) * math.cos(pitch) * dist,
        math.sin(pitch) * dist,
    ))
    cam_obj.location = pos
    cam_obj.rotation_euler = (target - pos).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    return cam_obj


def make_diagnostic_materials() -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}

    # Clay
    m_clay = bpy.data.materials.new("AAA2027_Clay")
    m_clay.use_nodes = True
    bsdf = next(n for n in m_clay.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.48, 0.46, 0.44, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.58
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    mats["clay"] = m_clay

    # World Normal visual ([-1,1] -> [0,1])
    m_nrm = bpy.data.materials.new("AAA2027_Normal")
    m_nrm.use_nodes = True
    nt = m_nrm.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vmath_mul = nt.nodes.new("ShaderNodeVectorMath")
    vmath_mul.operation = "SCALE"
    vmath_mul.inputs["Scale"].default_value = 0.5
    vmath_add = nt.nodes.new("ShaderNodeVectorMath")
    vmath_add.operation = "ADD"
    vmath_add.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs["Normal"], vmath_mul.inputs[0])
    nt.links.new(vmath_mul.outputs["Vector"], vmath_add.inputs[0])
    nt.links.new(vmath_add.outputs["Vector"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    mats["normal"] = m_nrm

    # Wireframe over clay
    m_wire = bpy.data.materials.new("AAA2027_Wireframe")
    m_wire.use_nodes = True
    nt = m_wire.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    wf = nt.nodes.new("ShaderNodeWireframe")
    wf.use_pixel_size = True
    wf.inputs["Size"].default_value = 0.85
    bsdf_c = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_c.inputs["Base Color"].default_value = (0.55, 0.53, 0.50, 1.0)
    bsdf_c.inputs["Roughness"].default_value = 0.65
    em_w = nt.nodes.new("ShaderNodeEmission")
    em_w.inputs["Color"].default_value = (0.04, 0.06, 0.10, 1.0)
    nt.links.new(wf.outputs["Fac"], mix.inputs["Fac"])
    nt.links.new(bsdf_c.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em_w.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    mats["wireframe"] = m_wire

    return mats


def render_albedo_pass(scene: bpy.types.Scene, out_file: Path) -> None:
    """Render unlit diffuse albedo pass by temporarily wiring each material's Base Color to Emission."""
    saved: list[tuple[bpy.types.Material, list[tuple[str, str, str, str]]]] = []
    temp_nodes: list[tuple[bpy.types.NodeTree, bpy.types.Node]] = []
    orig_vt = scene.view_settings.view_transform
    scene.view_settings.view_transform = "Standard"
    try:
        for mat in bpy.data.materials:
            if not mat or not mat.use_nodes or mat.name.startswith("AAA2027_"):
                continue
            nt = mat.node_tree
            out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if out is None or bsdf is None:
                continue
            orig_links = [(l.from_node.name, l.from_socket.name, l.to_node.name, l.to_socket.name) for l in out.inputs["Surface"].links]
            saved.append((mat, orig_links))
            em = nt.nodes.new("ShaderNodeEmission")
            temp_nodes.append((nt, em))
            bc = bsdf.inputs["Base Color"]
            if bc.is_linked:
                src = bc.links[0].from_socket
                nt.links.new(src, em.inputs["Color"])
            else:
                em.inputs["Color"].default_value = tuple(bc.default_value)
            for l in list(out.inputs["Surface"].links):
                nt.links.remove(l)
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        scene.render.filepath = str(out_file)
        bpy.ops.render.render(write_still=True)
    finally:
        for nt, node in temp_nodes:
            try:
                nt.nodes.remove(node)
            except Exception:
                pass
        for mat, orig_links in saved:
            nt = mat.node_tree
            for fn, fs, tn, ts in orig_links:
                if fn in nt.nodes and tn in nt.nodes:
                    nt.links.new(nt.nodes[fn].outputs[fs], nt.nodes[tn].inputs[ts])
        scene.view_settings.view_transform = orig_vt


def reset_pose_and_morphs(body: bpy.types.Object, arm: bpy.types.Object | None) -> None:
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data.shape_keys:
            for kb in o.data.shape_keys.key_blocks[1:]:
                kb.value = 0.0
    if arm and arm.pose:
        for pb in arm.pose.bones:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.location = (0.0, 0.0, 0.0)


def apply_expression_pose(body: bpy.types.Object, arm: bpy.types.Object | None, pose_name: str) -> None:
    reset_pose_and_morphs(body, arm)
    morph_sets: dict[str, dict[str, float]] = {
        "neutral": {},
        "blink": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
        "squint": {"eyeSquintLeft": 0.9, "eyeSquintRight": 0.9, "cheekSquintLeft": 0.5, "cheekSquintRight": 0.5},
        "smile": {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9, "cheekSquintLeft": 0.55, "cheekSquintRight": 0.55},
        "frown": {"browDownLeft": 0.9, "browDownRight": 0.9, "mouthFrownLeft": 0.7, "mouthFrownRight": 0.7},
        "brow_raise": {"browInnerUp": 0.95, "browOuterUpLeft": 0.85, "browOuterUpRight": 0.85},
        "asymmetric": {"mouthSmileLeft": 0.9, "browOuterUpLeft": 0.8, "eyeSquintRight": 0.7},
        "jaw_open": {"jawOpen": 0.85},
        "gaze_left": {"eyeLookOutLeft": 0.8, "eyeLookInRight": 0.8},
        "gaze_right": {"eyeLookInLeft": 0.8, "eyeLookOutRight": 0.8},
    }
    weights = morph_sets.get(pose_name, {})
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data.shape_keys:
            kbs = o.data.shape_keys.key_blocks
            for k, val in weights.items():
                if k in kbs:
                    kbs[k].value = float(val)
    if arm and arm.pose:
        if pose_name == "gaze_left":
            for bname in ("eye_l", "eye_r"):
                if bname in arm.pose.bones:
                    arm.pose.bones[bname].rotation_euler = (0.0, 0.0, math.radians(22.0))
        elif pose_name == "gaze_right":
            for bname in ("eye_l", "eye_r"):
                if bname in arm.pose.bones:
                    arm.pose.bones[bname].rotation_euler = (0.0, 0.0, math.radians(-22.0))
        elif pose_name == "neck_turn":
            if "neck_01" in arm.pose.bones:
                arm.pose.bones["neck_01"].rotation_euler = (math.radians(8.0), 0.0, math.radians(25.0))
            if "head" in arm.pose.bones:
                arm.pose.bones["head"].rotation_euler = (math.radians(-4.0), math.radians(6.0), math.radians(15.0))
    bpy.context.view_layer.update()


def main() -> None:
    t0 = time.perf_counter()
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    asset_path = Path(cfg["asset_path"]).resolve()
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = int(cfg.get("res", 512))
    samples = int(cfg.get("samples", 32))
    lighting_rigs = list(cfg.get("lighting_rigs", ["neutral_diffuse", "hard_side", "backlight", "daylight", "low_light"]))
    angles = list(cfg.get("angles", ["front", "45_left", "45_right", "profile_left", "profile_right", "back", "closeup_eyes_lips"]))
    passes = list(cfg.get("passes", ["clay", "normal", "albedo", "wireframe"]))
    expressions = list(cfg.get("expressions", []))

    load_asset(asset_path)
    scene = bpy.context.scene
    backend = enable_cycles_gpu(scene, samples)
    body, arm, hc, head_h = hide_scalp_hair_and_clean_scene()
    reset_pose_and_morphs(body, arm)

    rendered: dict[str, dict[str, str]] = {"lighting": {}, "angles": {}, "passes": {}, "expressions": {}}

    # 1. Five lighting rigs from front portrait
    cam = setup_camera(scene, hc, "front", res)
    for rig_name in lighting_rigs:
        configure_lighting_rig(scene, hc, rig_name)
        fp = out_dir / f"light_{rig_name}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        rendered["lighting"][rig_name] = str(fp)

    # 2. Multi-angle views under neutral diffuse
    configure_lighting_rig(scene, hc, "neutral_diffuse")
    for ang in angles:
        bpy.data.objects.remove(cam, do_unlink=True)
        cam = setup_camera(scene, hc, ang, res)
        fp = out_dir / f"angle_{ang}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        rendered["angles"][ang] = str(fp)

    # 3. Diagnostic passes (front + 45_left clay)
    bpy.data.objects.remove(cam, do_unlink=True)
    cam = setup_camera(scene, hc, "front", res)
    diag_mats = make_diagnostic_materials()
    for p_name in passes:
        fp = out_dir / f"pass_{p_name}.png"
        if p_name == "albedo":
            render_albedo_pass(scene, fp)
        else:
            scene.view_layers[0].material_override = diag_mats[p_name]
            if p_name == "normal":
                orig_vt = scene.view_settings.view_transform
                scene.view_settings.view_transform = "Standard"
                scene.render.filepath = str(fp)
                bpy.ops.render.render(write_still=True)
                scene.view_settings.view_transform = orig_vt
            else:
                scene.render.filepath = str(fp)
                bpy.ops.render.render(write_still=True)
            scene.view_layers[0].material_override = None
        rendered["passes"][p_name] = str(fp)

    # Also render raking clay 45_left to expose anatomical geometry
    if "clay" in passes:
        bpy.data.objects.remove(cam, do_unlink=True)
        cam = setup_camera(scene, hc, "45_left", res)
        configure_lighting_rig(scene, hc, "hard_side")
        scene.view_layers[0].material_override = diag_mats["clay"]
        fp = out_dir / "pass_clay_raking_45.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        scene.view_layers[0].material_override = None
        rendered["passes"]["clay_raking_45"] = str(fp)

    # 4. Optional expression poses
    if expressions:
        configure_lighting_rig(scene, hc, "neutral_diffuse")
        bpy.data.objects.remove(cam, do_unlink=True)
        cam = setup_camera(scene, hc, "front", res)
        for expr in expressions:
            apply_expression_pose(body, arm, expr)
            fp = out_dir / f"expr_{expr}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            rendered["expressions"][expr] = str(fp)
        reset_pose_and_morphs(body, arm)

    out_path.write_text(
        json.dumps(
            {
                "asset_path": str(asset_path),
                "backend": backend,
                "head_center": [round(float(x), 5) for x in hc],
                "head_height_m": round(float(head_h), 5),
                "res": res,
                "samples": samples,
                "rendered": rendered,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
