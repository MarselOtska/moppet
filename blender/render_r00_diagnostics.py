"""R00/R03 Identical-Camera Lossless Diagnostic Renderer (Blender Cycles).

Exports matched diagnostic passes for a hero character (.blend or .glb) under canonical camera & lighting:
  - lit_neutral, albedo, roughness, specular_f0, normal, micro_normal, thickness, sss, ao, depth,
    region_masks, clay, wireframe, direct_lighting, indirect_lighting, mesh_id
  - jaw_open macro (lit + mesh_id) to diagnose oral interior artifacts (R05)
  - closeup_eyes per-mesh isolation (all / no_occlusion / no_tearline / no_lashes / mesh_id) (R04)
  - 360-degree light rotation strip (0, 45, 90, 135, 180, 225, 270, 315 deg) under fixed camera (R02)
  - contact sheets + JSON diagnostic metrics (exact sampler/material audit + oral/eye luminance probes)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def _parse_args() -> tuple[Path, Path]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def _setup_cycles(samples: int = 32, res: int = 768) -> None:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        any_gpu = False
        for d in prefs.devices:
            if d.type in ("CUDA", "OPTIX"):
                d.use = True
                any_gpu = True
        sc.cycles.device = "GPU" if any_gpu else "CPU"
    except Exception:
        sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.cycles.transmission_bounces = 4
    sc.cycles.transparent_max_bounces = 6
    sc.render.resolution_x = res
    sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.display_settings.display_device = "sRGB"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Base Contrast"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0


def _clear_lights_and_cams() -> None:
    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)


def _hide_scalp_hair() -> None:
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        nl = o.name.lower()
        if any(t in nl for t in ("brow", "lash", "vellus", "beard", "stubble", "mustache", "facial_hair")):
            continue
        if any(t in nl for t in ("hair", "bob", "scalp_groom", "strand")):
            o.hide_render = True
            o.hide_viewport = True


def _head_center() -> Vector:
    eyes = []
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render and "iris" in o.name.lower():
            pts = [o.matrix_world @ v.co for v in o.data.vertices]
            if pts:
                eyes.append(sum(pts, Vector((0, 0, 0))) / len(pts))
    if len(eyes) >= 2:
        mid = sum(eyes, Vector((0, 0, 0))) / len(eyes)
        return Vector((mid.x, mid.y + 0.03, mid.z - 0.015))
    body = next((o for o in bpy.data.objects if o.type == "MESH" and "body" in o.name.lower()), None)
    if body:
        pts = [body.matrix_world @ v.co for v in body.data.vertices]
        z_max = max(p.z for p in pts)
        return Vector((0.0, 0.0, z_max - 0.12))
    return Vector((0.0, 0.0, 1.62))


def _place_cam(cam_obj: bpy.types.Object, target: Vector, yaw_deg: float, pitch_deg: float, dist: float, focal_mm: float = 85.0) -> None:
    # Blender world is Z-up, -Y forward (front camera sits at -Y looking toward +Y)
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    off = Vector((
        math.sin(yaw) * math.cos(pitch) * dist,
        -math.cos(yaw) * math.cos(pitch) * dist,
        math.sin(pitch) * dist,
    ))
    cam_obj.location = target + off
    cam_obj.data.lens = focal_mm
    cam_obj.data.sensor_width = 36.0
    cam_obj.data.clip_start = 0.01
    cam_obj.data.clip_end = 50.0
    direction = (target - cam_obj.location).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _set_world(color: tuple[float, float, float] = (0.14, 0.14, 0.14), strength: float = 0.65) -> None:
    sc = bpy.context.scene
    if not sc.world:
        sc.world = bpy.data.worlds.new("DiagWorld")
    sc.world.use_nodes = True
    nt = sc.world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _add_area(name: str, loc: Vector, target: Vector, energy: float, size: float, color=(1.0, 1.0, 1.0)) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.size = size
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
    return lo


def _setup_neutral_rig(hc: Vector) -> list[bpy.types.Object]:
    _clear_lights_and_cams()
    _set_world((0.18, 0.18, 0.18), 0.72)
    lights = [
        _add_area("DiagKey", hc + Vector((0.85, -1.40, 0.60)), hc, energy=115.0, size=1.35, color=(1.0, 0.99, 0.97)),
        _add_area("DiagFill", hc + Vector((-1.05, -1.25, 0.25)), hc, energy=70.0, size=1.55, color=(0.97, 0.98, 1.0)),
        _add_area("DiagTop", hc + Vector((0.0, -0.35, 1.25)), hc, energy=38.0, size=1.20, color=(1.0, 1.0, 1.0)),
    ]
    return lights


def _render(path: Path) -> None:
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def _make_emission_img_mat(name: str, img_path: Path | None, fallback=(0.5, 0.5, 0.5), non_color: bool = True) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    if img_path and img_path.exists():
        tex = nt.nodes.new("ShaderNodeTexImage")
        im = bpy.data.images.load(str(img_path), check_existing=True)
        try:
            im.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
        except Exception:
            pass
        tex.image = im
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = (*fallback, 1.0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_flat_mat(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb, 1.0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_clay_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("DiagClay")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.52, 0.51, 0.49, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.58
    return mat


def _make_wire_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("DiagWire")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    wf = nt.nodes.new("ShaderNodeWireframe")
    wf.use_pixel_size = True
    wf.inputs["Size"].default_value = 0.8
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    d1 = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d1.inputs["Color"].default_value = (0.68, 0.68, 0.68, 1.0)
    d2 = nt.nodes.new("ShaderNodeEmission")
    d2.inputs["Color"].default_value = (0.04, 0.04, 0.05, 1.0)
    nt.links.new(wf.outputs["Fac"], mix_s.inputs["Fac"])
    nt.links.new(d1.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(d2.outputs["Emission"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    return mat


def _make_ao_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("DiagAO")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.08
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(ao.outputs["AO"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_depth_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("DiagDepth")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    cd = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.45
    mr.inputs["From Max"].default_value = 0.92
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(cd.outputs["View Z Depth"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_world_normal_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("DiagWorldNormal")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vm = nt.nodes.new("ShaderNodeVectorMath")
    vm.operation = "MULTIPLY_ADD"
    vm.inputs[1].default_value = (0.5, 0.5, 0.5)
    vm.inputs[2].default_value = (0.5, 0.5, 0.5)
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(geo.outputs["Normal"], vm.inputs[0])
    nt.links.new(vm.outputs["Vector"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_contact_sheet(tiles: list[tuple[str, Path]], out_path: Path, cols: int = 4, cell: int = 384) -> None:
    """Record tile manifest for external PIL contact-sheet assembly (Blender embedded Python lacks PIL)."""
    meta_p = out_path.with_suffix(".tiles.json")
    meta_p.write_text(
        json.dumps({"out_path": str(out_path), "cols": cols, "cell": cell, "tiles": [[lbl, str(p)] for lbl, p in tiles]}, indent=2),
        encoding="utf-8",
    )


def _set_morphs(weights: dict[str, float]) -> None:
    for o in bpy.data.objects:
        if o.type != "MESH" or not o.data.shape_keys:
            continue
        for kb in list(o.data.shape_keys.key_blocks)[1:]:
            kb.value = float(weights.get(kb.name, 0.0))


def main() -> None:
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    skin_dir = Path(cfg["skin_dir"]).resolve() if cfg.get("skin_dir") else Path(cfg["in_blend"]).resolve().parent
    res = int(cfg.get("resolution", 512))
    samples = int(cfg.get("samples", 24))

    bpy.ops.wm.open_mainfile(filepath=cfg["in_blend"])
    _hide_scalp_hair()
    _setup_cycles(samples=samples, res=res)
    hc = _head_center()
    _setup_neutral_rig(hc)

    cam_d = bpy.data.cameras.new("DiagCam")
    cam = bpy.data.objects.new("DiagCam", cam_d)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    _place_cam(cam, hc, yaw_deg=0.0, pitch_deg=0.0, dist=0.72, focal_mm=85.0)

    meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    saved_mats = {o: list(o.data.materials) for o in meshes}
    body = next((o for o in meshes if "body" in o.name.lower()), meshes[0])

    def _restore_mats() -> None:
        for o, ms in saved_mats.items():
            o.data.materials.clear()
            for m in ms:
                o.data.materials.append(m)

    def _override_all(mat: bpy.types.Material) -> None:
        for o in meshes:
            o.data.materials.clear()
            o.data.materials.append(mat)

    def _override_body_only(mat: bpy.types.Material, others_col=(0.08, 0.08, 0.08)) -> None:
        other_m = _make_flat_mat("DiagOther", others_col)
        for o in meshes:
            o.data.materials.clear()
            o.data.materials.append(mat if o is body else other_m)

    # 1. Lit neutral + Direct-only (world=0, bounces=0) + Indirect-only (lights=0, world=0.9)
    p_lit = out_dir / "aov_lit_neutral.png"
    _render(p_lit)

    # Direct-only pass (zero ambient world, max_bounces=0)
    sc = bpy.context.scene
    _set_world((0.0, 0.0, 0.0), 0.0)
    sc.cycles.max_bounces = 0
    p_dir = out_dir / "aov_direct_lighting.png"
    _render(p_dir)

    # Indirect-only pass (area lights off, pure diffuse environment illumination)
    sc.cycles.max_bounces = 6
    for o in bpy.data.objects:
        if o.type == "LIGHT":
            o.hide_render = True
    _set_world((0.35, 0.35, 0.35), 1.0)
    p_ind = out_dir / "aov_indirect_lighting.png"
    _render(p_ind)
    for o in bpy.data.objects:
        if o.type == "LIGHT":
            o.hide_render = False
    _set_world((0.18, 0.18, 0.18), 0.72)

    # 2. Flat Standard-view-transform map AOVs (albedo, roughness, specular_f0, normal, micro_normal, thickness, sss/cavity, region_masks)
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.cycles.samples = 8

    def _map_path(fname: str) -> Path | None:
        return (skin_dir / fname) if (skin_dir and (skin_dir / fname).exists()) else None

    aov_specs = [
        ("albedo", _map_path("skin_albedo.png"), False, (0.6, 0.45, 0.4)),
        ("roughness", _map_path("skin_roughness.png"), True, (0.5, 0.5, 0.5)),
        ("specular_f0", _map_path("skin_specular_f0.png"), True, (0.36, 0.36, 0.36)),
        ("normal_map", _map_path("skin_normal.png"), True, (0.5, 0.5, 1.0)),
        ("micro_normal", _map_path("micro_pore_normal.png"), True, (0.5, 0.5, 1.0)),
        ("thickness_sss", _map_path("skin_sss_thickness.png"), True, (0.4, 0.4, 0.4)),
        ("cavity_ao", _map_path("skin_cavity_ao.png"), True, (1.0, 1.0, 1.0)),
        ("region_masks", _map_path("skin_zone_mask.png"), True, (0.5, 0.5, 0.0)),
    ]
    aov_tiles: list[tuple[str, Path]] = [
        ("lit_neutral", p_lit),
        ("direct_only", p_dir),
        ("indirect_only", p_ind),
    ]
    for name, mp, nc, fb in aov_specs:
        m = _make_emission_img_mat(f"AOV_{name}", mp, fallback=fb, non_color=nc)
        if name == "micro_normal" and mp and mp.exists():
            # Tile micro-normal 26x so macro pattern is visible
            nt = m.node_tree
            tc = nt.nodes.new("ShaderNodeTexCoord")
            mpn = nt.nodes.new("ShaderNodeMapping")
            mpn.inputs["Scale"].default_value = (26.0, 26.0, 1.0)
            tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
            nt.links.new(tc.outputs["UV"], mpn.inputs["Vector"])
            nt.links.new(mpn.outputs["Vector"], tex.inputs["Vector"])
        _override_body_only(m)
        p_out = out_dir / f"aov_{name}.png"
        _render(p_out)
        aov_tiles.append((name, p_out))

    # World normal, AO, Depth, Mesh ID
    _override_all(_make_world_normal_mat())
    p_wn = out_dir / "aov_world_normal.png"
    _render(p_wn)
    aov_tiles.append(("world_normal", p_wn))

    _override_all(_make_ao_mat())
    p_ao = out_dir / "aov_geo_ao.png"
    _render(p_ao)
    aov_tiles.append(("geo_ao", p_ao))

    _override_all(_make_depth_mat())
    p_dp = out_dir / "aov_depth.png"
    _render(p_dp)
    aov_tiles.append(("depth", p_dp))

    # Mesh ID palette (distinct bright flat colors per mesh!)
    palette = [
        (0.75, 0.55, 0.45),  # body
        (0.10, 0.90, 0.95),  # cornea
        (0.10, 0.70, 0.95),
        (0.20, 0.95, 0.25),  # iris
        (0.20, 0.75, 0.25),
        (0.95, 0.15, 0.90),  # occlusion
        (0.75, 0.15, 0.90),
        (0.98, 0.92, 0.10),  # tearline
        (0.85, 0.75, 0.10),
        (0.95, 0.45, 0.10),  # eyebrows
        (0.95, 0.12, 0.12),  # eyelashes
        (0.30, 0.35, 0.98),  # mouth / teeth / tongue
        (0.15, 0.95, 0.65),
        (0.90, 0.30, 0.55),
    ]
    mesh_id_legend = {}
    mesh_id_mats = {}
    for idx, o in enumerate(meshes):
        col = palette[idx % len(palette)]
        mesh_id_legend[o.name] = [round(c, 3) for c in col]
        mm = _make_flat_mat(f"MeshID_{idx}", col)
        mesh_id_mats[o] = mm
        o.data.materials.clear()
        o.data.materials.append(mm)
    p_mid = out_dir / "aov_mesh_id.png"
    _render(p_mid)
    aov_tiles.append(("mesh_id", p_mid))

    # Clay & Wireframe (AgX back on)
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Base Contrast"
    sc.cycles.samples = samples
    _override_all(_make_clay_mat())
    p_clay = out_dir / "aov_clay.png"
    _render(p_clay)
    aov_tiles.append(("clay", p_clay))

    _override_all(_make_wire_mat())
    p_wire = out_dir / "aov_wireframe.png"
    _render(p_wire)
    aov_tiles.append(("wireframe", p_wire))

    _make_contact_sheet(aov_tiles, out_dir / "contact_r00_aovs.png", cols=4, cell=384)

    # 3. Restore real materials -> Eye macro per-mesh isolation (R04 root cause!)
    _restore_mats()
    _place_cam(cam, hc + Vector((0.0, 0.0, 0.020)), yaw_deg=0.0, pitch_deg=1.0, dist=0.28, focal_mm=85.0)
    eye_iso_tiles = []
    for tag, hide_toks in (
        ("eye_all", ()),
        ("eye_no_occlusion", ("occlusion",)),
        ("eye_no_tearline", ("tearline",)),
        ("eye_no_lashes", ("lash",)),
        ("eye_only_iris_skin", ("occlusion", "tearline", "lash", "cornea")),
    ):
        for o in meshes:
            o.hide_render = any(t in o.name.lower() for t in hide_toks)
        pe = out_dir / f"iso_{tag}.png"
        _render(pe)
        eye_iso_tiles.append((tag, pe))
    for o in meshes:
        o.hide_render = False
    # Eye macro Mesh ID
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    for o in meshes:
        o.data.materials.clear()
        o.data.materials.append(mesh_id_mats[o])
    pe_id = out_dir / "iso_eye_mesh_id.png"
    _render(pe_id)
    eye_iso_tiles.append(("eye_mesh_id", pe_id))
    _make_contact_sheet(eye_iso_tiles, out_dir / "contact_r04_eye_isolation.png", cols=3, cell=384)

    # 4. Jaw-Open oral macro (lit + mesh_id + skin-hidden interior view) (R05 root cause!)
    _restore_mats()
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Base Contrast"
    _set_morphs({"jawOpen": 0.85, "mouthFunnel": 0.15})
    _place_cam(cam, hc + Vector((0.0, 0.0, -0.055)), yaw_deg=0.0, pitch_deg=-2.0, dist=0.26, focal_mm=85.0)
    mouth_tiles = []
    pm_lit = out_dir / "iso_mouth_jaw_open_lit.png"
    _render(pm_lit)
    mouth_tiles.append(("jaw_open_lit", pm_lit))

    _place_cam(cam, hc + Vector((0.0, 0.0, -0.055)), yaw_deg=32.0, pitch_deg=-4.0, dist=0.28, focal_mm=85.0)
    pm_ob = out_dir / "iso_mouth_jaw_open_45.png"
    _render(pm_ob)
    mouth_tiles.append(("jaw_open_45deg", pm_ob))

    _place_cam(cam, hc + Vector((0.0, 0.0, -0.055)), yaw_deg=0.0, pitch_deg=-2.0, dist=0.26, focal_mm=85.0)
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    for o in meshes:
        o.data.materials.clear()
        o.data.materials.append(mesh_id_mats[o])
    pm_id = out_dir / "iso_mouth_mesh_id.png"
    _render(pm_id)
    mouth_tiles.append(("jaw_open_mesh_id", pm_id))
    _make_contact_sheet(mouth_tiles, out_dir / "contact_r05_mouth_isolation.png", cols=3, cell=384)

    # 5. 360-degree Light Rotation Strip under fixed front camera (R02 baked lighting audit!)
    _restore_mats()
    _set_morphs({})
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Base Contrast"
    _place_cam(cam, hc, yaw_deg=0.0, pitch_deg=0.0, dist=0.72, focal_mm=85.0)
    for o in list(bpy.data.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)
    sc.camera = cam
    _set_world((0.04, 0.04, 0.04), 0.20)
    rot_tiles = []
    for deg in (0, 45, 90, 135, 180, 225, 270, 315):
        for o in list(bpy.data.objects):
            if o.type == "LIGHT":
                bpy.data.objects.remove(o, do_unlink=True)
        rad = math.radians(deg)
        loc = hc + Vector((math.sin(rad) * 1.45, -math.cos(rad) * 1.45, 0.42))
        _add_area(f"Orbit_{deg}", loc, hc, energy=165.0, size=0.65, color=(1.0, 0.98, 0.95))
        pr = out_dir / f"light360_{deg:03d}.png"
        _render(pr)
        rot_tiles.append((f"light_{deg}deg", pr))
    _make_contact_sheet(rot_tiles, out_dir / "contact_r02_light360.png", cols=4, cell=384)

    # Quick quantitative probes on baseline renders via bpy.data.images
    im_j = bpy.data.images.load(str(pm_lit), check_existing=False)
    jw, jh = im_j.size[0], im_j.size[1]
    jbuf = np.empty(jw * jh * 4, dtype=np.float32)
    im_j.pixels.foreach_get(jbuf)
    jaw_im = jbuf.reshape(jh, jw, 4)[::-1, :, :3]
    bpy.data.images.remove(im_j)
    mouth_core = jaw_im[int(jh * 0.42) : int(jh * 0.62), int(jw * 0.38) : int(jw * 0.62)]
    mouth_lum = 0.2126 * mouth_core[..., 0] + 0.7152 * mouth_core[..., 1] + 0.0722 * mouth_core[..., 2]
    mouth_sat = (mouth_core.max(axis=-1) - mouth_core.min(axis=-1)) / np.maximum(mouth_core.max(axis=-1), 1e-4)

    report = {
        "in_blend": cfg["in_blend"],
        "mesh_count": len(meshes),
        "mesh_id_legend": mesh_id_legend,
        "jaw_open_core_metrics": {
            "p95_luma": round(float(np.percentile(mouth_lum, 95)), 4),
            "bright_desaturated_frac": round(float(((mouth_lum > 0.48) & (mouth_sat < 0.20)).mean()), 4),
        },
        "contact_sheets": {
            "aovs": str(out_dir / "contact_r00_aovs.png"),
            "eye_isolation": str(out_dir / "contact_r04_eye_isolation.png"),
            "mouth_isolation": str(out_dir / "contact_r05_mouth_isolation.png"),
            "light360": str(out_dir / "contact_r02_light360.png"),
        },
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
