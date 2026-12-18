"""Render Studio Bare Head RGB + Exact View-Z Depth (.npy) for Custom Camera Lists (MIT).

Matches `render_studio_bald.py` and `render_studio_hair_cycles.py` 100% identically (same 7-light AgX
studio softbox rig, crew-neck tee, skin HSV lookdev, and view_pose), and renders beauty RGB + exact
camera-space View-Z depth `.npy` (1e6 on background) for any list of custom cameras `(name, K, R, t)`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_studio_bald import add_studio_crewneck_tee, apply_opencv_camera, enable_cycles_gpu


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out_p = Path(argv[1]) if len(argv) >= 2 else None
    OUT = Path(cfg["out_dir"]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)

    bald_cfg = json.loads(Path(cfg["studio_cfg_json"]).read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=cfg["in_blend"])
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT", "CURVES", "CURVE") or "hair" in o.name.lower():
            bpy.data.objects.remove(o, do_unlink=True)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    body = max(meshes, key=lambda o: len(o.data.vertices))
    hc = Vector(bald_cfg["head_center"])
    z_chin = float(bald_cfg["z_chin"])

    # Exact skin lookdev matching studio_bald & studio_hair_cycles
    sat = float(bald_cfg.get("skin_sat", 1.0))
    val = float(bald_cfg.get("skin_val", 1.0))
    hue = float(bald_cfg.get("skin_hue", 0.5))
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdfs = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]
        if not bsdfs:
            continue
        b = bsdfs[0]
        if any(k in mat.name.lower() for k in ("skin", "body", "head", "face")):
            if "Subsurface Weight" in b.inputs:
                b.inputs["Subsurface Weight"].default_value = float(bald_cfg.get("sss_weight", 0.20))
            if "Specular IOR Level" in b.inputs:
                sp = b.inputs["Specular IOR Level"]
                for lk in list(sp.links):
                    nt.links.remove(lk)
                sp.default_value = float(bald_cfg.get("spec_ior_level", 0.32))
            bc = b.inputs["Base Color"]
            if bc.is_linked and (abs(sat - 1.0) > 1e-4 or abs(val - 1.0) > 1e-4 or abs(hue - 0.5) > 1e-5):
                src_sock = bc.links[0].from_socket
                hsv = nt.nodes.new("ShaderNodeHueSaturation")
                hsv.inputs["Hue"].default_value = hue
                hsv.inputs["Saturation"].default_value = sat
                hsv.inputs["Value"].default_value = val
                nt.links.new(src_sock, hsv.inputs["Color"])
                nt.links.new(hsv.outputs["Color"], bc)

    if bald_cfg.get("tee", True):
        add_studio_crewneck_tee(
            body,
            z_chin - float(bald_cfg.get("collar_front_drop_m", 0.100)),
            z_chin - float(bald_cfg.get("collar_back_drop_m", 0.055)),
            tuple(bald_cfg.get("shirt_rgb", (0.048, 0.047, 0.056))),
            bald_cfg,
        )

    sc = bpy.context.scene
    backend = enable_cycles_gpu(sc, samples=int(cfg.get("samples", 24)))
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 4
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"

    world = bpy.data.worlds.new("StudioWorld")
    sc.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    wo = wnt.nodes.new("ShaderNodeOutputWorld")
    lp = wnt.nodes.new("ShaderNodeLightPath")
    bg_cam = wnt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*bald_cfg.get("world_cam_rgb", (0.145, 0.139, 0.145)), 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    bg_lit = wnt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (0.28, 0.28, 0.30, 1.0)
    bg_lit.inputs["Strength"].default_value = 0.38
    mix_w = wnt.nodes.new("ShaderNodeMixShader")
    wnt.links.new(lp.outputs["Is Camera Ray"], mix_w.inputs["Fac"])
    wnt.links.new(bg_lit.outputs["Background"], mix_w.inputs[1])
    wnt.links.new(bg_cam.outputs["Background"], mix_w.inputs[2])
    wnt.links.new(mix_w.outputs["Shader"], wo.inputs["Surface"])

    # Exact 7-light softbox rig matching render_studio_bald.py & render_studio_hair_cycles.py
    RIG = []
    le = float(bald_cfg.get("light_energy_scale", 1.0))
    per_light = bald_cfg.get("light_scale", {}) or {}
    rig_table = [
        ("Key", Vector((0.60, -0.95, 0.42)), 14.8, 0.95, (1.00, 0.96, 0.97)),
        ("Fill", Vector((-0.75, -0.80, 0.15)), 9.8, 1.25, (0.98, 0.97, 1.00)),
        ("SideKeyR", Vector((-0.95, 0.05, 0.35)), 9.2, 1.05, (1.00, 0.96, 0.97)),
        ("Clamshell", Vector((-0.10, -1.10, -0.20)), 2.0, 1.30, (1.00, 0.96, 0.98)),
        ("Top", Vector((0.00, -0.05, 0.92)), 16.8, 1.05, (1.00, 0.96, 0.97)),
        ("BackKeyL", Vector((0.65, 0.95, 0.42)), 39.0, 1.05, (1.00, 0.95, 0.95)),
        ("BackKeyR", Vector((-0.65, 0.95, 0.38)), 37.0, 1.10, (1.00, 0.95, 0.95)),
    ]
    for lname, off, en, sz, col in rig_table:
        ld = bpy.data.lights.new(lname, "AREA")
        ld.energy = en * le * float(per_light.get(lname, 1.0))
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = hc + off
        lo.rotation_euler = (hc - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        RIG.append((lo, off.copy()))
    BASE_ENERGY = {lo.name: lo.data.energy for lo, _ in RIG}

    def place_rig(cd: dict, vname: str) -> None:
        R_w2c = np.asarray(cd["R"], dtype=np.float64)
        C = -R_w2c.T @ np.asarray(cd["t"], dtype=np.float64)
        follow = bool(bald_cfg.get("rig_follow_camera", False))
        if follow:
            mirror = bool(bald_cfg.get("rig_mirror", False))
            phi = float(np.arctan2(C[0] - hc.x, -(C[1] - hc.y)))
        else:
            mirror = bool(bald_cfg.get("mirror_rig_for_plus_x_views", True)) and float(C[0]) > 0.15
            if vname in (bald_cfg.get("rig_mirror_views") or {}):
                mirror = bool(bald_cfg["rig_mirror_views"][vname])
            phi = 0.0
        cph, sph = float(np.cos(phi)), float(np.sin(phi))
        vg = float((bald_cfg.get("view_light_gain") or {}).get(vname, 1.0))
        for lo, off in RIG:
            lo.data.energy = BASE_ENERGY[lo.name] * vg
            ox = -off.x if mirror else off.x
            o = Vector((ox * cph - off.y * sph, ox * sph + off.y * cph, off.z))
            lo.location = hc + o
            lo.rotation_euler = (hc - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()

    ARM = body.find_armature()
    def apply_view_pose(vname: str) -> None:
        yaw = float(((bald_cfg.get("view_pose") or {}).get(vname) or {}).get("torso_yaw_deg", 0.0))
        if ARM is None:
            return
        pn = ARM.pose.bones.get("neck_01")
        ph = ARM.pose.bones.get("head")
        if pn is None or ph is None:
            return
        for pb in (pn, ph):
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, float(np.radians(yaw * 0.5)), 0.0)
        ARM.matrix_world = Matrix.Identity(4)
        bpy.context.view_layer.update()
        if abs(yaw) > 1e-6:
            ARM.matrix_world = ARM.data.bones["head"].matrix_local @ ph.matrix.inverted()
            bpy.context.view_layer.update()

    cam_d = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam

    res = int(cfg.get("res", 512))
    cams_list = cfg["cameras"]
    prefix = str(cfg.get("prefix", "bare"))
    results = {}

    for ci, cd in enumerate(cams_list):
        nm = cd["name"]
        apply_opencv_camera(cam, cd, res)
        apply_view_pose(cd.get("pose_view", nm))
        place_rig(cd, cd.get("pose_view", nm))
        out_png = OUT / f"{prefix}_{nm}.png"
        sc.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        results[nm] = {"rgb": str(out_png)}
        if (ci + 1) % 30 == 0 or ci == 0 or ci == len(cams_list) - 1:
            print(f"[bare_cams] beauty {ci+1}/{len(cams_list)}: {nm}", flush=True)

    if cfg.get("render_depth", True):
        m_z = bpy.data.materials.new("ExactViewZDepth")
        m_z.use_nodes = True
        nt_z = m_z.node_tree
        nt_z.nodes.clear()
        mo = nt_z.nodes.new("ShaderNodeOutputMaterial")
        em = nt_z.nodes.new("ShaderNodeEmission")
        cd_n = nt_z.nodes.new("ShaderNodeCameraData")
        nt_z.links.new(cd_n.outputs["View Z Depth"], em.inputs["Color"])
        nt_z.links.new(em.outputs["Emission"], mo.inputs["Surface"])

        for n in list(wnt.nodes):
            wnt.nodes.remove(n)
        wo2 = wnt.nodes.new("ShaderNodeOutputWorld")
        bg2 = wnt.nodes.new("ShaderNodeBackground")
        bg2.inputs["Color"].default_value = (1e6, 1e6, 1e6, 1.0)
        bg2.inputs["Strength"].default_value = 1.0
        wnt.links.new(bg2.outputs["Background"], wo2.inputs["Surface"])

        sc.cycles.samples = 1
        sc.cycles.use_denoising = False
        sc.cycles.max_bounces = 0
        sc.view_settings.view_transform = "Raw"
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_depth = "32"
        sc.render.image_settings.color_mode = "RGB"
        bpy.context.view_layer.material_override = m_z

        for ci, cd in enumerate(cams_list):
            nm = cd["name"]
            apply_opencv_camera(cam, cd, res)
            apply_view_pose(cd.get("pose_view", nm))
            exr_p = OUT / f"_tmp_{prefix}_{nm}.exr"
            sc.render.filepath = str(exr_p)
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(str(exr_p), check_existing=False)
            arr = np.asarray(img.pixels[:], dtype=np.float32).reshape(res, res, 4)
            z_map = np.flipud(arr[..., 0]).copy()
            z_map = np.where((z_map <= 1e-4) | (~np.isfinite(z_map)) | (z_map > 1e5), 1e6, z_map).astype(np.float32)
            npy_p = OUT / f"{prefix}_{nm}_depth.npy"
            np.save(npy_p, z_map)
            bpy.data.images.remove(img)
            try:
                exr_p.unlink()
            except OSError:
                pass
            results[nm]["depth_npy"] = str(npy_p)

    if out_p is not None:
        out_p.write_text(json.dumps({"results": results, "backend": backend}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
