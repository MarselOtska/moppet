"""Calibrated Cycles OptiX/CUDA studio bare-head renderer (Vela Marr gold-standard look-dev, NO hair).

Usage (via `moppet.core.blender_runner` or standalone):
  blender -b --factory-startup --python-exit-code 1 --python render_studio_bald.py -- cfg.json [out.json]

Implements docs/bald_head_photoreal_process.md Section 6:
  - Removes all hair meshes, curve objects, cameras, and lights
  - Cycles GPU (OptiX -> CUDA), AgX color management
  - Dual Light-Path studio world (camera backdrop vs diffuse environment)
  - 7-light studio softbox rig (fixed-world or turntable `rig_follow_camera`, per-light scales & per-view exposure)
  - Skin `Subsurface Weight=0.20` / `Specular IOR Level=0.32` + optional HSV grade & roughness scale
  - Armature-skinned fitted charcoal crew-neck tee (`collar_fit` / `collar_line` / drop fallback)
  - Optional render-only `view_pose` (`torso_yaw_deg`) keeping head world transform strictly locked
  - Optional calibration modes (`torso_scan`, `light_basis` linear softbox renders + AgX LUT)
  - Exact 32-bit float View-Z depth (`bare_depth_<view>.npy`) + object-ID (`bare_objid_<view>.npy`)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def _parse_args() -> tuple[Path, Path | None]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not argv:
        raise SystemExit("Expected: render_studio_bald.py -- cfg.json [out.json]")
    cfg_p = Path(argv[0])
    out_p = Path(argv[1]) if len(argv) >= 2 else None
    return cfg_p, out_p


def enable_cycles_gpu(scene, samples: int) -> str:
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
    # Graceful CPU fallback if GPU unavailable (e.g. headless CI)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    return "CYCLES_CPU"


def apply_opencv_camera(cam_obj, cam_dict: dict, res: int) -> None:
    K = np.asarray(cam_dict["K"], dtype=np.float64)
    R_w2c = np.asarray(cam_dict["R"], dtype=np.float64)
    t_w2c = np.asarray(cam_dict["t"], dtype=np.float64)
    iw, ih = float(cam_dict["width"]), float(cam_dict["height"])
    R_cv_c2w = R_w2c.T
    t_c2w = -R_cv_c2w @ t_w2c
    R_bl_c2w = R_cv_c2w @ np.diag([1.0, -1.0, -1.0])
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = R_bl_c2w
    mat[:3, 3] = t_c2w
    cam_obj.matrix_world = Matrix(mat.tolist())
    cd = cam_obj.data
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = float(K[0, 0] * cd.sensor_width / iw)
    cd.shift_x = float((iw * 0.5 - K[0, 2]) / iw)
    cd.shift_y = float((K[1, 2] - ih * 0.5) / iw)
    cd.clip_start, cd.clip_end = 0.05, 50.0
    sc = bpy.context.scene
    sc.render.resolution_x = int(res)
    sc.render.resolution_y = max(64, int(round(res * ih / iw)))
    sc.render.resolution_percentage = 100


def add_studio_crewneck_tee(
    body_obj,
    z_collar_front: float,
    z_collar_back: float,
    base_rgb: tuple[float, float, float],
    cfg: dict,
    offset_m: float = 0.0022,
):
    """Build armature-skinned fitted charcoal cotton studio crew-neck tee over clavicle/shoulders."""
    me_b = body_obj.data
    mw = body_obj.matrix_world
    verts_w = np.array([(mw @ v.co)[:] for v in me_b.vertices], dtype=np.float64)
    near_col = verts_w[:, 2] > z_collar_front - 0.08
    y_med = float(np.median(verts_w[near_col, 1])) if np.any(near_col) else 0.0
    y_t = np.clip((verts_w[:, 1] - (y_med - 0.06)) / 0.14, 0.0, 1.0)
    z_col = z_collar_front * (1.0 - y_t) + z_collar_back * y_t
    if cfg.get("collar_line"):
        (yf, zf), (yb, zb) = cfg["collar_line"]
        dy = max(abs(float(yb - yf)), 1e-4) * (1.0 if yb >= yf else -1.0)
        z_col = zf + (zb - zf) / dy * (np.clip(verts_w[:, 1], yf - 0.05, yb + 0.03) - yf)
        z_collar_front = float(zf)
    if cfg.get("collar_fit"):
        a_c, b_c, c_c = cfg["collar_fit"]
        y_lo, y_hi = cfg.get("collar_y_range", (-0.12, 0.06))
        z_col = a_c + b_c * np.clip(verts_w[:, 1], y_lo - 0.02, y_hi + 0.02) + c_c * np.minimum(np.abs(verts_w[:, 0]), 0.09)
    keep_v = (verts_w[:, 2] < z_col) & (verts_w[:, 2] > z_collar_front - float(cfg.get("tee_drop_m", 0.32)))
    polys = [p for p in me_b.polygons if all(keep_v[vi] for vi in p.vertices)]
    if len(polys) < 20:
        return None
    used = sorted({vi for p in polys for vi in p.vertices})
    remap = {vi: i for i, vi in enumerate(used)}
    v_tee = [tuple((mw @ (me_b.vertices[vi].co + me_b.vertices[vi].normal * offset_m))[:]) for vi in used]
    f_tee = [tuple(remap[vi] for vi in p.vertices) for p in polys]
    m_t = bpy.data.meshes.new("StudioCrewneckTee")
    m_t.from_pydata(v_tee, [], f_tee)
    m_t.update()
    for p in m_t.polygons:
        p.use_smooth = True
    mat = bpy.data.materials.new("CharcoalCottonTee")
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*base_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.08
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.35
    m_t.materials.append(mat)
    o_t = bpy.data.objects.new("StudioCrewneckTee", m_t)
    bpy.context.collection.objects.link(o_t)

    import bmesh

    bm = bmesh.new()
    bm.from_mesh(m_t)
    bm.edges.ensure_lookup_table()
    b_verts = [v for v in bm.verts if v.is_boundary and v.co.z > z_collar_front - 0.08]
    for _ in range(18):
        new_co = {}
        for v in b_verts:
            nbrs = [e.other_vert(v).co for e in v.link_edges if e.is_boundary]
            if len(nbrs) == 2:
                new_co[v] = 0.25 * nbrs[0] + 0.50 * v.co + 0.25 * nbrs[1]
        for v, co in new_co.items():
            v.co = co
    bm.to_mesh(m_t)
    bm.free()
    m_t.update()

    arm_o = body_obj.find_armature()
    if arm_o is not None:
        names = [g.name for g in body_obj.vertex_groups]
        made = {}
        for new_i, vi in enumerate(used):
            for ge in me_b.vertices[vi].groups:
                if ge.weight > 0.0:
                    if ge.group not in made:
                        made[ge.group] = o_t.vertex_groups.new(name=names[ge.group])
                    made[ge.group].add([new_i], ge.weight, "REPLACE")
        o_t.modifiers.new("Armature", "ARMATURE").object = arm_o
        o_t.parent = arm_o

    sub = o_t.modifiers.new("SmoothCollar", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2
    sol = o_t.modifiers.new("Rim", "SOLIDIFY")
    sol.thickness = 0.0018
    sol.offset = 1.0
    return o_t


def main() -> None:
    cfg_p, out_p = _parse_args()
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    OUT = Path(cfg["out_dir"]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=cfg["in_blend"])
    removed = []
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT", "CURVES", "CURVE") or "hair" in o.name.lower():
            removed.append(f"{o.type}:{o.name}")
            bpy.data.objects.remove(o, do_unlink=True)
    print(f"[studio_bald] removed {removed}", flush=True)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    body = max(meshes, key=lambda o: len(o.data.vertices))
    hc = Vector(cfg["head_center"])
    z_chin = float(cfg["z_chin"])

    sat = float(cfg.get("skin_sat", 1.0))
    val = float(cfg.get("skin_val", 1.0))
    hue = float(cfg.get("skin_hue", 0.5))
    skin_mats = []
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nm = mat.name.lower()
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        if "skin" in nm or "body" in nm:
            skin_mats.append(mat.name)
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = float(cfg.get("sss_weight", 0.20))
            if cfg.get("sss_radius") is not None and "Subsurface Radius" in bsdf.inputs:
                bsdf.inputs["Subsurface Radius"].default_value = tuple(cfg["sss_radius"])
            if "Specular IOR Level" in bsdf.inputs:
                sp = bsdf.inputs["Specular IOR Level"]
                for lk in list(sp.links):
                    mat.node_tree.links.remove(lk)
                sp.default_value = float(cfg.get("spec_ior_level", 0.32))
            if cfg.get("roughness_scale") is not None and bsdf.inputs["Roughness"].is_linked:
                rl = bsdf.inputs["Roughness"].links[0]
                mth = mat.node_tree.nodes.new("ShaderNodeMath")
                mth.operation = "MULTIPLY"
                mth.use_clamp = True
                mth.inputs[1].default_value = float(cfg["roughness_scale"])
                src = rl.from_socket
                mat.node_tree.links.new(src, mth.inputs[0])
                mat.node_tree.links.new(mth.outputs[0], bsdf.inputs["Roughness"])
            bc = bsdf.inputs["Base Color"]
            if bc.is_linked and (abs(sat - 1.0) > 1e-4 or abs(val - 1.0) > 1e-4 or abs(hue - 0.5) > 1e-5):
                src_sock = bc.links[0].from_socket
                hsv_sk = mat.node_tree.nodes.new("ShaderNodeHueSaturation")
                hsv_sk.inputs["Hue"].default_value = hue
                hsv_sk.inputs["Saturation"].default_value = sat
                hsv_sk.inputs["Value"].default_value = val
                mat.node_tree.links.new(src_sock, hsv_sk.inputs["Color"])
                mat.node_tree.links.new(hsv_sk.outputs["Color"], bc)
        elif "eyebrow" in nm and cfg.get("brow_rgb") is not None:
            if not bsdf.inputs["Base Color"].is_linked:
                bsdf.inputs["Base Color"].default_value = (*cfg["brow_rgb"], 1.0)

    tee = None
    if cfg.get("tee", True):
        tee = add_studio_crewneck_tee(
            body,
            z_chin - float(cfg.get("collar_front_drop_m", 0.100)),
            z_chin - float(cfg.get("collar_back_drop_m", 0.055)),
            tuple(cfg.get("shirt_rgb", (0.048, 0.047, 0.056))),
            cfg,
        )

    sc = bpy.context.scene
    backend = enable_cycles_gpu(sc, samples=int(cfg.get("samples", 64)))
    print(f"[studio_bald] backend={backend} skin_mats={skin_mats}", flush=True)
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"

    world = bpy.data.worlds.new("StudioBaldWorld")
    sc.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    lp = wnt.nodes.new("ShaderNodeLightPath")
    bg_cam = wnt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*cfg.get("world_cam_rgb", (0.145, 0.139, 0.145)), 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    bg_env = wnt.nodes.new("ShaderNodeBackground")
    bg_env.inputs["Color"].default_value = (0.28, 0.28, 0.30, 1.0)
    bg_env.inputs["Strength"].default_value = 0.38
    mix_w = wnt.nodes.new("ShaderNodeMixShader")
    wnt.links.new(lp.outputs["Is Camera Ray"], mix_w.inputs["Fac"])
    wnt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
    wnt.links.new(bg_cam.outputs["Background"], mix_w.inputs[2])
    wnt.links.new(mix_w.outputs["Shader"], w_out.inputs["Surface"])

    RIG = []
    le = float(cfg.get("light_energy_scale", 1.0))
    per_light = cfg.get("light_scale", {})
    KEY_OFF = Vector((0.60, -0.95, 0.42))

    def _key_offset(az_deg: float, el_deg: float) -> Vector:
        az, el = np.radians(az_deg), np.radians(el_deg)
        return Vector((np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el))) * KEY_OFF.length

    if cfg.get("key_dir"):
        KEY_OFF = _key_offset(*cfg["key_dir"])

    rig_table = [
        ("Key", KEY_OFF, 14.8, 0.95, (1.00, 0.96, 0.97)),
        ("Fill", Vector((-0.75, -0.80, 0.15)), 9.8, 1.25, (0.98, 0.97, 1.00)),
        ("SideKeyR", Vector((-0.95, 0.05, 0.35)), 9.2, 1.05, (1.00, 0.96, 0.97)),
        ("Clamshell", Vector((-0.10, -1.10, -0.20)), 2.0, 1.30, (1.00, 0.96, 0.98)),
        ("Top", Vector((0.00, -0.05, 0.92)), 16.8, 1.05, (1.00, 0.96, 0.97)),
        ("BackKeyL", Vector((0.65, 0.95, 0.42)), 39.0, 1.05, (1.00, 0.95, 0.95)),
        ("BackKeyR", Vector((-0.65, 0.95, 0.38)), 37.0, 1.10, (1.00, 0.95, 0.95)),
    ]
    for nm, off, en, sz, col in rig_table:
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy = en * le * float(per_light.get(nm, 1.0))
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(nm, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = hc + off
        lo.rotation_euler = (hc - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        RIG.append((lo, off.copy()))
    BASE_ENERGY = {lo.name: lo.data.energy for lo, _ in RIG}

    def place_rig(cam_dict: dict, vname: str | None = None) -> str:
        R_w2c = np.asarray(cam_dict["R"], dtype=np.float64)
        C = -R_w2c.T @ np.asarray(cam_dict["t"], dtype=np.float64)
        follow = bool(cfg.get("rig_follow_camera", False))
        if follow:
            mirror = bool(cfg.get("rig_mirror", False))
            phi = float(np.arctan2(C[0] - hc.x, -(C[1] - hc.y)))
        else:
            mirror = bool(cfg.get("mirror_rig_for_plus_x_views", True)) and float(C[0]) > 0.15
            if vname is not None and vname in (cfg.get("rig_mirror_views") or {}):
                mirror = bool(cfg["rig_mirror_views"][vname])
            phi = 0.0
        cph, sph = float(np.cos(phi)), float(np.sin(phi))
        vg = float((cfg.get("view_light_gain") or {}).get(vname, 1.0))
        for lo, off in RIG:
            lo.data.energy = BASE_ENERGY[lo.name] * vg
            ox = -off.x if mirror else off.x
            o = Vector((ox * cph - off.y * sph, ox * sph + off.y * cph, off.z))
            lo.location = hc + o
            lo.rotation_euler = (hc - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        return f"yaw={np.degrees(phi):+.1f}deg" + (" mir" if mirror else "") + (f" exp=x{vg:.2f}" if vg != 1.0 else "")

    ARM = body.find_armature()

    def apply_view_pose(vname: str, yaw_override: float | None = None) -> float:
        yaw = (
            float(((cfg.get("view_pose") or {}).get(vname) or {}).get("torso_yaw_deg", 0.0))
            if yaw_override is None
            else float(yaw_override)
        )
        if ARM is None:
            return 0.0
        pn = ARM.pose.bones.get("neck_01")
        ph = ARM.pose.bones.get("head")
        if pn is None or ph is None:
            return 0.0
        for pb in (pn, ph):
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, float(np.radians(yaw * 0.5)), 0.0)
        ARM.matrix_world = Matrix.Identity(4)
        bpy.context.view_layer.update()
        if abs(yaw) > 1e-6:
            ARM.matrix_world = ARM.data.bones["head"].matrix_local @ ph.matrix.inverted()
            bpy.context.view_layer.update()
        return yaw

    cam_d = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam

    # Object-ID classes: 1=body skin, 2=tee, 3=eyes/teeth/tongue, 4=lash/brow cards
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        n = o.name.lower()
        o.pass_index = 1 if o is body else 2 if o is tee else 4 if ("lash" in n or "brow" in n) else 3

    if cfg.get("out_blend"):
        bpy.ops.wm.save_as_mainfile(filepath=cfg["out_blend"], copy=True)

    def _write_summary(payload: dict) -> None:
        if out_p is not None:
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ---- Mode 1: Scene-linear softbox basis + Blender AgX LUT (for least-squares light solver) ----
    if cfg.get("light_basis"):
        LB = OUT / "light_basis"
        LB.mkdir(parents=True, exist_ok=True)
        N, lo2, hi2 = 41, -11.0, 4.0
        ax = (2.0 ** np.linspace(lo2, hi2, N)).astype(np.float32)
        G = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), axis=-1).reshape(N, N * N, 3)
        img = bpy.data.images.new("agx_lut", N * N, N, float_buffer=True)
        px = np.ones((N, N * N, 4), dtype=np.float32)
        px[..., :3] = G[::-1]
        img.pixels.foreach_set(px.ravel())
        sc.render.image_settings.color_depth = "16"
        img.save_render(str(LB / "agx_lut.png"), scene=sc)
        (LB / "agx_lut.json").write_text(json.dumps({"N": N, "log2_lo": lo2, "log2_hi": hi2}), encoding="utf-8")
        sc.cycles.samples = int(cfg.get("light_basis_samples", 24))
        sc.cycles.use_adaptive_sampling = False
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_depth = "32"
        env0 = bg_env.inputs["Strength"].default_value
        for vname, cam_dict in cfg["views"].items():
            apply_opencv_camera(cam, cam_dict, int(cfg.get("light_basis_res", 192)))
            apply_view_pose(vname)
            place_rig(cam_dict, vname)
            for src in [lo.name for lo, _ in RIG] + ["World"]:
                for lo, _ in RIG:
                    lo.hide_render = lo.name != src
                bg_env.inputs["Strength"].default_value = env0 if src == "World" else 0.0
                p = LB / f"_tmp_{vname}_{src}.exr"
                sc.render.filepath = str(p)
                bpy.ops.render.render(write_still=True)
                im = bpy.data.images.load(str(p))
                w, h = im.size
                buf = np.empty(w * h * 4, dtype=np.float32)
                im.pixels.foreach_get(buf)
                bpy.data.images.remove(im)
                p.unlink(missing_ok=True)
                np.save(str(LB / f"{vname}__{src}.npy"), buf.reshape(h, w, 4)[::-1, :, :3].copy())
            print(f"[studio_bald] light_basis {vname}", flush=True)
        _write_summary({"mode": "light_basis", "backend": backend, "light_basis_dir": str(LB)})
        return

    # ---- Mode 2: Beauty render ----
    rendered_views: list[str] = []
    skip_beauty = bool(cfg.get("torso_scan") or cfg.get("depth_objid_only"))
    for vname, cam_dict in ({} if skip_beauty else cfg["views"]).items():
        apply_opencv_camera(cam, cam_dict, int(cfg["res"]))
        yaw_v = apply_view_pose(vname)
        desc = place_rig(cam_dict, vname) + (f" torso_yaw={yaw_v:+.1f}deg" if yaw_v else "")
        sc.render.filepath = str(OUT / f"bare_{vname}.png")
        bpy.ops.render.render(write_still=True)
        rendered_views.append(vname)
        print(f"[studio_bald] beauty {vname} ({desc})", flush=True)

    if cfg.get("beauty_only"):
        _write_summary({"mode": "beauty_only", "backend": backend, "views": rendered_views})
        return

    # ---- Mode 3: Exact 32-bit float View-Z depth + Object-ID (1 spp, Raw EXR) ----
    def _emission_override(name: str, build):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        e = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(build(nt), e.inputs["Color"])
        nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
        return m

    m_depth = _emission_override("ViewZDepth", lambda nt: nt.nodes.new("ShaderNodeCameraData").outputs["View Z Depth"])
    m_objid = _emission_override("ObjId", lambda nt: nt.nodes.new("ShaderNodeObjectInfo").outputs["Object Index"])
    for n in list(wnt.nodes):
        wnt.nodes.remove(n)
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1e6
    wnt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])
    for o in bpy.data.objects:
        if o.type == "LIGHT" or (o.type == "MESH" and o.pass_index == 4):
            o.hide_render = True
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.filter_width = 0.01
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "32"

    def _render_raw(mat, path: Path) -> np.ndarray:
        bpy.context.view_layer.material_override = mat
        sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(path))
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        path.unlink(missing_ok=True)
        return px.reshape(h, w, 4)[::-1, :, 0].copy()

    if cfg.get("torso_scan"):
        ts = cfg["torso_scan"]
        TS = OUT / "torso_scan"
        TS.mkdir(parents=True, exist_ok=True)
        v_ts = ts["view"]
        apply_opencv_camera(cam, cfg["views"][v_ts], int(ts.get("res", 256)))
        for ang in ts["angles"]:
            apply_view_pose(v_ts, yaw_override=float(ang))
            oid = _render_raw(m_objid, TS / f"_tmp_{ang}.exr")
            np.save(str(TS / f"objid_{float(ang):+.1f}.npy"), np.where(oid > 1e5, 0, np.round(oid)).astype(np.uint8))
        _write_summary({"mode": "torso_scan", "backend": backend, "view": v_ts, "torso_scan_dir": str(TS)})
        return

    depth_stats: dict[str, dict] = {}
    for vname, cam_dict in cfg["views"].items():
        apply_opencv_camera(cam, cam_dict, int(cfg["res"]))
        apply_view_pose(vname)
        dep = _render_raw(m_depth, OUT / f"_tmp_depth_{vname}.exr")
        np.save(str(OUT / f"bare_depth_{vname}.npy"), dep.astype(np.float32))
        oid = _render_raw(m_objid, OUT / f"_tmp_objid_{vname}.exr")
        oid = np.where(oid > 1e5, 0, np.round(oid)).astype(np.uint8)
        np.save(str(OUT / f"bare_objid_{vname}.npy"), oid)
        fg = dep < 1e5
        depth_stats[vname] = {
            "fg_px": int(fg.sum()),
            "z_min_m": round(float(dep[fg].min()), 4) if np.any(fg) else None,
            "z_max_m": round(float(dep[fg].max()), 4) if np.any(fg) else None,
        }
        print(f"[studio_bald] depth {vname}: fg={int(fg.sum())}px ids={np.unique(oid).tolist()}", flush=True)

    _write_summary({"mode": "full", "backend": backend, "views": rendered_views, "depth_stats": depth_stats})


if __name__ == "__main__":
    main()
