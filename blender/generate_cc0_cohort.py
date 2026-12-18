"""Generate a frozen, diverse CC0 Vitruvian calibrated ground-truth human evaluation cohort in Blender 5.3 Cycles OptiX.

Usage:
  blender -b --factory-startup --python-exit-code 1 --python generate_cc0_cohort.py -- cfg.json out.json

Produces per identity:
  - gt_head.npz (exact world-space vertices, faces, UVs for calibrated surface evaluation)
  - cameras_gt.json (calibrated OpenCV K, R, t for front, 45_left, profile_left, back)
  - refs/03-01-front-head.png, 03-02-45-degree-head.png, 03-03-profile-head.png, 03-05-back-head.png
  - paired_lighting/hard_side.png, paired_lighting/backlight.png (for G04/G05 relighting validation)
  - expressions/blink.png, expressions/smile.png (for G09/G10 animation validation)
  - identity_meta.json (seed, split, Fitzpatrick stratum, age bracket, gender, morph vector)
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
from mathutils import Matrix, Vector


def _read_loop_uvs_bmesh(me: bpy.types.Mesh, uv_name: str) -> np.ndarray:
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.loops.layers.uv.get(uv_name) or bm.loops.layers.uv.active
    out = np.zeros((len(me.loops), 2), dtype=np.float32)
    if lay is not None:
        idx = 0
        for f in bm.faces:
            for l in f.loops:
                uv = l[lay].uv
                out[idx, 0] = uv.x
                out[idx, 1] = uv.y
                idx += 1
    bm.free()
    return out


def _parse_args() -> tuple[Path, Path]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("Expected: generate_cc0_cohort.py -- cfg.json out.json")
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
                scene.cycles.max_bounces = 4
                scene.cycles.diffuse_bounces = 2
                scene.cycles.glossy_bounces = 2
                scene.cycles.transmission_bounces = 2
                scene.render.use_persistent_data = True
                return f"CYCLES_{dt}"
        except Exception:
            continue
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    return "CYCLES_CPU"


def load_l2_morph_delta(path: Path, n_verts: int, base_co: np.ndarray | None = None) -> np.ndarray | None:
    try:
        if path.suffix == ".npy":
            arr = np.load(path)
            if arr.shape == (n_verts, 3):
                arr = arr.astype(np.float32)
                # Full-mesh L1/L2 .npy targets store either absolute positions or deltas
                if base_co is not None and float(np.max(np.abs(arr))) > 0.35:
                    arr = arr - base_co
                return arr
            return None
        d = np.load(path)
        keys = list(d.keys())
        val_key = "delta" if "delta" in d else ("data" if "data" in d else None)
        if val_key is not None and "idx" in d:
            out = np.zeros((n_verts, 3), dtype=np.float32)
            idx = np.asarray(d["idx"], dtype=np.int64)
            vals = np.asarray(d[val_key], dtype=np.float32)
            valid = (idx >= 0) & (idx < n_verts)
            out[idx[valid]] = vals[valid]
            return out
        for k in keys:
            arr = np.asarray(d[k])
            if arr.shape == (n_verts, 3):
                return arr.astype(np.float32)
    except Exception:
        return None
    return None


def setup_world(scene: bpy.types.Scene, env_rgb: tuple[float, float, float], env_s: float, bg_rgb: tuple[float, float, float]) -> None:
    if scene.world is None:
        scene.world = bpy.data.worlds.new("CC0CohortWorld")
    w = scene.world
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    mix = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")
    be = nt.nodes.new("ShaderNodeBackground")
    be.inputs["Color"].default_value = (*env_rgb, 1.0)
    be.inputs["Strength"].default_value = float(env_s)
    bc = nt.nodes.new("ShaderNodeBackground")
    bc.inputs["Color"].default_value = (*bg_rgb, 1.0)
    bc.inputs["Strength"].default_value = 1.0
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(be.outputs["Background"], mix.inputs[1])
    nt.links.new(bc.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def set_lighting(scene: bpy.types.Scene, hc: Vector, mode: str) -> None:
    for o in list(bpy.data.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)

    def add_area(name: str, off: tuple[float, float, float], energy: float, size: float, col=(1.0, 0.99, 0.98)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.size = size
        ld.color = col
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = hc + Vector(off)
        lo.rotation_euler = (hc - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()

    if mode == "neutral_diffuse":
        setup_world(scene, (0.30, 0.30, 0.31), 0.40, (0.15, 0.15, 0.155))
        add_area("Key", (0.55, -0.95, 0.40), 16.0, 1.0)
        add_area("Fill", (-0.70, -0.85, 0.15), 11.0, 1.25, (0.98, 0.99, 1.0))
        add_area("Top", (0.0, -0.10, 0.95), 14.0, 1.1)
        add_area("BackL", (0.65, 0.95, 0.38), 26.0, 1.05)
        add_area("BackR", (-0.65, 0.95, 0.38), 26.0, 1.05)
    elif mode == "hard_side":
        setup_world(scene, (0.04, 0.045, 0.055), 0.14, (0.04, 0.042, 0.048))
        add_area("SideKey", (1.10, -0.30, 0.25), 42.0, 0.18, (1.0, 0.96, 0.90))
        add_area("WeakFill", (-0.90, -0.75, 0.05), 1.8, 1.10, (0.82, 0.90, 1.0))
    elif mode == "backlight":
        setup_world(scene, (0.06, 0.065, 0.075), 0.16, (0.05, 0.055, 0.065))
        add_area("BackL", (0.45, 0.85, 0.20), 75.0, 0.35, (1.0, 0.94, 0.86))
        add_area("BackR", (-0.45, 0.85, 0.20), 75.0, 0.35, (1.0, 0.94, 0.86))
        add_area("FrontFill", (0.0, -1.10, 0.10), 4.5, 1.20, (0.94, 0.96, 1.0))


def opencv_camera_from_blender(cam_obj: bpy.types.Object, res: int) -> dict:
    cd = cam_obj.data
    mw = np.array(cam_obj.matrix_world, dtype=np.float64)
    R_bl_c2w = mw[:3, :3]
    t_c2w = mw[:3, 3]
    R_cv_c2w = R_bl_c2w @ np.diag([1.0, -1.0, -1.0])
    R_w2c = R_cv_c2w.T
    t_w2c = -R_w2c @ t_c2w
    fx = float(cd.lens * res / cd.sensor_width)
    cx = float(res * 0.5 - cd.shift_x * res)
    cy = float(res * 0.5 + cd.shift_y * res)
    K = [[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]]
    return {"K": K, "R": R_w2c.tolist(), "t": t_w2c.tolist(), "width": int(res), "height": int(res)}


def build_vitruvian_skin_material(tex_dir: Path, tile: int = 1001, u_offset: float = 0.0, name: str = "CC0_Cohort_Skin") -> tuple[bpy.types.Material, dict[str, bpy.types.Node]]:
    """Build parameterized CC0 UDIM skin material blending Light/Dark skin EXR + Age height + Roughness."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    uv_n = nt.nodes.new("ShaderNodeUVMap")
    uv_n.uv_map = "VitruvianUV.UDIM"
    vec_out = uv_n.outputs["UV"]
    if abs(u_offset) > 1e-6:
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (float(u_offset), 0.0, 0.0)
        nt.links.new(vec_out, mp.inputs["Vector"])
        vec_out = mp.outputs["Vector"]

    def load_udim(stem: str, cs: str):
        p = tex_dir / f"{stem}.{tile}.exr"
        if not p.exists():
            p = tex_dir / f"{stem}.1001.exr"
        img = bpy.data.images.load(str(p), check_existing=True)
        try:
            img.colorspace_settings.name = cs
        except Exception:
            pass
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img
        tn.extension = "EXTEND"
        nt.links.new(vec_out, tn.inputs["Vector"])
        return tn

    t_light = load_udim("Light_Skin_Color", "Linear Rec.709")
    t_dark = load_udim("Dark_Skin_Color", "Linear Rec.709")
    t_rgh = load_udim("Skin_Roughness", "Non-Color")
    t_h = load_udim("Skin_Height", "Non-Color")
    t_age = load_udim("Skin_Age_Height", "Non-Color")

    mix_tone = nt.nodes.new("ShaderNodeMix")
    mix_tone.data_type = "RGBA"
    mix_tone.inputs[0].default_value = 0.25
    nt.links.new(t_light.outputs["Color"], mix_tone.inputs[6])
    nt.links.new(t_dark.outputs["Color"], mix_tone.inputs[7])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = 0.5
    hsv.inputs["Saturation"].default_value = 1.0
    hsv.inputs["Value"].default_value = 1.0
    nt.links.new(mix_tone.outputs[2], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    # Roughness scale (map skin roughness gently into realistic 0.34..0.52 range)
    rgh_mul = nt.nodes.new("ShaderNodeMath")
    rgh_mul.operation = "MULTIPLY"
    rgh_mul.inputs[1].default_value = 0.72
    nt.links.new(t_rgh.outputs["Color"], rgh_mul.inputs[0])
    rgh_add = nt.nodes.new("ShaderNodeMath")
    rgh_add.operation = "ADD"
    rgh_add.inputs[1].default_value = 0.16
    nt.links.new(rgh_mul.outputs["Value"], rgh_add.inputs[0])
    nt.links.new(rgh_add.outputs["Value"], bsdf.inputs["Roughness"])

    # Height + Age Height -> Bump
    age_mul = nt.nodes.new("ShaderNodeMath")
    age_mul.operation = "MULTIPLY"
    age_mul.inputs[1].default_value = 0.25
    nt.links.new(t_age.outputs["Color"], age_mul.inputs[0])
    h_add = nt.nodes.new("ShaderNodeMath")
    h_add.operation = "ADD"
    nt.links.new(t_h.outputs["Color"], h_add.inputs[0])
    nt.links.new(age_mul.outputs["Value"], h_add.inputs[1])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.24
    bump.inputs["Distance"].default_value = 0.0018
    nt.links.new(h_add.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.22
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.0065
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.22)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.38
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.08
        bsdf.inputs["Coat Roughness"].default_value = 0.26

    return mat, {"mix_tone": mix_tone, "hsv": hsv, "age_mul": age_mul, "rgh_mul": rgh_mul, "bsdf": bsdf}


def build_iris_and_mouth_materials(
    tex_dir: Path,
) -> tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material, bpy.types.Material, bpy.types.Material, bpy.types.Node]:
    # Iris (tile 1007 -> u in [6,7])
    m_iris = bpy.data.materials.new("CC0_Cohort_Iris")
    m_iris.use_nodes = True
    nt = m_iris.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    uv_n = nt.nodes.new("ShaderNodeUVMap")
    uv_n.uv_map = "VitruvianUV.UDIM"
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (-6.0, 0.0, 0.0)
    nt.links.new(uv_n.outputs["UV"], mp.inputs["Vector"])
    t_ir = nt.nodes.new("ShaderNodeTexImage")
    t_ir.image = bpy.data.images.load(str(tex_dir / "Iris_Color.1007.exr"), check_existing=True)
    nt.links.new(mp.outputs["Vector"], t_ir.inputs["Vector"])
    iris_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(t_ir.outputs["Color"], iris_bw.inputs["Color"])
    iris_tint = nt.nodes.new("ShaderNodeMix")
    iris_tint.data_type = "RGBA"
    iris_tint.blend_type = "MULTIPLY"
    iris_tint.inputs[0].default_value = 1.0
    iris_tint.inputs[7].default_value = (0.28, 0.17, 0.09, 1.0)
    nt.links.new(iris_bw.outputs["Val"], iris_tint.inputs[6])
    nt.links.new(iris_tint.outputs[2], bsdf.inputs["Base Color"])
    iris_hsv = iris_tint
    if (tex_dir / "Iris_Height.1007.exr").exists():
        t_ih = nt.nodes.new("ShaderNodeTexImage")
        t_ih.image = bpy.data.images.load(str(tex_dir / "Iris_Height.1007.exr"), check_existing=True)
        try:
            t_ih.image.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        nt.links.new(mp.outputs["Vector"], t_ih.inputs["Vector"])
        ib = nt.nodes.new("ShaderNodeBump")
        ib.inputs["Strength"].default_value = 0.30
        ib.inputs["Distance"].default_value = 0.001
        nt.links.new(t_ih.outputs["Color"], ib.inputs["Height"])
        nt.links.new(ib.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.14

    # Sclera + Cornea outer shell (tile 1005 -> u in [4,5]; Alpha=0 is transparent corneal dome, Alpha=1 is vascular sclera)
    m_scl = bpy.data.materials.new("CC0_Cohort_ScleraCornea")
    m_scl.use_nodes = True
    nt_s = m_scl.node_tree
    nt_s.nodes.clear()
    out_s = nt_s.nodes.new("ShaderNodeOutputMaterial")
    bsdf_s = nt_s.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_s.inputs["Roughness"].default_value = 0.08
    if "Coat Weight" in bsdf_s.inputs:
        bsdf_s.inputs["Coat Weight"].default_value = 0.85
        bsdf_s.inputs["Coat Roughness"].default_value = 0.02
    if "Subsurface Weight" in bsdf_s.inputs:
        bsdf_s.inputs["Subsurface Weight"].default_value = 0.14

    # Corneal glass transparent to shadow rays so direct light illuminates recessed iris cleanly
    lp_c = nt_s.nodes.new("ShaderNodeLightPath")
    trans_c = nt_s.nodes.new("ShaderNodeBsdfTransparent")
    glass_c = nt_s.nodes.new("ShaderNodeBsdfGlass")
    glass_c.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    glass_c.inputs["Roughness"].default_value = 0.015
    glass_c.inputs["IOR"].default_value = 1.376
    mix_cornea = nt_s.nodes.new("ShaderNodeMixShader")
    nt_s.links.new(lp_c.outputs["Is Shadow Ray"], mix_cornea.inputs["Fac"])
    nt_s.links.new(glass_c.outputs["BSDF"], mix_cornea.inputs[1])
    nt_s.links.new(trans_c.outputs["BSDF"], mix_cornea.inputs[2])

    if (tex_dir / "Sclera_Color.1005.exr").exists():
        uv_s = nt_s.nodes.new("ShaderNodeUVMap")
        uv_s.uv_map = "VitruvianUV.UDIM"
        mp_s = nt_s.nodes.new("ShaderNodeMapping")
        mp_s.inputs["Location"].default_value = (-4.0, 0.0, 0.0)
        t_scl = nt_s.nodes.new("ShaderNodeTexImage")
        t_scl.image = bpy.data.images.load(str(tex_dir / "Sclera_Color.1005.exr"), check_existing=True)
        nt_s.links.new(uv_s.outputs["UV"], mp_s.inputs["Vector"])
        nt_s.links.new(mp_s.outputs["Vector"], t_scl.inputs["Vector"])
        nt_s.links.new(t_scl.outputs["Color"], bsdf_s.inputs["Base Color"])
        mix_sc = nt_s.nodes.new("ShaderNodeMixShader")
        nt_s.links.new(t_scl.outputs["Alpha"], mix_sc.inputs["Fac"])
        nt_s.links.new(mix_cornea.outputs["Shader"], mix_sc.inputs[1])
        nt_s.links.new(bsdf_s.outputs["BSDF"], mix_sc.inputs[2])
        nt_s.links.new(mix_sc.outputs["Shader"], out_s.inputs["Surface"])
    else:
        bsdf_s.inputs["Base Color"].default_value = (0.88, 0.84, 0.81, 1.0)
        nt_s.links.new(bsdf_s.outputs["BSDF"], out_s.inputs["Surface"])

    # Pupil (tile 1006, native slot 2 -> deep light-absorbing pupil aperture)
    m_cornea = bpy.data.materials.new("CC0_Cohort_Pupil")
    m_cornea.use_nodes = True
    nt_c = m_cornea.node_tree
    nt_c.nodes.clear()
    out_c = nt_c.nodes.new("ShaderNodeOutputMaterial")
    bsdf_p = nt_c.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf_p.inputs["Color"].default_value = (0.003, 0.003, 0.003, 1.0)
    nt_c.links.new(bsdf_p.outputs["BSDF"], out_c.inputs["Surface"])

    # Tearline (tile 1009 -> subtle glossy wet tear meniscus)
    m_tear = bpy.data.materials.new("CC0_Cohort_Tearline")
    m_tear.use_nodes = True
    nt_t = m_tear.node_tree
    nt_t.nodes.clear()
    out_t = nt_t.nodes.new("ShaderNodeOutputMaterial")
    mix_t = nt_t.nodes.new("ShaderNodeMixShader")
    mix_t.inputs["Fac"].default_value = 0.85
    trans_t = nt_t.nodes.new("ShaderNodeBsdfTransparent")
    gloss_t = nt_t.nodes.new("ShaderNodeBsdfGlossy")
    gloss_t.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    gloss_t.inputs["Roughness"].default_value = 0.025
    nt_t.links.new(gloss_t.outputs["BSDF"], mix_t.inputs[1])
    nt_t.links.new(trans_t.outputs["BSDF"], mix_t.inputs[2])
    nt_t.links.new(mix_t.outputs["Shader"], out_t.inputs["Surface"])

    # Mouth (tile 1008 -> u in [7,8])
    m_mouth = bpy.data.materials.new("CC0_Cohort_Mouth")
    m_mouth.use_nodes = True
    nt_m = m_mouth.node_tree
    nt_m.nodes.clear()
    out_m = nt_m.nodes.new("ShaderNodeOutputMaterial")
    bsdf_m = nt_m.nodes.new("ShaderNodeBsdfPrincipled")
    nt_m.links.new(bsdf_m.outputs["BSDF"], out_m.inputs["Surface"])
    if (tex_dir / "Mouth_Color.1008.exr").exists():
        uv_m = nt_m.nodes.new("ShaderNodeUVMap")
        uv_m.uv_map = "VitruvianUV.UDIM"
        mp_m = nt_m.nodes.new("ShaderNodeMapping")
        mp_m.inputs["Location"].default_value = (-7.0, 0.0, 0.0)
        t_m = nt_m.nodes.new("ShaderNodeTexImage")
        t_m.image = bpy.data.images.load(str(tex_dir / "Mouth_Color.1008.exr"), check_existing=True)
        nt_m.links.new(uv_m.outputs["UV"], mp_m.inputs["Vector"])
        nt_m.links.new(mp_m.outputs["Vector"], t_m.inputs["Vector"])
        nt_m.links.new(t_m.outputs["Color"], bsdf_m.inputs["Base Color"])
    else:
        bsdf_m.inputs["Base Color"].default_value = (0.76, 0.72, 0.66, 1.0)
    bsdf_m.inputs["Roughness"].default_value = 0.22

    return m_iris, m_scl, m_cornea, m_tear, m_mouth, iris_hsv


def main() -> None:
    t0 = time.perf_counter()
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vit_dir = Path(cfg["vitruvian_dir"]).resolve()
    out_root = Path(cfg["out_dir"]).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    identities: list[dict] = cfg["identities"]
    res = int(cfg.get("res", 512))
    samples = int(cfg.get("samples", 24))
    render_paired = bool(cfg.get("render_paired_lighting", True))
    render_expr = bool(cfg.get("render_expressions", True))

    bpy.ops.wm.open_mainfile(filepath=str(vit_dir / "char.blend"))
    scene = bpy.context.scene
    backend = enable_cycles_gpu(scene, samples)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.0
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    obj = bpy.data.objects["cm_vitruvian"]
    me = obj.data
    n_verts = len(me.vertices)
    base_co = np.array([v.co[:] for v in me.vertices], dtype=np.float32)

    # Identify head/body/eye/mouth material slots using VitruvianUV.UDIM tile indices via bmesh
    uv_udim_name = "VitruvianUV.UDIM" if "VitruvianUV.UDIM" in me.uv_layers else me.uv_layers.active.name
    loop_uvs = _read_loop_uvs_bmesh(me, uv_udim_name)
    tex_dir = vit_dir / "textures" / "4K"
    m_skin, skin_ctrl = build_vitruvian_skin_material(tex_dir, tile=1001, u_offset=0.0, name="CC0_Cohort_Skin_Head")
    m_skin_body, body_ctrl = build_vitruvian_skin_material(tex_dir, tile=1002, u_offset=-1.0, name="CC0_Cohort_Skin_Body")
    m_iris, m_scl, m_cornea, m_tear, m_mouth, iris_hsv = build_iris_and_mouth_materials(tex_dir)
    # Dark natural hair material for particle brows/lashes
    m_hair = bpy.data.materials.new("CC0_Cohort_BrowLash")
    m_hair.use_nodes = True
    bsdf_h = next(n for n in m_hair.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_h.inputs["Base Color"].default_value = (0.045, 0.032, 0.024, 1.0)
    bsdf_h.inputs["Roughness"].default_value = 0.36
    me.materials.clear()
    me.materials.append(m_iris)       # 0: iris (1007, matches native slot 0)
    me.materials.append(m_mouth)      # 1: mouth/teeth/tongue (1008, matches native slot 1)
    me.materials.append(m_cornea)     # 2: refractive cornea (1006, matches native slot 2)
    me.materials.append(m_scl)        # 3: sclera (1005, matches native slot 3)
    me.materials.append(m_skin)       # 4: head/neck skin (1001, matches native slot 4)
    me.materials.append(m_skin_body)  # 5: torso/shoulders skin (1002)
    me.materials.append(m_hair)       # 6: brows/lashes particle hair
    me.materials.append(m_tear)       # 7: tearline (1009, matches native slot 7)
    for ps in obj.particle_systems:
        ps.settings.material = 7  # 1-indexed -> m_hair (slot 6)

    mat_indices = np.zeros(len(me.polygons), dtype=np.int32)
    smooth_flags = np.ones(len(me.polygons), dtype=bool)
    for pi, poly in enumerate(me.polygons):
        u_mean = float(np.mean([loop_uvs[li, 0] for li in poly.loop_indices]))
        tile = int(math.floor(u_mean))
        if tile == 6:      # 1007 Iris
            mat_indices[pi] = 0
        elif tile == 7:    # 1008 Mouth
            mat_indices[pi] = 1
        elif tile == 5:    # 1006 Cornea
            mat_indices[pi] = 2
        elif tile == 4:    # 1005 Sclera
            mat_indices[pi] = 3
        elif tile == 1:    # 1002 Torso/Shoulders
            mat_indices[pi] = 5
        elif tile == 8:    # 1009 Tearline
            mat_indices[pi] = 7
        else:              # 1001 Head/Neck Skin
            mat_indices[pi] = 4
    me.polygons.foreach_set("material_index", mat_indices)
    me.polygons.foreach_set("use_smooth", smooth_flags)
    me.update()
    me.update_tag()
    bpy.context.view_layer.update()

    # Preload curated facial & age/gender L2 morph deltas + L3 blink/smile deltas once
    l2_dir = vit_dir / "morphs" / "L2"
    l3_dir = vit_dir / "morphs" / "L3"
    candidate_l2 = [
        "Age_Old.npy",
        "Cheeks_BoneDefinition.npz",
        "Cheeks_BuccalFat.npz",
        "Cheeks_CheeksBonePositionZ.npz",
        "Chin_Height.npz",
        "Chin_Portrusion.npz",
        "Chin_Width.npz",
        "Ears_Height.npz",
        "Ears_Length.npz",
        "Ears_Lobe.npz",
        "Ears_Potrusion.npz",
        "Eyes_Distance.npz",
        "Eyes_EyeBagsProminence.npz",
        "Eyes_EyelidsAngle.npz",
        "Eyes_Eyelid_hooded.npz",
        "Eyes_Eyelid_Monolid.npz",
        "Eyes_Size.npz",
        "Face_BrowRidge_CurvedDroop.npz",
    ]
    # Add nose/jaw/lip/gender L2 morphs dynamically
    for pat in ("Gender*", "Jaw*", "Lips*", "Mouth*", "Nose*", "Face_*", "Head_*", "Neck_*"):
        for fp in sorted(l2_dir.glob(pat)):
            if fp.name not in candidate_l2 and len(candidate_l2) < 42:
                candidate_l2.append(fp.name)

    morph_bank: dict[str, np.ndarray] = {}
    for fname in candidate_l2:
        fp = l2_dir / fname
        if fp.exists():
            delta = load_l2_morph_delta(fp, n_verts, base_co=base_co)
            if delta is not None:
                morph_bank[fp.stem] = delta

    expr_deltas: dict[str, np.ndarray] = {}
    for ename, stems in (
        ("blink", ["Eyes_Closed_Left", "Eyes_Closed_Right"]),
        ("smile", ["Smile_Lips_Closed_Left", "Smile_Lips_Closed_Right"]),
    ):
        acc = np.zeros((n_verts, 3), dtype=np.float32)
        for st in stems:
            fp = l3_dir / f"{st}.npz"
            if fp.exists():
                d = load_l2_morph_delta(fp, n_verts, base_co=base_co)
                if d is not None:
                    acc += d
        expr_deltas[ename] = acc

    # Triangulation once
    me.calc_loop_triangles()
    faces = np.array([[lt.vertices[0], lt.vertices[1], lt.vertices[2]] for lt in me.loop_triangles], dtype=np.int32)

    cam_data = bpy.data.cameras.new("CohortCam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.02
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("CohortCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    generated_records = []
    morph_keys = sorted(k for k in morph_bank.keys() if not k.startswith("Age_") and not k.startswith("Gender"))

    for spec in identities:
        ident_id = spec["id"]
        split = spec["split"]
        seed = int(spec["seed"])
        fitz = int(spec["fitzpatrick"])   # 1..6
        age_y = int(spec["age_years"])    # 22..72
        gender_val = float(spec["gender"]) # 0.0 female .. 1.0 male
        rng = np.random.default_rng(seed)

        idir = out_root / split / ident_id
        refs_dir = idir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)

        # Compose identity geometry from CC0 morphs
        co = base_co.copy()
        applied_morphs: dict[str, float] = {}
        age_w = float(np.clip((age_y - 25.0) / 48.0, 0.0, 0.85))
        if "Age_Old" in morph_bank:
            co += morph_bank["Age_Old"] * (age_w * 0.65)
            applied_morphs["Age_Old"] = round(age_w * 0.65, 4)

        for gk in [k for k in morph_bank if k.startswith("Gender")]:
            gv = float((gender_val - 0.5) * 0.8) if "male" in gk.lower() else float((0.5 - gender_val) * 0.8)
            co += morph_bank[gk] * gv
            applied_morphs[gk] = round(gv, 4)

        # Sample 12 distinct facial proportion morphs per identity
        chosen = rng.choice(morph_keys, size=min(12, len(morph_keys)), replace=False) if morph_keys else []
        for mk in chosen:
            w = float(rng.uniform(-0.45, 0.55))
            co += morph_bank[mk] * w
            applied_morphs[mk] = round(w, 4)

        # Subtle natural facial asymmetry (0.4 - 1.2 mm)
        asym_dir = rng.normal(0.0, 0.0005, size=(1, 3)).astype(np.float32)
        asym_w = np.clip((co[:, 0] + 0.08) / 0.16, 0.0, 1.0)[:, None]
        head_z_mask = np.clip((co[:, 2] - 1.38) / 0.12, 0.0, 1.0)[:, None]
        co += asym_dir * asym_w * head_z_mask

        me.vertices.foreach_set("co", co.ravel())
        me.update()

        # Skin pigmentation & age roughness/bump calibration across Fitzpatrick I..VI (head + shoulders in sync)
        tone_fac = float(np.clip((fitz - 1) / 5.0 + rng.uniform(-0.07, 0.07), 0.02, 0.98))
        hue_val = float(0.5 + rng.uniform(-0.015, 0.015))
        sat_val = float(rng.uniform(0.92, 1.10))
        val_val = float(np.clip(1.06 - 0.14 * tone_fac + rng.uniform(-0.05, 0.05), 0.72, 1.15))
        age_mul_v = float(0.10 + 0.85 * age_w)
        rgh_mul_v = float(rng.uniform(0.62, 0.86))
        sss_r = float(1.0 - 0.30 * tone_fac)
        sss_g = float(0.38 - 0.16 * tone_fac)
        sss_b = float(0.22 - 0.10 * tone_fac)
        for ctrl in (skin_ctrl, body_ctrl):
            ctrl["mix_tone"].inputs[0].default_value = tone_fac
            ctrl["hsv"].inputs["Hue"].default_value = hue_val
            ctrl["hsv"].inputs["Saturation"].default_value = sat_val
            ctrl["hsv"].inputs["Value"].default_value = val_val
            ctrl["age_mul"].inputs[1].default_value = age_mul_v
            ctrl["rgh_mul"].inputs[1].default_value = rgh_mul_v
            if "Subsurface Radius" in ctrl["bsdf"].inputs:
                ctrl["bsdf"].inputs["Subsurface Radius"].default_value = (sss_r, sss_g, sss_b)
        # Hair shade varies realistically with Fitzpatrick + age (greying past 55)
        grey_w = float(np.clip((age_y - 52.0) / 24.0, 0.0, 0.65))
        base_hair = max(0.018, 0.08 - 0.055 * tone_fac)
        h_r = base_hair * (1.0 - grey_w) + 0.24 * grey_w
        h_g = base_hair * 0.74 * (1.0 - grey_w) + 0.23 * grey_w
        h_b = base_hair * 0.56 * (1.0 - grey_w) + 0.22 * grey_w
        bsdf_h.inputs["Base Color"].default_value = (h_r, h_g, h_b, 1.0)
        # Natural human iris palette (dark brown, warm brown, hazel, amber, green, blue-grey, steel blue)
        iris_palette = [
            (0.16, 0.09, 0.045),
            (0.28, 0.16, 0.075),
            (0.36, 0.24, 0.10),
            (0.30, 0.27, 0.12),
            (0.18, 0.30, 0.19),
            (0.20, 0.31, 0.44),
            (0.24, 0.38, 0.54),
        ]
        ir_rgb = iris_palette[int(rng.integers(0, len(iris_palette)))]
        ir_scale = float(rng.uniform(0.85, 1.25))
        iris_hsv.inputs[7].default_value = (
            min(1.0, ir_rgb[0] * ir_scale),
            min(1.0, ir_rgb[1] * ir_scale),
            min(1.0, ir_rgb[2] * ir_scale),
            1.0,
        )

        # Compute head center
        z_max = float(co[:, 2].max())
        top_pts = co[co[:, 2] >= z_max - 0.24]
        hc = Vector((float(np.median(top_pts[:, 0])), float(np.median(top_pts[:, 1])), float(z_max - 0.115)))

        # Save exact calibrated GT head mesh (head + neck z >= z_max - 0.34)
        np.savez_compressed(idir / "gt_head.npz", verts=co.astype(np.float32), faces=faces)

        # Calibrated multi-view cameras with slight per-identity jitter
        focal_mm = float(rng.uniform(75.0, 95.0))
        cam_data.lens = focal_mm
        dist = float(rng.uniform(0.76, 0.88))
        views_spec = [
            ("03-01-front-head", "front", float(rng.uniform(-2.5, 2.5)), float(rng.uniform(-2.0, 2.0))),
            ("03-02-45-degree-head", "three_quarter_left", float(42.0 + rng.uniform(-4.0, 4.0)), float(rng.uniform(-2.0, 2.0))),
            ("03-03-profile-head", "profile_left", float(88.0 + rng.uniform(-3.0, 3.0)), float(rng.uniform(-2.0, 2.0))),
            ("03-05-back-head", "back", float(180.0 + rng.uniform(-3.0, 3.0)), float(rng.uniform(-2.0, 2.0))),
        ]
        set_lighting(scene, hc, "neutral_diffuse")
        cams_out = {}
        for vname, vkind, yaw_deg, pitch_deg in views_spec:
            yaw = math.radians(yaw_deg)
            pitch = math.radians(pitch_deg)
            pos = hc + Vector((
                math.sin(yaw) * math.cos(pitch) * dist,
                -math.cos(yaw) * math.cos(pitch) * dist,
                math.sin(pitch) * dist,
            ))
            cam_obj.location = pos
            cam_obj.rotation_euler = (hc - pos).normalized().to_track_quat("-Z", "Y").to_euler()
            bpy.context.view_layer.update()
            fp = refs_dir / f"{vname}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            cdict = opencv_camera_from_blender(cam_obj, res)
            cdict["kind"] = vkind
            cdict["image_path"] = str(fp)
            cams_out[vname] = cdict

        (idir / "cameras_gt.json").write_text(json.dumps(cams_out, indent=2), encoding="utf-8")

        # Paired relighting references from exact front camera
        paired_paths = {}
        if render_paired:
            pdir = idir / "paired_lighting"
            pdir.mkdir(exist_ok=True)
            # Restore front camera
            vname, _, yaw_deg, pitch_deg = views_spec[0]
            yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
            pos = hc + Vector((math.sin(yaw) * math.cos(pitch) * dist, -math.cos(yaw) * math.cos(pitch) * dist, math.sin(pitch) * dist))
            cam_obj.location = pos
            cam_obj.rotation_euler = (hc - pos).normalized().to_track_quat("-Z", "Y").to_euler()
            for lmode in ("hard_side", "backlight"):
                set_lighting(scene, hc, lmode)
                lfp = pdir / f"{lmode}.png"
                scene.render.filepath = str(lfp)
                bpy.ops.render.render(write_still=True)
                paired_paths[lmode] = str(lfp)

        # Expression ground truth (blink, smile) from exact front camera
        expr_paths = {}
        if render_expr:
            edir = idir / "expressions"
            edir.mkdir(exist_ok=True)
            set_lighting(scene, hc, "neutral_diffuse")
            for ename, edelta in expr_deltas.items():
                me.vertices.foreach_set("co", (co + edelta).ravel())
                me.update()
                efp = edir / f"{ename}.png"
                scene.render.filepath = str(efp)
                bpy.ops.render.render(write_still=True)
                expr_paths[ename] = str(efp)
            me.vertices.foreach_set("co", co.ravel())
            me.update()

        meta = {
            "id": ident_id,
            "split": split,
            "seed": seed,
            "provenance_class": "synthetic_cc0_calibrated_gt",
            "license": "CC0-1.0",
            "demographics": {
                "fitzpatrick": fitz,
                "age_years": age_y,
                "gender_param": gender_val,
                "skin_tone_factor": round(tone_fac, 4),
            },
            "focal_mm": round(focal_mm, 2),
            "distance_m": round(dist, 4),
            "applied_morphs": applied_morphs,
            "refs_dir": str(refs_dir),
            "cameras_gt_path": str(idir / "cameras_gt.json"),
            "gt_head_npz": str(idir / "gt_head.npz"),
            "paired_lighting": paired_paths,
            "expressions": expr_paths,
        }
        (idir / "identity_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        generated_records.append(meta)

    out_path.write_text(
        json.dumps(
            {
                "backend": backend,
                "count": len(generated_records),
                "res": res,
                "samples": samples,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "identities": [r["id"] for r in generated_records],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
