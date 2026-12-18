"""Calibrated Cycles OptiX Explicit-Strand Studio Hair Renderer (MIT).

Reuses moppet's exact `render_studio_bald.py` 7-light AgX studio rig + crew-neck tee + view poses,
mounts an explicit 100K-strand `CURVES` object with root-to-tip tapered radius and a calibrated
Principled Hair BSDF (`CHIANG` + `Curves Info -> Intercept` root-shadow-to-tip color ramp +
per-strand micro-melanin/tone variation + 16-bounce multiple scattering for luminous blonde hair),
and renders beauty RGB + exact hair alpha mask across all requested views (including Held-Out views!).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

# Import exact camera/tee helpers from sibling render_studio_bald.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_studio_bald import add_studio_crewneck_tee, apply_opencv_camera, enable_cycles_gpu


def create_curves_hair_object(
    name: str,
    strands_world: np.ndarray,
    *,
    root_radius_m: float = 0.000105,
    tip_radius_m: float = 0.000042,
    strand_rgb_lin: np.ndarray | None = None,
    strand_radius_scale: np.ndarray | None = None,
    strand_radius_m: np.ndarray | None = None,
    tip_taper_ratio: float = 0.42,
    shaft_taper_power: float = 1.55,
    physical_radius_mult: float = 1.0,
    hair_melanin: np.ndarray | None = None,
    hair_melanin_redness: np.ndarray | None = None,
    hair_tint_lin: np.ndarray | None = None,
    hair_sigma_a_rgb: np.ndarray | None = None,
    color_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    """Create a native Blender 5.x `CURVES` hair object from `(N_s, P, 3)` float32 world strands.

    Supports both legacy baked RGB (`hair_color`) AND Goal 08/09 physical attributes:
      - `strand_radius_m`: `(N_s,)` or `(N_s, P)` physical fiber radii in meters (root-to-tip tapered if 1D)
      - `hair_melanin`: `(N_s, P)` or `(N_s,)` FLOAT attribute for Principled Hair `MELANIN`
      - `hair_melanin_redness`: `(N_s, P)` or `(N_s,)` FLOAT attribute
      - `hair_tint_lin`: `(N_s, 3)` or `(N_s, P, 3)` FLOAT_COLOR attribute
      - `hair_sigma_a_rgb`: `(N_s, P, 3)` FLOAT_VECTOR `hair_absorption` attribute for Principled Hair `ABSORPTION`
    """
    pts = np.ascontiguousarray(strands_world, dtype=np.float32)
    n_s, n_p, _ = pts.shape
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([int(n_p)] * int(n_s))
    cd.attributes["position"].data.foreach_set("vector", pts.reshape(-1))
    # Smooth root-to-tip radius taper (fine feathery tips, dense rooted base)
    t_lin = np.linspace(0.0, 1.0, n_p, dtype=np.float32)
    t_pow = np.power(t_lin, float(shaft_taper_power))
    if strand_radius_m is not None:
        rm = np.asarray(strand_radius_m, dtype=np.float32) * float(physical_radius_mult)
        if rm.shape == (n_s, n_p):
            r_grid = np.clip(rm, 1.2e-5, 2.5e-3)
        elif rm.shape == (n_s,):
            r_taper = (1.0 - t_pow) + float(tip_taper_ratio) * t_pow
            r_grid = np.clip(rm[:, None] * r_taper[None, :], 1.2e-5, 2.5e-3)
        else:
            r_prof = (root_radius_m * (1.0 - t_pow) + tip_radius_m * t_pow).astype(np.float32)
            r_grid = np.broadcast_to(r_prof[None, :], (n_s, n_p)).copy()
    else:
        r_prof = (root_radius_m * (1.0 - t_pow) + tip_radius_m * t_pow).astype(np.float32)
        r_grid = np.broadcast_to(r_prof[None, :], (n_s, n_p)).copy()
    if strand_radius_scale is not None:
        rsc = np.asarray(strand_radius_scale, dtype=np.float32)
        if rsc.shape == (n_s, n_p):
            r_grid = r_grid * np.clip(rsc, 0.08, 2.5)
    radii = r_grid.reshape(-1).astype(np.float32)
    if "radius" not in cd.attributes:
        cd.attributes.new(name="radius", type="FLOAT", domain="POINT")
    cd.attributes["radius"].data.foreach_set("value", radii)
    if strand_rgb_lin is not None:
        rgb = np.asarray(strand_rgb_lin, dtype=np.float32)
        if rgb.shape == (n_s, n_p, 3):
            cs = np.asarray(color_scale, dtype=np.float32).reshape(1, 1, 3)
            rgb_s = np.clip(rgb * cs, 0.001, 0.995)
            rgba = np.ones((n_s, n_p, 4), dtype=np.float32)
            rgba[..., :3] = rgb_s
            attr = cd.attributes.new(name="hair_color", type="FLOAT_COLOR", domain="POINT")
            attr.data.foreach_set("color", rgba.reshape(-1))
    if hair_melanin is not None:
        mel = np.asarray(hair_melanin, dtype=np.float32)
        if mel.shape == (n_s,):
            mel = np.broadcast_to(mel[:, None], (n_s, n_p))
        if mel.shape == (n_s, n_p):
            a_mel = cd.attributes.new(name="hair_melanin", type="FLOAT", domain="POINT")
            a_mel.data.foreach_set("value", np.clip(mel, 0.0, 0.9999).reshape(-1))
    if hair_melanin_redness is not None:
        mred = np.asarray(hair_melanin_redness, dtype=np.float32)
        if mred.shape == (n_s,):
            mred = np.broadcast_to(mred[:, None], (n_s, n_p))
        if mred.shape == (n_s, n_p):
            a_red = cd.attributes.new(name="hair_melanin_redness", type="FLOAT", domain="POINT")
            a_red.data.foreach_set("value", np.clip(mred, 0.0, 1.0).reshape(-1))
    if hair_tint_lin is not None:
        ht = np.asarray(hair_tint_lin, dtype=np.float32)
        if ht.shape == (n_s, 3):
            ht = np.broadcast_to(ht[:, None, :], (n_s, n_p, 3))
        if ht.shape == (n_s, n_p, 3):
            rgba_t = np.ones((n_s, n_p, 4), dtype=np.float32)
            rgba_t[..., :3] = np.clip(ht, 0.02, 1.0)
            a_tint = cd.attributes.new(name="hair_tint", type="FLOAT_COLOR", domain="POINT")
            a_tint.data.foreach_set("color", rgba_t.reshape(-1))
    if hair_sigma_a_rgb is not None:
        sa = np.asarray(hair_sigma_a_rgb, dtype=np.float32)
        if sa.shape == (n_s, 3):
            sa = np.broadcast_to(sa[:, None, :], (n_s, n_p, 3))
        if sa.shape == (n_s, n_p, 3):
            a_sa = cd.attributes.new(name="hair_absorption", type="FLOAT_VECTOR", domain="POINT")
            a_sa.data.foreach_set("vector", np.maximum(sa, 0.0).reshape(-1))
    obj = bpy.data.objects.new(name, cd)
    bpy.context.collection.objects.link(obj)
    return obj


def build_calibrated_principled_hair_material(
    name: str,
    *,
    root_rgb_lin: tuple[float, float, float] = (0.15, 0.12, 0.10),
    mid_rgb_lin: tuple[float, float, float] = (0.20, 0.16, 0.13),
    tip_rgb_lin: tuple[float, float, float] = (0.25, 0.20, 0.16),
    model: str = "CHIANG",
    parametrization: str = "COLOR",
    melanin: float = 0.5,
    melanin_redness: float = 0.35,
    tint_lin: tuple[float, float, float] = (1.0, 1.0, 1.0),
    absorption_rgb: tuple[float, float, float] = (0.245, 0.52, 1.365),
    aspect_ratio: float = 0.85,
    roughness: float = 0.25,
    radial_roughness: float = 0.34,
    coat: float = 0.06,
    ior: float = 1.55,
    cuticle_angle_deg: float = 2.0,
    random_color: float = 0.06,
    random_roughness: float = 0.08,
    color_saturation: float = 1.0,
    reflection_weight: float = 1.0,
    transmission_weight: float = 1.0,
    secondary_reflection_weight: float = 1.0,
    use_point_color_attr: bool = False,
    use_point_melanin_attr: bool = False,
    use_point_tint_attr: bool = False,
    use_point_absorption_attr: bool = False,
) -> bpy.types.Material:
    """Build physical Principled Hair BSDF (`CHIANG` or Blender 5.x `HUANG`) in `COLOR`, `MELANIN`, or `ABSORPTION` mode."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    mod = str(model).upper()
    par = str(parametrization).upper()
    if hasattr(bsdf, "model"):
        bsdf.model = mod if mod in ("CHIANG", "HUANG") else "CHIANG"
    bsdf.parametrization = par if par in ("COLOR", "MELANIN", "ABSORPTION") else "COLOR"

    cinfo = nt.nodes.new("ShaderNodeHairInfo")

    if bsdf.parametrization == "MELANIN":
        if use_point_melanin_attr:
            a_m = nt.nodes.new("ShaderNodeAttribute")
            a_m.attribute_name = "hair_melanin"
            nt.links.new(a_m.outputs["Fac"], bsdf.inputs["Melanin"])
            a_r = nt.nodes.new("ShaderNodeAttribute")
            a_r.attribute_name = "hair_melanin_redness"
            nt.links.new(a_r.outputs["Fac"], bsdf.inputs["Melanin Redness"])
        else:
            bsdf.inputs["Melanin"].default_value = float(melanin)
            bsdf.inputs["Melanin Redness"].default_value = float(melanin_redness)
        if use_point_tint_attr:
            a_t = nt.nodes.new("ShaderNodeAttribute")
            a_t.attribute_name = "hair_tint"
            nt.links.new(a_t.outputs["Color"], bsdf.inputs["Tint"])
        else:
            bsdf.inputs["Tint"].default_value = (*tint_lin, 1.0)
        if "Random Color" in bsdf.inputs:
            bsdf.inputs["Random Color"].default_value = float(random_color)
    elif bsdf.parametrization == "ABSORPTION":
        if use_point_absorption_attr:
            a_sa = nt.nodes.new("ShaderNodeAttribute")
            a_sa.attribute_name = "hair_absorption"
            nt.links.new(a_sa.outputs["Vector"], bsdf.inputs["Absorption Coefficient"])
        else:
            bsdf.inputs["Absorption Coefficient"].default_value = tuple(float(x) for x in absorption_rgb)
    else:
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Hue"].default_value = 0.50
        hsv.inputs["Saturation"].default_value = float(color_saturation)
        m_val = nt.nodes.new("ShaderNodeMapRange")
        m_val.inputs["From Min"].default_value = 0.0
        m_val.inputs["From Max"].default_value = 1.0
        m_val.inputs["To Min"].default_value = 1.0 - float(random_color)
        m_val.inputs["To Max"].default_value = 1.0 + float(random_color)

        if use_point_color_attr:
            attr_n = nt.nodes.new("ShaderNodeAttribute")
            attr_n.attribute_name = "hair_color"
            nt.links.new(attr_n.outputs["Color"], hsv.inputs["Color"])
        else:
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            cr = ramp.color_ramp
            cr.interpolation = "B_SPLINE"
            cr.elements[0].position = 0.0
            cr.elements[0].color = (*root_rgb_lin, 1.0)
            cr.elements[1].position = 0.28
            cr.elements[1].color = (*mid_rgb_lin, 1.0)
            e2 = cr.elements.new(0.88)
            e2.color = (*tip_rgb_lin, 1.0)
            nt.links.new(cinfo.outputs["Intercept"], ramp.inputs["Fac"])
            nt.links.new(ramp.outputs["Color"], hsv.inputs["Color"])

        nt.links.new(cinfo.outputs["Random"], m_val.inputs["Value"])
        nt.links.new(m_val.outputs["Result"], hsv.inputs["Value"])
        nt.links.new(hsv.outputs["Color"], bsdf.inputs["Color"])

    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Radial Roughness" in bsdf.inputs:
        bsdf.inputs["Radial Roughness"].default_value = float(radial_roughness)
    if "Coat" in bsdf.inputs:
        bsdf.inputs["Coat"].default_value = float(coat)
    if "Aspect Ratio" in bsdf.inputs:
        bsdf.inputs["Aspect Ratio"].default_value = float(aspect_ratio)
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = float(ior)
    if "Offset" in bsdf.inputs:
        bsdf.inputs["Offset"].default_value = float(np.radians(cuticle_angle_deg))
    if "Random Roughness" in bsdf.inputs:
        bsdf.inputs["Random Roughness"].default_value = float(random_roughness)
    if "Reflection" in bsdf.inputs:
        bsdf.inputs["Reflection"].default_value = float(reflection_weight)
    if "Transmission" in bsdf.inputs:
        bsdf.inputs["Transmission"].default_value = float(transmission_weight)
    if "Secondary Reflection" in bsdf.inputs:
        bsdf.inputs["Secondary Reflection"].default_value = float(secondary_reflection_weight)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _save_render_outputs(sc, out_png: Path, *, save_raw_exr: bool = False) -> dict[str, str]:
    """Render once and save display PNG plus optional raw 32-bit float linear EXR."""
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    res_d = {"rgb": str(out_png)}
    if save_raw_exr:
        exr_path = out_png.with_suffix(".exr")
        orig_fmt = sc.render.image_settings.file_format
        orig_depth = sc.render.image_settings.color_depth
        orig_codec = sc.render.image_settings.exr_codec
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_mode = "RGB"
        sc.render.image_settings.color_depth = "32"
        sc.render.image_settings.exr_codec = "ZIP"
        bpy.data.images["Render Result"].save_render(filepath=str(exr_path), scene=sc)
        # Read back exact unclamped 32-bit float linear EXR radiance via Blender's native OpenEXR loader -> .linear.npy!
        npy_path = out_png.with_suffix(".linear.npy")
        exr_img = bpy.data.images.load(str(exr_path), check_existing=False)
        w_e, h_e = int(exr_img.size[0]), int(exr_img.size[1])
        pix = np.empty(w_e * h_e * 4, dtype=np.float32)
        exr_img.pixels.foreach_get(pix)
        lin_rgb = np.ascontiguousarray(pix.reshape(h_e, w_e, 4)[::-1, :, :3], dtype=np.float16)
        np.save(str(npy_path), lin_rgb)
        bpy.data.images.remove(exr_img)
        sc.render.image_settings.file_format = orig_fmt
        sc.render.image_settings.color_depth = orig_depth
        sc.render.image_settings.exr_codec = orig_codec
        res_d["exr"] = str(exr_path)
        res_d["linear_npy"] = str(npy_path)
    return res_d


def _configure_lighting_environment(
    sc,
    hc: Vector,
    bald_cfg: dict,
    lighting_env: str = "studio_matched",
    neutral_studio_lights: bool = False,
) -> tuple[list[tuple[bpy.types.Object, Vector]], dict[str, float]]:
    """Configure one of 6 calibrated shared scene lighting environments (NO light linking!)."""
    world = bpy.data.worlds.new(f"HairWorld_{lighting_env}")
    sc.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    lp = wnt.nodes.new("ShaderNodeLightPath")
    bg_cam = wnt.nodes.new("ShaderNodeBackground")
    cam_rgb = bald_cfg.get("world_cam_rgb", (0.145, 0.145, 0.145))
    if neutral_studio_lights or lighting_env != "studio_matched":
        cam_rgb = (0.145, 0.145, 0.145)
    bg_cam.inputs["Color"].default_value = (*cam_rgb, 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    mix_w = wnt.nodes.new("ShaderNodeMixShader")
    wnt.links.new(lp.outputs["Is Camera Ray"], mix_w.inputs["Fac"])
    wnt.links.new(bg_cam.outputs["Background"], mix_w.inputs[2])
    wnt.links.new(mix_w.outputs["Shader"], w_out.inputs["Surface"])

    RIG: list[tuple[bpy.types.Object, Vector]] = []
    le = float(bald_cfg.get("light_energy_scale", 1.0))
    per_light = bald_cfg.get("light_scale", {})

    if lighting_env == "hdr_env":
        # 100% clean-room Blender procedural physical multiple-scattering Nishita daylight sky!
        sky = wnt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "MULTIPLE_SCATTERING"
        sky.sun_disc = True
        sky.sun_intensity = 0.85
        sky.sun_elevation = float(np.radians(34.0))
        sky.sun_rotation = float(np.radians(42.0))
        sky.air_density = 1.15
        bg_env = wnt.nodes.new("ShaderNodeBackground")
        bg_env.inputs["Strength"].default_value = 0.14
        wnt.links.new(sky.outputs["Color"], bg_env.inputs["Color"])
        wnt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
        return RIG, {}

    if lighting_env == "neutral_diffuse":
        bg_env = wnt.nodes.new("ShaderNodeBackground")
        bg_env.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg_env.inputs["Strength"].default_value = 0.62
        wnt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
        rig_table = [
            ("DiffTop",   Vector(( 0.00, -0.10,  1.05)), 18.0, 1.80, (1.0, 1.0, 1.0)),
            ("DiffFront", Vector(( 0.00, -1.15,  0.20)), 14.0, 1.80, (1.0, 1.0, 1.0)),
            ("DiffBack",  Vector(( 0.00,  1.15,  0.25)), 14.0, 1.80, (1.0, 1.0, 1.0)),
        ]
    elif lighting_env == "directional_key":
        bg_env = wnt.nodes.new("ShaderNodeBackground")
        bg_env.inputs["Color"].default_value = (0.30, 0.31, 0.33, 1.0)
        bg_env.inputs["Strength"].default_value = 0.18
        wnt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
        rig_table = [
            ("HardKey",   Vector(( 0.82, -0.82,  0.65)), 52.0, 0.32, (1.00, 0.99, 0.97)),
            ("SoftFill",  Vector((-0.90, -0.70,  0.10)),  5.5, 1.40, (0.96, 0.98, 1.00)),
        ]
    elif lighting_env == "backlight":
        bg_env = wnt.nodes.new("ShaderNodeBackground")
        bg_env.inputs["Color"].default_value = (0.24, 0.25, 0.27, 1.0)
        bg_env.inputs["Strength"].default_value = 0.16
        wnt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
        rig_table = [
            ("BackRimL",  Vector(( 0.45,  0.95,  0.48)), 78.0, 0.65, (1.00, 0.99, 0.98)),
            ("BackRimR",  Vector((-0.45,  0.95,  0.48)), 78.0, 0.65, (1.00, 0.99, 0.98)),
            ("FrontFill", Vector(( 0.00, -1.10,  0.18)),  9.5, 1.40, (0.98, 0.99, 1.00)),
        ]
    elif lighting_env == "grazing_rim":
        bg_env = wnt.nodes.new("ShaderNodeBackground")
        bg_env.inputs["Color"].default_value = (0.20, 0.21, 0.23, 1.0)
        bg_env.inputs["Strength"].default_value = 0.14
        wnt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
        rig_table = [
            ("GrazeL",    Vector(( 1.05,  0.08,  0.22)), 48.0, 0.38, (1.00, 1.00, 1.00)),
            ("GrazeR",    Vector((-1.05,  0.08,  0.22)), 48.0, 0.38, (1.00, 1.00, 1.00)),
            ("GrazeFront",Vector(( 0.00, -1.15,  0.22)),  6.5, 1.40, (0.98, 0.99, 1.00)),
        ]
    elif lighting_env == "overhead_top":
        bg_env = wnt.nodes.new("ShaderNodeBackground")
        bg_env.inputs["Color"].default_value = (0.22, 0.23, 0.25, 1.0)
        bg_env.inputs["Strength"].default_value = 0.16
        wnt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
        rig_table = [
            ("TopSpot",   Vector(( 0.08, -0.18,  1.05)), 62.0, 0.42, (1.00, 0.99, 0.98)),
            ("SoftBounce",Vector(( 0.00, -0.95, -0.35)),  7.5, 1.60, (0.94, 0.96, 1.00)),
        ]
    elif lighting_env == "practical_mixed":
        bg_env = wnt.nodes.new("ShaderNodeBackground")
        bg_env.inputs["Color"].default_value = (0.18, 0.20, 0.26, 1.0)
        bg_env.inputs["Strength"].default_value = 0.15
        wnt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
        rig_table = [
            ("WarmKey3200K",  Vector(( 0.78, -0.82,  0.38)), 46.0, 0.48, (1.00, 0.76, 0.54)),
            ("CoolRim7200K",  Vector((-0.78,  0.72,  0.42)), 58.0, 0.55, (0.68, 0.84, 1.00)),
            ("NeutralFill",   Vector((-0.60, -0.90,  0.08)),  6.0, 1.40, (0.96, 0.97, 1.00)),
        ]
    else:
        # Calibrated studio_matched 7-light softbox rig (with optional neutral D65 white lamps)
        bg_env = wnt.nodes.new("ShaderNodeBackground")
        bg_env.inputs["Color"].default_value = (0.28, 0.28, 0.28, 1.0) if neutral_studio_lights else (0.28, 0.28, 0.30, 1.0)
        bg_env.inputs["Strength"].default_value = 0.38
        wnt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
        KEY_OFF = Vector((0.60, -0.95, 0.42))
        c_w = (1.0, 1.0, 1.0)
        rig_table = [
            ("Key",       KEY_OFF,                      14.8, 0.95, c_w if neutral_studio_lights else (1.00, 0.96, 0.97)),
            ("Fill",      Vector((-0.75, -0.80,  0.15)), 9.8, 1.25, c_w if neutral_studio_lights else (0.98, 0.97, 1.00)),
            ("SideKeyR",  Vector((-0.95,  0.05,  0.35)), 9.2, 1.05, c_w if neutral_studio_lights else (1.00, 0.96, 0.97)),
            ("Clamshell", Vector((-0.10, -1.10, -0.20)), 2.0, 1.30, c_w if neutral_studio_lights else (1.00, 0.96, 0.98)),
            ("Top",       Vector(( 0.00, -0.05,  0.92)),16.8, 1.05, c_w if neutral_studio_lights else (1.00, 0.96, 0.97)),
            ("BackKeyL",  Vector(( 0.65,  0.95,  0.42)),39.0, 1.05, c_w if neutral_studio_lights else (1.00, 0.95, 0.95)),
            ("BackKeyR",  Vector((-0.65,  0.95,  0.38)),37.0, 1.10, c_w if neutral_studio_lights else (1.00, 0.95, 0.95)),
        ]

    for nm, off, en, sz, col in rig_table:
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy = en * (le * float(per_light.get(nm, 1.0)) if lighting_env == "studio_matched" else 1.0)
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(nm, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = hc + off
        lo.rotation_euler = (hc - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        RIG.append((lo, off.copy()))
    return RIG, {lo.name: lo.data.energy for lo, _ in RIG}


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out_p = Path(argv[1]) if len(argv) >= 2 else None
    OUT = Path(cfg["out_dir"]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)

    # Load base studio config (same 7-light softbox rig, AgX, tee, skin HSV grade!)
    bald_cfg = json.loads(Path(cfg["studio_cfg_json"]).read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=cfg["in_blend"])
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT", "CURVES", "CURVE") or "hair" in o.name.lower():
            bpy.data.objects.remove(o, do_unlink=True)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    body = max(meshes, key=lambda o: len(o.data.vertices))
    hc = Vector(bald_cfg["head_center"])
    z_chin = float(bald_cfg["z_chin"])

    # Exact skin lookdev matching studio_bald
    sat = float(bald_cfg.get("skin_sat", 1.0))
    val = float(bald_cfg.get("skin_val", 1.0))
    hue = float(bald_cfg.get("skin_hue", 0.5))
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nm = mat.name.lower()
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        if "skin" in nm or "body" in nm:
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = float(bald_cfg.get("sss_weight", 0.20))
            if "Specular IOR Level" in bsdf.inputs:
                sp = bsdf.inputs["Specular IOR Level"]
                for lk in list(sp.links):
                    mat.node_tree.links.remove(lk)
                sp.default_value = float(bald_cfg.get("spec_ior_level", 0.32))
            bc = bsdf.inputs["Base Color"]
            if bc.is_linked and (abs(sat - 1.0) > 1e-4 or abs(val - 1.0) > 1e-4 or abs(hue - 0.5) > 1e-5):
                src_sock = bc.links[0].from_socket
                hsv_sk = mat.node_tree.nodes.new("ShaderNodeHueSaturation")
                hsv_sk.inputs["Hue"].default_value = hue
                hsv_sk.inputs["Saturation"].default_value = sat
                hsv_sk.inputs["Value"].default_value = val
                mat.node_tree.links.new(src_sock, hsv_sk.inputs["Color"])
                mat.node_tree.links.new(hsv_sk.outputs["Color"], bc)

    tee = None
    if bald_cfg.get("tee", True):
        tee = add_studio_crewneck_tee(
            body,
            z_chin - float(bald_cfg.get("collar_front_drop_m", 0.100)),
            z_chin - float(bald_cfg.get("collar_back_drop_m", 0.055)),
            tuple(bald_cfg.get("shirt_rgb", (0.048, 0.047, 0.056))),
            bald_cfg,
        )

    # Load explicit hair strands & optional per-point linear RGB, physical pigment & calibrated radii
    sd = np.load(cfg["strands_npz"])
    diag_pass = str(cfg.get("diagnostic_pass", "beauty")).lower()
    if diag_pass == "guide_only" and "guides" in sd:
        strands = sd["guides"].astype(np.float32)
    else:
        strands = sd["strands"].astype(np.float32)
    sel_mask = None
    if diag_pass == "single_lock" and cfg.get("single_lock_ids"):
        if "macro_lock_id" in sd:
            lids = np.asarray(sd["macro_lock_id"], dtype=np.int32)
        elif "child_guide_idx" in sd:
            lids = np.asarray(sd["child_guide_idx"][:, 0], dtype=np.int32) // 48
        else:
            lids = np.arange(len(strands), dtype=np.int32) // max(1, len(strands) // 44)
        keep_ids = set(int(x) for x in cfg["single_lock_ids"])
        sel_mask = np.isin(lids, list(keep_ids))
        if int(sel_mask.sum()) >= 16:
            strands = strands[sel_mask]
    hcfg = cfg["hair_material"]
    param_mode = str(hcfg.get("parametrization", "COLOR")).upper()
    model_mode = str(hcfg.get("model", "CHIANG")).upper()
    def _maybe_sel(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        if diag_pass == "guide_only":
            return None
        return arr[sel_mask] if sel_mask is not None and len(arr) == len(sel_mask) else arr
    strand_rgb = _maybe_sel(sd["strand_rgb_lin"].astype(np.float32) if ("strand_rgb_lin" in sd and cfg.get("use_point_color", True)) else None)
    strand_rscale = _maybe_sel(sd["strand_radius_scale"].astype(np.float32) if ("strand_radius_scale" in sd and hcfg.get("use_radius_scale", True)) else None)
    strand_rm = _maybe_sel(sd["strand_radius_m"].astype(np.float32) if ("strand_radius_m" in sd and hcfg.get("use_physical_radii", False)) else None)
    hair_mel = _maybe_sel(sd["hair_melanin"].astype(np.float32) if ("hair_melanin" in sd and hcfg.get("use_point_melanin", True)) else None)
    hair_mred = _maybe_sel(sd["hair_melanin_redness"].astype(np.float32) if ("hair_melanin_redness" in sd and hcfg.get("use_point_melanin", True)) else None)
    hair_tint = _maybe_sel(sd["hair_tint_lin"].astype(np.float32) if ("hair_tint_lin" in sd and hcfg.get("use_point_tint", True)) else None)
    hair_sa = _maybe_sel(sd["hair_sigma_a_rgb"].astype(np.float32) if ("hair_sigma_a_rgb" in sd and hcfg.get("use_point_absorption", True)) else None)
    color_scale = tuple(hcfg.get("color_scale", (1.0, 1.0, 1.0)))
    hair_obj = create_curves_hair_object(
        "MoppetHair100K",
        strands,
        root_radius_m=float(hcfg.get("root_radius_m", 0.000105)),
        tip_radius_m=float(hcfg.get("tip_radius_m", 0.000042)),
        strand_rgb_lin=strand_rgb,
        strand_radius_scale=strand_rscale,
        strand_radius_m=strand_rm,
        tip_taper_ratio=float(hcfg.get("tip_taper_ratio", 0.42)),
        shaft_taper_power=float(hcfg.get("shaft_taper_power", 1.55)),
        physical_radius_mult=float(hcfg.get("physical_radius_mult", 1.0)),
        hair_melanin=hair_mel,
        hair_melanin_redness=hair_mred,
        hair_tint_lin=hair_tint,
        hair_sigma_a_rgb=hair_sa,
        color_scale=color_scale,
    )
    hair_mat = build_calibrated_principled_hair_material(
        f"MoppetHairPrincipled_{model_mode}_{param_mode}",
        root_rgb_lin=tuple(hcfg.get("root_rgb_lin", (0.15, 0.12, 0.10))),
        mid_rgb_lin=tuple(hcfg.get("mid_rgb_lin", (0.20, 0.16, 0.13))),
        tip_rgb_lin=tuple(hcfg.get("tip_rgb_lin", (0.25, 0.20, 0.16))),
        model=model_mode,
        parametrization=param_mode,
        melanin=float(hcfg.get("melanin", 0.50)),
        melanin_redness=float(hcfg.get("melanin_redness", 0.35)),
        tint_lin=tuple(hcfg.get("tint_lin", (1.0, 1.0, 1.0))),
        absorption_rgb=tuple(hcfg.get("absorption_rgb", (0.245, 0.52, 1.365))),
        aspect_ratio=float(hcfg.get("aspect_ratio", 0.85)),
        roughness=float(hcfg.get("roughness", 0.25)),
        radial_roughness=float(hcfg.get("radial_roughness", 0.34)),
        coat=float(hcfg.get("coat", 0.06)),
        ior=float(hcfg.get("ior", 1.55)),
        cuticle_angle_deg=float(hcfg.get("cuticle_angle_deg", 2.0)),
        random_color=float(hcfg.get("random_color", 0.06)),
        random_roughness=float(hcfg.get("random_roughness", 0.08)),
        color_saturation=float(hcfg.get("color_saturation", 1.0)),
        reflection_weight=float(hcfg.get("reflection_weight", 1.0)),
        transmission_weight=float(hcfg.get("transmission_weight", 1.0)),
        secondary_reflection_weight=float(hcfg.get("secondary_reflection_weight", 1.0)),
        use_point_color_attr=(strand_rgb is not None),
        use_point_melanin_attr=(hair_mel is not None and hair_mred is not None),
        use_point_tint_attr=(hair_tint is not None),
        use_point_absorption_attr=(hair_sa is not None),
    )
    hair_obj.data.materials.append(hair_mat)
    hair_obj.pass_index = 5

    # Optional V5 Goal 20 Diagnostic Pass Overrides (default "beauty" leaves pipeline 100% unchanged!)
    if diag_pass in ("clay_ao", "guide_only"):
        clay_m = bpy.data.materials.new("DiagClayAO")
        clay_m.use_nodes = True
        cnt = clay_m.node_tree; cnt.nodes.clear()
        co = cnt.nodes.new("ShaderNodeOutputMaterial")
        cdiff = cnt.nodes.new("ShaderNodeBsdfPrincipled")
        ao_n = cnt.nodes.new("ShaderNodeAmbientOcclusion")
        ao_n.samples = 8
        ao_n.inputs["Distance"].default_value = 0.045
        ao_n.inputs["Color"].default_value = (0.48, 0.48, 0.50, 1.0)
        cdiff.inputs["Roughness"].default_value = 0.82
        if "Specular IOR Level" in cdiff.inputs:
            cdiff.inputs["Specular IOR Level"].default_value = 0.12
        cnt.links.new(ao_n.outputs["Color"], cdiff.inputs["Base Color"])
        cnt.links.new(cdiff.outputs["BSDF"], co.inputs["Surface"])
        hair_obj.data.materials[0] = clay_m
        if diag_pass == "guide_only":
            # Make 2,048 guide curves clearly visible in clay render (0.55 mm radius)
            n_pts_g = len(hair_obj.data.attributes["radius"].data)
            hair_obj.data.attributes["radius"].data.foreach_set("value", np.full(n_pts_g, 0.00055, dtype=np.float32))
    elif diag_pass == "tangent":
        tan_m = bpy.data.materials.new("DiagTangent")
        tan_m.use_nodes = True
        tnt = tan_m.node_tree; tnt.nodes.clear()
        to = tnt.nodes.new("ShaderNodeOutputMaterial")
        tem = tnt.nodes.new("ShaderNodeEmission")
        thi = tnt.nodes.new("ShaderNodeHairInfo")
        vmap = tnt.nodes.new("ShaderNodeVectorMath")
        vmap.operation = "SCALE"; vmap.inputs["Scale"].default_value = 0.5
        vadd = tnt.nodes.new("ShaderNodeVectorMath")
        vadd.operation = "ADD"; vadd.inputs[1].default_value = (0.5, 0.5, 0.5)
        tnt.links.new(thi.outputs["Tangent Normal"], vmap.inputs[0])
        tnt.links.new(vmap.outputs["Vector"], vadd.inputs[0])
        tnt.links.new(vadd.outputs["Vector"], tem.inputs["Color"])
        tnt.links.new(tem.outputs["Emission"], to.inputs["Surface"])
        hair_obj.data.materials[0] = tan_m
    elif diag_pass == "pigment":
        pig_m = bpy.data.materials.new("DiagPigment")
        pig_m.use_nodes = True
        pnt = pig_m.node_tree; pnt.nodes.clear()
        po = pnt.nodes.new("ShaderNodeOutputMaterial")
        pem = pnt.nodes.new("ShaderNodeEmission")
        if "intrinsic_albedo_lin" in sd and sel_mask is None:
            alb = sd["intrinsic_albedo_lin"].astype(np.float32)
            rgba_p = np.ones((alb.shape[0], alb.shape[1], 4), dtype=np.float32)
            rgba_p[..., :3] = np.clip(alb, 0.001, 0.995)
            ap = hair_obj.data.attributes.new(name="diag_pigment", type="FLOAT_COLOR", domain="POINT")
            ap.data.foreach_set("color", rgba_p.reshape(-1))
            pa = pnt.nodes.new("ShaderNodeAttribute"); pa.attribute_name = "diag_pigment"
            pnt.links.new(pa.outputs["Color"], pem.inputs["Color"])
        elif strand_rgb is not None:
            pa = pnt.nodes.new("ShaderNodeAttribute"); pa.attribute_name = "hair_color"
            pnt.links.new(pa.outputs["Color"], pem.inputs["Color"])
        else:
            pem.inputs["Color"].default_value = (*tuple(hcfg.get("mid_rgb_lin", (0.2, 0.2, 0.2))), 1.0)
        pnt.links.new(pem.outputs["Emission"], po.inputs["Surface"])
        hair_obj.data.materials[0] = pig_m
    elif diag_pass == "radius":
        rad_m = bpy.data.materials.new("DiagRadius")
        rad_m.use_nodes = True
        rnt = rad_m.node_tree; rnt.nodes.clear()
        ro = rnt.nodes.new("ShaderNodeOutputMaterial")
        rem = rnt.nodes.new("ShaderNodeEmission")
        ra = rnt.nodes.new("ShaderNodeAttribute"); ra.attribute_name = "radius"
        rmap = rnt.nodes.new("ShaderNodeMapRange")
        rmap.inputs["From Min"].default_value = 0.000015  # 15 um
        rmap.inputs["From Max"].default_value = 0.000120  # 120 um
        rcr = rnt.nodes.new("ShaderNodeValToRGB")
        rcr.color_ramp.elements[0].color = (0.05, 0.15, 0.85, 1.0)
        rcr.color_ramp.elements[1].color = (0.98, 0.22, 0.08, 1.0)
        e_mid = rcr.color_ramp.elements.new(0.5); e_mid.color = (0.15, 0.88, 0.35, 1.0)
        rnt.links.new(ra.outputs["Fac"], rmap.inputs["Value"])
        rnt.links.new(rmap.outputs["Result"], rcr.inputs["Fac"])
        rnt.links.new(rcr.outputs["Color"], rem.inputs["Color"])
        rnt.links.new(rem.outputs["Emission"], ro.inputs["Surface"])
        hair_obj.data.materials[0] = rad_m
    elif diag_pass == "depth":
        dep_m = bpy.data.materials.new("DiagDepth")
        dep_m.use_nodes = True
        dnt = dep_m.node_tree; dnt.nodes.clear()
        do = dnt.nodes.new("ShaderNodeOutputMaterial")
        dem = dnt.nodes.new("ShaderNodeEmission")
        cdat = dnt.nodes.new("ShaderNodeCameraData")
        dmap = dnt.nodes.new("ShaderNodeMapRange")
        dmap.inputs["From Min"].default_value = float(cfg.get("diag_depth_min_m", 0.55))
        dmap.inputs["From Max"].default_value = float(cfg.get("diag_depth_max_m", 1.05))
        dmap.inputs["To Min"].default_value = 1.0
        dmap.inputs["To Max"].default_value = 0.0
        dnt.links.new(cdat.outputs["View Z Depth"], dmap.inputs["Value"])
        dnt.links.new(dmap.outputs["Result"], dem.inputs["Color"])
        dnt.links.new(dem.outputs["Emission"], do.inputs["Surface"])
        hair_obj.data.materials[0] = dep_m
    elif diag_pass == "specular_r":
        if "Transmission" in hair_mat.node_tree.nodes[1].inputs:
            pass
        for nd in hair_mat.node_tree.nodes:
            if nd.type == "BSDF_HAIR_PRINCIPLED":
                if "Reflection" in nd.inputs:
                    nd.inputs["Reflection"].default_value = 1.0
                if "Transmission" in nd.inputs:
                    nd.inputs["Transmission"].default_value = 0.0
                if "Secondary Reflection" in nd.inputs:
                    nd.inputs["Secondary Reflection"].default_value = 0.0
    elif diag_pass == "cap_only":
        hair_obj.hide_render = True

    # Optional explicit 3D beard / mustache / stubble curves (independent physical BSDF, pass_index=6!)
    beard_obj = None
    if cfg.get("beard_strands_npz") and Path(cfg["beard_strands_npz"]).exists():
        bd_npz = np.load(cfg["beard_strands_npz"])
        b_strands = bd_npz["strands"].astype(np.float32)
        bcfg = cfg.get("beard_material", {})
        b_par = str(bcfg.get("parametrization", "COLOR")).upper()
        b_mod = str(bcfg.get("model", "CHIANG")).upper()
        b_rgb = bd_npz["strand_rgb_lin"].astype(np.float32) if "strand_rgb_lin" in bd_npz else None
        b_rm = bd_npz["strand_radius_m"].astype(np.float32) if ("strand_radius_m" in bd_npz and bcfg.get("use_physical_radii", False)) else None
        b_mel = bd_npz["hair_melanin"].astype(np.float32) if "hair_melanin" in bd_npz else None
        b_mred = bd_npz["hair_melanin_redness"].astype(np.float32) if "hair_melanin_redness" in bd_npz else None
        b_tint = bd_npz["hair_tint_lin"].astype(np.float32) if "hair_tint_lin" in bd_npz else None
        b_sa = bd_npz["hair_sigma_a_rgb"].astype(np.float32) if "hair_sigma_a_rgb" in bd_npz else None
        b_cs = tuple(bcfg.get("color_scale", (1.0, 1.0, 1.0)))
        beard_obj = create_curves_hair_object(
            "MoppetBeard50K",
            b_strands,
            root_radius_m=float(bcfg.get("root_radius_m", 0.000095)),
            tip_radius_m=float(bcfg.get("tip_radius_m", 0.000042)),
            strand_rgb_lin=b_rgb,
            strand_radius_m=b_rm,
            tip_taper_ratio=float(bcfg.get("tip_taper_ratio", 0.44)),
            shaft_taper_power=float(bcfg.get("shaft_taper_power", 2.2)),
            physical_radius_mult=float(bcfg.get("physical_radius_mult", 1.0)),
            hair_melanin=b_mel,
            hair_melanin_redness=b_mred,
            hair_tint_lin=b_tint,
            hair_sigma_a_rgb=b_sa,
            color_scale=b_cs,
        )
        b_mat = build_calibrated_principled_hair_material(
            f"MoppetBeardPrincipled_{b_mod}_{b_par}",
            root_rgb_lin=tuple(bcfg.get("root_rgb_lin", (0.06, 0.045, 0.035))),
            mid_rgb_lin=tuple(bcfg.get("mid_rgb_lin", (0.09, 0.07, 0.055))),
            tip_rgb_lin=tuple(bcfg.get("tip_rgb_lin", (0.14, 0.11, 0.09))),
            model=b_mod,
            parametrization=b_par,
            aspect_ratio=float(bcfg.get("aspect_ratio", 0.85)),
            roughness=float(bcfg.get("roughness", 0.34)),
            radial_roughness=float(bcfg.get("radial_roughness", 0.44)),
            coat=float(bcfg.get("coat", 0.04)),
            ior=float(bcfg.get("ior", 1.55)),
            cuticle_angle_deg=float(bcfg.get("cuticle_angle_deg", 2.5)),
            random_color=float(bcfg.get("random_color", 0.08)),
            use_point_color_attr=(b_rgb is not None),
            use_point_melanin_attr=(b_mel is not None and b_mred is not None),
            use_point_tint_attr=(b_tint is not None),
            use_point_absorption_attr=(b_sa is not None),
        )
        beard_obj.data.materials.append(b_mat)
        beard_obj.pass_index = 6

    # Optional recessed matte under-scalp root cap (fades smoothly to alpha=0 well inside hairline -> 0% forehead bleed!)
    root_cap_obj = None
    if cfg.get("root_cap_npz") and Path(cfg["root_cap_npz"]).exists():
        rcd = np.load(cfg["root_cap_npz"])
        rc_v = rcd["verts"].astype(np.float32)
        rc_f = rcd["faces"].astype(np.int32)
        rc_a = rcd["alpha"].astype(np.float32)
        rc_mesh = bpy.data.meshes.new("MoppetRootCapMesh")
        rc_mesh.from_pydata(rc_v.tolist(), [], rc_f.tolist())
        rc_mesh.update()
        a_attr = rc_mesh.attributes.new("cap_alpha", "FLOAT", "POINT")
        a_attr.data.foreach_set("value", rc_a.ravel())
        rc_mat = bpy.data.materials.new("MoppetRootCapMat")
        rc_mat.use_nodes = True
        rnt = rc_mat.node_tree
        rnt.nodes.clear()
        r_out = rnt.nodes.new("ShaderNodeOutputMaterial")
        r_mix = rnt.nodes.new("ShaderNodeMixShader")
        r_trn = rnt.nodes.new("ShaderNodeBsdfTransparent")
        r_prn = rnt.nodes.new("ShaderNodeBsdfPrincipled")
        r_prn.inputs["Roughness"].default_value = 0.88
        if "Specular IOR Level" in r_prn.inputs:
            r_prn.inputs["Specular IOR Level"].default_value = 0.08
        rc_rgb = tuple(hcfg.get("root_cap_rgb_lin", hcfg.get("root_rgb_lin", (0.12, 0.10, 0.08))))
        r_prn.inputs["Base Color"].default_value = (
            float(min(0.95, rc_rgb[0] * color_scale[0])),
            float(min(0.95, rc_rgb[1] * color_scale[1])),
            float(min(0.95, rc_rgb[2] * color_scale[2])),
            1.0,
        )
        r_att = rnt.nodes.new("ShaderNodeAttribute")
        r_att.attribute_name = "cap_alpha"
        r_mul = rnt.nodes.new("ShaderNodeMath")
        r_mul.operation = "MULTIPLY"
        r_mul.inputs[1].default_value = float(hcfg.get("root_cap_opacity", 0.92))
        rnt.links.new(r_att.outputs["Fac"], r_mul.inputs[0])
        rnt.links.new(r_mul.outputs["Value"], r_mix.inputs["Fac"])
        rnt.links.new(r_trn.outputs["BSDF"], r_mix.inputs[1])
        rnt.links.new(r_prn.outputs["BSDF"], r_mix.inputs[2])
        rnt.links.new(r_mix.outputs["Shader"], r_out.inputs["Surface"])
        rc_mesh.materials.append(rc_mat)
        root_cap_obj = bpy.data.objects.new("MoppetRootCap", rc_mesh)
        bpy.context.collection.objects.link(root_cap_obj)
        # Distinct pass_index=7 (hair=5, beard=6) ensures opaque under-scalp caps NEVER inflate hair_mask or beard_mask!
        root_cap_obj.pass_index = 5 if bool(hcfg.get("cap_in_hair_mask", False)) else 7
        if diag_pass in ("no_cap", "guide_only", "single_lock", "tangent", "pigment", "radius"):
            root_cap_obj.hide_render = True

    # Enable Cycles OptiX GPU with full physical hair multi-scattering bounces!
    # Note: Hair R/TRT multiple scattering uses glossy_bounces AND transmission_bounces; default matches max_bounces!
    sc = bpy.context.scene
    backend = enable_cycles_gpu(sc, samples=int(cfg.get("samples", 64)))
    sc.cycles.use_denoising = bool(cfg.get("use_denoising", True))
    if sc.cycles.use_denoising:
        if hasattr(sc.cycles, "denoising_prefilter"):
            sc.cycles.denoising_prefilter = str(cfg.get("denoising_prefilter", "ACCURATE"))
        if hasattr(sc.cycles, "denoising_input_passes"):
            sc.cycles.denoising_input_passes = str(cfg.get("denoising_input_passes", "RGB_ALBEDO_NORMAL"))
    max_b = 1 if diag_pass == "direct_only" else int(cfg.get("max_bounces", 32))
    sc.cycles.max_bounces = max_b
    sc.cycles.diffuse_bounces = int(cfg.get("diffuse_bounces", min(16, max_b)))
    sc.cycles.glossy_bounces = int(cfg.get("glossy_bounces", max_b))
    sc.cycles.transmission_bounces = int(cfg.get("transmission_bounces", max_b))
    sc.cycles.transparent_max_bounces = int(cfg.get("transparent_max_bounces", max_b))
    c_shape = str(hcfg.get("curve_shape", cfg.get("curve_shape", "THICK"))).upper()
    if c_shape == "ROUNDED":
        c_shape = "THICK"
    elif c_shape == "RIBBON":
        c_shape = "RIBBONS"
    c_sub = int(hcfg.get("curve_subdivisions", cfg.get("curve_subdivisions", 3)))
    if hasattr(sc, "cycles_curves"):
        sc.cycles_curves.shape = c_shape
        sc.cycles_curves.subdivisions = c_sub
    elif hasattr(sc.cycles, "curve_shape"):
        sc.cycles.curve_shape = c_shape
    sc.cycles.sample_clamp_indirect = float(cfg.get("sample_clamp_indirect", 10.0))
    print(
        f"[studio_hair_cycles] backend={backend} model={model_mode}/{param_mode} strands={strands.shape} "
        f"bounces={sc.cycles.max_bounces}(g={sc.cycles.glossy_bounces},t={sc.cycles.transmission_bounces}) "
        f"denoise={sc.cycles.use_denoising} shape={c_shape} sub={c_sub}",
        flush=True,
    )

    sc.render.film_transparent = False
    sc.view_settings.view_transform = str(cfg.get("view_transform", "AgX"))
    sc.view_settings.look = str(cfg.get("view_look", "None"))
    sc.view_settings.exposure = float(cfg.get("exposure", 0.0))
    sc.view_settings.gamma = 1.0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"

    lighting_env = str(cfg.get("lighting_env", "studio_matched"))
    neutral_studio_lights = bool(cfg.get("neutral_studio_lights", False))
    RIG, BASE_ENERGY = _configure_lighting_environment(
        sc, hc, bald_cfg, lighting_env=lighting_env, neutral_studio_lights=neutral_studio_lights
    )
    wnt = sc.world.node_tree
    le = float(bald_cfg.get("light_energy_scale", 1.0))
    KEY_OFF = Vector((0.60, -0.95, 0.42))

    # Optional native Cycles Light Linking: keeps body/skin studio lighting 100.0% untouched while balancing hair lighting!
    HAIR_RIG = []
    HAIR_BASE_ENERGY = {}
    h_light_gains = cfg.get("hair_light_gains")
    if h_light_gains:
        col_body = bpy.data.collections.new("Col_BodyOnly")
        col_hair = bpy.data.collections.new("Col_HairOnly")
        sc.collection.children.link(col_body)
        sc.collection.children.link(col_hair)
        for ob in bpy.data.objects:
            if ob.type == "MESH" and ob is not root_cap_obj:
                col_body.objects.link(ob)
        col_hair.objects.link(hair_obj)
        if beard_obj is not None:
            col_hair.objects.link(beard_obj)
        if root_cap_obj is not None:
            col_hair.objects.link(root_cap_obj)
        for lo, _ in RIG:
            lo.light_linking.receiver_collection = col_body
        fg = float(h_light_gains.get("front", 1.0))
        sg = float(h_light_gains.get("side", 1.0))
        bg = float(h_light_gains.get("back", 1.0))
        tg = float(h_light_gains.get("top", 1.0))
        hair_rig_table = [
            ("Hair_Key",       KEY_OFF,                     14.8 * fg, 1.05, (1.00, 0.96, 0.97)),
            ("Hair_Fill",      Vector((-0.75, -0.80, 0.15)), 9.8 * fg, 1.25, (0.98, 0.97, 1.00)),
            ("Hair_Clamshell", Vector((-0.10, -1.10, -0.20)), 2.5 * fg, 1.30, (0.96, 0.96, 0.98)),
            ("Hair_SideR",     Vector((-0.95, 0.05, 0.35)),  9.2 * sg, 1.05, (1.00, 0.96, 0.97)),
            ("Hair_SideL",     Vector(( 0.95, 0.05, 0.35)),  9.2 * sg, 1.05, (1.00, 0.96, 0.97)),
            ("Hair_Top",       Vector(( 0.00, -0.05, 0.92)), 16.8 * tg, 1.05, (1.00, 0.96, 0.97)),
            ("Hair_BackL",     Vector(( 0.65, 0.95, 0.42)), 39.0 * bg, 1.05, (1.00, 0.95, 0.95)),
            ("Hair_BackR",     Vector((-0.65, 0.95, 0.38)), 37.0 * bg, 1.10, (1.00, 0.95, 0.95)),
        ]
        for nm, off, en, sz, col in hair_rig_table:
            ld = bpy.data.lights.new(nm, "AREA")
            ld.energy = en * le
            ld.size = sz
            ld.color = col
            lo = bpy.data.objects.new(nm, ld)
            bpy.context.collection.objects.link(lo)
            lo.location = hc + off
            lo.rotation_euler = (hc - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
            lo.light_linking.receiver_collection = col_hair
            HAIR_RIG.append((lo, off.copy()))
        HAIR_BASE_ENERGY = {lo.name: lo.data.energy for lo, _ in HAIR_RIG}

    def place_rig(cam_dict: dict, vname: str) -> None:
        R_w2c = np.asarray(cam_dict["R"], dtype=np.float64)
        C = -R_w2c.T @ np.asarray(cam_dict["t"], dtype=np.float64)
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
        for lo, off in HAIR_RIG:
            lo.data.energy = HAIR_BASE_ENERGY[lo.name] * vg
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

    if cfg.get("out_blend"):
        bpy.ops.wm.save_as_mainfile(filepath=cfg["out_blend"], copy=True)

    res = int(cfg.get("res", 768))
    views_dict = dict(bald_cfg["views"])
    if isinstance(cfg.get("extra_views"), dict):
        views_dict.update(cfg["extra_views"])
    view_names = cfg.get("view_names", list(views_dict.keys()))
    prefix = str(cfg.get("prefix", "cycles_hair"))
    rendered = {}
    # Pass A: Full AgX 16-bounce Principled Hair beauty render (or optional turntable / animated sequence!)
    if cfg.get("animated_strands_npy"):
        seq_strands = np.load(cfg["animated_strands_npy"], mmap_mode="r")  # (T, N_s, P, 3) float16/float32
        anim_view = str(cfg.get("animated_view", view_names[0]))
        cd = views_dict[anim_view]
        apply_opencv_camera(cam, cd, res)
        apply_view_pose(anim_view)
        place_rig(cd, anim_view)
        anim_paths = []
        for fi in range(int(seq_strands.shape[0])):
            out_png = OUT / f"{prefix}_anim_{fi:04d}.png"
            if not (out_png.exists() and out_png.stat().st_size > 1024):
                pts_f = np.ascontiguousarray(seq_strands[fi], dtype=np.float32)
                hair_obj.data.attributes["position"].data.foreach_set("vector", pts_f.reshape(-1))
                hair_obj.data.update_tag()
                bpy.context.view_layer.update()
                sc.render.filepath = str(out_png)
                bpy.ops.render.render(write_still=True)
            anim_paths.append(str(out_png))
            if (fi + 1) % 10 == 0 or fi == 0:
                print(f"[studio_hair_cycles] rendered anim frame {fi+1}/{seq_strands.shape[0]}", flush=True)
        if out_p is not None:
            out_p.write_text(json.dumps({"animated_frames": anim_paths, "backend": backend}, indent=2), encoding="utf-8")
        return

    if cfg.get("turntable_angles_deg"):
        ref_cd = views_dict[view_names[0]]
        K_ref = np.asarray(ref_cd["K"], dtype=np.float64)
        R_ref = np.asarray(ref_cd["R"], dtype=np.float64)
        t_ref = np.asarray(ref_cd["t"], dtype=np.float64)
        dist = float(np.linalg.norm((-R_ref.T @ t_ref) - np.array(hc)))
        tt_paths = []
        for ti, az_d in enumerate(cfg["turntable_angles_deg"]):
            az = float(np.radians(az_d))
            el = float(np.radians(cfg.get("turntable_elev_deg", 4.0)))
            c_pos = np.array(hc) + dist * np.array([-np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
            fwd = np.array(hc) - c_pos; fwd /= np.linalg.norm(fwd)
            up = np.array([0.0, 0.0, 1.0])
            right = np.cross(fwd, up); right /= np.linalg.norm(right)
            down = np.cross(fwd, right); down /= np.linalg.norm(down)
            Rm = np.stack([right, down, fwd], axis=0)
            tm = -Rm @ c_pos
            cd_t = {"K": K_ref.tolist(), "R": Rm.tolist(), "t": tm.tolist(), "width": ref_cd["width"], "height": ref_cd["height"]}
            out_png = OUT / f"{prefix}_tt_{ti:04d}.png"
            if not (out_png.exists() and out_png.stat().st_size > 1024):
                apply_opencv_camera(cam, cd_t, res)
                place_rig(cd_t, view_names[0])
                sc.render.filepath = str(out_png)
                bpy.ops.render.render(write_still=True)
            tt_paths.append(str(out_png))
        if out_p is not None:
            out_p.write_text(json.dumps({"turntable_frames": tt_paths, "backend": backend}, indent=2), encoding="utf-8")
        return

    save_raw_exr = bool(cfg.get("save_raw_exr", False))
    for vn in view_names:
        cd = views_dict[vn]
        apply_opencv_camera(cam, cd, res)
        apply_view_pose(vn)
        if lighting_env == "studio_matched":
            place_rig(cd, vn)
        out_png = OUT / f"{prefix}_{vn}.png"
        rendered[vn] = _save_render_outputs(sc, out_png, save_raw_exr=save_raw_exr)
        print(f"[studio_hair_cycles] rendered beauty {vn} ({lighting_env}) -> {out_png.name}", flush=True)

    if bool(cfg.get("skip_mask_pass", False)):
        if out_p is not None:
            out_p.write_text(json.dumps({"rendered": rendered, "backend": backend}, indent=2), encoding="utf-8")
        return

    # Pass B: Exact 4-spp emission Object-ID hair mask (100% Blender 5.x native, ~0.2s/view!)
    m_hair_mask = bpy.data.materials.new("HairOnlyIdMask")
    nt_m = m_hair_mask.node_tree
    nt_m.nodes.clear()
    mo = nt_m.nodes.new("ShaderNodeOutputMaterial")
    em = nt_m.nodes.new("ShaderNodeEmission")
    oi = nt_m.nodes.new("ShaderNodeObjectInfo")
    cmp = nt_m.nodes.new("ShaderNodeMath")
    cmp.operation = "COMPARE"
    cmp.inputs[1].default_value = 5.0
    cmp.inputs[2].default_value = 0.25
    nt_m.links.new(oi.outputs["Object Index"], cmp.inputs[0])
    nt_m.links.new(cmp.outputs["Value"], em.inputs["Color"])
    nt_m.links.new(em.outputs["Emission"], mo.inputs["Surface"])

    # Black world background so only pass_index==5 hair renders white!
    for n in list(wnt.nodes):
        wnt.nodes.remove(n)
    wo2 = wnt.nodes.new("ShaderNodeOutputWorld")
    bg2 = wnt.nodes.new("ShaderNodeBackground")
    bg2.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bg2.inputs["Strength"].default_value = 0.0
    wnt.links.new(bg2.outputs["Background"], wo2.inputs["Surface"])

    sc.cycles.samples = 4
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.color_mode = "BW"
    bpy.context.view_layer.material_override = m_hair_mask

    for vn in view_names:
        cd = views_dict[vn]
        apply_opencv_camera(cam, cd, res)
        apply_view_pose(vn)
        mask_dst = OUT / f"{prefix}_mask_{vn}.png"
        sc.render.filepath = str(mask_dst)
        bpy.ops.render.render(write_still=True)
        rendered[vn]["mask"] = str(mask_dst)
        print(f"[studio_hair_cycles] rendered mask {vn} -> {mask_dst.name}", flush=True)

    # Pass C: Separate Beard-only Object-ID mask (pass_index == 6) when beard_obj is mounted!
    if beard_obj is not None:
        cmp.inputs[1].default_value = 6.0
        for vn in view_names:
            cd = views_dict[vn]
            apply_opencv_camera(cam, cd, res)
            apply_view_pose(vn)
            bmask_dst = OUT / f"{prefix}_beard_mask_{vn}.png"
            sc.render.filepath = str(bmask_dst)
            bpy.ops.render.render(write_still=True)
            rendered[vn]["beard_mask"] = str(bmask_dst)
            print(f"[studio_hair_cycles] rendered beard_mask {vn} -> {bmask_dst.name}", flush=True)

    if out_p is not None:
        out_p.write_text(json.dumps({"rendered": rendered, "backend": backend}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
