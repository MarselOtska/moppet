"""Attach 20,000+ scalp-rooted 3DGStrands Hair Curves in Blender 5.3 with Chiang/Marschner BSDF & UE5 .abc export."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def _enable_cycles_gpu(scene: bpy.types.Scene) -> str:
    """Enable RTX 4090 OptiX/CUDA Cycles GPU rendering if available, falling back smoothly to EEVEE."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == dev_type]
                if gpus:
                    for d in prefs.devices:
                        d.use = (d.type == dev_type)
                    scene.render.engine = "CYCLES"
                    scene.cycles.device = "GPU"
                    scene.cycles.samples = 48
                    scene.cycles.use_denoising = True
                    scene.cycles.max_bounces = 6
                    scene.cycles.diffuse_bounces = 2
                    scene.cycles.glossy_bounces = 3
                    scene.cycles.transmission_bounces = 4
                    scene.cycles.transparent_max_bounces = 8
                    if hasattr(scene.cycles, "curve_shape"):
                        scene.cycles.curve_shape = "ROUNDED"
                    return f"CYCLES_{dev_type}"
            except Exception:
                continue
    except Exception:
        pass
    scene.render.engine = "BLENDER_EEVEE"
    return "BLENDER_EEVEE"


def _build_marschner_hair_material(name: str = "vela_3dgstrands_hair") -> bpy.types.Material:
    """Physical Chiang/Marschner hair shader reading multi-view baked per-point `strand_col` attribute."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "strand_col"

    # Subtle per-strand melanin/luminance micro-variation so individual platinum fibers catch glints realistically
    h_info = nt.nodes.new("ShaderNodeHairInfo")
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    # Map random [0..1] -> value [0.90..1.10]
    m_mul = nt.nodes.new("ShaderNodeMath")
    m_mul.operation = "MULTIPLY_ADD"
    m_mul.inputs[1].default_value = 0.22
    m_mul.inputs[2].default_value = 0.89
    nt.links.new(h_info.outputs["Random"], m_mul.inputs[0])
    nt.links.new(m_mul.outputs["Value"], hsv.inputs["Value"])
    nt.links.new(attr.outputs["Color"], hsv.inputs["Color"])

    # Cycles: physical Principled Hair BSDF (Chiang/Marschner dual-scattering!)
    hair_bsdf = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair_bsdf.parametrization = "COLOR"
    if hasattr(hair_bsdf, "model"):
        hair_bsdf.model = "CHIANG"
    nt.links.new(hsv.outputs["Color"], hair_bsdf.inputs["Color"])
    hair_bsdf.inputs["Roughness"].default_value = 0.30
    hair_bsdf.inputs["Radial Roughness"].default_value = 0.36
    if "Coat" in hair_bsdf.inputs:
        hair_bsdf.inputs["Coat"].default_value = 0.25
    if "IOR" in hair_bsdf.inputs:
        hair_bsdf.inputs["IOR"].default_value = 1.55
    if "Offset" in hair_bsdf.inputs:
        hair_bsdf.inputs["Offset"].default_value = math.radians(2.0)

    # EEVEE fallback: Principled BSDF with anisotropic sheen (ShaderNodeBsdfHairPrincipled renders dark in EEVEE!)
    p_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(hsv.outputs["Color"], p_bsdf.inputs["Base Color"])
    p_bsdf.inputs["Roughness"].default_value = 0.34
    if "Anisotropic" in p_bsdf.inputs:
        p_bsdf.inputs["Anisotropic"].default_value = 0.78
    if "Specular IOR Level" in p_bsdf.inputs:
        p_bsdf.inputs["Specular IOR Level"].default_value = 0.45
    if "Sheen Weight" in p_bsdf.inputs:
        p_bsdf.inputs["Sheen Weight"].default_value = 0.18

    out_cycles = nt.nodes.new("ShaderNodeOutputMaterial")
    out_cycles.target = "CYCLES"
    out_eevee = nt.nodes.new("ShaderNodeOutputMaterial")
    out_eevee.target = "EEVEE"
    nt.nodes.remove(out)
    nt.links.new(hair_bsdf.outputs["BSDF"], out_cycles.inputs["Surface"])
    nt.links.new(p_bsdf.outputs["BSDF"], out_eevee.inputs["Surface"])
    return mat


def main():
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    bpy.ops.wm.open_mainfile(filepath=cfg["in_blend"])
    d = np.load(cfg["strands_npz"])
    strands = d["strands"].astype(np.float32)   # (N, P, 3)
    colors = d["colors"].astype(np.float32)     # (N, P, 3) sRGB [0..1]
    N, P, _ = strands.shape

    # Remove any legacy hair card meshes when creating the dedicated 3DGStrands Hair Curves blend
    for o in list(bpy.data.objects):
        if o.type == "MESH" and ("_hair" in o.name.lower() or "hair_card" in o.name.lower()):
            bpy.data.objects.remove(o, do_unlink=True)

    # Create native Blender 5.3 GPU Hair Curves object!
    cdata = bpy.data.hair_curves.new("vela_3dgstrands_hair")
    cdata.add_curves([int(P)] * int(N))
    cdata.points.foreach_set("position", strands.reshape(-1, 3).ravel())

    # Physical tapered human hair radius: ~0.19mm at scalp root (rich zero-gap coverage) -> 0.13mm mid -> 0.055mm wispy tip!
    t_prof = np.linspace(0.0, 1.0, P, dtype=np.float32)
    r_root = float(cfg.get("radius_root_m", 0.00021))
    r_tip = float(cfg.get("radius_tip_m", 0.000055))
    r_curve = r_root * (1.0 - 0.35 * (t_prof ** 0.7)) * (1.0 - (1.0 - r_tip / max(r_root * 0.65, 1e-6)) * (t_prof ** 2.4))
    radii = np.broadcast_to(r_curve[None, :], (N, P)).copy().ravel()
    cdata.points.foreach_set("radius", radii)

    # Convert baked sRGB strand colors to Linear RGBA for Blender FLOAT_COLOR attribute
    c_lin = np.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4).astype(np.float32)
    rgba = np.ones((N * P, 4), dtype=np.float32)
    rgba[:, :3] = c_lin.reshape(-1, 3)
    col_attr = cdata.attributes.new(name="strand_col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba.ravel())

    hair_obj = bpy.data.objects.new("vela_3dgstrands_hair", cdata)
    bpy.context.collection.objects.link(hair_obj)
    mat_hair = _build_marschner_hair_material("vela_3dgstrands_hair_mat")
    hair_obj.data.materials.append(mat_hair)

    # Parent cleanly to head bone keeping EXACT identity world transform (Blender BONE parenting
    # originates at bone TAIL = pb.matrix @ Translation((0, pb.length, 0)), NOT bone head!)
    from mathutils import Matrix
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is not None:
        head_bone = "head" if "head" in arm.data.bones else arm.data.bones[0].name
        hair_obj.parent = arm
        hair_obj.parent_type = "BONE"
        hair_obj.parent_bone = head_bone
        bpy.context.view_layer.update()
        pb = arm.pose.bones[head_bone]
        # Exact Blender bone-tail parent transform:
        b_tail_mat = arm.matrix_world @ pb.matrix @ Matrix.Translation((0.0, pb.length, 0.0))
        hair_obj.matrix_parent_inverse = b_tail_mat.inverted()
        hair_obj.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        mw_err = sum(abs(hair_obj.matrix_world[r][c] - (1.0 if r == c else 0.0)) for r in range(4) for c in range(4))
        print(f"[apply_hair_3dgstrands] Head-bone parented (world matrix identity err={mw_err:.6f})")

    # Export UE5 Groom Alembic (.abc) if requested
    abc_path = cfg.get("out_abc")
    if abc_path:
        bpy.ops.object.select_all(action="DESELECT")
        hair_obj.select_set(True)
        bpy.context.view_layer.objects.active = hair_obj
        try:
            bpy.ops.wm.alembic_export(
                filepath=str(abc_path),
                selected=True,
                curves_as_mesh=False,
                export_hair=True,
                start=1,
                end=1,
            )
            print(f"[apply_hair_3dgstrands] Exported UE5 Groom Alembic -> {abc_path}")
        except Exception as exc:
            print(f"[apply_hair_3dgstrands] Alembic note: {exc}")

    # Save Blender 5.3 Hair Curves scene
    if cfg.get("out_blend"):
        try:
            bpy.ops.file.pack_all()
        except Exception:
            pass
        bpy.ops.wm.save_as_mainfile(filepath=cfg["out_blend"])

    # Render photorealistic 4-view + macro QA using RTX 4090 Cycles GPU (Chiang/Marschner hair!)
    scene = bpy.context.scene
    backend = _enable_cycles_gpu(scene)
    print(f"[apply_hair_3dgstrands] Rendering {N:,} curves ({N*P:,} pts) using {backend}...")

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.15
    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioW")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.145, 0.145, 0.148, 1.0)
        bg.inputs[1].default_value = 0.50

    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)

    body = next(o for o in bpy.data.objects if o.type == "MESH" and "_body" in o.name.lower())
    v_co = np.array([v.co[:] for v in body.data.vertices], dtype=np.float64)
    hv = v_co[v_co[:, 2] > 1.44]
    h_min, h_max = hv.min(0), hv.max(0)
    head_c = Vector((0.0, float(0.5 * (h_min[1] + h_max[1])), float(0.5 * (h_min[2] + h_max[2]) - 0.004)))

    lights = [
        ("Key", (0.28, -0.88, 0.28), 26.0, 0.85),
        ("Fill", (-0.55, -0.78, 0.12), 13.0, 1.05),
        ("Top", (0.0, -0.25, 0.82), 13.0, 0.95),
        ("RimL", (-0.55, 0.65, 0.30), 12.0, 0.70),
        ("RimR", (0.55, 0.65, 0.30), 12.0, 0.70),
    ]
    for nm, off, en, sz in lights:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = en
        ld.size = sz
        lo = bpy.data.objects.new(nm, ld)
        scene.collection.objects.link(lo)
        lo.location = head_c + Vector(off)
        lo.rotation_euler = (head_c - lo.location).to_track_quat("-Z", "Y").to_euler()

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 85.0
    cam = bpy.data.objects.new("Cam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam

    def grab(loc: Vector, tgt: Vector, lens: float, path: Path, res: int = 512, fmt: str = "PNG") -> np.ndarray:
        scene.render.resolution_x = res
        scene.render.resolution_y = res
        scene.render.image_settings.file_format = fmt
        if fmt == "JPEG":
            scene.render.image_settings.quality = 94
        cam_d.lens = lens
        cam.location = loc
        cam.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(path.resolve()))
        # Load as Non-Color so already-AgX'd sRGB pixels are NOT double-gamma/double-AgX washed out!
        im.colorspace_settings.name = "Non-Color"
        w, h = im.size
        arr = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
        bpy.data.images.remove(im)
        return arr

    out_4v = Path(cfg["out_4view"])
    tmp = out_4v.parent / "_tmp_curves"
    tmp.mkdir(parents=True, exist_ok=True)
    dist = 0.74
    tiles = []
    for tag, deg in (("front", 0.0), ("45", -42.0), ("right", -90.0), ("back", 180.0)):
        rad = math.radians(deg)
        loc = head_c + Vector((math.sin(rad) * dist, -math.cos(rad) * dist, 0.008))
        tiles.append(grab(loc, head_c, 85.0, tmp / f"{tag}.png", 512))

    # Stitch already tone-mapped sRGB tiles with ZERO second AgX pass (use Standard view_transform on save_render
    # or raw JPEG save via colorspace='Non-Color' + Standard, guaranteeing 1:1 pixel match to front.png!).
    strip = np.concatenate(tiles, axis=1)
    sh, sw, _ = strip.shape
    im_o = bpy.data.images.new("S", width=sw, height=sh, alpha=False, float_buffer=False)
    im_o.colorspace_settings.name = "Non-Color"
    rgba_o = np.ones((sh, sw, 4), dtype=np.float32)
    rgba_o[:, :, :3] = strip[::-1]
    im_o.pixels.foreach_set(rgba_o.ravel())
    im_o.filepath_raw = str(out_4v.resolve())
    im_o.file_format = "JPEG"
    scene.render.image_settings.quality = 94
    im_o.save()

    # Render a 768px film-grade Cycles OptiX Hero Portrait Close-Up directly to JPEG (single-pass AgX!)
    hero_closeup = out_4v.parent / "vela_v2_hero_closeup.jpg"
    grab(
        head_c + Vector((-0.14, -0.58, 0.012)),
        head_c + Vector((0.0, -0.02, 0.004)),
        95.0,
        hero_closeup,
        768,
        fmt="JPEG",
    )

    out_path.write_text(
        json.dumps({"backend": backend, "n_strands": int(N), "n_pts": int(P), "out_4view": str(out_4v), "hero_closeup": str(hero_closeup)}, indent=2),
        encoding="utf-8",
    )
    print(f"[apply_hair_3dgstrands] DONE -> {out_4v}")


if __name__ == "__main__":
    main()
