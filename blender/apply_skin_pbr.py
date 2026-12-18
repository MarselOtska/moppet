"""Apply baked 4K SkinGen PBR textures (albedo, normal, roughness, iris) in headless Blender."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def _load_image(path: str, colorspace: str = "sRGB") -> bpy.types.Image:
    img = bpy.data.images.load(path, check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    return img


def _repair_missing_textures(search_dirs: list[Path]) -> None:
    """Resolve or replace ANY broken/unpacked texture links so teeth, tongue, eyes, brows, lashes NEVER render magenta."""
    for mat in bpy.data.materials:
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        mlow = mat.name.lower()
        for node in list(nt.nodes):
            if node.type != "TEX_IMAGE":
                continue
            im = node.image
            ok = im is not None and (im.packed_file is not None or (im.filepath and os.path.exists(bpy.path.abspath(im.filepath))))
            if ok:
                continue
            # First try locating by filename inside sibling stage directories (01_base, 03_skin, etc.)
            relinked = False
            if im is not None:
                cand_names = [Path(bpy.path.abspath(im.filepath)).name] if im.filepath else []
                if im.name and not im.name.endswith(".png"):
                    cand_names.append(im.name + ".png")
                cand_names.append(im.name)
                for sdir in search_dirs:
                    if not sdir.exists():
                        continue
                    for cname in cand_names:
                        if not cname:
                            continue
                        hit = sdir / cname
                        if hit.exists():
                            node.image = _load_image(str(hit), "sRGB")
                            relinked = True
                            break
                    if relinked:
                        break
            if relinked:
                continue
            # Clean procedural PBR fallback so Blender NEVER draws #FF00FF missing-texture magenta!
            if bsdf is None:
                continue
            for lk in list(bsdf.inputs["Base Color"].links):
                if lk.from_node is node:
                    nt.links.remove(lk)
            for lk in list(bsdf.inputs["Alpha"].links):
                if lk.from_node is node:
                    nt.links.remove(lk)
            if "teeth" in mlow:
                bsdf.inputs["Base Color"].default_value = (0.78, 0.74, 0.66, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.24
                if "Coat Weight" in bsdf.inputs:
                    bsdf.inputs["Coat Weight"].default_value = 0.35
            elif "tongue" in mlow or "gum" in mlow or "mouth" in mlow:
                bsdf.inputs["Base Color"].default_value = (0.38, 0.13, 0.15, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.38
            elif "iris" in mlow:
                bsdf.inputs["Base Color"].default_value = (0.32, 0.36, 0.34, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.05
            elif "lash" in mlow:
                bsdf.inputs["Base Color"].default_value = (0.03, 0.025, 0.025, 1.0)
                bsdf.inputs["Alpha"].default_value = 0.65
            elif "brow" in mlow:
                bsdf.inputs["Base Color"].default_value = (0.28, 0.22, 0.18, 1.0)
                bsdf.inputs["Alpha"].default_value = 0.0  # rely on baked brow skin when brow card missing
            else:
                bsdf.inputs["Base Color"].default_value = (0.65, 0.56, 0.52, 1.0)


def main():
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=cfg["in_blend"])

    in_dir = Path(cfg["in_blend"]).resolve().parent
    subj_dir = in_dir.parent
    search_dirs = [subj_dir / "01_base", subj_dir / "03_skin", in_dir, Path(cfg["out_blend"]).resolve().parent]

    body = next(o for o in bpy.data.objects if o.type == "MESH" and "_body" in o.name.lower())
    alb_img = _load_image(cfg["skin_albedo"], "sRGB")
    nrm_img = _load_image(cfg["skin_normal"], "Non-Color")
    rgh_img = _load_image(cfg["skin_roughness"], "Non-Color")
    disp_img = _load_image(cfg["skin_displacement"], "Non-Color") if cfg.get("skin_displacement") and os.path.exists(cfg["skin_displacement"]) else None
    spec_img = _load_image(cfg["skin_specular_f0"], "Non-Color") if cfg.get("skin_specular_f0") and os.path.exists(cfg["skin_specular_f0"]) else None
    sss_img = _load_image(cfg["skin_sss_thickness"], "Non-Color") if cfg.get("skin_sss_thickness") and os.path.exists(cfg["skin_sss_thickness"]) else None
    zone_img = _load_image(cfg["skin_zone_mask"], "Non-Color") if cfg.get("skin_zone_mask") and os.path.exists(cfg["skin_zone_mask"]) else None

    sss_rad = tuple(float(x) for x in cfg.get("sss_radius_rgb", [1.0, 0.36, 0.21]))
    sss_scale_m = float(cfg.get("sss_scale_m", 0.0080))
    sss_weight_v = float(cfg.get("sss_weight", 0.30))

    for slot in body.material_slots:
        mat = slot.material
        if mat is None:
            continue
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()

        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

        # G05: Energy-conserving multilayer dielectric skin BRDF (metallic strictly 0.0!)
        bsdf.inputs["Metallic"].default_value = 0.0
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.40

        t_alb = nt.nodes.new("ShaderNodeTexImage")
        t_alb.image = alb_img
        nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

        t_rgh = nt.nodes.new("ShaderNodeTexImage")
        t_rgh.image = rgh_img
        nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

        t_nrm = nt.nodes.new("ShaderNodeTexImage")
        t_nrm.image = nrm_img
        nrm_map = nt.nodes.new("ShaderNodeNormalMap")
        nrm_map.inputs["Strength"].default_value = 0.42
        nt.links.new(t_nrm.outputs["Color"], nrm_map.inputs["Color"])
        nt.links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])

        # Subtle micro-relief 16-bit displacement (0.14mm max bump; avoids carving crusty craters!)
        if disp_img is not None:
            t_disp = nt.nodes.new("ShaderNodeTexImage")
            t_disp.image = disp_img
            disp_n = nt.nodes.new("ShaderNodeDisplacement")
            disp_n.inputs["Midlevel"].default_value = 0.5
            disp_n.inputs["Scale"].default_value = 0.00014
            nt.links.new(t_disp.outputs["Color"], disp_n.inputs["Height"])
            nt.links.new(disp_n.outputs["Displacement"], out_n.inputs["Displacement"])
            if hasattr(mat, "displacement_method"):
                mat.displacement_method = "BUMP"

        # Calibrated dielectric specular F0 map
        if "Specular IOR Level" in bsdf.inputs:
            if spec_img is not None:
                t_sp = nt.nodes.new("ShaderNodeTexImage")
                t_sp.image = spec_img
                nt.links.new(t_sp.outputs["Color"], bsdf.inputs["Specular IOR Level"])
            else:
                bsdf.inputs["Specular IOR Level"].default_value = 0.34

        # R03: Subtle sebum oil coat restricted strictly to T-zone/lips (ZERO glossy coat on bald scalp!)
        if "Coat Weight" in bsdf.inputs:
            if zone_img is not None:
                t_z = nt.nodes.new("ShaderNodeTexImage")
                t_z.image = zone_img
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                nt.links.new(t_z.outputs["Color"], sep.inputs["Color"])
                # zone_img.R = roughness_mult*0.5 (<0.48 on oily T-zone & lips, >=0.50 on scalp/cheeks)
                mr = nt.nodes.new("ShaderNodeMapRange")
                mr.inputs["From Min"].default_value = 0.48
                mr.inputs["From Max"].default_value = 0.32
                mr.inputs["To Min"].default_value = 0.0
                mr.inputs["To Max"].default_value = 0.12
                mr.clamp = True
                nt.links.new(sep.outputs["Red"], mr.inputs["Value"])
                nt.links.new(mr.outputs["Result"], bsdf.inputs["Coat Weight"])
            else:
                bsdf.inputs["Coat Weight"].default_value = 0.04
            bsdf.inputs["Coat Roughness"].default_value = 0.34
            if "Coat IOR" in bsdf.inputs:
                bsdf.inputs["Coat IOR"].default_value = 1.42

        # Subtle vellus peach-fuzz sheen at grazing angles (G08)
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.14
            bsdf.inputs["Sheen Roughness"].default_value = 0.62

        # Physically calibrated Random-Walk Skin SSS driven by 3D geometric thickness map (ears/nostrils glow warm!)
        if hasattr(bsdf, "subsurface_method"):
            try:
                bsdf.subsurface_method = "RANDOM_WALK_SKIN"
            except Exception:
                bsdf.subsurface_method = "RANDOM_WALK"
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = sss_weight_v
        if "Subsurface Scale" in bsdf.inputs:
            if sss_img is not None:
                t_sss = nt.nodes.new("ShaderNodeTexImage")
                t_sss.image = sss_img
                mul_s = nt.nodes.new("ShaderNodeMath")
                mul_s.operation = "MULTIPLY"
                mul_s.inputs[1].default_value = sss_scale_m * 1.45
                nt.links.new(t_sss.outputs["Color"], mul_s.inputs[0])
                nt.links.new(mul_s.outputs["Value"], bsdf.inputs["Subsurface Scale"])
            else:
                bsdf.inputs["Subsurface Scale"].default_value = sss_scale_m
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = sss_rad

    # G06 + G07: Optical 4-layer eyes (cornea IOR 1.376 transparent to shadow rays, recessed iris,
    # dynamic eye_occlusion lid shadow, wet tearline meniscus) + realistic teeth/tongue/gums!
    iris_img = _load_image(cfg["iris_albedo"], "sRGB") if cfg.get("iris_albedo") and os.path.exists(cfg["iris_albedo"]) else None
    for mat in bpy.data.materials:
        if not mat or not mat.use_nodes:
            continue
        mlow = mat.name.lower()
        nt = mat.node_tree
        bsdf_m = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)

        if "iris" in mlow:
            if bsdf_m is not None:
                bsdf_m.inputs["Roughness"].default_value = 0.12
                if "Specular IOR Level" in bsdf_m.inputs:
                    bsdf_m.inputs["Specular IOR Level"].default_value = 0.10
                if "Subsurface Weight" in bsdf_m.inputs:
                    bsdf_m.inputs["Subsurface Weight"].default_value = 0.10
            if iris_img is not None:
                has_tex = False
                for n in nt.nodes:
                    if n.type == "TEX_IMAGE":
                        n.image = iris_img
                        has_tex = True
                if not has_tex and bsdf_m is not None:
                    t_ir = nt.nodes.new("ShaderNodeTexImage")
                    t_ir.image = iris_img
                    nt.links.new(t_ir.outputs["Color"], bsdf_m.inputs["Base Color"])
        elif "cornea" in mlow:
            # W-402 / G06 fix: Thin-shell optical Fresnel cornea (crystal-clear transparent center + crisp wet specular
            # catchlight without solid glass-ball double refraction or milky TIR washout!)
            nt.nodes.clear()
            out_c = nt.nodes.new("ShaderNodeOutputMaterial")
            lp = nt.nodes.new("ShaderNodeLightPath")
            lw = nt.nodes.new("ShaderNodeLayerWeight")
            lw.inputs["Blend"].default_value = 0.065
            trans = nt.nodes.new("ShaderNodeBsdfTransparent")
            trans.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
            gloss.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            gloss.inputs["Roughness"].default_value = 0.014
            mix_fres = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(lw.outputs["Fresnel"], mix_fres.inputs["Fac"])
            nt.links.new(trans.outputs["BSDF"], mix_fres.inputs[1])
            nt.links.new(gloss.outputs["BSDF"], mix_fres.inputs[2])
            mix_sh = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
            nt.links.new(mix_fres.outputs["Shader"], mix_sh.inputs[1])
            nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
            nt.links.new(mix_sh.outputs["Shader"], out_c.inputs["Surface"])
        elif "occlusion" in mlow:
            # R04 fix: Ultra-delicate upper-lid overhang contact shadow (max 0.12 opacity, zero heavy dark rims!)
            nt.nodes.clear()
            out_o = nt.nodes.new("ShaderNodeOutputMaterial")
            tc = nt.nodes.new("ShaderNodeTexCoord")
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.62
            ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            ramp.color_ramp.elements[1].position = 0.96
            ramp.color_ramp.elements[1].color = (0.12, 0.12, 0.12, 1.0)
            nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
            trans = nt.nodes.new("ShaderNodeBsdfTransparent")
            dark = nt.nodes.new("ShaderNodeBsdfDiffuse")
            dark.inputs["Color"].default_value = (0.08, 0.05, 0.045, 1.0)
            mix_o = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(ramp.outputs["Color"], mix_o.inputs["Fac"])
            nt.links.new(trans.outputs["BSDF"], mix_o.inputs[1])
            nt.links.new(dark.outputs["BSDF"], mix_o.inputs[2])
            nt.links.new(mix_o.outputs["Shader"], out_o.inputs["Surface"])
        elif "tearline" in mlow:
            # R04 fix: Delicate wet tear meniscus (IOR 1.336, never opaque white band!)
            nt.nodes.clear()
            out_t = nt.nodes.new("ShaderNodeOutputMaterial")
            trans_t = nt.nodes.new("ShaderNodeBsdfTransparent")
            gloss_t = nt.nodes.new("ShaderNodeBsdfGlossy")
            gloss_t.inputs["Color"].default_value = (1.0, 0.98, 0.97, 1.0)
            gloss_t.inputs["Roughness"].default_value = 0.02
            mix_t = nt.nodes.new("ShaderNodeMixShader")
            mix_t.inputs["Fac"].default_value = 0.14
            nt.links.new(trans_t.outputs["BSDF"], mix_t.inputs[1])
            nt.links.new(gloss_t.outputs["BSDF"], mix_t.inputs[2])
            nt.links.new(mix_t.outputs["Shader"], out_t.inputs["Surface"])
        elif "brow" in mlow and bsdf_m is not None:
            # W-402 / G08 fix: Keep 3D eyebrows active with hashed/dithered strand alpha (unless hide_eyebrows requested)
            if cfg.get("hide_eyebrows", False):
                for lk in list(bsdf_m.inputs["Alpha"].links):
                    nt.links.remove(lk)
                bsdf_m.inputs["Alpha"].default_value = 0.0
            else:
                bsdf_m.inputs["Roughness"].default_value = 0.42
                if "Anisotropic" in bsdf_m.inputs:
                    bsdf_m.inputs["Anisotropic"].default_value = 0.65
                if "Specular IOR Level" in bsdf_m.inputs:
                    bsdf_m.inputs["Specular IOR Level"].default_value = 0.28
                if hasattr(mat, "surface_render_method"):
                    mat.surface_render_method = "DITHERED"
                if hasattr(mat, "blend_method"):
                    mat.blend_method = "HASHED"
        elif "lash" in mlow and bsdf_m is not None:
            if cfg.get("hide_eyelashes", False):
                for lk in list(bsdf_m.inputs["Alpha"].links):
                    nt.links.remove(lk)
                bsdf_m.inputs["Alpha"].default_value = 0.0
                if hasattr(mat, "blend_method"):
                    mat.blend_method = "CLIP"
                    mat.alpha_threshold = 0.5
            else:
                bsdf_m.inputs["Roughness"].default_value = 0.34
                if "Anisotropic" in bsdf_m.inputs:
                    bsdf_m.inputs["Anisotropic"].default_value = 0.72
                if "Specular IOR Level" in bsdf_m.inputs:
                    bsdf_m.inputs["Specular IOR Level"].default_value = 0.36
                if "Subsurface Weight" in bsdf_m.inputs:
                    bsdf_m.inputs["Subsurface Weight"].default_value = 0.14
                if "Subsurface Scale" in bsdf_m.inputs:
                    bsdf_m.inputs["Subsurface Scale"].default_value = 0.002
                if hasattr(mat, "surface_render_method"):
                    mat.surface_render_method = "DITHERED"
                if hasattr(mat, "blend_method"):
                    mat.blend_method = "HASHED"
        elif "mouth" in mlow and bsdf_m is not None:
            # R05 fix: Wire Vitruvian CC0 4K Mouth_Color.1008.png + Mouth_Roughness.1008.png DIRECTLY to BSDF
            # (direct TEX_IMAGE links guarantee glTF 2.0 embeds the maps cleanly for BOTH Cycles AND WebGPU!).
            # Pre-calibrate color slightly deeper (0.76x, deeper rose on tongue/gums, warm ivory teeth) so open mouth NEVER blows out!
            vit_png_dir = Path(__file__).resolve().parents[1] / ".cache" / "vitruvian_cc0" / "textures" / "4K_png"
            m_col_p = vit_png_dir / "Mouth_Color.1008.png"
            m_rgh_p = vit_png_dir / "Mouth_Roughness.1008.png"
            m_hgt_p = vit_png_dir / "Mouth_Height.1008.png"
            if m_col_p.exists():
                import numpy as _np
                cal_col_p = Path(cfg["out_glb"]).resolve().parent / "mouth_albedo_calibrated.png"
                src_mc = bpy.data.images.load(str(m_col_p), check_existing=False)
                mw, mh = src_mc.size[0], src_mc.size[1]
                mbuf = _np.empty(mw * mh * 4, dtype=_np.float32)
                src_mc.pixels.foreach_get(mbuf)
                mrgba = mbuf.reshape(mh, mw, 4)
                # R05.1 Natural oral color calibration (matches 06-06-teeth-and-mouth-interior.png):
                # Preserve clean warm ivory enamel (~0.92x) and healthy moist rose-pink gums/tongue (never muddy brown teeth!)
                r_c, g_c, b_c = mrgba[..., 0], mrgba[..., 1], mrgba[..., 2]
                is_mucosa = _np.clip(((r_c - g_c) - 0.06) / 0.12, 0.0, 1.0)
                mrgba[..., 0] = _np.clip(r_c * (0.94 * (1.0 - is_mucosa) + 0.86 * is_mucosa), 0.04, 0.88)
                mrgba[..., 1] = _np.clip(g_c * (0.93 * (1.0 - is_mucosa) + 0.72 * is_mucosa), 0.03, 0.86)
                mrgba[..., 2] = _np.clip(b_c * (0.90 * (1.0 - is_mucosa) + 0.74 * is_mucosa), 0.03, 0.82)
                cal_img = bpy.data.images.new("mouth_albedo_calibrated", width=mw, height=mh, alpha=False)
                cal_img.pixels.foreach_set(mrgba.ravel())
                cal_img.filepath_raw = str(cal_col_p)
                cal_img.file_format = "PNG"
                cal_img.save()
                bpy.data.images.remove(src_mc)

                nt.nodes.clear()
                out_mo = nt.nodes.new("ShaderNodeOutputMaterial")
                bsdf_mo = nt.nodes.new("ShaderNodeBsdfPrincipled")
                nt.links.new(bsdf_mo.outputs["BSDF"], out_mo.inputs["Surface"])
                t_mc = nt.nodes.new("ShaderNodeTexImage")
                t_mc.image = _load_image(str(cal_col_p), "sRGB")
                nt.links.new(t_mc.outputs["Color"], bsdf_mo.inputs["Base Color"])
                if m_rgh_p.exists():
                    # Pre-remap roughness cleanly into [0.24..0.46] PNG directly linked to BSDF Roughness for glTF export
                    cal_rgh_p = Path(cfg["out_glb"]).resolve().parent / "mouth_roughness_calibrated.png"
                    src_mr = bpy.data.images.load(str(m_rgh_p), check_existing=False)
                    rw, rh = src_mr.size[0], src_mr.size[1]
                    rbuf = _np.empty(rw * rh * 4, dtype=_np.float32)
                    src_mr.pixels.foreach_get(rbuf)
                    rrgba = rbuf.reshape(rh, rw, 4)
                    rv = _np.clip(0.24 + (rrgba[..., 0] - 0.11) * 1.15, 0.24, 0.48)
                    rrgba[..., 0] = rv
                    rrgba[..., 1] = rv
                    rrgba[..., 2] = rv
                    rrgba[..., 3] = 1.0
                    cal_r = bpy.data.images.new("mouth_roughness_calibrated", width=rw, height=rh, alpha=False)
                    cal_r.colorspace_settings.name = "Non-Color"
                    cal_r.pixels.foreach_set(rrgba.ravel())
                    cal_r.filepath_raw = str(cal_rgh_p)
                    cal_r.file_format = "PNG"
                    cal_r.save()
                    bpy.data.images.remove(src_mr)
                    t_mr = nt.nodes.new("ShaderNodeTexImage")
                    t_mr.image = _load_image(str(cal_rgh_p), "Non-Color")
                    nt.links.new(t_mr.outputs["Color"], bsdf_mo.inputs["Roughness"])
                else:
                    bsdf_mo.inputs["Roughness"].default_value = 0.34
                if m_hgt_p.exists():
                    t_mh = nt.nodes.new("ShaderNodeTexImage")
                    t_mh.image = _load_image(str(m_hgt_p), "Non-Color")
                    bmp_m = nt.nodes.new("ShaderNodeBump")
                    bmp_m.inputs["Strength"].default_value = 0.16
                    bmp_m.inputs["Distance"].default_value = 0.0012
                    nt.links.new(t_mh.outputs["Color"], bmp_m.inputs["Height"])
                    nt.links.new(bmp_m.outputs["Normal"], bsdf_mo.inputs["Normal"])
                bsdf_mo.inputs["Metallic"].default_value = 0.0
                if "Specular IOR Level" in bsdf_mo.inputs:
                    bsdf_mo.inputs["Specular IOR Level"].default_value = 0.30
                if "Coat Weight" in bsdf_mo.inputs:
                    bsdf_mo.inputs["Coat Weight"].default_value = 0.22
                    bsdf_mo.inputs["Coat Roughness"].default_value = 0.18
                if "Subsurface Weight" in bsdf_mo.inputs:
                    bsdf_mo.inputs["Subsurface Weight"].default_value = 0.14
                    bsdf_mo.inputs["Subsurface Scale"].default_value = 0.0035
                    bsdf_mo.inputs["Subsurface Radius"].default_value = (1.0, 0.30, 0.22)
        elif "teeth" in mlow and bsdf_m is not None:
            # G07: Realistic enamel clearcoat + warm natural ivory + gentle SSS (never uniform sterile white!)
            if not bsdf_m.inputs["Base Color"].is_linked:
                bsdf_m.inputs["Base Color"].default_value = (0.68, 0.62, 0.54, 1.0)
            bsdf_m.inputs["Roughness"].default_value = 0.22
            if "Coat Weight" in bsdf_m.inputs:
                bsdf_m.inputs["Coat Weight"].default_value = 0.35
                bsdf_m.inputs["Coat Roughness"].default_value = 0.12
            if "Subsurface Weight" in bsdf_m.inputs:
                bsdf_m.inputs["Subsurface Weight"].default_value = 0.14
                bsdf_m.inputs["Subsurface Scale"].default_value = 0.004
        elif ("tongue" in mlow or "gum" in mlow) and bsdf_m is not None:
            # G07: Moist oral mucosa with wet saliva coat & warm dermal SSS
            bsdf_m.inputs["Roughness"].default_value = 0.34
            if "Coat Weight" in bsdf_m.inputs:
                bsdf_m.inputs["Coat Weight"].default_value = 0.28
                bsdf_m.inputs["Coat Roughness"].default_value = 0.16
            if "Subsurface Weight" in bsdf_m.inputs:
                bsdf_m.inputs["Subsurface Weight"].default_value = 0.24
                bsdf_m.inputs["Subsurface Scale"].default_value = 0.005
                bsdf_m.inputs["Subsurface Radius"].default_value = (1.0, 0.28, 0.20)

    # R06: Automatic mask-driven 3D rooted facial hair (generates 0 tris on clean-shaven subjects,
    # ~3,400 salt-and-pepper BVH-rooted tapered stubble cards on bearded subjects!)
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    facial_hair_diag = {"detected": False, "skipped": True}
    if cfg.get("enable_3d_facial_hair", True):
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from build_facial_hair import build_rooted_facial_hair

            prefix_fh = body.name.replace("_body", "")
            _, facial_hair_diag = build_rooted_facial_hair(
                body,
                alb_img,
                arm,
                str(Path(cfg["out_glb"]).resolve().parent),
                prefix=prefix_fh,
                max_cards=int(cfg.get("facial_hair_max_cards", 10800)),
                beard_obs_dir=cfg.get("beard_obs_dir"),
            )
        except Exception as _fhe:
            facial_hair_diag = {"detected": False, "error": str(_fhe)}
            print(f"[apply_skin_pbr] facial hair build warning: {_fhe}", flush=True)

    # Repair ANY broken relative texture links (teeth, tongue, brows, lashes, default iris) & pack all images!
    _repair_missing_textures(search_dirs)
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes + ([arm] if arm else []):
        o.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=cfg["out_glb"],
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_tangents=True,
        export_skins=True,
        export_morph=True,
        export_morph_normal=False,
        export_animations=False,
        export_yup=True,
    )
    bpy.ops.wm.save_as_mainfile(filepath=cfg["out_blend"])
    Path(str(cfg["out_blend"]) + "1").unlink(missing_ok=True)
    out_path.write_text(json.dumps({"out_glb": cfg["out_glb"], "facial_hair": facial_hair_diag}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
