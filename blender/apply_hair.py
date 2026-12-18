"""Attach layered curved hair cards & recessed scalp cap in headless Blender, skin to head/neck, export GLB."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def _make_mesh_object(
    name: str,
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None = None,
    vertex_ao: np.ndarray | None = None,
):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    if uvs is not None:
        uv_layer = me.uv_layers.new(name="UVMap")
        for poly in me.polygons:
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                uv_layer.data[li].uv = (float(uvs[vi, 0]), float(uvs[vi, 1]))
    if vertex_ao is not None and len(vertex_ao) == len(verts):
        col_attr = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        ao_c = np.clip(vertex_ao.astype(np.float32), 0.45, 1.15)
        rgba_v = np.stack([ao_c, ao_c, ao_c, np.ones_like(ao_c)], axis=1)
        col_attr.data.foreach_set("color", rgba_v.ravel())
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def _skin_hair_object(obj: bpy.types.Object, armature: bpy.types.Object | None, z_neck_blend: float | None = None):
    if armature is None:
        return
    obj.parent = armature
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = armature
    head_name = "head" if "head" in armature.data.bones else armature.data.bones[0].name
    neck_name = "neck_01" if "neck_01" in armature.data.bones else None

    vg_head = obj.vertex_groups.new(name=head_name)
    vg_neck = obj.vertex_groups.new(name=neck_name) if (neck_name and z_neck_blend is not None) else None

    for v in obj.data.vertices:
        if vg_neck is not None and v.co.z < z_neck_blend:
            t = max(0.0, min(0.45, (z_neck_blend - v.co.z) / 0.14))
            vg_head.add([v.index], 1.0 - t, "REPLACE")
            vg_neck.add([v.index], t, "REPLACE")
        else:
            vg_head.add([v.index], 1.0, "REPLACE")


def main():
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=cfg["in_blend"])

    # Remove any previous moppet hair objects if re-running Stage 4
    for o in list(bpy.data.objects):
        if "moppet_hair" in o.name.lower():
            bpy.data.objects.remove(o, do_unlink=True)

    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if cfg.get("no_hair"):
        # W-421: Bald/hairless character — export rigged skin_baked scene directly with zero hair meshes!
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
            export_skins=True,
            export_morph=True,
            export_morph_normal=False,
            export_animations=False,
            export_yup=True,
        )
        bpy.ops.wm.save_as_mainfile(filepath=cfg["out_blend"])
        Path(str(cfg["out_blend"]) + "1").unlink(missing_ok=True)
        out_path.write_text(
            json.dumps({"hair_triangles": 0, "cap_triangles": 0, "out_glb": cfg["out_glb"]}, indent=2),
            encoding="utf-8",
        )
        return

    data = np.load(cfg["hair_npz"])
    h_verts = data["verts"]
    h_faces = data["faces"]
    h_uvs = data["uvs"]
    c_verts = data["cap_verts"]
    c_faces = data["cap_faces"]
    c_uvs = data["cap_uvs"] if "cap_uvs" in data else None
    h_ao = data["vertex_ao"] if "vertex_ao" in data else None

    hair_obj = _make_mesh_object("moppet_hair_cards", h_verts, h_faces, h_uvs, vertex_ao=h_ao)
    cap_obj = _make_mesh_object("moppet_hair_cap", c_verts, c_faces, c_uvs)

    # Smart-Hair card material: Vertex Color Root/Inner-Layer AO + DITHERED/HASHED feathered alpha + Anisotropic luster!
    mat_hair = bpy.data.materials.new(name="moppet_hair_cards")
    mat_hair.use_nodes = True
    nt = mat_hair.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    t_rgba = nt.nodes.new("ShaderNodeTexImage")
    t_rgba.image = bpy.data.images.load(cfg["atlas_rgba"], check_existing=True)
    if h_ao is not None:
        vc_n = nt.nodes.new("ShaderNodeVertexColor")
        vc_n.layer_name = "Col"
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = 0.85
        nt.links.new(t_rgba.outputs["Color"], mix_ao.inputs[6])
        nt.links.new(vc_n.outputs["Color"], mix_ao.inputs[7])
        nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
    else:
        nt.links.new(t_rgba.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_rgba.outputs["Alpha"], bsdf.inputs["Alpha"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    nrm_im = bpy.data.images.load(cfg["atlas_normal"], check_existing=True)
    try:
        nrm_im.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    t_nrm.image = nrm_im
    nrm_map = nt.nodes.new("ShaderNodeNormalMap")
    nrm_map.inputs["Strength"].default_value = 0.85
    nt.links.new(t_nrm.outputs["Color"], nrm_map.inputs["Color"])
    nt.links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = float(cfg.get("roughness", 0.34))
    if "Anisotropic" in bsdf.inputs:
        bsdf.inputs["Anisotropic"].default_value = 0.72
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.48
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.22
    # Silky dithered/hashed alpha testing (ZERO jagged sawtooth CLIP artifacts!)
    if hasattr(mat_hair, "surface_render_method"):
        mat_hair.surface_render_method = "DITHERED"
    if hasattr(mat_hair, "blend_method"):
        mat_hair.blend_method = "HASHED"
    hair_obj.data.materials.append(mat_hair)

    # Feathered Morphable Scalp Patch material (soft hairline transition into forehead skin, zero hard cap edge!)
    mat_cap = bpy.data.materials.new(name="moppet_hair_cap")
    mat_cap.use_nodes = True
    nt_c = mat_cap.node_tree
    nt_c.nodes.clear()
    out_c = nt_c.nodes.new("ShaderNodeOutputMaterial")
    bsdf_c = nt_c.nodes.new("ShaderNodeBsdfPrincipled")
    nt_c.links.new(bsdf_c.outputs["BSDF"], out_c.inputs["Surface"])
    r_col = cfg.get("root_srgb", [0.35, 0.30, 0.26])
    m_col = cfg.get("mid_srgb", r_col)
    c_mix = [0.55 * r_col[i] + 0.45 * m_col[i] for i in range(3)]
    base_lin = (c_mix[0] ** 2.2, c_mix[1] ** 2.2, c_mix[2] ** 2.2, 1.0)
    if c_uvs is not None and cfg.get("atlas_opaque"):
        tc_op = nt_c.nodes.new("ShaderNodeTexImage")
        tc_op.image = bpy.data.images.load(cfg["atlas_opaque"], check_existing=True)
        # Subtle root darkening on scalp patch so deep part groove has natural shadow depth!
        mix_sc = nt_c.nodes.new("ShaderNodeMix")
        mix_sc.data_type = "RGBA"
        mix_sc.blend_type = "MULTIPLY"
        mix_sc.inputs["Factor"].default_value = 0.28
        mix_sc.inputs[7].default_value = (0.72, 0.68, 0.66, 1.0)
        nt_c.links.new(tc_op.outputs["Color"], mix_sc.inputs[6])
        nt_c.links.new(mix_sc.outputs[2], bsdf_c.inputs["Base Color"])
        nt_c.links.new(tc_op.outputs["Alpha"], bsdf_c.inputs["Alpha"])
        if hasattr(mat_cap, "surface_render_method"):
            mat_cap.surface_render_method = "DITHERED"
        if hasattr(mat_cap, "blend_method"):
            mat_cap.blend_method = "HASHED"

        tc_nrm = nt_c.nodes.new("ShaderNodeTexImage")
        if cfg.get("atlas_shell_normal"):
            sn_im = bpy.data.images.load(cfg["atlas_shell_normal"], check_existing=True)
            try:
                sn_im.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
            tc_nrm.image = sn_im
        else:
            tc_nrm.image = nrm_im
        nrm_c = nt_c.nodes.new("ShaderNodeNormalMap")
        nrm_c.inputs["Strength"].default_value = 0.78
        nt_c.links.new(tc_nrm.outputs["Color"], nrm_c.inputs["Color"])
        nt_c.links.new(nrm_c.outputs["Normal"], bsdf_c.inputs["Normal"])
        bsdf_c.inputs["Roughness"].default_value = float(cfg.get("roughness", 0.38)) + 0.04
        if "Anisotropic" in bsdf_c.inputs:
            bsdf_c.inputs["Anisotropic"].default_value = 0.55
    else:
        bsdf_c.inputs["Base Color"].default_value = base_lin
        bsdf_c.inputs["Roughness"].default_value = 0.78
    cap_obj.data.materials.append(mat_cap)

    # Soft neck blending below chin height for both outer hair cards and sculpted inner hair shell
    z_blend = float(h_verts[:, 2].max() - 0.19)
    _skin_hair_object(hair_obj, arm, z_neck_blend=z_blend)
    _skin_hair_object(cap_obj, arm, z_neck_blend=z_blend)

    # Pack all textures so character_final.blend is 100% self-contained & portable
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
        export_skins=True,
        export_morph=True,
        export_morph_normal=False,
        export_animations=False,
        export_yup=True,
    )
    bpy.ops.wm.save_as_mainfile(filepath=cfg["out_blend"])
    Path(str(cfg["out_blend"]) + "1").unlink(missing_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "hair_triangles": len(h_faces),
                "cap_triangles": len(c_faces),
                "out_glb": cfg["out_glb"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
