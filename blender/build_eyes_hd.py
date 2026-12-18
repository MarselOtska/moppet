"""CC0 4-layer digital-human eye assembly for Blender (iris/sclera, cornea, occlusion, tearline)."""

from __future__ import annotations

import math
import os
import bmesh
import bpy
import numpy as np
from mathutils import Vector


def _make_principled_mat(name: str, base_color=(1, 1, 1, 1), roughness=0.5, alpha=1.0, blend="OPAQUE"):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Alpha"].default_value = alpha
    if hasattr(mat, "blend_method"):
        mat.blend_method = blend
    return mat, bsdf


def _create_procedural_iris_image(name: str, out_dir: str, size: int = 1024) -> bpy.types.Image:
    """Create a clean CC0 radial iris + veined sclera texture as a high-res default."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0
    v = (yy / (size - 1)) * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)
    theta = np.arctan2(v, u)

    # Sclera base (warm off-white with subtle periphery shading)
    rgb = np.ones((size, size, 3), dtype=np.float32) * np.array([0.92, 0.90, 0.89], dtype=np.float32)
    # Subtle sclera corner warmth
    periph = np.clip((r - 0.55) / 0.45, 0.0, 1.0)
    rgb -= periph[..., None] * np.array([0.04, 0.10, 0.11], dtype=np.float32)

    # Iris radius ~ 0.36, pupil ~ 0.13
    iris_r = 0.36
    pupil_r = 0.13
    in_iris = r < iris_r
    t_ir = np.clip((r - pupil_r) / max(iris_r - pupil_r, 1e-4), 0.0, 1.0)

    # Radial iris fibers (multi-frequency angular streaks)
    fibers = (
        0.5
        + 0.25 * np.sin(theta * 37.0 + np.sin(theta * 7.0) * 1.5)
        + 0.15 * np.sin(theta * 83.0 - r * 18.0)
        + 0.10 * np.cos(theta * 149.0 + r * 24.0)
    )
    fibers = np.clip(fibers, 0.0, 1.0)

    # Natural grey-green iris with subtle warm collarette & dark limbal ring
    outer_col = np.array([0.24, 0.33, 0.31], dtype=np.float32)
    mid_col = np.array([0.46, 0.54, 0.50], dtype=np.float32)
    inner_col = np.array([0.55, 0.48, 0.30], dtype=np.float32)
    col = (
        (1.0 - t_ir[..., None]) * inner_col
        + t_ir[..., None] * (0.55 * mid_col + 0.45 * fibers[..., None] * outer_col)
    )
    # Dark limbal ring at outer iris edge
    limbal = np.exp(-((r - (iris_r - 0.02)) / 0.032) ** 2)
    col *= (1.0 - 0.65 * limbal[..., None])

    # Smooth transition at iris edge
    iris_alpha = np.clip((iris_r - r) / 0.02, 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - iris_alpha) + col * iris_alpha

    # Pupil
    pupil_alpha = np.clip((pupil_r - r) / 0.012, 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - pupil_alpha) + np.array([0.02, 0.02, 0.025], dtype=np.float32) * pupil_alpha

    rgba = np.ones((size, size, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)

    img = bpy.data.images.new(name, width=size, height=size, alpha=True)
    img.pixels[:] = rgba.ravel()
    path = os.path.join(out_dir, f"{name}.png")
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


def _build_uv_sphere_eye(name: str, center: Vector, radius: float, concave_iris: bool, bulge_cornea: bool):
    """Build a front-facing (-Y) UV sphere with planar polar front UV for iris/cornea."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=24, radius=radius)

    # Rotate so pole faces -Y (front of character in Z-up, -Y forward)
    for v in bm.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        # Map +Z pole -> -Y front
        v.co = Vector((x, -z, y))

    # Shape iris concavity or anterior corneal bulge
    for v in bm.verts:
        ny = -v.co.y / max(radius, 1e-6)  # +1 at front pole (-Y)
        if concave_iris and ny > 0.80:
            # Gently flatten/recess the iris plane inside the corneal dome
            t = (ny - 0.80) / 0.20
            v.co.y += radius * 0.08 * t
        elif bulge_cornea and ny > 0.78:
            # Slight realistic anterior corneal bulge
            t = (ny - 0.78) / 0.22
            v.co.y -= radius * 0.065 * (t * t)
        v.co += center

    bm.to_mesh(me)
    bm.free()

    # Planar polar UV centered on the -Y pole
    uv_layer = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        poly.use_smooth = True
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co - center
            # Project (x, z) normalized to eye radius with hemisphere stretch
            ang = math.acos(max(-1.0, min(1.0, -co.y / max(co.length, 1e-6))))
            rad_uv = min(0.98, (ang / (math.pi * 0.55)))
            phi = math.atan2(co.z, co.x)
            u = 0.5 + 0.5 * rad_uv * math.cos(phi)
            v = 0.5 + 0.5 * rad_uv * math.sin(phi)
            uv_layer.data[li].uv = (u, v)

    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def _build_eye_occlusion_shell(name: str, center: Vector, radius: float):
    """Thin anterior contact-shadow dome sitting cleanly just outside cornea (1.024x -> zero outer-corner overshoot!)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=radius * 1.024)
    to_del = []
    for v in bm.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        v.co = Vector((x, -z, y))
        if v.co.y > -radius * 0.08:
            to_del.append(v)
        else:
            v.co += center
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="VERTS")
    bm.to_mesh(me)
    bm.free()

    uv_layer = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        poly.use_smooth = True
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co - center
            u = 0.5 + co.x / (2.4 * radius)
            v = 0.5 + co.z / (2.4 * radius)
            uv_layer.data[li].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, v)))

    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def _build_tearline_strip(name: str, lower_lid_pts: list[Vector], eye_center: Vector, radius: float):
    """Thin wet meniscus strip tucked along the lower eyelid margin."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()

    if len(lower_lid_pts) < 4:
        # Synthesize arc below eye center if no lid ring supplied
        lower_lid_pts = []
        for i in range(13):
            t = i / 12.0
            ang = math.radians(-155.0 + 130.0 * t)
            pt = eye_center + Vector((
                math.cos(ang) * radius * 0.92,
                -radius * 0.85,
                math.sin(ang) * radius * 0.45 - radius * 0.08,
            ))
            lower_lid_pts.append(pt)

    # Sort lid points left-to-right along X
    pts = sorted(lower_lid_pts, key=lambda p: p.x)
    # Resample smoothly to 14 stations
    arr = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float64)
    idx_f = np.linspace(0, len(arr) - 1, 14)
    sampled = np.array([
        np.interp(idx_f, np.arange(len(arr)), arr[:, c]) for c in range(3)
    ]).T

    half_h = radius * 0.055
    prev_pair = None
    for row in sampled:
        p = Vector(row.tolist())
        # Slightly nudge forward toward cornea surface
        to_eye = (eye_center - p).normalized()
        p_mid = p + to_eye * (radius * 0.03)
        v_bot = bm.verts.new(p_mid + Vector((0, 0, -half_h)))
        v_top = bm.verts.new(p_mid + Vector((0, -half_h * 0.35, half_h)))
        if prev_pair is not None:
            bm.faces.new((prev_pair[0], v_bot, v_top, prev_pair[1]))
        prev_pair = (v_bot, v_top)

    bm.to_mesh(me)
    bm.free()

    uv_layer = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        poly.use_smooth = True
        for li in poly.loop_indices:
            uv_layer.data[li].uv = (0.5, 0.5)

    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def _skin_rigid_to_bone(obj: bpy.types.Object, armature: bpy.types.Object | None, bone_name: str):
    if armature is None:
        return
    obj.parent = armature
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = armature
    target_bone = bone_name if bone_name in armature.data.bones else (
        "head" if "head" in armature.data.bones else armature.data.bones[0].name
    )
    vg = obj.vertex_groups.new(name=target_bone)
    vg.add([v.index for v in obj.data.vertices], 1.0, "REPLACE")


def build_4layer_eyes(
    eye_sockets: dict,
    armature: bpy.types.Object | None,
    out_dir: str,
    prefix: str = "moppet",
) -> list[bpy.types.Object]:
    """Create left & right 4-layer digital-human eyes (iris, cornea, occlusion, tearline)."""
    iris_img = _create_procedural_iris_image(f"{prefix}_iris_default", out_dir, size=1024)

    # 1. Iris / Sclera material
    mat_iris, bsdf_iris = _make_principled_mat(f"{prefix}_iris", roughness=0.22)
    tex_node = mat_iris.node_tree.nodes.new("ShaderNodeTexImage")
    tex_node.image = iris_img
    mat_iris.node_tree.links.new(tex_node.outputs["Color"], bsdf_iris.inputs["Base Color"])

    # 2. Glossy refractive Cornea material (clear in Blender EEVEE; Three.js upgrades to clearcoat IOR 1.38)
    mat_cornea, bsdf_cornea = _make_principled_mat(
        f"{prefix}_cornea", base_color=(1.0, 1.0, 1.0, 1.0), roughness=0.02, alpha=0.015, blend="BLEND"
    )
    if "IOR" in bsdf_cornea.inputs:
        bsdf_cornea.inputs["IOR"].default_value = 1.38
    if "Coat Weight" in bsdf_cornea.inputs:
        bsdf_cornea.inputs["Coat Weight"].default_value = 1.0
        bsdf_cornea.inputs["Coat Roughness"].default_value = 0.01

    # 3. Eye Occlusion shadow material
    mat_occ, _ = _make_principled_mat(
        f"{prefix}_eye_occlusion", base_color=(0.14, 0.11, 0.12, 1.0), roughness=0.95, alpha=0.10, blend="BLEND"
    )

    # 4. Wet Tearline Meniscus material
    mat_tear, bsdf_tear = _make_principled_mat(
        f"{prefix}_tearline", base_color=(0.95, 0.93, 0.94, 1.0), roughness=0.04, alpha=0.18, blend="BLEND"
    )
    if "Coat Weight" in bsdf_tear.inputs:
        bsdf_tear.inputs["Coat Weight"].default_value = 1.0

    created: list[bpy.types.Object] = []
    for side in ("left", "right"):
        spec = eye_sockets[side]
        center = Vector(spec["center"])
        radius = float(spec["radius"])
        eye_bone = "eye_l" if side == "left" else "eye_r"
        if armature and eye_bone not in armature.data.bones:
            eye_bone = "head"

        iris_obj = _build_uv_sphere_eye(
            f"{prefix}_eye_iris_{side}", center, radius * 0.985, concave_iris=True, bulge_cornea=False
        )
        iris_obj.data.materials.append(mat_iris)
        _skin_rigid_to_bone(iris_obj, armature, eye_bone)

        cornea_obj = _build_uv_sphere_eye(
            f"{prefix}_eye_cornea_{side}", center, radius * 1.015, concave_iris=False, bulge_cornea=True
        )
        cornea_obj.data.materials.append(mat_cornea)
        _skin_rigid_to_bone(cornea_obj, armature, eye_bone)

        occ_obj = _build_eye_occlusion_shell(f"{prefix}_eye_occlusion_{side}", center, radius)
        occ_obj.data.materials.append(mat_occ)
        _skin_rigid_to_bone(occ_obj, armature, "head")

        lower_pts = [Vector(p) for p in spec.get("lower_lid_coords", [])]
        tear_obj = _build_tearline_strip(f"{prefix}_eye_tearline_{side}", lower_pts, center, radius)
        tear_obj.data.materials.append(mat_tear)
        _skin_rigid_to_bone(tear_obj, armature, "head")

        created.extend([iris_obj, cornea_obj, occ_obj, tear_obj])
    return created
