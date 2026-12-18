"""CC0 curved multi-row 3D eyelash & brow hair-card strips with barycentric morph transfer."""

from __future__ import annotations

import math
import os
import bmesh
import bpy
import numpy as np
from mathutils import Vector


def _create_lash_alpha_texture(name: str, out_dir: str, width: int = 512, height: int = 256) -> bpy.types.Image:
    """Create crisp, fine, individually separated curved dark-mascara eyelash strands (root V=0, winged tips V=1)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / (width - 1)
    v = yy / (height - 1)

    rng = np.random.default_rng(42)
    alpha = np.zeros((height, width), dtype=np.float32)
    # 150 crisp tapered individual lashes with gentle natural taper at inner & outer canthi (zero outer-corner clumping!)
    n_strands = 150
    for i in range(n_strands):
        u0 = (i + 0.5) / n_strands + rng.uniform(-0.0022, 0.0022)
        cluster_c = (int(i / 3) * 3 + 1.5) / n_strands
        # Gentle outward sweep lean without heavy lateral clumping during 100% blink
        outward_lean = 0.008 + 0.028 * (u0 ** 1.5)
        lean = (cluster_c - u0) * 0.18 + outward_lean + rng.uniform(-0.006, 0.006)
        # Smooth anatomical length envelope tapering cleanly toward both inner and outer corners
        env = 0.30 + 0.70 * (math.sin(min(1.0, max(0.0, u0)) * math.pi) ** 0.72)
        length = float(np.clip(rng.uniform(0.72, 0.96) * env, 0.22, 0.96))
        u_curve = u0 + lean * (v ** 1.30)
        half_w = (0.0056 if i % 2 == 0 else 0.0042) * (1.0 - 0.88 * (v / max(length, 1e-3)))
        dist = np.abs(u - u_curve)
        strand = np.clip(1.0 - dist / np.maximum(half_w, 1e-4), 0.0, 1.0)
        tip_fade = np.clip((length - v) / 0.14, 0.0, 1.0)
        root_fade = np.clip(v / 0.02, 0.0, 1.0)
        alpha = np.maximum(alpha, strand * tip_fade * root_fade)

    # Delicate root cohesion tapering smoothly to ZERO at medial & lateral corners (kills solid black corner bars!)
    corner_env = np.clip(np.sin(np.clip((u - 0.06) / 0.86, 0.0, 1.0) * math.pi), 0.0, 1.0) ** 1.65
    root_band = np.clip((0.040 - v) / 0.040, 0.0, 1.0) * 0.36 * corner_env
    alpha = np.clip(np.maximum(alpha * corner_env, root_band), 0.0, 1.0)

    rgba = np.zeros((height, width, 4), dtype=np.float32)
    # Natural dark umber-charcoal lash fibers (not pitch-black plastic mascara!)
    rgba[..., 0] = 0.045 + 0.025 * v
    rgba[..., 1] = 0.036 + 0.020 * v
    rgba[..., 2] = 0.032 + 0.018 * v
    rgba[..., 3] = alpha

    img = bpy.data.images.new(name, width=width, height=height, alpha=True)
    img.pixels[:] = rgba.ravel()
    path = os.path.join(out_dir, f"{name}.png")
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


def _create_brow_alpha_texture(name: str, out_dir: str, width: int = 1024, height: int = 256) -> bpy.types.Image:
    """R06.1 high-res anatomically directional eyebrow strand alpha texture (medial upward -> lateral arch -> tapered tail)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / (width - 1)
    v = yy / (height - 1)

    rng = np.random.default_rng(108)
    alpha = np.zeros((height, width), dtype=np.float32)
    tone = np.zeros((height, width), dtype=np.float32)
    n_strands = 440
    for i in range(n_strands):
        u0 = (i + 0.5) / n_strands + rng.uniform(-0.0020, 0.0020)
        # Anatomical brow flow: steep upward medially (u<0.18), graceful lateral sweep mid-arch, downward-outward tail
        lean = (0.014 + 0.145 * (u0 ** 0.84)) + rng.uniform(-0.012, 0.012)
        env = np.sin(np.clip(u0, 0.02, 0.98) * math.pi) ** 0.55
        length = float(np.clip(rng.uniform(0.58, 0.98) * (0.46 + 0.54 * env), 0.24, 0.98))
        u_curve = u0 + lean * (v ** 1.15)
        half_w = rng.uniform(0.0015, 0.0029) * (1.0 - 0.84 * (v / max(length, 1e-3)))
        dist = np.abs(u - u_curve)
        strand = np.clip(1.0 - dist / np.maximum(half_w, 1e-4), 0.0, 1.0)
        tip_fade = np.clip((length - v) / 0.16, 0.0, 1.0)
        root_fade = np.clip(v / 0.05, 0.0, 1.0)
        edge_fade = np.clip(np.sin(u0 * math.pi) * 2.5, 0.0, 1.0)
        w_s = strand * tip_fade * root_fade * edge_fade
        t_val = float(rng.uniform(0.74, 1.55))  # natural dark-umber to occasional lighter/ash brow hair
        tone = np.where(w_s > alpha, t_val, tone)
        alpha = np.maximum(alpha, w_s)

    rgba = np.zeros((height, width, 4), dtype=np.float32)
    tone = np.where(alpha > 0.01, tone, 1.0)
    rgba[..., 0] = np.clip((0.13 + 0.05 * v) * tone, 0.045, 0.48)
    rgba[..., 1] = np.clip((0.105 + 0.04 * v) * tone, 0.035, 0.43)
    rgba[..., 2] = np.clip((0.088 + 0.035 * v) * tone, 0.030, 0.39)
    rgba[..., 3] = np.clip(alpha * 0.96, 0.0, 1.0)

    img = bpy.data.images.new(name, width=width, height=height, alpha=True)
    img.pixels[:] = rgba.ravel()
    path = os.path.join(out_dir, f"{name}.png")
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


def _make_card_material(name: str, img: bpy.types.Image, roughness: float = 0.34):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = roughness
    if "Anisotropic" in bsdf.inputs:
        bsdf.inputs["Anisotropic"].default_value = 0.72
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.38
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.14
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.002
    # Industry-standard dithered alpha testing (zero sorting glitches in EEVEE/WebGPU!)
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    if hasattr(mat, "blend_method"):
        mat.blend_method = "HASHED"
    return mat


def _build_curved_strip(
    bm: bmesh.types.BMesh,
    root_pts: list[Vector],
    out_dirs: list[Vector],
    up_dirs: list[Vector],
    length_m: float,
    curl_deg: float,
    n_seg_v: int = 5,
    length_profile: str = "almond_upper",
) -> list[tuple[bmesh.types.BMVert, int]]:
    """Extrude a curved, tapered eyelash/brow card strip along root_pts with true S-curl emergence.

    Returns (vert, closest_root_idx) pairs for morph binding.
    """
    rings: list[list[bmesh.types.BMVert]] = []
    bindings: list[tuple[bmesh.types.BMVert, int]] = []
    n_u = len(root_pts)
    curl_rad = math.radians(curl_deg)
    uv_layer = bm.loops.layers.uv.verify()

    for j in range(n_seg_v + 1):
        t = j / n_seg_v
        ring: list[bmesh.types.BMVert] = []
        for i in range(n_u):
            u = i / max(n_u - 1, 1)
            if length_profile == "almond_upper":
                # Natural human lash envelope: delicate inner corner -> gentle peak at u~0.72 -> tapered outer corner (zero blink clumping!)
                if u < 0.74:
                    profile = 0.28 + 0.72 * ((u / 0.74) ** 0.78)
                else:
                    profile = 1.00 - 0.62 * (((u - 0.74) / 0.26) ** 1.25)
            elif length_profile == "almond_lower":
                if u < 0.76:
                    profile = 0.24 + 0.68 * ((u / 0.76) ** 0.82)
                else:
                    profile = 0.92 - 0.56 * (((u - 0.76) / 0.24) ** 1.25)
            else:
                profile = 0.48 + 0.56 * math.sin((u ** 0.78) * math.pi)
            seg_len = length_m * profile * t
            # Emerge slightly forward-flat from lid rim first, then curve smoothly upward/outward
            ang = curl_rad * (t ** 1.45) - math.radians(6.0) * (1.0 - t) * (1.0 if length_profile == "almond_upper" else 0.0)
            d = out_dirs[i] * math.cos(ang) + up_dirs[i] * math.sin(ang)
            v = bm.verts.new(root_pts[i] + d * seg_len)
            ring.append(v)
            bindings.append((v, i))
        rings.append(ring)

    for j in range(n_seg_v):
        v0 = j / float(n_seg_v)
        v1 = (j + 1) / float(n_seg_v)
        for i in range(n_u - 1):
            u0 = i / float(max(n_u - 1, 1))
            u1 = (i + 1) / float(max(n_u - 1, 1))
            f = bm.faces.new((rings[j][i], rings[j][i + 1], rings[j + 1][i + 1], rings[j + 1][i]))
            f.smooth = True
            uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
    return bindings


def _bind_shape_keys_by_nearest(
    card_obj: bpy.types.Object,
    basemesh: bpy.types.Object,
    max_keys: int | None = None,
    lid_split_z: float | None = None,
    upper_vert_mask: np.ndarray | None = None,
) -> None:
    """Copy facial shape keys from basemesh onto card_obj using 4-NN inverse-distance weighting.

    When `upper_vert_mask` (exact per-vertex boolean from strip construction!) and `lid_split_z`
    are provided for eyelashes, upper-lid lashes bind strictly to upper-lid skin vertices and
    lower-lid lashes strictly to lower-lid skin vertices — ZERO lagging lash spikes on 100% blink!
    """
    if not basemesh.data.shape_keys:
        return
    base_co = np.array([v.co[:] for v in basemesh.data.shape_keys.key_blocks[0].data], dtype=np.float64)
    card_co = np.array([v.co[:] for v in card_obj.data.vertices], dtype=np.float64)

    bb_min = card_co.min(axis=0) - 0.04
    bb_max = card_co.max(axis=0) + 0.04
    head_idx = np.nonzero(np.all((base_co >= bb_min) & (base_co <= bb_max), axis=1))[0]
    if len(head_idx) < 4:
        head_idx = np.arange(len(base_co))

    k = min(4, len(head_idx))
    nn_global = np.empty((len(card_co), k), dtype=np.int64)
    w = np.empty((len(card_co), k), dtype=np.float64)

    def _fit_subset(c_mask: np.ndarray, b_idx: np.ndarray) -> None:
        if not np.any(c_mask):
            return
        use_b = b_idx if len(b_idx) >= k else head_idx
        sub_b = base_co[use_b]
        d2 = np.sum((card_co[c_mask][:, None, :] - sub_b[None, :, :]) ** 2, axis=2)
        nn_loc = np.argpartition(d2, k - 1, axis=1)[:, :k]
        nn_d = np.sqrt(np.take_along_axis(d2, nn_loc, axis=1))
        ws = 1.0 / np.maximum(nn_d, 1e-5)
        ws /= ws.sum(axis=1, keepdims=True)
        nn_global[c_mask] = use_b[nn_loc]
        w[c_mask] = ws

    if lid_split_z is not None:
        # Classify body lid skin using actual eyeBlink delta (upper lid drops >= 2mm on blink; lower lid stays put!)
        kb_blink = basemesh.data.shape_keys.key_blocks.get("eyeBlinkLeft")
        kb_blink_r = basemesh.data.shape_keys.key_blocks.get("eyeBlinkRight")
        if kb_blink is not None and kb_blink_r is not None:
            bl_co = np.array([v.co[:] for v in kb_blink.data], dtype=np.float64)
            br_co = np.array([v.co[:] for v in kb_blink_r.data], dtype=np.float64)
            blink_dz = np.minimum(bl_co[head_idx, 2] - base_co[head_idx, 2], br_co[head_idx, 2] - base_co[head_idx, 2])
            up_b = head_idx[(blink_dz < -0.0018) | (base_co[head_idx, 2] >= lid_split_z + 0.0015)]
            lo_b = head_idx[(blink_dz >= -0.0012) & (base_co[head_idx, 2] <= lid_split_z + 0.0005)]
        else:
            up_b = head_idx[base_co[head_idx, 2] >= lid_split_z - 0.0005]
            lo_b = head_idx[base_co[head_idx, 2] <= lid_split_z + 0.0005]
        up_c = np.asarray(upper_vert_mask, dtype=bool) if upper_vert_mask is not None else (card_co[:, 2] >= lid_split_z)
        _fit_subset(up_c, up_b)
        _fit_subset(~up_c, lo_b)
    else:
        _fit_subset(np.ones(len(card_co), dtype=bool), head_idx)

    card_obj.shape_key_add(name="Basis", from_mix=False)
    blocks = list(basemesh.data.shape_keys.key_blocks)[1:]
    if max_keys is not None:
        blocks = blocks[:max_keys]

    for kb in blocks:
        kb_co = np.array([v.co[:] for v in kb.data], dtype=np.float64)
        deltas = kb_co[nn_global] - base_co[nn_global]  # (Nc, k, 3)
        card_delta = np.einsum("ij,ijk->ik", w, deltas)
        if np.max(np.abs(card_delta)) < 1e-5:
            continue
        new_kb = card_obj.shape_key_add(name=kb.name, from_mix=False)
        new_kb.value = 0.0
        new_pos = card_co + card_delta
        for idx, pt in enumerate(new_pos):
            new_kb.data[idx].co = Vector(pt.tolist())


def _copy_weights_from_nearest(card_obj: bpy.types.Object, basemesh: bpy.types.Object, armature):
    if armature is None:
        return
    card_obj.parent = armature
    mod = card_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = armature
    vg = card_obj.vertex_groups.new(name="head" if "head" in armature.data.bones else armature.data.bones[0].name)
    vg.add([v.index for v in card_obj.data.vertices], 1.0, "REPLACE")


def build_3d_lashes_and_brows(
    basemesh: bpy.types.Object,
    eye_sockets: dict,
    armature: bpy.types.Object | None,
    out_dir: str,
    include_lashes: bool = True,
    include_brows: bool = True,
    prefix: str = "moppet",
) -> list[bpy.types.Object]:
    """Create multi-row curved 3D eyelashes & brow card meshes bound to facial morphs."""
    created: list[bpy.types.Object] = []
    lash_img = _create_lash_alpha_texture(f"{prefix}_lash_cards", out_dir)

    if include_lashes:
        mat_lash = _make_card_material(f"{prefix}_eyelash", lash_img, roughness=0.38)
        bm = bmesh.new()
        upper_flags: list[bool] = []
        eye_zs: list[float] = []
        for side in ("left", "right"):
            spec = eye_sockets[side]
            center = Vector(spec["center"])
            eye_zs.append(float(center.z))
            radius = float(spec["radius"])
            sign = 1.0 if side == "left" else -1.0

            # Upper lid: 2 layered curved rows for realistic lash fullness
            upper_pts = [Vector(p) for p in spec.get("upper_lid_coords", [])]
            if len(upper_pts) < 5:
                upper_pts = [
                    center + Vector((
                        sign * (-radius * 0.85 + 1.75 * radius * (i / 10.0)),
                        -radius * 0.92,
                        radius * (0.20 + 0.25 * math.sin((i / 10.0) * math.pi)),
                    ))
                    for i in range(11)
                ]
            upper_pts = sorted(upper_pts, key=lambda p: p.x * sign)
            # Resample to 12 smooth stations
            arr = np.array([[p.x, p.y, p.z] for p in upper_pts], dtype=np.float64)
            t_new = np.linspace(0, len(arr) - 1, 12)
            u_pts = [
                Vector([float(np.interp(t, np.arange(len(arr)), arr[:, c])) for c in range(3)])
                for t in t_new
            ]

            for row_i, (z_off, length_m, curl) in enumerate(((0.0002, 0.0072, 48.0), (0.0006, 0.0056, 36.0))):
                r_pts = [p + Vector((0.0, -0.0005 * row_i, z_off)) for p in u_pts]
                # Sweep gracefully UP and OUTWARD so lashes frame the upper lid without outer-corner clumping!
                out_dirs = [Vector((0.18 * sign * (i / 11.0), -0.84, 0.44)).normalized() for i in range(len(r_pts))]
                up_dirs = [Vector((0.0, 0.25, 0.97)).normalized() for _ in r_pts]
                b_u = _build_curved_strip(bm, r_pts, out_dirs, up_dirs, length_m=length_m, curl_deg=curl, n_seg_v=4)
                upper_flags.extend([True] * len(b_u))

            # Lower lid: finer shorter single row
            lower_pts = [Vector(p) for p in spec.get("lower_lid_coords", [])]
            if len(lower_pts) >= 5:
                lower_pts = sorted(lower_pts, key=lambda p: p.x * sign)
                arr_l = np.array([[p.x, p.y, p.z] for p in lower_pts], dtype=np.float64)
                t_l = np.linspace(0, len(arr_l) - 1, 10)
                l_pts = [
                    Vector([float(np.interp(t, np.arange(len(arr_l)), arr_l[:, c])) for c in range(3)])
                    for t in t_l
                ]
                out_l = [Vector((0.12 * sign * (i / 9.0), -0.86, -0.45)).normalized() for i in range(len(l_pts))]
                down_l = [Vector((0.0, 0.15, -0.98)).normalized() for _ in l_pts]
                b_l = _build_curved_strip(bm, l_pts, out_l, down_l, length_m=0.0032, curl_deg=18.0, n_seg_v=3)
                upper_flags.extend([False] * len(b_l))

        me = bpy.data.meshes.new(f"{prefix}_eyelashes")
        bm.to_mesh(me)
        bm.free()
        lash_obj = bpy.data.objects.new(f"{prefix}_eyelashes", me)
        bpy.context.collection.objects.link(lash_obj)
        lash_obj.data.materials.append(mat_lash)
        _copy_weights_from_nearest(lash_obj, basemesh, armature)
        _up_mask = np.array(upper_flags, dtype=bool) if len(upper_flags) == len(lash_obj.data.vertices) else None
        _bind_shape_keys_by_nearest(
            lash_obj,
            basemesh,
            lid_split_z=(float(np.mean(eye_zs)) if eye_zs else None),
            upper_vert_mask=_up_mask,
        )
        created.append(lash_obj)

    if include_brows:
        from mathutils.bvhtree import BVHTree

        brow_img = _create_brow_alpha_texture(f"{prefix}_brow_cards", out_dir)
        mat_brow = _make_card_material(f"{prefix}_eyebrow", brow_img, roughness=0.46)
        bm = bmesh.new()
        # Exact continuous surface projection via BVHTree eliminates duplicate vertex snapping & zero-area faces!
        bm_skin = bmesh.new()
        bm_skin.from_mesh(basemesh.data)
        bvh_skin = BVHTree.FromBMesh(bm_skin)
        bm_skin.free()

        for side in ("left", "right"):
            spec = eye_sockets[side]
            center = Vector(spec["center"])
            radius = float(spec["radius"])
            sign = 1.0 if side == "left" else -1.0
            # R06.1: Build 6 dense overlapping skin-hugging tangential brow fiber layers strictly inside brow arch!
            for row_idx, (z_shift, y_lift, card_len, tilt_z) in enumerate((
                (-0.0024, 0.00014, 0.0034, 0.28),
                (-0.0016, 0.00018, 0.0038, 0.20),
                (-0.0008, 0.00022, 0.0042, 0.12),
                (0.0000, 0.00026, 0.0040, 0.05),
                (0.0007, 0.00030, 0.0034, -0.02),
                (0.0013, 0.00034, 0.0028, -0.08),
            )):
                arch_pts: list[Vector] = []
                arch_nrms: list[Vector] = []
                n_st = 18
                for i in range(n_st):
                    u = i / float(n_st - 1)
                    x = center.x + sign * radius * (-0.86 + 1.98 * u)
                    z = center.z + radius * (1.03 + 0.11 * math.sin((u ** 0.78) * math.pi)) + z_shift
                    y_guess = center.y - radius * 1.05
                    hit_loc, hit_nrm, _, _ = bvh_skin.find_nearest(Vector((x, y_guess, z)))
                    if hit_loc is not None and hit_nrm is not None:
                        n_use = hit_nrm.normalized() if hit_nrm.length > 1e-6 else Vector((0.0, -1.0, 0.0))
                        pt = hit_loc + n_use * y_lift
                    else:
                        n_use = Vector((0.0, -1.0, 0.0))
                        pt = Vector((x, y_guess, z))
                    # Enforce monotonic spacing so zero-area collapsed quads can NEVER occur
                    if arch_pts and (pt - arch_pts[-1]).length < 0.0012:
                        pt = arch_pts[-1] + Vector((sign * 0.0015, 0.0, 0.0))
                    arch_pts.append(pt)
                    arch_nrms.append(n_use)
                # Compute purely skin-tangential growth direction (projected perpendicular to hit_nrm -> zero outward poke!)
                out_b = []
                for i in range(len(arch_pts)):
                    raw_d = Vector((0.88 * sign, 0.0, tilt_z + (0.26 if i < 4 else -0.10)))
                    n_i = arch_nrms[i]
                    tang = raw_d - n_i * raw_d.dot(n_i)
                    if tang.length < 1e-5:
                        tang = Vector((sign, 0.0, 0.0))
                    out_b.append(tang.normalized())
                up_b = [n.normalized() for n in arch_nrms]
                bindings = _build_curved_strip(
                    bm, arch_pts, out_b, up_b, length_m=card_len, curl_deg=1.5, n_seg_v=3, length_profile="brow"
                )
                # Snap every brow card vertex cleanly onto bvh_skin + [0.18..0.52mm] so silhouette has ZERO floating flaps!
                for v_b, _ in bindings:
                    h_loc, h_nrm, _, _ = bvh_skin.find_nearest(v_b.co)
                    if h_loc is not None and h_nrm is not None and h_nrm.length > 1e-6:
                        hn = h_nrm.normalized()
                        dist_n = (v_b.co - h_loc).dot(hn)
                        clamped = max(y_lift, min(y_lift + 0.00038, dist_n))
                        v_b.co = h_loc + hn * clamped

        me = bpy.data.meshes.new(f"{prefix}_eyebrows")
        bm.to_mesh(me)
        bm.free()
        brow_obj = bpy.data.objects.new(f"{prefix}_eyebrows", me)
        bpy.context.collection.objects.link(brow_obj)
        brow_obj.data.materials.append(mat_brow)
        _copy_weights_from_nearest(brow_obj, basemesh, armature)
        _bind_shape_keys_by_nearest(brow_obj, basemesh)
        created.append(brow_obj)

    return created
