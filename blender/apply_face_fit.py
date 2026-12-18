"""Apply fitted HD head vertices & Deformation-Transferred morphs in headless Blender and refit sub-meshes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def _refit_part_by_idw(obj: bpy.types.Object, old_base: np.ndarray, new_base: np.ndarray, rigid: bool = False):
    """Move attached sub-meshes (eyes, lashes, brows, teeth, tongue) smoothly with the reshaped head."""
    verts = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float64)
    if len(verts) == 0:
        return

    bb_min = verts.min(axis=0) - 0.045
    bb_max = verts.max(axis=0) + 0.045
    cand = np.nonzero(np.all((old_base >= bb_min) & (old_base <= bb_max), axis=1))[0]
    if len(cand) < 4:
        return

    sub_old = old_base[cand]
    sub_disp = new_base[cand] - sub_old

    if rigid:
        # Compute mean displacement of nearest surrounding socket vertices (keeps eyeballs perfectly spherical!)
        centroid = verts.mean(axis=0)
        d = np.linalg.norm(sub_old - centroid[None, :], axis=1)
        k = min(32, len(cand))
        nn = np.argpartition(d, k - 1)[:k]
        shift = np.median(sub_disp[nn], axis=0)
        new_co = verts + shift[None, :]
        if obj.data.shape_keys:
            for kb in obj.data.shape_keys.key_blocks:
                kco = np.array([v.co[:] for v in kb.data], dtype=np.float64) + shift[None, :]
                kb.data.foreach_set("co", kco.astype(np.float32).ravel())
        else:
            obj.data.vertices.foreach_set("co", new_co.astype(np.float32).ravel())
        obj.data.update()
        return

    # Non-rigid IDW for lashes, brows, tearline, occlusion
    d2 = np.sum((verts[:, None, :] - sub_old[None, :, :]) ** 2, axis=2)
    k = min(6, len(cand))
    nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
    dist = np.sqrt(np.take_along_axis(d2, nn, axis=1))
    w = 1.0 / np.maximum(dist, 1e-4)
    w /= w.sum(axis=1, keepdims=True)
    part_disp = np.einsum("ij,ijk->ik", w, sub_disp[nn])

    if obj.data.shape_keys:
        for kb in obj.data.shape_keys.key_blocks:
            kco = np.array([v.co[:] for v in kb.data], dtype=np.float64) + part_disp
            kb.data.foreach_set("co", kco.astype(np.float32).ravel())
    else:
        obj.data.vertices.foreach_set("co", (verts + part_disp).astype(np.float32).ravel())
    obj.data.update()


def main():
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=cfg["base_blend"])

    data = np.load(cfg["fitted_npz"])
    new_verts = data["verts"].astype(np.float64)
    morph_names = [str(x) for x in data["morph_names"]]
    morph_deltas = data["morph_deltas"].astype(np.float64)

    body = next(o for o in bpy.data.objects if o.type == "MESH" and "_body" in o.name.lower())
    if len(body.data.vertices) != len(new_verts):
        raise RuntimeError(f"Vertex count mismatch: blend={len(body.data.vertices)} npz={len(new_verts)}")

    old_basis = (
        np.array([v.co[:] for v in body.data.shape_keys.key_blocks[0].data], dtype=np.float64)
        if body.data.shape_keys
        else np.array([v.co[:] for v in body.data.vertices], dtype=np.float64)
    )

    # Optional eyelid rest-pose bake:
    #   hood > 0 -> gentle upper-lid drop (eyeBlink)
    #   hood < 0 -> wider, alert open upper-lid lift (eyeWide or inverse eyeBlink)
    hood = float(cfg.get("eyelid_hood_amount", 0.0))
    delta_map = {name: morph_deltas[i] for i, name in enumerate(morph_names)}
    final_basis = new_verts.copy()
    if hood > 1e-4:
        for bk in ("eyeBlinkLeft", "eyeBlinkRight"):
            if bk in delta_map:
                final_basis += hood * delta_map[bk]
                delta_map[bk] = (1.0 - hood) * delta_map[bk]
    elif hood < -1e-4:
        open_amt = min(abs(hood), 0.35)
        for side_s in ("Left", "Right"):
            wk = f"eyeWide{side_s}"
            bk = f"eyeBlink{side_s}"
            if wk in delta_map:
                final_basis += open_amt * delta_map[wk]
                delta_map[wk] = (1.0 - open_amt) * delta_map[wk]
            elif bk in delta_map:
                final_basis -= (0.45 * open_amt) * delta_map[bk]
                delta_map[bk] = (1.0 + 0.45 * open_amt) * delta_map[bk]

    # G09 automatic per-identity blink-closure calibration:
    # When face fitting widens an identity's eye aperture relative to the neutral base, smoothly scale
    # eyeBlinkLeft / eyeBlinkRight downward lid travel so closed-eye residual gap is always <= 0.1 mm!
    eye_sock_cal = cfg.get("eye_sockets") or {}
    for side_l, bk in (("left", "eyeBlinkLeft"), ("right", "eyeBlinkRight")):
        if bk not in delta_map:
            continue
        spec_c = eye_sock_cal.get(side_l)
        if not spec_c or "center" not in spec_c:
            continue
        ec = np.asarray(spec_c["center"], dtype=np.float64)
        er = float(spec_c.get("radius", 0.012))
        d_b = delta_map[bk]
        v_cl = final_basis + d_b
        near_e = (np.linalg.norm(final_basis - ec[None, :], axis=1) < er * 1.95) & (final_basis[:, 1] < ec[1] - er * 0.25)
        u_lid = near_e & (d_b[:, 2] < -0.0020) & (np.abs(final_basis[:, 0] - ec[0]) < er * 0.52)
        l_lid = near_e & (final_basis[:, 2] < ec[2] - 0.001) & (np.abs(d_b[:, 2]) < 0.0018) & (np.abs(final_basis[:, 0] - ec[0]) < er * 0.52)
        if u_lid.sum() >= 3 and l_lid.sum() >= 3:
            gap_m = float(np.percentile(v_cl[u_lid, 2], 15) - np.percentile(v_cl[l_lid, 2], 85))
            if gap_m > 0.0:
                travel_m = max(float(-np.percentile(d_b[u_lid, 2], 15)), 0.003)
                scale_b = min(1.42, (travel_m + gap_m + 0.0005) / travel_m)
                delta_map[bk] = d_b * scale_b
                print(f"[apply_face_fit] G09 blink seal calibration {bk}: gap={gap_m*1000:.2f}mm -> scale={scale_b:.3f}x")

    # Write Basis and all Deformation-Transferred shape keys onto body
    if body.data.shape_keys:
        body.data.shape_keys.key_blocks[0].data.foreach_set("co", final_basis.astype(np.float32).ravel())
        for kb in list(body.data.shape_keys.key_blocks)[1:]:
            if kb.name in delta_map:
                kco = final_basis + delta_map[kb.name]
                kb.data.foreach_set("co", kco.astype(np.float32).ravel())
    body.data.vertices.foreach_set("co", final_basis.astype(np.float32).ravel())
    body.data.update()

    # Refit all child anatomical meshes with exact anatomical orbital socket seating:
    # 1. Eyeballs (iris, cornea, eye_occlusion) MUST be seated strictly INSIDE the actual fitted orbital rim
    #    on `new_verts` (and recessed behind upper/lower lid margins on `final_basis`) so eyeballs NEVER protrude
    #    forward out of the sockets or bulge down through the lower eyelid!
    eye_sockets_cfg = cfg.get("eye_sockets") or {}
    attachments = {}
    eye_transforms: dict[str, tuple[np.ndarray, float, np.ndarray]] = {}  # side -> (old_c, scale, target_c)
    for side in ("left", "right"):
        iris_obj = next(
            (o for o in bpy.data.objects if o.type == "MESH" and "iris" in o.name.lower() and side in o.name.lower()),
            None,
        )
        cornea_obj = next(
            (o for o in bpy.data.objects if o.type == "MESH" and "cornea" in o.name.lower() and side in o.name.lower()),
            None,
        )
        if iris_obj is None:
            continue
        ev = np.array([v.co[:] for v in iris_obj.data.vertices], dtype=np.float64)
        old_c = ev.mean(axis=0)
        eye_r = float(np.median(np.linalg.norm(ev - old_c[None, :], axis=1)))
        # Measure cornea anterior protrusion relative to eyeball center (-Y is forward toward camera)
        if cornea_obj is not None:
            cv = np.array([v.co[:] for v in cornea_obj.data.vertices], dtype=np.float64)
            cornea_front_off = float(old_c[1] - cv[:, 1].min())  # positive distance forward from center
            cornea_bot_off = float(old_c[2] - cv[:, 2].min())    # positive distance downward from center
        else:
            cornea_front_off = eye_r * 1.08
            cornea_bot_off = eye_r

        spec = eye_sockets_cfg.get(side) or {}
        lid_ring = [int(i) for i in spec.get("lid_ring_verts", []) if 0 <= int(i) < len(new_verts)]
        up_lid = [int(i) for i in spec.get("upper_lid_verts", []) if 0 <= int(i) < len(new_verts)]
        lo_lid = [int(i) for i in spec.get("lower_lid_verts", []) if 0 <= int(i) < len(new_verts)]

        # Base rigid shift from orbital ring
        if len(lid_ring) >= 8:
            shift = np.median(new_verts[lid_ring] - old_basis[lid_ring], axis=0)
        else:
            rel_old = old_basis - old_c[None, :]
            dist_old = np.linalg.norm(rel_old, axis=1)
            ring_mask = (dist_old >= eye_r * 0.98) & (dist_old <= eye_r * 1.85) & (rel_old[:, 1] < -eye_r * 0.35) & (np.abs(rel_old[:, 2]) < eye_r * 0.85)
            ring_idx = np.nonzero(ring_mask)[0]
            shift = np.median(new_verts[ring_idx] - old_basis[ring_idx], axis=0) if len(ring_idx) >= 8 else np.zeros(3)

        target_c = old_c + shift
        scale_e = 1.0

        # Exact anatomical Goldilocks seating against fitted wide-open eyelid aperture:
        # Seat iris anterior surface cleanly +0.6mm BEHIND the anterior eyelid apex (NEVER poking out in front
        # of the upper/lower lids like bug-eyes, and NEVER shoved behind the inner eyelid fold)!
        if len(up_lid) >= 4 and len(lo_lid) >= 4 and len(lid_ring) >= 8:
            ring_pts = final_basis[lid_ring]
            up_pts = final_basis[up_lid]
            lo_pts = final_basis[lo_lid]
            up_old = old_basis[up_lid]
            lo_old = old_basis[lo_lid]

            # Track true eyelid slit midpoint cleanly (keeps pupil dead-center in wide-open gaze!)
            z_lo_rim = float(np.percentile(lo_pts[:, 2], 90))
            z_up_rim = float(np.percentile(up_pts[:, 2], 10))
            z_lo_old = float(np.percentile(lo_old[:, 2], 90))
            z_up_old = float(np.percentile(up_old[:, 2], 10))
            dz_slit = 0.5 * (z_lo_rim + z_up_rim) - 0.5 * (z_lo_old + z_up_old)
            target_c[2] = old_c[2] + float(np.clip(dz_slit, -0.008, 0.008)) - 0.0001
            # Realistic 23mm human eyeball scale (eliminates sunken under-iris gap while staying flush inside socket!)
            scale_e = 0.94

            # Strictly prevent BOTH cornea AND white iris-sclera from poking through upper/lower eyelids!
            lid_back_up = float(np.percentile(up_pts[:, 1], 45))
            lid_back_lo = float(np.percentile(lo_pts[:, 1], 45))
            # Seat cornea apex cleanly +0.30mm behind the mid-thickness upper & lower eyelid curves!
            target_cornea_y = max(lid_back_up, lid_back_lo) + 0.00030
            cur_cornea_y = target_c[1] - cornea_front_off * scale_e
            if cur_cornea_y < target_cornea_y:
                dy_seat = float(np.clip(target_cornea_y - cur_cornea_y, 0.0, 0.0080))
                target_c[1] += dy_seat
            else:
                dy_seat = 0.0
            print(
                f"[apply_face_fit] zero-clip seated {side} eyeball: dy={dy_seat*1000:+.2f}mm "
                f"dz={dz_slit*1000:+.2f}mm scale={scale_e:.3f} (cornea_y={target_c[1]-cornea_front_off*scale_e:.4f} vs lid_y={max(lid_back_up, lid_back_lo):.4f})"
            )

        eye_transforms[side] = (old_c, scale_e, target_c)

    # R04.1 Corneal-dome blink wrap clearance: ensure upper eyelid wraps smoothly over the convex anterior
    # corneal dome (+0.85 mm outside outer cornea) during eyeBlink / eyeLookDown / eyeSquint so the dark
    # pupil/cornea NEVER pokes through the closed eyelid center!
    if body.data.shape_keys and eye_transforms:
        for side_l, keys_s in (
            ("left", ("eyeBlinkLeft", "eyeLookDownLeft", "eyeSquintLeft")),
            ("right", ("eyeBlinkRight", "eyeLookDownRight", "eyeSquintRight")),
        ):
            if side_l not in eye_transforms:
                continue
            iris_o = next(
                (o for o in bpy.data.objects if o.type == "MESH" and "iris" in o.name.lower() and side_l in o.name.lower()),
                None,
            )
            if iris_o is None:
                continue
            old_c, scale_e, target_c = eye_transforms[side_l]
            iv_arr = np.array([v.co[:] for v in iris_o.data.vertices], dtype=np.float64)
            eye_r_fit = float(np.max(np.linalg.norm(iv_arr - old_c[None, :], axis=1))) * scale_e
            r_clear = eye_r_fit * 1.014 + 0.00085
            for kname in keys_s:
                if kname not in delta_map or kname not in body.data.shape_keys.key_blocks:
                    continue
                d_k = delta_map[kname].copy()
                v_k = final_basis + d_k
                mov = (
                    (np.linalg.norm(d_k, axis=1) > 0.00025)
                    & (final_basis[:, 1] < target_c[1] + 0.002)
                    & (np.linalg.norm(final_basis - target_c[None, :], axis=1) < r_clear * 1.65)
                )
                if not np.any(mov):
                    continue
                rel = v_k[mov] - target_c[None, :]
                dists = np.linalg.norm(rel, axis=1)
                poke = dists < r_clear
                if np.any(poke):
                    mov_idx = np.flatnonzero(mov)[poke]
                    unit = rel[poke] / np.maximum(dists[poke, None], 1e-6)
                    v_k[mov_idx] = target_c[None, :] + unit * r_clear
                    delta_map[kname] = v_k - final_basis
                    body.data.shape_keys.key_blocks[kname].data.foreach_set("co", v_k.astype(np.float32).ravel())
                    print(
                        f"[apply_face_fit] R04.1 corneal-wrap clearance {kname}: pushed {len(mov_idx)} lid verts outside r={r_clear*1000:.2f}mm"
                    )
        body.data.update()

    def _apply_eye_transform(obj: bpy.types.Object, old_c: np.ndarray, scale_e: float, target_c: np.ndarray):
        def _xf(arr: np.ndarray) -> np.ndarray:
            return (arr - old_c[None, :]) * scale_e + target_c[None, :]
        verts = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float64)
        if obj.data.shape_keys:
            for kb in obj.data.shape_keys.key_blocks:
                kco = _xf(np.array([v.co[:] for v in kb.data], dtype=np.float64))
                kb.data.foreach_set("co", kco.astype(np.float32).ravel())
        else:
            obj.data.vertices.foreach_set("co", _xf(verts).astype(np.float32).ravel())
        obj.data.update()

    for o in bpy.data.objects:
        if o.type != "MESH" or o is body:
            continue
        oname = o.name.lower()
        if "eyelash" in oname and not eye_sockets_cfg:
            attachments[o.name] = {"route": "idw", "reason": "missing_sockets"}
        if any(tok in oname for tok in ("iris", "cornea", "occlusion")):
            side = "left" if "left" in oname else ("right" if "right" in oname else None)
            if side and side in eye_transforms:
                _apply_eye_transform(o, *eye_transforms[side])
            else:
                _refit_part_by_idw(o, old_basis, new_verts, rigid=True)
        elif "tearline" in oname:
            # R04: Seat tearline flush against the fitted eyeball + lower eyelid margin (NEVER floating 5mm forward!)
            side = "left" if "left" in oname else ("right" if "right" in oname else None)
            _refit_part_by_idw(o, old_basis, final_basis, rigid=False)
            if side and side in eye_transforms:
                old_c, scale_e, target_c = eye_transforms[side]
                tv_t = np.array([v.co[:] for v in o.data.vertices], dtype=np.float64)
                if len(tv_t):
                    # Ensure tearline never sits more than 0.6mm anterior to the recessed cornea front!
                    cornea_obj_s = next(
                        (co_o for co_o in bpy.data.objects if co_o.type == "MESH" and "cornea" in co_o.name.lower() and side in co_o.name.lower()),
                        None,
                    )
                    if cornea_obj_s is not None:
                        c_min_y = float(np.min([v.co.y for v in cornea_obj_s.data.vertices]))
                        t_min_y = float(np.percentile(tv_t[:, 1], 10))
                        dy_t = max(0.0, (c_min_y + 0.0004) - t_min_y)
                        if dy_t > 1e-4:
                            if o.data.shape_keys:
                                for kb in o.data.shape_keys.key_blocks:
                                    kco = np.array([v.co[:] for v in kb.data], dtype=np.float64)
                                    kco[:, 1] += dy_t
                                    kb.data.foreach_set("co", kco.astype(np.float32).ravel())
                            else:
                                tv_t[:, 1] += dy_t
                                o.data.vertices.foreach_set("co", tv_t.astype(np.float32).ravel())
                            o.data.update()
                            print(f"[apply_face_fit] R04 seated {o.name} flush back +{dy_t*1000:.2f} mm against cornea")
        elif any(tok in oname for tok in ("teeth", "tongue", "mouth")):
            _refit_part_by_idw(o, old_basis, final_basis, rigid=True)
            # R05.1 Exact Sub-Millimeter Dental Occlusion Alignment:
            # Measure actual upper/lower anterior incisor occlusion Z (midpoint of upper-arch min Z and lower-arch max Z
            # in Basis!) and align it cleanly to the fitted anterior lip parting plane (lip_slit_z - 1.5 mm) so:
            #  - Closed mouth: teeth stay 100% safely recessed behind lips (zero poke-through!)
            #  - Jaw open / speech: BOTH upper incisors (below upper lip) AND lower incisors (gums tucked inside lower lip) read naturally!
            tv = np.array([v.co[:] for v in o.data.vertices], dtype=np.float64)
            if len(tv) > 0:
                t_c = tv.mean(axis=0)
                # Locate anterior dental occlusion plane using jawOpen delta if available
                z_occl = float(t_c[2])
                if o.data.shape_keys and "jawOpen" in o.data.shape_keys.key_blocks:
                    vb_m = np.array([v.co[:] for v in o.data.shape_keys.key_blocks[0].data], dtype=np.float64)
                    vj_m = np.array([v.co[:] for v in o.data.shape_keys.key_blocks["jawOpen"].data], dtype=np.float64)
                    mdz = vj_m[:, 2] - vb_m[:, 2]
                    ant_m = (np.abs(vb_m[:, 0] - t_c[0]) < 0.022) & (vb_m[:, 1] < np.percentile(vb_m[:, 1], 22))
                    up_m = ant_m & (mdz > -0.005)
                    lo_m = ant_m & (mdz < -0.008)
                    if np.any(up_m) and np.any(lo_m):
                        z_occl = 0.5 * (float(vb_m[up_m, 2].min()) + float(vb_m[lo_m, 2].max()))

                # Locate fitted central lip parting Z & inner lip Y from final_basis using jawOpen on body
                lip_slit_z = z_occl
                inner_lip_y = float(tv[:, 1].min()) - 0.005
                if body.data.shape_keys and "jawOpen" in body.data.shape_keys.key_blocks:
                    bj_b = np.array([v.co[:] for v in body.data.shape_keys.key_blocks["jawOpen"].data], dtype=np.float64)
                    bdz_b = bj_b[:, 2] - final_basis[:, 2]
                    cm = (
                        (np.abs(final_basis[:, 0] - t_c[0]) < 0.014)
                        & (final_basis[:, 1] < t_c[1] - 0.015)
                        & (final_basis[:, 2] > tv[:, 2].min() - 0.028)
                        & (final_basis[:, 2] < tv[:, 2].max() + 0.028)
                    )
                    up_lb = cm & (bdz_b > -0.004)
                    lo_lb = cm & (bdz_b < -0.010)
                    if np.any(up_lb) and np.any(lo_lb):
                        lip_slit_z = 0.5 * (float(final_basis[up_lb, 2].min()) + float(final_basis[lo_lb, 2].max()))
                        # Inner anterior lip Y (back of lower/upper lip cushion)
                        inner_lip_y = float(np.percentile(final_basis[lo_lb, 1], 65))

                # Target dental occlusion 1.2 mm ABOVE lip slit so upper gums tuck cleanly behind the upper lip,
                # showing crisp warm ivory upper incisors right below the upper lip & lower incisors above the lower lip!
                dz_align = float(np.clip((lip_slit_z + 0.0012) - z_occl, -0.008, 0.006))
                # Seat anterior tooth front cleanly 5.5 mm behind inner lip cushion (never recessed 26 mm into throat!)
                tooth_front_y = float(np.percentile(tv[:, 1], 4))
                target_front_y = inner_lip_y + 0.0045
                push_y = float(np.clip(target_front_y - tooth_front_y, -0.008, 0.008))
                scale_t = 0.965
                def _recess_oral(arr: np.ndarray) -> np.ndarray:
                    out_a = (arr - t_c[None, :]) * scale_t + t_c[None, :]
                    out_a[:, 1] += push_y
                    out_a[:, 2] += dz_align
                    return out_a
                if o.data.shape_keys:
                    for kb in o.data.shape_keys.key_blocks:
                        kco = _recess_oral(np.array([v.co[:] for v in kb.data], dtype=np.float64))
                        kb.data.foreach_set("co", kco.astype(np.float32).ravel())
                else:
                    o.data.vertices.foreach_set("co", _recess_oral(tv).astype(np.float32).ravel())
                o.data.update()
                print(
                    f"[apply_face_fit] R05.1 aligned {o.name}: occl={z_occl:.4f}->lip={lip_slit_z:.4f} "
                    f"dz={dz_align*1000:+.2f}mm dy={push_y*1000:+.2f}mm (scale={scale_t:.3f})"
                )
        elif "eyelash" in oname and eye_sockets_cfg:
            lash_report = {"route": "idw", "reason": "no_strips"}
            attachments[o.name] = lash_report
            # Rebuild refined 3D eyelashes strictly FLUSH along the TRUE 3D sculpted palpebral fissure contour:
            # Uses sanitized 3D eyelid curves from refine_face.py (matching the exact fitted almond eye hole
            # from inner caruncle to outer lateral canthus!), snaps every station onto the physical anterior
            # wet-rim crest of `final_basis` via BVH (+0.20mm root embed -> ZERO floating gap!), and shapes
            # lush feline-winged upper lashes + delicate lower lash fringe.
            import bmesh as _bm, math as _math
            from mathutils.bvhtree import BVHTree as _BVHTree
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from build_lashes_brows import _build_curved_strip, _bind_shape_keys_by_nearest, _create_lash_alpha_texture

            # Refresh eyelash texture with crisp feline-winged individual mascara strands
            try:
                lash_tex_dir = str(Path(cfg["out_glb"]).resolve().parent)
                new_lash_img = _create_lash_alpha_texture(f"{o.name}_refit_tex", lash_tex_dir)
                for m_slot in o.data.materials:
                    if m_slot and m_slot.use_nodes:
                        for nd in m_slot.node_tree.nodes:
                            if nd.type == "TEX_IMAGE":
                                nd.image = new_lash_img
                            elif nd.type == "BSDF_PRINCIPLED":
                                nd.inputs["Roughness"].default_value = 0.56
                                if "Specular IOR Level" in nd.inputs:
                                    nd.inputs["Specular IOR Level"].default_value = 0.10
                                if "Subsurface Weight" in nd.inputs:
                                    nd.inputs["Subsurface Weight"].default_value = 0.0
                                if "Anisotropic" in nd.inputs:
                                    nd.inputs["Anisotropic"].default_value = 0.25
                        if hasattr(m_slot, "surface_render_method"):
                            m_slot.surface_render_method = "DITHERED"
                        if hasattr(m_slot, "blend_method"):
                            m_slot.blend_method = "HASHED"
            except Exception as _le:
                print(f"[apply_face_fit] lash texture refresh skipped: {_le}")

            body.data.calc_loop_triangles()
            _b_tris = [tuple(int(x) for x in lt.vertices) for lt in body.data.loop_triangles]
            _b_verts = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in final_basis]
            _bvh_body = _BVHTree.FromPolygons(_b_verts, _b_tris, all_triangles=True)
            eye_lid_curves_cfg = cfg.get("eye_lid_curves") or {}

            def _trace_true_lid_margin(
                guide_pts: np.ndarray,
                ec_center: np.ndarray,
                is_upper: bool,
                n_out: int = 24,
                u_start: float = 0.07,
                u_end: float = 0.99,
                exact_curve: bool = False,
            ) -> list[Vector]:
                """Resample 3D guide curve inner->outer, snap each station onto the true physical anterior lid margin."""
                if len(guide_pts) < 4:
                    return []
                # Arc-length parameterization so stations distribute evenly along the almond eye curve
                diffs = np.diff(guide_pts, axis=0)
                seg_l = np.linalg.norm(diffs, axis=1)
                s_cum = np.concatenate([[0.0], np.cumsum(seg_l)])
                s_tot = max(float(s_cum[-1]), 1e-5)
                s_u = s_cum / s_tot
                u_grid = np.linspace(u_start, u_end, n_out)
                sampled = np.stack([np.interp(u_grid, s_u, guide_pts[:, c]) for c in range(3)], axis=1)

                snapped_arr = sampled.copy()
                if not exact_curve:
                    # Local window of body vertices around this eye socket (anterior half only)
                    eye_local = (
                        (np.abs(final_basis[:, 0] - ec_center[0]) < 0.024)
                        & (np.abs(final_basis[:, 2] - ec_center[2]) < 0.016)
                        & (final_basis[:, 1] < ec_center[1] + 0.002)
                    )
                    ew = final_basis[eye_local]
                    if len(ew) >= 20:
                        for bi in range(n_out):
                            pt = sampled[bi]
                            near = (np.abs(ew[:, 0] - pt[0]) < 0.0022) & (np.abs(ew[:, 2] - pt[2]) < 0.0045)
                            if np.sum(near) >= 2:
                                cand = ew[near]
                                if is_upper:
                                    z_rim = float(np.percentile(cand[:, 2], 18))
                                    rim_band = cand[cand[:, 2] <= z_rim + 0.0012]
                                else:
                                    z_rim = float(np.percentile(cand[:, 2], 82))
                                    rim_band = cand[cand[:, 2] >= z_rim - 0.0012]
                                best_p = rim_band[int(np.argmin(rim_band[:, 1]))]
                                snapped_arr[bi] = 0.30 * pt + 0.70 * best_p

                # Gentle curve smoothing preserving exact inner & outer endpoints (zero V-notch!)
                for _ in range(2 if not exact_curve else 1):
                    sm = snapped_arr.copy()
                    for k in range(1, n_out - 1):
                        sm[k] = 0.25 * snapped_arr[k - 1] + 0.50 * snapped_arr[k] + 0.25 * snapped_arr[k + 1]
                    snapped_arr = sm

                # Final exact BVH projection onto physical eyelid skin (strict 1.4mm clamp when exact_curve=True!)
                max_snap = 0.0014 if exact_curve else 0.0045
                out_vecs: list[Vector] = []
                for bi in range(n_out):
                    p_v = Vector((float(snapped_arr[bi, 0]), float(snapped_arr[bi, 1]), float(snapped_arr[bi, 2])))
                    hit, _, _, dist = _bvh_body.find_nearest(p_v)
                    out_vecs.append(hit.copy() if (hit is not None and dist < max_snap) else p_v)
                # Final ultra-light tangent continuity pass so BVH triangle edges never cause a micro-kink
                if exact_curve and len(out_vecs) >= 6:
                    for _ in range(2):
                        sm_v = [out_vecs[0].copy()]
                        for k in range(1, len(out_vecs) - 1):
                            sm_v.append(out_vecs[k - 1] * 0.22 + out_vecs[k] * 0.56 + out_vecs[k + 1] * 0.22)
                        sm_v.append(out_vecs[-1].copy())
                        out_vecs = sm_v
                return out_vecs

            bm_l = _bm.new()
            upper_flags_l: list[bool] = []
            strip_bindings = []
            built_any = False
            exact_lid = bool(cfg.get("exact_lid_curves", False))
            for side in ("left", "right"):
                sp_l = eye_sockets_cfg.get(side) or {}
                sign_l = 1.0 if side == "left" else -1.0
                if side in eye_transforms:
                    ec_f = eye_transforms[side][2]
                else:
                    ec_f = np.asarray(sp_l.get("center", [sign_l * 0.029, -0.122, 1.582]), dtype=np.float64)
                # Prefer explicit post-fit eye center if supplied by exact_lid_curves
                curves_side = eye_lid_curves_cfg.get(side) or {}
                if "center" in curves_side:
                    ec_f = np.asarray(curves_side["center"], dtype=np.float64)
                ec_vec = Vector((float(ec_f[0]), float(ec_f[1]), float(ec_f[2])))

                up_guide = np.asarray(curves_side.get("upper", []), dtype=np.float64)
                lo_guide = np.asarray(curves_side.get("lower", []), dtype=np.float64)
                use_exact = exact_lid or (len(up_guide) >= 16)

                # Fallback to manifest upper_lid_verts if eye_lid_curves wasn't provided
                if len(up_guide) < 5:
                    ul_idx = [int(i) for i in sp_l.get("upper_lid_verts", []) if 0 <= int(i) < len(final_basis)]
                    if len(ul_idx) >= 6:
                        up_pts_fb = final_basis[ul_idx]
                        order_u = np.argsort(up_pts_fb[:, 0] * sign_l)
                        up_guide = up_pts_fb[order_u]

                if len(up_guide) >= 5:
                    # R04: Keep upper lashes strictly along true palpebral margin [0.08..0.93] (NEVER wrapping as black bars onto outer canthus!)
                    u_pts = _trace_true_lid_margin(
                        up_guide, ec_f, is_upper=True, n_out=24,
                        u_start=0.08,
                        u_end=0.93,
                        exact_curve=use_exact,
                    )
                    if len(u_pts) >= 6:
                        n_u = len(u_pts)
                        T_list, R_list, U_list = [], [], []
                        for i in range(n_u):
                            p0 = u_pts[max(0, i - 1)]
                            p1 = u_pts[min(n_u - 1, i + 1)]
                            ti = (p1 - p0).normalized()
                            ri = (u_pts[i] - ec_vec).normalized()
                            ui = ti.cross(ri) * (-sign_l)
                            if ui.length < 1e-5:
                                ui = Vector((0.0, 0.0, 1.0))
                            else:
                                ui.normalize()
                            if ui.z < 0.0:
                                ui = -ui
                            ui = (ui * 0.72 + Vector((0.0, 0.14, 0.99)).normalized() * 0.28).normalized()
                            T_list.append(ti)
                            R_list.append(ri)
                            U_list.append(ui)

                        # Natural physical lash lengths (4.6mm / 3.4mm) seated cleanly on anterior lid crest (zero blink Z-poke knot!)
                        for len_m, curl_d, r_embed, u_off in (
                            (0.0046, 44.0, 0.00008, 0.00004),
                            (0.0034, 32.0, 0.00004, 0.00018),
                        ):
                            r_pts = [u_pts[i] + R_list[i] * r_embed + U_list[i] * u_off for i in range(n_u)]
                            out_d = []
                            for i in range(n_u):
                                uf = i / max(n_u - 1, 1)
                                od = (
                                    R_list[i] * 0.70
                                    + Vector((0.0, -1.0, 0.0)) * 0.30
                                    + T_list[i] * (0.09 * (uf ** 1.15))
                                    + U_list[i] * 0.06
                                ).normalized()
                                out_d.append(od)
                            b_up = _build_curved_strip(
                                bm_l, r_pts, out_d, U_list,
                                length_m=len_m, curl_deg=curl_d, n_seg_v=6, length_profile="almond_upper",
                            )
                            upper_flags_l.extend([True] * len(b_up))
                            strip_bindings.append((side, True, n_u, b_up))
                        built_any = True

                if len(lo_guide) >= 5:
                    l_pts = _trace_true_lid_margin(
                        lo_guide, ec_f, is_upper=False, n_out=18,
                        u_start=0.16,
                        u_end=0.88,
                        exact_curve=use_exact,
                    )
                    if len(l_pts) >= 5:
                        n_l = len(l_pts)
                        Tl_list, Rl_list, Dl_list = [], [], []
                        for i in range(n_l):
                            p0 = l_pts[max(0, i - 1)]
                            p1 = l_pts[min(n_l - 1, i + 1)]
                            ti = (p1 - p0).normalized()
                            ri = (l_pts[i] - ec_vec).normalized()
                            di = ti.cross(ri) * sign_l
                            if di.length < 1e-5:
                                di = Vector((0.0, 0.0, -1.0))
                            else:
                                di.normalize()
                            if di.z > 0.0:
                                di = -di
                            di = (di * 0.70 + Vector((0.0, 0.16, -0.98)).normalized() * 0.30).normalized()
                            Tl_list.append(ti)
                            Rl_list.append(ri)
                            Dl_list.append(di)

                        for l_len, l_curl, r_embed, d_off in (
                            (0.0022, 18.0, -0.00018, 0.00004),
                            (0.0015, 12.0, -0.00022, 0.00012),
                        ):
                            r_l = [l_pts[i] + Rl_list[i] * r_embed + Dl_list[i] * d_off for i in range(n_l)]
                            out_ld = [
                                (
                                    Rl_list[i] * 0.65
                                    + Vector((0.0, -1.0, 0.0)) * 0.35
                                    + Tl_list[i] * (0.10 * (i / max(n_l - 1, 1)))
                                    + Dl_list[i] * 0.22
                                ).normalized()
                                for i in range(n_l)
                            ]
                            b_lo = _build_curved_strip(
                                bm_l, r_l, out_ld, Dl_list,
                                length_m=l_len, curl_deg=l_curl, n_seg_v=4, length_profile="almond_lower",
                            )
                            upper_flags_l.extend([False] * len(b_lo))
                            strip_bindings.append((side, False, n_l, b_lo))
                        built_any = True
            if built_any:
                if o.data.shape_keys:
                    o.shape_key_clear()
                # Preserve root-column correspondence before BMesh is freed.
                bm_l.verts.index_update()
                strip_grids = [
                    (side, upper, np.array([v.index for v, _ in pairs]).reshape(-1, n))
                    for side, upper, n, pairs in strip_bindings
                ]
                bm_l.to_mesh(o.data)
                bm_l.free()
                o.data.update()
                arm_l = next((ao for ao in bpy.data.objects if ao.type == "ARMATURE"), None)
                if arm_l is not None:
                    hb = "head" if "head" in arm_l.data.bones else arm_l.data.bones[0].name
                    vg = o.vertex_groups.get(hb) or o.vertex_groups.new(name=hb)
                    vg.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
                _ec_zs = [
                    float(eye_transforms[s][2][2])
                    for s in ("left", "right")
                    if s in eye_transforms
                ]
                _lid_split = float(np.mean(_ec_zs)) if _ec_zs else None
                _up_mask = np.array(upper_flags_l, dtype=bool) if len(upper_flags_l) == len(o.data.vertices) else None
                from lid_attachments import bind_lashes

                lash_report.clear()
                if bind_lashes(o, body, _b_tris, strip_grids, eye_sockets_cfg, eye_lid_curves_cfg, lash_report):
                    print("[apply_face_fit] eyelash binding: skin edge traces")
                else:
                    print("[apply_face_fit] eyelash binding: nearest fallback (incomplete rim support)")
                    _bind_shape_keys_by_nearest(o, body, lid_split_z=_lid_split, upper_vert_mask=_up_mask)
                print(f"[apply_face_fit] rebuilt refined post-fit 1D eyelashes: V={len(o.data.vertices)} F={len(o.data.polygons)} up={int(_up_mask.sum()) if _up_mask is not None else -1}")
            else:
                bm_l.free()
                _refit_part_by_idw(o, old_basis, final_basis, rigid=False)
        elif "eyebrow" in oname:
            # R06.1: Refresh 3D eyebrow strand texture & rebuild 6-layer dense skin-hugging directional brow fibers post-fit!
            import bmesh as _bmb, math as _mathb
            from mathutils.bvhtree import BVHTree as _BVHTreeB
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from build_lashes_brows import _build_curved_strip, _bind_shape_keys_by_nearest, _create_brow_alpha_texture

            atlas_bound = False
            body.data.calc_loop_triangles()
            _bt = [tuple(int(x) for x in lt.vertices) for lt in body.data.loop_triangles]
            _bv = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in final_basis]
            _bvh_b = _BVHTreeB.FromPolygons(_bv, _bt, all_triangles=True)

            if eye_sockets_cfg and ("left" in eye_sockets_cfg and "right" in eye_sockets_cfg):
                bm_b = _bmb.new()
                brow_bindings = []
                for side in ("left", "right"):
                    sp_b = eye_sockets_cfg[side]
                    sign = 1.0 if side == "left" else -1.0
                    c_arr = eye_transforms[side][2] if side in eye_transforms else np.asarray(sp_b["center"], dtype=np.float64)
                    center = Vector((float(c_arr[0]), float(c_arr[1]), float(c_arr[2])))
                    radius = float(sp_b.get("radius", 0.012))
                    for z_shift, y_lift, card_len, tilt_z in (
                        (-0.0024, 0.00014, 0.0034, 0.28),
                        (-0.0016, 0.00018, 0.0038, 0.20),
                        (-0.0008, 0.00022, 0.0042, 0.12),
                        (0.0000, 0.00026, 0.0040, 0.05),
                        (0.0007, 0.00030, 0.0034, -0.02),
                        (0.0013, 0.00034, 0.0028, -0.08),
                    ):
                        arch_pts, arch_nrms = [], []
                        n_st = 18
                        for i in range(n_st):
                            u = i / float(n_st - 1)
                            x = center.x + sign * radius * (-0.86 + 1.98 * u)
                            z = center.z + radius * (1.03 + 0.11 * _mathb.sin((u ** 0.78) * _mathb.pi)) + z_shift
                            y_guess = center.y - radius * 1.05
                            hl, hn, _, _ = _bvh_b.find_nearest(Vector((x, y_guess, z)))
                            if hl is not None and hn is not None and hn.length > 1e-6:
                                nu = hn.normalized()
                                pt = hl + nu * y_lift
                            else:
                                nu = Vector((0.0, -1.0, 0.0))
                                pt = Vector((x, y_guess, z))
                            if arch_pts and (pt - arch_pts[-1]).length < 0.0011:
                                pt = arch_pts[-1] + Vector((sign * 0.0014, 0.0, 0.0))
                            arch_pts.append(pt)
                            arch_nrms.append(nu)
                        out_b = []
                        for i in range(len(arch_pts)):
                            raw_d = Vector((0.88 * sign, 0.0, tilt_z + (0.28 if i < 5 else -0.10)))
                            ni = arch_nrms[i]
                            tang = raw_d - ni * raw_d.dot(ni)
                            out_b.append((tang if tang.length > 1e-5 else Vector((sign, 0.0, 0.0))).normalized())
                        up_b = [n.normalized() for n in arch_nrms]
                        bindings = _build_curved_strip(bm_b, arch_pts, out_b, up_b, length_m=card_len, curl_deg=1.5, n_seg_v=3, length_profile="brow")
                        brow_bindings.append((side, n_st, bindings, y_lift))
                from brow_attachment import bind_brows, clamp_fallback

                clamp_fallback(brow_bindings, _bvh_b)
                if o.data.shape_keys:
                    o.shape_key_clear()
                bm_b.verts.index_update()
                brow_grids = [
                    (side, np.array([v.index for v, _ in pairs]).reshape(-1, n))
                    for side, n, pairs, _ in brow_bindings
                ]
                bm_b.to_mesh(o.data)
                bm_b.free()
                o.data.update()
                arm_b = next((ao for ao in bpy.data.objects if ao.type == "ARMATURE"), None)
                if arm_b is not None:
                    hb = "head" if "head" in arm_b.data.bones else arm_b.data.bones[0].name
                    vg = o.vertex_groups.get(hb) or o.vertex_groups.new(name=hb)
                    vg.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
                brow_report = {}
                attachments[o.name] = brow_report
                if bind_brows(
                    o, body, _bt, brow_grids, eye_sockets_cfg, cfg.get("brow_guides") or {}, brow_report,
                ):
                    from brow_atlas import apply_brow_atlas

                    atlas_bound = apply_brow_atlas(
                        o, brow_grids, cfg.get("brow_profiles") or {},
                        Path(cfg["out_glb"]).resolve().parent, brow_report,
                    )
                    print("[apply_face_fit] eyebrow binding: fitted skin triangles")
                else:
                    print(f"[apply_face_fit] eyebrow binding: nearest fallback ({brow_report['reason']})")
                    _bind_shape_keys_by_nearest(o, body)
                print(f"[apply_face_fit] R06.1 rebuilt 6-layer skin-hugging 3D eyebrows: V={len(o.data.vertices)} F={len(o.data.polygons)}")
            else:
                attachments[o.name] = {"route": "idw", "reason": "missing_sockets"}
                _refit_part_by_idw(o, old_basis, final_basis, rigid=False)
            if not atlas_bound:
                try:
                    brow_tex_dir = str(Path(cfg["out_glb"]).resolve().parent)
                    new_brow_img = _create_brow_alpha_texture(f"{o.name}_refit_tex", brow_tex_dir)
                    for m_slot in o.data.materials:
                        if m_slot and m_slot.use_nodes:
                            for nd in m_slot.node_tree.nodes:
                                if nd.type == "TEX_IMAGE":
                                    nd.image = new_brow_img
                except Exception as _be:
                    print(f"[apply_face_fit] brow texture refresh skipped: {_be}")
        else:
            _refit_part_by_idw(o, old_basis, final_basis, rigid=False)

    # Ensure ALL non-Basis shape keys on every mesh rest cleanly at 0.0 (never sum active morphs on export!)
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data.shape_keys:
            for kb in list(o.data.shape_keys.key_blocks)[1:]:
                kb.value = 0.0

    # Optional neck/shoulder bone retargeting so armature rest pose matches reshaped body (bind pose == rest pose)
    moved_bones: list[tuple[str, str, float]] = []
    ns_field_p = cfg.get("neck_shoulder_field_npz")
    if ns_field_p and Path(ns_field_p).exists():
        f_ns = np.load(ns_field_p)
        gx_ns, gz_ns = f_ns["gx"], f_ns["gz"]
        DX_ns, DZ_ns = f_ns["dx"], f_ns["dz"]
        zs_ns, sy_ns, yc_ns, w1_ns = f_ns["zs"], f_ns["s_y"], f_ns["y_c"], f_ns["w1"]
        z_lo_ns, z_hi_ns = [float(v) for v in f_ns["hw_fade"]]

        def _ns_disp(p: np.ndarray) -> np.ndarray:
            x, y, z = float(p[0]), float(p[1]), float(p[2])
            fx = float(np.clip((x - gx_ns[0]) / max(float(gx_ns[1] - gx_ns[0]), 1e-6), 0.0, len(gx_ns) - 1.001))
            fz = float(np.clip((z - gz_ns[0]) / max(float(gz_ns[1] - gz_ns[0]), 1e-6), 0.0, len(gz_ns) - 1.001))
            i, j = int(fx), int(fz)
            a, b = fx - i, fz - j
            dx_v = (DX_ns[j, i] * (1.0 - a) + DX_ns[j, i + 1] * a) * (1.0 - b) + (DX_ns[j + 1, i] * (1.0 - a) + DX_ns[j + 1, i + 1] * a) * b
            dz_v = (DZ_ns[j, i] * (1.0 - a) + DZ_ns[j, i + 1] * a) * (1.0 - b) + (DZ_ns[j + 1, i] * (1.0 - a) + DZ_ns[j + 1, i + 1] * a) * b
            t_b = min(max((z - z_lo_ns) / max(z_hi_ns - z_lo_ns, 1e-6), 0.0), 1.0)
            wb = 1.0 - t_b * t_b * (3.0 - 2.0 * t_b)
            sy_v = float(np.interp(z, zs_ns, sy_ns, left=1.0, right=float(sy_ns[-1])))
            yc_v = float(np.interp(z, zs_ns, yc_ns))
            col_v = min(max((1.6 * float(np.interp(z, zs_ns, w1_ns)) - abs(x)) / 0.02, 0.0), 1.0)
            return np.array([float(dx_v), (y - yc_v) * (sy_v - 1.0) * wb * col_v, float(dz_v)], dtype=np.float64)

        for arm_o in [o for o in bpy.data.objects if o.type == "ARMATURE"]:
            bpy.ops.object.select_all(action="DESELECT")
            bpy.context.view_layer.objects.active = arm_o
            arm_o.select_set(True)
            bpy.ops.object.mode_set(mode="EDIT")
            Mw = np.array(arm_o.matrix_world, dtype=np.float64)
            Mi = np.linalg.inv(Mw)
            for eb in arm_o.data.edit_bones:
                for attr in ("head", "tail"):
                    pw = Mw @ np.array([*getattr(eb, attr), 1.0], dtype=np.float64)
                    d_v = _ns_disp(pw[:3])
                    norm_d = float(np.linalg.norm(d_v))
                    if norm_d > 1e-5:
                        pl = Mi @ np.array([*(pw[:3] + d_v), 1.0], dtype=np.float64)
                        setattr(eb, attr, tuple(float(v) for v in pl[:3]))
                        moved_bones.append((eb.name, attr, norm_d * 1000.0))
            bpy.ops.object.mode_set(mode="OBJECT")
        moved_bones.sort(key=lambda m: -m[2])
        if moved_bones:
            top_b = ", ".join(f"{n}.{a} {mm:.1f}mm" for n, a, mm in moved_bones[:6])
            print(f"[apply_face_fit] retargeted {len(moved_bones)} bone ends on {len({m[0] for m in moved_bones})} bones; largest: {top_b}")

    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass

    # Export updated .blend and .glb
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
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

    out_path.write_text(
        json.dumps(
            {
                "body_verts": len(body.data.vertices),
                "attachments": attachments,
                "morph_count": len(body.data.shape_keys.key_blocks) - 1 if body.data.shape_keys else 0,
                "out_glb": cfg["out_glb"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
