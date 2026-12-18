"""Bake an arms-down rest pose into a character blend (rest pose = reference pose = bind pose).
The source body is an A-pose (upper arms ~43 deg from vertical, forearms bent forward); the reference photographs show a relaxed standing pose with
the arms hanging ~10 deg from vertical. This rotates the upper-arm / forearm / hand chains in the armature, bakes the deformed mesh into every
mesh skinned to the armature (all shape keys keep their deltas), and applies the pose as the new armature rest pose, so skin weights, morph targets
and the bind pose stay consistent.
Usage: blender -b in.blend --python blender/pose_arms.py -- out.blend [out.glb] [--arm-deg 10] [--fore-deg 4]"""
import os, sys, math
import bpy
from mathutils import Vector, Quaternion

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if argv and argv[0].endswith(".json"):        # pipeline mode (run_blender_script): cfg json + result json
    import json
    cfg = json.load(open(argv[0])); res_path = argv[1]
    out_blend = cfg["out_blend"]; out_glb = cfg.get("out_glb"); NPZ = cfg.get("npz_path"); ARM = math.radians(cfg.get("arm_deg", 10)); FORE = math.radians(cfg.get("fore_deg", 4)); STANCE = cfg.get("stance_m", None)
    if cfg.get("in_blend"): bpy.ops.wm.open_mainfile(filepath=cfg["in_blend"])
else:
    res_path = None
    pos = [a for a in argv if not a.startswith("--")]
    opt = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
    out_blend = pos[0]; out_glb = pos[1] if len(pos) > 1 else None
    ARM = math.radians(float(opt.get("--arm-deg", 10))); FORE = math.radians(float(opt.get("--fore-deg", 4))); STANCE = float(opt["--stance-m"]) if "--stance-m" in opt else None


def pose_arms(arm_obj):
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    pbs = arm_obj.pose.bones
    mw = arm_obj.matrix_world
    for side, sx in (("l", 1.0), ("r", -1.0)):
        chain = [(f"upperarm_{side}", ARM), (f"lowerarm_{side}", FORE)]
        for name, ang in chain:
            pb = pbs.get(name)
            if pb is None: continue
            bpy.context.view_layer.update()
            head = mw @ pb.head; tail = mw @ pb.tail; cur = (tail - head).normalized()
            tgt = Vector((sx * math.sin(ang), -0.02, -math.cos(ang))).normalized()      # hang down, tiny bit forward, ang outward of the body
            rot = cur.rotation_difference(tgt)                                          # world-space rotation taking the current bone direction onto the target
            m = pb.matrix.copy(); loc = m.to_translation()
            R = rot.to_matrix().to_4x4()
            # rotate about the bone head in armature space
            mwi = mw.inverted()
            Rl = (mwi @ R @ mw).to_3x3().to_4x4()
            m3 = Rl.to_3x3() @ m.to_3x3(); m4 = m3.to_4x4(); m4.translation = loc
            pb.matrix = m4
        bpy.context.view_layer.update()
        h = pbs.get(f"hand_{side}")
        if h is not None:     # keep the hand in line with the forearm (it inherits the rotation; just straighten any residual forward cant)
            head = mw @ h.head; tail = mw @ h.tail; cur = (tail - head).normalized(); tgt = Vector((sx * math.sin(FORE), -0.05, -math.cos(FORE))).normalized()
            rot = cur.rotation_difference(tgt); m = h.matrix.copy(); loc = m.to_translation()
            m4 = ((mw.inverted() @ rot.to_matrix().to_4x4() @ mw).to_3x3() @ m.to_3x3()).to_4x4(); m4.translation = loc; h.matrix = m4
            bpy.context.view_layer.update()


def _min_z(arm_obj):
    dg = bpy.context.evaluated_depsgraph_get(); dg.update(); z = 1e9
    for o in bpy.data.objects:
        if o.type != "MESH" or not any(m.type == "ARMATURE" and m.object == arm_obj for m in o.modifiers): continue
        me = o.evaluated_get(dg).to_mesh(); z = min(z, min((o.matrix_world @ v.co).z for v in me.vertices)); o.evaluated_get(dg).to_mesh_clear()
    return z


def pose_legs(arm_obj, stance):
    """Bring the feet together to the photographed stance (ankle-to-ankle distance `stance`, metres): thigh and calf are aimed from the hip at the target ankle,
    the foot keeps its world orientation (flat on the floor), and the whole body is lifted so the soles stay on z = 0."""
    bpy.context.view_layer.objects.active = arm_obj; bpy.ops.object.mode_set(mode="POSE"); pbs = arm_obj.pose.bones; mw = arm_obj.matrix_world; mwi = mw.inverted()
    bpy.context.view_layer.update(); z0 = _min_z(arm_obj)
    for side, sx in (("l", 1.0), ("r", -1.0)):
        th, ca, ft = pbs.get(f"thigh_{side}"), pbs.get(f"calf_{side}"), pbs.get(f"foot_{side}")
        if th is None or ca is None or ft is None: continue
        foot_rot = (mw @ ft.matrix).to_3x3().copy(); hip = mw @ th.head; ankle = mw @ ft.head
        tgt_ank = Vector((sx * stance / 2.0, ankle.y, ankle.z)); tgt = (tgt_ank - hip).normalized()
        for pb in (th, ca):
            bpy.context.view_layer.update(); head = mw @ pb.head; tail = mw @ pb.tail; cur = (tail - head).normalized(); rot = cur.rotation_difference(tgt)
            m = pb.matrix.copy(); loc = m.to_translation(); Rl = (mwi @ rot.to_matrix().to_4x4() @ mw).to_3x3(); m4 = (Rl @ m.to_3x3()).to_4x4(); m4.translation = loc; pb.matrix = m4
        bpy.context.view_layer.update()
        m = ft.matrix.copy(); loc = m.to_translation(); m4 = (mwi.to_3x3() @ foot_rot).to_4x4(); m4.translation = loc; ft.matrix = m4      # foot back to its original world orientation
    bpy.context.view_layer.update(); dz = z0 - _min_z(arm_obj)
    root = next((b for b in pbs if b.parent is None), None)
    if root is not None and abs(dz) > 1e-5:
        m = root.matrix.copy(); m.translation = m.translation + (mwi.to_3x3() @ Vector((0, 0, dz))); root.matrix = m; bpy.context.view_layer.update()
    print(f"pose_legs: stance {stance:.3f} m, lifted by {dz*1000:.1f} mm")


def NPZ_OBJ_HINT():
    # the body mesh is the skinned mesh carrying the 67 morph targets (the largest shape-key set)
    best = max((o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys), key=lambda o: len(o.data.shape_keys.key_blocks), default=None)
    return best.name if best else None


def bake(arm_obj):
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    for o in bpy.data.objects:
        if o.type != "MESH" or not any(m.type == "ARMATURE" and m.object == arm_obj for m in o.modifiers): continue
        ev = o.evaluated_get(dg); me = ev.to_mesh()
        new = [v.co.copy() for v in me.vertices]
        if len(new) != len(o.data.vertices): ev.to_mesh_clear(); continue
        sk = o.data.shape_keys
        old = [v.co.copy() for v in (sk.key_blocks[0].data if sk else o.data.vertices)]
        d = [n - c for n, c in zip(new, old)]
        if NPZ and o.name == NPZ_OBJ_HINT():      # keep the sidecar vertex arrays (base_hd_head.npz) consistent with the baked blend
            import numpy as np
            z = dict(np.load(NPZ)); dv = np.array([[x for x in v] for v in d], dtype=np.float32)
            if z["verts"].shape == dv.shape:
                z["verts"] = (z["verts"] + dv).astype(z["verts"].dtype); np.savez(NPZ, **z); print("pose_arms: updated", NPZ)
            else: print("pose_arms: npz vertex count mismatch", z["verts"].shape, dv.shape)
        for i, v in enumerate(o.data.vertices): v.co = new[i]
        if sk:
            for kb in sk.key_blocks:
                for i, p in enumerate(kb.data): p.co = p.co + d[i]
        ev.to_mesh_clear()


arm_obj = next(o for o in bpy.data.objects if o.type == "ARMATURE")
pose_arms(arm_obj)
if STANCE: pose_legs(arm_obj, float(STANCE))
bake(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode="POSE"); bpy.ops.pose.select_all(action="SELECT"); bpy.ops.pose.armature_apply(selected=False)
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.wm.save_as_mainfile(filepath=out_blend)
try:
    os.remove(str(out_blend) + "1")
except OSError:
    pass
if out_glb:
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.data.objects:
        if o.type in ("MESH", "ARMATURE"): o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", use_selection=True, export_apply=False, export_skins=True, export_morph=True,
                              export_morph_normal=False, export_animations=False, export_yup=True)
if res_path:
    import json
    json.dump({"ok": True, "out_blend": out_blend, "out_glb": out_glb}, open(res_path, "w"))
print("pose_arms: done")
