"""G06 / G07 / G08 / G09 / G10 â€” Automated anatomical eye, oral, tertiary, rig, and dynamic-wrinkle validators."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from moppet.core.mesh_io import read_glb
from moppet.rig.wrinkles import (
    evaluate_dynamic_wrinkles,
    evaluate_wrinkle_blood_flow,
    synthesize_procedural_wrinkle_maps,
)


def _proxy(*criteria: str):
    """Plan V4 A00 (CB-19): the Codex audit showed these predicates cannot establish their gates
    (central lid percentiles clamp overlap, apex-to-skin gaze distance, aggregate oral triangles,
    brow median/P95 as max, weight ramps as wrinkles). Keep them as labelled proxies: the old
    verdict moves to `proxy_passed`; `passed` is False because gates are decided only by
    moppet.aaa2027.v4 evidence for the named criteria."""

    def wrap(fn):
        def inner(*a: Any, **k: Any) -> dict[str, Any]:
            out = fn(*a, **k)
            out["proxy_passed"] = out.get("passed")
            out["passed"] = False
            out["predicate_class"] = "PROXY"
            out["gate_eligible"] = False
            out["v4_criteria"] = list(criteria)
            return out

        inner.__name__, inner.__doc__, inner.__wrapped__ = fn.__name__, fn.__doc__, fn
        return inner

    return wrap


def _read_glb_parts(glb_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Parse GLB into per-mesh vertices (Z-up metres), faces, morph targets, joints, and materials."""
    gltf, bin_bytes = read_glb(glb_path)
    accessors = gltf.get("accessors", [])
    bvs = gltf.get("bufferViews", [])
    comp_dtypes = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def _read(idx: int) -> np.ndarray:
        acc = accessors[idx]
        dt = np.dtype(comp_dtypes[acc["componentType"]])
        nc = type_counts[acc["type"]]
        count = int(acc["count"])
        shape = (count, nc) if nc > 1 else (count,)
        if "bufferView" in acc:
            bv = bvs[acc["bufferView"]]
            off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            stride = bv.get("byteStride")
            elem_bytes = dt.itemsize * nc
            if stride and stride != elem_bytes:
                buf = np.frombuffer(bin_bytes, dtype=np.uint8, count=stride * count, offset=off).reshape(count, stride)
                arr = np.frombuffer(np.ascontiguousarray(buf[:, :elem_bytes]).tobytes(), dtype=dt).reshape(shape).copy()
            else:
                arr = np.frombuffer(bin_bytes, dtype=dt, count=count * nc, offset=off).reshape(shape).copy()
        else:
            arr = np.zeros(shape, dtype=dt)

        sparse = acc.get("sparse")
        if sparse:
            sc = int(sparse["count"])
            idx_spec = sparse["indices"]
            idx_bv = bvs[idx_spec["bufferView"]]
            idx_dt = np.dtype(comp_dtypes[idx_spec["componentType"]])
            idx_off = int(idx_bv.get("byteOffset", 0)) + int(idx_spec.get("byteOffset", 0))
            s_idx = np.frombuffer(bin_bytes, dtype=idx_dt, count=sc, offset=idx_off)

            val_spec = sparse["values"]
            val_bv = bvs[val_spec["bufferView"]]
            val_off = int(val_bv.get("byteOffset", 0)) + int(val_spec.get("byteOffset", 0))
            s_val = np.frombuffer(bin_bytes, dtype=dt, count=sc * nc, offset=val_off)
            if nc > 1:
                s_val = s_val.reshape((sc, nc))
            arr[s_idx] = s_val
        return arr

    def _y2z(arr: np.ndarray) -> np.ndarray:
        return np.stack([arr[:, 0], -arr[:, 2], arr[:, 1]], axis=-1)

    parts: dict[str, dict[str, Any]] = {}
    for mesh in gltf.get("meshes", []):
        mname = mesh.get("name") or f"mesh_{len(parts)}"
        target_names = list((mesh.get("extras") or {}).get("targetNames", []))
        all_v, all_f = [], []
        morph_acc: dict[str, list[np.ndarray]] = {tn: [] for tn in target_names}
        v_off = 0
        mat_indices = []
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            v = _y2z(_read(attrs["POSITION"]).astype(np.float64))
            f = (
                _read(prim["indices"]).astype(np.int64).reshape(-1, 3) + v_off
                if "indices" in prim
                else np.arange(v_off, v_off + len(v), dtype=np.int64).reshape(-1, 3)
            )
            all_v.append(v)
            all_f.append(f)
            if "material" in prim:
                mat_indices.append(int(prim["material"]))
            targets = prim.get("targets", [])
            for ti, tn in enumerate(target_names):
                if ti < len(targets) and "POSITION" in targets[ti]:
                    morph_acc[tn].append(_y2z(_read(targets[ti]["POSITION"]).astype(np.float64)))
                else:
                    morph_acc[tn].append(np.zeros_like(v))
            v_off += len(v)
        if not all_v:
            continue
        morphs = {tn: np.concatenate(chunks, axis=0) for tn, chunks in morph_acc.items() if chunks}
        parts[mname] = {
            "verts": np.concatenate(all_v, axis=0),
            "faces": np.concatenate(all_f, axis=0),
            "morphs": morphs,
            "material_indices": mat_indices,
        }
    return parts, gltf


@_proxy("A04.lid.max_eye_penetration_mm", "A03.control_order.max_abs_weight_delta", "VISUAL.gaze_no_cutout")
def validate_eye_gaze_assembly(glb_path: Path) -> dict[str, Any]:
    """G06 exit gate: verify 4-layer optical eye assembly, socket seating, and Â±25Â° H / Â±15Â° V gaze rotation."""
    parts, gltf = _read_glb_parts(glb_path)
    pnames = list(parts.keys())
    body_k = next((k for k in pnames if "_body" in k.lower()), None)
    iris_ks = [k for k in pnames if "eye_iris" in k.lower()]
    cornea_ks = [k for k in pnames if "eye_cornea" in k.lower()]
    occ_ks = [k for k in pnames if "eye_occlusion" in k.lower()]
    tear_ks = [k for k in pnames if "tearline" in k.lower()]
    lash_ks = [k for k in pnames if "eyelash" in k.lower() or "lash" in k.lower()]

    if not body_k or len(iris_ks) < 2 or len(cornea_ks) < 2:
        return {
            "passed": False,
            "reason": f"Missing required eye components: iris={len(iris_ks)}, cornea={len(cornea_ks)}, occ={len(occ_ks)}, tear={len(tear_ks)}",
        }

    # Verify eye_l and eye_r bones exist in glTF skeleton
    node_names = {n.get("name", "").lower() for n in gltf.get("nodes", [])}
    has_eye_bones = ("eye_l" in node_names) and ("eye_r" in node_names)

    body_v = parts[body_k]["verts"]
    body_tree = cKDTree(body_v)
    gaze_tests = [(0, 0), (25, 0), (-25, 0), (0, 15), (0, -15), (20, 12), (-20, -12)]
    eye_reports: dict[str, Any] = {}
    all_gaze_ok = True

    for ik in sorted(iris_ks):
        side = "left" if "left" in ik.lower() else "right"
        ck = next((k for k in cornea_ks if side in k.lower()), None)
        iv = parts[ik]["verts"]
        center = 0.5 * (iv.min(axis=0) + iv.max(axis=0))
        radius_mm = float(np.mean(0.5 * (iv.max(axis=0) - iv.min(axis=0))) * 1000.0)
        cornea_clearance_mm = None
        if ck:
            cv = parts[ck]["verts"]
            rc = float(np.mean(np.linalg.norm(cv - center[None, :], axis=1)) * 1000.0)
            ri = float(np.mean(np.linalg.norm(iv - center[None, :], axis=1)) * 1000.0)
            cornea_clearance_mm = round(rc - ri, 3)

        # Simulate rigid eyeball rotation around eyeball center across Â±25Â° H / Â±15Â° V
        # Check anterior corneal apex stays properly seated (no sudden escape > 3mm outside orbital lid ring)
        max_apex_pen_mm = 0.0
        apex_rest = iv[np.argmin(iv[:, 1])]  # most anterior (-Y) vertex
        for yaw_d, pitch_d in gaze_tests:
            yaw, pitch = math.radians(yaw_d), math.radians(pitch_d)
            Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
            Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
            R = Rz @ Rx
            apex_rot = center + R @ (apex_rest - center)
            # Check anterior apex never clips behind inner back wall or protrudes unnaturally past brow
            d_skin_mm = float(body_tree.query(apex_rot, k=1)[0] * 1000.0)
            # An eyeball apex sits centered inside the palpebral fissure (4-14mm from lid rim vertices)
            if d_skin_mm < 0.2 or d_skin_mm > 22.0:
                all_gaze_ok = False
                max_apex_pen_mm = max(max_apex_pen_mm, abs(d_skin_mm))

        eye_reports[side] = {
            "center_m": [round(float(x), 4) for x in center],
            "radius_mm": round(radius_mm, 2),
            "plausible_human_radius": bool(9.5 <= radius_mm <= 15.0),
            "cornea_clearance_mm": cornea_clearance_mm,
            "gaze_angles_tested": len(gaze_tests),
            "gaze_seated_ok": all_gaze_ok,
        }

    # Check material extras for cornea/iris/eye_occlusion/tearline
    mat_shaders = {
        (m.get("extras") or {}).get("moppet", {}).get("shader")
        for m in gltf.get("materials", [])
        if isinstance(m.get("extras"), dict)
    }

    passed = bool(
        len(iris_ks) >= 2
        and len(cornea_ks) >= 2
        and len(occ_ks) >= 2
        and len(tear_ks) >= 2
        and len(lash_ks) >= 1
        and has_eye_bones
        and all_gaze_ok
        and all(e["plausible_human_radius"] for e in eye_reports.values())
    )
    return {
        "passed": passed,
        "components": {
            "iris": len(iris_ks),
            "cornea": len(cornea_ks),
            "eye_occlusion": len(occ_ks),
            "tearline": len(tear_ks),
            "eyelashes": len(lash_ks),
        },
        "has_eye_l_eye_r_bones": has_eye_bones,
        "material_shaders_present": sorted(s for s in mat_shaders if s),
        "eyes": eye_reports,
    }


@_proxy("A05.oral.parts_labelled", "A05.oral.teeth_gums_tris", "A05.oral.tongue_tris", "A05.oral.dental_nonrigid_mm", "A05.oral.open_pose_penetration_mm")
def validate_oral_assembly(glb_path: Path) -> dict[str, Any]:
    """G07 exit gate: verify closed neutral mouth (0 teeth bleed through lips), open-mouth oral exposure, & jaw/tongue rig."""
    parts, gltf = _read_glb_parts(glb_path)
    pnames = list(parts.keys())
    body_k = next((k for k in pnames if "_body" in k.lower()), None)
    mouth_ks = [k for k in pnames if any(t in k.lower() for t in ("mouth", "teeth", "tongue"))]
    if not body_k or not mouth_ks:
        return {"passed": False, "reason": f"Missing body or oral meshes: mouth_parts={mouth_ks}"}

    body_v = parts[body_k]["verts"]
    body_morphs = parts[body_k]["morphs"]
    oral_v = np.concatenate([parts[k]["verts"] for k in mouth_ks], axis=0)
    oral_tris = sum(len(parts[k]["faces"]) for k in mouth_ks)
    oral_morphs_count = max((len(parts[k]["morphs"]) for k in mouth_ks), default=0)

    # Measure neutral lip anterior surface (-Y is forward) in mouth bounding box
    mx0, mx1 = float(oral_v[:, 0].min()), float(oral_v[:, 0].max())
    mz0, mz1 = float(oral_v[:, 2].min()), float(oral_v[:, 2].max())
    front_lip_band = (
        (body_v[:, 0] >= mx0 - 0.01)
        & (body_v[:, 0] <= mx1 + 0.01)
        & (body_v[:, 2] >= mz0 - 0.01)
        & (body_v[:, 2] <= mz1 + 0.01)
        & (body_v[:, 1] < float(np.median(oral_v[:, 1])))
    )
    if front_lip_band.sum() > 20:
        lip_front_y = float(np.percentile(body_v[front_lip_band, 1], 10))
        # Teeth/tongue must sit strictly posterior (+Y) to the anterior closed lip surface (zero teeth bleed!)
        protruding_oral = int((oral_v[:, 1] < lip_front_y - 0.0005).sum())
    else:
        protruding_oral = 0

    # Verify jawOpen and vowel visemes actually open the mouth vertically
    jaw_delta = body_morphs.get("jawOpen")
    jaw_open_mm = float(np.max(np.abs(jaw_delta[:, 2])) * 1000.0) if jaw_delta is not None else 0.0
    viseme_keys = [k for k in body_morphs.keys() if k.startswith("viseme_")]

    node_names = {n.get("name", "").lower() for n in gltf.get("nodes", [])}
    has_jaw_bone = "jaw" in node_names
    has_tongue_bone = "tongue" in node_names

    passed = bool(
        oral_tris >= 8000
        and protruding_oral == 0
        and jaw_open_mm >= 10.0
        and len(viseme_keys) >= 12
        and has_jaw_bone
    )
    return {
        "passed": passed,
        "oral_parts": mouth_ks,
        "oral_total_triangles": int(oral_tris),
        "oral_morph_count": int(oral_morphs_count),
        "neutral_teeth_bleed_verts": protruding_oral,
        "jaw_open_vertical_range_mm": round(jaw_open_mm, 2),
        "viseme_morph_count": len(viseme_keys),
        "has_jaw_bone": has_jaw_bone,
        "has_tongue_bone": has_tongue_bone,
    }


@_proxy("A04.lid.max_closure_gap_mm", "G09.skin.new_crossing_pairs_vs_rest", "A04.lid.socket_cap_exposed_verts")
def validate_facial_neck_rig(glb_path: Path, eye_sockets: dict[str, Any] | None = None) -> dict[str, Any]:
    """G09 exit gate: verify 52 ARKit + 15 Visemes, blink closure residual gap <= 0.5mm, neck/jaw/eye bones, & combo poses."""
    parts, gltf = _read_glb_parts(glb_path)
    body_k = next((k for k in parts if "_body" in k.lower()), None)
    if not body_k:
        return {"passed": False, "reason": "No body mesh in GLB"}
    v_rest = parts[body_k]["verts"]
    morphs = parts[body_k]["morphs"]

    required_52 = [
        "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
        "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
        "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawRight", "jawOpen", "mouthClose", "mouthFunnel",
        "mouthPucker", "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft",
        "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
        "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
        "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "browDownLeft",
        "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
        "cheekSquintRight", "noseSneerLeft", "noseSneerRight", "tongueOut",
    ]
    missing_52 = [k for k in required_52 if k not in morphs]
    degenerate_52 = [k for k in required_52 if k in morphs and float(np.max(np.abs(morphs[k]))) < 1e-4]

    # Measure calibrated blink closure residual gap (mm) on eyeBlinkLeft=1.0, eyeBlinkRight=1.0!
    blink_gaps_mm: dict[str, float] = {}
    iris_ks = [k for k in parts if "eye_iris" in k.lower()]
    for side, mkey in (("left", "eyeBlinkLeft"), ("right", "eyeBlinkRight")):
        if mkey not in morphs:
            continue
        v_closed = v_rest + morphs[mkey]
        # Locate eyelid margin vertices from eye center (either explicit eye_sockets or iris mesh center)
        if eye_sockets and side in eye_sockets:
            ec = np.asarray(eye_sockets[side]["center"], dtype=np.float64)
            er = float(eye_sockets[side]["radius"])
        else:
            ik = next((k for k in iris_ks if side in k.lower()), None)
            if ik is None:
                continue
            iv = parts[ik]["verts"]
            ec = 0.5 * (iv.min(axis=0) + iv.max(axis=0))
            er = float(np.mean(0.5 * (iv.max(axis=0) - iv.min(axis=0))))

        # Find vertices that move downward significantly during blink (upper lid) vs adjacent lower lid rim
        d_blink = morphs[mkey]
        near_eye = (np.linalg.norm(v_rest - ec[None, :], axis=1) < er * 1.9) & (v_rest[:, 1] < ec[1] - er * 0.25)
        upper_lid = near_eye & (d_blink[:, 2] < -0.0020)
        lower_lid = near_eye & (v_rest[:, 2] < ec[2] - 0.001) & (np.abs(d_blink[:, 2]) < 0.0018)
        if upper_lid.sum() >= 5 and lower_lid.sum() >= 5:
            # At central pupil vertical slice (|x - ec.x| < 0.45*er), measure vertical gap between lowest upper-lid & highest lower-lid!
            u_pts = v_closed[upper_lid]
            l_pts = v_closed[lower_lid]
            u_mid = u_pts[np.abs(u_pts[:, 0] - ec[0]) < er * 0.50]
            l_mid = l_pts[np.abs(l_pts[:, 0] - ec[0]) < er * 0.50]
            if len(u_mid) >= 2 and len(l_mid) >= 2:
                # Positive gap means lids haven't met; <=0 means sealed/touching -> residual gap = max(0, min_u_z - max_l_z)
                gap_m = max(0.0, float(np.percentile(u_mid[:, 2], 15) - np.percentile(l_mid[:, 2], 85)))
                blink_gaps_mm[side] = round(gap_m * 1000.0, 3)

    max_blink_gap = max(blink_gaps_mm.values()) if blink_gaps_mm else None

    # Test combined extreme expressions for finite values & bounded non-explosive deformation
    combos = {
        "smile_squint": {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9, "eyeSquintLeft": 0.7, "eyeSquintRight": 0.7},
        "frown_jaw": {"browDownLeft": 0.9, "browDownRight": 0.9, "jawOpen": 0.75},
        "asymmetric": {"mouthSmileLeft": 0.9, "browOuterUpLeft": 0.85, "eyeBlinkRight": 1.0},
        "speech_aa_oo": {"viseme_aa": 0.6, "viseme_O": 0.4, "jawOpen": 0.45},
    }
    combo_ok = True
    combo_max_mm: dict[str, float] = {}
    for cname, wmap in combos.items():
        v_c = v_rest.copy()
        for k, w in wmap.items():
            if k in morphs:
                v_c += float(w) * morphs[k]
        if not np.all(np.isfinite(v_c)):
            combo_ok = False
        mx = float(np.max(np.linalg.norm(v_c - v_rest, axis=1)) * 1000.0)
        combo_max_mm[cname] = round(mx, 2)
        if mx > 55.0:
            combo_ok = False

    node_names = {n.get("name", "").lower() for n in gltf.get("nodes", [])}
    req_bones = ["head", "neck_01", "neck_02", "jaw", "eye_l", "eye_r", "tongue"]
    present_bones = {b: (b in node_names) for b in req_bones}

    passed = bool(
        len(missing_52) == 0
        and len(degenerate_52) == 0
        and all(present_bones.values())
        and combo_ok
        and (max_blink_gap is None or max_blink_gap <= 0.5)
    )
    return {
        "passed": passed,
        "arkit_52_present": 52 - len(missing_52),
        "arkit_missing": missing_52,
        "arkit_degenerate": degenerate_52,
        "total_morphs": len(morphs),
        "required_bones": present_bones,
        "blink_closure_residual_gap_mm": blink_gaps_mm,
        "max_blink_gap_mm": max_blink_gap,
        "combo_max_displacement_mm": combo_max_mm,
        "combos_stable": combo_ok,
    }


@_proxy("A06.wrinkle.neutral_lab_de", "A06.wrinkle.normal_delta_deg", "A06.wrinkle.asymmetry_ratio")
def validate_dynamic_wrinkle_system(skin_dir: Path | None = None) -> dict[str, Any]:
    """G10 exit gate: verify neutral matches G08 static baseline, regional activation, smooth emergence, & embedded maps."""
    size = 256
    w_sets, r_mask = synthesize_procedural_wrinkle_maps(size=size, normal_strength=2.6)
    base_n = np.zeros((size, size, 3), dtype=np.float32)
    base_n[..., 2] = 1.0
    base_r = np.full((size, size), 0.48, dtype=np.float32)
    base_alb = np.full((size, size, 3), (0.74, 0.58, 0.50), dtype=np.float32)

    # 1. Neutral must match static baseline identically (zero unintended drift!)
    n_neu, r_neu, w_neu = evaluate_dynamic_wrinkles(base_n, base_r, w_sets, r_mask, {})
    neu_n_diff = float(np.max(np.abs(n_neu - base_n)))
    neu_r_diff = float(np.max(np.abs(r_neu - base_r)))
    alb_neu = evaluate_wrinkle_blood_flow(base_alb, r_mask, w_neu)
    neu_alb_diff = float(np.max(np.abs(alb_neu - base_alb)))

    # 2. Expression activation & spatial specificity
    expr_specs = {
        "frown": ({"browDownLeft": 1.0, "browDownRight": 1.0}, 0),
        "brow_raise": ({"browInnerUp": 1.0, "browOuterUpLeft": 0.9, "browOuterUpRight": 0.9}, 1),
        "smile": ({"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0, "cheekSquintLeft": 0.8}, 2),
        "asymmetric_brow": ({"browOuterUpLeft": 0.95}, 1),
    }
    expr_metrics: dict[str, Any] = {}
    all_expr_ok = True
    for ename, (arkit, expected_ch) in expr_specs.items():
        n_e, r_e, w3 = evaluate_dynamic_wrinkles(base_n, base_r, w_sets, r_mask, arkit)
        # Active target region must show clear normal perturbation; inactive regions remain near neutral!
        active_px = r_mask[..., expected_ch] > 0.45
        delta_active = float(np.mean(np.linalg.norm(n_e[active_px, :2], axis=-1)))
        min_nz = float(n_e[..., 2].min())
        unit_err = float(np.max(np.abs(np.linalg.norm(n_e, axis=-1) - 1.0)))
        ok = bool(w3[expected_ch] >= 0.75 and delta_active > 0.03 and min_nz > 0.20 and unit_err < 0.02)
        if not ok:
            all_expr_ok = False
        expr_metrics[ename] = {
            "weights_3": [round(float(x), 3) for x in w3],
            "active_normal_xy_delta": round(delta_active, 4),
            "min_nz": round(min_nz, 4),
            "unit_err": round(unit_err, 5),
            "ok": ok,
        }

    # 3. Monotonic smooth emergence across weight ramp 0 -> 1 (zero abrupt popping!)
    ramp_vals = []
    for alpha in (0.0, 0.25, 0.50, 0.75, 1.0):
        n_a, _, _ = evaluate_dynamic_wrinkles(base_n, base_r, w_sets, r_mask, {"mouthSmileLeft": alpha, "mouthSmileRight": alpha})
        ramp_vals.append(float(np.mean(np.linalg.norm(n_a[..., :2], axis=-1))))
    monotonic_smooth = all(ramp_vals[i] <= ramp_vals[i + 1] + 1e-6 for i in range(len(ramp_vals) - 1)) and ramp_vals[-1] > 0.004

    embedded_ok = True
    if skin_dir is not None:
        wm_p = skin_dir / "wrinkle_mask.png"
        wn_p = skin_dir / "wrinkle_normal.png"
        embedded_ok = wm_p.exists() and wn_p.exists()

    passed = bool(
        neu_n_diff < 1e-4
        and neu_r_diff < 1e-4
        and neu_alb_diff < 1e-4
        and all_expr_ok
        and monotonic_smooth
        and embedded_ok
    )
    return {
        "passed": passed,
        "neutral_drift": {"normal_max": neu_n_diff, "roughness_max": neu_r_diff, "albedo_max": neu_alb_diff},
        "expressions": expr_metrics,
        "emergence_ramp": [round(x, 5) for x in ramp_vals],
        "monotonic_smooth": monotonic_smooth,
        "embedded_maps_present": embedded_ok,
    }


@_proxy("A09.brow.max_root_gap_mm", "VISUAL.facial_fibers")
def validate_g08_tertiary_detail(glb_path: Path, skin_dir: Path) -> dict[str, Any]:
    """G08 exit gate: verify regional microdetail, smooth mip distance fade, brow root placement, and provenance."""
    from scipy.spatial import cKDTree

    parts, _ = _read_glb_parts(glb_path)
    body_k = next((k for k in parts if "_body" in k.lower()), None)
    brow_ks = [k for k in parts if "brow" in k.lower()]

    brow_metrics: dict[str, Any] = {"present": False}
    if body_k and brow_ks:
        body_v = parts[body_k]["verts"]
        tree = cKDTree(body_v)
        all_bv = np.concatenate([parts[k]["verts"] for k in brow_ks], axis=0)
        dists_mm = tree.query(all_bv, k=1)[0] * 1000.0
        zero_area = 0
        total_tris = 0
        for k in brow_ks:
            v = parts[k]["verts"]
            f = parts[k]["faces"]
            total_tris += len(f)
            if len(f):
                e1 = v[f[:, 1]] - v[f[:, 0]]
                e2 = v[f[:, 2]] - v[f[:, 0]]
                area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
                zero_area += int((area < 1e-10).sum())
        brow_metrics = {
            "present": True,
            "parts": brow_ks,
            "triangles": total_tris,
            "zero_area_triangles": zero_area,
            "root_to_skin_median_mm": round(float(np.median(dists_mm)), 3),
            "root_to_skin_p95_mm": round(float(np.percentile(dists_mm, 95)), 3),
            "root_to_skin_max_mm": round(float(np.max(dists_mm)), 3),
            "ok": bool(
                total_tris >= 40
                and zero_area == 0
                and float(np.median(dists_mm)) <= 2.5
                and float(np.percentile(dists_mm, 95)) <= 5.5
            ),
        }

    # Analyze normal map regional variation & mipmap distance-fade anti-shimmer
    nrm_p = skin_dir / "skin_normal.png"
    disp_p = skin_dir / "skin_displacement_16bit.png"
    meta_p = skin_dir / "material_metadata.json"
    mip_energies: list[float] = []
    region_stds: dict[str, float] = {}
    if nrm_p.exists():
        arr = np.asarray(Image.open(nrm_p).convert("RGB"), dtype=np.float32) / 255.0 * 2.0 - 1.0
        h, w = arr.shape[:2]
        # Regional UV bands on the Vitruvian head UV island (center face area)
        zones = {
            "forehead_band": arr[int(h * 0.25):int(h * 0.40), int(w * 0.35):int(w * 0.65)],
            "nose_cheek_band": arr[int(h * 0.42):int(h * 0.60), int(w * 0.35):int(w * 0.65)],
            "lower_face_lip_band": arr[int(h * 0.60):int(h * 0.78), int(w * 0.35):int(w * 0.65)],
        }
        for zn, patch in zones.items():
            region_stds[zn] = round(float(np.std(patch[..., :2])), 5)
        cur = arr[..., :2]
        for lvl in range(4):
            mip_energies.append(round(float(np.mean(np.abs(cur))), 5))
            if cur.shape[0] >= 4 and cur.shape[1] >= 4:
                cur = 0.25 * (cur[0::2, 0::2] + cur[1::2, 0::2] + cur[0::2, 1::2] + cur[1::2, 1::2])

    smooth_mip_fade = len(mip_energies) == 4 and all(
        mip_energies[i] >= mip_energies[i + 1] - 1e-4 for i in range(3)
    ) and mip_energies[0] > 0.005
    non_uniform_regions = len(region_stds) == 3 and (max(region_stds.values()) > min(region_stds.values()) * 1.02)
    provenance_ok = meta_p.exists() and disp_p.exists()

    passed = bool(brow_metrics.get("ok", False) and smooth_mip_fade and non_uniform_regions and provenance_ok)
    return {
        "passed": passed,
        "eyebrows": brow_metrics,
        "region_normal_xy_std": region_stds,
        "mip_distance_fade_energy": mip_energies,
        "smooth_mip_fade": smooth_mip_fade,
        "non_uniform_regions": non_uniform_regions,
        "displacement_16bit_present": disp_p.exists(),
        "provenance_metadata_present": meta_p.exists(),
    }
