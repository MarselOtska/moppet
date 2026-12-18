"""First-class orchestrator for the calibrated Cycles OptiX bare-head studio pass & QA parity sheet.

Runs cleanly on any completed Stage 3 (`03_skin/skin_baked.blend`) moppet project with zero
project-local helper scripts:
  1. Dynamically selects turnaround views (`Front`, `45°`, `Profile`, `Back`) from `audit.json` & `cameras.json`.
  2. Calibrates `03_skin/back_cam_calibrated.json` via fast OpenCV lower-silhouette fit (< 3 s).
  3. Measures the reference tee collar surface (`03_skin/collar_measure.json`) when shirt masks exist.
  4. Optionally scans render-only torso yaw (`--torso-scan`) on Profile/45° when head is turned on shoulders.
  5. Optionally solves 7-light softbox energies + per-view exposure (`--solve-lights`) via linear light
     basis renders + Blender's AgX LUT.
  6. Renders 768x768 Cycles OptiX (`AgX`) beauty + exact 32-bit View-Z depth + object-ID masks.
  7. Generates 3-row PIL QA parity sheet, zoom strips, metrics JSON (dual Lab ΔE, landmarks, depth
     agreement), and unlit camera-space texture diagnostic strip (`diag_unlit_views.png`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from moppet.core.blender_runner import run_blender_script
from moppet.eval.bald_qa import run_bald_qa
from moppet.eval.collar_fit import measure_reference_collar
from moppet.eval.light_fit import estimate_studio_backdrop_and_shirt_linear, solve_studio_lights
from moppet.fit3d.back_cam import calibrate_back_camera


def _is_non_head_view(name: str) -> bool:
    lo = name.lower()
    return lo.startswith(("02-", "04-", "05-", "06-")) or any(
        t in lo for t in ("body", "standing", "leaving", " - copy", "eye", "iris", "hand", "palm", "nail", "teeth")
    )


def select_turnaround_views(
    audit_dict: dict[str, Any],
    cameras: dict[str, dict[str, Any]],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Select canonical `(label, view_name, view_audit)` turnaround views: Front, 45°, Profile, Back."""
    views = audit_dict.get("views", [])

    def _pick(match_fn) -> dict[str, Any] | None:
        cands = []
        for v in views:
            nm = v["name"]
            if _is_non_head_view(nm):
                continue
            if not match_fn(v):
                continue
            lo = nm.lower()
            prio = 0
            if lo.startswith("03-"):
                prio += 20
            if nm in cameras:
                prio += 10
                if cameras[nm].get("method") in ("pnp_landmarks", "known_camera", "profile_calibrated", "silhouette_orbit+landmarks"):
                    prio += 5
            cands.append((prio, nm, v))
        if not cands:
            return None
        return max(cands, key=lambda x: x[0])[2]

    front = _pick(lambda v: v.get("kind") == "front")
    tq = _pick(lambda v: v.get("kind") in ("three_quarter_left", "three_quarter_right") and "profile" not in v["name"].lower())
    prof = _pick(lambda v: v.get("kind") in ("profile_left", "profile_right") or "profile" in v["name"].lower())
    if prof is not None and tq is not None and prof["name"] == tq["name"]:
        prof = None
    back = _pick(lambda v: v.get("kind") == "back")

    out: list[tuple[str, str, dict[str, Any]]] = []
    for lbl, v in (("Front", front), ("45°", tq), ("Profile", prof), ("Back", back)):
        if v is not None:
            out.append((lbl, v["name"], v))
    return out


def _scan_torso_yaw_for_view(
    view_name: str,
    cam_dict: dict[str, Any],
    av: dict[str, Any],
    base_cfg: dict[str, Any],
    out_dir: Path,
    *,
    angles: list[float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Scan render-only torso yaw angles against hair-free lower silhouette; return parabolic best yaw if IoU improves."""
    angs = angles if angles is not None else [float(a) for a in range(-55, 56, 5)]
    ts_cfg = dict(base_cfg)
    ts_cfg["views"] = {view_name: cam_dict}
    ts_cfg["torso_scan"] = {"view": view_name, "angles": angs, "res": 256}
    run_blender_script("render_studio_bald.py", ts_cfg, out_dir, factory_startup=True, timeout_s=300)

    TS = out_dir / "torso_scan"
    md = Path(av["masks_dir"])
    sample0 = np.load(TS / f"objid_{angs[0]:+.1f}.npy")
    sh, sw = sample0.shape[:2]

    def _rd_mask(name: str) -> np.ndarray:
        p = md / name.replace(".png", ".heuristic.png")
        if not p.exists():
            p = md / name
        if not p.exists():
            return np.zeros((sh, sw), dtype=bool)
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return (cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA) > 127) if im is not None else np.zeros((sh, sw), dtype=bool)

    fg_s = _rd_mask("skin.png") | _rd_mask("shirt.png") | _rd_mask("head_silhouette.png")
    if not np.any(fg_s):
        return 0.0, {"skipped": True, "reason": "missing_fg_mask"}
    hr_s = cv2.dilate(_rd_mask("hair.png").astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    r0 = int(round(0.64 * sh))
    if av.get("landmarks_path") and Path(av["landmarks_path"]).exists():
        lm = np.load(av["landmarks_path"]).astype(np.float64)
        if len(lm) > 152:
            y_ch = float(lm[152, 1]) * (sh if float(lm.max()) <= 1.5 else float(sh) / float(av["height"]))
            r0 = max(r0, min(sh - 12, int(round(y_ch))))

    roi = np.zeros((sh, sw), dtype=bool)
    roi[r0:, :] = True
    roi &= ~hr_s
    ref_roi = fg_s & roi

    scores: dict[float, float] = {}
    for a in angs:
        oid = np.load(TS / f"objid_{a:+.1f}.npy")
        pred = (oid > 0) & roi
        u = int((pred | ref_roi).sum())
        scores[a] = float((pred & ref_roi).sum()) / float(max(u, 1))

    iou_zero = scores.get(0.0, 0.0)
    idx_best = int(np.argmax([scores[a] for a in angs]))
    best_a = angs[idx_best]
    best_iou = scores[best_a]
    if 0 < idx_best < len(angs) - 1:
        y0, y1, y2 = scores[angs[idx_best - 1]], scores[angs[idx_best]], scores[angs[idx_best + 1]]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-8:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) * (angs[idx_best + 1] - angs[idx_best])
            best_a = round(float(best_a + delta), 1)
    accepted = best_a if (best_iou >= iou_zero + 0.015) else 0.0
    print(
        f"[studio_bald] torso_scan {view_name}: best={best_a:+.1f}deg (IoU={best_iou:.4f} vs 0deg={iou_zero:.4f}) -> accepted={accepted:+.1f}deg",
        flush=True,
    )
    return accepted, {
        "view": view_name,
        "iou_at_0": round(iou_zero, 4),
        "best_angle": best_a,
        "best_iou": round(best_iou, 4),
        "accepted_angle": accepted,
        "scan": {f"{k:+.1f}": round(v, 4) for k, v in scores.items()},
    }


def run_studio_bald_pass(
    project_dir: str | Path,
    *,
    res: int = 768,
    samples: int = 64,
    solve_lights: bool = False,
    torso_scan: bool = False,
    rig_follow_camera: bool | None = None,
    rig_mirror: bool | None = None,
    tee: bool = True,
    reuse_back_cam: bool = False,
    tag: str = "",
    lookdev_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full calibrated bare-head studio Cycles pass + QA parity sheet on a moppet project."""
    root = Path(project_dir).resolve()
    ingest_dir = root / "00_ingest"
    face_dir = root / "02_face"
    skin_dir = root / "03_skin"
    out_dir = skin_dir / "studio_bald"
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_dict = json.loads((ingest_dir / "audit.json").read_text(encoding="utf-8"))
    av_map = {v["name"]: v for v in audit_dict["views"]}
    cameras = json.loads((face_dir / "cameras.json").read_text(encoding="utf-8"))

    fitted_npz = face_dir / "face_fitted.npz"
    skin_blend = skin_dir / "skin_baked.blend"
    if not fitted_npz.exists() or not skin_blend.exists():
        raise FileNotFoundError(f"Expected {fitted_npz} and {skin_blend}. Run build through Stage 3 (`skin`) first.")

    d_npz = np.load(fitted_npz)
    verts = d_npz["verts"].astype(np.float64)
    faces = d_npz["faces"].astype(np.int64)
    hw_pipe = (d_npz["head_weight_pipeline"] if "head_weight_pipeline" in d_npz else d_npz["head_weight"]).astype(np.float64)
    head_center = verts[hw_pipe > 0.3].mean(axis=0).tolist() if np.any(hw_pipe > 0.3) else verts.mean(axis=0).tolist()

    landmark_map = None
    lm_base_p = root / "01_base" / "landmark_map.json"
    if lm_base_p.exists():
        landmark_map = json.loads(lm_base_p.read_text(encoding="utf-8"))
    if landmark_map is not None and len(landmark_map.get("face_idx", [])) > 152:
        lm_f = np.asarray(landmark_map["face_idx"], dtype=np.int64)
        lm_b = np.asarray(landmark_map["bary"], dtype=np.float64)
        L3 = (verts[faces[lm_f]] * lm_b[:, :, None]).sum(axis=1)
        z_chin = float(L3[152, 2])
    else:
        z_chin = float(np.percentile(verts[hw_pipe > 0.3, 2], 8))

    selected = select_turnaround_views(audit_dict, cameras)
    if not selected:
        raise RuntimeError(f"No turnaround head views found in {ingest_dir / 'audit.json'}")

    front_entry = next((e for e in selected if e[0] == "Front"), selected[0])
    front_name, front_av = front_entry[1], front_entry[2]
    front_cam = cameras.get(front_name)
    if front_cam is None:
        raise RuntimeError(f"Front view '{front_name}' missing from {face_dir / 'cameras.json'}")
    front_f_ratio = float(front_cam["K"][0][0]) / max(float(front_cam["width"]), 1.0)
    R_f0 = np.asarray(front_cam["R"], dtype=np.float64)
    t_f0 = np.asarray(front_cam["t"], dtype=np.float64)
    front_dist = float(np.linalg.norm((-R_f0.T @ t_f0) - np.asarray(head_center)))

    # 1. Calibrate Back turnaround camera (fast OpenCV lower neck + shoulder silhouette fit)
    back_cam_path = skin_dir / "back_cam_calibrated.json"
    back_entry = next((e for e in selected if e[0] == "Back"), None)
    if back_entry is not None:
        _, b_name, b_av = back_entry
        if reuse_back_cam and back_cam_path.exists():
            back_cam = json.loads(back_cam_path.read_text(encoding="utf-8"))
        else:
            b_md = Path(b_av["masks_dir"])
            sk_b = cv2.imread(str(b_md / "skin.png"), cv2.IMREAD_GRAYSCALE) if (b_md / "skin.png").exists() else None
            sh_b = cv2.imread(str(b_md / "shirt.png"), cv2.IMREAD_GRAYSCALE) if (b_md / "shirt.png").exists() else None
            sil_b = cv2.imread(str(b_md / "head_silhouette.png"), cv2.IMREAD_GRAYSCALE) if (b_md / "head_silhouette.png").exists() else None
            hr_b = cv2.imread(str(b_md / "hair.png"), cv2.IMREAD_GRAYSCALE) if (b_md / "hair.png").exists() else None
            # Prefer hair-free `skin | shirt` when populated below y=64% so long back hair never biases back_cam!
            y64 = int(round(0.64 * int(b_av["height"])))
            sk_sh_parts = [arr > 127 for arr in (sk_b, sh_b) if arr is not None]
            fg_sk_sh = np.logical_or.reduce(sk_sh_parts) if sk_sh_parts else None
            if fg_sk_sh is not None and int(fg_sk_sh[y64:].sum()) >= 500:
                fg_b = fg_sk_sh
            elif sil_b is not None:
                fg_b = sil_b > 127
            else:
                fg_b = fg_sk_sh
            if fg_b is not None:
                back_cam = calibrate_back_camera(
                    verts,
                    faces,
                    hw_pipe,
                    width=int(b_av["width"]),
                    height=int(b_av["height"]),
                    fg_mask=fg_b,
                    hair_mask=hr_b,
                    focal_px=front_f_ratio * float(b_av["width"]),
                    y_min_frac=0.64,
                    init_dist_m=front_dist,
                    view_name=b_name,
                    image_path=b_av["image_path"],
                    masks_dir=b_av["masks_dir"],
                    out_json=back_cam_path,
                )
            else:
                back_cam = cameras.get(b_name)
        if back_cam is not None:
            cameras[b_name] = back_cam

    ordered_views: list[tuple[str, str, dict[str, Any]]] = []
    views_cfg: dict[str, dict[str, Any]] = {}
    for lbl, vname, _ in selected:
        if vname in cameras:
            ordered_views.append((lbl, vname, cameras[vname]))
            views_cfg[vname] = cameras[vname]

    # 2. Measure reference crew-neck collar surface across Front / 45° / Back
    collar_res = None
    if tee:
        collar_res = measure_reference_collar(
            views_cfg,
            verts,
            faces,
            landmark_map,
            out_json=skin_dir / "collar_measure.json",
        )

    # 3. Load or initialize lookdev.json with reference-sampled backdrop & tee linear RGB
    lookdev_path = out_dir / "lookdev.json"
    bg_lin, shirt_lin = estimate_studio_backdrop_and_shirt_linear(front_av["image_path"], front_av.get("masks_dir"))
    lookdev: dict[str, Any] = {
        "sss_weight": 0.20,
        "spec_ior_level": 0.32,
        "world_cam_rgb": list(bg_lin),
        "shirt_rgb": list(shirt_lin),
        "tee": bool(tee),
        "rig_follow_camera": False,
        "rig_mirror": False,
        "light_energy_scale": 1.0,
        "light_scale": {},
        "view_light_gain": {},
        "view_pose": {},
    }
    if lookdev_path.exists():
        try:
            lookdev.update(json.loads(lookdev_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    if collar_res is not None:
        lookdev["collar_line"] = collar_res["collar_line"]
        lookdev["collar_fit"] = collar_res["collar_fit"]
        lookdev["collar_y_range"] = collar_res["collar_y_range"]
    if rig_follow_camera is not None:
        lookdev["rig_follow_camera"] = bool(rig_follow_camera)
    if rig_mirror is not None:
        lookdev["rig_mirror"] = bool(rig_mirror)
    if lookdev_overrides:
        lookdev.update(lookdev_overrides)

    base_render_cfg: dict[str, Any] = {
        "in_blend": str(skin_blend),
        "out_dir": str(out_dir),
        "head_center": head_center,
        "z_chin": z_chin,
        "res": int(res),
        "samples": int(samples),
        "views": views_cfg,
        **lookdev,
    }

    # 4. Optional render-only torso yaw scan for Profile (detects head turned on shoulders)
    torso_reports: dict[str, Any] = {}
    if torso_scan:
        for lbl, vname, cam_d in ordered_views:
            if lbl == "Profile":
                yaw_acc, rep_ts = _scan_torso_yaw_for_view(vname, cam_d, av_map[vname], base_render_cfg, out_dir)
                torso_reports[vname] = rep_ts
                if abs(yaw_acc) > 1e-3:
                    lookdev.setdefault("view_pose", {})[vname] = {"torso_yaw_deg": yaw_acc}
                    base_render_cfg["view_pose"] = lookdev["view_pose"]

    # 5. Optional linear softbox energy & per-view exposure solve via Blender AgX LUT
    light_report: dict[str, Any] | None = None
    if solve_lights:
        # Always refresh objid masks with the latest back_cam & torso_pose before solving lights
        pre_cfg = dict(base_render_cfg)
        pre_cfg["depth_objid_only"] = True
        run_blender_script("render_studio_bald.py", pre_cfg, out_dir, factory_startup=True, timeout_s=240)

        lb_cfg = dict(base_render_cfg)
        lb_cfg["light_basis"] = True
        lb_cfg["light_basis_res"] = 192
        lb_cfg["light_basis_samples"] = 24
        # Basis must be rendered at unit softbox scales & unit skin grade so solver finds absolute scales directly
        lb_cfg["light_scale"] = {}
        lb_cfg["view_light_gain"] = {}
        lb_cfg["light_energy_scale"] = 1.0
        lb_cfg["skin_sat"] = 1.0
        lb_cfg["skin_val"] = 1.0
        run_blender_script("render_studio_bald.py", lb_cfg, out_dir, factory_startup=True, timeout_s=900)

        view_specs = {
            vname: {
                "image_path": av_map[vname]["image_path"],
                "masks_dir": av_map[vname]["masks_dir"],
                "kind": views_cfg[vname].get("kind", av_map[vname].get("kind")),
            }
            for vname in views_cfg
        }
        light_report = solve_studio_lights(
            view_specs,
            out_dir / "light_basis",
            out_dir,
            init_light_scale=lookdev.get("light_scale"),
            init_view_gain=lookdev.get("view_light_gain"),
        )
        if not light_report.get("skipped"):
            lookdev["light_scale"] = light_report["light_scale"]
            lookdev["view_light_gain"] = light_report["view_light_gain"]
            lookdev["light_energy_scale"] = 1.0
            if "skin_sat" in light_report and not (lookdev_overrides and "skin_sat" in lookdev_overrides):
                lookdev["skin_sat"] = light_report["skin_sat"]
            base_render_cfg.update(
                light_scale=lookdev["light_scale"],
                view_light_gain=lookdev["view_light_gain"],
                light_energy_scale=1.0,
                skin_sat=lookdev.get("skin_sat", 1.0),
            )

    lookdev_path.write_text(json.dumps(lookdev, indent=2), encoding="utf-8")

    # 6. Final full-resolution Cycles OptiX beauty + exact 32-bit View-Z depth + objid render
    render_res = run_blender_script(
        "render_studio_bald.py",
        base_render_cfg,
        out_dir,
        factory_startup=True,
        timeout_s=600,
    )

    # 7. QA parity sheet + dual Lab ΔE + MediaPipe landmarks + View-Z depth check + unlit texture diagnostic
    qa_summary = run_bald_qa(
        ordered_views,
        av_map,
        out_dir,
        fitted_npz_path=fitted_npz,
        skin_dir=skin_dir,
        res=res,
        tag=tag,
    )

    return {
        "studio_dir": str(out_dir),
        "lookdev_path": str(lookdev_path),
        "back_cam_path": str(back_cam_path) if back_cam_path.exists() else None,
        "collar_measure": collar_res,
        "torso_scan": torso_reports or None,
        "light_fit": light_report,
        "render_report": render_res.payload,
        "qa": qa_summary,
    }
