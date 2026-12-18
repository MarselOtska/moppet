"""WP 7: Per-view body landmarks, proportions, and joint pose extractor for 02-* full-body views.

Outputs structured JSON (`05_eval/body_pose.json`) containing:
  - Exact mask-derived anthropometric landmarks & widths per view:
    head_top, head_center, neck, shoulders (L/R), waist, hips (L/R), crotch, knees, ankles (L/R),
    feet_bottom, stance_width, and arm abduction angles (L/R) + height-normalized proportion ratios.
  - Optional MediaPipe 33-joint PoseLandmarker (Apache-2.0) 2D+3D landmarks when `--pose-model`
    (e.g. `pose_landmarker_heavy.task`) is available.

Usage:
    python eval/body_pose.py out/full2/subj_1001
    python eval/body_pose.py out/full2/subj_1001 --out out/triage/body_pose_1001.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _row_spans(mask: np.ndarray, y: int) -> list[tuple[int, int]]:
    row = mask[int(np.clip(y, 0, mask.shape[0] - 1))]
    xs = np.flatnonzero(row)
    if len(xs) == 0:
        return []
    splits = np.where(np.diff(xs) > 1)[0] + 1
    groups = np.split(xs, splits)
    return [(int(g[0]), int(g[-1])) for g in groups if len(g) >= 2]


def _extract_silhouette_pose(mask: np.ndarray, view_name: str) -> dict[str, Any]:
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) < 200:
        return dict(view=view_name, status="empty_mask")

    y_top = int(ys.min())
    y_bot = int(ys.max())
    h_px = max(float(y_bot - y_top), 1.0)
    cx_global = float(np.median(xs))

    def _y(frac: float) -> int:
        return int(np.clip(round(y_top + frac * h_px), 0, H - 1))

    # Row-wise total foreground width profile
    row_w = mask.sum(axis=1).astype(np.float32)

    # 1. Head & neck: minimum width in upper [8%, 20%] of body height
    y_n0, y_n1 = _y(0.08), _y(0.20)
    neck_rel = int(np.argmin(row_w[y_n0:max(y_n1, y_n0 + 1)]))
    y_neck = y_n0 + neck_rel
    neck_spans = _row_spans(mask, y_neck)
    neck_w = float(sum(b - a + 1 for a, b in neck_spans))

    # Head width & center in [y_top, y_neck]
    head_ys, head_xs = np.nonzero(mask[y_top:max(y_neck, y_top + 2), :])
    head_cx = float(head_xs.mean()) if len(head_xs) else cx_global
    head_cy = float(y_top + (head_ys.mean() if len(head_ys) else 0.06 * h_px))
    head_w = float(np.percentile(head_xs, 98) - np.percentile(head_xs, 2)) if len(head_xs) > 10 else 0.0
    head_h = float(y_neck - y_top)

    # 2. Shoulders: maximum total width in [y_neck + 2%, 26%] of height
    y_s0, y_s1 = max(y_neck + 2, _y(0.14)), _y(0.27)
    sh_rel = int(np.argmax(row_w[y_s0:max(y_s1, y_s0 + 1)]))
    y_sh = y_s0 + sh_rel
    sh_xs = np.flatnonzero(mask[y_sh])
    sh_l, sh_r = (int(sh_xs[0]), int(sh_xs[-1])) if len(sh_xs) else (int(cx_global), int(cx_global))
    sh_w = float(sh_r - sh_l)

    # 3. Torso waist (min central-span width in [30%, 44%]) and hips (max width in [44%, 56%])
    waist_best = (1e9, _y(0.37), int(cx_global), int(cx_global))
    for y in range(_y(0.30), _y(0.45)):
        spans = _row_spans(mask, y)
        # Pick span closest to head_cx (central torso, excluding separated arms!)
        if spans:
            a, b = min(spans, key=lambda sp: abs(0.5 * (sp[0] + sp[1]) - head_cx))
            w_ = b - a
            if w_ < waist_best[0]:
                waist_best = (w_, y, a, b)
    waist_w, y_waist, waist_l, waist_r = float(waist_best[0]), int(waist_best[1]), int(waist_best[2]), int(waist_best[3])

    hip_best = (0.0, _y(0.49), int(cx_global), int(cx_global))
    for y in range(_y(0.44), _y(0.57)):
        spans = _row_spans(mask, y)
        if spans:
            a, b = min(spans, key=lambda sp: abs(0.5 * (sp[0] + sp[1]) - head_cx))
            w_ = float(b - a)
            if w_ > hip_best[0]:
                hip_best = (w_, y, a, b)
    hip_w, y_hip, hip_l, hip_r = float(hip_best[0]), int(hip_best[1]), int(hip_best[2]), int(hip_best[3])

    # 4. Crotch & legs: highest row in [45%, 65%] where mask splits into >=2 leg spans!
    y_crotch = _y(0.52)
    is_profile = "profile" in view_name.lower() or "side" in view_name.lower()
    if not is_profile:
        for y in range(_y(0.44), _y(0.68)):
            spans = [sp for sp in _row_spans(mask, y) if (sp[1] - sp[0]) >= max(4, int(0.015 * h_px))]
            if len(spans) >= 2:
                # Confirm left/right spans sit on opposite sides of hip center
                hip_cx = 0.5 * (hip_l + hip_r)
                if spans[0][1] < hip_cx + 0.04 * h_px and spans[-1][0] > hip_cx - 0.04 * h_px:
                    y_crotch = y
                    break

    # 5. Ankles & stance width at 92% of height
    y_knee = _y(0.73)
    y_ankle = _y(0.92)
    ank_spans = [sp for sp in _row_spans(mask, y_ankle) if (sp[1] - sp[0]) >= 3]
    if len(ank_spans) >= 2:
        ank_l = 0.5 * (ank_spans[0][0] + ank_spans[0][1])
        ank_r = 0.5 * (ank_spans[-1][0] + ank_spans[-1][1])
        stance_w = float(ank_r - ank_l)
    elif len(ank_spans) == 1:
        ank_l = float(ank_spans[0][0])
        ank_r = float(ank_spans[0][1])
        stance_w = float(ank_r - ank_l)
    else:
        ank_l = ank_r = cx_global
        stance_w = 0.0

    # 6. Arm abduction angle estimate (from outer silhouette ridge between shoulder y and wrist ~48% height)
    y_wrist = _y(0.48)
    wr_xs = np.flatnonzero(mask[y_wrist])
    if len(wr_xs) and not is_profile:
        wr_l, wr_r = float(wr_xs[0]), float(wr_xs[-1])
        dy_arm = max(float(y_wrist - y_sh), 1.0)
        # Positive angle = arm abducted outward away from torso
        arm_l_deg = float(np.degrees(np.arctan2(sh_l - wr_l, dy_arm)))
        arm_r_deg = float(np.degrees(np.arctan2(wr_r - sh_r, dy_arm)))
    else:
        wr_l = float(sh_l); wr_r = float(sh_r)
        arm_l_deg = arm_r_deg = 0.0

    # Key 2D joint estimates (pixel coords, directly usable as soft targets for body_cam / body_fit!)
    hip_cx = 0.5 * (hip_l + hip_r)
    joints_2d = dict(
        head_top=[round(head_cx, 1), float(y_top)],
        head_center=[round(head_cx, 1), round(head_cy, 1)],
        neck=[round(head_cx, 1), float(y_neck)],
        shoulder_left=[float(sh_l), float(y_sh)],
        shoulder_right=[float(sh_r), float(y_sh)],
        waist_center=[round(0.5 * (waist_l + waist_r), 1), float(y_waist)],
        hip_left=[float(hip_l), float(y_hip)],
        hip_right=[float(hip_r), float(y_hip)],
        pelvis=[round(hip_cx, 1), float(y_crotch)],
        wrist_left=[round(wr_l, 1), float(y_wrist)],
        wrist_right=[round(wr_r, 1), float(y_wrist)],
        ankle_left=[round(ank_l, 1), float(y_ankle)],
        ankle_right=[round(ank_r, 1), float(y_ankle)],
        feet_bottom=[round(hip_cx, 1), float(y_bot)],
    )

    ratios = dict(
        head_height_frac=round(head_h / h_px, 4),
        head_width_frac=round(head_w / h_px, 4),
        shoulder_width_frac=round(sh_w / h_px, 4),
        waist_width_frac=round(waist_w / h_px, 4),
        hip_width_frac=round(hip_w / h_px, 4),
        crotch_height_frac=round((y_bot - y_crotch) / h_px, 4),
        stance_width_frac=round(stance_w / h_px, 4),
        waist_to_shoulder=round(waist_w / max(sh_w, 1.0), 4),
        hip_to_shoulder=round(hip_w / max(sh_w, 1.0), 4),
    )

    return dict(
        view=view_name,
        width=int(W),
        height=int(H),
        person_height_px=round(h_px, 1),
        y_top=int(y_top),
        y_bottom=int(y_bot),
        arm_abduction_deg=dict(left=round(arm_l_deg, 2), right=round(arm_r_deg, 2)),
        ratios=ratios,
        joints_2d=joints_2d,
    )


def _try_mp_pose(img_rgb: np.ndarray, pose_model_path: pathlib.Path | None) -> dict[str, Any] | None:
    if pose_model_path is None or not pose_model_path.exists():
        return None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_model_path)),
            num_poses=1,
        )
        with mp_vision.PoseLandmarker.create_from_options(opts) as det:
            H, W = img_rgb.shape[:2]
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb)))
            if not res.pose_landmarks:
                return None
            lm2 = [[round(p.x * W, 2), round(p.y * H, 2), round(p.visibility, 3)] for p in res.pose_landmarks[0]]
            lm3 = [[round(p.x, 4), round(p.y, 4), round(p.z, 4)] for p in res.pose_world_landmarks[0]] if res.pose_world_landmarks else None
            return dict(landmarks_2d_vis=lm2, world_landmarks_3d=lm3)
    except Exception as e:
        return dict(error=repr(e))


def run_subject(run_dir: pathlib.Path, pose_model: pathlib.Path | None = None, out_path: pathlib.Path | None = None) -> dict:
    ingest_dir = run_dir / "00_ingest"
    rec_p = run_dir / "recipe.json"
    refs_dir = pathlib.Path(json.loads(rec_p.read_text(encoding="utf-8")).get("references_dir", "")) if rec_p.exists() else None

    views_out = {}
    for d in sorted(ingest_dir.iterdir()):
        if not d.is_dir():
            continue
        lo = d.name.lower()
        if "copy" in lo or not (lo.startswith("02-") or "body" in lo):
            continue
        mp = d / "masks" / "head_silhouette.png"
        if not mp.exists():
            continue
        mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if mk is None:
            continue
        info = _extract_silhouette_pose(mk > 127, d.name)
        if pose_model is not None and refs_dir and (refs_dir / f"{d.name}.png").exists():
            bgr = cv2.imread(str(refs_dir / f"{d.name}.png"))
            if bgr is not None:
                info["mediapipe_pose_33"] = _try_mp_pose(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), pose_model)
        views_out[d.name] = info

    # Aggregate front/back non-profile turnaround (02-*) proportions into a single phenotype summary for body_fit.py!
    front_views = [
        v for k, v in views_out.items()
        if "ratios" in v
        and k.lower().startswith("02-")
        and "profile" not in k.lower()
        and "45" not in k.lower()
        and "3q" not in k.lower()
    ]
    agg = {}
    if front_views:
        for rk in front_views[0]["ratios"]:
            agg[rk] = round(float(np.median([v["ratios"][rk] for v in front_views])), 4)
        agg["arm_abduction_deg_med"] = round(float(np.median([
            0.5 * (v["arm_abduction_deg"]["left"] + v["arm_abduction_deg"]["right"]) for v in front_views
        ])), 2)

    out = dict(run_dir=str(run_dir), n_body_views=len(views_out), aggregate_front_ratios=agg, views=views_out)
    op = out_path or (run_dir / "05_eval" / "body_pose.json")
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[body_pose] {run_dir.name}: {len(views_out)} body views | agg={agg} -> {op}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--pose-model", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_subject(
        pathlib.Path(args.run_dir),
        pose_model=pathlib.Path(args.pose_model) if args.pose_model else None,
        out_path=pathlib.Path(args.out) if args.out else None,
    )


if __name__ == "__main__":
    main()
