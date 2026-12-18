"""Evaluate solved cameras against synthetic ground-truth cameras_gt.json.

Usage:
    python eval/cam_error.py <subject> <solved.json>
    python eval/cam_error.py 2001 out/cam_2001.json

Reports per-view and summary (median / max):
  - focal error (%) and principal-point error (px)
  - rotation error (deg) and camera-centre error (mm) in:
      (1) RAW world frame (direct vs cameras_gt.json)
      (2) SE(3)-aligned frame (rigid, no scale — tests metric scale + relative rig)
      (3) Sim(3)-aligned frame (similarity, with scale — tests pure multi-view rig + scale error %)
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_gt(subject: str | int | pathlib.Path) -> dict[str, Any]:
    p = pathlib.Path(str(subject))
    if p.exists() and p.is_file():
        return json.load(open(p, "r", encoding="utf-8"))
    s = str(subject)
    if s.startswith("gt_"):
        s = s[3:]
    gt_path = ROOT / "eval" / "synthetic_gt" / f"gt_{s}" / "cameras_gt.json"
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground-truth cameras not found: {gt_path}")
    return json.load(open(gt_path, "r", encoding="utf-8"))


def _cam_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t


def _rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = float(np.trace(R_est @ R_gt.T))
    cos_a = float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def _umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (s, R, t) minimizing || s * (R @ src_i) + t - dst_i ||^2."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    cov = (Y.T @ X) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = float((X * X).sum() / len(src))
        s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def _align_rig(
    est_R: dict[str, np.ndarray],
    est_C: dict[str, np.ndarray],
    gt_R: dict[str, np.ndarray],
    gt_C: dict[str, np.ndarray],
    names: list[str],
    with_scale: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Align estimated camera rig to GT under SE(3) or Sim(3).

    Uses chordal rotation averaging (R_gt = R_est @ R_g^T => R_g = R_gt^T @ R_est) so that
    near-coplanar orbital camera centres cannot induce artificial out-of-plane tilt in R_g,
    then solves closed-form optimal scale s (if with_scale) and translation t_g on centres.
    """
    Cs = np.stack([est_C[n] for n in names], axis=0)
    Cd = np.stack([gt_C[n] for n in names], axis=0)
    M = sum(gt_R[n].T @ est_R[n] for n in names)
    U, _, Vt = np.linalg.svd(M)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R_g = U @ S @ Vt
    Cs_rot = Cs @ R_g.T
    mu_s = Cs_rot.mean(axis=0)
    mu_d = Cd.mean(axis=0)
    if with_scale and len(names) >= 2:
        X = Cs_rot - mu_s
        Y = Cd - mu_d
        denom = float((X * X).sum())
        s = float((X * Y).sum() / max(denom, 1e-12)) if denom > 1e-12 else 1.0
        s = max(s, 1e-6)
    else:
        s = 1.0
    t_g = mu_d - s * mu_s
    return s, R_g, t_g


def _eval_subset(
    subject: str | int | pathlib.Path,
    names: list[str],
    missing: list[str],
    sol: dict[str, Any],
    est_K: dict[str, np.ndarray],
    est_R: dict[str, np.ndarray],
    est_C: dict[str, np.ndarray],
    gt_K: dict[str, np.ndarray],
    gt_R: dict[str, np.ndarray],
    gt_C: dict[str, np.ndarray],
) -> dict[str, Any]:
    _, R_se3, t_se3 = _align_rig(est_R, est_C, gt_R, gt_C, names, with_scale=False)
    s_sim, R_sim, t_sim = _align_rig(est_R, est_C, gt_R, gt_C, names, with_scale=True)

    per_view = {}
    for n in names:
        f_est = 0.5 * (est_K[n][0, 0] + est_K[n][1, 1])
        f_gt = 0.5 * (gt_K[n][0, 0] + gt_K[n][1, 1])
        focal_err_pct = abs(f_est - f_gt) / f_gt * 100.0
        pp_err_px = float(np.hypot(est_K[n][0, 2] - gt_K[n][0, 2], est_K[n][1, 2] - gt_K[n][1, 2]))

        rot_raw = _rot_err_deg(est_R[n], gt_R[n])
        c_raw_mm = float(np.linalg.norm(est_C[n] - gt_C[n]) * 1000.0)

        R_n_se3 = est_R[n] @ R_se3.T
        C_n_se3 = R_se3 @ est_C[n] + t_se3
        rot_se3 = _rot_err_deg(R_n_se3, gt_R[n])
        c_se3_mm = float(np.linalg.norm(C_n_se3 - gt_C[n]) * 1000.0)

        R_n_sim = est_R[n] @ R_sim.T
        C_n_sim = s_sim * (R_sim @ est_C[n]) + t_sim
        rot_sim = _rot_err_deg(R_n_sim, gt_R[n])
        c_sim_mm = float(np.linalg.norm(C_n_sim - gt_C[n]) * 1000.0)

        per_view[n] = dict(
            f_est=float(f_est),
            f_gt=float(f_gt),
            focal_err_pct=float(focal_err_pct),
            pp_err_px=float(pp_err_px),
            rot_raw_deg=float(rot_raw),
            center_raw_mm=float(c_raw_mm),
            rot_se3_deg=float(rot_se3),
            center_se3_mm=float(c_se3_mm),
            rot_sim3_deg=float(rot_sim),
            center_sim3_mm=float(c_sim_mm),
            focal_sigma_px=float(sol[n].get("focal_sigma_px", float("nan"))),
        )

    def _med(key: str) -> float:
        return float(np.median([per_view[n][key] for n in names]))

    def _max(key: str) -> float:
        return float(np.max([per_view[n][key] for n in names]))

    summary = dict(
        subject=str(subject),
        n_views=len(names),
        missing_views=missing,
        sim3_scale=float(s_sim),
        scale_err_pct=float(abs(s_sim - 1.0) * 100.0),
        median_focal_err_pct=_med("focal_err_pct"),
        max_focal_err_pct=_max("focal_err_pct"),
        median_pp_err_px=_med("pp_err_px"),
        median_rot_raw_deg=_med("rot_raw_deg"),
        median_center_raw_mm=_med("center_raw_mm"),
        median_rot_se3_deg=_med("rot_se3_deg"),
        median_center_se3_mm=_med("center_se3_mm"),
        median_rot_sim3_deg=_med("rot_sim3_deg"),
        median_center_sim3_mm=_med("center_sim3_mm"),
    )
    return dict(summary=summary, per_view=per_view)


def evaluate(subject: str | int | pathlib.Path, solved: dict[str, Any] | str | pathlib.Path) -> dict[str, Any]:
    gt = _load_gt(subject)
    if isinstance(solved, (str, pathlib.Path)):
        sol = json.load(open(solved, "r", encoding="utf-8"))
    else:
        sol = solved

    names = sorted(k for k in gt.keys() if k in sol)
    missing = sorted(k for k in gt.keys() if k not in sol)
    if not names:
        raise ValueError(f"No overlapping view names between GT ({list(gt.keys())}) and solved ({list(sol.keys())})")

    est_K, est_R, est_t, est_C = {}, {}, {}, {}
    gt_K, gt_R, gt_t, gt_C = {}, {}, {}, {}
    for n in names:
        est_K[n] = np.asarray(sol[n]["K"], dtype=np.float64)
        est_R[n] = np.asarray(sol[n]["R"], dtype=np.float64)
        est_t[n] = np.asarray(sol[n]["t"], dtype=np.float64).reshape(3)
        est_C[n] = _cam_center(est_R[n], est_t[n])

        gt_K[n] = np.asarray(gt[n]["K"], dtype=np.float64)
        gt_R[n] = np.asarray(gt[n]["R"], dtype=np.float64)
        gt_t[n] = np.asarray(gt[n]["t"], dtype=np.float64).reshape(3)
        gt_C[n] = _cam_center(gt_R[n], gt_t[n])

    res = _eval_subset(subject, names, missing, sol, est_K, est_R, est_C, gt_K, gt_R, gt_C)
    face_names = [n for n in names if "back" not in n.lower()]
    if len(face_names) >= 2 and len(face_names) < len(names):
        res["face_only"] = _eval_subset(subject, face_names, [], sol, est_K, est_R, est_C, gt_K, gt_R, gt_C)
    return res


def format_report(res: dict[str, Any]) -> str:
    s = res["summary"]
    lines = [
        f"=== cam_error: {s['subject']} ({s['n_views']} views, missing={s['missing_views']}) ===",
        f"  {'view':24s} {'f_est':>7s} {'f_gt':>7s} {'f%':>6s} {'pp_px':>6s} | {'raw_R':>6s} {'raw_C':>7s} | {'se3_R':>6s} {'se3_C':>7s} | {'sim_R':>6s} {'sim_C':>7s}",
    ]
    for n, v in res["per_view"].items():
        lines.append(
            f"  {n:24s} {v['f_est']:7.1f} {v['f_gt']:7.1f} {v['focal_err_pct']:5.2f}% {v['pp_err_px']:6.1f} | "
            f"{v['rot_raw_deg']:5.2f}d {v['center_raw_mm']:6.2f}m | "
            f"{v['rot_se3_deg']:5.2f}d {v['center_se3_mm']:6.2f}m | "
            f"{v['rot_sim3_deg']:5.2f}d {v['center_sim3_mm']:6.2f}m"
        )
    lines.append(
        f"  ALL-VIEWS MEDIAN: f={s['median_focal_err_pct']:.3f}% (max {s['max_focal_err_pct']:.3f}%), pp={s['median_pp_err_px']:.1f}px | "
        f"RAW: R={s['median_rot_raw_deg']:.3f}deg C={s['median_center_raw_mm']:.2f}mm | "
        f"SE3: R={s['median_rot_se3_deg']:.3f}deg C={s['median_center_se3_mm']:.2f}mm | "
        f"SIM3: R={s['median_rot_sim3_deg']:.3f}deg C={s['median_center_sim3_mm']:.2f}mm (scale={s['sim3_scale']:.5f}, err={s['scale_err_pct']:.3f}%)"
    )
    if "face_only" in res:
        fs = res["face_only"]["summary"]
        lines.append(
            f"  FACE-RIG ({fs['n_views']}v) MEDIAN: f={fs['median_focal_err_pct']:.3f}% (max {fs['max_focal_err_pct']:.3f}%), pp={fs['median_pp_err_px']:.1f}px | "
            f"RAW: R={fs['median_rot_raw_deg']:.3f}deg C={fs['median_center_raw_mm']:.2f}mm | "
            f"SE3: R={fs['median_rot_se3_deg']:.3f}deg C={fs['median_center_se3_mm']:.2f}mm | "
            f"SIM3: R={fs['median_rot_sim3_deg']:.3f}deg C={fs['median_center_sim3_mm']:.2f}mm (scale={fs['sim3_scale']:.5f}, err={fs['scale_err_pct']:.3f}%)"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python eval/cam_error.py <subject> <solved.json>")
        sys.exit(2)
    res = evaluate(sys.argv[1], sys.argv[2])
    print(format_report(res))
