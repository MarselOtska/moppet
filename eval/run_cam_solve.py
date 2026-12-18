"""Run cam_solve on one or more synthetic GT subjects (or a ref directory) and evaluate with cam_error.py.

Usage:
    python eval/run_cam_solve.py 2001 2002 2003 2004 2005
    python eval/run_cam_solve.py --out-dir out/cams 2001
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from moppet.fit3d import cam_solve
import cam_error


def solve_synthetic(subject: int, out_dir: pathlib.Path, verbose: bool = True) -> dict:
    d = ROOT / "eval" / "synthetic_gt" / f"gt_{subject}"
    ref_dir = d / "refs"
    images, masks = {}, {}
    for p in sorted(ref_dir.glob("*.png")):
        name = p.stem
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        # Prefer alpha mask from synthetic render if present, otherwise border-bg mask
        alpha_p = d / f"{name}.png"
        if alpha_p.exists():
            rgba = cv2.imread(str(alpha_p), cv2.IMREAD_UNCHANGED)
            m = rgba[..., 3] > 127 if rgba is not None and rgba.ndim == 3 and rgba.shape[2] == 4 else np.ones(im.shape[:2], bool)
        else:
            bg = np.median(np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]], axis=0), axis=0)
            m = np.linalg.norm(im.astype(np.float32) - bg[None, None, :], axis=2) > 12.0
        images[name] = im
        masks[name] = m

    t0 = time.time()
    solved = cam_solve.solve(images, masks, verbose=verbose)
    try:
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    dt = time.time() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"cam_gt_{subject}.json"
    out_path.write_text(json.dumps(solved, indent=2), encoding="utf-8")
    ev = cam_error.evaluate(subject, solved)
    print(f"\n[gt_{subject}] solved {len(solved)}/{len(images)} views in {dt:.1f}s -> {out_path}")
    print(cam_error.format_report(ev))
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subjects", nargs="*", type=int, default=[2001, 2002, 2003, 2004, 2005])
    ap.add_argument("--out-dir", default=str(ROOT / "out" / "cams"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    evs = [solve_synthetic(s, out_dir, verbose=not args.quiet) for s in args.subjects]
    if evs:
        print("\n=== OVERALL MEDIAN ACROSS SUBJECTS ===")
        for label, key in (("ALL-VIEWS", "summary"), ("FACE-RIG ", "face_only")):
            sub = [e[key]["summary"] if key == "face_only" else e[key] for e in evs if key in e]
            if not sub:
                continue
            med_f = float(np.median([x["median_focal_err_pct"] for x in sub]))
            med_r_raw = float(np.median([x["median_rot_raw_deg"] for x in sub]))
            med_c_raw = float(np.median([x["median_center_raw_mm"] for x in sub]))
            med_r_sim = float(np.median([x["median_rot_sim3_deg"] for x in sub]))
            med_c_sim = float(np.median([x["median_center_sim3_mm"] for x in sub]))
            med_r_se3 = float(np.median([x["median_rot_se3_deg"] for x in sub]))
            med_c_se3 = float(np.median([x["median_center_se3_mm"] for x in sub]))
            med_sc = float(np.median([x["scale_err_pct"] for x in sub]))
            print(
                f"  [{label}] focal={med_f:.3f}% (target <=0.5%) | "
                f"RAW: R={med_r_raw:.3f}deg C={med_c_raw:.2f}mm | "
                f"Sim3: R={med_r_sim:.3f}deg (<=0.1), C={med_c_sim:.2f}mm (<=1.5), scale_err={med_sc:.3f}% | "
                f"SE3: R={med_r_se3:.3f}deg, C={med_c_se3:.2f}mm"
            )


if __name__ == "__main__":
    main()
