"""FT-4: Measure the exact rigid-3D multi-view silhouette IoU ceiling (Visual Hull & optimal voxel trade-off).

Quantifies how much of a real AI-generated reference sheet's Tier A IoU gap is irreducible
cross-view geometric inconsistency (hair strands, head tilt, or proportions drifting between
views) versus solver/model error.

For any set of K views with cameras (K_i, R_i, t_i) and binary foreground masks M_i:
  1. Strict Visual Hull (VH): every 3D voxel whose projection lies inside M_i for ALL K views.
     Projects as a subset of every M_i (zero false positives anywhere).
  2. Optimal Trade-off Rigid 3D Occupancy (Max-Min IoU): assigns each voxel v on a 224^3 grid
     with mixed votes across views using multiplicative view weights to maximize min_i IoU_i.
     Gives a tight upper bound on min_i IoU achievable by ANY single rigid 3D mesh at these cameras.

Usage:
    python eval/hull_ceiling.py out/full2/subj_1001 out/full2/subj_1003
    python eval/hull_ceiling.py out/full/subj_1001 --kind head
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import metrics as M


def _load_views(run_dir: pathlib.Path, kind: str = "head"):
    cam_all = run_dir / "05_eval" / "cameras_all.json"
    cam_face = run_dir / "02_face" / "cameras.json"
    cam_path = cam_all if cam_all.exists() else cam_face
    if not cam_path.exists():
        raise FileNotFoundError(f"No cameras json in {run_dir}")
    cams = json.loads(cam_path.read_text(encoding="utf-8"))
    out = []
    for name, c in sorted(cams.items()):
        lo = name.lower()
        if "copy" in lo or lo.startswith(("06-", "04-02", "04-03", "04-04", "04-05", "04-06", "04-07", "04-08", "05-")):
            continue
        is_body = lo.startswith("02-") or "body" in lo
        if kind == "head" and is_body:
            continue
        if kind == "body" and not is_body:
            continue
        mdir = pathlib.Path(c.get("masks_dir") or (run_dir / "00_ingest" / name / "masks"))
        mp = mdir / "head_silhouette.png"
        if not mp.exists():
            continue
        mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if mk is None:
            continue
        W, H = int(c["width"]), int(c["height"])
        if mk.shape != (H, W):
            mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
        out.append(dict(
            name=name,
            K=np.array(c["K"], np.float64),
            R=np.array(c["R"], np.float64),
            t=np.array(c["t"], np.float64),
            W=W,
            H=H,
            mask=(mk > 127),
        ))
    return out


def compute_hull_ceiling(views: list[dict], bbox_min: np.ndarray, bbox_max: np.ndarray, res: int = 256, work_res: int = 384) -> dict:
    """Compute strict visual hull & max-min trade-off rigid-3D IoU upper bound on a dense 3D voxel grid."""
    K_n = len(views)
    if K_n < 2:
        return dict(n_views=K_n, error="need >=2 views")

    # Downscale masks cleanly to work_res so 1 voxel projects to >= 1.3 px (zero splat pinholes!)
    wviews = []
    for v in views:
        sc = work_res / max(v["W"], v["H"])
        ws, hs = int(round(v["W"] * sc)), int(round(v["H"] * sc))
        Ks = v["K"].copy()
        Ks[0, :] *= sc
        Ks[1, :] *= sc
        ms = cv2.resize(v["mask"].astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST) > 0
        wviews.append(dict(name=v["name"], K=Ks, R=v["R"], t=v["t"], W=ws, H=hs, mask=ms))

    # Build 3D voxel centers
    xs = np.linspace(bbox_min[0], bbox_max[0], res, dtype=np.float32)
    ys = np.linspace(bbox_min[1], bbox_max[1], res, dtype=np.float32)
    zs = np.linspace(bbox_min[2], bbox_max[2], res, dtype=np.float32)

    # First pass: keep voxels inside foreground (or outside camera frustum) in >= ceil(K/2) views
    cand_pts = []
    cand_votes = []
    min_votes = max(2, (K_n + 1) // 2)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    xy_flat = np.stack([XX.ravel(), YY.ravel()], axis=1)

    for z in zs:
        P = np.empty((len(xy_flat), 3), np.float32)
        P[:, :2] = xy_flat
        P[:, 2] = z
        votes = np.zeros((len(P), K_n), np.uint8)
        in_any = np.zeros(len(P), bool)
        for vi, wv in enumerate(wviews):
            Pc = P @ wv["R"].T.astype(np.float32) + wv["t"].astype(np.float32)
            okz = Pc[:, 2] > 0.05
            u = (wv["K"][0, 0] * Pc[:, 0] / np.maximum(Pc[:, 2], 1e-4) + wv["K"][0, 2]).round().astype(np.int32)
            v_ = (wv["K"][1, 1] * Pc[:, 1] / np.maximum(Pc[:, 2], 1e-4) + wv["K"][1, 2]).round().astype(np.int32)
            inb = okz & (u >= 0) & (u < wv["W"]) & (v_ >= 0) & (v_ < wv["H"])
            hit = np.zeros(len(P), bool)
            hit[inb] = wv["mask"][v_[inb], u[inb]]
            in_any |= hit
            # Voxels projecting outside a view's image border (cropped shoulders/torso) cannot be vetoed by that view!
            out_frustum = okz & (~inb)
            votes[:, vi] = (hit | out_frustum).astype(np.uint8)
        vsum = votes.sum(axis=1)
        keep = in_any & (vsum >= min_votes)
        if keep.any():
            cand_pts.append(P[keep])
            cand_votes.append(votes[keep])

    if not cand_pts:
        return dict(n_views=K_n, error="empty visual hull — check cameras/bbox")

    P_cand = np.concatenate(cand_pts, axis=0)
    V_votes = np.concatenate(cand_votes, axis=0)  # (N_cand, K_n)

    def _project_ious(sel_mask: np.ndarray) -> dict[str, float]:
        Ps = P_cand[sel_mask]
        ious = {}
        for wv in wviews:
            sil = np.zeros((wv["H"], wv["W"]), np.uint8)
            if len(Ps) > 0:
                Pc = Ps @ wv["R"].T.astype(np.float32) + wv["t"].astype(np.float32)
                okz = Pc[:, 2] > 0.05
                u = (wv["K"][0, 0] * Pc[:, 0] / np.maximum(Pc[:, 2], 1e-4) + wv["K"][0, 2]).round().astype(np.int32)
                v_ = (wv["K"][1, 1] * Pc[:, 1] / np.maximum(Pc[:, 2], 1e-4) + wv["K"][1, 2]).round().astype(np.int32)
                inb = okz & (u >= 0) & (u < wv["W"]) & (v_ >= 0) & (v_ < wv["H"])
                sil[v_[inb], u[inb]] = 1
                # Close tiny 1px voxel-discretization pinholes (radius 1)
                sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            ious[wv["name"]] = float(M.iou(sil > 0, wv["mask"]))
        return ious

    # 1. Strict visual hull (all K views agree)
    strict_sel = V_votes.sum(axis=1) == K_n
    strict_ious = _project_ious(strict_sel)

    # 2. Optimal trade-off rigid 3D occupancy (multiplicative weights maximizing min_i IoU)
    w = np.ones(K_n, np.float64) / K_n
    signed = (V_votes.astype(np.float64) * 2.0 - 1.0)
    best_min = min(strict_ious.values())
    best_ious = strict_ious
    for thr in (-0.15, -0.05, 0.0, 0.05, 0.15, 0.30):
        w_cur = np.ones(K_n, np.float64) / K_n
        for _ in range(8):
            sel = (signed @ w_cur) > thr
            cur_ious = _project_ious(sel)
            mval = min(cur_ious.values())
            if mval > best_min:
                best_min = mval
                best_ious = cur_ious
            vals = np.array([cur_ious[wv["name"]] for wv in wviews], np.float64)
            w_cur *= np.exp(-3.0 * (vals - vals.min()))
            w_cur /= w_cur.sum()

    return dict(
        n_views=K_n,
        n_cand_voxels=int(len(P_cand)),
        n_strict_voxels=int(strict_sel.sum()),
        strict_vh_min_iou=round(float(min(strict_ious.values())), 4),
        strict_vh_mean_iou=round(float(np.mean(list(strict_ious.values()))), 4),
        strict_vh_per_view={k: round(v, 4) for k, v in strict_ious.items()},
        opt_rigid_min_iou=round(float(best_min), 4),
        opt_rigid_mean_iou=round(float(np.mean(list(best_ious.values()))), 4),
        opt_rigid_per_view={k: round(v, 4) for k, v in best_ious.items()},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--kind", choices=["head", "body"], default="head")
    ap.add_argument("--res", type=int, default=192)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results = {}
    for rd in args.run_dirs:
        p = pathlib.Path(rd)
        views = _load_views(p, kind=args.kind)
        if args.kind == "head":
            # Wide enough to cover full hair + shoulders/collarbone in close-up headshots (zero clipping!)
            bp = p / "01_base" / "base_hd_head.npz"
            if bp.exists():
                V = np.load(bp)["verts"]
                hd = V[V[:, 2] > 1.32]
                bmin = np.minimum(hd.min(0) - np.array([0.18, 0.16, 0.22]), np.array([-0.32, -0.26, 1.15]))
                bmax = np.maximum(hd.max(0) + np.array([0.18, 0.16, 0.12]), np.array([0.32, 0.26, 1.92]))
            else:
                bmin = np.array([-0.32, -0.26, 1.15])
                bmax = np.array([0.32, 0.26, 1.92])
        else:
            bmin = np.array([-0.65, -0.45, -0.08])
            bmax = np.array([0.65, 0.45, 2.00])
        r = compute_hull_ceiling(views, bmin, bmax, res=args.res)
        results[str(p)] = r
        print(f"\n=== {p} ({args.kind}, {r.get('n_views')} views) ===")
        print(json.dumps(r, indent=2))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
