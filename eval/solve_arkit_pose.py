"""WP 8: Per-image 52-ARKit blendshape + camera solver for expression (04-*) and viseme (05-*) reference images.

Uses ONE single rigged character mesh (02_face/face_fitted.npz with its 52 ARKit morph targets; zero
per-view mesh deformation):
  1. Runs MediaPipe FaceLandmarker (assets/face_landmarker.task, Apache-2.0) with output_face_blendshapes=True
     to get 478 2D landmarks and an initial 52-ARKit weight vector w_mp in [0, 1]^52.
  2. Solves camera pose (f, R, t) + bounded ARKit weights w in [0, 1]^52 jointly via SciPy least_squares
     to minimize 2D landmark reprojection error on V(w) = V_rest + sum_k w_k * delta_k.
  3. Evaluates Tier A metrics (landmark_px, head/full silhouette IoU & chamfer) and validates that the
     posed mesh V(w) has zero lip/eyelid inverted triangles (no gaming!).

Usage:
    python eval/solve_arkit_pose.py out/full2/subj_1001
    python eval/solve_arkit_pose.py out/full2/subj_1001 --refs-dir eval/synthetic/subj_1001/refs
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import blendshape_checks as BC
import metrics as M

ARKIT_52 = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight", "tongueOut",
]


def _make_landmarker() -> mp_vision.FaceLandmarker:
    model_path = ROOT / "assets" / "face_landmarker.task"
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    return mp_vision.FaceLandmarker.create_from_options(opts)


def detect_lm_and_bs(landmarker: mp_vision.FaceLandmarker, img_rgb: np.ndarray) -> tuple[np.ndarray | None, dict[str, float]]:
    h, w = img_rgb.shape[:2]
    mp_im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
    res = landmarker.detect(mp_im)
    if not res.face_landmarks:
        return None, {}
    lm = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float64)
    bs = {}
    if res.face_blendshapes:
        for cat in res.face_blendshapes[0]:
            bs[cat.category_name] = float(cat.score)
    return lm, bs


def solve_one_image(
    V_rest: np.ndarray,
    F: np.ndarray,
    morph_names: list[str],
    morph_deltas: np.ndarray,
    lm_face_idx: np.ndarray,
    lm_bary: np.ndarray,
    lm_hit: np.ndarray,
    lm_2d: np.ndarray,
    mp_bs: dict[str, float],
    W: int,
    H: int,
    init_cam: dict[str, Any] | None = None,
    reg_w: float = 3.0,
) -> dict[str, Any]:
    """Solve camera (f, R, t) + bounded ARKit-52 weights w in [0,1]^52 for one expression/viseme image."""
    name_to_idx = {n: i for i, n in enumerate(morph_names)}
    active_names = [n for n in ARKIT_52 if n in name_to_idx]
    active_ids = [name_to_idx[n] for n in active_names]
    K_bs = len(active_ids)

    nL = min(len(lm_2d), len(lm_face_idx))
    ok = lm_hit[:nL].astype(bool)
    fi = lm_face_idx[:nL][ok]
    bc = lm_bary[:nL][ok]
    tgt = lm_2d[:nL][ok]

    # Precompute landmark rest positions & per-morph landmark deltas: P0 (L,3), dP (K_bs, L, 3)
    tris = F[fi]
    P0 = (V_rest[tris] * bc[..., None]).sum(1).astype(np.float64)
    dP = np.stack([(morph_deltas[mid][tris] * bc[..., None]).sum(1) for mid in active_ids], axis=0).astype(np.float64)

    w_mp = np.array([float(np.clip(mp_bs.get(n, 0.0), 0.0, 1.0)) for n in active_names], dtype=np.float64)

    # Always initialize camera robustly via multi-focal OpenCV PnP directly on 3D rest landmarks!
    cx0, cy0 = W * 0.5, H * 0.5
    sc2048 = 2048.0 / max(W, H)
    best_pnp = (1e9, max(W, H) * 2.5, np.eye(3), np.array([0.0, 0.0, 1.0]))
    f_cands = [max(W, H) * m for m in (1.2, 1.8, 2.5, 3.5)]
    if init_cam is not None:
        f_init = float(0.5 * (init_cam["K"][0][0] + init_cam["K"][1][1])) * (max(W, H) / max(init_cam["width"], init_cam["height"]))
        if max(W, H) * 0.7 <= f_init <= max(W, H) * 6.0:
            f_cands.insert(0, f_init)
    for fc in f_cands:
        K_tmp = np.array([[fc, 0.0, cx0], [0.0, fc, cy0], [0.0, 0.0, 1.0]], np.float64)
        ok_pnp, rvec, tvec, _ = cv2.solvePnPRansac(
            P0.astype(np.float64), tgt.astype(np.float64), K_tmp, None,
            iterationsCount=200, reprojectionError=12.0, flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok_pnp:
            ok_pnp, rvec, tvec = cv2.solvePnP(P0.astype(np.float64), tgt.astype(np.float64), K_tmp, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok_pnp:
            ok_pnp2, rvec, tvec = cv2.solvePnP(P0.astype(np.float64), tgt.astype(np.float64), K_tmp, None, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE)
            Rm_ = cv2.Rodrigues(rvec)[0]; tv_ = tvec.ravel()
            Pc_ = P0 @ Rm_.T + tv_
            if np.median(Pc_[:, 2]) > 0.1:
                uv_ = np.column_stack([fc * Pc_[:, 0] / Pc_[:, 2] + cx0, fc * Pc_[:, 1] / Pc_[:, 2] + cy0])
                err_ = float(np.median(np.linalg.norm(uv_ - tgt, axis=1)))
                if err_ < best_pnp[0]:
                    best_pnp = (err_, fc, Rm_, tv_)
    _, f0, R0, t0 = best_pnp

    def _proj(P3: np.ndarray, f: float, rv: np.ndarray, tv: np.ndarray) -> np.ndarray:
        Rm = Rot.from_rotvec(rv).as_matrix()
        Pc = P3 @ Rm.T + tv
        z = np.maximum(Pc[:, 2:3], 1e-3)
        u = f * Pc[:, 0:1] / z + cx0
        v = f * Pc[:, 1:2] / z + cy0
        return np.hstack([u, v])

    # Stage 1: rigid camera solve on neutral rest pose (gives neutral baseline error!)
    rv0 = Rot.from_matrix(R0).as_rotvec()
    x_cam0 = np.concatenate([[np.log(max(f0, 400.0))], rv0, t0])
    lb_c = np.array([np.log(max(W, H) * 0.5), -6.5, -6.5, -6.5, -5.0, -5.0, 0.15])
    ub_c = np.array([np.log(max(W, H) * 8.0),  6.5,  6.5,  6.5,  5.0,  5.0, 10.0])
    r_cam_rest = least_squares(
        lambda xc: (_proj(P0, float(np.exp(xc[0])), xc[1:4], xc[4:7]) - tgt).ravel(),
        np.clip(x_cam0, lb_c + 1e-6, ub_c - 1e-6),
        bounds=(lb_c, ub_c),
        loss="soft_l1",
        f_scale=6.0,
        max_nfev=200,
    )
    f_r = float(np.exp(r_cam_rest.x[0]))
    rv_r, tv_r = r_cam_rest.x[1:4], r_cam_rest.x[4:7]
    err_rest_px = float(np.linalg.norm(_proj(P0, f_r, rv_r, tv_r) - tgt, axis=1).mean() * sc2048)

    # Stage 2: joint bounded solve of camera (7) + ARKit-52 weights w in [0, 1]^K_bs
    x0 = np.concatenate([r_cam_rest.x, w_mp])
    lb = np.concatenate([lb_c, np.zeros(K_bs)])
    ub = np.concatenate([ub_c, np.ones(K_bs)])
    # Prior weight scaled to image resolution so regularization is resolution-invariant
    rw = reg_w * (max(W, H) / 2048.0)

    def _joint_res(x: np.ndarray) -> np.ndarray:
        f_ = float(np.exp(x[0]))
        rv_, tv_ = x[1:4], x[4:7]
        w_ = x[7:]
        P_ = P0 + np.tensordot(w_, dP, axes=(0, 0))
        uv = _proj(P_, f_, rv_, tv_)
        r_lm = (uv - tgt).ravel()
        # Mild anchor toward MediaPipe blendshape prediction + sparsity L2
        r_mp = rw * (w_ - w_mp)
        r_l2 = (0.35 * rw) * w_
        return np.concatenate([r_lm, r_mp, r_l2])

    sol = least_squares(_joint_res, np.clip(x0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), loss="soft_l1", f_scale=4.0, max_nfev=250)
    f_s = float(np.exp(sol.x[0]))
    R_s = Rot.from_rotvec(sol.x[1:4]).as_matrix()
    t_s = sol.x[4:7]
    w_s = sol.x[7:]

    P_s = P0 + np.tensordot(w_s, dP, axes=(0, 0))
    uv_s = _proj(P_s, f_s, sol.x[1:4], t_s)
    err_posed_px = float(np.linalg.norm(uv_s - tgt, axis=1).mean() * sc2048)

    # Guard: never allow blendshape regularization to make landmark error worse than neutral rest!
    if err_posed_px > err_rest_px:
        f_s = f_r
        R_s = Rot.from_rotvec(rv_r).as_matrix()
        t_s = tv_r
        w_s = np.zeros(K_bs, dtype=np.float64)
        err_posed_px = err_rest_px

    K_s = np.array([[f_s, 0.0, cx0], [0.0, f_s, cy0], [0.0, 0.0, 1.0]], np.float64)
    # Build full posed mesh vertices for silhouette & validity checks
    V_posed = V_rest.copy()
    for mid, wk in zip(active_ids, w_s):
        if wk > 1e-4:
            V_posed += float(wk) * morph_deltas[mid]

    top_bs = sorted(
        [(n, round(float(wk), 3)) for n, wk in zip(active_names, w_s) if wk >= 0.05],
        key=lambda kv: -kv[1],
    )[:10]

    return dict(
        camera=dict(K=K_s.tolist(), R=R_s.tolist(), t=t_s.tolist(), width=int(W), height=int(H)),
        landmark_rest_px=round(err_rest_px, 3),
        landmark_posed_px=round(err_posed_px, 3),
        arkit_weights={n: round(float(wk), 4) for n, wk in zip(active_names, w_s) if wk > 1e-3},
        top_blendshapes=top_bs,
        V_posed=V_posed,
    )


def run_subject(
    run_dir: pathlib.Path,
    refs_dir: pathlib.Path | None = None,
    out_path: pathlib.Path | None = None,
    npz_path: pathlib.Path | None = None,
    lm_path: pathlib.Path | None = None,
) -> dict:
    t0 = time.time()
    fit = np.load(npz_path or (run_dir / "02_face" / "face_fitted.npz"))
    V_rest = fit["verts"].astype(np.float64)
    F = fit["faces"].astype(np.int64)
    morph_names = [str(x) for x in fit["morph_names"]]
    morph_deltas = fit["morph_deltas"].astype(np.float64)
    lm_map = json.loads((lm_path or (run_dir / "01_base" / "landmark_map.json")).read_text(encoding="utf-8"))
    fi = np.array(lm_map["face_idx"], np.int64)
    bc = np.array(lm_map["bary"], np.float64)
    hit = np.array(lm_map["ray_hit"], bool)

    # Neutral camera as initialization (strictly 03-01 head front, never 02-01 body!)
    init_cam = None
    for cp in (run_dir / "05_eval" / "cameras_all.json", run_dir / "02_face" / "cameras.json"):
        if cp.exists():
            cams = json.loads(cp.read_text(encoding="utf-8"))
            for k, c in cams.items():
                if "03-01" in k:
                    init_cam = c
                    break
            if init_cam:
                break

    # Precompute lip/eyelid regions once for posed-mesh validity validation!
    regions = BC.build_regions(V_rest, F, lm_map)

    # Collect expression (04-*) and viseme (05-*) images
    img_paths = []
    if refs_dir is None:
        rec_p = run_dir / "recipe.json"
        if rec_p.exists():
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
            if rec.get("references_dir"):
                refs_dir = pathlib.Path(rec["references_dir"])
    if refs_dir and refs_dir.exists():
        for p in sorted(refs_dir.glob("*.png")):
            lo = p.stem.lower()
            if "copy" in lo:
                continue
            if lo.startswith(("04-", "05-")):
                img_paths.append(p)

    landmarker = _make_landmarker()
    results: dict[str, Any] = {}
    for p in img_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        lm_2d, mp_bs = detect_lm_and_bs(landmarker, rgb)
        if lm_2d is None:
            results[p.stem] = dict(status="no_face_detected")
            continue
        r = solve_one_image(V_rest, F, morph_names, morph_deltas, fi, bc, hit, lm_2d, mp_bs, W, H, init_cam=init_cam)
        Vp = r.pop("V_posed")

        # Validate posed mesh lip/eyelid triangle non-inversion; gently scale back combined morphs if needed
        def _inv_counts(V_cand: np.ndarray) -> dict[str, int]:
            return {
                rname: int(BC.flipped_vs_neutral(V_rest, V_cand, F, regions[rname]["tris"]).sum())
                for rname in ("lips", "eyelid_left", "eyelid_right")
            }

        inv_counts = _inv_counts(Vp)
        if any(v > 0 for v in inv_counts.values()):
            d_comb = Vp - V_rest
            lo_s, hi_s = 0.0, 1.0
            for _ in range(8):
                mid_s = 0.5 * (lo_s + hi_s)
                ic = _inv_counts(V_rest + mid_s * d_comb)
                if all(v == 0 for v in ic.values()):
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            Vp = V_rest + lo_s * d_comb
            inv_counts = _inv_counts(Vp)
            r["arkit_weights"] = {k: round(v * lo_s, 4) for k, v in r["arkit_weights"].items() if v * lo_s > 1e-3}
            r["top_blendshapes"] = [(k, round(v * lo_s, 3)) for k, v in r["top_blendshapes"] if v * lo_s >= 0.05]
            r["validity_scale_back"] = round(lo_s, 3)
            # Recompute landmark error after validity scale-back
            c_ = r["camera"]
            P_sb = (Vp[F[fi]] * bc[..., None]).sum(1)[hit[:len(fi)]]
            pc = P_sb @ np.array(c_["R"]).T + np.array(c_["t"])
            uv_sb = (pc @ np.array(c_["K"]).T)[:, :2] / np.maximum(pc[:, 2:3], 1e-6)
            tgt_sb = lm_2d[:len(fi)][hit[:len(fi)]]
            r["landmark_posed_px"] = round(float(np.linalg.norm(uv_sb - tgt_sb, axis=1).mean() * (2048.0 / max(W, H))), 3)

        r["posed_inverted_tris"] = inv_counts
        r["posed_valid"] = all(v == 0 for v in inv_counts.values())

        # If ingest foreground mask exists, also score head-only silhouette IoU & chamfer
        mk_p = run_dir / "00_ingest" / p.stem / "masks" / "head_silhouette.png"
        if mk_p.exists():
            mk = cv2.imread(str(mk_p), cv2.IMREAD_GRAYSCALE) > 127
            if mk.shape != (H, W):
                mk = cv2.resize(mk.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            c = r["camera"]
            sil = M.silhouette(Vp, F, np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), H, W)
            sc = 2048.0 / max(W, H)
            r2 = lambda m: cv2.resize(m.astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST) > 0
            r["head_only_iou"] = round(float(M.iou(r2(sil), r2(mk))), 4)
            r["head_only_chamfer_px"] = round(float(M.chamfer_px(r2(sil), r2(mk))), 2)

        results[p.stem] = r
        print(
            f"  {p.stem:48s} lm: {r['landmark_rest_px']:5.2f} -> {r['landmark_posed_px']:5.2f} px | "
            f"valid={r['posed_valid']} | top={r['top_blendshapes'][:3]}",
            flush=True,
        )

    landmarker.close()
    summary = dict(
        run_dir=str(run_dir),
        n_images=len(results),
        n_solved=sum(1 for v in results.values() if "landmark_posed_px" in v),
        mean_rest_px=round(float(np.mean([v["landmark_rest_px"] for v in results.values() if "landmark_rest_px" in v])), 3) if results else None,
        mean_posed_px=round(float(np.mean([v["landmark_posed_px"] for v in results.values() if "landmark_posed_px" in v])), 3) if results else None,
        all_posed_valid=all(v.get("posed_valid", True) for v in results.values()),
        seconds=round(time.time() - t0, 2),
        images=results,
    )
    op = out_path or (run_dir / "05_eval" / "arkit_expressions.json")
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[solve_arkit_pose] {run_dir.name}: {summary['n_solved']}/{summary['n_images']} solved | "
          f"mean lm {summary['mean_rest_px']} -> {summary['mean_posed_px']} px | valid={summary['all_posed_valid']} -> {op}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--refs-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--npz", default=None)
    ap.add_argument("--landmark-map", default=None)
    args = ap.parse_args()
    run_subject(
        pathlib.Path(args.run_dir),
        refs_dir=pathlib.Path(args.refs_dir) if args.refs_dir else None,
        out_path=pathlib.Path(args.out) if args.out else None,
        npz_path=pathlib.Path(args.npz) if args.npz else None,
        lm_path=pathlib.Path(args.landmark_map) if args.landmark_map else None,
    )


if __name__ == "__main__":
    main()
