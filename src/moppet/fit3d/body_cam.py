"""Camera solve for full-body (and any non-head-fitted) views from the reference silhouette.
Only a silhouette is available for these views (no usable face landmarks), so the camera is an orbit camera about the body: look-at target on the
vertical axis, yaw (prior from the view kind, refined), distance, focal and a small image shift, maximising mask IoU against the character silhouette."""
import numpy as np, cv2
from scipy.optimize import minimize

YAW_PRIOR = {"front": 0.0, "body_front": 0.0, "body_profile": 90.0, "three_quarter_right": 45.0, "three_quarter_left": -45.0, "profile_right": 90.0, "profile_left": -90.0,
             "back": 180.0, "three_quarter_back_right": 135.0, "three_quarter_back_left": -135.0}


def look_at(c, target, up=(0, 0, 1.0)):
    fwd = np.asarray(target, float) - c; fwd /= np.linalg.norm(fwd); up = np.asarray(up, float)
    right = np.cross(fwd, up); right /= np.linalg.norm(right); down = np.cross(fwd, right)
    R = np.stack([right, down, fwd]); return R, -R @ c


def camera_from_params(p, W, H, zc=None):
    """p = [log f_rel, yaw_deg, log dist, sx, zc] -> K, R, t.  f in units of image height; sx image-width fraction shift; zc = look-at height (m)."""
    f = np.exp(p[0]) * H; yaw = np.radians(p[1]); d = np.exp(p[2]); z = p[4] if zc is None else zc
    c = np.array([-np.sin(yaw) * d, -np.cos(yaw) * d, z]); R, t = look_at(c, (0, 0, z))
    K = np.array([[f, 0, W / 2 + p[3] * W], [0, f, H / 2], [0, 0, 1.0]])
    return K, R, t


def _sil(V, F, K, R, t, h, w):
    pc = V @ R.T + t; z = pc[:, 2]; uv = (pc @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    tri = uv[F]; ok = (z[F] > 0.05).all(1); img = np.zeros((h, w), np.uint8)
    for q in np.round(tri[ok] * 16).astype(np.int32): cv2.fillConvexPoly(img, q, 255, lineType=cv2.LINE_8, shift=4)
    return img > 127


def solve_body_camera(V, F, ref, kind, log=print, scale=0.25, max_tri=6000, zc=None, yaw_prior=None, is_head=None):
    """V (N,3) Z-up metres, F (M,3), ref bool mask (H,W). Returns dict(K,R,t,width,height,iou).
    The look-at height is free: the vertical placement of a head close-up (look-at near the head) and of a full-body view (look-at near mid-body)
    both follow from the mask. Perspective f is weakly determined by a silhouette alone (f and distance trade off): a soft prior keeps it in a plausible range."""
    H, W = ref.shape; s = scale; h, w = int(H * s), int(W * s)
    refs = cv2.resize(ref.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
    ys, xs = np.nonzero(refs)
    if len(ys) < 50: raise RuntimeError("empty reference mask")
    Fs = F[np.random.default_rng(0).permutation(len(F))[:max_tri]] if len(F) > max_tri else F
    z0, z1 = float(V[:, 2].min()), float(V[:, 2].max()); hgt = z1 - z0
    yaw0 = YAW_PRIOR.get(kind, 0.0) if yaw_prior is None else yaw_prior
    bh = (ys.max() - ys.min() + 1) / h                     # figure height as image fraction
    if is_head is True:
        body_like = False
    elif is_head is False:
        body_like = True
    else:
        body_like = (bh > 0.65 and (xs.max() - xs.min() + 1) / w < 0.72) or kind in ("body_front", "body_profile")
    def cost(p):
        K, R, t = camera_from_params(p, w, h); sil = _sil(V, Fs, K, R, t, h, w)
        u = (sil | refs).sum(); return 1.0 - ((sil & refs).sum() / u if u else 0.0) + 0.002 * (p[0] - np.log(1.4)) ** 2 + 4e-4 * (p[1] - yaw0) ** 2 + 6.0 * max(0.0, 0.5 - np.exp(p[2])) ** 2
    best = None
    zs = (z0 + 0.52 * hgt,) if body_like else (z1 - 0.10, z1 - 0.28)          # look-at height inits: mid-body, or head / head+shoulders
    for zi in zs:
        for fr in ((0.9, 1.4, 2.4) if body_like else (1.0, 1.8, 3.0)):
            ext = hgt if body_like else 0.36                                     # metres visible vertically (body / head+neck)
            d0 = fr * ext / max(bh if body_like else 0.85, 1e-3)
            for dy in (0.0, -18.0, 18.0):                                         # yaw restarts: the silhouette of a head with hair has several local optima in yaw
                p0 = np.array([np.log(fr), yaw0 + dy, np.log(d0), xs.mean() / w - 0.5, zi])
                r = minimize(cost, p0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=260))
                if best is None or r.fun < best.fun: best = r
    p = best.x; p[1] = ((p[1] - yaw0 + 180) % 360) - 180 + yaw0
    K, R, t = camera_from_params(p, W, H); sil = _sil(V, F, K, R, t, H, W)
    iou = float((sil & ref).sum() / max((sil | ref).sum(), 1))
    log(f"body camera {kind}: iou {iou:.3f} f={K[0, 0]:.0f} dist={np.exp(p[2]):.2f} yaw={p[1]:.1f} look_z={p[4]:.2f}")
    return dict(K=K.tolist(), R=R.tolist(), t=t.tolist(), width=W, height=H, iou=iou)


def refine_pose_by_landmarks(K, R0, t0, P3, lm2d, ok, iters=1):
    """Robust 6-DoF pose refinement (focal fixed) of a head camera from the visible 2D face landmarks: the silhouette orbit of a head view is anchored by the
    hair volume (not a face feature) and can leave the face 100-200 px off, while the landmarks pin the pose of the face itself. Returns (R, t, median_px_before, median_px_after)."""
    from scipy.optimize import least_squares
    idx = np.where(ok[: len(lm2d)])[0]
    if len(idx) < 60: return None
    K = np.asarray(K); R0 = np.asarray(R0); t0 = np.asarray(t0)
    def pose(p): return cv2.Rodrigues(p[:3])[0] @ R0, p[3:6] + t0
    def err(R, t):
        pc = P3[idx] @ R.T + t; uv = pc @ K.T; uv = uv[:, :2] / uv[:, 2:3]; return np.linalg.norm(uv - lm2d[idx], axis=1)
    before = float(np.median(err(R0, t0)))
    r = least_squares(lambda p: np.clip(err(*pose(p)), 0, 60), np.zeros(6), loss="soft_l1", f_scale=8, x_scale=[0.05] * 6)
    R, t = pose(r.x)
    return R, t, before, float(np.median(err(R, t)))


def solve_run_cameras(run_dir, log=print, kinds_only_unsolved=True):
    """Solve silhouette-orbit cameras for every view of a pipeline run that has a reference mask and a viewing-direction kind but no landmark-solved
    camera (full-body views, head profile/back views, 3/4-back views). Writes <run>/05_eval/cameras_all.json = 02_face/cameras.json (landmark-solved
    views untouched) + the new cameras (method='silhouette_orbit', with the achieved mask IoU). Uses the final character glb (hair included)."""
    import json, pathlib, trimesh
    run = pathlib.Path(run_dir); audit = json.load(open(run / "00_ingest/audit.json")); cams = json.load(open(run / "02_face/cameras.json"))
    glb = next((g for g in (run / "04_hair/character_final.glb", run / "03_skin/skin_baked.glb", run / "02_face/face_fitted.glb") if g.exists()), None)
    if glb is None: raise FileNotFoundError("no character glb in run")
    sc = trimesh.load(str(glb)); Vs, Fs, off = [], [], 0
    for n, g in sc.geometry.items():
        v = np.asarray(g.vertices, np.float64); Vs.append(np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)); Fs.append(np.asarray(g.faces) + off); off += len(v)
    V, F = np.concatenate(Vs), np.concatenate(Fs); out = dict(cams); solved = {}
    P3 = lm_ok = None
    try:
        lmj = json.load(open(run / "01_base/landmark_map.json")); q = np.load(run / "02_face/face_fitted.npz"); fi = np.array(lmj["face_idx"]); bc = np.array(lmj["bary"])
        P3 = (q["verts"][q["faces"][fi]] * bc[..., None]).sum(1); lm_ok = np.array(lmj["ray_hit"], bool)
    except Exception as e: log(f"landmark map unavailable for pose refine: {e}")
    for v in audit["views"]:
        name, kind = v["name"], v["kind"]
        if kind not in YAW_PRIOR or kind == "eye_closeup": continue
        if "copy" in name.lower(): continue
        low_n = name.lower()
        if low_n.startswith(("04-", "05-", "06-")): continue
        # W-108: Never trust uncalibrated `canonical_portrait` guesses; re-solve them from silhouettes!
        if name in cams and cams[name].get("method") in ("pnp_landmarks", "profile_calibrated", "known_camera", "silhouette_orbit+landmarks"): continue
        mp = pathlib.Path(v["masks_dir"]) / "head_silhouette.png"
        if not mp.exists(): continue
        ref = cv2.imread(str(mp), 0) > 127
        if ref.sum() < 500: continue
        is_head_v = (
            (low_n.startswith(("01-", "03-")) or "head" in low_n)
            and not low_n.startswith("02-")
            and "body" not in low_n
            and kind not in ("body_front", "body_profile")
        )
        try: r = solve_body_camera(V, F, ref, kind, log=log, is_head=(True if is_head_v else None))
        except Exception as e: log(f"body camera failed for {name}: {e}"); continue
        out[name] = dict(name=name, kind=kind, image_path=v["image_path"], method="silhouette_orbit", masks_dir=v["masks_dir"], **r); solved[name] = round(r["iou"], 3)
        if P3 is not None and v.get("landmarks_path") and pathlib.Path(v["landmarks_path"]).exists() and "head" in name.lower():
            try:
                rl = np.load(v["landmarks_path"])[: len(P3)].astype(np.float64)
                if rl.max() <= 1.5: rl = rl * [r["width"], r["height"]]
                rf = refine_pose_by_landmarks(r["K"], r["R"], r["t"], P3, rl, lm_ok)
                if rf is not None and rf[3] < 0.5 * rf[2]:
                    K_, R_, t_ = np.array(r["K"]), rf[0], rf[1]; ref_ = cv2.imread(str(mp), 0) > 127
                    sil_ = _sil(V, F, K_, R_, t_, ref_.shape[0], ref_.shape[1]); iou_ = float((sil_ & ref_).sum() / max((sil_ | ref_).sum(), 1))
                    if iou_ >= r["iou"] - 0.05:
                        out[name].update(R=R_.tolist(), t=t_.tolist(), iou=iou_, method="silhouette_orbit+landmarks"); solved[name] = round(iou_, 3)
                        log(f"head camera {name}: landmark refine median {rf[2]:.0f} -> {rf[3]:.0f} px, iou {r['iou']:.3f} -> {iou_:.3f}")
            except Exception as e: log(f"landmark pose refine failed for {name}: {e}")
    (run / "05_eval").mkdir(exist_ok=True); json.dump(out, open(run / "05_eval/cameras_all.json", "w"))
    return solved


if __name__ == "__main__":
    import sys; print(solve_run_cameras(sys.argv[1]))
