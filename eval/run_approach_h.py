"""Approach H (guided plane-sweep NCC + spectral LSQ). Usage: run_approach_h.py <tag> <subjects...>   ORA in tag = true cameras (only mode wired so far)."""
import sys, json, os, pathlib, numpy as np, cv2
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"src"))
from moppet.fit3d import sweep_fit
def run(s, tag, init="A", **kw):
    a = root/f"out/A_gt_{s}"; o = root/f"out/{tag}{s}"; (o/"02_face").mkdir(parents=True, exist_ok=True)
    base = np.load(a/"01_base/base_hd_head.npz", allow_pickle=True); V0, F, hw = base["verts"].astype(np.float64), base["faces"], base["head_weight"]
    if init == "A": V0 = np.load(a/"02_face/face_fitted.npz")["verts"].astype(np.float64)
    d = root/f"eval/synthetic_gt/gt_{s}"; cj = json.load(open(d/"cameras_gt.json"))
    if os.environ.get("CAMS"):    # SOLVED cameras (image-only, e.g. out/cams/cam_gt_{s}.json): register the template into their frame by Sim(3) landmark reprojection
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation as Rot
        cj = json.load(open(os.environ["CAMS"].format(s=s)))
        lmj = json.load(open(a/"01_base/landmark_map.json")); fi = np.array(lmj["face_idx"]); bc = np.array(lmj["bary"]); hit = np.array(lmj["ray_hit"], bool)
        P3 = (V0[F[fi]] * bc[..., None]).sum(1); obs = []
        for n, c in cj.items():
            if "back" in n or "profile" in n: continue
            lp = a/"00_ingest"/n/"landmarks.npy"
            if not lp.exists(): continue
            L = np.load(lp)[:len(P3)]; L = L * [c["width"], c["height"]] if L.max() <= 1.5 else L
            obs.append((np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), L, hit[:len(L)]))
        def _res(x):
            sc, rv, tv = np.exp(x[0]), x[1:4], x[4:7]; Rm = Rot.from_rotvec(rv).as_matrix(); Q = sc * P3 @ Rm.T + tv; out = []
            for K, R, t, L, ok in obs:
                pc = Q[:len(L)] @ R.T + t; uv = (pc @ K.T); uv = uv[:, :2] / uv[:, 2:3]; out.append(((uv - L)[ok]).ravel())
            return np.concatenate(out)
        c0 = np.array(cj[next(iter(cj))]["R"]).T @ (-np.array(cj[next(iter(cj))]["t"]))   # first camera centre in solved frame
        best = None
        Kc, Rc, tc = [np.array(cj[next(iter(cj))][k]) for k in ("K", "R", "t")]; dist = float(np.linalg.norm(c0 - P3.mean(0)))
        inits = [np.zeros(7)]                                 # (a) the solver already registered its frame to the template world: identity first
        xa = np.zeros(7); xa[4:7] = (Rc.T @ (np.array([0, 0, 1.0]) * max(dist, 0.6)) + c0) - P3.mean(0); inits.append(xa)    # (b) template centroid on the first camera's optical axis
        # (c) closed form: triangulate the MediaPipe landmarks seen in >=2 face views with the solved cameras, Umeyama Sim(3) template->triangulated
        try:
            if len(obs) >= 2:
                Pm = [K @ np.hstack([R, t[:, None]]) for K, R, t, L, ok in obs]; nL = min(len(o[3]) for o in obs); T3 = np.full((nL, 3), np.nan)
                for i in range(nL):
                    if not all(o[4][i] for o in obs): continue
                    Arow = np.vstack([np.vstack([o[3][i, 0] * Pm[k][2] - Pm[k][0], o[3][i, 1] * Pm[k][2] - Pm[k][1]]) for k, o in enumerate(obs)])
                    X = np.linalg.svd(Arow)[2][-1]; T3[i] = X[:3] / X[3]
                good = np.isfinite(T3).all(1); A_, B_ = P3[:nL][good], T3[good]
                for _ in range(3):         # trimmed Umeyama
                    ca, cb = A_.mean(0), B_.mean(0); Hh = (A_ - ca).T @ (B_ - cb); U_, S_, Vt_ = np.linalg.svd(Hh); D_ = np.diag([1, 1, np.sign(np.linalg.det(Vt_.T @ U_.T))]); Rg = Vt_.T @ D_ @ U_.T
                    kk = float(np.trace(np.diag(S_) @ D_) / ((A_ - ca) ** 2).sum()); res_ = np.linalg.norm((kk * (A_ - ca)) @ Rg.T + cb - B_, axis=1); keep_ = res_ <= np.percentile(res_, 85)
                    A_, B_ = A_[keep_], B_[keep_]
                xc = np.zeros(7); xc[0] = np.log(kk); xc[1:4] = Rot.from_matrix(Rg).as_rotvec(); xc[4:7] = cb - kk * Rg @ ca
                inits.insert(0, xc); print(f"triangulated-landmark Umeyama: scale {kk:.4f}, {int(good.sum())} landmarks")
        except Exception as e:
            print("triangulation init failed:", e)
        if os.environ.get("REGTRI") and len(inits) == 3:      # use the closed-form triangulated-landmark registration as is (the reprojection LSQ is dominated by subject-vs-template shape differences)
            class _B: pass
            best = _B(); best.x = inits[0]; best.fun = _res(inits[0])
        else:
            for x0 in inits:
                r = least_squares(_res, x0, loss="soft_l1", f_scale=15.0, max_nfev=400)
                if best is None or r.cost < best.cost: best = r
        x = best.x; sc, Rm, tv = np.exp(x[0]), Rot.from_rotvec(x[1:4]).as_matrix(), x[4:7]
        print(f"template->solved frame: scale {sc:.4f}, landmark reproj rms {np.sqrt((best.fun ** 2).mean()):.1f} px")
        V0 = sc * V0 @ Rm.T + tv
    views = {}
    for n, c in cj.items():
        im = cv2.imread(str(d/"refs"/f"{n}.png")); al = cv2.imread(str(d/f"{n}.png"), cv2.IMREAD_UNCHANGED)[..., 3] > 127   # mask only gates which pixels are sampled
        views[n] = sweep_fit.make_view(im, al, np.array(c["K"]), np.array(c["R"]), np.array(c["t"]))
    if os.environ.get("SKINGATE"):   # constraints only from SKIN pixels (pipeline ingest skin mask, eroded): hair sits in front of the skin and would pull the surface outward
        for n in views:
            sp = a/"00_ingest"/n/"masks/skin.png"
            if sp.exists():
                m = cv2.imread(str(sp), 0) > 127; m = cv2.erode(m.astype(np.uint8), np.ones((int(os.environ.get("SKINGATE")) * 2 + 1,) * 2, np.uint8)) > 0
                if m.shape != views[n]["mask"].shape: m = cv2.resize(m.astype(np.uint8), views[n]["mask"].shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
                views[n]["refmask"] = m
    if os.environ.get("CAMS"):      # the back view has no overlapping skin with the others and, in a solved rig, a looser camera: never a sweep target
        views = {n: v for n, v in views.items() if "back" not in n}
    refs = [n for n in views if "back" not in n]
    contours = None
    if os.environ.get("CONT", "0") == "1":   # reference contour from the pipeline's own ingest masks (skin-against-background, not hair); true cameras only for projection
        from moppet.fit3d import mv_fit
        contours = {}
        for v in mv_fit.load_views(a/"00_ingest"):
            if v["name"] in views and "back" not in v["name"]:
                pts = mv_fit._ref_contour_pts(v, max_pts=6000)
                if len(pts) > 50: contours[v["name"]] = pts.astype(np.float32)
    if os.environ.get("CONT") == "gt":   # DIAGNOSTIC: reference contour = GT head-only silhouette outline (clean), isolates the constraint maths from mask noise
        sys.path.insert(0, str(root/"eval")); import metrics as _M
        gtd = np.load(d/"gt_head.npz"); contours = {}
        for n, c in cj.items():
            if "back" in n: continue
            sil = _M.silhouette(gtd["verts"], gtd["faces"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["height"], c["width"], ss=1).astype(np.uint8)
            cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); pts = np.concatenate([q[:, 0, :] for q in cs]).astype(np.float32); contours[n] = pts[::2]
    kw["contours"] = contours
    kw.update(json.loads(os.environ.get("HKW", "{}")))
    if "rounds" in kw: kw["rounds"] = [tuple(r) for r in kw["rounds"]]
    V = sweep_fit.fit(V0, F, hw, views, refs, **kw); np.savez(o/"02_face/face_fitted.npz", verts=V.astype(np.float32), faces=F)
if __name__ == "__main__":
    for s in map(int, sys.argv[2:]): run(s, sys.argv[1], init=os.environ.get("INIT", "A"))
