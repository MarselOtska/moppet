"""Approach B: explicit camera solve (shared focal) + per-vertex multi-view refinement (landmarks + skin-only silhouette contour).
World Z-up metres; OpenCV cameras x_c = R x + t."""
from __future__ import annotations
import json, pathlib
import cv2, numpy as np, torch
from scipy.optimize import minimize_scalar


def load_views(ingest_dir):
    a = json.load(open(pathlib.Path(ingest_dir) / "audit.json"))
    out = []
    for v in a["views"]:
        d = pathlib.Path(ingest_dir) / v["name"]
        m = lambda n: cv2.imread(str(d / "masks" / n), 0)
        lm = np.load(d / "landmarks.npy") if (d / "landmarks.npy").exists() and v["has_face"] else None
        out.append(dict(name=v["name"], kind=v["kind"], W=v["width"], H=v["height"], lm=lm,
                        head=m("head_silhouette.png") > 127, skin=m("skin.png") > 127, hair=m("hair.png") > 127))
    return out


def template_landmarks(V, F, lmmap):
    fi = np.array(lmmap["face_idx"]); b = np.array(lmmap["bary"]); ok = np.array(lmmap["ray_hit"], bool)
    return (V[F[fi]] * b[..., None]).sum(1), ok


def _pnp(P3, p2, K):
    ok, rv, tv = cv2.solvePnP(P3, p2, K, None, flags=cv2.SOLVEPNP_SQPNP)
    rv, tv = cv2.solvePnPRefineLM(P3, p2, K, None, rv, tv)
    pr, _ = cv2.projectPoints(P3, rv, tv, K, None)
    return rv, tv, float(np.linalg.norm(pr[:, 0] - p2, axis=1).mean())


def solve_shared_focal(P3, lms, W, H):
    """lms: list of (N,2) pixel landmarks of views sharing one camera intrinsics. Returns f, [(R,t,err)]."""
    Kf = lambda f: np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    cost = lambda f: sum(_pnp(P3, p, Kf(f))[2] for p in lms)
    grid = np.geomspace(0.6 * W, 14 * W, 36)
    f0 = grid[int(np.argmin([cost(f) for f in grid]))]
    r = minimize_scalar(cost, bounds=(f0 / 1.25, f0 * 1.25), method="bounded", options=dict(xatol=1.0))
    f = float(r.x); sols = []
    for p in lms:
        rv, tv, e = _pnp(P3, p, Kf(f)); sols.append((cv2.Rodrigues(rv)[0], tv[:, 0], e))
    return f, sols


def rot_z(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _dt(mask):
    """Distance (px) to the mask from outside points; 0 inside."""
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)


def _ref_contour_pts(v, max_pts=4000, bbox=None):
    """Reference silhouette contour points that are skin-against-background (not hair)."""
    cs, _ = cv2.findContours(v["head"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return np.zeros((0, 2), np.float32)
    pts = np.concatenate([c[:, 0, :] for c in cs]).astype(np.float32)
    hair = cv2.dilate(v["hair"].astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    skin = cv2.dilate(v["skin"].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    keep = skin[pts[:, 1].astype(int), pts[:, 0].astype(int)] & ~hair[pts[:, 1].astype(int), pts[:, 0].astype(int)]
    if bbox is not None: keep &= (pts[:, 0] >= bbox[0]) & (pts[:, 0] <= bbox[2]) & (pts[:, 1] >= bbox[1]) & (pts[:, 1] <= bbox[3])
    pts = pts[keep]
    if len(pts) > max_pts: pts = pts[np.linspace(0, len(pts) - 1, max_pts).astype(int)]
    return pts


def _edges(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]); fid = np.tile(np.arange(len(faces)), 3)
    key = np.sort(e, 1); u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable"); inv_s = inv[order]; fs = fid[order]
    first = np.r_[0, np.flatnonzero(np.diff(inv_s)) + 1]
    pair = np.full((len(u), 2), -1); pair[:, 0] = fs[first]
    sec = first + 1; ok = (cnt == 2)
    pair[ok, 1] = fs[sec[ok]]
    m = ok
    return u[m], pair[m]


def fit(V0, F, head_w, lmmap, views, iters=400, lr=1.2e-3, w=None, device="cuda", log=print, images=None, n_photo=120000, oracle=None, basis_k=0, stages=None, lbfgs=False, learn_focal=True):
    w = dict(lm=1.0, out=0.05, cont=0.04, lap=2e3, reg=40.0, photo=0.0) | (w or {})
    W, H = views[0]["W"], views[0]["H"]
    P3_0, lm_ok = template_landmarks(V0, F, lmmap)
    faced = [v for v in views if v["lm"] is not None]
    # ---- cameras: shared focal from views with landmarks
    ii = np.flatnonzero(lm_ok[:468])
    f, sols = solve_shared_focal(np.ascontiguousarray(P3_0[ii], np.float64), [np.ascontiguousarray(v["lm"][ii], np.float64) for v in faced], W, H)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    cams = {}
    for v, (R, t, e) in zip(faced, sols): cams[v["name"]] = (R, t); v["pnp_err_px"] = e
    ref = faced[0]; Rf, tf = cams[ref["name"]]
    cen = V0[head_w > 0.5].mean(0); cam_c = Rf @ cen + tf            # head centre in the front camera
    # measured side: yaw of each landmark view relative to the front camera, about the head's vertical axis
    def yaw_of(R):
        M_ = Rf.T @ R; return float(np.degrees(np.arctan2(M_[1, 0] - M_[0, 1], M_[0, 0] + M_[1, 1])))   # rotation about world z
    side = 0.0
    for v in faced[1:]:
        y = yaw_of(cams[v["name"]][0]); side = side if abs(side) > abs(y) else y
    sg0 = 1.0 if side >= 0 else -1.0
    headV = V0[head_w > 0.5]
    for v in views:
        if v["name"] in cams: continue
        nominal = {"profile_right": 90, "profile_left": -90, "back": 180, "three_quarter_back": 135}.get(v["kind"], 180)
        base_yaw = abs(nominal) * (sg0 if "profile" in v["kind"] or "three_quarter" in v["kind"] else 1.0)
        R = Rf @ rot_z(base_yaw); t = _t_for(Rf, tf, cen, R)
        cams[v["name"]] = (R, t); v["yaw_est"] = base_yaw; log(f"{v['name']}: nominal yaw {base_yaw:.0f}")
    Ks = {v['name']: K for v in views}
    if oracle is not None:   # DIAGNOSTIC ONLY: ground-truth cameras, to separate camera error from shape error
        K = np.array(oracle[views[0]['name']]['K']); f = float(K[0, 0])
        cams = {k: (np.array(oracle[k]['R']), np.array(oracle[k]['t'])) for k in cams}
        Ks = {k: np.array(oracle[k]['K']) for k in cams}
    dev = device if torch.cuda.is_available() else "cpu"
    act = np.flatnonzero(head_w > 0.5)
    amap = -np.ones(len(V0), int); amap[act] = np.arange(len(act))
    sub = F[(amap[F] >= 0).all(1)]; subf = amap[sub]
    eu, ep = _edges(subf)
    Vt = torch.tensor(V0[act], dtype=torch.float32, device=dev)
    if basis_k:
        Phi, lam = _spectral_basis(subf, len(act), basis_k)
        Phi_t = torch.tensor(Phi, dtype=torch.float32, device=dev); lam_t = torch.tensor(lam, dtype=torch.float32, device=dev)
        coef = torch.zeros(basis_k, 3, device=dev, requires_grad=True); kmask = torch.zeros(basis_k, 1, device=dev)
        stages = stages or [(0, 24), (iters // 3, 96), (2 * iters // 3, basis_k)]
        delta = (Phi_t @ (coef * kmask))
    else:
        delta = torch.zeros_like(Vt, requires_grad=True)
    subf_t = torch.tensor(subf, dtype=torch.long, device=dev)
    lm_idx = np.flatnonzero(lm_ok[:468]); lmface = np.array(lmmap["face_idx"])[lm_idx]; lmb = np.array(lmmap["bary"])[lm_idx]
    # landmark triangles must be inside the active submesh
    lm_in = (amap[F[lmface]] >= 0).all(1); lm_idx, lmface, lmb = lm_idx[lm_in], lmface[lm_in], lmb[lm_in]
    lmtri = torch.tensor(amap[F[lmface]], dtype=torch.long, device=dev); lmb_t = torch.tensor(lmb, dtype=torch.float32, device=dev)
    eu_t = torch.tensor(eu, dtype=torch.long, device=dev); ep_t = torch.tensor(ep, dtype=torch.long, device=dev)
    # uniform Laplacian edges for smoothness
    le = np.unique(np.sort(np.concatenate([subf[:, [0, 1]], subf[:, [1, 2]], subf[:, [2, 0]]]), 1), axis=0)
    le_t = torch.tensor(le, dtype=torch.long, device=dev)
    VV = []
    for v in views:
        R, t = cams[v["name"]]
        d = dict(name=v["name"], K0=torch.tensor(Ks[v["name"]], dtype=torch.float32, device=dev), R=torch.tensor(R, dtype=torch.float32, device=dev), t=torch.tensor(t, dtype=torch.float32, device=dev),
                 dt=torch.tensor(_dt(v["head"]), device=dev)[None, None], cont=torch.tensor(_ref_contour_pts(v, bbox=_proj_bbox(headV, cams[v["name"]][0], cams[v["name"]][1], Ks[v["name"]], 0.04)), device=dev),
                 lm=None if v["lm"] is None else torch.tensor(v["lm"][lm_idx], dtype=torch.float32, device=dev))
        VV.append(d)
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)

    def skew(w_):
        z = w_.new_zeros(()); return torch.stack([torch.stack([z, -w_[2], w_[1]]), torch.stack([w_[2], z, -w_[0]]), torch.stack([-w_[1], w_[0], z])])
    def cur_cam(d):
        R = torch.linalg.matrix_exp(skew(cam_w[d["name"]])) @ d["R0"]; t = d["t0"] + cam_t[d["name"]]
        Kc = d["K0"].clone(); e_ = torch.exp(logf[d["name"]][0]); Kc[0, 0] = d["K0"][0, 0] * e_; Kc[1, 1] = d["K0"][1, 1] * e_; return R, t, Kc
    def proj(X, d):
        R, t, Kc = cur_cam(d); pc = X @ R.T + t; uv = pc @ Kc.T; return uv[:, :2] / uv[:, 2:3].clamp(min=1e-4), pc
    def sample_dt(uv, d):
        g = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], -1)[None, None]
        return torch.nn.functional.grid_sample(d["dt"], g, align_corners=True, padding_mode="border")[0, 0, 0]
    cam_w = {d["name"]: torch.zeros(3, device=dev, requires_grad=True) for d in VV}
    cam_t = {d["name"]: torch.zeros(3, device=dev, requires_grad=True) for d in VV}
    logf = {d["name"]: torch.zeros(1, device=dev, requires_grad=True) for d in VV}
    for d in VV: d["R0"], d["t0"] = d["R"], d["t"]
    photo = None
    if w["photo"] > 0 and images is not None:
        rng = np.random.default_rng(0)
        fsel = rng.integers(0, len(subf), n_photo); bb = rng.dirichlet([1, 1, 1], n_photo).astype(np.float32)
        # keep samples on the face region only (front half of the head, above the chin): selected via template verts
        Vc = V0[act][subf[fsel]].mean(1); keep = (Vc[:, 2] > np.percentile(V0[act][:, 2], 35)) & (Vc[:, 1] < np.median(V0[act][:, 1]))
        fsel, bb = fsel[keep], bb[keep]
        photo = dict(tri=subf_t[torch.tensor(fsel, device=dev)], b=torch.tensor(bb, device=dev),
                     imgs=[_hp_stack(im, dev) for im in images])
    with torch.no_grad():
        P3d = (Vt[lmtri] * lmb_t[..., None]).sum(1)
        for d in VV:
            if d["lm"] is not None:
                uvd, _ = proj(P3d, d); e_ = torch.linalg.norm(uvd - d['lm'], dim=-1); log(f"DEBUG {d['name']} err quantiles px {[round(float(torch.quantile(e_, q)),1) for q in (0.1,0.5,0.9)]}; uv0 {uvd[:2].tolist()} lm0 {d['lm'][:2].tolist()}"); log(f"DEBUG kind {[v['kind'] for v in views if v['name']==d['name']]} n_lm_in_view {None if d['lm'] is None else len(d['lm'])}"); log(f"DEBUG init lm err {d['name']}: median {torch.linalg.norm(uvd - d['lm'], dim=-1).median().item():.1f}px  n={len(uvd)}  K[0,0]={Kt[0,0].item():.0f}")
    opt = torch.optim.Adam([dict(params=[coef] if basis_k else [delta], lr=(3e-4 if basis_k else lr)), dict(params=list(cam_w.values()), lr=2e-4), dict(params=list(cam_t.values()), lr=4e-4), dict(params=list(logf.values()), lr=(1e-3 if learn_focal else 0.0))])
    hist = []
    def objective():
        d_ = (Phi_t @ (coef * kmask)) if basis_k else delta
        X = Vt + d_
        loss_lm = loss_out = loss_cont = X.new_tensor(0.0); nlm = 0
        P3 = (X[lmtri] * lmb_t[..., None]).sum(1)
        for d in VV:
            uv, pc = proj(X, d)
            loss_out = loss_out + (sample_dt(uv, d) ** 2).mean() / 100.0
            Xm = 0.5 * (X[le_t[:, 0]] + X[le_t[:, 1]]); uvm, _ = proj(Xm, d)          # edge midpoints: long triangles cannot bulge outside the mask between vertices
            loss_out = loss_out + (sample_dt(uvm, d) ** 2).mean() / 100.0
            if d["lm"] is not None:
                uvl, _ = proj(P3, d); r_ = torch.linalg.norm(uvl - d["lm"], dim=-1); dl = 6.0   # Huber (px): hallucinated/occluded landmarks cannot dominate
                hub = torch.where(r_ < dl, 0.5 * r_ ** 2, dl * (r_ - 0.5 * dl)); loss_lm = loss_lm + hub.mean() / 10.0; nlm += 1
            if len(d["cont"]):                                               # occluding contour vs skin-bounded reference contour
                fn = torch.linalg.cross(X[subf_t[:, 1]] - X[subf_t[:, 0]], X[subf_t[:, 2]] - X[subf_t[:, 0]])
                cen_f = X[subf_t].mean(1)
                Rr, tt, _ = cur_cam(d); cam_pos = -Rr.T @ tt; front = (fn * (cam_pos - cen_f)).sum(-1) > 0
                bd = front[ep_t[:, 0]] != front[ep_t[:, 1]]
                if bd.any():                     # point-to-SEGMENT distance (sub-vertex accurate) from each reference contour point to the projected occluding contour
                    ea, eb = uv[eu_t[bd][:, 0]], uv[eu_t[bd][:, 1]]
                    c = d["cont"][:, None, :]; ab = (eb - ea)[None]; ap = c - ea[None]
                    tt_ = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-6)).clamp(0, 1)
                    dist = torch.linalg.norm(ap - tt_[..., None] * ab, dim=-1).min(1).values
                    loss_cont = loss_cont + (torch.minimum(dist, dist.new_tensor(25.0)) ** 2).mean() / 100.0
        loss_ph = X.new_tensor(0.0)
        if photo is not None:
            Xs = (X[photo["tri"]] * photo["b"][..., None]).sum(1)
            fn_s = torch.linalg.cross(X[photo["tri"][:, 1]] - X[photo["tri"][:, 0]], X[photo["tri"][:, 2]] - X[photo["tri"][:, 0]])
            fn_s = torch.nn.functional.normalize(fn_s, dim=-1)
            vals, vis = [], []
            for vi, d in enumerate(VV):
                uv, _ = proj(Xs, d); Rr, tt, _ = cur_cam(d); cp = -Rr.T @ tt
                vd = torch.nn.functional.normalize(cp - Xs, dim=-1); cosv = (fn_s * vd).sum(-1)
                g = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], -1)[None, None]
                v_ = torch.nn.functional.grid_sample(photo["imgs"][vi], g, align_corners=True, padding_mode="zeros")[0, :, 0, :].T  # (N, C)
                inm = (g[0, 0].abs() < 0.98).all(-1)
                vals.append(v_); vis.append((cosv > 0.35) & inm)
            for i in range(len(VV)):
                for j in range(i + 1, len(VV)):
                    m_ = vis[i] & vis[j]
                    if m_.sum() > 500: loss_ph = loss_ph + ((vals[i][m_] - vals[j][m_]) ** 2).mean()
        lap = ((d_[le_t[:, 0]] - d_[le_t[:, 1]]) ** 2).sum(-1).mean()
        loss = w["lm"] * loss_lm + w["out"] * loss_out + w["cont"] * loss_cont + w["photo"] * loss_ph + w["lap"] * lap + w["reg"] * (d_ ** 2).sum(-1).mean() + (w.get("spec", 0.0) * (lam_t[:, None] * (coef * kmask) ** 2).sum() if basis_k else 0.0)

        return loss, (loss_lm, loss_out, loss_cont, loss_ph)
    use_lbfgs = bool(lbfgs) and basis_k
    if use_lbfgs:
        opt = torch.optim.LBFGS([coef], lr=1.0, max_iter=20, history_size=30, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); l_, _ = objective(); l_.backward(); return l_
    for it in range(iters):
        if basis_k:
            kmask.zero_(); kcur = [k for (i0_, k) in stages if it >= i0_][-1]; kmask[:kcur] = 1.0
        if use_lbfgs:
            opt.step(closure)
            with torch.no_grad(): loss, parts = objective()
        else:
            opt.zero_grad(); loss, parts = objective(); loss.backward(); opt.step()
        loss_lm, loss_out, loss_cont, loss_ph = parts
        if it % 10 == 0 or it == iters - 1: log(f"it {it} total={loss.item():.4f} lm={loss_lm.item():.3f} out={loss_out.item():.3f} cont={loss_cont.item():.3f} photo={float(loss_ph):.4f}")
    Vout = V0.copy(); Vout[act] = (Vt + (Phi_t @ (coef * kmask) if basis_k else delta)).detach().cpu().numpy()
    cams_out = {}
    for d in VV:
        R, t, _ = cur_cam(d); cams_out[d["name"]] = (R.detach().cpu().numpy().tolist(), t.detach().cpu().numpy().tolist())
    Ks_out = {}
    for d in VV:
        _, _, Kc = cur_cam(d); Ks_out[d["name"]] = Kc.detach().cpu().numpy().tolist()
    return Vout, dict(f=float(Ks_out[VV[0]["name"]][0][0]), f_init=f, cams=cams_out, K=Ks_out)


def _quick_sil(headV, V0, F, head_w, R, t, K, shape):
    act = head_w > 0.5; amap_ok = act[F].all(1)
    pc = V0 @ R.T + t; uv = pc @ K.T; uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-4)
    img = np.zeros(shape, np.uint8)
    for tri in np.round(uv[F[amap_ok]][::2] * 16).astype(np.int32): cv2.fillConvexPoly(img, tri, 255, shift=4)
    return img > 0


def _proj_bbox(P, R, t, K, margin=0.04):
    uv = (P @ R.T + t) @ K.T; uv = uv[:, :2] / uv[:, 2:3]; lo, hi = uv.min(0), uv.max(0); m = margin * (hi - lo)
    return (lo[0] - m[0], lo[1] - m[1], hi[0] + m[0], hi[1] + m[1])


def _contour_score(sil, pts):
    """Higher is better: negative mean distance (px, clipped 60) from skin-bounded reference contour points to the template contour."""
    if len(pts) == 0: return -1e9
    er = cv2.erode(sil.astype(np.uint8), np.ones((3, 3), np.uint8)); cont = (sil.astype(np.uint8) - er) > 0
    if not cont.any(): return -1e9
    dt = cv2.distanceTransform((~cont).astype(np.uint8), cv2.DIST_L2, 3)
    d = dt[pts[:, 1].astype(int), pts[:, 0].astype(int)]
    return -float(np.median(np.minimum(d, 60)))


def _iou(a, b):
    u = (a | b).sum(); return float((a & b).sum() / u) if u else 0.0


def _t_for(Rf, tf, cen, R):
    # keep the head centre at the same camera-space position: R c + t = Rf c + tf
    return Rf @ cen + tf - R @ cen


def _inside(mask, uv):
    x = np.round(uv[:, 0]).astype(int); y = np.round(uv[:, 1]).astype(int)
    ok = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    r = np.zeros(len(uv), bool); r[ok] = mask[y[ok], x[ok]]; return r


def _hp_stack(img_bgr, dev):
    """Locally-normalised band-pass stack (1,C,H,W): robust to per-view shading, keeps feature/pore-scale structure."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    chans = []
    for s1, s2 in ((1.5, 4.0), (3.0, 8.0), (6.0, 16.0)):
        bp = cv2.GaussianBlur(g, (0, 0), s1) - cv2.GaussianBlur(g, (0, 0), s2)
        sd = np.sqrt(cv2.GaussianBlur(bp * bp, (0, 0), s2 * 1.5)) + 0.01
        chans.append(bp / sd)
    return torch.tensor(np.stack(chans)[None], dtype=torch.float32, device=dev)


def _spectral_basis(subf, n, k):
    """Lowest-k eigenvectors of the uniform graph Laplacian of the active submesh (smooth deformation basis), unit-normalised."""
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    e = np.unique(np.sort(np.concatenate([subf[:, [0, 1]], subf[:, [1, 2]], subf[:, [2, 0]]]), 1), axis=0)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); A = (A + A.T).tocsr()
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    vals, vecs = sla.eigsh(L.tocsc(), k=k, sigma=-1e-3, which="LM")
    o = np.argsort(vals); vals, vecs = vals[o], vecs[:, o]
    vecs = vecs * np.sqrt(n)            # per-vertex unit rms, so coefficient ~ metres of displacement
    return vecs.astype(np.float32), (vals / max(vals[-1], 1e-9)).astype(np.float32)
