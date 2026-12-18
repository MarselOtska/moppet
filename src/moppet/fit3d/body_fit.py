"""Silhouette-driven body shape fit.
A smooth 3D displacement FIELD d(x) (Gaussian RBF basis, two scales) is fitted so that the character's silhouette contour matches the reference mask contour in
every solved view. Because it is a field over space (not per-vertex), it can be evaluated at the body mesh vertices, at every morph target (as an added
constant delta) and at the skeleton joints, keeping skin weights, blendshapes and rig consistent. A height gate keeps the fitted head/neck untouched.
Residuals are 2D contour distances along the reference contour normal (point-to-line): from model silhouette-boundary vertices to the reference contour,
and from each reference contour point to the nearest model boundary vertex, so both a too-wide and a too-narrow model are pulled in."""
import numpy as np, cv2
from scipy.spatial import cKDTree
import scipy.sparse as sp


def make_centres(V, spacing=(0.14, 0.085), near=0.07):
    """Grid centres (per scale) kept when within `near` of the body surface."""
    tree = cKDTree(V[:: max(1, len(V) // 30000)]); out = []
    lo, hi = V.min(0) - 0.05, V.max(0) + 0.05
    for sp_ in spacing:
        g = np.stack(np.meshgrid(*[np.arange(l, h, sp_) for l, h in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
        keep = tree.query(g)[0] < near; out.append((g[keep], sp_ * 1.15))
    return out


def basis(X, centres, gate=None):
    cols = []
    for C, s in centres:
        d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1); cols.append(np.exp(-0.5 * d2 / s ** 2))
    B = np.concatenate(cols, 1)
    return B * gate[:, None] if gate is not None else B


def height_gate(z, z_lo, z_hi):
    """1 below z_lo, 0 above z_hi, smoothstep between (neck zone)."""
    t = np.clip((z_hi - z) / max(z_hi - z_lo, 1e-6), 0, 1); return t * t * (3 - 2 * t)


def _project(X, K, R, t):
    pc = X @ R.T + t; uv = (pc @ K.T)[:, :2] / pc[:, 2:3]; return uv, pc[:, 2]


def fit_body(
    V,
    F,
    N,
    views,
    centres,
    gate_fn,
    iters=8,
    lam=0.5,
    huber=3.0,
    max_pts=2500,
    log=print,
    max_disp=0.12,
    head_z=None,
    gate_vals=None,
    max_match_px=60,
    ref_ymax=None,
    step=0.6,
    side_max=0.5,
    lam_tot=0.08,
):
    """V (n,3) body-surface sample points, F faces over the FULL mesh (only used for the silhouette render), views: list of dicts(K,R,t,ref(bool H,W)),
    N vertex normals (n,3). Returns (W (K,3)) coefficients and the fitted positions."""
    Wc = np.zeros((sum(len(c) for c, _ in centres), 3), dtype=np.float64)
    X = V.copy()
    Bfull = basis(V, centres, gate_vals if gate_vals is not None else gate_fn(V[:, 2]))
    best_err = float("inf")
    best_Wc = Wc.copy()
    best_X = X.copy()
    prev_err = float("inf")
    cur_step = float(step)
    for it in range(iters):
        rows_i, rows_c, rows_v, rhs = [], [], [], []
        nrow = 0
        stats = []
        for vw in views:
            K, R, t, ref = vw["K"], vw["R"], vw["t"], vw["ref"]
            H, Wd = ref.shape
            s = 0.5
            h, w = int(H * s), int(Wd * s)
            Ks = K.copy()
            Ks[:2] *= s
            sil = vw["render"](X, Ks, R, t, h, w)
            refs = cv2.resize(ref.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
            # RETR_LIST captures interior silhouette holes (inner leg gap, arm-torso gap) as well as outer contour;
            # compute tangents & normals PER contour so tangents never jump across contour joins!
            cm = cv2.findContours(refs.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
            q_parts, nq_parts = [], []
            for c_ in cm:
                if len(c_) < 24:
                    continue
                qc = c_[:, 0, :].astype(np.float64)
                k = min(7, max(2, len(qc) // 8))
                tq = np.roll(qc, -k, 0) - np.roll(qc, k, 0)
                nqc = np.stack([tq[:, 1], -tq[:, 0]], 1)
                nqc /= np.maximum(np.linalg.norm(nqc, axis=1, keepdims=True), 1e-9)
                q_parts.append(qc)
                nq_parts.append(nqc)
            if not q_parts:
                continue
            q = np.concatenate(q_parts, axis=0)
            nq = np.concatenate(nq_parts, axis=0)
            # model boundary vertices: project, close to the silhouette edge and facing sideways (relaxed via side_max for thin hair cards)
            uv, z = _project(X, Ks, R, t)
            dist_in = cv2.distanceTransform(sil.astype(np.uint8), cv2.DIST_L2, 3)
            dist_out = cv2.distanceTransform((~sil).astype(np.uint8), cv2.DIST_L2, 3)
            ui = np.clip(np.round(uv).astype(int), 0, [w - 1, h - 1])
            dd = np.where(sil[ui[:, 1], ui[:, 0]], dist_in[ui[:, 1], ui[:, 0]], dist_out[ui[:, 1], ui[:, 0]])
            cam_c = -R.T @ t
            vdir = X - cam_c
            vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-9)
            side = np.abs((N * vdir).sum(1))
            cand = np.flatnonzero((dd < 2.5) & (side <= side_max) & (z > 0.05))
            if len(cand) < 30:
                continue
            if head_z is not None:       # ignore everything in the head's image region: the head/hair is not part of the body fit
                hv = X[X[:, 2] > head_z]
                hz = _project(hv, Ks, R, t)[0]
                if len(hz):
                    x0, y0 = hz.min(0) - 12
                    x1, y1 = hz.max(0) + 12
                    cand = cand[~((uv[cand, 0] > x0) & (uv[cand, 0] < x1) & (uv[cand, 1] > y0 - 400) & (uv[cand, 1] < y1))]
                    keepq = ~((q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] < y1))
                    q, nq = q[keepq], nq[keepq]
                    if len(cand) < 30 or len(q) < 30:
                        continue
            if ref_ymax is not None:      # drop reference & rendered contour below a view-specific image row (e.g. shoulders/body when fitting hair)
                ym = ref_ymax(vw, Ks, R, t, s)
                if ym is not None:
                    yi_cut = int(np.clip(round(float(ym)), 0, h))
                    if yi_cut < h:
                        sil[yi_cut:, :] = False
                    kq = q[:, 1] < ym
                    q, nq = q[kq], nq[kq]
                    if len(q) < 30:
                        continue
            ref_keep = vw.get("ref_keep_mask")
            if ref_keep is not None:
                rk_s = cv2.resize(ref_keep.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                qi_x = np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)
                qi_y = np.clip(np.round(q[:, 1]).astype(int), 0, h - 1)
                kr = rk_s[qi_y, qi_x]
                if int(kr.sum()) >= 30:
                    q, nq = q[kr], nq[kr]
            tm = cKDTree(uv[cand])
            tq_ = cKDTree(q)
            # (a) model boundary vertex -> nearest reference contour point; (b) reference contour point -> nearest model boundary vertex
            dm, jm = tq_.query(uv[cand])
            dq, iq = tm.query(q)
            pairs = [(cand[i], jm[i]) for i in range(len(cand)) if dm[i] < max_match_px]
            pairs += [(cand[iq[j]], j) for j in range(0, len(q), max(1, len(q) // max_pts)) if dq[j] < max_match_px]
            if not pairs:
                continue
            if len(pairs) > 2 * max_pts:
                pairs = [pairs[i] for i in np.random.default_rng(it).choice(len(pairs), 2 * max_pts, replace=False)]
            vi = np.array([p[0] for p in pairs])
            qj = np.array([p[1] for p in pairs])
            nrm = nq[qj]
            res = ((uv[vi] - q[qj]) * nrm).sum(1) / s            # full-res px along the reference normal
            # d(proj)/dX (2x3) per vertex, projected onto the normal -> 3-vector
            pc = X[vi] @ R.T + t
            fx = Ks[0, 0] / s
            J = np.zeros((len(vi), 2, 3))
            for a in range(2):
                J[:, a, :] = fx * (R[a][None, :] / pc[:, 2:3] - pc[:, a:a + 1] / pc[:, 2:3] ** 2 * R[2][None, :])
            g = (J * nrm[:, :, None]).sum(1)                                   # (m,3): d res / d displacement
            rows_i.append(np.arange(nrow, nrow + len(vi)))
            nrow += len(vi)
            rows_c.append(vi)
            rows_v.append(g)
            rhs.append(res)
            stats.append(float(np.abs(res).mean()))
        if not rhs:
            break
        cur_err = float(np.mean(stats))
        if cur_err < best_err:
            best_err = cur_err
            best_Wc = Wc.copy()
            best_X = X.copy()
        elif cur_err > prev_err * 1.04:
            # W-415: Damped rollback on overshoot AND recompute fresh residuals from best_X (never step from stale rejected residuals!)
            cur_step = max(0.15, cur_step * 0.55)
            Wc = best_Wc.copy()
            X = best_X.copy()
            prev_err = best_err
            continue
        prev_err = cur_err

        vi = np.concatenate(rows_c)
        g = np.concatenate(rows_v)
        r0 = np.concatenate(rhs)
        Bv = Bfull[vi]                                                         # (m,Kc)
        # A (m, Kc*3): A[:, c*3+a] = Bv[:, c]*g[:, a]
        A = np.concatenate([Bv * g[:, a:a + 1] for a in range(3)], 1)          # blocks per axis: (m, 3*Kc) ordered [x-block | y-block | z-block]
        Wc_flat = np.concatenate([Wc[:, 0], Wc[:, 1], Wc[:, 2]])
        wt = np.ones(len(r0))
        for _ in range(4):
            Aw = A * wt[:, None]
            G0 = Aw.T @ A
            reg_scale = float(np.trace(G0)) / max(G0.shape[0], 1)
            reg_step = lam * reg_scale
            reg_tot = lam_tot * lam * reg_scale
            Hm = G0 + (reg_step + reg_tot) * np.eye(A.shape[1])
            sol = np.linalg.solve(Hm, Aw.T @ (-r0) - reg_tot * Wc_flat)
            rr = r0 + A @ sol
            wt = np.where(np.abs(rr) < huber, 1.0, huber / np.maximum(np.abs(rr), 1e-9))
        Kc = Bfull.shape[1]
        dW = np.stack([sol[:Kc], sol[Kc:2 * Kc], sol[2 * Kc:]], 1)
        Wc = Wc + cur_step * dW
        # Local per-centre clamping (never globally collapses well-fitted body regions when one fingertip hits max_disp!)
        wc_norm = np.linalg.norm(Wc, axis=1, keepdims=True)
        Wc *= np.minimum(1.0, max_disp / np.maximum(wc_norm, 1e-9))
        disp = Bfull @ Wc
        m = np.linalg.norm(disp, axis=1)
        over = m > max_disp
        if np.any(over):
            # Locally attenuate only centres driving vertices past max_disp
            infl = Bfull[over].max(axis=0)
            ratio = float(max_disp / np.maximum(m[over].max(), 1e-9))
            att = 1.0 - np.clip(infl, 0.0, 1.0) * (1.0 - ratio)
            Wc *= att[:, None]
            disp = Bfull @ Wc
            m = np.linalg.norm(disp, axis=1)
            # Final per-vertex safety clamp on returned positions if overlap still slightly exceeds max_disp
            disp *= np.minimum(1.0, max_disp / np.maximum(m[:, None], 1e-9))
        X = V + disp
        log(f"  body fit iter {it}: mean |res| per view {np.round(stats, 2)} px; rows {len(r0)}; max disp {1000 * np.linalg.norm(X - V, axis=1).max():.1f} mm")
    # W-415: Evaluate the final updated X against best_err so the last iteration's solve is never silently discarded!
    final_stats = []
    for vw in views:
        K, R, t, ref = vw["K"], vw["R"], vw["t"], vw["ref"]
        H, Wd = ref.shape
        s = 0.5
        h, w = int(H * s), int(Wd * s)
        Ks = K.copy()
        Ks[:2] *= s
        sil = vw["render"](X, Ks, R, t, h, w)
        refs = cv2.resize(ref.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        if ref_ymax is not None:
            ym = ref_ymax(vw, Ks, R, t, s)
            if ym is not None:
                yi_cut = int(np.clip(round(float(ym)), 0, h))
                if yi_cut < h:
                    sil[yi_cut:, :] = False
                    refs[yi_cut:, :] = False
        cm = cv2.findContours(refs.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        q_parts, nq_parts = [], []
        for c_ in cm:
            if len(c_) < 24:
                continue
            qc = c_[:, 0, :].astype(np.float64)
            k = min(7, max(2, len(qc) // 8))
            tq = np.roll(qc, -k, 0) - np.roll(qc, k, 0)
            nqc = np.stack([tq[:, 1], -tq[:, 0]], 1)
            nqc /= np.maximum(np.linalg.norm(nqc, axis=1, keepdims=True), 1e-9)
            q_parts.append(qc)
            nq_parts.append(nqc)
        if not q_parts:
            continue
        q = np.concatenate(q_parts, axis=0)
        nq = np.concatenate(nq_parts, axis=0)
        ref_keep = vw.get("ref_keep_mask")
        if ref_keep is not None:
            rk_s = cv2.resize(ref_keep.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            qi_x = np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)
            qi_y = np.clip(np.round(q[:, 1]).astype(int), 0, h - 1)
            kr = rk_s[qi_y, qi_x]
            if int(kr.sum()) >= 30:
                q, nq = q[kr], nq[kr]
        uv, z = _project(X, Ks, R, t)
        dist_in = cv2.distanceTransform(sil.astype(np.uint8), cv2.DIST_L2, 3)
        dist_out = cv2.distanceTransform((~sil).astype(np.uint8), cv2.DIST_L2, 3)
        ui = np.clip(np.round(uv).astype(int), 0, [w - 1, h - 1])
        dd = np.where(sil[ui[:, 1], ui[:, 0]], dist_in[ui[:, 1], ui[:, 0]], dist_out[ui[:, 1], ui[:, 0]])
        cam_c = -R.T @ t
        vdir = X - cam_c
        vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-9)
        side = np.abs((N * vdir).sum(1))
        cand = np.flatnonzero((dd < 2.5) & (side <= side_max) & (z > 0.05))
        if len(cand) < 30 or len(q) < 30:
            continue
        tm = cKDTree(uv[cand])
        tq_ = cKDTree(q)
        dm, jm = tq_.query(uv[cand])
        dq, iq = tm.query(q)
        pairs = [(cand[i], jm[i]) for i in range(len(cand)) if dm[i] < max_match_px]
        pairs += [(cand[iq[j]], j) for j in range(0, len(q), max(1, len(q) // max_pts)) if dq[j] < max_match_px]
        if not pairs:
            continue
        vi_f = np.array([p[0] for p in pairs])
        qj_f = np.array([p[1] for p in pairs])
        res_f = ((uv[vi_f] - q[qj_f]) * nq[qj_f]).sum(1) / s
        final_stats.append(float(np.abs(res_f).mean()))
    if final_stats and float(np.mean(final_stats)) < best_err:
        best_Wc = Wc.copy()
        best_X = X.copy()
        best_err = float(np.mean(final_stats))
    return best_Wc if best_err < float("inf") else Wc, best_X if best_err < float("inf") else X
