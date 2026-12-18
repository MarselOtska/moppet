"""Approach H: multi-view guided patch-NCC plane sweep + closed-form spectral least squares.
Each round: (1) from the current mesh, for pixels of every reference view cast the ray to the mesh, sweep depth +-span along the ray, score a plane-induced
warped patch NCC against the other views, take the sub-sample argmax; (2) turn confident hits into point-to-plane constraints on a low-frequency
(Laplacian eigenvector) displacement basis and solve the ridge least squares (IRLS); (3) shrink the span and repeat. Cameras are inputs."""
from __future__ import annotations
import cv2, numpy as np, torch
from .mv_fit import _spectral_basis
from .sfs_fit import id_buffer


def _sample(img, uv, W, H):
    g = torch.stack([uv[..., 0] / (W - 1) * 2 - 1, uv[..., 1] / (H - 1) * 2 - 1], -1)
    out = torch.nn.functional.grid_sample(img, g.reshape(1, -1, 1, 2), align_corners=True, padding_mode="border")
    if img.shape[1] == 1: return out.reshape(uv.shape[:-1])
    return out[0, :, :, 0].permute(1, 0).reshape(uv.shape[0], uv.shape[1], img.shape[1]).permute(0, 2, 1)     # (B, C, P): RGB patches


def _zm(x):
    """Zero-mean (per channel) and flatten patches: (B,P) or (B,C,P) -> (B,K)."""
    return (x - x.mean(-1, keepdim=True)).reshape(x.shape[0], -1)


def _depth_map(X, Ft, view, dev):
    """Per-pixel camera-space depth of the current mesh in `view` (inf where empty). Used for occlusion gating of the other views."""
    idb, bary = id_buffer(X, Ft, view["Kt"], view["Rt"], view["tt"], view["W"], view["H"], smax=40)
    with torch.no_grad():
        m = idb >= 0; tri = idb[m]; zc = ((X[Ft[tri]] @ view["Rt"].T + view["tt"])[:, :, 2] * bary[m]).sum(1)
        dm = torch.full((view["H"] * view["W"],), float("inf"), device=dev); dm[torch.nonzero(m)[:, 0]] = zc
    return dm.reshape(view["H"], view["W"])


def sweep(X, Ft, refv, others, stride=6, half=7, span=0.010, step=0.0004, cos_min=0.45, tex_min=0.004, dev="cuda", chunk=int(__import__("os").environ.get("SWCHUNK", 1500)), max_pts=40000, rng=None, halves=(5, 9), occl_tol=0.003):
    """Returns world points (N,3) at the best depth, template points (N,3), normals (N,3), peak NCC (N,), second-best-separated sharpness (N,)."""
    A = refv; W, H = A["W"], A["H"]; Kt = A["Kt"]; Rt = A["Rt"]; tt = A["tt"]
    idb, bary = id_buffer(X, Ft, Kt, Rt, tt, W, H, smax=40)
    idv = idb.reshape(H, W).cpu().numpy(); gray = A["gray"]
    ys, xs = np.mgrid[half + 2:H - half - 2:stride, half + 2:W - half - 2:stride]; ys = ys.ravel(); xs = xs.ravel()
    ok = (idv[ys, xs] >= 0) & A.get("refmask", A["mask"])[ys, xs]
    # texture gate: local std of the reference patch
    sd = np.zeros(gray.shape, np.float32)
    for c_ in ([A["rgb"][..., k] for k in range(3)] if "rgb" in A else [gray]):      # max local std over channels keeps chroma-only edges (lips vs skin)
        c_ = np.ascontiguousarray(c_, dtype=np.float32); mu = cv2.blur(c_, (2 * half + 1, 2 * half + 1)); sd = np.maximum(sd, np.sqrt(np.maximum(cv2.blur(c_ * c_, (2 * half + 1, 2 * half + 1)) - mu * mu, 0)))
    ok &= sd[ys, xs] > tex_min; ys, xs = ys[ok], xs[ok]
    if len(ys) > max_pts: sel = (rng or np.random.default_rng(0)).choice(len(ys), max_pts, replace=False); ys, xs = ys[sel], xs[sel]
    tri = torch.tensor(idv[ys, xs], device=dev, dtype=torch.long); bw = bary.reshape(H, W, 3)[torch.tensor(ys, device=dev), torch.tensor(xs, device=dev)]
    fn = torch.nn.functional.normalize(torch.linalg.cross(X[Ft[:, 1]] - X[Ft[:, 0]], X[Ft[:, 2]] - X[Ft[:, 0]]), dim=-1)
    P3 = (X[Ft[tri]] * bw[..., None]).sum(1); nrm = fn[tri]
    cam = -Rt.T @ tt; ray = torch.nn.functional.normalize(P3 - cam, dim=-1); d0 = (P3 - cam).norm(dim=-1)
    good = (-(ray * nrm).sum(-1)) > cos_min
    keep = torch.nonzero(good)[:, 0]; ys, xs = ys[keep.cpu().numpy()], xs[keep.cpu().numpy()]; tri, bw, P3, nrm, ray, d0 = tri[keep], bw[keep], P3[keep], nrm[keep], ray[keep], d0[keep]
    o = torch.arange(-half, half + 1, device=dev, dtype=torch.float32); oy, ox = torch.meshgrid(o, o, indexing="ij"); off = torch.stack([ox, oy], -1).reshape(-1, 2)
    deltas = torch.arange(-span, span + 1e-9, step, device=dev); nd = len(deltas)
    N = len(P3); best = torch.zeros(N, nd, device=dev); wsum = torch.zeros(N, 1, device=dev)
    ptA = torch.tensor(np.stack([xs, ys], 1), dtype=torch.float32, device=dev); Kinv = torch.linalg.inv(Kt)
    # per other view: visibility gate (facing, inside its mask, not occluded by the current mesh) and a parallax/foreshortening weight
    gates = []
    for ob in others:
        cb = -ob["Rt"].T @ ob["tt"]; dirb = torch.nn.functional.normalize(cb - P3, dim=-1); cosb = (dirb * nrm).sum(-1)
        pcb = P3 @ ob["Rt"].T + ob["tt"]; uvb = (pcb @ ob["Kt"].T); uvb = uvb[:, :2] / uvb[:, 2:3]
        px = uvb[:, 0].round().long().clamp(0, ob["W"] - 1); py = uvb[:, 1].round().long().clamp(0, ob["H"] - 1)
        inb = (uvb[:, 0] > 2) & (uvb[:, 0] < ob["W"] - 3) & (uvb[:, 1] > 2) & (uvb[:, 1] < ob["H"] - 3)
        dm = _depth_map(X, Ft, ob, dev); mk = torch.tensor(ob["mask"], device=dev)
        vis = ((cosb > cos_min) & inb & mk[py, px] & (pcb[:, 2] <= dm[py, px] + occl_tol)).float()
        par = (torch.nn.functional.normalize(cb - P3, dim=-1) * (-ray)).sum(-1).clamp(-1, 1); sinp = (1 - par ** 2).clamp(min=0).sqrt()       # parallax angle between the two viewing rays
        wv = vis * cosb.clamp(min=0) * (sinp / 0.5).clamp(0.25, 1.0)
        gates.append(wv)
    for hf in halves:
        o = torch.arange(-hf, hf + 1, device=dev, dtype=torch.float32); oy, ox = torch.meshgrid(o, o, indexing="ij"); offh = torch.stack([ox, oy], -1).reshape(-1, 2)
        for c0 in range(0, N, chunk):
            sl = slice(c0, min(N, c0 + chunk))
            uvA = ptA[sl][:, None, :] + offh[None]; rd = torch.cat([uvA, torch.ones_like(uvA[..., :1])], -1) @ Kinv.T @ Rt
            ia = _sample(A["img"], uvA, W, H); a = _zm(ia); an = a.norm(dim=1) + 1e-6
            for oi, ob in enumerate(others):
                wv = gates[oi][sl]
                if float(wv.max()) <= 0: continue
                for j in range(nd):
                    dl = deltas[j]; Pc = cam + ray[sl] * (d0[sl] + dl)[:, None]
                    den = (rd * nrm[sl][:, None]).sum(-1); den = torch.where(den.abs() < 1e-3, torch.full_like(den, -1e-3), den)
                    lam = ((Pc - cam)[:, None] * nrm[sl][:, None]).sum(-1) / den
                    Pp = cam + rd * lam[..., None]; pc = Pp @ ob["Rt"].T + ob["tt"]; uvB = pc @ ob["Kt"].T; uvB = uvB[..., :2] / uvB[..., 2:3]
                    ib = _sample(ob["img"], uvB, ob["W"], ob["H"]); b = _zm(ib)
                    ncc = (a * b).sum(1) / (an * (b.norm(dim=1) + 1e-6))
                    best[sl, j] += ncc * wv
            wsum[sl, 0] += sum(g[sl] for g in gates)
    best = best / wsum.clamp(min=1e-6)
    wsum = wsum / len(halves)
    pk, k = best.max(1); kc = k.clamp(1, nd - 2); y0 = best.gather(1, (kc - 1)[:, None])[:, 0]; y1 = best.gather(1, kc[:, None])[:, 0]; y2 = best.gather(1, (kc + 1)[:, None])[:, 0]
    den = (y0 - 2 * y1 + y2); sub = torch.where(den.abs() > 1e-6, 0.5 * (y0 - y2) / den, torch.zeros_like(den)).clamp(-1, 1)
    dsel = deltas[kc] + sub * step; interior = (k > 0) & (k < nd - 1) & (wsum[:, 0] > 0.15)
    # sharpness: peak minus the best value 4 steps away
    far = torch.stack([best.gather(1, (k - 6).clamp(0, nd - 1)[:, None])[:, 0], best.gather(1, (k + 6).clamp(0, nd - 1)[:, None])[:, 0]], 1).max(1).values
    Pn = cam + ray * (d0 + dsel)[:, None]
    return dict(P=Pn, P3=P3, n=nrm, tri=tri, bary=bw, peak=pk, sharp=pk - far, ok=interior, dist=dsel)


def _edge_table(Fn):
    """Manifold edge table: (E,2) vertex ids and (E,2) adjacent face ids (-1 for boundary)."""
    e = np.concatenate([Fn[:, [0, 1]], Fn[:, [1, 2]], Fn[:, [2, 0]]]); fid = np.tile(np.arange(len(Fn)), 3); key = np.sort(e, 1); o = np.lexsort((key[:, 1], key[:, 0])); key, e, fid = key[o], e[o], fid[o]
    same = (key[1:] == key[:-1]).all(1); i = np.flatnonzero(same)
    return e[i], np.stack([fid[i], fid[i + 1]], 1)


def contour_constraints(X, Ft, edges, efaces, view, ref_pts, dev="cuda", max_px=None, min_align: float = 0.0):
    """Occluding-contour constraints for one view as point-to-plane rows: returns (tri-free) vertex pairs, unit normal (world), residual (m), weights."""
    from scipy.spatial import cKDTree
    import os
    max_px = float(os.environ.get("CMAXPX", 14.0)) if max_px is None else max_px
    Rt, tt, Kt = view["Rt"], view["tt"], view["Kt"]; cam = -Rt.T @ tt
    fn = torch.linalg.cross(X[Ft[:, 1]] - X[Ft[:, 0]], X[Ft[:, 2]] - X[Ft[:, 0]]); cen = X[Ft].mean(1); face = ((fn * (cam - cen)).sum(-1) > 0)
    e_t = torch.tensor(edges, device=dev); f_t = torch.tensor(efaces, device=dev); sil = face[f_t[:, 0]] != face[f_t[:, 1]]
    ev = e_t[sil]; Pm = 0.5 * (X[ev[:, 0]] + X[ev[:, 1]]); pc = Pm @ Rt.T + tt; z = pc[:, 2]; uv = (pc @ Kt.T)[:, :2] / z[:, None]
    pa = (X[ev[:, 0]] @ Rt.T + tt); pb = (X[ev[:, 1]] @ Rt.T + tt); ua = (pa @ Kt.T)[:, :2] / pa[:, 2:3]; ub = (pb @ Kt.T)[:, :2] / pb[:, 2:3]
    tg = torch.nn.functional.normalize(ub - ua, dim=-1); n2 = torch.stack([-tg[:, 1], tg[:, 0]], -1)
    tree = cKDTree(ref_pts); dd, ii = tree.query(uv.detach().cpu().numpy()); q = torch.tensor(ref_pts[ii], dtype=torch.float32, device=dev)
    dd_t = torch.tensor(dd, dtype=torch.float32, device=dev)
    delta = ((q - uv) * n2).sum(-1); ok = (dd_t < max_px) & (delta.abs() < max_px)
    if min_align > 0.0:
        # Reject endpoint-snapping (e.g. bald temples under hair snapping diagonally down to an ear/hairline endpoint)
        ok = ok & ((dd_t < 4.0) | ((delta.abs() / dd_t.clamp(min=1e-3)) > min_align))
    f = Kt[0, 0]; x, y = pc[:, 0], pc[:, 1]
    J = torch.stack([torch.stack([f / z, torch.zeros_like(z), -f * x / z ** 2], -1), torch.stack([torch.zeros_like(z), f / z, -f * y / z ** 2], -1)], 1)     # (E,2,3) camera frame
    g = torch.einsum("ei,eic->ec", n2, J) @ Rt                                                                                                        # (E,3) px per metre, world frame
    gn = g.norm(dim=-1).clamp(min=1e-6)
    return ev[ok], (g / gn[:, None])[ok], (delta / gn)[ok]


def make_view(img_bgr, mask, K, R, t, dev="cuda", scale=1.0):
    import os
    if os.environ.get("VIEWMODE") == "sf":     # specular-free dichromatic channel: linear RGB minus its per-pixel minimum cancels an additive white highlight exactly
        c = img_bgr[..., ::-1].astype(np.float32) / 255.0; lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4); sf = lin - lin.min(-1, keepdims=True)
        g = (0.2126 * sf[..., 0] + 0.7152 * sf[..., 1] + 0.0722 * sf[..., 2]).astype(np.float32); g = g / max(float(np.percentile(g, 99.5)), 1e-6)
    else:
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    H, W = g.shape
    if os.environ.get("RGBNCC"):       # 3-channel NCC (concatenated zero-mean RGB patches): chroma evidence for lips/brows/eyelid edges; neon FT-1: -0.17..-0.22 mm literal on gt_2001/2004
        rgb = np.ascontiguousarray(img_bgr[..., ::-1].astype(np.float32) / 255.0)
        return dict(gray=g, rgb=rgb, img=torch.tensor(rgb.transpose(2, 0, 1).copy(), device=dev)[None], mask=mask, W=W, H=H, Kt=torch.tensor(K, dtype=torch.float32, device=dev),
                    Rt=torch.tensor(R, dtype=torch.float32, device=dev), tt=torch.tensor(t, dtype=torch.float32, device=dev))
    return dict(gray=g, img=torch.tensor(g, device=dev)[None, None], mask=mask, W=W, H=H, Kt=torch.tensor(K, dtype=torch.float32, device=dev),
                Rt=torch.tensor(R, dtype=torch.float32, device=dev), tt=torch.tensor(t, dtype=torch.float32, device=dev))


def fit(V0, F, head_w, views, refs, rounds=((0.012, 24), (0.008, 96), (0.005, 300), (0.003, 600)), step=0.0004, ncc_min=0.8, sharp_min=0.12, lam_ridge=1e-3,
        device="cuda", log=print, stride=6, rng_seed=0, contours=None, w_contour=1.0, vertex_rounds=((0.002, 30.0), (0.0015, 15.0)), gamma=1e-4, w_contour_v=0.0, basis="spectral", rbf_scales=(0.045, 0.028, 0.017, 0.010), affine=False, sym=False, r_asym=8.0, sym_scales=3, pre_sim=()):
    """views: dict name -> make_view(...). refs: names used as reference views (others = all other views). Returns fitted full-mesh vertices."""
    dev = device if torch.cuda.is_available() else "cpu"
    act = np.flatnonzero(head_w > 0.5); amap = -np.ones(len(V0), int); amap[act] = np.arange(len(act)); subf = amap[F]; subf = subf[(subf >= 0).all(1)]
    Vt = torch.tensor(V0[act], dtype=torch.float32, device=dev); Ft = torch.tensor(subf, dtype=torch.long, device=dev)
    if pre_sim:      # similarity pre-registration against the sweep points (large capture range): cameras from images alone leave the template misplaced by cm and mis-scaled by a few %
        cen = Vt.mean(0)
        for pi, span_ in enumerate(pre_sim):
            Pp, nn, SS, ww = [], [], [], []
            for rn in refs:
                r = sweep(Vt, Ft, views[rn], [v for n_, v in views.items() if n_ != rn], stride=stride, span=span_, step=max(step, span_ / 25), dev=dev, rng=np.random.default_rng(rng_seed))
                m = r["ok"] & (r["peak"] > ncc_min) & (r["sharp"] > sharp_min)
                if int(m.sum()) < 50: continue
                Pp.append(r["P"][m]); nn.append(r["n"][m]); SS.append((Vt[Ft[r["tri"][m]]] * r["bary"][m][..., None]).sum(1)); ww.append((r["peak"][m] - 0.7).clamp(min=0.05))
            if not Pp: continue
            Pp, nn, SS, ww = torch.cat(Pp), torch.cat(nn), torch.cat(SS), torch.cat(ww); rel = SS - cen; res = ((Pp - SS) * nn).sum(-1)
            J = torch.cat([nn, (nn * rel).sum(-1, keepdim=True), torch.linalg.cross(rel, nn)], 1)           # [t(3), scale, omega(3)]
            wt = ww.clone()
            for _ in range(5):
                Aw = J * wt[:, None].sqrt(); sol = torch.linalg.solve(Aw.T @ Aw + 1e-9 * torch.eye(7, device=dev), Aw.T @ (res * wt.sqrt()))
                r2 = res - J @ sol; wt = ww * torch.where(r2.abs() < 3e-3, torch.ones_like(r2), 3e-3 / r2.abs().clamp(min=1e-9))
            tvec, ds, om = sol[:3], sol[3], sol[4:7]; Kx = torch.tensor([[0, -om[2], om[1]], [om[2], 0, -om[0]], [-om[1], om[0], 0]], device=dev)
            Rm = torch.linalg.matrix_exp(Kx); Vt = cen + (1 + ds) * (Vt - cen) @ Rm.T + tvec
            log(f"   pre-sim {pi}: {len(res)} constraints, rms before {float(res.pow(2).mean().sqrt() * 1000):.2f} mm, after {float(r2.pow(2).mean().sqrt() * 1000):.2f} mm, scale {float(1 + ds):.4f}, shift {float(tvec.norm() * 1000):.2f} mm")
        V0 = V0.copy(); V0[act] = Vt.detach().cpu().numpy()
    if basis == "rbf":      # displacement as a smooth function of 3D POSITION (free-form deformation): extrapolates across gaps the surface graph cannot (eye sockets, mouth bag, far side)
        cols, lams, counts = [], [], []; Vn = V0[act]
        if affine:      # global affine trend (12 DoF) before the local RBFs: a Gaussian decays to 0 outside the data, an affine keeps head scale/proportion across unseen surface
            c0 = Vn.mean(0); cols.append(np.concatenate([np.ones((len(Vn), 1)), (Vn - c0) / 0.1], 1).astype(np.float32)); lams += [0.0] * 4; counts.append(4)
        from scipy.spatial import cKDTree as _KD; kd = _KD(Vn)
        cm, rm = [], []; Vm = Vn * np.array([-1.0, 1.0, 1.0])
        def _gauss(Q, g, sg): return np.concatenate([np.exp(-((Q[a:a + 4000, None, :] - g[None]) ** 2).sum(-1) / (2 * sg ** 2)).astype(np.float32) for a in range(0, len(Q), 4000)], 0)
        for si_, sg in enumerate(rbf_scales):
            lo, hi = Vn.min(0) - sg, Vn.max(0) + sg; g = np.stack(np.meshgrid(*[np.arange(l, h, sg) for l, h in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
            g = g[kd.query(g)[0] < 1.0 * sg]; pf = _gauss(Vn, g, sg)
            if not sym or si_ >= sym_scales:      # finest scale(s) stay plain: keeps the normal-equation size tractable
                cols.append(pf); lams += [1.0 / sg ** 2] * len(g); counts.append(len(g)); cm += [[1, 1, 1]] * len(g); rm += [1.0] * len(g)
            else:       # even family (y,z comps), odd family (x comp), plus a stiffer plain asymmetric family
                gh = g[g[:, 0] >= -1e-9]; pm = _gauss(Vm, gh, sg); pg = pf[:, :0]; ph = _gauss(Vn, gh, sg)
                cols += [ph + pm, ph - pm, pf]; n_h = len(gh); lams += [1.0 / sg ** 2] * (2 * n_h + len(g)); counts.append(2 * n_h + len(g))
                cm += [[0, 1, 1]] * n_h + [[1, 0, 0]] * n_h + [[1, 1, 1]] * len(g); rm += [1.0] * (2 * n_h) + [r_asym] * len(g)
        Phi = np.concatenate(cols, 1).astype(np.float32); lam = np.array(lams, np.float32); cmask_t = torch.tensor(np.array(cm if cm else [[1, 1, 1]] * Phi.shape[1], np.float32), device=dev); rmul_t = torch.tensor(np.array(rm if rm else [1.0] * Phi.shape[1], np.float32), device=dev); rounds = tuple((sp_, int(sum(counts[:min(i + 1 + (1 if affine else 0), len(counts))]))) for i, (sp_, _) in enumerate(rounds)); log(f"rbf basis {counts}")
        kmax = Phi.shape[1]; Phi_t = torch.tensor(Phi, dtype=torch.float32, device=dev); lam_t = torch.tensor(lam, dtype=torch.float32, device=dev); Phi = None
    else:
        kmax = max(k for _, k in rounds); Phi, lam = _spectral_basis(subf, len(act), kmax); cmask_t = torch.ones(kmax, 3, device=dev); rmul_t = torch.ones(kmax, device=dev)
    if Phi is not None: Phi_t = torch.tensor(Phi, dtype=torch.float32, device=dev); lam_t = torch.tensor(lam, dtype=torch.float32, device=dev)
    C = torch.zeros(kmax, 3, device=dev); rng = np.random.default_rng(rng_seed)
    edges, efaces = _edge_table(subf)
    for ri, (span, kk) in enumerate(rounds):
        X = Vt + Phi_t @ C
        rows = []
        for rn in refs:
            others = [v for n, v in views.items() if n != rn]
            r = sweep(X, Ft, views[rn], others, stride=stride, span=span, step=step, dev=dev, rng=rng)
            m = r["ok"] & (r["peak"] > ncc_min) & (r["sharp"] > sharp_min)
            log(f"round {ri} ref {rn}: {int(m.sum())}/{len(m)} confident (span {span*1000:.0f} mm, modes {kk})")
            rows.append({k: v[m] for k, v in r.items() if k != "dist"} | {"dist": r["dist"][m]})
        P = torch.cat([r["P"] for r in rows]); n = torch.cat([r["n"] for r in rows]); tri = torch.cat([r["tri"] for r in rows]); bw = torch.cat([r["bary"] for r in rows])
        wgt = torch.cat([(r["peak"] - 0.7).clamp(min=0.05) for r in rows]); S = (X[Ft[tri]] * bw[..., None]).sum(1)
        res = ((P - S) * n).sum(-1)                                                       # signed point-to-plane distance (m) at the current surface point
        Phi_s = (Phi_t[Ft[tri]] * bw[:, :, None]).sum(1)[:, :kk]                      # (M,kk): basis rows of the constrained surface points
        if contours:
            cn, cr, cw_ = [], [], []
            for vn, rp in contours.items():
                ev, nn_, rr = contour_constraints(X, Ft, edges, efaces, views[vn], rp, dev=dev)
                cn.append(nn_); cr.append(rr); cw_.append(0.5 * (Phi_t[ev[:, 0]] + Phi_t[ev[:, 1]])[:, :kk])
            if cn:
                log(f"   contour constraints: {sum(len(x) for x in cr)}, residual rms {float(torch.cat(cr).pow(2).mean().sqrt() * 1000):.3f} mm")
                n = torch.cat([n] + cn); res = torch.cat([res] + cr); Phi_s = torch.cat([Phi_s] + cw_)
                wgt = torch.cat([wgt, torch.full((sum(len(x) for x in cr),), 0.3 * w_contour, device=dev)]); P = torch.cat([P] + [torch.zeros(len(x), 3, device=dev) for x in cr]); S = torch.cat([S] + [torch.zeros(len(x), 3, device=dev) for x in cr])
        ws = wgt.clone()
        cm_flat = cmask_t[:kk].reshape(-1); Mrows = len(P); CH = 4096
        def _rows(a0, a1): x_ = (Phi_s[a0:a1, :, None] * n[a0:a1, None, :]); return x_.reshape(x_.shape[0], kk * 3) * cm_flat
        for it in range(4):                                                           # IRLS (Huber, 1.5 mm); normal equations accumulated in row chunks (no full A / Aw copies: memory)
            G = torch.zeros(kk * 3, kk * 3, device=dev); rhs = torch.zeros(kk * 3, device=dev)
            for a0 in range(0, Mrows, CH):
                Ac = _rows(a0, a0 + CH); wc = ws[a0:a0 + CH]; G += Ac.T @ (Ac * wc[:, None]); rhs += Ac.T @ (wc * res[a0:a0 + CH]); del Ac
            alpha = lam_ridge * float(torch.trace(G)) / G.shape[0]
            reg = (alpha * rmul_t[:kk, None] * (1.0 + 20.0 * (lam_t[:kk] / lam_t[kk - 1].clamp(min=1e-12)))[:, None]).expand(kk, 3).reshape(-1)
            G.diagonal().add_(reg); sol = torch.linalg.solve(G, rhs).reshape(kk, 3); del G
            r2 = torch.cat([res[a0:a0 + CH] - _rows(a0, a0 + CH) @ sol.reshape(-1) for a0 in range(0, Mrows, CH)])
            ws = wgt * torch.where(r2.abs() < 1.5e-3, torch.ones_like(r2), 1.5e-3 / r2.abs().clamp(min=1e-9))
        C = C.clone(); C[:kk] = C[:kk] + sol
        log(f"   round {ri}: constraints {len(P)}, residual rms before {float(res.pow(2).mean().sqrt() * 1000):.3f} mm, after {float(r2.pow(2).mean().sqrt() * 1000):.3f} mm")
    # ---- final rounds: per-vertex displacement (sparse CG), uniform-Laplacian smoothness on the delta, so local detail (nose, nostrils, jaw) is reachable ----
    import scipy.sparse as sp, scipy.sparse.linalg as spl
    nv = len(act); D = torch.zeros(nv, 3, device=dev)
    ee = np.concatenate([subf[:, [0, 1]], subf[:, [1, 2]], subf[:, [2, 0]]]); ee = np.unique(np.sort(ee, 1), axis=0)
    Wg = sp.coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(nv, nv)); Wg = Wg + Wg.T; Lp = sp.diags(np.asarray(Wg.sum(1)).ravel()) - Wg
    L3 = sp.kron(Lp, sp.eye(3)).tocsr(); LtL = (L3.T @ L3).tocsr()
    for vi, (span, beta) in enumerate(vertex_rounds):
        X = Vt + Phi_t @ C + D; rows = []
        for rn in refs:
            others = [v for n, v in views.items() if n != rn]
            r = sweep(X, Ft, views[rn], others, stride=stride, span=span, step=step, dev=dev, rng=rng)
            m = r["ok"] & (r["peak"] > ncc_min) & (r["sharp"] > sharp_min); rows.append({k: v[m] for k, v in r.items()})
        P = torch.cat([r["P"] for r in rows]); n = torch.cat([r["n"] for r in rows]); tri = torch.cat([r["tri"] for r in rows]); bw = torch.cat([r["bary"] for r in rows])
        wgt = torch.cat([(r["peak"] - 0.7).clamp(min=0.05) for r in rows]); S = (X[Ft[tri]] * bw[..., None]).sum(1); res = ((P - S) * n).sum(-1)
        w = (wgt * torch.where(res.abs() < 1.5e-3, torch.ones_like(res), 1.5e-3 / res.abs().clamp(min=1e-9))).cpu().numpy().astype(np.float64)
        trin = Ft[tri].cpu().numpy(); b_ = bw.cpu().numpy().astype(np.float64); n_ = n.cpu().numpy().astype(np.float64); res_np = res.cpu().numpy().astype(np.float64)
        if contours and w_contour_v > 0:   # silhouette rows (edge midpoints, point-to-plane in the image-normal direction) so the per-vertex stage can close the outline
            for vn, rp in contours.items():
                ev, nn_, rr_ = contour_constraints(X, Ft, edges, efaces, views[vn], rp, dev=dev)
                if len(rr_) == 0: continue
                e3 = np.concatenate([ev.cpu().numpy(), ev.cpu().numpy()[:, :1]], 1); trin = np.concatenate([trin, e3]); b_ = np.concatenate([b_, np.tile([0.5, 0.5, 0.0], (len(e3), 1))])
                n_ = np.concatenate([n_, nn_.cpu().numpy().astype(np.float64)]); res_np = np.concatenate([res_np, rr_.cpu().numpy().astype(np.float64)]); w = np.concatenate([w, np.full(len(e3), w_contour_v)])
        Mn = len(trin)
        rr = np.repeat(np.arange(Mn), 9); cc = (trin[:, :, None] * 3 + np.arange(3)[None, None, :]).transpose(0, 1, 2).reshape(Mn, 9)
        vals = (b_[:, :, None] * n_[:, None, :]).reshape(Mn, 9)
        A = sp.csr_matrix((vals.ravel(), (rr, cc.ravel())), shape=(Mn, 3 * nv)); Wm = sp.diags(w)
        H = (A.T @ Wm @ A) + beta * 1e-4 * (A.T @ Wm @ A).diagonal().mean() * LtL + gamma * (A.T @ Wm @ A).diagonal().mean() * sp.eye(3 * nv)
        x, info = spl.cg(H.tocsr(), A.T @ (Wm @ res_np), maxiter=400, rtol=1e-6)
        D = D + torch.tensor(x.reshape(nv, 3), dtype=torch.float32, device=dev)
        rr_after = res_np - A @ x
        log(f"   vertex round {vi}: constraints {Mn}, residual rms before {float(np.sqrt((res_np ** 2).mean()) * 1000):.3f} mm, after {float(np.sqrt((rr_after ** 2).mean()) * 1000):.3f} mm, cg info {info}")
    Vout = V0.copy(); Vout[act] = (Vt + Phi_t @ C + D).detach().cpu().numpy()
    return Vout


# ====================================================================================================
# Candidate N1: Template-Free Warm-Start RBF (RootSIFT + In-Image Landmarks + Clean Skin Contours)
#               + High-Coverage 6-Channel (RGB + Sobel + HighPass) Multi-View NCC + Tangential LM
#               + 3-Round Fine Per-Vertex CG
# ====================================================================================================

def make_view_6ch(img_bgr: np.ndarray, alpha: np.ndarray, nonhair: np.ndarray, K, R, t, dev: str = "cuda") -> dict:
    """Build 6-channel photometric + gradient feature view: [R, G, B, 0.5*Sobel_x, 0.5*Sobel_y, 3*HighPass]."""
    dev = dev if torch.cuda.is_available() else "cpu"
    rgb = np.ascontiguousarray(img_bgr[..., ::-1].astype(np.float32) / 255.0)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.5
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.5
    hp = (gray - cv2.GaussianBlur(gray, (0, 0), 4.0)) * 3.0
    feat = np.concatenate([rgb, gx[..., None], gy[..., None], hp[..., None]], axis=-1)
    H, W = gray.shape
    return dict(
        gray=gray,
        rgb=rgb,
        feat=feat,
        img=torch.tensor(feat.transpose(2, 0, 1).copy(), dtype=torch.float32, device=dev)[None],
        mask=nonhair.astype(bool),
        alpha=alpha.astype(bool),
        refmask=nonhair.astype(bool),
        W=W,
        H=H,
        K=np.asarray(K, np.float64),
        R=np.asarray(R, np.float64),
        t=np.asarray(t, np.float64),
        Kt=torch.tensor(K, dtype=torch.float32, device=dev),
        Rt=torch.tensor(R, dtype=torch.float32, device=dev),
        tt=torch.tensor(t, dtype=torch.float32, device=dev),
    )


def _triangulate_2view(K1, R1, t1, uv1, K2, R2, t2, uv2):
    P1 = K1 @ np.hstack([R1, t1[:, None]])
    P2 = K2 @ np.hstack([R2, t2[:, None]])
    X4 = cv2.triangulatePoints(P1, P2, uv1.T.astype(np.float64), uv2.T.astype(np.float64))
    X = (X4[:3] / np.where(np.abs(X4[3:4]) > 1e-12, X4[3:4], 1e-12)).T
    c1 = -R1.T @ t1
    c2 = -R2.T @ t2
    r1 = X - c1; r1 /= np.maximum(np.linalg.norm(r1, axis=1, keepdims=True), 1e-12)
    r2 = X - c2; r2 /= np.maximum(np.linalg.norm(r2, axis=1, keepdims=True), 1e-12)
    par_deg = np.degrees(np.arccos(np.clip((r1 * r2).sum(1), -1.0, 1.0)))

    def _rep(K, R, t, uv):
        pc = X @ R.T + t
        pr = pc @ K.T
        pr = pr[:, :2] / np.where(np.abs(pr[:, 2:3]) > 1e-9, pr[:, 2:3], 1e-9)
        return np.linalg.norm(pr - uv, axis=1), pc[:, 2]

    e1, z1 = _rep(K1, R1, t1, uv1)
    e2, z2 = _rep(K2, R2, t2, uv2)
    return X, np.maximum(e1, e2), np.minimum(z1, z2), par_deg


def extract_rootsift_cloud(
    views: dict,
    pairs: list[tuple[str, str]] | None = None,
    max_reproj: float = 0.75,
    min_par_deg: float = 10.0,
) -> np.ndarray:
    """Template-free dense RootSIFT 3D skin cloud (~0.07-0.09 mm median accuracy)."""
    from scipy.spatial import cKDTree

    vnames = [vn for vn in views if "back" not in vn.lower()]
    if pairs is None:
        pairs = [(vnames[i], vnames[j]) for i in range(len(vnames)) for j in range(i + 1, len(vnames))]
    sift = cv2.SIFT_create(nfeatures=45000, contrastThreshold=0.0025)
    kp_cache, ds_cache = {}, {}
    for vn in vnames:
        v = views[vn]
        g_u8 = np.clip(v["gray"] * 255.0, 0, 255).astype(np.uint8)
        m_u8 = (v["refmask"].astype(np.uint8)) * 255
        kp, ds = sift.detectAndCompute(g_u8, m_u8)
        if ds is not None and len(kp) > 0:
            ds = np.sqrt(ds / (ds.sum(1, keepdims=True) + 1e-7)).astype(np.float32)
        kp_cache[vn], ds_cache[vn] = kp, ds

    pts_all = []
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    for va, vb in pairs:
        if va not in views or vb not in views:
            continue
        if ds_cache.get(va) is None or ds_cache.get(vb) is None:
            continue
        ms = bf.match(ds_cache[va], ds_cache[vb])
        if len(ms) < 20:
            continue
        pA = np.array([kp_cache[va][m.queryIdx].pt for m in ms], np.float64)
        pB = np.array([kp_cache[vb][m.trainIdx].pt for m in ms], np.float64)
        A, B = views[va], views[vb]
        X, err, zmin, par = _triangulate_2view(A["K"], A["R"], A["t"], pA, B["K"], B["R"], B["t"], pB)
        ok = (err < max_reproj) & (zmin > 0.20) & (zmin < 6.0) & (par > min_par_deg)
        if ok.sum() > 20:
            pts_all.append(X[ok])
    if not pts_all:
        return np.zeros((0, 3), np.float64)
    Q = np.concatenate(pts_all, axis=0)
    if len(Q) > 50:
        med = np.median(Q, axis=0)
        Q = Q[np.linalg.norm(Q - med, axis=1) < 0.25]
    if len(Q) > 50:
        kd = cKDTree(Q)
        dd, _ = kd.query(Q, k=min(10, len(Q)))
        dmean = dd[:, 1:].mean(1)
        thr = max(0.008, float(np.percentile(dmean, 96)) * 1.5)
        Q = Q[dmean < thr]
    return Q


def sweep_6ch(
    X, Ft, refv, others, stride=4, span=0.010, step=0.0003, cos_min=0.14, tex_min=0.0025,
    dev="cuda", chunk=1200, max_pts=55000, rng=None, halves=(4, 7), occl_tol=0.004,
):
    """6-channel (RGB + Sobel + HighPass) slanted-plane multi-view NCC with lower grazing cutoff & ~hair masking."""
    A = refv; W, H = A["W"], A["H"]; Kt = A["Kt"]; Rt = A["Rt"]; tt = A["tt"]
    idb, bary = id_buffer(X, Ft, Kt, Rt, tt, W, H, smax=40)
    idv = idb.reshape(H, W).cpu().numpy()
    hmax = max(halves)
    ys, xs = np.mgrid[hmax + 2:H - hmax - 2:stride, hmax + 2:W - hmax - 2:stride]
    ys = ys.ravel(); xs = xs.ravel()
    ok = (idv[ys, xs] >= 0) & A["refmask"][ys, xs]

    sd = np.zeros((H, W), np.float32)
    for ch in [A["rgb"][..., 0], A["rgb"][..., 1], A["rgb"][..., 2], A["feat"][..., 5]]:
        c_ = np.ascontiguousarray(ch, dtype=np.float32)
        mu = cv2.blur(c_, (2 * hmax + 1, 2 * hmax + 1))
        sd = np.maximum(sd, np.sqrt(np.maximum(cv2.blur(c_ * c_, (2 * hmax + 1, 2 * hmax + 1)) - mu * mu, 0)))
    ok &= sd[ys, xs] > tex_min
    ys, xs = ys[ok], xs[ok]
    if len(ys) > max_pts:
        sel = (rng or np.random.default_rng(0)).choice(len(ys), max_pts, replace=False)
        ys, xs = ys[sel], xs[sel]

    tri = torch.tensor(idv[ys, xs], device=dev, dtype=torch.long)
    bw = bary.reshape(H, W, 3)[torch.tensor(ys, device=dev), torch.tensor(xs, device=dev)]
    fn = torch.nn.functional.normalize(torch.linalg.cross(X[Ft[:, 1]] - X[Ft[:, 0]], X[Ft[:, 2]] - X[Ft[:, 0]]), dim=-1)
    P3 = (X[Ft[tri]] * bw[..., None]).sum(1)
    nrm = fn[tri]
    cam = -Rt.T @ tt
    ray = torch.nn.functional.normalize(P3 - cam, dim=-1)
    d0 = (P3 - cam).norm(dim=-1)
    cos_ref = -(ray * nrm).sum(-1)
    keep = torch.nonzero(cos_ref > cos_min)[:, 0]
    ys, xs = ys[keep.cpu().numpy()], xs[keep.cpu().numpy()]
    tri, bw, P3, nrm, ray, d0, cos_ref = tri[keep], bw[keep], P3[keep], nrm[keep], ray[keep], d0[keep], cos_ref[keep]

    deltas = torch.arange(-span, span + 1e-9, step, device=dev)
    nd = len(deltas)
    N = len(P3)
    if N == 0:
        empty3 = torch.zeros((0, 3), device=dev); empty1 = torch.zeros((0,), device=dev)
        return dict(P=empty3, P3=empty3, n=empty3, tri=torch.zeros((0,), dtype=torch.long, device=dev),
                    bary=empty3, peak=empty1, sharp=empty1, ok=torch.zeros((0,), dtype=torch.bool, device=dev), dist=empty1, cos=empty1)

    best = torch.zeros(N, nd, device=dev)
    wsum = torch.zeros(N, 1, device=dev)
    ptA = torch.tensor(np.stack([xs, ys], 1), dtype=torch.float32, device=dev)
    Kinv = torch.linalg.inv(Kt)

    gates = []
    for ob in others:
        cb = -ob["Rt"].T @ ob["tt"]
        dirb = torch.nn.functional.normalize(cb - P3, dim=-1)
        cosb = (dirb * nrm).sum(-1)
        pcb = P3 @ ob["Rt"].T + ob["tt"]
        uvb = pcb @ ob["Kt"].T; uvb = uvb[:, :2] / uvb[:, 2:3]
        px = uvb[:, 0].round().long().clamp(0, ob["W"] - 1)
        py = uvb[:, 1].round().long().clamp(0, ob["H"] - 1)
        inb = (uvb[:, 0] > 3) & (uvb[:, 0] < ob["W"] - 4) & (uvb[:, 1] > 3) & (uvb[:, 1] < ob["H"] - 4)
        dm = _depth_map(X, Ft, ob, dev)
        mk = torch.tensor(ob["mask"], device=dev)
        vis = ((cosb > cos_min) & inb & mk[py, px] & (pcb[:, 2] <= dm[py, px] + occl_tol)).float()
        par = (dirb * (-ray)).sum(-1).clamp(-1, 1)
        sinp = (1 - par ** 2).clamp(min=0).sqrt()
        wv = vis * (cosb.clamp(min=0) ** 1.15) * (sinp / 0.45).clamp(0.25, 1.0)
        gates.append(wv)

    for hf in halves:
        o = torch.arange(-hf, hf + 1, device=dev, dtype=torch.float32)
        oy, ox = torch.meshgrid(o, o, indexing="ij")
        offh = torch.stack([ox, oy], -1).reshape(-1, 2)
        for c0 in range(0, N, chunk):
            sl = slice(c0, min(N, c0 + chunk))
            uvA = ptA[sl][:, None, :] + offh[None]
            rd = torch.cat([uvA, torch.ones_like(uvA[..., :1])], -1) @ Kinv.T @ Rt
            ia = _sample(A["img"], uvA, W, H)
            a = _zm(ia)
            an = a.norm(dim=1) + 1e-6
            for oi, ob in enumerate(others):
                wv = gates[oi][sl]
                if float(wv.max()) <= 0:
                    continue
                for j in range(nd):
                    dl = deltas[j]
                    Pc = cam + ray[sl] * (d0[sl] + dl)[:, None]
                    den = (rd * nrm[sl][:, None]).sum(-1)
                    den = torch.where(den.abs() < 1e-3, torch.full_like(den, -1e-3), den)
                    lam = ((Pc - cam)[:, None] * nrm[sl][:, None]).sum(-1) / den
                    Pp = cam + rd * lam[..., None]
                    pc = Pp @ ob["Rt"].T + ob["tt"]
                    uvB = pc @ ob["Kt"].T; uvB = uvB[..., :2] / uvB[..., 2:3]
                    ib = _sample(ob["img"], uvB, ob["W"], ob["H"])
                    b = _zm(ib)
                    ncc = (a * b).sum(1) / (an * (b.norm(dim=1) + 1e-6))
                    best[sl, j] += ncc * wv
            wsum[sl, 0] += sum(g[sl] for g in gates)

    best = best / wsum.clamp(min=1e-6)
    wsum = wsum / len(halves)
    pk, k = best.max(1)
    kc = k.clamp(1, nd - 2)
    y0 = best.gather(1, (kc - 1)[:, None])[:, 0]
    y1 = best.gather(1, kc[:, None])[:, 0]
    y2 = best.gather(1, (kc + 1)[:, None])[:, 0]
    den = (y0 - 2 * y1 + y2)
    sub = torch.where(den.abs() > 1e-6, 0.5 * (y0 - y2) / den, torch.zeros_like(den)).clamp(-1, 1)
    dsel = deltas[kc] + sub * step
    interior = (k > 0) & (k < nd - 1) & (wsum[:, 0] > 0.12)
    far_off = max(4, int(round(0.0020 / step)))
    far = torch.stack([
        best.gather(1, (k - far_off).clamp(0, nd - 1)[:, None])[:, 0],
        best.gather(1, (k + far_off).clamp(0, nd - 1)[:, None])[:, 0],
    ], 1).max(1).values
    Pn = cam + ray * (d0 + dsel)[:, None]
    return dict(P=Pn, P3=P3, n=nrm, tri=tri, bary=bw, peak=pk, sharp=pk - far, ok=interior, dist=dsel, cos=cos_ref)


def _n1_landmark_rows(X, Ft, Phi_t, kk, views, lm2d, lfi_sub, lbc_t, lhit_sub, tangential_on_2v: bool, max_px: float = 120.0, dev="cuda"):
    """In-image & foreground-gated 2D landmark reprojection rows (full on 1v; full or tangential-only on >=2v)."""
    if not lm2d or lfi_sub is None or not lhit_sub.any():
        return None
    fn = torch.nn.functional.normalize(torch.linalg.cross(X[Ft[:, 1]] - X[Ft[:, 0]], X[Ft[:, 2]] - X[Ft[:, 0]]), dim=-1)
    P_lm = (X[Ft[lfi_sub]] * lbc_t[..., None]).sum(1)
    N_lm = fn[lfi_sub]
    Phi_lm = (Phi_t[Ft[lfi_sub]] * lbc_t[..., None]).sum(1)[:, :kk]

    vis_cnt = torch.zeros(len(lfi_sub), dtype=torch.long, device=dev)
    view_ok = {}
    for vn, L in lm2d.items():
        if vn not in views:
            continue
        v = views[vn]
        W, H = v["W"], v["H"]
        in_img = (L[:, 0] >= 20) & (L[:, 0] < W - 20) & (L[:, 1] >= 20) & (L[:, 1] < H - 20)
        xi = np.clip(np.round(L[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(L[:, 1]).astype(int), 0, H - 1)
        in_fg = in_img & v["refmask"][yi, xi]
        in_fg_t = torch.tensor(in_fg, dtype=torch.bool, device=dev)
        cam = -v["Rt"].T @ v["tt"]
        cosv = (torch.nn.functional.normalize(cam - P_lm, dim=-1) * N_lm).sum(-1)
        ok = torch.tensor(lhit_sub, device=dev) & in_fg_t & (cosv > (0.10 if "front" in vn.lower() else 0.35))
        view_ok[vn] = ok
        vis_cnt += ok.long()

    n_list, r_list, p_list, w_list = [], [], [], []
    for vn, L in lm2d.items():
        if vn not in view_ok:
            continue
        v = views[vn]
        idx = torch.nonzero(view_ok[vn])[:, 0]
        if len(idx) == 0:
            continue
        Pm = P_lm[idx]; Nm = N_lm[idx]; Phim = Phi_lm[idx]
        Lt = torch.tensor(L, dtype=torch.float32, device=dev)[idx]
        pc = Pm @ v["Rt"].T + v["tt"]
        z = pc[:, 2].clamp(min=0.1)
        uv = (pc @ v["Kt"].T)[:, :2] / z[:, None]
        duv = Lt - uv
        good = duv.norm(dim=-1) < max_px
        if not good.any():
            continue
        idx, Pm, Nm, Phim, pc, z, duv = idx[good], Pm[good], Nm[good], Phim[good], pc[good], z[good], duv[good]
        f = v["Kt"][0, 0]
        x, y = pc[:, 0], pc[:, 1]
        J_cam = torch.stack([
            torch.stack([f / z, torch.zeros_like(z), -f * x / (z * z)], -1),
            torch.stack([torch.zeros_like(z), f / z, -f * y / (z * z)], -1),
        ], 1)
        J_w = torch.einsum("mij,jk->mik", J_cam, v["Rt"])
        is_2v = vis_cnt[idx] >= 2
        if tangential_on_2v:
            J_dot_n = (J_w * Nm[:, None, :]).sum(-1, keepdim=True)
            J_tan = J_w - J_dot_n * Nm[:, None, :]
            J_use = torch.where(is_2v[:, None, None], J_tan, J_w)
        else:
            J_use = J_w
        for ax in range(2):
            g = J_use[:, ax, :]
            gn = g.norm(dim=-1)
            keep = gn > 50.0
            if not keep.any():
                continue
            n_list.append(g[keep] / gn[keep, None])
            r_list.append((duv[keep, ax] / gn[keep]).clamp(-0.025, 0.025))
            p_list.append(Phim[keep])
            w_row = torch.where(is_2v[keep], torch.full((int(keep.sum()),), 0.70, device=dev), torch.full((int(keep.sum()),), 2.40, device=dev))
            w_list.append(w_row)
    if not n_list:
        return None
    return torch.cat(n_list), torch.cat(r_list), torch.cat(p_list), torch.cat(w_list)


def _n1_sift_rows(X, Ft, Phi_t, kk, S3d_np: np.ndarray, max_dist: float = 0.008, dev="cuda"):
    from scipy.spatial import cKDTree

    if S3d_np is None or len(S3d_np) < 20:
        return None
    X_np = X.detach().cpu().numpy()
    Ft_np = Ft.detach().cpu().numpy()
    fn = np.cross(X_np[Ft_np[:, 1]] - X_np[Ft_np[:, 0]], X_np[Ft_np[:, 2]] - X_np[Ft_np[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    fc = X_np[Ft_np].mean(1)
    kd = cKDTree(fc)
    dd, fi = kd.query(S3d_np)
    keep = dd < max_dist
    if keep.sum() < 20:
        return None
    Q = torch.tensor(S3d_np[keep], dtype=torch.float32, device=dev)
    tri = torch.tensor(fi[keep], dtype=torch.long, device=dev)
    n = torch.tensor(fn[fi[keep]], dtype=torch.float32, device=dev)
    S = X[Ft[tri]].mean(1)
    res = ((Q - S) * n).sum(-1)
    ok = res.abs() < max_dist
    if ok.sum() < 20:
        return None
    Phi_s = Phi_t[Ft[tri[ok]]].mean(1)[:, :kk]
    return n[ok], res[ok], Phi_s, tri[ok]


def _build_rbf_basis(Vn: np.ndarray, rbf_scales: tuple[float, ...], dev: str):
    from scipy.spatial import cKDTree

    kd = cKDTree(Vn)
    def _gauss(Q, g, sg):
        return np.concatenate([np.exp(-((Q[a:a + 4000, None, :] - g[None]) ** 2).sum(-1) / (2 * sg ** 2)).astype(np.float32)
                               for a in range(0, len(Q), 4000)], 0)
    cols, lams, counts = [], [], []
    for sg in rbf_scales:
        lo, hi = Vn.min(0) - sg, Vn.max(0) + sg
        g = np.stack(np.meshgrid(*[np.arange(l, h, sg) for l, h in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
        g = g[kd.query(g)[0] < 1.0 * sg]
        cols.append(_gauss(Vn, g, sg))
        lams += [1.0 / sg ** 2] * len(g)
        counts.append(len(g))
    Phi_t = torch.tensor(np.concatenate(cols, 1).astype(np.float32), device=dev)
    lam_t = torch.tensor(np.array(lams, np.float32), device=dev)
    return Phi_t, lam_t, counts


def _n7_rigid_harmonic_polish(
    V0: np.ndarray,
    Vout: np.ndarray,
    F: np.ndarray,
    head_w: np.ndarray,
    views: dict,
    *,
    w_smooth: float = 2.0,
    w_obs: float = 200.0,
    w_unseen: float = 0.05,
    log=print,
) -> np.ndarray:
    """N7 Rigid-Aligned Harmonic Residual Polish (ZERO GT!).

    Fits a 6-DoF rigid transform (R, t) aligning V0 -> Vout on self-observed true-skin vertices,
    then harmonically smooths the residual U = Vout - V_rigid across unseen head surfaces
    (hair-covered skull, under-jaw, cavities) while tightly pinning observed skin vertices.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    nv = len(V0)
    # 1. Self-computed visibility on Vout using each view's true_skin mask (views[vn]["mask"])
    fn = np.cross(Vout[F[:, 1]] - Vout[F[:, 0]], Vout[F[:, 2]] - Vout[F[:, 0]])
    fn_n = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    fn = fn / fn_n
    vn_w = np.zeros_like(Vout)
    for k_ in range(3):
        np.add.at(vn_w, F[:, k_], fn)
    vn_w /= np.maximum(np.linalg.norm(vn_w, axis=1, keepdims=True), 1e-12)

    n_skin = np.zeros(nv, np.int32)
    for vn_name, v in views.items():
        if "back" in vn_name.lower():
            continue
        K = v["Kt"].detach().cpu().numpy().astype(np.float64)
        R = v["Rt"].detach().cpu().numpy().astype(np.float64)
        t = v["tt"].detach().cpu().numpy().astype(np.float64)
        W, H = int(v["W"]), int(v["H"])
        ts = v["mask"]
        s = 512.0 / max(W, H)
        w, h = int(round(W * s)), int(round(H * s))
        Xc = Vout @ R.T + t
        z = Xc[:, 2]
        u = K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        vv = K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        front_f = (vn_w @ R.T)[:, 2] < -0.15
        in_b = (z > 0.05) & (u >= 2) & (u < W - 2) & (vv >= 2) & (vv < H - 2) & front_f
        # Fast dense z-buffer on 512 grid
        T = Xc[F]
        pts = np.vstack([Xc, T.mean(1), 0.5 * (T[:, 0] + T[:, 1]), 0.5 * (T[:, 1] + T[:, 2]), 0.5 * (T[:, 2] + T[:, 0])])
        pz = pts[:, 2]
        pu = (K[0, 0] * pts[:, 0] / np.maximum(pz, 1e-6) + K[0, 2]) * s
        pv = (K[1, 1] * pts[:, 1] / np.maximum(pz, 1e-6) + K[1, 2]) * s
        ok = (pz > 0.05) & (pu >= 0) & (pu < w) & (pv >= 0) & (pv < h)
        zbuf = np.full((h, w), np.inf, np.float64)
        np.minimum.at(zbuf, (pv[ok].astype(np.int32), pu[ok].astype(np.int32)), pz[ok])
        zbuf = cv2.erode(zbuf.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.float64)
        ui_s = np.clip((u * s).astype(np.int32), 0, w - 1)
        vi_s = np.clip((vv * s).astype(np.int32), 0, h - 1)
        vis = in_b & (z <= zbuf[vi_s, ui_s] + 0.004)
        ui = np.clip(np.round(u).astype(int), 0, W - 1)
        vi = np.clip(np.round(vv).astype(int), 0, H - 1)
        n_skin += (vis & ts[vi, ui]).astype(np.int32)

    anc = (n_skin >= 1) & (head_w > 0.5) & (V0[:, 2] > 1.48)
    if int(anc.sum()) < 200:
        return Vout

    # 2. 6-DoF rigid alignment (R, t) from V0[anc] -> Vout[anc]
    cs = V0[anc].mean(0)
    cd = Vout[anc].mean(0)
    A = V0[anc] - cs
    B_ = Vout[anc] - cd
    U_, _, Vt_ = np.linalg.svd(A.T @ B_)
    R_r = Vt_.T @ U_.T
    if np.linalg.det(R_r) < 0:
        Vt_[-1] *= -1
        R_r = Vt_.T @ U_.T
    t_r = cd - cs @ R_r.T
    V_rig = V0 @ R_r.T + t_r

    # 3. Graph Laplacian harmonic continuation of residual U = Vout - V_rig
    e01, e12, e20 = F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]
    edges = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
    Adj = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(nv, nv)).tocsr()
    Adj.data[:] = 1.0
    deg = np.maximum(np.asarray(Adj.sum(1)).ravel(), 1.0)
    L = (sp.eye(nv, format="csr") - sp.diags(1.0 / deg) @ Adj).tocsr()

    aw = np.where(anc, w_obs, w_unseen)
    aw[(V0[:, 2] < 1.44) | (head_w <= 0.1)] = 500.0
    H_mat = (w_smooth * (L.T @ L) + sp.diags(aw, format="csr")).tocsc()
    lu = spl.splu(H_mat)
    U_in = Vout - V_rig
    U_out = np.column_stack([lu.solve(aw * U_in[:, ax]) for ax in range(3)])
    fade = np.clip((V0[:, 2] - 1.44) / 0.04, 0.0, 1.0) * np.clip(head_w, 0.0, 1.0)
    V_fin = Vout + fade[:, None] * ((V_rig + U_out) - Vout)
    log(f"  [N7 Harmonic] anc={int(anc.sum())} | rms shift={float(np.linalg.norm(V_fin - Vout, axis=1)[head_w > 0.5].mean()*1000):.3f} mm")
    return V_fin


def fit_n1(
    V0: np.ndarray,
    F: np.ndarray,
    head_w: np.ndarray,
    views: dict,
    refs: list[str],
    contours: dict | None = None,
    lm2d: dict | None = None,
    lfi: np.ndarray | None = None,
    lbc: np.ndarray | None = None,
    lhit: np.ndarray | None = None,
    S3d: np.ndarray | None = None,
    device: str = "cuda",
    log=print,
) -> np.ndarray:
    """Candidate N1 production solver:
      1. Stage 1.5 Template-Free Warm-Start RBF (w0: in-image landmarks; w1-w3: balanced RootSIFT + LM + contours).
      2. Stage 2 4-round 6-channel (RGB + Sobel + HighPass) slanted-plane NCC + RootSIFT + tangential LM + contours.
      3. 3-round fine per-vertex sparse CG (down to 1mm span, 0.1mm step, stride=2, halves=(3,5)).
    """
    import scipy.sparse as sp, scipy.sparse.linalg as spl

    dev = device if torch.cuda.is_available() else "cpu"
    if S3d is None:
        S3d = extract_rootsift_cloud(views)
        log(f"  [N1] extracted template-free RootSIFT cloud: {len(S3d)} 3D skin pts")

    act = np.flatnonzero(head_w > 0.5)
    amap = -np.ones(len(V0), int); amap[act] = np.arange(len(act))
    subf = amap[F]; keep_f = (subf >= 0).all(1)
    f_old_to_new = -np.ones(len(F), int); f_old_to_new[keep_f] = np.arange(int(keep_f.sum()))
    subf = subf[keep_f]

    lfi_sub = lbc_t = lhit_sub = None
    if lfi is not None and lbc is not None and lhit is not None and lm2d:
        lfi_sub_all = f_old_to_new[lfi]
        lhit_sub = np.asarray(lhit, bool) & (lfi_sub_all >= 0)
        lfi_sub = torch.tensor(np.maximum(lfi_sub_all, 0), dtype=torch.long, device=dev)
        lbc_t = torch.tensor(lbc, dtype=torch.float32, device=dev)

    Ft = torch.tensor(subf, dtype=torch.long, device=dev)
    edges, efaces = _edge_table(subf)

    # ---- Stage 1.5: Template-Free Warm-Start RBF (smoothly closes 15-25mm warp with ZERO skull overhang!) ----
    has_dense_sift = len(S3d) >= 150
    alpha_ws_mult = 0.13 if has_dense_sift else 0.24
    Vt0 = torch.tensor(V0[act], dtype=torch.float32, device=dev)
    Phi_ws, lam_ws, cnt_ws = _build_rbf_basis(V0[act], (0.070, 0.038), dev)
    C_ws = torch.zeros(Phi_ws.shape[1], 3, device=dev)
    ws_sched = [
        (1, 0.000, 0.0, 260.0, 2.5,  0.0, 0.0, 5.0),
        (1, 0.030, 1.8, 160.0, 1.5, 65.0, 1.5, 3.5),
        (2, 0.018, 2.2, 100.0, 1.2, 40.0, 1.8, 2.2),
        (2, 0.010, 2.6,  65.0, 1.0, 22.0, 2.0, 1.4),
    ]
    for wi, (n_sc, max_sift, w_sift_tot, max_lm, w_lm_tot, max_cont, w_cont_tot, hub_mm) in enumerate(ws_sched):
        kk = int(sum(cnt_ws[:n_sc]))
        X = Vt0 + Phi_ws @ C_ws
        n_all, r_all, p_all, w_all = [], [], [], []
        n_sift = n_lm = n_cont = 0

        if w_sift_tot > 0 and max_sift > 0:
            sr = _n1_sift_rows(X, Ft, Phi_ws, kk, S3d, max_dist=max_sift, dev=dev)
            if sr is not None:
                sn, sres, sphi, _ = sr
                n_sift = len(sres)
                w_row_s = w_sift_tot * (1500.0 / max(float(n_sift), 500.0))
                n_all.append(sn); r_all.append(sres); p_all.append(sphi)
                w_all.append(torch.full((n_sift,), w_row_s, device=dev))

        if w_lm_tot > 0 and lm2d:
            lr = _n1_landmark_rows(X, Ft, Phi_ws, kk, views, lm2d, lfi_sub, lbc_t, lhit_sub, tangential_on_2v=False, max_px=max_lm, dev=dev)
            if lr is not None:
                ln, lres, lphi, lw = lr
                n_lm = len(lres)
                w_row_l = w_lm_tot * (1000.0 / max(float(n_lm), 300.0))
                n_all.append(ln); r_all.append(lres); p_all.append(lphi)
                w_all.append(lw * w_row_l)

        if w_cont_tot > 0 and contours:
            cn, cr, cp = [], [], []
            for vn, rp in contours.items():
                if vn not in views:
                    continue
                ev, nn_, rr_ = contour_constraints(X, Ft, edges, efaces, views[vn], rp, dev=dev, max_px=max_cont, min_align=0.72)
                if len(rr_) > 0:
                    cn.append(nn_); cr.append(rr_)
                    cp.append(0.5 * (Phi_ws[ev[:, 0]] + Phi_ws[ev[:, 1]])[:, :kk])
            if cn:
                cn_t = torch.cat(cn); cr_t = torch.cat(cr); cp_t = torch.cat(cp)
                n_cont = len(cr_t)
                w_row_c = w_cont_tot * (600.0 / max(float(n_cont), 150.0))
                n_all.append(cn_t); r_all.append(cr_t); p_all.append(cp_t)
                w_all.append(torch.full((n_cont,), w_row_c, device=dev))

        if wi == 0 and (not has_dense_sift) and n_lm < 20:
            log(f"  [N1] degenerate observations in w0 (sift={len(S3d)}, lm={n_lm}) -> returning V0 unchanged")
            return V0.copy()
        if not n_all:
            continue
        n = torch.cat(n_all); res = torch.cat(r_all); Phi_s = torch.cat(p_all); wgt = torch.cat(w_all)
        ws = wgt.clone(); Mrows = len(res); CH = 4096; hub_m = hub_mm * 1e-3
        def _rows_ws(a0, a1):
            return (Phi_s[a0:a1, :, None] * n[a0:a1, None, :]).reshape(min(Mrows, a1) - a0, kk * 3)
        for _ in range(4):
            G = torch.zeros(kk * 3, kk * 3, device=dev); rhs = torch.zeros(kk * 3, device=dev)
            for a0 in range(0, Mrows, CH):
                Ac = _rows_ws(a0, a0 + CH); wc = ws[a0:a0 + CH]
                G += Ac.T @ (Ac * wc[:, None]); rhs += Ac.T @ (wc * res[a0:a0 + CH]); del Ac
            alpha = alpha_ws_mult * float(torch.trace(G)) / max(G.shape[0], 1)
            reg = (alpha * (1.0 + 15.0 * (lam_ws[:kk] / lam_ws[kk - 1].clamp(min=1e-12)))[:, None]).expand(kk, 3).reshape(-1)
            G.diagonal().add_(reg)
            sol = torch.linalg.solve(G, rhs).reshape(kk, 3); del G
            r2 = torch.cat([res[a0:a0 + CH] - _rows_ws(a0, a0 + CH) @ sol.reshape(-1) for a0 in range(0, Mrows, CH)])
            ws = wgt * torch.where(r2.abs() < hub_m, torch.ones_like(r2), hub_m / r2.abs().clamp(min=1e-9))
        C_ws = C_ws.clone(); C_ws[:kk] = C_ws[:kk] + sol
        log(f"  [N1 WarmRBF w{wi}] sift={n_sift} lm={n_lm} cont={n_cont} | rms {float(res.pow(2).mean().sqrt()*1000):.3f}->{float(r2.pow(2).mean().sqrt()*1000):.3f} mm")

    V_ws = V0.copy()
    V_ws[act] = (Vt0 + Phi_ws @ C_ws).detach().cpu().numpy()
    del Phi_ws, lam_ws, C_ws, Vt0
    if dev == "cuda":
        torch.cuda.empty_cache()

    # ---- Stage 2: High-Coverage 6-Channel Multi-View NCC + RootSIFT + Tangential LM + Contours ----
    Vt = torch.tensor(V_ws[act], dtype=torch.float32, device=dev)
    Phi_t, lam_t, counts = _build_rbf_basis(V_ws[act], (0.075, 0.038, 0.020, 0.010), dev)
    C = torch.zeros(Phi_t.shape[1], 3, device=dev)
    rng = np.random.default_rng(0)

    rbf_schedule = [
        (0.014, 0.00045, 5, 1, 3.0, 1.8, 100.0, False, 4.0, 35.0, 1.8),
        (0.008, 0.00035, 4, 2, 3.0, 1.2,  60.0, False, 4.0, 22.0, 1.1),
        (0.0045, 0.00022, 3, 3, 3.0, 0.9, 45.0, True,  4.5, 14.0, 0.8),
        (0.0025, 0.00016, 3, 4, 3.0, 0.7, 30.0, True,  4.5, 10.0, 0.6),
    ]
    sparse_stereo = False
    for ri, (span, step, stride, n_sc, w_sift, w_lm, max_lm_px, tan_2v, w_cont, max_cont_px, hub_mm) in enumerate(rbf_schedule):
        if sparse_stereo and ri >= 3:
            break
        kk = int(sum(counts[:n_sc]))
        X = Vt + Phi_t @ C
        rows = []
        for rn in refs:
            others = [v for n_, v in views.items() if n_ != rn]
            if not others:
                continue
            r = sweep_6ch(X, Ft, views[rn], others, stride=stride, span=span, step=step, cos_min=0.14, dev=dev, rng=rng)
            m = r["ok"] & (r["peak"] > 0.60) & (r["sharp"] > 0.045)
            if int(m.sum()) > 0:
                rows.append({k: v[m] for k, v in r.items()})

        n_list, r_list, p_list, w_list = [], [], [], []
        n_ncc = n_sift = n_lm = n_cont = 0
        if rows:
            P = torch.cat([r["P"] for r in rows])
            nn_ = torch.cat([r["n"] for r in rows])
            tri = torch.cat([r["tri"] for r in rows])
            bw = torch.cat([r["bary"] for r in rows])
            wgt_n = torch.cat([((r["peak"] - 0.55).clamp(min=0.05) * (r["cos"].clamp(min=0.2))).clamp(min=0.02) for r in rows])
            S = (X[Ft[tri]] * bw[..., None]).sum(1)
            n_ncc = len(P)
            n_list.append(nn_); r_list.append(((P - S) * nn_).sum(-1))
            p_list.append((Phi_t[Ft[tri]] * bw[:, :, None]).sum(1)[:, :kk]); w_list.append(wgt_n)
        if ri == 0 and (not has_dense_sift) and (n_ncc < 3000):
            sparse_stereo = True
            log(f"  [N1] sparse stereo overlap (sift={len(S3d)}, ncc_r0={n_ncc}) -> smooth-regularization mode")

        sr = _n1_sift_rows(X, Ft, Phi_t, kk, S3d, max_dist=max(0.005, span * 1.1), dev=dev)
        if sr is not None:
            sn, sres, sphi, _ = sr
            n_sift = len(sres)
            w_s_bal = w_sift * min(1.5, 2000.0 / max(float(n_sift), 500.0))
            n_list.append(sn); r_list.append(sres); p_list.append(sphi)
            w_list.append(torch.full((n_sift,), w_s_bal, device=dev))

        if w_lm > 0 and lm2d:
            lr = _n1_landmark_rows(X, Ft, Phi_t, kk, views, lm2d, lfi_sub, lbc_t, lhit_sub, tangential_on_2v=tan_2v, max_px=max_lm_px, dev=dev)
            if lr is not None:
                ln, lres, lphi, lw = lr
                n_lm = len(lres)
                n_list.append(ln); r_list.append(lres); p_list.append(lphi); w_list.append(lw * w_lm)

        if contours:
            for vn, rp in contours.items():
                if vn not in views:
                    continue
                ev, nn_, rr_ = contour_constraints(X, Ft, edges, efaces, views[vn], rp, dev=dev, max_px=max_cont_px, min_align=0.72)
                if len(rr_) > 0:
                    n_cont += len(rr_)
                    n_list.append(nn_); r_list.append(rr_)
                    p_list.append(0.5 * (Phi_t[ev[:, 0]] + Phi_t[ev[:, 1]])[:, :kk])
                    w_list.append(torch.full((len(rr_),), 0.40 * w_cont, device=dev))

        if not n_list:
            continue
        n = torch.cat(n_list); res = torch.cat(r_list); Phi_s = torch.cat(p_list); wgt = torch.cat(w_list)
        ws = wgt.clone(); Mrows = len(res); CH = 4096; hub_m = hub_mm * 1e-3
        def _rows(a0, a1):
            return (Phi_s[a0:a1, :, None] * n[a0:a1, None, :]).reshape(min(Mrows, a1) - a0, kk * 3)
        for _ in range(4):
            G = torch.zeros(kk * 3, kk * 3, device=dev); rhs = torch.zeros(kk * 3, device=dev)
            for a0 in range(0, Mrows, CH):
                Ac = _rows(a0, a0 + CH); wc = ws[a0:a0 + CH]
                G += Ac.T @ (Ac * wc[:, None]); rhs += Ac.T @ (wc * res[a0:a0 + CH]); del Ac
            alpha_rbf_mult = 0.22 if sparse_stereo else 0.08
            alpha = alpha_rbf_mult * float(torch.trace(G)) / max(G.shape[0], 1)
            reg = (alpha * (1.0 + 20.0 * (lam_t[:kk] / lam_t[kk - 1].clamp(min=1e-12)))[:, None]).expand(kk, 3).reshape(-1)
            G.diagonal().add_(reg)
            sol = torch.linalg.solve(G, rhs).reshape(kk, 3); del G
            r2 = torch.cat([res[a0:a0 + CH] - _rows(a0, a0 + CH) @ sol.reshape(-1) for a0 in range(0, Mrows, CH)])
            ws = wgt * torch.where(r2.abs() < hub_m, torch.ones_like(r2), hub_m / r2.abs().clamp(min=1e-9))
        C = C.clone(); C[:kk] = C[:kk] + sol
        log(f"  [N1 RBF r{ri}] ncc={n_ncc} sift={n_sift} lm={n_lm} cont={n_cont} | rms {float(res.pow(2).mean().sqrt()*1000):.3f}->{float(r2.pow(2).mean().sqrt()*1000):.3f} mm")

    # ---- Stage 2B: 3 Fine Per-Vertex Sparse CG Rounds ----
    nv = len(act)
    D = torch.zeros(nv, 3, device=dev)
    ee = np.concatenate([subf[:, [0, 1]], subf[:, [1, 2]], subf[:, [2, 0]]])
    ee = np.unique(np.sort(ee, 1), axis=0)
    Wg = sp.coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(nv, nv))
    Wg = Wg + Wg.T
    Lp = sp.diags(np.asarray(Wg.sum(1)).ravel()) - Wg
    L3 = sp.kron(Lp, sp.eye(3)).tocsr()
    LtL = (L3.T @ L3).tocsr()

    if sparse_stereo:
        vertex_rounds = []
    else:
        vertex_rounds = [
            (0.0022, 0.00018, 3, (4, 7), 24.0, 3.0, 12.0),
            (0.0014, 0.00014, 3, (4, 7), 14.0, 3.5, 15.0),
            (0.0010, 0.00010, 2, (3, 5),  9.0, 4.0, 18.0),
        ]
    anchor_mult = 2e-3 if sparse_stereo else 1e-4
    for vi, (span, step, stride, halves, beta, w_sift, w_cont_v) in enumerate(vertex_rounds):
        X = Vt + Phi_t @ C + D
        rows = []
        for rn in refs:
            others = [v for n_, v in views.items() if n_ != rn]
            if not others:
                continue
            r = sweep_6ch(X, Ft, views[rn], others, stride=stride, span=span, step=step, cos_min=0.14, halves=halves, max_pts=65000, dev=dev, rng=rng)
            m = r["ok"] & (r["peak"] > 0.60) & (r["sharp"] > 0.045)
            if int(m.sum()) > 0:
                rows.append({k: v[m] for k, v in r.items()})

        trin_l, b_l, n_l, res_l, w_l = [], [], [], [], []
        if rows:
            P = torch.cat([r["P"] for r in rows]); n = torch.cat([r["n"] for r in rows])
            tri = torch.cat([r["tri"] for r in rows]); bw = torch.cat([r["bary"] for r in rows])
            wgt = torch.cat([((r["peak"] - 0.55).clamp(min=0.05) * (r["cos"].clamp(min=0.2))).clamp(min=0.02) for r in rows])
            S = (X[Ft[tri]] * bw[..., None]).sum(1); res = ((P - S) * n).sum(-1)
            w = (wgt * torch.where(res.abs() < 7e-4, torch.ones_like(res), 7e-4 / res.abs().clamp(min=1e-9))).cpu().numpy().astype(np.float64)
            trin_l.append(Ft[tri].cpu().numpy()); b_l.append(bw.cpu().numpy().astype(np.float64))
            n_l.append(n.cpu().numpy().astype(np.float64)); res_l.append(res.cpu().numpy().astype(np.float64)); w_l.append(w)

        sr = _n1_sift_rows(X, Ft, Phi_t, 4, S3d, max_dist=0.0035, dev=dev)
        if sr is not None:
            sn, sres, _, stri = sr
            ns = len(sres)
            w_s_bal = w_sift * min(1.5, 2000.0 / max(float(ns), 500.0))
            trin_l.append(Ft[stri].cpu().numpy()); b_l.append(np.full((ns, 3), 1.0 / 3.0))
            n_l.append(sn.cpu().numpy().astype(np.float64)); res_l.append(sres.cpu().numpy().astype(np.float64))
            w_l.append(np.full(ns, w_s_bal))

        if contours and w_cont_v > 0:
            for vn, rp in contours.items():
                if vn not in views:
                    continue
                ev, nn_, rr_ = contour_constraints(X, Ft, edges, efaces, views[vn], rp, dev=dev, max_px=10.0, min_align=0.72)
                if len(rr_) == 0:
                    continue
                e3 = np.concatenate([ev.cpu().numpy(), ev.cpu().numpy()[:, :1]], 1)
                trin_l.append(e3); b_l.append(np.tile([0.5, 0.5, 0.0], (len(e3), 1)))
                n_l.append(nn_.cpu().numpy().astype(np.float64)); res_l.append(rr_.cpu().numpy().astype(np.float64))
                w_l.append(np.full(len(e3), w_cont_v))

        if not trin_l:
            continue
        trin = np.concatenate(trin_l); b_ = np.concatenate(b_l); n_ = np.concatenate(n_l)
        res_np = np.concatenate(res_l); w = np.concatenate(w_l)
        Mn = len(trin)
        rr = np.repeat(np.arange(Mn), 9)
        cc = (trin[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(Mn, 9)
        vals = (b_[:, :, None] * n_[:, None, :]).reshape(Mn, 9)
        A_sp = sp.csr_matrix((vals.ravel(), (rr, cc.ravel())), shape=(Mn, 3 * nv))
        Wm = sp.diags(w)
        AtWA = A_sp.T @ Wm @ A_sp
        d_mean = max(float(AtWA.diagonal().mean()), 1e-12)
        H_sp = (AtWA + beta * 1e-4 * d_mean * LtL + anchor_mult * d_mean * sp.eye(3 * nv)).tocsr()
        x_cg, info = spl.cg(H_sp, A_sp.T @ (Wm @ res_np), maxiter=450, rtol=1e-6)
        D = D + torch.tensor(x_cg.reshape(nv, 3), dtype=torch.float32, device=dev)
        rr_after = res_np - A_sp @ x_cg
        log(f"  [N1 Vtx v{vi}] rows={Mn} | rms {float(np.sqrt((res_np**2).mean())*1000):.3f}->{float(np.sqrt((rr_after**2).mean())*1000):.3f} mm (cg={info})")

    Vout = V_ws.copy()
    Vout[act] = (Vt + Phi_t @ C + D).detach().cpu().numpy()
    del Phi_t, lam_t, Vt, Ft, C, D
    if dev == "cuda":
        torch.cuda.empty_cache()
    if not sparse_stereo:
        Vout = _n7_rigid_harmonic_polish(V0, Vout, F, head_w, views, log=log)
    return Vout
