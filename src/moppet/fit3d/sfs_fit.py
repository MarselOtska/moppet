"""Approach E: multi-view shape-from-shading with generic SH lighting (solved by least squares each step), differentiable through vertex
normals; pixel->triangle association from a non-differentiable id-buffer (rebuilt every few steps). Low-frequency spectral displacement basis.
Cameras are inputs. No knowledge of the renderer: lights are 9 SH coefficients, albedo a single gain."""
from __future__ import annotations
import cv2, numpy as np, torch
from .mv_fit import _spectral_basis


def _sh9(n):
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return torch.stack([torch.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], 1)


def id_buffer(X, F, K, R, t, W, H, smax=14):
    """Nearest-front-face id per pixel (-1 none) and barycentrics. X (n,3) torch, F (m,3) long. No gradients."""
    with torch.no_grad():
        pc = X @ R.T + t; uv = (pc @ K.T)[:, :2] / pc[:, 2:3]; z = pc[:, 2]
        a, b, c = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
        lo = torch.minimum(torch.minimum(a, b), c).floor(); hi = torch.maximum(torch.maximum(a, b), c).ceil()
        ok = ((hi - lo) <= smax).all(1) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < W) & (lo[:, 1] < H)
        fid = torch.nonzero(ok)[:, 0]; a, b, c, lo = a[fid], b[fid], c[fid], lo[fid]
        g = torch.arange(smax, device=X.device)
        gy, gx = torch.meshgrid(g, g, indexing="ij"); off = torch.stack([gx, gy], -1).reshape(1, -1, 2).float()
        p = lo[:, None, :] + off + 0.5                                                         # (f, s*s, 2)
        v0, v1, v2 = b - a, c - a, p - a[:, None]
        d00 = (v0 * v0).sum(-1); d01 = (v0 * v1).sum(-1); d11 = (v1 * v1).sum(-1)
        d20 = (v2 * v0[:, None]).sum(-1); d21 = (v2 * v1[:, None]).sum(-1)
        den = (d00 * d11 - d01 * d01)[:, None]; den = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
        w1 = (d11[:, None] * d20 - d01[:, None] * d21) / den; w2 = (d00[:, None] * d21 - d01[:, None] * d20) / den; w0 = 1 - w1 - w2
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        zt = z[F[fid]]; zp = w0 * zt[:, 0:1] + w1 * zt[:, 1:2] + w2 * zt[:, 2:3]
        px = p[..., 0].long(); py = p[..., 1].long(); inside &= (px >= 0) & (px < W) & (py >= 0) & (py < H)
        lin = (py * W + px)[inside]; zz = zp[inside]; ids = fid[:, None].expand_as(inside)[inside]
        bw = torch.stack([w0, w1, w2], -1)[inside]
        buf = torch.full((H * W,), float("inf"), device=X.device); buf.scatter_reduce_(0, lin, zz, reduce="amin")
        win = zz <= buf[lin] + 1e-6
        idb = torch.full((H * W,), -1, dtype=torch.long, device=X.device); bary = torch.zeros(H * W, 3, device=X.device)
        idb[lin[win]] = ids[win]; bary[lin[win]] = bw[win]
    return idb, bary


def fit(V0, F, head_w, views, cams, Ks, scale=0.5, modes=(24, 96, 300), iters=(60, 60, 60), lr=2e-4, lam_spec=0.0, device="cuda", log=print, cos_min=0.35, npx=150000):
    """views: dict(name, img BGR full-res, skin bool full-res). cams: name->(R,t); Ks: name->3x3 at full resolution."""
    dev = device if torch.cuda.is_available() else "cpu"
    act = np.flatnonzero(head_w > 0.5); amap = -np.ones(len(V0), int); amap[act] = np.arange(len(act))
    sub = F[(amap[F] >= 0).all(1)]; subf = amap[sub]
    Vt = torch.tensor(V0[act], dtype=torch.float32, device=dev); Ft = torch.tensor(subf, dtype=torch.long, device=dev)
    kmax = max(modes); Phi, lam = _spectral_basis(subf, len(act), kmax); Phi_t = torch.tensor(Phi, device=dev); lam_t = torch.tensor(lam, device=dev)
    coef = torch.zeros(kmax, 3, device=dev, requires_grad=True)
    D = {}
    for v in views:
        n = v["name"]; im = cv2.resize(v["img"], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA); H, W = im.shape[:2]
        lum = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        sk = cv2.resize(v["skin"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        K = np.array(Ks[n], dtype=np.float64).copy(); K[:2] *= scale
        D[n] = dict(lum=torch.tensor(lum.reshape(-1), device=dev), skin=torch.tensor(sk.reshape(-1), device=dev), K=torch.tensor(K, dtype=torch.float32, device=dev),
                    R=torch.tensor(cams[n][0], dtype=torch.float32, device=dev), t=torch.tensor(cams[n][1], dtype=torch.float32, device=dev), W=W, H=H)
    def vnormals(X):
        fn = torch.linalg.cross(X[Ft[:, 1]] - X[Ft[:, 0]], X[Ft[:, 2]] - X[Ft[:, 0]])
        vn = torch.zeros_like(X); 
        for k in range(3): vn = vn.index_add(0, Ft[:, k], fn)
        return torch.nn.functional.normalize(vn, dim=-1), torch.nn.functional.normalize(fn, dim=-1)
    for li, (kk, nit) in enumerate(zip(modes, iters)):
        kmask = torch.zeros(kmax, 1, device=dev); kmask[:kk] = 1
        opt = torch.optim.Adam([coef], lr=lr)
        for it in range(nit):
            X = Vt + Phi_t @ (coef * kmask)
            if it % 10 == 0:
                bufs = {}
                for n, d in D.items():
                    idb, bary = id_buffer(X.detach(), Ft, d["K"], d["R"], d["t"], d["W"], d["H"])
                    cp = -d["R"].T @ d["t"]
                    with torch.no_grad():
                        vn0, fn0 = vnormals(X)
                        valid = (idb >= 0) & d["skin"]
                        ii = torch.nonzero(valid)[:, 0]; tri = idb[ii]
                        P = (X[Ft[tri]] * bary[ii][..., None]).sum(1); cosv = (fn0[tri] * torch.nn.functional.normalize(cp - P, dim=-1)).sum(-1)
                        keep = cosv > cos_min; ii = ii[keep]
                        if len(ii) > npx: ii = ii[torch.randperm(len(ii), device=dev)[:npx]]
                    bufs[n] = (ii, idb[ii], bary[ii])
            vn, _ = vnormals(X); A, y = [], []
            for n, (ii, tri, bary) in bufs.items():
                nn_ = torch.nn.functional.normalize((vn[Ft[tri]] * bary[..., None]).sum(1), dim=-1)
                A.append(_sh9(nn_)); y.append(D[n]["lum"][ii])
            A = torch.cat(A); y = torch.cat(y)
            c = torch.linalg.lstsq(A.detach(), y[:, None]).solution                          # lighting solved for current geometry, held fixed for the gradient
            r = A @ c - y[:, None]; loss = torch.sqrt(r * r + 1e-4).mean() + lam_spec * (lam_t[:, None] * (coef * kmask) ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            if it % 20 == 0 or it == nit - 1: log(f"modes {kk} it {it} loss {loss.item():.5f} n_px {len(y)}")
    Vout = V0.copy(); Vout[act] = (Vt + Phi_t @ (coef * kmask)).detach().cpu().numpy()
    return Vout
