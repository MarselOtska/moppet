"""Approach D: dense multi-view photometric fit with exact z-buffer visibility, skin-only gating, image pyramid and a
spectral (low-frequency first) deformation basis. Cameras are inputs (oracle gate first, then solved)."""
from __future__ import annotations
import cv2, numpy as np, torch
from .mv_fit import _spectral_basis


def _bandpass_pyramid(img_bgr, levels, dev, raw=False):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    out = []
    for l in range(levels):
        gl = cv2.resize(g, None, fx=1 / 2 ** l, fy=1 / 2 ** l, interpolation=cv2.INTER_AREA) if l else g
        ch = []
        if raw:   # raw low-passed luminance: fixed world lights + Lambertian skin => same radiance from every camera at the true surface
            for s1 in (1.5, 4.0): ch.append(cv2.GaussianBlur(gl, (0, 0), s1))
            out.append(torch.tensor(np.stack(ch)[None], dtype=torch.float32, device=dev)); continue
        for s1, s2 in ((1.2, 3.0), (2.4, 6.0)):
            bp = cv2.GaussianBlur(gl, (0, 0), s1) - cv2.GaussianBlur(gl, (0, 0), s2)
            sd = np.sqrt(cv2.GaussianBlur(bp * bp, (0, 0), s2 * 1.5)) + 0.01
            ch.append(bp / sd)
        out.append(torch.tensor(np.stack(ch)[None], dtype=torch.float32, device=dev))
    return out


def _zbuffer_visible(Xs, K, R, t, W, H, scale=2, eps=0.0025):
    """Per-sample visibility from a point z-buffer at 1/scale resolution (3x3 min-filtered to close holes). Detached."""
    with torch.no_grad():
        pc = Xs @ R.T + t; z = pc[:, 2]; uv = (pc @ K.T)[:, :2] / z[:, None]
        w, h = W // scale, H // scale
        x = (uv[:, 0] / scale).long().clamp(0, w - 1); y = (uv[:, 1] / scale).long().clamp(0, h - 1)
        buf = torch.full((h * w,), float("inf"), device=Xs.device)
        buf.scatter_reduce_(0, y * w + x, z, reduce="amin")
        buf = buf.view(1, 1, h, w)
        buf = -torch.nn.functional.max_pool2d(-buf, 3, 1, 1)
        zmin = buf.view(-1)[y * w + x]
        return z <= zmin + eps


def fit(V0, F, head_w, views, cams, K, iters_per_level=120, levels=(3, 2, 1), modes=(24, 96, 300), n_samples=300000,
        lam_spec=2.0, lr=3e-4, device="cuda", log=print, skin_gate=True, cos_min=0.4, raw=False, Ks=None):
    """views: list of dict(name,img(BGR),skin(bool HxW)); cams: name->(R,t); K: 3x3 (shared)."""
    dev = device if torch.cuda.is_available() else "cpu"
    H, W = views[0]["img"].shape[:2]
    act = np.flatnonzero(head_w > 0.5); amap = -np.ones(len(V0), int); amap[act] = np.arange(len(act))
    sub = F[(amap[F] >= 0).all(1)]; subf = amap[sub]
    Vt = torch.tensor(V0[act], dtype=torch.float32, device=dev); subf_t = torch.tensor(subf, dtype=torch.long, device=dev)
    kmax = max(modes); Phi, lam = _spectral_basis(subf, len(act), kmax)
    Phi_t = torch.tensor(Phi, device=dev); lam_t = torch.tensor(lam, device=dev)
    coef = torch.zeros(kmax, 3, device=dev, requires_grad=True)
    # face-region samples (front half, above chin), fixed (tri, bary)
    rng = np.random.default_rng(0)
    cen = V0[act][subf].mean(1)
    zc = V0[act][:, 2]; face = (cen[:, 2] > np.percentile(zc, 35)) & (cen[:, 1] < np.median(V0[act][:, 1]))
    cand = np.flatnonzero(face); fsel = cand[rng.integers(0, len(cand), n_samples)]
    bb = torch.tensor(rng.dirichlet([1, 1, 1], n_samples).astype(np.float32), device=dev); tri = subf_t[torch.tensor(fsel, device=dev)]
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    Kv = {v["name"]: torch.tensor((Ks or {}).get(v["name"], K), dtype=torch.float32, device=dev) for v in views}
    Rt = {v["name"]: torch.tensor(cams[v["name"]][0], dtype=torch.float32, device=dev) for v in views}
    tt = {v["name"]: torch.tensor(cams[v["name"]][1], dtype=torch.float32, device=dev) for v in views}
    pyr = {v["name"]: _bandpass_pyramid(v["img"], max(levels) + 1, dev, raw) for v in views}
    skin = {v["name"]: torch.tensor(v["skin"].astype(np.float32), device=dev)[None, None] for v in views}
    names = [v["name"] for v in views]
    for li, (lev, kk) in enumerate(zip(levels, modes)):
        opt = torch.optim.Adam([coef], lr=lr)
        kmask = torch.zeros(kmax, 1, device=dev); kmask[:kk] = 1
        with torch.no_grad():                                  # visibility frozen per level: the optimiser cannot hide samples
            X0 = Vt + Phi_t @ (coef * kmask); Xs0 = (X0[tri] * bb[..., None]).sum(1)
            fn0 = torch.nn.functional.normalize(torch.linalg.cross(X0[tri[:, 1]] - X0[tri[:, 0]], X0[tri[:, 2]] - X0[tri[:, 0]]), dim=-1)
            frozen = {}
            for n in names:
                pc = Xs0 @ Rt[n].T + tt[n]; uv = (pc @ Kv[n].T)[:, :2] / pc[:, 2:3]
                cp = -Rt[n].T @ tt[n]; cosv = (fn0 * torch.nn.functional.normalize(cp - Xs0, dim=-1)).sum(-1)
                g = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], -1)[None, None]
                m = (cosv > cos_min) & (g[0, 0].abs() < 0.97).all(-1) & _zbuffer_visible(Xs0, Kv[n], Rt[n], tt[n], W, H)
                if skin_gate: m &= torch.nn.functional.grid_sample(skin[n], g, mode="nearest", align_corners=True)[0, 0, 0] > 0.5
                frozen[n] = m
        for it in range(iters_per_level):
            opt.zero_grad()
            X = Vt + Phi_t @ (coef * kmask)
            Xs = (X[tri] * bb[..., None]).sum(1)
            fn = torch.nn.functional.normalize(torch.linalg.cross(X[tri[:, 1]] - X[tri[:, 0]], X[tri[:, 2]] - X[tri[:, 0]]), dim=-1)
            vals, vis = [], []
            for n in names:
                pc = Xs @ Rt[n].T + tt[n]; z = pc[:, 2]; uv = (pc @ Kv[n].T)[:, :2] / z[:, None]
                g = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], -1)[None, None]
                v_ = torch.nn.functional.grid_sample(pyr[n][lev], g, align_corners=True)[0, :, 0, :].T
                m = frozen[n]
                vals.append(v_); vis.append(m)
            loss = X.new_tensor(0.0); npair = 0
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    m = vis[i] & vis[j]
                    if m.sum() > 2000:
                        d = vals[i][m] - vals[j][m]; loss = loss + torch.sqrt((d * d).sum(-1) + 1e-4).mean(); npair += 1
            loss = loss / max(npair, 1) + lam_spec * (lam_t[:, None] * (coef * kmask) ** 2).sum()
            loss.backward(); opt.step()
            if it % 40 == 0 or it == iters_per_level - 1: log(f"lvl {lev} modes {kk} it {it} loss {loss.item():.4f} pairs {npair} vis {[int(v.sum()) for v in vis]}")
    Vout = V0.copy(); Vout[act] = (Vt + Phi_t @ (coef * kmask)).detach().cpu().numpy()
    return Vout
